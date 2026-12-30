"""GPTQ Hessian collection and weight quantization drivers (lattice and int4 group)."""
from __future__ import annotations

import math
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from . import interventions as iv
from .lattice import compute_cholesky_hinv, encode_gptq_lattice_groups, encode_rtn_row_scale, lattice_rank
from .model_utils import get_module_by_name


@torch.no_grad()
def collect_hessians(
    model: nn.Module,
    batches: Sequence[torch.Tensor],
    target_names: Sequence[str],
    max_tokens: int = 65536,
    micro_batch_tokens: int = 8192,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    """Collect input Hessians H = X^T X for target nn.Linear modules on calibration tokens.

    Runs the base text/multimodal backbone (model.model) to avoid materializing full
    vocabulary logits, and hooks target linears (only those executed on text batches
    accumulate tokens). Returns (h_cpu_dict float32, token_count_dict).
    """
    if not batches:
        return {}, {}
    dev = next(model.parameters()).device
    seqs = torch.cat([b for b in batches if b.numel() > 0], dim=0).to(dev)
    if seqs.shape[0] == 0:
        return {}, {}

    h_cpu: Dict[str, torch.Tensor] = {}
    tok_counts: Dict[str, int] = {}
    handles = []

    targets_set = set(target_names)
    for name in target_names:
        mod = model.get_submodule(name)
        if isinstance(mod, nn.Linear) and mod.in_features >= 16:
            h_cpu[name] = torch.zeros(mod.in_features, mod.in_features, dtype=torch.float32, device="cpu")
            tok_counts[name] = 0

    def make_hook(name: str):
        def hook(mod, args):
            x = args[0]
            if x is None:
                return
            xf = x.detach().reshape(-1, x.shape[-1]).to(device=dev, dtype=torch.float32)
            # Cap rows per micro-batch to bound per-call matmul memory on huge batches
            if xf.shape[0] > micro_batch_tokens:
                stride = math.ceil(xf.shape[0] / micro_batch_tokens)
                xf = xf[::stride]
            hg = torch.mm(xf.transpose(0, 1), xf)
            h_cpu[name].add_(hg.cpu())
            tok_counts[name] += int(xf.shape[0])
        return hook

    for name in h_cpu.keys():
        handles.append(model.get_submodule(name).register_forward_pre_hook(make_hook(name)))

    base_mod = getattr(model, "model", None)
    if base_mod is None or not isinstance(base_mod, nn.Module):
        base_mod = getattr(model, "base_model", model)
    if base_mod is model:
        base_mod = model
    t_len = seqs.shape[1]
    micro_seqs = max(1, micro_batch_tokens // t_len)
    total_tok = 0
    try:
        for s in range(0, seqs.shape[0], micro_seqs):
            if total_tok >= max_tokens:
                break
            chunk = seqs[s : s + micro_seqs]
            am = torch.ones_like(chunk)
            _ = base_mod(input_ids=chunk, attention_mask=am, use_cache=False)
            total_tok += int(chunk.numel())
            # Extra lm_head input statistics if lm_head was requested: compute from hidden state
            # (only needed if lm_head in h_cpu and didn't run in base_mod, which it doesn't).
            if "lm_head" in h_cpu:
                hs = getattr(_, "last_hidden_state", None)
                if hs is not None:
                    xf = hs.detach().reshape(-1, hs.shape[-1]).float()
                    if xf.shape[0] > micro_batch_tokens:
                        xf = xf[:: max(1, xf.shape[0] // micro_batch_tokens)]
                    h_cpu["lm_head"].add_(torch.mm(xf.T, xf).cpu())
                    tok_counts["lm_head"] += int(xf.shape[0])
    finally:
        for h in handles:
            h.remove()
    return h_cpu, tok_counts


@torch.no_grad()
def make_int4_group_module(
    linear: nn.Linear,
    H_cpu: Optional[torch.Tensor],
    group_size: int = 64,
    damp_pct: float = 0.01,
    mse_clip: bool = True,
    weight_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[iv.GroupInt4Linear, Dict[str, float]]:
    """Quantize a linear to packed symmetric int4 with GPTQ compensation (or RTN if H_cpu None)."""
    dev = linear.weight.device
    out_f, in_f = linear.out_features, linear.in_features
    W = linear.weight.detach().to(device=dev, dtype=torch.float32).clone()
    w_dtype_orig = linear.bias.dtype if linear.bias is not None else weight_dtype
    qm = iv.GroupInt4Linear(in_f, out_f, group_size=group_size, bias=linear.bias is not None, weight_dtype=w_dtype_orig, device=dev)
    if linear.bias is not None:
        qm.bias.data.copy_(linear.bias.detach().to(device=dev, dtype=w_dtype_orig))

    gs = group_size
    scales = torch.empty(out_f, in_f // gs, dtype=torch.float32, device=dev)
    Q = torch.empty_like(W)

    def best_scale_for_group(wg: torch.Tensor) -> torch.Tensor:
        # wg: (rows, gs) -> optimal symmetric scale with clip search (activation-free MSE proxy)
        maxv = wg.abs().max(dim=1).values.clamp_min(1e-12)
        if not mse_clip:
            return maxv / 7.0
        best_err = torch.full((wg.shape[0],), float("inf"), device=dev)
        best_s = maxv / 7.0
        for ratio in (0.55, 0.62, 0.68, 0.74, 0.80, 0.86, 0.92, 0.96, 1.0):
            s_c = maxv * (ratio / 7.0)
            q = torch.round(wg / s_c.unsqueeze(1)).clamp(-7, 7)
            err = (wg - q * s_c.unsqueeze(1)).pow(2).sum(dim=1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s_c, best_s)
        return best_s

    if H_cpu is None:
        for g0 in range(0, in_f, gs):
            g1 = min(in_f, g0 + gs)
            s = best_scale_for_group(W[:, g0:g1])
            scales[:, g0 // gs] = s
            q = torch.round(W[:, g0:g1] / s.unsqueeze(1)).clamp(-7, 7) * s.unsqueeze(1)
            Q[:, g0:g1] = q
    else:
        C = compute_cholesky_hinv(H_cpu, dev, damp_pct=damp_pct)
        Wg_all = W.clone()
        for j in range(in_f):
            gidx = j // gs
            if j % gs == 0:
                j_end = min(in_f, (j // gs + 1) * gs)
                s = best_scale_for_group(Wg_all[:, j:j_end])
                scales[:, gidx] = s.half().float()
            w = Wg_all[:, j]
            s_j = scales[:, gidx]
            q = torch.round(w / s_j).clamp(-7, 7) * s_j
            q = q.to(w_dtype_orig).float()
            Q[:, j] = q
            err = (w - q) / C[j, j]
            if j + 1 < in_f:
                Wg_all[:, j:] -= err[:, None] * C[j, j:][None, :]
        del C

    # Pack Q / scale integers into 4-bit nibbles (two per uint8).
    qint = torch.round(Q / scales.repeat_interleave(gs, dim=1)).clamp(-7, 7).to(torch.int64) & 0x0F
    q_packed = (qint[:, 0::2] | (qint[:, 1::2] << 4)).to(torch.uint8)
    qm.qweight.copy_(q_packed)
    qm.scales.copy_(scales.to(torch.float16))
    qm.invalidate_cache()

    # Compute exact rel frob error from packed module decode
    dq = qm.dense_weight().float()
    rel = ((dq - W).norm() / W.norm().clamp_min(1e-12)).item()
    del W, Q, scales, qint
    return qm, {"rel_frob_error": float(rel)}


@torch.no_grad()
def make_lattice_module_from_linear(
    linear: nn.Linear,
    H_cpu: Optional[torch.Tensor],
    residual: bool = False,
    target_norm2: float = 210.0,
    budget_alpha: float = 1.0,
    scale2_div: float = 8.0,
    damp_pct: float = 0.05,
    method: str = "gptq",
    weight_dtype: Optional[torch.dtype] = None,
) -> Tuple[iv.LatticeLinear, Dict[str, float]]:
    """Encode an nn.Linear into LatticeLinear via GPTQ or RTN lattice encoding."""
    dev = linear.weight.device
    out_f, in_f = linear.out_features, linear.in_features
    w_dtype = weight_dtype
    if w_dtype is None:
        w_dtype = linear.weight.dtype if linear.weight.is_floating_point() else torch.bfloat16
        if w_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            w_dtype = torch.bfloat16
    W = linear.weight.detach().to(device=dev, dtype=torch.float32)

    use_gptq = (method == "gptq" and H_cpu is not None and in_f % 16 == 0)
    if use_gptq:
        C = compute_cholesky_hinv(H_cpu, dev, damp_pct=damp_pct)
        c1, s1, c2, s2 = encode_gptq_lattice_groups(
            W, C, target_norm2=target_norm2, residual=residual,
            scale2_div=scale2_div, weight_dtype=w_dtype,
        )
        del C
    else:
        c1, s1, c2, s2 = encode_rtn_row_scale(
            W, target_norm2=target_norm2, residual=residual, scale2_div=scale2_div,
        )

    lm = iv.LatticeLinear(
        in_f, out_f, group_size=16, residual=residual, scale2_div=scale2_div,
        bias=linear.bias is not None, weight_dtype=w_dtype, device=dev,
    )
    lm.codes.copy_(c1)
    lm.scales.copy_(s1)
    if residual and c2 is not None:
        lm.codes2.copy_(c2)
    if linear.bias is not None:
        lm.bias.data.copy_(linear.bias.detach().to(device=dev, dtype=w_dtype))
    lm.invalidate_cache()
    dq = lm.dense_weight().float()
    rel = ((dq - W).norm() / W.norm().clamp_min(1e-12)).item()
    del W, dq, c1, s1, c2, s2
    return lm, {"rel_frob_error": float(rel)}


@torch.no_grad()
def make_lattice_embedding_module(
    emb: nn.Embedding,
    residual: bool = True,
    target_norm2: float = 210.0,
    scale2_div: float = 8.0,
    row_chunk: int = 32768,
) -> Tuple[iv.LatticeEmbedding, Dict[str, float]]:
    """Encode an nn.Embedding into LatticeEmbedding via chunked RTN lattice encoding."""
    dev = emb.weight.device
    V, D = emb.weight.shape
    le = iv.LatticeEmbedding(
        V, D, group_size=16, residual=residual, scale2_div=scale2_div,
        weight_dtype=emb.weight.dtype, padding_idx=emb.padding_idx, device=dev,
    )
    table_rank_dev = dev
    from .lattice import lattice_rank, get_lattice_table
    table, _ = get_lattice_table(dev)
    err_num = 0.0
    w_num = 0.0
    # Chunk rows to avoid holding full float32 table of embedding on GPU (635M*4 = 2.5GB is fine, still chunk)
    rc = 16384
    for r0 in range(0, V, rc):
        r1 = min(V, r0 + rc)
        Wsub = emb.weight[r0:r1].detach().float()
        # Row-wise RTN scale + optional residual on this row slice (vectorized, no global loop)
        from .lattice import nearest_in_ball, G_DIM
        ng = D // G_DIM
        Wg = Wsub.reshape(r1 - r0, ng, G_DIM)
        s = (Wg.pow(2).sum(dim=2).mean(dim=1).clamp_min(1e-20) / float(target_norm2)).sqrt().clamp_min(1e-20)
        for _ in range(3):
            t = (Wg / s.view(r1 - r0, 1, 1)).reshape(-1, G_DIM)
            z = nearest_in_ball(t)
            zf = z.reshape(r1 - r0, -1).float()
            wf = Wsub.reshape(r1 - r0, -1)
            s = ((wf * zf).sum(dim=1) / zf.pow(2).sum(dim=1).clamp_min(1e-12)).clamp_min(1e-20)
        t = (Wg / s.view(r1 - r0, 1, 1)).reshape(-1, G_DIM)
        z1 = nearest_in_ball(t)
        s1 = s.to(torch.float16).float()
        codes1 = lattice_rank(z1, table).reshape(r1 - r0, ng)
        le.codes[r0:r1].copy_(codes1)
        le.scales[r0:r1].copy_(s.to(torch.float16))
        wdq = z1.reshape(r1 - r0, -1).float() * s1.view(r1 - r0, 1)
        if residual:
            s2 = s1 / float(scale2_div)
            t2 = (Wsub - wdq) / s2.view(r1 - r0, 1).clamp_min(1e-20)
            z2 = nearest_in_ball(t2.reshape(-1, G_DIM))
            codes2 = lattice_rank(z2, table).reshape(r1 - r0, ng)
            le.codes2[r0:r1].copy_(codes2)
            wdq = wdq + z2.reshape(r1 - r0, -1).float() * s2.view(r1 - r0, 1)
        err_num += (wdq - Wsub).pow(2).sum().item()
        w_num += Wsub.pow(2).sum().item()
    le.invalidate_cache()
    return le, {"rel_frob_error": float(math.sqrt(err_num / max(1e-20, w_num)))}
