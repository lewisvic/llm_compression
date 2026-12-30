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
    max_tokens: int = 98304,
    micro_batch_tokens: int = 16384,
    gpu_budget_gb: float = 2.5,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    """Collect input Hessians H = X^T X for target nn.Linear modules on calibration tokens.

    Accumulates H on GPU in module chunks bounded by gpu_budget_gb and copies each chunk
    to CPU once (avoids repeated 100s-of-GB CPU page-faulting and PCIe transfers).
    Runs the base backbone (model.model) to avoid materializing full-vocabulary logits.
    Returns (h_cpu_dict float32, token_count_dict). Visual linears never execute on text
    and simply get token_count 0 (caller falls back to RTN for them).
    """
    if not batches:
        return {}, {}
    dev = next(model.parameters()).device
    seqs = torch.cat([b for b in batches if b.numel() > 0], dim=0).to(dev)
    if seqs.shape[0] == 0:
        return {}, {}
    if seqs.numel() > max_tokens:
        keep_rows = max(1, max_tokens // seqs.shape[1])
        seqs = seqs[:keep_rows]

    valid_names = []
    for name in dict.fromkeys(target_names):
        try:
            mod = model.get_submodule(name)
        except Exception:
            continue
        if isinstance(mod, nn.Linear) and mod.in_features >= 16:
            valid_names.append(name)

    # Chunk module names by GPU H memory budget, preserving sorted order within chunks.
    budget_bytes = float(gpu_budget_gb) * (1024 ** 3)
    chunks: List[List[str]] = []
    cur: List[str] = []
    cur_bytes = 0
    for name in valid_names:
        inf = model.get_submodule(name).in_features
        b = inf * inf * 4
        if cur and cur_bytes + b > budget_bytes:
            chunks.append(cur)
            cur, cur_bytes = [], 0
        cur.append(name)
        cur_bytes += b
    if cur:
        chunks.append(cur)

    base_mod = getattr(model, "model", None)
    if base_mod is None or not isinstance(base_mod, nn.Module):
        base_mod = model

    h_cpu: Dict[str, torch.Tensor] = {}
    tok_counts: Dict[str, int] = {name: 0 for name in valid_names}
    t_len = seqs.shape[1]
    micro_seqs = max(1, micro_batch_tokens // max(1, t_len))
    n_micro = (seqs.shape[0] + micro_seqs - 1) // micro_seqs
    t_start = time.time()

    for ci, chunk_names in enumerate(chunks):
        h_gpu: Dict[str, torch.Tensor] = {}
        c_tok = {n: 0 for n in chunk_names}
        handles = []

        def make_hook(name: str):
            def hook(mod, args):
                x = args[0]
                if x is None or x.numel() == 0:
                    return
                xf = x.detach().reshape(-1, x.shape[-1]).to(dtype=torch.float32)
                # Bound rows per mm to cap temporary memory; subsample evenly if huge.
                cap = max(4096, micro_batch_tokens)
                if xf.shape[0] > cap:
                    step = math.ceil(xf.shape[0] / cap)
                    xf = xf[::step]
                torch.addmm(h_gpu[name], xf.T, xf, beta=1.0, alpha=1.0, out=h_gpu[name])
                c_tok[name] += int(xf.shape[0])
            return hook

        for name in chunk_names:
            h_gpu[name] = torch.zeros((model.get_submodule(name).in_features, model.get_submodule(name).in_features),
                                     dtype=torch.float32, device=dev)
            handles.append(model.get_submodule(name).register_forward_pre_hook(make_hook(name)))

        want_lm_head_hs = "lm_head" in h_gpu
        try:
            for s in range(0, seqs.shape[0], micro_seqs):
                chunk = seqs[s : s + micro_seqs]
                am = torch.ones_like(chunk)
                out = base_mod(input_ids=chunk, attention_mask=am, use_cache=False)
                if want_lm_head_hs and c_tok["lm_head"] < seqs.numel():
                    hs = getattr(out, "last_hidden_state", None)
                    if hs is not None:
                        # Remaining budget of lm_head tokens so it matches other modules' cap
                        remain = max(0, seqs.numel() - c_tok["lm_head"])
                        xf = hs.detach().reshape(-1, hs.shape[-1]).to(dtype=torch.float32)[:remain]
                        if xf.shape[0] > 0:
                            torch.addmm(h_gpu["lm_head"], xf.T, xf, beta=1.0, alpha=1.0, out=h_gpu["lm_head"])
                            c_tok["lm_head"] += int(xf.shape[0])
                del out
        finally:
            for h in handles:
                h.remove()

        for name in chunk_names:
            h_cpu[name] = h_gpu[name].cpu()
            tok_counts[name] = c_tok[name]
        del h_gpu
        torch.cuda.empty_cache()
        print(f"[collect_hessians] chunk {ci+1}/{len(chunks)} ({len(chunk_names)} modules) done in {time.time()-t_start:.1f}s", flush=True)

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
