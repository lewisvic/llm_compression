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
    refit_scale_h: bool = False,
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
            scale2_div=scale2_div, weight_dtype=w_dtype, refit_scale_h=refit_scale_h,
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
    lm.invalidate_cache()
    del W, dq, c1, s1, c2, s2
    return lm, {"rel_frob_error": float(rel)}


@torch.no_grad()
def make_lattice_embedding_module(
    emb: nn.Embedding,
    residual: bool = True,
    target_norm2: float = 210.0,
    scale2_div: float = 8.0,
    row_chunk: int = 4096,
    vec_chunk: int = 262144,
) -> Tuple[iv.LatticeEmbedding, Dict[str, float]]:
    """Encode an nn.Embedding into LatticeEmbedding via chunked RTN lattice encoding.

    Uses memory-bounded static-shape _nib_core batches so temporary tensors stay small
    even for large vocabularies (V~248k, D=2560 -> 39.7M lattice vectors).
    """
    from .lattice import _nib_core, get_lattice_table, lattice_rank, lattice_unrank, G_DIM

    dev = emb.weight.device
    V, D = emb.weight.shape
    le = iv.LatticeEmbedding(
        V, D, group_size=16, residual=residual, scale2_div=scale2_div,
        weight_dtype=emb.weight.dtype, padding_idx=emb.padding_idx, device=dev,
    )
    table, _ = get_lattice_table(dev)
    ng = D // G_DIM
    err_num = 0.0
    w_num = 0.0

    def encode_rows(Wsub: torch.Tensor):
        # Wsub: (rows, D) float32 on dev -> c1 (rows, ng), s1 fp16 (rows,), optional c2
        rsub = Wsub.shape[0]
        Wg = Wsub.reshape(rsub * ng, G_DIM)
        s = (Wg.pow(2).sum(dim=1).clamp_min(1e-20) / float(target_norm2)).sqrt().clamp_min(1e-20)
        # Fit one scale per ROW across its ng groups via alternating LS (3 iterations)
        s_row = (Wg.reshape(rsub, ng, G_DIM).pow(2).sum(dim=2).mean(dim=1).clamp_min(1e-20) / float(target_norm2)).sqrt().clamp_min(1e-20)
        for _ in range(3):
            t = (Wg.reshape(rsub, ng, G_DIM) / s_row.view(rsub, 1, 1)).reshape(rsub * ng, G_DIM)
            zs = []
            for v0 in range(0, rsub * ng, vec_chunk):
                v1 = min(rsub * ng, v0 + vec_chunk)
                zs.append(_nib_core(t[v0:v1]))
            z = torch.cat(zs, dim=0).reshape(rsub, ng, G_DIM).float()
            s_row = ((Wg.reshape(rsub, ng, G_DIM) * z).sum(dim=(1, 2)) / z.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)).clamp_min(1e-20)
        s1_fp16 = s_row.to(torch.float16)
        # Final codes at fp16-rounded s1 (so decode reproduces exactly what module computes)
        s1 = s1_fp16.float()
        c1_list, c2_list = [], []
        for v0 in range(0, rsub * ng, vec_chunk):
            v1 = min(rsub * ng, v0 + vec_chunk)
            t = (Wg[v0:v1] / s1.repeat_interleave(ng)[v0:v1].view(-1, 1))
            z1 = _nib_core(t)
            c1_list.append(lattice_rank(z1, table))
            if residual:
                s2_tok = s1 / float(scale2_div)
                t2 = (Wg[v0:v1] - s1.repeat_interleave(ng)[v0:v1].view(-1, 1) * z1.float()) / s2_tok.repeat_interleave(ng)[v0:v1].view(-1, 1)
                z2 = _nib_core(t2)
                c2_list.append(lattice_rank(z2, table))
        c1 = torch.cat(c1_list, dim=0).reshape(rsub, ng)
        c2 = torch.cat(c2_list, dim=0).reshape(rsub, ng) if residual else None
        return c1, s1_fp16, c2

    for r0 in range(0, V, row_chunk):
        r1 = min(V, r0 + row_chunk)
        Wsub = emb.weight[r0:r1].detach().float()
        c1, s1, c2 = encode_rows(Wsub)
        le.codes[r0:r1].copy_(c1)
        le.scales[r0:r1].copy_(s1)
        if residual and c2 is not None:
            le.codes2[r0:r1].copy_(c2)
        # Accumulate exact squared reconstruction error on this slice
        s1f = s1.float().view(r1 - r0, 1, 1)
        z1 = lattice_unrank(c1.reshape(-1), table).reshape(r1 - r0, ng, G_DIM).float()
        w_hat = z1 * s1f
        if residual and c2 is not None:
            z2 = lattice_unrank(c2.reshape(-1), table).reshape(r1 - r0, ng, G_DIM).float()
            w_hat = w_hat + z2 * (s1f / float(scale2_div))
        w_hat = w_hat.reshape(r1 - r0, D)
        err_num += float((Wsub - w_hat).pow(2).sum().item())
        w_num += float(Wsub.pow(2).sum().item())
        del Wsub, w_hat

    return le, {"rel_frob_error": float((err_num / max(1e-30, w_num)) ** 0.5)}


import torch  # ensure torch namespace available for module-level imports above


import inspect


def _slice_kwarg(k: str, v: Any, bs: int, s: int, e: int, dev) -> Any:
    if isinstance(v, torch.Tensor):
        t = v if v.device.type == "cuda" else v.to(dev)
        if t.dim() >= 1 and t.shape[0] == bs:
            return t[s:e].to(dev)
        return t.to(dev)
    return v


@torch.no_grad()
def sequential_layer_gptq(
    model: nn.Module,
    batches: Sequence[torch.Tensor],
    target_names: Sequence[str],
    quantize_cb,
    max_calib_tokens: int = 98304,
    micro_batch_tokens: int = 16384,
) -> Dict[str, Any]:
    """Sequential layer-wise GPTQ Hessian collection + quantization.

    For each decoder layer l in order:
      1. Accumulate H on GPU from CURRENT (already quantized previous layers) inputs on unquantized layer l linears.
      2. Call quantize_cb(name, H_cpu, tok_count) to replace target linears in layer l.
      3. Propagate current layer inputs through the NOW-QUANTIZED layer l to form inputs for layer l+1.
    Exact forward kwargs are captured from an initial base-model pass so masks/positions match baseline.
    Non-decoder-layer targets are quantized up-front via global Hessians.
    """
    from .model_utils import find_decoder_layers

    dev = next(model.parameters()).device
    seqs = torch.cat([b for b in batches if b.numel() > 0], dim=0).to(dev)
    t_len = seqs.shape[1]
    n_rows = min(seqs.shape[0], max(1, max_calib_tokens // max(1, t_len)))
    seqs = seqs[:n_rows]
    micro_seqs = max(1, micro_batch_tokens // max(1, t_len))
    mb_ranges = [(s, min(n_rows, s + micro_seqs)) for s in range(0, n_rows, micro_seqs)]

    target_set = set(dict.fromkeys(target_names))
    dec_layers = find_decoder_layers(model)
    layer_spans: Dict[int, List[str]] = {}
    outside_names: List[str] = []
    for n in sorted(target_set):
        owner = None
        for l_idx, lname, lmod in dec_layers:
            if n.startswith(lname + "."):
                owner = l_idx
                break
        if owner is None:
            outside_names.append(n)
        else:
            layer_spans.setdefault(owner, []).append(n)
    for l_idx in layer_spans:
        layer_spans[l_idx].sort()

    reports_extra: Dict[str, Any] = {}

    if outside_names:
        h_out, tok_out = collect_hessians(
            model, [seqs[s:e] for s, e in mb_ranges],
            outside_names, max_tokens=max_calib_tokens, micro_batch_tokens=micro_batch_tokens,
        )
        for n in outside_names:
            tc = tok_out.get(n, 0)
            H_cpu = h_out.get(n) if tc >= max(1024, model.get_submodule(n).in_features // 2) else None
            quantize_cb(n, H_cpu, tc)
        del h_out
        torch.cuda.empty_cache()

    if not layer_spans or not dec_layers:
        return reports_extra

    captured_h0: List[torch.Tensor] = []
    captured_kw: Dict[int, List[Dict[str, Any]]] = {l_idx: [] for l_idx, _, _ in dec_layers}
    handles = []

    def make_pre_hook(l_idx: int, is_first: bool):
        def _detach_to_cpu(v):
            if isinstance(v, torch.Tensor):
                return v.detach().to("cpu", copy=True)
            if isinstance(v, (tuple, list)):
                t = [_detach_to_cpu(x) for x in v]
                return tuple(t) if isinstance(v, tuple) else t
            return v

        def hook(mod, args, kwargs):
            kw_store = {}
            for k, v in kwargs.items():
                if k in ("past_key_values", "past_key_value", "use_cache", "cache"):
                    continue
                if k == "cache_position":
                    continue
                kw_store[k] = _detach_to_cpu(v)
            captured_kw[l_idx].append(kw_store)
            if is_first:
                captured_h0.append(args[0].detach().to("cpu", copy=True))
        return hook

    first_idx = dec_layers[0][0]
    for l_idx, lname, lmod in dec_layers:
        handles.append(lmod.register_forward_pre_hook(make_pre_hook(l_idx, l_idx == first_idx), with_kwargs=True))
    base_mod = getattr(model, "model", model)
    try:
        for s in range(0, n_rows, micro_seqs):
            chunk = seqs[s:s + micro_seqs]
            _ = base_mod(input_ids=chunk, attention_mask=torch.ones_like(chunk), use_cache=False)
            del _
    finally:
        for h in handles:
            h.remove()

    assert len(captured_h0) == len(mb_ranges), f"captured h0 count {len(captured_h0)} != {len(mb_ranges)}"
    kw_gpu: Dict[int, List[Dict[str, Any]]] = {}
    for l_idx, lname, lmod in dec_layers:
        assert len(captured_kw[l_idx]) == len(mb_ranges), f"layer {l_idx} kw count mismatch"
        klist = []
        def _to_dev(v):
            if isinstance(v, torch.Tensor):
                return v.to(dev)
            if isinstance(v, (tuple, list)):
                t = [_to_dev(x) for x in v]
                return tuple(t) if isinstance(v, tuple) else t
            return v

        for mb_i in range(len(mb_ranges)):
            out_kw = {}
            for k, v in captured_kw[l_idx][mb_i].items():
                out_kw[k] = _to_dev(v)
            klist.append(out_kw)
        kw_gpu[l_idx] = klist
    del captured_kw
    torch.cuda.empty_cache()

    h_curr: List[torch.Tensor] = captured_h0
    del captured_h0

    t_seq0 = time.time()
    layer_report = {}
    for l_idx, lname, lmod in dec_layers:
        names_l = layer_spans.get(l_idx, [])
        H_gpu = {n: torch.zeros((model.get_submodule(n).in_features, model.get_submodule(n).in_features),
                               dtype=torch.float32, device=dev) for n in names_l}
        tok_cnt = {n: 0 for n in names_l}
        h_handles = []

        def make_lin_hook(name: str):
            def hook(mod, args):
                x = args[0]
                if x is None or x.numel() == 0:
                    return
                xf = x.detach().reshape(-1, x.shape[-1]).to(dtype=torch.float32)
                if xf.shape[0] > micro_batch_tokens:
                    xf = xf[:: max(1, xf.shape[0] // micro_batch_tokens)]
                torch.addmm(H_gpu[name], xf.T, xf, beta=1.0, alpha=1.0, out=H_gpu[name])
                tok_cnt[name] += int(xf.shape[0])
            return hook

        for n in names_l:
            h_handles.append(model.get_submodule(n).register_forward_pre_hook(make_lin_hook(n)))
        try:
            for mb_i in range(len(mb_ranges)):
                h_mb = h_curr[mb_i].to(dev)
                _ = lmod(h_mb, **kw_gpu[l_idx][mb_i])
                del _, h_mb
        finally:
            for h in h_handles:
                h.remove()

        for n in names_l:
            tc = tok_cnt[n]
            H_cpu = H_gpu[n].cpu() if tc >= max(1024, model.get_submodule(n).in_features // 2) else None
            quantize_cb(n, H_cpu, tc)
        del H_gpu
        torch.cuda.empty_cache()

        next_h = []
        for mb_i in range(len(mb_ranges)):
            h_mb = h_curr[mb_i].to(dev)
            out = lmod(h_mb, **kw_gpu[l_idx][mb_i])
            if isinstance(out, tuple):
                out_t = out[0]
            elif hasattr(out, "last_hidden_state"):
                out_t = out.last_hidden_state
            else:
                out_t = out
            next_h.append(out_t.detach().to("cpu"))
            del out, h_mb
        # Free decoded dense caches of this layer's quantized linears (never needed again downstream)
        for n in names_l:
            mm = model.get_submodule(n)
            if hasattr(mm, "invalidate_cache"):
                mm.invalidate_cache()
        h_curr = next_h
        torch.cuda.empty_cache()
        layer_report[l_idx] = {"n_target_linears": len(names_l), "min_tokens": min(tok_cnt.values()) if tok_cnt else 0}
        if (l_idx + 1) % 4 == 0 or l_idx == dec_layers[-1][0]:
            print(f"[sequential_layer_gptq] {l_idx + 1}/{len(dec_layers)} layers done elapsed={time.time()-t_seq0:.1f}s", flush=True)

    return {"layers": layer_report, "sequential_elapsed_s": time.time() - t_seq0}
