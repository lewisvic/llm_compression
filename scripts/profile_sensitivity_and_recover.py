#!/usr/bin/env python3
"""Mechanistic per-layer/subsystem sensitivity profile & stage_recover benchmark for Qwen3.5-4B.

Runs on GPU 1 ONLY when invoked with CUDA_VISIBLE_DEVICES=1 (maps physical GPU 1 to cuda:0).
Does NOT modify harness/ or scripts/eval_benchmarks.py.
Saves full structured results to /workspace/qwen_compression/results/layer_sensitivity_4b.json.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import re
import sys
import time
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from harness import interventions as iv
from harness import stages as st
from harness.gptq import (
    collect_hessians,
    make_lattice_embedding_module,
)
from harness.lattice import (
    G_DIM,
    R_BOUND,
    _get_fast_ops,
    compute_cholesky_hinv,
    encode_gptq_lattice_groups,
    encode_rtn_row_scale,
    get_lattice_table,
    lattice_unrank,
)
from harness.model_utils import (
    find_decoder_layers,
    find_eligible_linears,
    get_module_by_name,
    set_module_by_name,
)
from harness.pipeline import load_model_for_compression


TEXT_LINEAR_PATTERNS = [
    r"self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
    r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$",
    r"mlp\.(gate_proj|up_proj|down_proj)$",
]

VISUAL_LINEAR_PATTERNS = [
    r"visual\..*attn\.(qkv|proj)$",
    r"visual\..*mlp\.linear_fc[12]$",
]


def _layer_idx_of(name: str) -> Optional[int]:
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def _subsystem_of(name: str) -> Tuple[str, str]:
    """Return (subsystem_group, projection_name)."""
    if ".mlp." in name:
        return "mlp", name.split(".mlp.")[-1]
    if ".linear_attn." in name:
        return "linear_attn", name.split(".linear_attn.")[-1]
    if ".self_attn." in name:
        return "self_attn", name.split(".self_attn.")[-1]
    if "embed_tokens" in name:
        return "embed_tokens", "embed_tokens"
    if "lm_head" in name:
        return "lm_head", "lm_head"
    return "other", name.split(".")[-1]


@torch.no_grad()
def decode_lattice_to_bf16(
    codes1: torch.Tensor,
    scales1: torch.Tensor,
    codes2: Optional[torch.Tensor],
    scale2_div: float,
    out_f: int,
    in_f: int,
    device: torch.device,
) -> Tuple[torch.Tensor, float]:
    """Decode lattice codes to bf16 dense weight on device and return (W_bf16, clip_frac)."""
    table, _ = get_lattice_table(device)
    ng = in_f // G_DIM
    c1 = codes1.to(device)
    s1 = scales1.to(device=device, dtype=torch.float16).float().view(out_f, 1, 1)
    c2 = codes2.to(device) if codes2 is not None else None
    w = torch.empty((out_f, in_f), dtype=torch.bfloat16, device=device)
    rows_chunk = max(1, min(out_f, 32768 // max(1, ng)))
    clipped = 0
    total_groups = out_f * ng
    for r0 in range(0, out_f, rows_chunk):
        r1 = min(out_f, r0 + rows_chunk)
        nr = r1 - r0
        z1 = lattice_unrank(c1[r0:r1].reshape(-1), table=table).reshape(nr, ng, G_DIM)
        n2 = (z1 * z1).sum(dim=-1)
        clipped += int((n2 >= 270).sum().item())
        wf = z1.float() * s1[r0:r1]
        if c2 is not None:
            z2 = lattice_unrank(c2[r0:r1].reshape(-1), table=table).reshape(nr, ng, G_DIM)
            wf = wf + z2.float() * (s1[r0:r1] / float(scale2_div))
        w[r0:r1].copy_(wf.reshape(nr, in_f).to(torch.bfloat16))
    return w, clipped / max(1, total_groups)


@torch.no_grad()
def compute_hessian_metrics(
    W_orig_f32: torch.Tensor,
    W_hat_bf16: torch.Tensor,
    H_dev: torch.Tensor,
    w_norm2: float,
    whw_trace: float,
    tok_count: int,
) -> Dict[str, float]:
    """Compute exact Frobenius & Hessian-weighted output errors."""
    diff = W_orig_f32 - W_hat_bf16.float()
    diff_norm2 = float(diff.pow(2).sum().item())
    rel_frob = math.sqrt(diff_norm2 / max(1e-30, w_norm2))
    # tr(diff @ H @ diff^T) = sum((diff @ H) * diff)
    dh = diff @ H_dev
    err_h = float((dh * diff).sum().item())
    h_rel_mse = err_h / max(1e-30, whw_trace)
    h_rel_l2 = math.sqrt(max(0.0, h_rel_mse))
    h_abs_mse_per_tok = err_h / max(1, tok_count)
    return {
        "rel_frob_err": rel_frob,
        "h_rel_mse": h_rel_mse,
        "h_rel_l2": h_rel_l2,
        "h_abs_mse_per_tok": h_abs_mse_per_tok,
    }


@torch.no_grad()
def fast_gptq_encode_with_w(
    W: torch.Tensor,
    C: torch.Tensor,
    target_norm2: float = 210.0,
    residual: bool = False,
    scale2_div: float = 8.0,
    weight_dtype: torch.dtype = torch.bfloat16,
    superblock: int = 128,
    refit_scale_h: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, float, torch.Tensor]:
    """Exact same algorithm as harness.lattice.encode_gptq_lattice_groups, also returning decoded W_bf16, clip_frac, and Q_int16."""
    out_f, in_f = W.shape
    dev = W.device
    n_groups = in_f // G_DIM
    ops = _get_fast_ops(dev)
    fn_nib = ops["nib"]
    fn_rank = ops["rank"]
    table = ops["table"]

    W3 = W.reshape(out_f, n_groups, G_DIM)
    s_fp = (W3.pow(2).sum(dim=2).mean(dim=1).clamp_min(1e-20) / float(target_norm2)).sqrt().clamp_min(1e-20).float()
    LS_B = 262144
    for rr0 in range(0, out_f, max(1, LS_B // n_groups)):
        rc_ls = max(1, LS_B // n_groups)
        rr1 = min(out_f, rr0 + rc_ls)
        rc = rr1 - rr0
        sub = W3[rr0:rr1]
        sr = s_fp[rr0:rr1].clone()
        for it in range(3):
            flat = (sub / sr.view(rc, 1, 1)).reshape(-1, G_DIM)
            zparts = []
            for v0 in range(0, flat.shape[0], LS_B):
                chunk_t = flat[v0:v0 + LS_B]
                n_pad = LS_B - chunk_t.shape[0]
                if n_pad > 0:
                    chunk_t = torch.cat([chunk_t, torch.zeros(n_pad, G_DIM, device=dev, dtype=chunk_t.dtype)], dim=0)
                zparts.append(fn_nib(chunk_t)[:LS_B - n_pad].clone().float())
            zg = torch.cat(zparts, dim=0).reshape(rc, n_groups, G_DIM)
            sr = ((sub * zg).sum(dim=(1, 2)) / zg.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)).clamp_min(1e-20)
        s_fp[rr0:rr1] = sr
    s1_fp16_all = s_fp.to(torch.float16)

    codes1_all = torch.empty(out_f, n_groups, dtype=torch.int64, device=dev)
    codes2_all = torch.empty(out_f, n_groups, dtype=torch.int64, device=dev) if residual else None
    Cinv = torch.linalg.inv(C).float()
    H_mat = (Cinv @ Cinv.T).float() if refit_scale_h else None

    n_sb = (in_f + superblock - 1) // superblock
    C_cross_pre, C_tail_pre = [], []
    for sb_i in range(n_sb):
        i1 = sb_i * superblock
        i2 = min(in_f, i1 + superblock)
        C_cross_pre.append([C[i1:c0, c0:c0 + G_DIM].contiguous() if c0 > i1 else None for c0 in range(i1, i2, G_DIM)])
        C_tail_pre.append(C[i1:i2, i2:].contiguous() if i2 < in_f else None)
    Cinv_diag_pre = [Cinv[c0:c0 + G_DIM, c0:c0 + G_DIM].contiguous() for c0 in range(0, in_f, G_DIM)]

    Wm = W.clone().float()
    s1 = s1_fp16_all.float()
    s1_col = s1.view(out_f, 1)
    s2_col = (s1 / float(scale2_div)).view(out_f, 1)
    Di = int(round(float(scale2_div)))
    Q_int16 = torch.empty((out_f, in_f), dtype=torch.int16, device=dev)
    Z_eff = torch.empty((out_f, in_f), dtype=torch.float32, device=dev)
    clipped = 0

    for sb_i in range(n_sb):
        i1 = sb_i * superblock
        i2 = min(in_f, i1 + superblock)
        bw = i2 - i1
        Err_blk = torch.zeros(out_f, bw, dtype=torch.float32, device=dev)
        for gl in range(bw // G_DIM):
            l0 = gl * G_DIM
            l1 = l0 + G_DIM
            c0 = i1 + l0
            c1 = c0 + G_DIM
            wg = Wm[:, c0:c1]
            if l0 > 0:
                wg = wg - Err_blk[:, :l0] @ C_cross_pre[sb_i][gl]
            z1 = fn_nib(wg / s1_col).clone()
            clipped += int(((z1 * z1).sum(dim=-1) >= 270).sum().item())
            q1 = s1_col * z1.float()
            if residual:
                z2 = fn_nib((wg - q1) / s2_col).clone()
                q = (q1 + s2_col * z2.float()).to(weight_dtype).float()
                codes2_all[:, c0 // G_DIM] = fn_rank(z2, table)
                Q_int16[:, c0:c1] = (z1 * Di + z2).to(torch.int16)
                Z_eff[:, c0:c1] = z1.float() + z2.float() * (1.0 / float(scale2_div))
            else:
                q = q1.to(weight_dtype).float()
                Q_int16[:, c0:c1] = z1.to(torch.int16)
                Z_eff[:, c0:c1] = z1.float()
            Wm[:, c0:c1].copy_(q)
            Err_blk[:, l0:l1].copy_((wg - q) @ Cinv_diag_pre[c0 // G_DIM])
            codes1_all[:, c0 // G_DIM] = fn_rank(z1, table)
        if i2 < in_f:
            Wm[:, i2:] -= Err_blk @ C_tail_pre[sb_i]

    if refit_scale_h:
        WH = W.float() @ H_mat
        ZH = Z_eff @ H_mat
        s_new = ((WH * Z_eff).sum(dim=1) / (ZH * Z_eff).sum(dim=1).clamp_min(1e-12)).clamp_min(1e-20)
        s1_fp16_all = s_new.to(torch.float16)
        del WH, ZH
    w_bf16 = (Z_eff * s1_fp16_all.float().view(out_f, 1)).to(weight_dtype)
    clip_frac = clipped / max(1, out_f * n_groups)
    del Wm, Err_blk, Z_eff, Cinv, H_mat
    return codes1_all, s1_fp16_all, codes2_all, w_bf16, clip_frac, Q_int16


@torch.no_grad()
def fast_rtn_encode_bf16(
    W_f32: torch.Tensor,
    target_norm2: float = 210.0,
    n_iter: int = 3,
    residual: bool = False,
    scale2_div: float = 8.0,
) -> Tuple[torch.Tensor, float]:
    """Fast compiled RTN row-scale lattice encoding returning decoded bf16 weight & clip_frac."""
    out_f, in_f = W_f32.shape
    ng = in_f // G_DIM
    dev = W_f32.device
    ops = _get_fast_ops(dev)
    fn_nib = ops["nib"]
    LS_B = 262144

    W3 = W_f32.reshape(out_f, ng, G_DIM)
    s = (W3.pow(2).sum(dim=2).mean(dim=1).clamp_min(1e-20) / float(target_norm2)).sqrt().clamp_min(1e-20)

    def nib_flat(flat: torch.Tensor) -> torch.Tensor:
        parts = []
        for v0 in range(0, flat.shape[0], LS_B):
            ch = flat[v0:v0 + LS_B]
            npad = LS_B - ch.shape[0]
            if npad > 0:
                ch = torch.cat([ch, torch.zeros(npad, G_DIM, device=dev, dtype=ch.dtype)], dim=0)
            parts.append(fn_nib(ch)[:LS_B - npad].clone())
        return torch.cat(parts, dim=0)

    for _ in range(n_iter):
        z = nib_flat((W3 / s.view(out_f, 1, 1)).reshape(-1, G_DIM)).reshape(out_f, ng, G_DIM).float()
        s = ((W3 * z).sum(dim=(1, 2)) / z.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)).clamp_min(1e-20)

    s1_f16 = s.to(torch.float16)
    s1 = s1_f16.float()
    z1 = nib_flat((W3 / s1.view(out_f, 1, 1)).reshape(-1, G_DIM)).reshape(out_f, ng, G_DIM)
    clip_frac = float(((z1 * z1).sum(dim=-1) >= 270).float().mean().item())
    wf = z1.float() * s1.view(out_f, 1, 1)
    if residual:
        s2 = s1 / float(scale2_div)
        z2 = nib_flat(((W3 - wf) / s2.view(out_f, 1, 1).clamp_min(1e-20)).reshape(-1, G_DIM)).reshape(out_f, ng, G_DIM)
        wf = wf + z2.float() * s2.view(out_f, 1, 1)
    return wf.reshape(out_f, in_f).to(torch.bfloat16), clip_frac


@torch.no_grad()
def collect_eval_teacher(
    model: nn.Module,
    batches: Sequence[torch.Tensor],
    topk: int = 256,
) -> Dict[str, Any]:
    """Collect teacher top-k logits, full-vocab logsumexp, hidden states, and exact CE/PPL."""
    model.eval()
    dev = next(model.parameters()).device
    lm_head = model.get_output_embeddings()
    box: List[torch.Tensor] = []
    handle = lm_head.register_forward_pre_hook(
        lambda m, a: box.append(a[0].detach().to("cpu", dtype=torch.float16))
    )
    vals_list, idx_list, lse_list, hid_list = [], [], [], []
    ce_sum = 0.0
    ce_tok = 0
    top_mass_sum = 0.0
    top_mass_tok = 0
    try:
        for b in batches:
            bg = b.to(dev)
            box.clear()
            out = model(input_ids=bg, use_cache=False)
            logits = out.logits.float()
            # Next-token CE
            shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
            shift_labels = bg[:, 1:].reshape(-1)
            ce_sum += float(F.cross_entropy(shift_logits, shift_labels, reduction="sum").item())
            ce_tok += int(shift_labels.numel())
            # Top-k probs & full-vocab logsumexp for exact KL (zero offset at identity!)
            lse = torch.logsumexp(logits, dim=-1)  # (B, T)
            vals, idx = torch.topk(logits, k=topk, dim=-1)
            top_probs = (vals - lse.unsqueeze(-1)).exp().sum(dim=-1)
            top_mass_sum += float(top_probs.sum().item())
            top_mass_tok += int(top_probs.numel())
            vals_list.append(vals.to("cpu", dtype=torch.float32))
            idx_list.append(idx.to("cpu", dtype=torch.int32))
            lse_list.append(lse.to("cpu", dtype=torch.float32))
            hid_list.append(box[-1])
            del out, logits, lse
    finally:
        handle.remove()
    ce_nll = ce_sum / max(1, ce_tok)
    return {
        "vals": vals_list,
        "idx": idx_list,
        "lse": lse_list,
        "hid": hid_list,
        "topk": topk,
        "ce_nll": ce_nll,
        "ppl": math.exp(min(ce_nll, 50.0)),
        "top_mass_mean": top_mass_sum / max(1, top_mass_tok),
    }


@torch.no_grad()
def eval_against_teacher(
    model: nn.Module,
    batches: Sequence[torch.Tensor],
    teacher: Dict[str, Any],
) -> Dict[str, float]:
    """Evaluate student model against teacher on held-out batches (exact KL = 0 at identity)."""
    model.eval()
    dev = next(model.parameters()).device
    lm_head = model.get_output_embeddings()
    box: List[torch.Tensor] = []
    handle = lm_head.register_forward_pre_hook(lambda m, a: box.append(a[0].detach()))

    kl_sum = 0.0
    kl_renorm_sum = 0.0
    tok_total = 0
    ce_sum = 0.0
    ce_tok = 0
    agree_sum = 0
    hid_err_sum = 0.0
    hid_ref_sum = 0.0
    try:
        for bi, b in enumerate(batches):
            bg = b.to(dev)
            tv = teacher["vals"][bi].to(dev).float()
            ti = teacher["idx"][bi].to(dev).long()
            tlse = teacher["lse"][bi].to(dev).float()
            th = teacher["hid"][bi].to(dev).float()
            box.clear()
            out = model(input_ids=bg, use_cache=False)
            logits = out.logits.float()

            # Exact next-token CE
            shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
            shift_labels = bg[:, 1:].reshape(-1)
            ce_sum += float(F.cross_entropy(shift_logits, shift_labels, reduction="sum").item())
            ce_tok += int(shift_labels.numel())

            # Exact KL on top-k + tail probability mass (0.0 identically when student == teacher)
            slse = torch.logsumexp(logits, dim=-1)
            s_top_logits = logits.gather(-1, ti)
            log_p_s_top = s_top_logits - slse.unsqueeze(-1)
            log_p_t_top = tv - tlse.unsqueeze(-1)
            p_t_top = log_p_t_top.exp()
            p_s_top = log_p_s_top.exp()
            p_t_tail = (1.0 - p_t_top.sum(dim=-1)).clamp(min=1e-12)
            p_s_tail = (1.0 - p_s_top.sum(dim=-1)).clamp(min=1e-12)
            kl_exact = (p_t_top * (log_p_t_top - log_p_s_top)).sum(dim=-1) + p_t_tail * (p_t_tail.log() - p_s_tail.log())
            kl_sum += float(kl_exact.clamp_min(0.0).sum().item())

            # Renormalized top-k KL (also 0.0 at identity)
            lp_t_r = F.log_softmax(tv, dim=-1)
            lp_s_r = F.log_softmax(s_top_logits, dim=-1)
            kl_r = (lp_t_r.exp() * (lp_t_r - lp_s_r)).sum(dim=-1)
            kl_renorm_sum += float(kl_r.clamp_min(0.0).sum().item())
            tok_total += int(kl_exact.numel())

            # Top-1 agreement with teacher
            s_top1 = logits.argmax(dim=-1)
            agree_sum += int((s_top1 == ti[..., 0]).sum().item())

            # Hidden-state relative MSE
            sh = box[-1].float()
            hid_err_sum += float((sh - th).pow(2).sum().item())
            hid_ref_sum += float(th.pow(2).sum().item())
            del out, logits, slse, s_top_logits
    finally:
        handle.remove()

    ce_nll = ce_sum / max(1, ce_tok)
    return {
        "kl_top256": kl_sum / max(1, tok_total),
        "kl_top256_renorm": kl_renorm_sum / max(1, tok_total),
        "ce_nll": ce_nll,
        "ppl": math.exp(min(ce_nll, 50.0)),
        "delta_ce": ce_nll - teacher["ce_nll"],
        "top1_agree": agree_sum / max(1, tok_total),
        "hid_rel_mse": hid_err_sum / max(1e-30, hid_ref_sum),
    }


def slice_teacher(teacher: Dict[str, Any], n: int) -> Dict[str, Any]:
    return {
        "vals": teacher["vals"][:n],
        "idx": teacher["idx"][:n],
        "lse": teacher["lse"][:n],
        "hid": teacher["hid"][:n],
        "topk": teacher["topk"],
        "ce_nll": teacher["ce_nll"],
        "ppl": teacher["ppl"],
    }


def make_lattice_linear_from_cached(
    orig_lin: nn.Linear,
    c1_cpu: torch.Tensor,
    s1_cpu: torch.Tensor,
    c2_cpu: Optional[torch.Tensor],
    scale2_div: float = 8.0,
) -> iv.LatticeLinear:
    dev = orig_lin.weight.device
    lm = iv.LatticeLinear(
        orig_lin.in_features,
        orig_lin.out_features,
        group_size=16,
        residual=(c2_cpu is not None),
        scale2_div=scale2_div,
        bias=(orig_lin.bias is not None),
        weight_dtype=orig_lin.weight.dtype,
        device=dev,
    )
    with torch.no_grad():
        lm.codes.copy_(c1_cpu.to(dev))
        lm.scales.copy_(s1_cpu.to(dev))
        if c2_cpu is not None:
            lm.codes2.copy_(c2_cpu.to(dev))
        if orig_lin.bias is not None:
            lm.bias.data.copy_(orig_lin.bias.detach())
    lm.invalidate_cache()
    return lm


def verify_fla_active(model: nn.Module, sample_batch: torch.Tensor) -> Dict[str, Any]:
    """Verify whether fla Triton kernels are actually called in forward and backward with checkpointing."""
    import fla
    import fla.ops.gated_delta_rule as fla_gdr
    import torch.utils.checkpoint as ckpt

    info: Dict[str, Any] = {
        "fla_version": getattr(fla, "__version__", "unknown"),
        "forward_fla_calls": 0,
        "backward_succeeded": False,
        "warnings": [],
        "error": None,
    }

    # Wrap fla chunk_gated_delta_rule to count actual invocations
    orig_fn = fla_gdr.chunk_gated_delta_rule
    call_counter = {"n": 0}

    def counting_wrapper(*args, **kwargs):
        call_counter["n"] += 1
        return orig_fn(*args, **kwargs)

    # Also check transformers' kernel dispatch
    import transformers.models.qwen3_5.modeling_qwen3_5 as m35
    # Inspect the first linear_attn layer forward
    layers = find_decoder_layers(model)
    l0 = layers[0][2]

    dev = next(model.parameters()).device
    bg = sample_batch[:2].to(dev)

    # Patch fla_gdr.chunk_gated_delta_rule if transformers resolves dynamically, plus test direct forward+backward
    fla_gdr.chunk_gated_delta_rule = counting_wrapper
    # Enable grad on layer 0 post_attention_layernorm to trigger checkpointed backward through linear_attn
    norm_p = l0.post_attention_layernorm.weight
    in_norm_p = l0.input_layernorm.weight
    for p in model.parameters():
        p.requires_grad_(False)
    norm_p.requires_grad_(True)
    in_norm_p.requires_grad_(True)

    orig_fwd = l0.forward

    def ckpt_fwd(*args, **kwargs):
        if torch.is_grad_enabled() and len(args) > 0 and isinstance(args[0], torch.Tensor) and args[0].requires_grad:
            return ckpt.checkpoint(lambda t: orig_fwd(t, *args[1:], **kwargs), args[0], use_reentrant=False)
        return orig_fwd(*args, **kwargs)

    # Also make layer 1 checkpointed so layer 0 output flows through a checkpointed layer
    l1 = layers[1][2]
    orig_fwd1 = l1.forward

    def ckpt_fwd1(*args, **kwargs):
        if torch.is_grad_enabled() and len(args) > 0 and isinstance(args[0], torch.Tensor) and args[0].requires_grad:
            return ckpt.checkpoint(lambda t: orig_fwd1(t, *args[1:], **kwargs), args[0], use_reentrant=False)
        return orig_fwd1(*args, **kwargs)

    l0.forward = ckpt_fwd
    l1.forward = ckpt_fwd1
    torch.cuda.reset_peak_memory_stats()

    try:
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            torch.cuda.synchronize()
            t0 = time.time()
            out = model(input_ids=bg, use_cache=False)
            loss = out.logits.float().pow(2).mean()
            loss.backward()
            torch.cuda.synchronize()
            dt = time.time() - t0
            info["warnings"] = [f"{w.category.__name__}: {w.message}" for w in wrec]
        info["forward_fla_calls"] = call_counter["n"]
        info["test_fwd_bwd_s"] = dt
        info["in_norm_grad_finite"] = bool(in_norm_p.grad is not None and torch.isfinite(in_norm_p.grad).all().item())
        info["in_norm_grad_norm"] = float(in_norm_p.grad.float().norm().item()) if in_norm_p.grad is not None else 0.0
        info["backward_succeeded"] = info["in_norm_grad_finite"] and info["in_norm_grad_norm"] > 0.0
    except Exception as e:
        info["error"] = repr(e)
    finally:
        fla_gdr.chunk_gated_delta_rule = orig_fn
        l0.forward = orig_fwd
        l1.forward = orig_fwd1
        norm_p.grad = None
        in_norm_p.grad = None
        norm_p.requires_grad_(False)
        in_norm_p.requires_grad_(False)
        torch.cuda.empty_cache()

    # Check whether transformers actually resolved fla's Triton chunk_gated_delta_rule kernel
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa
    except Exception:
        pass
    try:
        import transformers.integrations.hub_kernels as hk
        fn_obj = m35.torch_chunk_gated_delta_rule
        # Inspect kernel dispatch on GPU
        info["gdn_class"] = str(type(l0.linear_attn))
        info["chunk_gdr_obj"] = repr(fn_obj)
        # Check if fla's chunk_gated_delta_rule is registered/resolved by calling the internal resolver or checking attributes
        resolved = None
        for attr in ("func", "_func", "kernel_func", "_kernel_func", "_fn", "fn"):
            if hasattr(fn_obj, attr):
                resolved = getattr(fn_obj, attr)
                info[f"chunk_gdr_{attr}"] = repr(resolved)
        # Also verify fla Triton kernel directly by checking if fla.ops.gated_delta_rule is importable & in sys.modules
        info["fla_ops_loaded_in_sys_modules"] = "fla.ops.gated_delta_rule" in sys.modules
        info["fla_triton_kernels_in_sys_modules"] = [k for k in sys.modules if k.startswith("fla.ops.gated_delta_rule")][:10]
    except Exception:
        pass
    return info


class RowScaleLinearWrapper(nn.Module):
    """Wraps a frozen nn.Linear with a trainable per-row output scale (fp16-rounded in forward)."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.lin = lin
        self.row_scale = nn.Parameter(
            torch.ones(lin.out_features, dtype=torch.float32, device=lin.weight.device)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.lin(x)
        s = self.row_scale.to(torch.float16).to(y.dtype)
        return y * s


class LoRALatticeWrapper(nn.Module):
    """Wraps a LatticeLinear with a lightweight rank-r LoRA adapter (B @ A)."""

    def __init__(self, lat: iv.LatticeLinear, rank: int = 16):
        super().__init__()
        self.lat = lat
        dev = lat.codes.device
        dt = lat.weight_dtype
        self.lora_a = nn.Parameter(torch.empty(rank, lat.in_features, dtype=dt, device=dev))
        self.lora_b = nn.Parameter(torch.zeros(lat.out_features, rank, dtype=dt, device=dev))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lat(x) + F.linear(F.linear(x, self.lora_a), self.lora_b)


def run_extended_recover(
    model: nn.Module,
    input_batches: Sequence[torch.Tensor],
    teacher: Dict[str, Any],
    extra_params: List[torch.Tensor],
    lr_scales: float = 1e-5,
    lr_norms: float = 3e-5,
    lr_extra: float = 1e-4,
    steps: int = 30,
    micro_batch_size: int = 4,
    seed: int = 0,
    pre_q_cpu: Optional[Dict[str, Tuple[torch.Tensor, float]]] = None,
) -> Dict[str, Any]:
    """Run recovery identical to recover_lattice_scales, plus optional extra_params & fast prebuilt Q_int16."""
    import torch.utils.checkpoint as _torch_ckpt

    torch.manual_seed(seed)
    dev = next(model.parameters()).device
    lm_head = model.get_output_embeddings()

    flat_tokens, flat_v, flat_i, flat_h = [], [], [], []
    for b_idx, b in enumerate(input_batches):
        if b_idx >= len(teacher["vals"]):
            break
        bc = b.detach().to("cpu")
        v, ii, hh = teacher["vals"][b_idx], teacher["idx"][b_idx], teacher["hid"][b_idx]
        for s in range(0, bc.shape[0] - micro_batch_size + 1, micro_batch_size):
            flat_tokens.append(bc[s:s + micro_batch_size])
            flat_v.append(v[s:s + micro_batch_size])
            flat_i.append(ii[s:s + micro_batch_size])
            flat_h.append(hh[s:s + micro_batch_size])
    n_micro = len(flat_tokens)

    for p in model.parameters():
        p.requires_grad_(False)

    scale_bufs, scale_params = [], []
    table_t, _ = get_lattice_table(dev)
    for mname, mod in model.named_modules():
        if isinstance(mod, iv.LatticeLinear):
            mod.invalidate_cache()
            # Match wrapper-prefixed name if wrapped in LoRALatticeWrapper
            lookup_name = mname[:-4] if mname.endswith(".lat") else mname
            if pre_q_cpu is not None and lookup_name in pre_q_cpu:
                q_t, actual_sd = pre_q_cpu[lookup_name]
                mod._Q_train = q_t.to(device=dev, non_blocking=True)
                mod._train_scale_div = float(actual_sd)
            else:
                Di = int(round(float(mod.scale2_div)))
                z1 = lattice_unrank(mod.codes.detach().reshape(-1), table=table_t).reshape(mod.out_features, mod.in_features).float()
                if mod.codes2 is not None:
                    z2 = lattice_unrank(mod.codes2.detach().reshape(-1), table=table_t).reshape(mod.out_features, mod.in_features).float()
                    comb = z1 * Di + z2
                    actual_sd = float(Di)
                else:
                    comb = z1
                    actual_sd = 1.0
                q_dtype = torch.int16 if comb.abs().max().item() < 32000 else torch.float16
                mod._Q_train = comb.to(q_dtype).to(device=dev).contiguous()
                mod._train_scale_div = actual_sd
                del z1, comb
            s_fp32 = mod.scales.detach().to(device=dev, dtype=torch.float32).clone()
            mod.scales = s_fp32
            mod.scales.requires_grad_(True)
            scale_bufs.append((mod, mod.scales))
            scale_params.append(mod.scales)

    norm_params = []
    for pname, p in model.named_parameters():
        if "norm" in pname.lower() and p.ndim == 1 and p.is_floating_point():
            p.requires_grad_(True)
            norm_params.append(p)

    for p in extra_params:
        p.requires_grad_(True)

    param_groups = [
        {"params": scale_params, "lr": float(lr_scales)},
        {"params": norm_params, "lr": float(lr_norms)},
    ]
    if extra_params:
        param_groups.append({"params": extra_params, "lr": float(lr_extra)})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.0, eps=1e-8)
    model.eval()

    orig_layer_forwards = []
    for _lidx, _lname, _lmod in find_decoder_layers(model):
        orig_f = _lmod.forward
        orig_layer_forwards.append((_lmod, orig_f))

        def make_ckpt_forward(of):
            def ckpt_forward(*args, **kwargs):
                if torch.is_grad_enabled() and len(args) > 0 and isinstance(args[0], torch.Tensor) and args[0].requires_grad:
                    x_t = args[0]
                    rest_a = args[1:]
                    return _torch_ckpt.checkpoint(
                        lambda t: of(t, *rest_a, **kwargs), x_t, use_reentrant=False
                    )
                return of(*args, **kwargs)
            return ckpt_forward

        _lmod.forward = make_ckpt_forward(orig_f)

    s_hid_box: List[torch.Tensor] = []
    h_handle = lm_head.register_forward_pre_hook(lambda m, a: s_hid_box.append(a[0]))

    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_micro, generator=rng).tolist()
    ptr = 0
    all_params = scale_params + norm_params + extra_params
    hist = []
    step_times = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    try:
        for step in range(int(steps)):
            ts = time.time()
            if ptr >= n_micro:
                perm = torch.randperm(n_micro, generator=rng).tolist()
                ptr = 0
            m_idx = perm[ptr]
            ptr += 1

            tok = flat_tokens[m_idx].to(dev)
            tv = flat_v[m_idx].to(dev).float()
            ti = flat_i[m_idx].to(dev).long()
            th = flat_h[m_idx].to(dev).float()

            opt.zero_grad(set_to_none=True)
            s_hid_box.clear()
            with torch.enable_grad():
                out = model(input_ids=tok, use_cache=False)
                logits = out.logits.float()
                with torch.no_grad():
                    wrong = out.logits.argmax(dim=-1) != ti[..., 0]
                log_p_s_top = F.log_softmax(logits, dim=-1).gather(-1, ti)
                log_p_t_top = F.log_softmax(tv, dim=-1)
                p_t_top = log_p_t_top.exp()
                kl_loss = (p_t_top * (log_p_t_top - log_p_s_top)).sum(dim=-1).mean()
                ce_tok = -log_p_s_top[..., 0]
                pos_w = torch.where(wrong, torch.full_like(ce_tok, 3.0), torch.ones_like(ce_tok))
                ce_loss = (ce_tok * pos_w).sum() / pos_w.sum().clamp_min(1.0)
                sh = s_hid_box[-1].float()
                hid_loss = (sh - th).pow(2).sum(dim=-1).mean() / th.pow(2).sum(dim=-1).mean().clamp_min(1e-8)
                loss = kl_loss + ce_loss + 10.0 * hid_loss
                loss.backward()

            gn = torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            torch.cuda.synchronize()
            step_times.append(time.time() - ts)
            hist.append({
                "step": step,
                "loss": float(loss.detach().cpu()),
                "kl": float(kl_loss.detach().cpu()),
                "ce": float(ce_loss.detach().cpu()),
                "hid_rel": float(hid_loss.detach().cpu()),
                "wrong_frac": float(wrong.float().mean().detach().cpu()),
                "grad_norm": float(gn.detach().cpu()),
            })
            del out, logits, log_p_s_top
    finally:
        h_handle.remove()
        for _lmod, orig_f in orig_layer_forwards:
            _lmod.forward = orig_f
        with torch.no_grad():
            for mod, sbuf in scale_bufs:
                mod._Q_train = None
                mod.scales = sbuf.detach().to(dtype=torch.float16)
                mod.scales.requires_grad_(False)
                mod.invalidate_cache()
        for p in model.parameters():
            p.requires_grad_(False)
        torch.cuda.empty_cache()

    return {
        "steps_run": len(hist),
        "initial": hist[0] if hist else None,
        "final": hist[-1] if hist else None,
        "trajectory": [hist[i] for i in sorted(set([0, 4, 9, 14, 19, 24, len(hist) - 1])) if i < len(hist)],
        "elapsed_s": time.time() - t0,
        "step0_s": step_times[0] if step_times else None,
        "steady_s_per_step": (sum(step_times[1:]) / max(1, len(step_times) - 1)) if len(step_times) > 1 else None,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / (1024 ** 3),
        "n_extra_params": int(sum(p.numel() for p in extra_params)),
    }


def parse_recover_stdout(text: str) -> List[Dict[str, Any]]:
    rows = []
    rx = re.compile(
        r"\[recover\] step (\d+)/(\d+) loss=([0-9.eE+-]+) kl=([0-9.eE+-]+) ce=([0-9.eE+-]+) "
        r"hid_rel=([0-9.eE+-]+) wrong_frac=([0-9.eE+-]+) elapsed=([0-9.eE+-]+)s"
    )
    for line in text.splitlines():
        m = rx.search(line)
        if m:
            rows.append({
                "step": int(m.group(1)) - 1,
                "loss": float(m.group(3)),
                "kl": float(m.group(4)),
                "ce": float(m.group(5)),
                "hid_rel": float(m.group(6)),
                "wrong_frac": float(m.group(7)),
                "elapsed_s": float(m.group(8)),
            })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(REPO_ROOT / "models/Qwen3.5-4B"))
    parser.add_argument("--calib-file", default=str(REPO_ROOT / "data/calib_heldout.pt"))
    parser.add_argument("--output", default=str(REPO_ROOT / "results/layer_sensitivity_4b.json"))
    parser.add_argument("--hessian-tokens", type=int, default=16384)
    parser.add_argument("--recover-steps", type=int, default=30)
    parser.add_argument("--probe-batches", type=int, default=4)
    parser.add_argument("--probe-bs", type=int, default=1)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--skip-recover", action="store_true")
    parser.add_argument("--skip-sensitivity", action="store_true")
    args = parser.parse_args()

    t_global = time.time()
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    dev = torch.device("cuda:0")
    print(f"[init] Using device={dev} ({torch.cuda.get_device_name(0)})", flush=True)

    # 1. Load model (exact baseline-equivalent loader)
    t0 = time.time()
    model = load_model_for_compression(args.model, dtype="bfloat16", device_map="cuda:0", attn_implementation=None)
    model.eval()
    base_acct = st.account_model(model)
    orig_params = base_acct["stored_params"]
    orig_bytes = base_acct["stored_bytes"]
    print(f"[init] Loaded Qwen3.5-4B in {time.time()-t0:.1f}s | orig_params={orig_params:,} orig_bytes={orig_bytes:,}", flush=True)

    # 2. Prepare strictly disjoint calibration splits from data/calib_heldout.pt (1269 x 256)
    calib = torch.load(args.calib_file, weights_only=True)
    assert calib.shape[0] >= 512, f"Expected >=512 sequences, got {calib.shape}"
    seq_len = int(calib.shape[1])

    n_hess_seqs = args.hessian_tokens // seq_len
    hess_batches = [calib[i:i + 8] for i in range(0, n_hess_seqs, 8)]
    rec_batches = [calib[i:i + 8] for i in range(256, 256 + 128, 8)]  # 16 x (8, 256) = 32 microbatches of 4
    val_start = calib.shape[0] - args.val_batches * 4
    val_batches = [calib[i:i + 4] for i in range(val_start, calib.shape[0], 4)]
    probe_batches = [val_batches[i][:args.probe_bs] for i in range(args.probe_batches)]
    print(f"[data] calib={tuple(calib.shape)} | hess={len(hess_batches)}x8 ({n_hess_seqs*seq_len} tok) | "
          f"recover={len(rec_batches)}x8 | val={len(val_batches)}x4 ({len(val_batches)*4*seq_len} tok) | "
          f"probe={len(probe_batches)}x{args.probe_bs} ({len(probe_batches)*args.probe_bs*seq_len} tok)", flush=True)

    # 3. Verify fla forward + backward with checkpointing
    print("[fla] Verifying fla Triton kernel dispatch + checkpointed backward...", flush=True)
    fla_info = verify_fla_active(model, val_batches[0])
    print(f"[fla] Result: {json.dumps(fla_info, indent=2)}", flush=True)

    # 4. Collect teacher targets on val_batches and probe_batches
    t_tea = time.time()
    val_teacher = collect_eval_teacher(model, val_batches, topk=256)
    probe_teacher = collect_eval_teacher(model, probe_batches, topk=256)
    print(f"[teacher] val_ppl={val_teacher['ppl']:.4f} val_ce={val_teacher['ce_nll']:.4f} "
          f"top256_mass={val_teacher['top_mass_mean']:.5f} probe_ppl={probe_teacher['ppl']:.4f} "
          f"({time.time()-t_tea:.1f}s)", flush=True)

    # 5. Collect Hessians for all 200 text linears + lm_head
    text_linears = sorted(
        find_eligible_linears(model, patterns=TEXT_LINEAR_PATTERNS, exclude_patterns=[r"embed_tokens", r"lm_head", r"visual", r"vision"]),
        key=lambda x: x[0],
    )
    text_names = [n for n, _ in text_linears]
    print(f"[hessian] Found {len(text_names)} text linear modules across 32 layers", flush=True)
    th0 = time.time()
    h_cpu, tok_counts = collect_hessians(
        model, hess_batches, text_names + ["lm_head"],
        max_tokens=args.hessian_tokens, micro_batch_tokens=16384, gpu_budget_gb=2.5,
    )
    print(f"[hessian] Collected {len(h_cpu)} Hessians in {time.time()-th0:.1f}s", flush=True)

    # Measure visual tower accounting (bf16 vs 1c RTN)
    visual_linears = find_eligible_linears(model, patterns=VISUAL_LINEAR_PATTERNS, exclude_patterns=[r"embed_tokens", r"lm_head"])
    visual_lin_bytes_bf16 = sum(m.weight.numel() * 2 for _, m in visual_linears if min(m.in_features, m.out_features) >= 256 and m.in_features % 16 == 0)
    visual_lin_bytes_1c = sum(
        m.out_features * (m.in_features // 16) * 8 + m.out_features * 2
        for _, m in visual_linears if min(m.in_features, m.out_features) >= 256 and m.in_features % 16 == 0
    )
    visual_lin_savings_1c = visual_lin_bytes_bf16 - visual_lin_bytes_1c
    print(f"[visual] Compressible visual linears: {len(visual_linears)} | bf16={visual_lin_bytes_bf16/1e6:.1f}MB -> 1c={visual_lin_bytes_1c/1e6:.1f}MB (saves {visual_lin_savings_1c/1e6:.1f}MB = {visual_lin_savings_1c*8/orig_params:.3f} bpp)", flush=True)

    # 6. Quantize all 200 text linears in 4 modes (1c_rtn, 1c_gptq, 2c_rtn, 2c_gptq) + cache 1c_gptq & 2c_gptq on CPU
    print("[quant] Encoding all 200 text linears in 4 modes (1c_rtn, 1c_gptq, 2c_rtn, 2c_gptq)...", flush=True)
    tq0 = time.time()
    module_profiles: Dict[str, Dict[str, Any]] = {}
    orig_weights_cpu: Dict[str, torch.Tensor] = {}
    w1c_cpu: Dict[str, torch.Tensor] = {}
    w2c_cpu: Dict[str, torch.Tensor] = {}
    codes1c_cpu: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    codes2c_cpu: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    q1c_cpu: Dict[str, Tuple[torch.Tensor, float]] = {}
    q2c_cpu: Dict[str, Tuple[torch.Tensor, float]] = {}
    scale2_div_diag: Dict[str, Dict[str, float]] = {}

    for idx_m, (name, lin) in enumerate(text_linears):
        out_f, in_f = lin.out_features, lin.in_features
        W_bf16 = lin.weight.detach()
        orig_weights_cpu[name] = W_bf16.cpu().clone()
        W_f32 = W_bf16.float()
        H_dev = h_cpu[name].to(dev)
        tc = tok_counts[name]
        w_norm2 = float(W_f32.pow(2).sum().item())
        whw_trace = float(((W_f32 @ H_dev) * W_f32).sum().item())
        C = compute_cholesky_hinv(h_cpu[name], dev, damp_pct=0.05)

        # 1c RTN (fast compiled)
        w1_r, clip1_r = fast_rtn_encode_bf16(W_f32, target_norm2=210.0, residual=False)
        m_1c_rtn = compute_hessian_metrics(W_f32, w1_r, H_dev, w_norm2, whw_trace, tc)
        m_1c_rtn["clip_frac"] = clip1_r
        del w1_r

        # 1c GPTQ (refit_scale_h=True) - fast direct return of W_bf16 & Q_int16!
        c1_g, s1_g, _, w1_g, clip1_g, q1_i16 = fast_gptq_encode_with_w(
            W_f32, C, target_norm2=210.0, residual=False, scale2_div=8.0, weight_dtype=torch.bfloat16, refit_scale_h=True
        )
        m_1c_gptq = compute_hessian_metrics(W_f32, w1_g, H_dev, w_norm2, whw_trace, tc)
        m_1c_gptq["clip_frac"] = clip1_g
        s1f = s1_g.float()
        m_1c_gptq["scale_median"] = float(s1f.median().item())
        m_1c_gptq["scale_min"] = float(s1f.min().item())
        m_1c_gptq["scale_max"] = float(s1f.max().item())
        w1c_cpu[name] = w1_g.cpu()
        codes1c_cpu[name] = (c1_g.cpu(), s1_g.cpu())
        if ".mlp." in name:
            q1c_cpu[name] = (q1_i16.cpu(), 1.0)
        del c1_g, s1_g, w1_g, q1_i16

        # 2c RTN (fast compiled)
        w2_r, clip2_r = fast_rtn_encode_bf16(W_f32, target_norm2=210.0, residual=True, scale2_div=8.0)
        m_2c_rtn = compute_hessian_metrics(W_f32, w2_r, H_dev, w_norm2, whw_trace, tc)
        m_2c_rtn["clip_frac"] = clip2_r
        del w2_r

        # 2c GPTQ (refit_scale_h=True)
        c1_g2, s1_g2, c2_g2, w2_g, clip2_g, q2_i16 = fast_gptq_encode_with_w(
            W_f32, C, target_norm2=210.0, residual=True, scale2_div=8.0, weight_dtype=torch.bfloat16, refit_scale_h=True
        )
        m_2c_gptq = compute_hessian_metrics(W_f32, w2_g, H_dev, w_norm2, whw_trace, tc)
        m_2c_gptq["clip_frac"] = clip2_g
        w2c_cpu[name] = w2_g.cpu()
        codes2c_cpu[name] = (c1_g2.cpu(), s1_g2.cpu(), c2_g2.cpu())
        if ".mlp." in name:
            q2c_cpu[name] = (q2_i16.cpu(), 8.0)
        del c1_g2, s1_g2, c2_g2, w2_g, q2_i16

        # Diagnostic on key outlier layers (0, 27 down_proj; 3 self_attn q_proj): scale2_div 8 vs 4 vs 2
        li = _layer_idx_of(name)
        subsys, proj = _subsystem_of(name)
        if name.endswith(("layers.0.mlp.down_proj", "layers.27.mlp.down_proj", "layers.3.self_attn.q_proj", "layers.15.mlp.down_proj")):
            _, _, _, w2_d4, _, _ = fast_gptq_encode_with_w(W_f32, C, target_norm2=210.0, residual=True, scale2_div=4.0, weight_dtype=torch.bfloat16, refit_scale_h=True)
            m_d4 = compute_hessian_metrics(W_f32, w2_d4, H_dev, w_norm2, whw_trace, tc)
            _, _, _, w2_d2, _, _ = fast_gptq_encode_with_w(W_f32, C, target_norm2=210.0, residual=True, scale2_div=2.0, weight_dtype=torch.bfloat16, refit_scale_h=True)
            m_d2 = compute_hessian_metrics(W_f32, w2_d2, H_dev, w_norm2, whw_trace, tc)
            scale2_div_diag[name] = {
                "1c_h_rel_l2": m_1c_gptq["h_rel_l2"],
                "div8_rel_frob": m_2c_gptq["rel_frob_err"],
                "div8_h_rel_l2": m_2c_gptq["h_rel_l2"],
                "div4_rel_frob": m_d4["rel_frob_err"],
                "div4_h_rel_l2": m_d4["h_rel_l2"],
                "div2_rel_frob": m_d2["rel_frob_err"],
                "div2_h_rel_l2": m_d2["h_rel_l2"],
            }
            del w2_d4, w2_d2

        bytes_1c = out_f * (in_f // 16) * 8 + out_f * 2
        bytes_2c = out_f * (in_f // 16) * 16 + out_f * 2
        module_profiles[name] = {
            "layer_idx": li,
            "subsystem": subsys,
            "proj": proj,
            "shape": [out_f, in_f],
            "numel": out_f * in_f,
            "bytes_bf16": out_f * in_f * 2,
            "bytes_1c": bytes_1c,
            "bytes_2c": bytes_2c,
            "delta_bytes_1c_to_2c": bytes_2c - bytes_1c,
            "tok_count": tc,
            "1c_rtn": m_1c_rtn,
            "1c_gptq": m_1c_gptq,
            "2c_rtn": m_2c_rtn,
            "2c_gptq": m_2c_gptq,
        }
        del W_f32, H_dev, C
        if (idx_m + 1) % 25 == 0 or idx_m == len(text_linears) - 1:
            print(f"[quant] {idx_m+1}/{len(text_linears)} modules done ({time.time()-tq0:.1f}s) | "
                  f"last={name} 1c_h_l2={m_1c_gptq['h_rel_l2']:.4f} 2c_h_l2={m_2c_gptq['h_rel_l2']:.4f}", flush=True)

    # Free Hessians except lm_head
    H_lm_cpu = h_cpu.get("lm_head")
    lm_tc = tok_counts.get("lm_head", 1)
    del h_cpu
    torch.cuda.empty_cache()

    # Encode embed_tokens (+ tied lm_head) in 1c and 2c RTN
    print("[quant] Encoding embed_tokens (tied lm_head) 1c and 2c...", flush=True)
    emb_mod = model.get_input_embeddings()
    lm_mod = model.get_output_embeddings()
    emb_orig_cpu = emb_mod.weight.detach().cpu().clone()
    V, D = emb_mod.weight.shape

    # Compute token frequencies on calib_heldout for frequency-weighted embedding error
    tok_freq = torch.bincount(calib.reshape(-1), minlength=V).float()

    embed_profile: Dict[str, Any] = {
        "shape": [V, D],
        "numel": V * D,
        "bytes_bf16": V * D * 2,
        "bytes_1c": V * (D // 16) * 8 + V * 2,
        "bytes_2c": V * (D // 16) * 16 + V * 2,
        "delta_bytes_1c_to_2c": V * (D // 16) * 8,
    }
    embed_w_cpu: Dict[str, torch.Tensor] = {}
    H_lm_dev = H_lm_cpu.to(dev) if H_lm_cpu is not None else None
    for tag, res_flag in [("1c_rtn", False), ("2c_rtn", True)]:
        le, info_e = make_lattice_embedding_module(emb_mod, residual=res_flag, target_norm2=210.0, scale2_div=8.0)
        # Decode full embedding table in chunks to CPU bf16 (1.27GB) for fast swapping & lm_head H-error
        W_hat_cpu = torch.empty((V, D), dtype=torch.bfloat16)
        err_h_sum = 0.0
        ref_h_sum = 0.0
        freq_err_sum = 0.0
        freq_ref_sum = 0.0
        for r0 in range(0, V, 8192):
            r1 = min(V, r0 + 8192)
            ids_r = torch.arange(r0, r1, device=dev)
            wh = le._decode_token_ids(ids_r)
            W_hat_cpu[r0:r1].copy_(wh.cpu())
            wo = emb_orig_cpu[r0:r1].to(dev).float()
            wf = wh.float()
            diff = wo - wf
            if H_lm_dev is not None:
                err_h_sum += float(((diff @ H_lm_dev) * diff).sum().item())
                ref_h_sum += float(((wo @ H_lm_dev) * wo).sum().item())
            tf = tok_freq[r0:r1].to(dev)
            freq_err_sum += float((diff.pow(2).sum(dim=1) * tf).sum().item())
            freq_ref_sum += float((wo.pow(2).sum(dim=1) * tf).sum().item())
        embed_w_cpu[tag] = W_hat_cpu
        h_mse = err_h_sum / max(1e-30, ref_h_sum)
        f_mse = freq_err_sum / max(1e-30, freq_ref_sum)
        embed_profile[tag] = {
            "rel_frob_err": info_e["rel_frob_error"],
            "lm_head_h_rel_mse": h_mse,
            "lm_head_h_rel_l2": math.sqrt(max(0.0, h_mse)),
            "freq_weighted_rel_mse": f_mse,
            "freq_weighted_rel_l2": math.sqrt(max(0.0, f_mse)),
        }
        del le
    del H_lm_dev
    torch.cuda.empty_cache()

    # =========================================================================
    # GOAL 2: Per-layer & per-subsystem end-to-end KL probes + Pareto curves
    # =========================================================================
    layer_kl_profiles: Dict[str, Any] = {}
    embed_kl_profiles: Dict[str, Any] = {}
    pareto_results: Dict[str, Any] = {}

    def swap_weights(mod_to_w_cpu: Dict[str, torch.Tensor]):
        with torch.no_grad():
            for nm, w_cpu in mod_to_w_cpu.items():
                if nm == "embed_tokens":
                    emb_mod.weight.data.copy_(w_cpu.to(dev))
                    if lm_mod.weight.data_ptr() != emb_mod.weight.data_ptr():
                        lm_mod.weight.data.copy_(w_cpu.to(dev))
                else:
                    get_module_by_name(model, nm).weight.data.copy_(w_cpu.to(dev))

    def restore_weights(names: Sequence[str]):
        with torch.no_grad():
            for nm in names:
                if nm == "embed_tokens":
                    emb_mod.weight.data.copy_(emb_orig_cpu.to(dev))
                    if lm_mod.weight.data_ptr() != emb_mod.weight.data_ptr():
                        lm_mod.weight.data.copy_(emb_orig_cpu.to(dev))
                else:
                    get_module_by_name(model, nm).weight.data.copy_(orig_weights_cpu[nm].to(dev))

    if not args.skip_sensitivity:
        print("[probe] Running per-layer & per-subsystem end-to-end KL probes on 4 held-out batches...", flush=True)
        tp0 = time.time()
        layers = find_decoder_layers(model)

        # Probe embed_tokens (+ tied lm_head) 1c vs 2c
        for tag in ("1c_rtn", "2c_rtn"):
            swap_weights({"embed_tokens": embed_w_cpu[tag]})
            embed_kl_profiles[tag] = eval_against_teacher(model, probe_batches, probe_teacher)
            restore_weights(["embed_tokens"])
        print(f"[probe] embed_tokens: 1c KL={embed_kl_profiles['1c_rtn']['kl_top256']:.5f} "
              f"2c KL={embed_kl_profiles['2c_rtn']['kl_top256']:.5f}", flush=True)

        for li, lname, lmod in layers:
            attn_type = "self_attn" if hasattr(lmod, "self_attn") else "linear_attn"
            mlp_names = [f"{lname}.mlp.{p}" for p in ("gate_proj", "up_proj", "down_proj")]
            if attn_type == "self_attn":
                attn_names = [f"{lname}.self_attn.{p}" for p in ("q_proj", "k_proj", "v_proj", "o_proj")]
            else:
                attn_names = [f"{lname}.linear_attn.{p}" for p in ("in_proj_qkv", "in_proj_z", "out_proj")]

            lrec: Dict[str, Any] = {"layer_idx": li, "attn_type": attn_type}

            # Whole MLP 1c & 2c
            swap_weights({n: w1c_cpu[n] for n in mlp_names})
            lrec["mlp_1c"] = eval_against_teacher(model, probe_batches, probe_teacher)
            swap_weights({n: w2c_cpu[n] for n in mlp_names})
            lrec["mlp_2c"] = eval_against_teacher(model, probe_batches, probe_teacher)
            restore_weights(mlp_names)

            # Individual MLP projections (1c)
            for p in ("gate_proj", "up_proj", "down_proj"):
                nm = f"{lname}.mlp.{p}"
                swap_weights({nm: w1c_cpu[nm]})
                lrec[f"mlp_{p}_1c"] = eval_against_teacher(model, probe_batches, probe_teacher)
                restore_weights([nm])

            # Whole Attn 1c & 2c
            swap_weights({n: w1c_cpu[n] for n in attn_names})
            lrec["attn_1c"] = eval_against_teacher(model, probe_batches, probe_teacher)
            swap_weights({n: w2c_cpu[n] for n in attn_names})
            lrec["attn_2c"] = eval_against_teacher(model, probe_batches, probe_teacher)
            restore_weights(attn_names)

            layer_kl_profiles[str(li)] = lrec
            if (li + 1) % 4 == 0 or li == 0:
                print(f"[probe] layer {li:2d} ({attn_type:11s}) | "
                      f"mlp_1c KL={lrec['mlp_1c']['kl_top256']:.5f} mlp_2c KL={lrec['mlp_2c']['kl_top256']:.5f} | "
                      f"attn_1c KL={lrec['attn_1c']['kl_top256']:.5f} attn_2c KL={lrec['attn_2c']['kl_top256']:.5f} | "
                      f"g/u/d_1c=({lrec['mlp_gate_proj_1c']['kl_top256']:.4f},{lrec['mlp_up_proj_1c']['kl_top256']:.4f},{lrec['mlp_down_proj_1c']['kl_top256']:.4f}) "
                      f"elapsed={time.time()-tp0:.1f}s", flush=True)

        # ---------------------------------------------------------------------
        # Compute Pareto-optimal mixed 1c/2c allocations at 4.5, 5.0, 5.5, 6.0 bpp
        # ---------------------------------------------------------------------
        print("[pareto] Computing Pareto-optimal mixed 1c/2c allocation curves...", flush=True)
        # Exact base stored bytes when ALL text linears + embed_tokens are 1-code:
        # Start from orig_bytes, subtract savings of each text linear + embed_tokens (1c)
        text_1c_savings = sum(mp["bytes_bf16"] - mp["bytes_1c"] for mp in module_profiles.values())
        embed_1c_savings = embed_profile["bytes_bf16"] - embed_profile["bytes_1c"]
        base_bytes_vis_bf16 = orig_bytes - text_1c_savings - embed_1c_savings
        base_bytes_vis_1c = base_bytes_vis_bf16 - visual_lin_savings_1c
        print(f"[pareto] All-1c base: vis_1c={base_bytes_vis_1c/1e9:.3f}GB ({base_bytes_vis_1c*8/orig_params:.3f} bpp) | "
              f"vis_bf16={base_bytes_vis_bf16/1e9:.3f}GB ({base_bytes_vis_bf16*8/orig_params:.3f} bpp)", flush=True)

        # Build upgrade items for 3 policies:
        # Policy 1 (module_kl_hybrid):
        #   - MLP: individual gate_proj / up_proj / down_proj (benefit = kl_1c * (1 - h_mse_2c/h_mse_1c))
        #   - Attn: per-layer attn block (benefit = kl(attn_1c) - kl(attn_2c)) OR individual attn projs weighted by H-err
        #   - Embed: embed_tokens (benefit = kl(embed_1c) - kl(embed_2c))
        # Policy 2 (block_kl): whole layer MLP (3 projs), whole layer Attn, or embed_tokens
        # Policy 3 (module_hessian): all 200 individual text linears + embed_tokens ranked by delta_h_rel_mse / delta_bytes

        items_kl_fine: List[Dict[str, Any]] = []
        items_kl_block: List[Dict[str, Any]] = []
        items_hessian: List[Dict[str, Any]] = []

        # Embed item
        emb_kl_gain = max(0.0, embed_kl_profiles["1c_rtn"]["kl_top256"] - embed_kl_profiles["2c_rtn"]["kl_top256"])
        emb_h_gain = max(0.0, embed_profile["1c_rtn"]["lm_head_h_rel_mse"] - embed_profile["2c_rtn"]["lm_head_h_rel_mse"])
        emb_db = embed_profile["delta_bytes_1c_to_2c"]
        items_kl_fine.append({"id": "embed_tokens", "modules": ["embed_tokens"], "delta_bytes": emb_db, "benefit": emb_kl_gain, "score_per_gb": emb_kl_gain / (emb_db / 1e9)})
        items_kl_block.append({"id": "embed_tokens", "modules": ["embed_tokens"], "delta_bytes": emb_db, "benefit": emb_kl_gain, "score_per_gb": emb_kl_gain / (emb_db / 1e9)})
        items_hessian.append({"id": "embed_tokens", "modules": ["embed_tokens"], "delta_bytes": emb_db, "benefit": emb_h_gain, "score_per_gb": emb_h_gain / (emb_db / 1e9)})

        for li, lname, lmod in layers:
            lrec = layer_kl_profiles[str(li)]
            attn_type = lrec["attn_type"]
            mlp_names = [f"{lname}.mlp.{p}" for p in ("gate_proj", "up_proj", "down_proj")]
            if attn_type == "self_attn":
                attn_names = [f"{lname}.self_attn.{p}" for p in ("q_proj", "k_proj", "v_proj", "o_proj")]
            else:
                attn_names = [f"{lname}.linear_attn.{p}" for p in ("in_proj_qkv", "in_proj_z", "out_proj")]

            # Block KL items
            mlp_db = sum(module_profiles[n]["delta_bytes_1c_to_2c"] for n in mlp_names)
            mlp_gain = max(0.0, lrec["mlp_1c"]["kl_top256"] - lrec["mlp_2c"]["kl_top256"])
            items_kl_block.append({
                "id": f"L{li}.mlp", "modules": mlp_names, "delta_bytes": mlp_db,
                "benefit": mlp_gain, "score_per_gb": mlp_gain / (mlp_db / 1e9),
            })
            attn_db = sum(module_profiles[n]["delta_bytes_1c_to_2c"] for n in attn_names)
            attn_gain = max(0.0, lrec["attn_1c"]["kl_top256"] - lrec["attn_2c"]["kl_top256"])
            items_kl_block.append({
                "id": f"L{li}.{attn_type}", "modules": attn_names, "delta_bytes": attn_db,
                "benefit": attn_gain, "score_per_gb": attn_gain / (attn_db / 1e9),
            })

            # Fine KL items: individual MLP projs (using exact per-proj 1c KL scaled by 1 - 2c/1c H-MSE ratio)
            for p in ("gate_proj", "up_proj", "down_proj"):
                nm = f"{lname}.mlp.{p}"
                mp = module_profiles[nm]
                kl_1c_p = lrec[f"mlp_{p}_1c"]["kl_top256"]
                frac_reduced = max(0.0, 1.0 - mp["2c_gptq"]["h_rel_mse"] / max(1e-12, mp["1c_gptq"]["h_rel_mse"]))
                gain_p = kl_1c_p * frac_reduced
                db_p = mp["delta_bytes_1c_to_2c"]
                items_kl_fine.append({
                    "id": f"L{li}.mlp.{p}", "modules": [nm], "delta_bytes": db_p,
                    "benefit": gain_p, "score_per_gb": gain_p / (db_p / 1e9),
                })

            # Fine KL items for attn: distribute attn block KL gain across its projections by their H-MSE reduction
            attn_h_gains = {
                n: max(0.0, module_profiles[n]["1c_gptq"]["h_rel_mse"] - module_profiles[n]["2c_gptq"]["h_rel_mse"])
                for n in attn_names
            }
            tot_ah = sum(attn_h_gains.values()) + 1e-12
            for n in attn_names:
                mp = module_profiles[n]
                db_a = mp["delta_bytes_1c_to_2c"]
                gain_a = attn_gain * (attn_h_gains[n] / tot_ah)
                items_kl_fine.append({
                    "id": f"L{li}.{attn_type}.{mp['proj']}", "modules": [n], "delta_bytes": db_a,
                    "benefit": gain_a, "score_per_gb": gain_a / (db_a / 1e9),
                })

            # Pure Hessian-weighted per-module items
            for n in mlp_names + attn_names:
                mp = module_profiles[n]
                h_gain = max(0.0, mp["1c_gptq"]["h_rel_mse"] - mp["2c_gptq"]["h_rel_mse"])
                db_n = mp["delta_bytes_1c_to_2c"]
                items_hessian.append({
                    "id": f"L{li}.{mp['subsystem']}.{mp['proj']}", "modules": [n], "delta_bytes": db_n,
                    "benefit": h_gain, "score_per_gb": h_gain / (db_n / 1e9),
                })

        def solve_greedy_budget(items: List[Dict[str, Any]], base_bytes: int, target_bpp: float) -> Dict[str, Any]:
            budget_bytes = int(target_bpp * orig_params / 8.0)
            extra_budget = max(0, budget_bytes - base_bytes)
            ranked = sorted(items, key=lambda x: -x["score_per_gb"])
            chosen = []
            used = 0
            for it in ranked:
                if used + it["delta_bytes"] <= extra_budget:
                    chosen.append(it)
                    used += it["delta_bytes"]
            actual_bytes = base_bytes + used
            chosen_modules = [m for it in chosen for m in it["modules"]]
            # Summarize counts by subsystem
            sub_counts: Dict[str, int] = {}
            for m in chosen_modules:
                s, p = _subsystem_of(m)
                key = f"{s}.{p}" if s != p else s
                sub_counts[key] = sub_counts.get(key, 0) + 1
            return {
                "target_bpp": target_bpp,
                "actual_bytes": actual_bytes,
                "actual_bpp": actual_bytes * 8.0 / orig_params,
                "compression_ratio_bytes": orig_bytes / actual_bytes,
                "n_items_upgraded": len(chosen),
                "n_modules_upgraded": len(chosen_modules),
                "predicted_benefit_sum": sum(it["benefit"] for it in chosen),
                "upgraded_counts_by_proj": sub_counts,
                "upgraded_ids": [it["id"] for it in chosen],
                "upgraded_modules": chosen_modules,
            }

        target_bpps = [4.5, 5.0, 5.5, 6.0]
        pareto_results = {
            "base_all_1c_visual_1c_bytes": base_bytes_vis_1c,
            "base_all_1c_visual_1c_bpp": base_bytes_vis_1c * 8.0 / orig_params,
            "base_all_1c_visual_bf16_bytes": base_bytes_vis_bf16,
            "base_all_1c_visual_bf16_bpp": base_bytes_vis_bf16 * 8.0 / orig_params,
            "top20_kl_fine_efficiency": [
                {"id": x["id"], "score_per_gb": x["score_per_gb"], "benefit": x["benefit"], "delta_mb": x["delta_bytes"] / 1e6}
                for x in sorted(items_kl_fine, key=lambda x: -x["score_per_gb"])[:20]
            ],
            "top20_kl_block_efficiency": [
                {"id": x["id"], "score_per_gb": x["score_per_gb"], "benefit": x["benefit"], "delta_mb": x["delta_bytes"] / 1e6}
                for x in sorted(items_kl_block, key=lambda x: -x["score_per_gb"])[:20]
            ],
            "allocations_visual_1c": {},
            "allocations_visual_bf16": {},
            "end_to_end_validation_val16k": {},
        }

        for pname, pitems in [("kl_fine", items_kl_fine), ("kl_block", items_kl_block), ("hessian_fine", items_hessian)]:
            pareto_results["allocations_visual_1c"][pname] = {
                str(b): solve_greedy_budget(pitems, base_bytes_vis_1c, b) for b in target_bpps
            }
            pareto_results["allocations_visual_bf16"][pname] = {
                str(b): solve_greedy_budget(pitems, base_bytes_vis_bf16, b) for b in [5.0, 5.5, 6.0]
            }

        # End-to-end validation of actual full-model mixed 1c/2c configs on held-out val_batches (16,384 tokens)!
        print("[pareto] Validating full-model mixed 1c/2c configs on 16,384 held-out val tokens...", flush=True)

        def eval_full_mixed_config(upgrade_modules: Sequence[str], label: str, actual_bpp: float):
            up_set = set(upgrade_modules)
            # Load all text linears (2c if in up_set else 1c) + embed (2c if in up_set else 1c)
            wmap = {n: (w2c_cpu[n] if n in up_set else w1c_cpu[n]) for n in text_names}
            wmap["embed_tokens"] = embed_w_cpu["2c_rtn" if "embed_tokens" in up_set else "1c_rtn"]
            swap_weights(wmap)
            metrics = eval_against_teacher(model, val_batches, val_teacher)
            metrics["actual_bpp_vis1c"] = actual_bpp
            metrics["n_2c_modules"] = len(up_set)
            pareto_results["end_to_end_validation_val16k"][label] = metrics
            print(f"[val16k] {label:32s} | bpp(v1c)={actual_bpp:.3f} | KL={metrics['kl_top256']:.5f} "
                  f"PPL={metrics['ppl']:.4f} (dCE=+{metrics['delta_ce']:.4f}) agree={metrics['top1_agree']:.4f}", flush=True)

        # Baselines: all-1c, all-2c, heuristic r1 (down_proj 2c + embed 2c)
        eval_full_mixed_config([], "all_1c_text_and_embed", base_bytes_vis_1c * 8.0 / orig_params)
        eval_full_mixed_config(text_names + ["embed_tokens"], "all_2c_text_and_embed",
                               (base_bytes_vis_1c + sum(mp["delta_bytes_1c_to_2c"] for mp in module_profiles.values()) + emb_db) * 8.0 / orig_params)
        r1_heur_mods = [n for n in text_names if n.endswith(".mlp.down_proj")] + ["embed_tokens"]
        r1_heur_bytes = base_bytes_vis_1c + sum(module_profiles[n]["delta_bytes_1c_to_2c"] for n in text_names if n.endswith(".mlp.down_proj")) + emb_db
        eval_full_mixed_config(r1_heur_mods, "heuristic_down2c_emb2c", r1_heur_bytes * 8.0 / orig_params)

        # Validate kl_fine, kl_block, hessian_fine at 4.5, 5.0, 5.5, 6.0 bpp (visual_1c base)
        for pname in ("kl_fine", "kl_block", "hessian_fine"):
            for b in target_bpps:
                alloc = pareto_results["allocations_visual_1c"][pname][str(b)]
                eval_full_mixed_config(alloc["upgraded_modules"], f"{pname}_v1c_{b:.1f}bpp", alloc["actual_bpp"])

        # Restore full original bf16 model before Goal 1!
        restore_weights(text_names + ["embed_tokens"])
        sanity = eval_against_teacher(model, probe_batches[:1], slice_teacher(probe_teacher, 1))
        assert sanity["kl_top256"] < 1e-4 and sanity["hid_rel_mse"] < 1e-6, f"Restore sanity failed: {sanity}"
        print(f"[pareto] Model cleanly restored to exact bf16 baseline (kl={sanity['kl_top256']:.2e}, hid_mse={sanity['hid_rel_mse']:.2e}).", flush=True)

        # Free decoded bf16 caches on CPU if not needed anymore (keep orig_weights_cpu & codes1c/2c_cpu & embed_w_cpu)
        del w1c_cpu, w2c_cpu
        gc.collect()

    def write_output_json(recover_res: Dict[str, Any]):
        subsys_summary: Dict[str, Any] = {}
        for key_fn in (
            lambda mp: mp["subsystem"],
            lambda mp: f"{mp['subsystem']}.{mp['proj']}",
        ):
            groups: Dict[str, List[Dict[str, Any]]] = {}
            for mp in module_profiles.values():
                groups.setdefault(key_fn(mp), []).append(mp)
            for gname, mps in groups.items():
                subsys_summary[gname] = {
                    "count": len(mps),
                    "total_numel": sum(x["numel"] for x in mps),
                    "mean_1c_rtn_h_l2": sum(x["1c_rtn"]["h_rel_l2"] for x in mps) / len(mps),
                    "mean_1c_gptq_h_l2": sum(x["1c_gptq"]["h_rel_l2"] for x in mps) / len(mps),
                    "mean_2c_rtn_h_l2": sum(x["2c_rtn"]["h_rel_l2"] for x in mps) / len(mps),
                    "mean_2c_gptq_h_l2": sum(x["2c_gptq"]["h_rel_l2"] for x in mps) / len(mps),
                    "mean_1c_gptq_frob": sum(x["1c_gptq"]["rel_frob_err"] for x in mps) / len(mps),
                    "mean_2c_gptq_frob": sum(x["2c_gptq"]["rel_frob_err"] for x in mps) / len(mps),
                    "mean_1c_gptq_clip_frac": sum(x["1c_gptq"]["clip_frac"] for x in mps) / len(mps),
                    "median_1c_scale": sorted(x["1c_gptq"]["scale_median"] for x in mps)[len(mps) // 2],
                }
        out_payload = {
            "metadata": {
                "model": args.model,
                "gpu": torch.cuda.get_device_name(0),
                "orig_params": orig_params,
                "orig_bytes": orig_bytes,
                "hessian_tokens": args.hessian_tokens,
                "val_tokens": len(val_batches) * 4 * seq_len,
                "probe_tokens": len(probe_batches) * 4 * seq_len,
                "val_teacher_ppl": val_teacher["ppl"],
                "val_teacher_ce_nll": val_teacher["ce_nll"],
                "val_teacher_top256_mass": val_teacher["top_mass_mean"],
                "probe_teacher_ppl": probe_teacher["ppl"],
                "visual_lin_bytes_bf16": visual_lin_bytes_bf16,
                "visual_lin_bytes_1c": visual_lin_bytes_1c,
                "total_elapsed_s": time.time() - t_global,
            },
            "fla_verification": fla_info,
            "subsystem_summary": subsys_summary,
            "scale2_div_diagnostic": scale2_div_diag,
            "embed_tokens_profile": {
                **embed_profile,
                "end_to_end_probe_kl": embed_kl_profiles,
            },
            "layer_kl_profiles": layer_kl_profiles,
            "module_profiles": module_profiles,
            "pareto_analysis": pareto_results,
            "stage_recover_benchmark": recover_res,
        }
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_payload, indent=2) + "\n")
        print(f"[save] Wrote {out_path} (recover_done={bool(recover_res)}, elapsed={time.time()-t_global:.1f}s)", flush=True)

    # Checkpoint Goal 2 sensitivity & Pareto results immediately!
    write_output_json({})

    # =========================================================================
    # GOAL 1: stage_recover benchmark with fla active on real calib_heldout.pt
    # =========================================================================
    recover_results: Dict[str, Any] = {}
    if not args.skip_recover:
        print("\n[recover-bench] Starting Goal 1: stage_recover verification & sweeps on GPU 1...", flush=True)
        # Collect recovery teacher using the exact harness function!
        t_rt = time.time()
        rec_teacher = iv.collect_recovery_teacher(model, rec_batches, topk=256)
        rec_teacher_s = time.time() - t_rt
        print(f"[recover-bench] collect_recovery_teacher on {len(rec_batches)}x8 batches took {rec_teacher_s:.1f}s", flush=True)

        # Save original norms on CPU so we can reset cleanly between every run
        orig_norms_cpu = {
            pname: p.detach().cpu().clone()
            for pname, p in model.named_parameters()
            if "norm" in pname.lower() and p.ndim == 1 and p.is_floating_point()
        }

        def restore_norms():
            with torch.no_grad():
                for pname, p in model.named_parameters():
                    if pname in orig_norms_cpu:
                        p.data.copy_(orig_norms_cpu[pname].to(p.device))

        mlp_names_all = [n for n in text_names if ".mlp." in n]

        def install_lattice_modules(target_map: Dict[str, bool]):
            """Replace named nn.Linear modules with LatticeLinear WITHOUT retaining old GPU weights."""
            for n, is_2c in target_map.items():
                cur = get_module_by_name(model, n)
                in_f, out_f = int(cur.in_features), int(cur.out_features)
                has_bias = cur.bias is not None
                bias_cpu = cur.bias.detach().cpu() if has_bias else None
                lm = iv.LatticeLinear(
                    in_f, out_f, group_size=16, residual=is_2c, scale2_div=8.0,
                    bias=has_bias, weight_dtype=torch.bfloat16, device=dev,
                )
                with torch.no_grad():
                    if is_2c:
                        c1, s1, c2 = codes2c_cpu[n]
                        lm.codes.copy_(c1.to(dev))
                        lm.scales.copy_(s1.to(dev))
                        lm.codes2.copy_(c2.to(dev))
                    else:
                        c1, s1 = codes1c_cpu[n]
                        lm.codes.copy_(c1.to(dev))
                        lm.scales.copy_(s1.to(dev))
                    if bias_cpu is not None:
                        lm.bias.data.copy_(bias_cpu.to(dev))
                lm.invalidate_cache()
                set_module_by_name(model, n, lm)
                del cur
            gc.collect()
            torch.cuda.empty_cache()

        def restore_bf16_linears(names: Sequence[str]):
            """Restore exact original bf16 nn.Linear modules from orig_weights_cpu."""
            for n in names:
                cur = get_module_by_name(model, n)
                w_cpu = orig_weights_cpu[n]
                out_f, in_f = w_cpu.shape
                has_bias = getattr(cur, "bias", None) is not None
                bias_cpu = cur.bias.detach().cpu() if has_bias else None
                lin = nn.Linear(in_f, out_f, bias=has_bias, dtype=torch.bfloat16, device=dev)
                with torch.no_grad():
                    lin.weight.copy_(w_cpu.to(dev))
                    if bias_cpu is not None:
                        lin.bias.copy_(bias_cpu.to(dev))
                set_module_by_name(model, n, lin)
                del cur
            restore_norms()
            gc.collect()
            torch.cuda.empty_cache()

        def reset_lattice_scales(target_map: Dict[str, bool]):
            with torch.no_grad():
                for n, is_2c in target_map.items():
                    lm = get_module_by_name(model, n)
                    s1 = codes2c_cpu[n][1] if is_2c else codes1c_cpu[n][1]
                    lm.scales.copy_(s1.to(lm.scales.device))
                    lm.invalidate_cache()
            restore_norms()

        # --- Experiment 1A: 1-code MLP GPTQ + stage_recover LR sweep ---
        print("[recover-bench] Installing 1-code GPTQ LatticeLinear on all 96 MLP projections (freeing orig GPU weights)...", flush=True)
        mlp_1c_map = {n: False for n in mlp_names_all}
        install_lattice_modules(mlp_1c_map)
        print(f"[recover-bench] Post-install allocated VRAM: {torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)
        before_1c = eval_against_teacher(model, val_batches, val_teacher)
        print(f"[recover-bench] 1c-MLP BEFORE recover: KL={before_1c['kl_top256']:.5f} PPL={before_1c['ppl']:.4f} "
              f"(dCE=+{before_1c['delta_ce']:.4f}) agree={before_1c['top1_agree']:.4f} hid_mse={before_1c['hid_rel_mse']:.5f}", flush=True)

        runs_1c: Dict[str, Any] = {"before_val": before_1c, "lr_sweep": {}}
        # Run 1 real unmodified st.stage_recover call at lr=1e-5 to measure exact harness setup + step speed + VRAM,
        # and use identical prebuilt-Q run_extended_recover (0s unrank setup!) for the remaining LRs in the sweep.
        for lr_s in (3e-4, 1e-4, 1e-5, 3e-6):
            reset_lattice_scales(mlp_1c_map)
            lr_n = 1e-4 if lr_s >= 3e-5 else 3e-5
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            if abs(lr_s - 1e-5) < 1e-12:
                buf = io.StringIO()
                t_run = time.time()
                with warnings.catch_warnings(record=True) as wrec:
                    warnings.simplefilter("always")
                    with redirect_stdout(buf):
                        rep = st.stage_recover(
                            model, rec_batches,
                            cfg={
                                "steps": args.recover_steps,
                                "micro_batch_size": 4,
                                "lr_scales": lr_s,
                                "lr_norms": lr_n,
                                "train_norms": True,
                                "w_kl": 1.0,
                                "w_ce": 1.0,
                                "w_hid": 1.0,
                                "wrong_weight": 3.0,
                                "grad_clip": 1.0,
                                "seed": 0,
                            },
                            context={"recovery_teacher": rec_teacher},
                        )
                run_elapsed = time.time() - t_run
                peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                peak_res_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)
                parsed_steps = parse_recover_stdout(buf.getvalue())
                steady_s = None
                if len(parsed_steps) >= 2:
                    dt_steps = parsed_steps[-1]["elapsed_s"] - parsed_steps[0]["elapsed_s"]
                    dn_steps = parsed_steps[-1]["step"] - parsed_steps[0]["step"]
                    if dn_steps > 0:
                        steady_s = dt_steps / dn_steps
                warn_list = list(dict.fromkeys(f"{w.category.__name__}: {w.message}" for w in wrec))
                runner_kind = "harness_stage_recover"
            else:
                rep = run_extended_recover(
                    model, rec_batches, rec_teacher, extra_params=[],
                    lr_scales=lr_s, lr_norms=lr_n, steps=args.recover_steps,
                    micro_batch_size=4, seed=0, pre_q_cpu=q1c_cpu,
                )
                run_elapsed = rep["elapsed_s"]
                peak_vram_gb = rep["peak_vram_gb"]
                peak_res_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)
                parsed_steps = rep["trajectory"]
                steady_s = rep["steady_s_per_step"]
                warn_list = []
                runner_kind = "prebuilt_q_equivalent"

            after_val = eval_against_teacher(model, val_batches, val_teacher)
            runs_1c["lr_sweep"][str(lr_s)] = {
                "runner": runner_kind,
                "lr_scales": lr_s,
                "lr_norms": lr_n,
                "steps_run": rep.get("steps_run"),
                "elapsed_s": rep.get("elapsed_s", run_elapsed),
                "avg_s_per_step": run_elapsed / max(1, rep.get("steps_run", 1)),
                "steady_s_per_step": steady_s,
                "peak_vram_allocated_gb": peak_vram_gb,
                "peak_vram_reserved_gb": peak_res_gb,
                "train_initial": rep.get("initial"),
                "train_final": rep.get("final"),
                "train_logged_steps": parsed_steps,
                "after_val": after_val,
                "val_kl_reduction_pct": (1.0 - after_val["kl_top256"] / max(1e-12, before_1c["kl_top256"])) * 100.0,
                "val_delta_ce_reduction_pct": (1.0 - after_val["delta_ce"] / max(1e-12, before_1c["delta_ce"])) * 100.0,
                "warnings": warn_list,
            }
            print(f"[recover-1c] lr={lr_s:.0e} ({runner_kind}) | {run_elapsed:.1f}s (steady={steady_s or 0:.2f}s/step) "
                  f"peak={peak_vram_gb:.2f}GB | train loss {rep['initial']['loss']:.3f}->{rep['final']['loss']:.3f} | "
                  f"VAL KL {before_1c['kl_top256']:.4f}->{after_val['kl_top256']:.4f} ({runs_1c['lr_sweep'][str(lr_s)]['val_kl_reduction_pct']:+.1f}%) "
                  f"PPL {before_1c['ppl']:.3f}->{after_val['ppl']:.3f} agree {before_1c['top1_agree']:.3f}->{after_val['top1_agree']:.3f} "
                  f"hid_mse {before_1c['hid_rel_mse']:.4f}->{after_val['hid_rel_mse']:.4f}", flush=True)

        best_1c_lr_key = min(runs_1c["lr_sweep"].keys(), key=lambda k: runs_1c["lr_sweep"][k]["after_val"]["kl_top256"])
        best_1c_lr = float(best_1c_lr_key)
        best_1c_lr_n = runs_1c["lr_sweep"][best_1c_lr_key]["lr_norms"]
        print(f"[recover-bench] Best 1c-MLP lr_scales={best_1c_lr:.0e} (lr_norms={best_1c_lr_n:.0e})", flush=True)

        # --- Experiment 1C: Extra DoFs on 1-code MLP (attn row scales vs rank-16 MLP down_proj LoRA) ---
        reset_lattice_scales(mlp_1c_map)
        attn_names_all = [n for n in text_names if ".linear_attn." in n or ".self_attn." in n]
        attn_scale_params = []
        for n in attn_names_all:
            lin = get_module_by_name(model, n)
            wrap = RowScaleLinearWrapper(lin)
            set_module_by_name(model, n, wrap)
            attn_scale_params.append(wrap.row_scale)

        ext_attn_rep = run_extended_recover(
            model, rec_batches, rec_teacher, extra_params=attn_scale_params,
            lr_scales=best_1c_lr, lr_norms=best_1c_lr_n, lr_extra=1e-4,
            steps=args.recover_steps, micro_batch_size=4, seed=0, pre_q_cpu=q1c_cpu,
        )
        ext_attn_val = eval_against_teacher(model, val_batches, val_teacher)
        ext_attn_rep["after_val"] = ext_attn_val
        ext_attn_rep["val_kl_reduction_pct"] = (1.0 - ext_attn_val["kl_top256"] / max(1e-12, before_1c["kl_top256"])) * 100.0
        print(f"[recover-1c + attn_scales] {ext_attn_rep['elapsed_s']:.1f}s ({ext_attn_rep['steady_s_per_step']:.2f}s/step) "
              f"peak={ext_attn_rep['peak_vram_gb']:.2f}GB | VAL KL {before_1c['kl_top256']:.4f}->{ext_attn_val['kl_top256']:.4f} "
              f"({ext_attn_rep['val_kl_reduction_pct']:+.1f}%) PPL {before_1c['ppl']:.3f}->{ext_attn_val['ppl']:.3f} "
              f"agree {ext_attn_val['top1_agree']:.3f} hid_mse {ext_attn_val['hid_rel_mse']:.4f}", flush=True)

        for n in attn_names_all:
            wrap = get_module_by_name(model, n)
            set_module_by_name(model, n, wrap.lin)
        del attn_scale_params
        torch.cuda.empty_cache()

        reset_lattice_scales(mlp_1c_map)
        down_names = [n for n in mlp_names_all if n.endswith(".down_proj")]
        lora_params = []
        for n in down_names:
            lat = get_module_by_name(model, n)
            w = LoRALatticeWrapper(lat, rank=16)
            set_module_by_name(model, n, w)
            lora_params.extend([w.lora_a, w.lora_b])

        ext_lora_rep = run_extended_recover(
            model, rec_batches, rec_teacher, extra_params=lora_params,
            lr_scales=best_1c_lr, lr_norms=best_1c_lr_n, lr_extra=1e-4,
            steps=args.recover_steps, micro_batch_size=4, seed=0, pre_q_cpu=q1c_cpu,
        )
        ext_lora_val = eval_against_teacher(model, val_batches, val_teacher)
        ext_lora_rep["after_val"] = ext_lora_val
        ext_lora_rep["val_kl_reduction_pct"] = (1.0 - ext_lora_val["kl_top256"] / max(1e-12, before_1c["kl_top256"])) * 100.0
        ext_lora_rep["extra_bytes_bf16"] = ext_lora_rep["n_extra_params"] * 2
        ext_lora_rep["extra_bpp"] = ext_lora_rep["n_extra_params"] * 16.0 / orig_params
        print(f"[recover-1c + down_lora_r16] {ext_lora_rep['elapsed_s']:.1f}s ({ext_lora_rep['steady_s_per_step']:.2f}s/step) "
              f"peak={ext_lora_rep['peak_vram_gb']:.2f}GB (+{ext_lora_rep['extra_bytes_bf16']/1e6:.2f}MB = +{ext_lora_rep['extra_bpp']:.4f} bpp) | "
              f"VAL KL {before_1c['kl_top256']:.4f}->{ext_lora_val['kl_top256']:.4f} ({ext_lora_rep['val_kl_reduction_pct']:+.1f}%) "
              f"PPL {before_1c['ppl']:.3f}->{ext_lora_val['ppl']:.3f} agree {ext_lora_val['top1_agree']:.3f} "
              f"hid_mse {ext_lora_val['hid_rel_mse']:.4f}", flush=True)

        for n in down_names:
            w = get_module_by_name(model, n)
            set_module_by_name(model, n, w.lat)
        del lora_params
        gc.collect()
        torch.cuda.empty_cache()

        # --- Experiment 1B: 2-code MLP GPTQ + stage_recover (prebuilt Q, fast!) ---
        print("[recover-bench] Installing 2-code GPTQ LatticeLinear on all 96 MLP projections...", flush=True)
        mlp_2c_map = {n: True for n in mlp_names_all}
        install_lattice_modules(mlp_2c_map)
        print(f"[recover-bench] Post-install 2c-MLP allocated VRAM: {torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)
        before_2c = eval_against_teacher(model, val_batches, val_teacher)
        print(f"[recover-bench] 2c-MLP BEFORE recover: KL={before_2c['kl_top256']:.5f} PPL={before_2c['ppl']:.4f} "
              f"(dCE=+{before_2c['delta_ce']:.4f}) agree={before_2c['top1_agree']:.4f} hid_mse={before_2c['hid_rel_mse']:.5f}", flush=True)

        runs_2c: Dict[str, Any] = {"before_val": before_2c, "lr_sweep": {}}
        for lr_s in sorted(set([best_1c_lr, 1e-5, 3e-6]), reverse=True)[:2]:
            reset_lattice_scales(mlp_2c_map)
            lr_n = 1e-4 if lr_s >= 3e-5 else 3e-5
            rep = run_extended_recover(
                model, rec_batches, rec_teacher, extra_params=[],
                lr_scales=lr_s, lr_norms=lr_n, steps=args.recover_steps,
                micro_batch_size=4, seed=0, pre_q_cpu=q2c_cpu,
            )
            after_val = eval_against_teacher(model, val_batches, val_teacher)
            runs_2c["lr_sweep"][str(lr_s)] = {
                "lr_scales": lr_s,
                "lr_norms": lr_n,
                "steps_run": rep["steps_run"],
                "elapsed_s": rep["elapsed_s"],
                "steady_s_per_step": rep["steady_s_per_step"],
                "peak_vram_allocated_gb": rep["peak_vram_gb"],
                "train_initial": rep["initial"],
                "train_final": rep["final"],
                "train_logged_steps": rep["trajectory"],
                "after_val": after_val,
                "val_kl_reduction_pct": (1.0 - after_val["kl_top256"] / max(1e-12, before_2c["kl_top256"])) * 100.0,
                "val_delta_ce_reduction_pct": (1.0 - after_val["delta_ce"] / max(1e-12, before_2c["delta_ce"])) * 100.0,
            }
            print(f"[recover-2c] lr={lr_s:.0e} | {rep['elapsed_s']:.1f}s (steady={rep['steady_s_per_step']:.2f}s/step) "
                  f"peak={rep['peak_vram_gb']:.2f}GB | VAL KL {before_2c['kl_top256']:.4f}->{after_val['kl_top256']:.4f} "
                  f"({runs_2c['lr_sweep'][str(lr_s)]['val_kl_reduction_pct']:+.1f}%) PPL {before_2c['ppl']:.3f}->{after_val['ppl']:.3f} "
                  f"agree {after_val['top1_agree']:.3f} hid_mse {after_val['hid_rel_mse']:.4f}", flush=True)

        recover_results = {
            "collect_teacher_elapsed_s": rec_teacher_s,
            "mlp_1c_gptq": runs_1c,
            "mlp_1c_plus_attn_scales": ext_attn_rep,
            "mlp_1c_plus_down_lora_r16": ext_lora_rep,
            "mlp_2c_gptq": runs_2c,
            "note_full_model_vram": (
                "Full 200-module recover pre-materializes 7.13GB Q_int16 + ~3GB codes + 1.27GB embed + 0.67GB visual + "
                "~2GB fp32 full-vocab log_softmax (970MiB chunk) + checkpointed acts (~15.5-17GB without leaked orig weights; "
                "use micro_batch_size=2 if tight on 24GB)."
            ),
        }
        write_output_json(recover_results)

    print(f"\n[done] Completed all profiling in {time.time()-t_global:.1f}s", flush=True)


if __name__ == "__main__":
    main()
