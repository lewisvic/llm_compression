#!/usr/bin/env python
"""Ultra-fast continuous-batching thinking-mode evaluator for Qwen3.5 models.

Designed for single-GPU (e.g. RTX 3090 24GB) evaluation of Qwen3.5-4B / 9B and
compressed checkpoints containing custom nn.Module linear/embedding layers
(LatticeLinear, LatticeEmbedding, GroupInt8Linear, VQLinear, SparseLinear, etc.).

Key optimizations:
  1. Fused Triton kernels from `fla` for GatedDeltaNet:
     - `causal_conv1d_update` (in-place depthwise conv1d + SiLU)
     - `fused_recurrent_gated_delta_rule_fwd(..., inplace_final_state=True)`
       (eliminates ~800 MB/step DtoD state copy and fuses softplus/exp/sigmoid/L2 norm)
     - `rms_norm_gated` (fused RMSNorm + SiLU gate)
  2. Custom Triton kernels for full-attention layers & norms:
     - `triton_rmsnorm_zero_centered` (bit-exact Qwen3_5RMSNorm)
     - `triton_fused_rope_kv_write` (partial RoPE + paged KV cache scatter)
     - `triton_paged_flash_decode` (2-stage split-KV GQA FlashDecoding with
       per-slot dynamic seq_lens, zero attention mask memory, CUDA-graph safe)
  3. Block-paged KV cache + CUDA Graph capture of the entire decode stack
     (eliminating ~1,970 Python/CUDA kernel launches per decode step).
  4. Continuous batching: freed slots immediately prefill the next queued prompt.
  5. GPU-native official Qwen3.5 thinking sampler (presence_penalty=1.5,
     temperature=1.0, top_p=0.95, top_k=20) with zero per-step logits sync.

Examples:
  CUDA_VISIBLE_DEVICES=0 python scripts/fast_eval_thinking.py \
      --model models/Qwen3.5-4B --benchmarks mmlu_pro --limit 32 \
      --batch-size 32 --max-new-tokens 16384 \
      --output results/mmlu_pro_32_thinking_fast.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import math
import os
import random
import re
import statistics
import string
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from fla.modules.causal_conv1d.ops import causal_conv1d_update as fla_conv_update
from fla.modules.norm.fused_norm_gate import rms_norm_gated as fla_rms_norm_gated
from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk_gdr
from fla.ops.gated_delta_rule.fused_recurrent import (
    fused_recurrent_gated_delta_rule_fwd as fla_recurrent_gdr_fwd,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_HF_HOME = PROJECT_ROOT / "models" / ".hf_home"

# Official Qwen3.5 stop token IDs: <|im_end|> (248046) and <|endoftext|> (248044)
DEFAULT_QWEN35_STOP_IDS = (248046, 248044)

# ---------------------------------------------------------------------------
# Import read-only scorers & utilities from scripts/eval_benchmarks.py
# ---------------------------------------------------------------------------

_EVAL_BENCHMARKS_MOD = None


def _get_eval_benchmarks():
    global _EVAL_BENCHMARKS_MOD
    if _EVAL_BENCHMARKS_MOD is None:
        path = PROJECT_ROOT / "scripts" / "eval_benchmarks.py"
        spec = importlib.util.spec_from_file_location("eval_benchmarks", str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EVAL_BENCHMARKS_MOD = mod
    return _EVAL_BENCHMARKS_MOD


# ---------------------------------------------------------------------------
# Custom Triton Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _rmsnorm_zero_centered_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    stride_x,
    stride_y,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    eps: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    y = x * rstd * (1.0 + w)
    tl.store(Y_ptr + row * stride_y + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)


def triton_rmsnorm_zero_centered(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    orig_shape = x.shape
    N = orig_shape[-1]
    x_2d = x.reshape(-1, N)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]
    y = torch.empty_like(x_2d)
    BLOCK_N = triton.next_power_of_2(N)
    num_warps = 4 if BLOCK_N <= 1024 else 8
    _rmsnorm_zero_centered_kernel[(M,)](
        x_2d,
        weight,
        y,
        x_2d.stride(0),
        y.stride(0),
        N=N,
        BLOCK_N=BLOCK_N,
        eps=eps,
        num_warps=num_warps,
    )
    return y.view(orig_shape)


@triton.jit
def _fused_rope_kv_write_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    COS_ptr,
    SIN_ptr,
    K_cache_ptr,
    V_cache_ptr,
    Block_tables_ptr,
    Positions_ptr,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_kh,
    stride_vb,
    stride_vh,
    stride_cs_b,
    stride_kc_blk,
    stride_kc_h,
    stride_kc_t,
    stride_bt_b,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF_ROT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    pos = tl.load(Positions_ptr + b)

    if pos < 0:
        return

    r = tl.arange(0, HALF_ROT)
    c0 = tl.load(COS_ptr + b * stride_cs_b + r).to(tl.float32)
    s0 = tl.load(SIN_ptr + b * stride_cs_b + r).to(tl.float32)
    c1 = tl.load(COS_ptr + b * stride_cs_b + r + HALF_ROT).to(tl.float32)
    s1 = tl.load(SIN_ptr + b * stride_cs_b + r + HALF_ROT).to(tl.float32)

    if h < H_Q:
        q_base = Q_ptr + b * stride_qb + h * stride_qh
        q0 = tl.load(q_base + r).to(tl.float32)
        q1 = tl.load(q_base + r + HALF_ROT).to(tl.float32)
        nq0 = q0 * c0 - q1 * s0
        nq1 = q1 * c1 + q0 * s1
        tl.store(q_base + r, nq0.to(Q_ptr.dtype.element_ty))
        tl.store(q_base + r + HALF_ROT, nq1.to(Q_ptr.dtype.element_ty))
    else:
        kh = h - H_Q
        blk_idx = pos // BLOCK_SIZE
        blk_off = pos % BLOCK_SIZE
        phys_blk = tl.load(Block_tables_ptr + b * stride_bt_b + blk_idx)
        k_base = K_ptr + b * stride_kb + kh * stride_kh
        v_base = V_ptr + b * stride_vb + kh * stride_vh
        kc_base = (
            K_cache_ptr
            + phys_blk * stride_kc_blk
            + kh * stride_kc_h
            + blk_off * stride_kc_t
        )
        vc_base = (
            V_cache_ptr
            + phys_blk * stride_kc_blk
            + kh * stride_kc_h
            + blk_off * stride_kc_t
        )

        k0 = tl.load(k_base + r).to(tl.float32)
        k1 = tl.load(k_base + r + HALF_ROT).to(tl.float32)
        nk0 = (k0 * c0 - k1 * s0).to(K_cache_ptr.dtype.element_ty)
        nk1 = (k1 * c1 + k0 * s1).to(K_cache_ptr.dtype.element_ty)
        tl.store(kc_base + r, nk0)
        tl.store(kc_base + r + HALF_ROT, nk1)

        d_all = tl.arange(0, HEAD_DIM)
        k_pass_mask = d_all >= ROTARY_DIM
        k_pass = tl.load(k_base + d_all, mask=k_pass_mask, other=0.0)
        tl.store(kc_base + d_all, k_pass, mask=k_pass_mask)
        v_all = tl.load(v_base + d_all)
        tl.store(vc_base + d_all, v_all)


def triton_fused_rope_kv_write(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    positions: torch.Tensor,
    block_size: int = 64,
) -> None:
    B, H_Q, D = q.shape
    H_KV = k.shape[1]
    rotary_dim = cos.shape[-1]
    _fused_rope_kv_write_kernel[(B, H_Q + H_KV)](
        q,
        k,
        v,
        cos,
        sin,
        k_cache,
        v_cache,
        block_tables,
        positions,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        cos.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        block_tables.stride(0),
        H_Q=H_Q,
        H_KV=H_KV,
        HEAD_DIM=D,
        ROTARY_DIM=rotary_dim,
        HALF_ROT=rotary_dim // 2,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )


@triton.jit
def _paged_flash_decode_stage1_kernel(
    Q_ptr,
    K_cache_ptr,
    V_cache_ptr,
    Block_tables_ptr,
    Seq_lens_ptr,
    Mid_O_ptr,
    Mid_LSE_ptr,
    scale,
    stride_qb,
    stride_qh,
    stride_kc_blk,
    stride_kc_h,
    stride_kc_t,
    stride_bt_b,
    stride_mo_b,
    stride_mo_h,
    stride_mo_s,
    stride_ml_b,
    stride_ml_h,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    kv_h = tl.program_id(1)
    split_id = tl.program_id(2)

    seq_len = tl.load(Seq_lens_ptr + b)
    num_blocks = (seq_len + BLOCK_N - 1) // BLOCK_N
    blocks_per_split = (num_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    start_blk = split_id * blocks_per_split
    end_blk = tl.minimum(start_blk + blocks_per_split, num_blocks)

    g_offs = tl.arange(0, G_PAD)
    g_mask = g_offs < G
    d_offs = tl.arange(0, HEAD_DIM)
    q_h0 = kv_h * G

    if start_blk >= end_blk:
        tl.store(
            Mid_LSE_ptr + b * stride_ml_b + (q_h0 + g_offs) * stride_ml_h + split_id,
            -float("inf"),
            mask=g_mask,
        )
        zeros = tl.zeros((G_PAD, HEAD_DIM), dtype=tl.float32)
        tl.store(
            Mid_O_ptr
            + b * stride_mo_b
            + (q_h0 + g_offs[:, None]) * stride_mo_h
            + split_id * stride_mo_s
            + d_offs[None, :],
            zeros,
            mask=g_mask[:, None],
        )
        return

    q = tl.load(
        Q_ptr + b * stride_qb + (q_h0 + g_offs[:, None]) * stride_qh + d_offs[None, :],
        mask=g_mask[:, None],
        other=0.0,
    )

    m_i = tl.full((G_PAD,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((G_PAD,), dtype=tl.float32)
    acc = tl.zeros((G_PAD, HEAD_DIM), dtype=tl.float32)

    n_offs = tl.arange(0, BLOCK_N)
    bt_base = Block_tables_ptr + b * stride_bt_b

    for blk_idx in range(start_blk, end_blk):
        phys_blk = tl.load(bt_base + blk_idx)
        kv_pos = blk_idx * BLOCK_N + n_offs
        kv_mask = kv_pos < seq_len

        kc_ptr = (
            K_cache_ptr
            + phys_blk * stride_kc_blk
            + kv_h * stride_kc_h
            + n_offs[:, None] * stride_kc_t
            + d_offs[None, :]
        )
        k = tl.load(kc_ptr, mask=kv_mask[:, None], other=0.0)

        scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
        scores = tl.where(kv_mask[None, :], scores, -float("inf"))

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        vc_ptr = (
            V_cache_ptr
            + phys_blk * stride_kc_blk
            + kv_h * stride_kc_h
            + n_offs[:, None] * stride_kc_t
            + d_offs[None, :]
        )
        v = tl.load(vc_ptr, mask=kv_mask[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc=acc, out_dtype=tl.float32)
        m_i = m_new

    lse = m_i + tl.log(l_i)
    o = acc / l_i[:, None]
    tl.store(
        Mid_LSE_ptr + b * stride_ml_b + (q_h0 + g_offs) * stride_ml_h + split_id,
        lse,
        mask=g_mask,
    )
    tl.store(
        Mid_O_ptr
        + b * stride_mo_b
        + (q_h0 + g_offs[:, None]) * stride_mo_h
        + split_id * stride_mo_s
        + d_offs[None, :],
        o,
        mask=g_mask[:, None],
    )


@triton.jit
def _paged_flash_decode_stage2_kernel(
    Mid_O_ptr,
    Mid_LSE_ptr,
    Out_ptr,
    Seq_lens_ptr,
    stride_mo_b,
    stride_mo_h,
    stride_mo_s,
    stride_ml_b,
    stride_ml_h,
    stride_ob,
    stride_oh,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    seq_len = tl.load(Seq_lens_ptr + b)
    d_offs = tl.arange(0, HEAD_DIM)

    if seq_len <= 0:
        tl.store(
            Out_ptr + b * stride_ob + h * stride_oh + d_offs,
            tl.zeros((HEAD_DIM,), dtype=Out_ptr.dtype.element_ty),
        )
        return

    s_offs = tl.arange(0, NUM_SPLITS)
    lse = tl.load(Mid_LSE_ptr + b * stride_ml_b + h * stride_ml_h + s_offs)
    m_max = tl.max(lse, axis=0)
    w = tl.exp(lse - m_max)
    w_sum = tl.sum(w, axis=0)

    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    mo_base = Mid_O_ptr + b * stride_mo_b + h * stride_mo_h
    for s in range(NUM_SPLITS):
        ws = tl.load(Mid_LSE_ptr + b * stride_ml_b + h * stride_ml_h + s)
        if ws > -1e30:
            weight = tl.exp(ws - m_max) / w_sum
            ov = tl.load(mo_base + s * stride_mo_s + d_offs)
            acc += weight * ov
    tl.store(
        Out_ptr + b * stride_ob + h * stride_oh + d_offs,
        acc.to(Out_ptr.dtype.element_ty),
    )


def triton_paged_flash_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    mid_o: torch.Tensor,
    mid_lse: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    block_size: int = 64,
    num_splits: int = 16,
) -> torch.Tensor:
    B, H_Q, D = q.shape
    H_KV = k_cache.shape[1]
    G = H_Q // H_KV
    G_PAD = max(16, triton.next_power_of_2(G))
    _paged_flash_decode_stage1_kernel[(B, H_KV, num_splits)](
        q,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        mid_o,
        mid_lse,
        scale,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        block_tables.stride(0),
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        G=G,
        G_PAD=G_PAD,
        HEAD_DIM=D,
        BLOCK_N=block_size,
        NUM_SPLITS=num_splits,
        num_warps=4,
        num_stages=2,
    )
    _paged_flash_decode_stage2_kernel[(B, H_Q)](
        mid_o,
        mid_lse,
        out,
        seq_lens,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        out.stride(0),
        out.stride(1),
        HEAD_DIM=D,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# GPU-native sampler (presence_penalty + top_k + top_p + temperature)
# ---------------------------------------------------------------------------


def sample_next_tokens(
    logits: torch.Tensor,
    seen_tokens: Optional[torch.Tensor],
    temperature: float = 1.0,
    top_k: int = 20,
    top_p: float = 0.95,
    presence_penalty: float = 1.5,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample next token IDs on GPU from logits `(B, V)`."""
    scores = logits.float()
    if presence_penalty != 0.0 and seen_tokens is not None:
        scores.sub_(seen_tokens.to(torch.float32), alpha=presence_penalty)

    if temperature <= 0.0:
        return scores.argmax(dim=-1)

    if temperature != 1.0:
        scores.div_(temperature)

    V = scores.shape[-1]
    if 0 < top_k < V:
        top_vals, top_idx = torch.topk(scores, k=top_k, dim=-1, sorted=True)
    else:
        top_vals, top_idx = torch.sort(scores, dim=-1, descending=True)

    probs = torch.softmax(top_vals, dim=-1)
    if 0.0 < top_p < 1.0:
        cum_probs = torch.cumsum(probs, dim=-1)
        remove_mask = (cum_probs - probs) >= top_p
        remove_mask[:, 0] = False
        probs.masked_fill_(remove_mask, 0.0)
        probs.div_(probs.sum(dim=-1, keepdim=True).clamp_min(1e-12))

    sampled_pos = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
    return top_idx.gather(1, sampled_pos.unsqueeze(-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# Fast Continuous-Batching Qwen3.5 Engine
# ---------------------------------------------------------------------------


def _locate_text_model_and_lm_head(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Locate the Qwen3.5 text backbone and lm_head without mutating `model`."""
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "language_model"):
        text_model = inner.language_model
    elif hasattr(model, "language_model"):
        text_model = model.language_model
    elif hasattr(model, "layers") and hasattr(model, "embed_tokens"):
        text_model = model
    else:
        raise ValueError("Cannot locate Qwen3.5 text backbone on model")

    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        raise ValueError("Cannot locate lm_head on model")
    return text_model, lm_head


def _infer_device_and_dtype(model: nn.Module) -> tuple[torch.device, torch.dtype]:
    for p in model.parameters():
        if p.device.type == "cuda":
            return p.device, p.dtype
    for b in model.buffers():
        if b.device.type == "cuda":
            dt = b.dtype if b.dtype.is_floating_point else torch.bfloat16
            return b.device, dt
    p0 = next(model.parameters())
    return p0.device, p0.dtype


class FastQwen35Engine:
    """Paged-KV + CUDA-Graphed continuous-batching decode engine for Qwen3.5.

    Fully compatible with custom nn.Module linear/embedding layers (LatticeLinear,
    LatticeEmbedding, GroupInt8Linear, VQLinear, etc.) because all linear layers
    are invoked through their `.forward()` method and `embed_tokens` runs outside
    the captured CUDA graph.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        batch_size: int = 32,
        max_seq_len: int = 17408,
        block_size: int = 64,
        num_splits: int = 16,
        use_cuda_graph: bool = True,
        kv_vram_headroom_gb: float = 1.6,
        num_blocks: Optional[int] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.text_model, self.lm_head = _locate_text_model_and_lm_head(model)
        self.cfg = self.text_model.config
        self.device, self.dtype = _infer_device_and_dtype(model)
        if self.device.type != "cuda":
            raise RuntimeError(f"FastQwen35Engine requires a CUDA device, got {self.device}")
        if self.dtype not in (torch.bfloat16, torch.float16):
            self.dtype = torch.bfloat16

        self.block_size = int(block_size)
        self.num_splits = int(num_splits)
        self.max_seq_len = int(max_seq_len)
        self.max_blocks_per_seq = (self.max_seq_len + self.block_size - 1) // self.block_size
        self.use_cuda_graph = bool(use_cuda_graph)

        self.layers = list(self.text_model.layers)
        self.num_layers = len(self.layers)
        self.lin_indices = [i for i, l in enumerate(self.layers) if l.block_type == "linear_attention"]
        self.attn_indices = [i for i, l in enumerate(self.layers) if l.block_type != "linear_attention"]
        self.lin_map = {idx: k for k, idx in enumerate(self.lin_indices)}
        self.attn_map = {idx: k for k, idx in enumerate(self.attn_indices)}

        self.H_Q = int(self.cfg.num_attention_heads)
        self.H_KV = int(self.cfg.num_key_value_heads)
        self.head_dim = int(self.cfg.head_dim)
        self.eps = float(self.cfg.rms_norm_eps)
        self.vocab_size = int(self.cfg.vocab_size)
        self.hidden_size = int(self.cfg.hidden_size)

        lin0 = self.layers[self.lin_indices[0]].linear_attn
        self.conv_dim = int(lin0.conv_dim)
        self.conv_kernel_size = int(lin0.conv_kernel_size)
        self.lin_num_v_heads = int(lin0.num_v_heads)
        self.lin_head_k_dim = int(lin0.head_k_dim)
        self.lin_head_v_dim = int(lin0.head_v_dim)

        # Warm up any lazy-decoded weight caches (e.g. LatticeLinear._cache) BEFORE measuring free VRAM
        with torch.inference_mode():
            for m in self.model.modules():
                dw = getattr(m, "dense_weight", None)
                if callable(dw):
                    _ = dw()
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()

        # Auto-size KV block pool (and cap batch_size if VRAM is tight, e.g. 9B on 24GB)
        dtype_bytes = torch.tensor([], dtype=self.dtype).element_size()
        bytes_per_block = (
            len(self.attn_indices) * 2 * self.H_KV * self.block_size * self.head_dim * dtype_bytes
        )
        per_slot_state_bytes = (
            len(self.lin_indices) * self.conv_dim * self.conv_kernel_size * dtype_bytes
            + len(self.lin_indices) * self.lin_num_v_heads * self.lin_head_k_dim * self.lin_head_v_dim * 4
            + self.vocab_size * 1  # seen_tokens bool
            + self.H_Q * self.num_splits * self.head_dim * 4  # mid_o
            + self.vocab_size * 4  # float32 sampling logits scratch
        )

        free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
        headroom_bytes = int(kv_vram_headroom_gb * (1024**3))
        self.B = int(batch_size)

        if num_blocks is not None:
            self.num_blocks = int(num_blocks)
        else:
            # Ensure we have at least max(32 blocks/slot, 1 full max_seq_len) if possible
            while self.B > 1:
                avail_kv = free_bytes - headroom_bytes - self.B * per_slot_state_bytes
                cand_blocks = int(avail_kv // bytes_per_block)
                # Require at least 32 blocks (2048 tok avg) per slot and at least 1 full max_seq_len
                min_needed = max(self.B * 32, self.max_blocks_per_seq + 16)
                if cand_blocks >= min_needed:
                    break
                self.B = max(1, self.B // 2)
            avail_kv = max(0, free_bytes - headroom_bytes - self.B * per_slot_state_bytes)
            max_useful = self.B * self.max_blocks_per_seq
            self.num_blocks = min(max_useful, max(self.max_blocks_per_seq + 4, int(avail_kv // bytes_per_block)))
            if self.B != int(batch_size):
                print(
                    f"[fast-engine] Adjusted batch_size {batch_size} -> {self.B} to fit VRAM "
                    f"(free={free_bytes/1e9:.2f}GB, kv_blocks={self.num_blocks} = {self.num_blocks*self.block_size} tok)",
                    file=sys.stderr,
                    flush=True,
                )

        # Precompute 1D text RoPE table directly from model's rotary_emb
        max_pos = max(self.max_seq_len + 64, 32768)
        pos_1d = (
            torch.arange(max_pos, device=self.device, dtype=torch.long)
            .view(1, 1, -1)
            .expand(3, 1, -1)
        )
        dummy_x = torch.empty(1, max_pos, self.hidden_size, device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            cos_all, sin_all = self.text_model.rotary_emb(dummy_x, pos_1d)
        self.cos_cache = cos_all[0].contiguous()
        self.sin_cache = sin_all[0].contiguous()
        del dummy_x, pos_1d, cos_all, sin_all

        # Pre-allocate GatedDeltaNet states (conv + recurrent)
        self.conv_states = [
            torch.zeros(
                self.B, self.conv_dim, self.conv_kernel_size, device=self.device, dtype=self.dtype
            )
            for _ in self.lin_indices
        ]
        self.recurrent_states = [
            torch.zeros(
                self.B,
                self.lin_num_v_heads,
                self.lin_head_k_dim,
                self.lin_head_v_dim,
                device=self.device,
                dtype=torch.float32,
            )
            for _ in self.lin_indices
        ]
        self.conv_weights = [
            self.layers[i].linear_attn.conv1d.weight.squeeze(1).contiguous()
            for i in self.lin_indices
        ]

        # Pre-allocate paged KV cache pool
        self.k_caches = [
            torch.zeros(
                self.num_blocks, self.H_KV, self.block_size, self.head_dim,
                device=self.device, dtype=self.dtype,
            )
            for _ in self.attn_indices
        ]
        self.v_caches = [
            torch.zeros(
                self.num_blocks, self.H_KV, self.block_size, self.head_dim,
                device=self.device, dtype=self.dtype,
            )
            for _ in self.attn_indices
        ]

        # Static decode control & scratch buffers
        self.block_tables = torch.zeros(
            self.B, self.max_blocks_per_seq, device=self.device, dtype=torch.int32
        )
        self.positions = torch.full((self.B,), -1, device=self.device, dtype=torch.int32)
        self.seq_lens = torch.zeros(self.B, device=self.device, dtype=torch.int32)
        self.seen_tokens = torch.zeros(self.B, self.vocab_size, device=self.device, dtype=torch.bool)
        self.g_hidden_in = torch.zeros(self.B, self.hidden_size, device=self.device, dtype=self.dtype)
        self.g_logits_out = torch.zeros(self.B, self.vocab_size, device=self.device, dtype=self.dtype)
        self.mid_o = torch.empty(
            self.B, self.H_Q, self.num_splits, self.head_dim, device=self.device, dtype=torch.float32
        )
        self.mid_lse = torch.empty(
            self.B, self.H_Q, self.num_splits, device=self.device, dtype=torch.float32
        )
        self.attn_out_buf = torch.empty(
            self.B, self.H_Q, self.head_dim, device=self.device, dtype=self.dtype
        )

        self.graph: Optional[torch.cuda.CUDAGraph] = None
        if self.use_cuda_graph:
            try:
                self._capture_graph()
            except Exception as e:
                print(
                    f"[fast-engine] CUDA Graph capture failed ({type(e).__name__}: {e}); "
                    f"falling back to eager fast Triton loop.",
                    file=sys.stderr,
                    flush=True,
                )
                self.graph = None

    def close(self) -> None:
        self.graph = None
        self.k_caches.clear()
        self.v_caches.clear()
        self.conv_states.clear()
        self.recurrent_states.clear()
        self.seen_tokens = None
        torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    @torch.inference_mode()
    def prefill_slot(
        self, slot: int, input_ids: torch.Tensor, block_ids: list[int]
    ) -> torch.Tensor:
        """Prefill 1D token tensor `(S,)` into `slot` using `block_ids`. Returns logits `(V,)`."""
        S = int(input_ids.shape[0])
        h = self.text_model.embed_tokens(input_ids.unsqueeze(0))  # (1, S, H)
        cos = self.cos_cache[:S].unsqueeze(0)
        sin = self.sin_cache[:S].unsqueeze(0)
        rot_dim = cos.shape[-1]

        self.block_tables[slot, : len(block_ids)] = torch.tensor(
            block_ids, device=self.device, dtype=torch.int32
        )

        for i, layer in enumerate(self.layers):
            residual = h
            h_norm = triton_rmsnorm_zero_centered(h, layer.input_layernorm.weight, self.eps)
            if layer.block_type == "linear_attention":
                la = layer.linear_attn
                li = self.lin_map[i]
                mixed_qkv = la.in_proj_qkv(h_norm).transpose(1, 2)  # (1, D, S)
                z = la.in_proj_z(h_norm).reshape(1, S, -1, la.head_v_dim)
                b_proj = la.in_proj_b(h_norm)
                a_proj = la.in_proj_a(h_norm)

                K = la.conv_kernel_size
                if S >= K:
                    self.conv_states[li][slot].copy_(mixed_qkv[0, :, -K:])
                else:
                    self.conv_states[li][slot].zero_()
                    self.conv_states[li][slot, :, K - S :].copy_(mixed_qkv[0])

                mixed_qkv = F.silu(
                    F.conv1d(
                        mixed_qkv,
                        la.conv1d.weight,
                        la.conv1d.bias,
                        padding=K - 1,
                        groups=la.conv_dim,
                    )[:, :, :S]
                ).transpose(1, 2)
                q, k, v = torch.split(
                    mixed_qkv, [la.key_dim, la.key_dim, la.value_dim], dim=-1
                )
                q = q.reshape(1, S, la.num_k_heads, la.head_k_dim)
                k = k.reshape(1, S, la.num_k_heads, la.head_k_dim)
                v = v.reshape(1, S, la.num_v_heads, la.head_v_dim)
                beta = b_proj.sigmoid()
                g = -la.A_log.float().exp() * F.softplus(a_proj.float() + la.dt_bias)
                core_out, final_state = fla_chunk_gdr(
                    q,
                    k,
                    v,
                    g=g,
                    beta=beta,
                    initial_state=None,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                )
                self.recurrent_states[li][slot].copy_(final_state[0])
                core_out = fla_rms_norm_gated(
                    core_out.reshape(-1, la.head_v_dim),
                    z.reshape(-1, la.head_v_dim),
                    la.norm.weight,
                    None,
                    activation="silu",
                    eps=la.norm.variance_epsilon,
                ).reshape(1, S, -1)
                h = residual + la.out_proj(core_out)
            else:
                sa = layer.self_attn
                ai = self.attn_map[i]
                qg = sa.q_proj(h_norm).view(1, S, self.H_Q, self.head_dim * 2)
                q, gate = torch.chunk(qg, 2, dim=-1)
                gate = gate.reshape(1, S, -1)
                q = triton_rmsnorm_zero_centered(q, sa.q_norm.weight, self.eps).transpose(1, 2)
                k = triton_rmsnorm_zero_centered(
                    sa.k_proj(h_norm).view(1, S, self.H_KV, self.head_dim),
                    sa.k_norm.weight,
                    self.eps,
                ).transpose(1, 2)
                v = sa.v_proj(h_norm).view(1, S, self.H_KV, self.head_dim).transpose(1, 2)

                c_u = cos.unsqueeze(1)
                s_u = sin.unsqueeze(1)

                def _apply_rot(t):
                    t_r, t_p = t[..., :rot_dim], t[..., rot_dim:]
                    t1, t2 = t_r[..., : rot_dim // 2], t_r[..., rot_dim // 2 :]
                    return torch.cat(
                        [t_r * c_u + torch.cat([-t2, t1], dim=-1) * s_u, t_p], dim=-1
                    )

                q = _apply_rot(q)
                k = _apply_rot(k)

                for b_idx, pb in enumerate(block_ids):
                    p0 = b_idx * self.block_size
                    p1 = min(S, p0 + self.block_size)
                    n = p1 - p0
                    if n <= 0:
                        break
                    self.k_caches[ai][pb, :, :n, :].copy_(k[0, :, p0:p1, :])
                    self.v_caches[ai][pb, :, :n, :].copy_(v[0, :, p0:p1, :])

                attn_out = F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=True
                )
                attn_out = attn_out.transpose(1, 2).reshape(1, S, -1) * torch.sigmoid(gate)
                h = residual + sa.o_proj(attn_out)

            residual = h
            h_norm = triton_rmsnorm_zero_centered(
                h, layer.post_attention_layernorm.weight, self.eps
            )
            mlp = layer.mlp
            h = residual + mlp.down_proj(F.silu(mlp.gate_proj(h_norm)) * mlp.up_proj(h_norm))

        h_last = triton_rmsnorm_zero_centered(h[:, -1, :], self.text_model.norm.weight, self.eps)
        return self.lm_head(h_last)[0]

    def _decode_layers_body(self) -> None:
        h = self.g_hidden_in
        B = self.B
        pos_safe = self.positions.clamp_min(0)
        cos = self.cos_cache.index_select(0, pos_safe)
        sin = self.sin_cache.index_select(0, pos_safe)

        for i, layer in enumerate(self.layers):
            residual = h
            h_norm = triton_rmsnorm_zero_centered(h, layer.input_layernorm.weight, self.eps)
            if layer.block_type == "linear_attention":
                la = layer.linear_attn
                li = self.lin_map[i]
                mixed_qkv = la.in_proj_qkv(h_norm)
                z = la.in_proj_z(h_norm).view(B, la.num_v_heads, la.head_v_dim)
                b_proj = la.in_proj_b(h_norm).unsqueeze(1)
                a_proj = la.in_proj_a(h_norm).unsqueeze(1)

                mixed_qkv, _ = fla_conv_update(
                    mixed_qkv,
                    self.conv_states[li],
                    weight=self.conv_weights[li],
                    bias=la.conv1d.bias,
                    activation="silu",
                )
                q, k, v = torch.split(
                    mixed_qkv, [la.key_dim, la.key_dim, la.value_dim], dim=-1
                )
                q = q.view(B, 1, la.num_k_heads, la.head_k_dim).contiguous()
                k = k.view(B, 1, la.num_k_heads, la.head_k_dim).contiguous()
                v = v.view(B, 1, la.num_v_heads, la.head_v_dim).contiguous()

                core_out, _ = fla_recurrent_gdr_fwd(
                    q,
                    k,
                    v,
                    g=a_proj,
                    beta=b_proj,
                    A_log=la.A_log,
                    dt_bias=la.dt_bias,
                    scale=la.head_k_dim**-0.5,
                    initial_state=self.recurrent_states[li],
                    output_final_state=True,
                    inplace_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True,
                )
                core_out = fla_rms_norm_gated(
                    core_out.view(-1, la.head_v_dim),
                    z.view(-1, la.head_v_dim),
                    la.norm.weight,
                    None,
                    activation="silu",
                    eps=la.norm.variance_epsilon,
                ).view(B, -1)
                h = residual + la.out_proj(core_out)
            else:
                sa = layer.self_attn
                ai = self.attn_map[i]
                qg = sa.q_proj(h_norm).view(B, self.H_Q, self.head_dim * 2)
                q, gate = torch.chunk(qg, 2, dim=-1)
                gate = gate.reshape(B, -1)
                q = triton_rmsnorm_zero_centered(q.contiguous(), sa.q_norm.weight, self.eps)
                k = triton_rmsnorm_zero_centered(
                    sa.k_proj(h_norm).view(B, self.H_KV, self.head_dim),
                    sa.k_norm.weight,
                    self.eps,
                )
                v = sa.v_proj(h_norm).view(B, self.H_KV, self.head_dim)

                triton_fused_rope_kv_write(
                    q,
                    k,
                    v,
                    cos,
                    sin,
                    self.k_caches[ai],
                    self.v_caches[ai],
                    self.block_tables,
                    self.positions,
                    self.block_size,
                )
                triton_paged_flash_decode(
                    q,
                    self.k_caches[ai],
                    self.v_caches[ai],
                    self.block_tables,
                    self.seq_lens,
                    self.mid_o,
                    self.mid_lse,
                    self.attn_out_buf,
                    sa.scaling,
                    self.block_size,
                    self.num_splits,
                )
                attn_out = self.attn_out_buf.view(B, -1) * torch.sigmoid(gate)
                h = residual + sa.o_proj(attn_out)

            residual = h
            h_norm = triton_rmsnorm_zero_centered(
                h, layer.post_attention_layernorm.weight, self.eps
            )
            mlp = layer.mlp
            h = residual + mlp.down_proj(F.silu(mlp.gate_proj(h_norm)) * mlp.up_proj(h_norm))

        h = triton_rmsnorm_zero_centered(h, self.text_model.norm.weight, self.eps)
        self.g_logits_out.copy_(self.lm_head(h))

    @torch.inference_mode()
    def _capture_graph(self) -> None:
        self.positions.fill_(-1)
        self.seq_lens.zero_()
        self.g_hidden_in.zero_()

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                self._decode_layers_body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._decode_layers_body()
        torch.cuda.synchronize(self.device)

        for t in self.conv_states:
            t.zero_()
        for t in self.recurrent_states:
            t.zero_()

    @torch.inference_mode()
    def decode_step(self, token_ids: torch.Tensor) -> torch.Tensor:
        self.g_hidden_in.copy_(self.text_model.embed_tokens(token_ids))
        if self.graph is not None:
            self.graph.replay()
        else:
            self._decode_layers_body()
        return self.g_logits_out

    @torch.inference_mode()
    def generate(
        self,
        prompts: list[str],
        max_new_tokens: int = 8192,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 1.5,
        seed: int = 42,
        stop_token_ids: Optional[set[int]] = None,
        progress_cb: Optional[Callable[[int, int, int, float], None]] = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Generate responses for `prompts` with continuous batching.

        Returns `(outputs, stats)` where `outputs[i]` corresponds to `prompts[i]`.
        """
        n_total = len(prompts)
        if n_total == 0:
            return [], {
                "elapsed_sec": 0.0,
                "prefill_time_sec": 0.0,
                "decode_time_sec": 0.0,
                "total_gen_tokens": 0,
                "decode_steps": 0,
                "tokens_per_sec": 0.0,
            }

        if stop_token_ids is None:
            stop_set = set(DEFAULT_QWEN35_STOP_IDS)
            if self.tokenizer.eos_token_id is not None:
                if isinstance(self.tokenizer.eos_token_id, int):
                    stop_set.add(self.tokenizer.eos_token_id)
                else:
                    stop_set.update(int(x) for x in self.tokenizer.eos_token_id)
        else:
            stop_set = set(stop_token_ids)

        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))

        # Tokenize all prompts up front (fast CPU batch)
        max_prompt_len = max(1, self.max_seq_len - max_new_tokens)
        encoded_prompts: list[list[int]] = []
        for p in prompts:
            ids = self.tokenizer.encode(p, add_special_tokens=False)
            if len(ids) > max_prompt_len:
                ids = ids[-max_prompt_len:]
            if not ids:
                ids = [self.tokenizer.eos_token_id or 0]
            encoded_prompts.append(ids)

        # Reset pool and slot state
        free_blocks: deque[int] = deque(range(self.num_blocks))
        queue: deque[int] = deque(range(n_total))
        results: list[Optional[dict[str, Any]]] = [None] * n_total

        slot_req_idx: list[int] = [-1] * self.B
        slot_blocks: list[list[int]] = [[] for _ in range(self.B)]
        slot_pos: list[int] = [-1] * self.B
        slot_gen_ids: list[list[int]] = [[] for _ in range(self.B)]
        slot_cur_tok: list[int] = [0] * self.B

        self.seen_tokens.zero_()
        self.positions.fill_(-1)
        self.seq_lens.zero_()

        t_start = time.perf_counter()
        prefill_time = 0.0
        decode_steps = 0
        completed = 0
        total_gen_tokens = 0
        last_report = t_start

        def _release_slot(s: int, stop_reason: str) -> None:
            nonlocal completed
            req_i = slot_req_idx[s]
            gen_ids = slot_gen_ids[s]
            # Strip trailing stop token from decoded text (keep raw_text with <think>/<\/think>)
            trimmed_ids = gen_ids[:-1] if (gen_ids and gen_ids[-1] in stop_set) else gen_ids
            raw_text = self.tokenizer.decode(trimmed_ids, skip_special_tokens=False)
            clean_text = self.tokenizer.decode(trimmed_ids, skip_special_tokens=True)
            results[req_i] = {
                "text": clean_text,
                "raw_text": raw_text,
                "num_tokens": len(gen_ids),
                "think_closed": "</think>" in raw_text,
                "stop_reason": stop_reason,
                "prompt_tokens": len(encoded_prompts[req_i]),
            }
            for b_id in slot_blocks[s]:
                free_blocks.append(b_id)
            slot_blocks[s] = []
            slot_req_idx[s] = -1
            slot_pos[s] = -1
            slot_gen_ids[s] = []
            slot_cur_tok[s] = 0
            completed += 1

        def _try_admit_into_slot(s: int) -> bool:
            nonlocal prefill_time, total_gen_tokens
            if not queue:
                return False
            req_i = queue[0]
            p_ids = encoded_prompts[req_i]
            S = len(p_ids)
            n_prefill_blks = (S + self.block_size - 1) // self.block_size
            # Need extra block immediately if S % block_size == 0
            n_initial_blks = n_prefill_blks + (1 if (S % self.block_size == 0 and max_new_tokens > 1) else 0)
            active_now = sum(1 for x in slot_req_idx if x >= 0)
            reserve = max(8, active_now * 2) if active_now > 0 else 0
            if len(free_blocks) < n_initial_blks + reserve:
                return False

            queue.popleft()
            blks = [free_blocks.popleft() for _ in range(n_initial_blks)]
            slot_req_idx[s] = req_i
            slot_blocks[s] = blks
            slot_gen_ids[s] = []
            self.seen_tokens[s].zero_()

            tp0 = time.perf_counter()
            ids_t = torch.tensor(p_ids, device=self.device, dtype=torch.long)
            logits_1d = self.prefill_slot(s, ids_t, blks[:n_prefill_blks])
            if n_initial_blks > n_prefill_blks:
                self.block_tables[s, n_prefill_blks] = blks[n_prefill_blks]
            first_tok = int(
                sample_next_tokens(
                    logits_1d.unsqueeze(0),
                    seen_tokens=None,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    presence_penalty=0.0,
                    generator=gen,
                ).item()
            )
            prefill_time += time.perf_counter() - tp0

            slot_gen_ids[s].append(first_tok)
            total_gen_tokens += 1
            if first_tok in stop_set:
                _release_slot(s, "eos")
                return True
            if max_new_tokens <= 1:
                _release_slot(s, "max_tokens")
                return True

            self.seen_tokens[s, first_tok] = True
            slot_pos[s] = S
            slot_cur_tok[s] = first_tok
            return True

        # Initial fill
        for s in range(self.B):
            while slot_req_idx[s] < 0 and _try_admit_into_slot(s):
                pass

        cur_tok_gpu = torch.empty(self.B, device=self.device, dtype=torch.long)
        pos_cpu = torch.empty(self.B, dtype=torch.int32)
        sl_cpu = torch.empty(self.B, dtype=torch.int32)
        tok_cpu = torch.empty(self.B, dtype=torch.long)

        # Continuous-batching decode loop
        while any(x >= 0 for x in slot_req_idx):
            for s in range(self.B):
                if slot_req_idx[s] >= 0:
                    pos_cpu[s] = slot_pos[s]
                    sl_cpu[s] = slot_pos[s] + 1
                    tok_cpu[s] = slot_cur_tok[s]
                else:
                    pos_cpu[s] = -1
                    sl_cpu[s] = 0
                    tok_cpu[s] = 0
            self.positions.copy_(pos_cpu, non_blocking=True)
            self.seq_lens.copy_(sl_cpu, non_blocking=True)
            cur_tok_gpu.copy_(tok_cpu, non_blocking=True)

            logits = self.decode_step(cur_tok_gpu)
            next_toks = sample_next_tokens(
                logits,
                seen_tokens=self.seen_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                presence_penalty=presence_penalty,
                generator=gen,
            )
            self.seen_tokens.scatter_(1, next_toks.unsqueeze(1), True)
            next_toks_list = next_toks.tolist()
            decode_steps += 1

            freed_slots: list[int] = []
            for s in range(self.B):
                if slot_req_idx[s] < 0:
                    continue
                tok_id = next_toks_list[s]
                slot_gen_ids[s].append(tok_id)
                total_gen_tokens += 1
                slot_pos[s] += 1

                if tok_id in stop_set:
                    _release_slot(s, "eos")
                    freed_slots.append(s)
                elif len(slot_gen_ids[s]) >= max_new_tokens or slot_pos[s] >= self.max_seq_len:
                    _release_slot(s, "max_tokens")
                    freed_slots.append(s)
                else:
                    slot_cur_tok[s] = tok_id
                    blk_needed = slot_pos[s] // self.block_size
                    if blk_needed >= len(slot_blocks[s]):
                        if not free_blocks:
                            # Safety valve if pool ever exhausts
                            _release_slot(s, "kv_pool_full")
                            freed_slots.append(s)
                        else:
                            new_blk = free_blocks.popleft()
                            slot_blocks[s].append(new_blk)
                            self.block_tables[s, blk_needed] = new_blk

            for s in freed_slots:
                while slot_req_idx[s] < 0 and _try_admit_into_slot(s):
                    pass

            # Also retry admitting into any still-idle slot if queue has items and blocks freed
            if queue:
                for s in range(self.B):
                    if slot_req_idx[s] < 0:
                        while slot_req_idx[s] < 0 and _try_admit_into_slot(s):
                            pass

            now = time.perf_counter()
            if progress_cb is not None and (now - last_report >= 5.0 or completed == n_total):
                progress_cb(completed, n_total, total_gen_tokens, now - t_start)
                last_report = now

        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t_start
        stats = {
            "elapsed_sec": elapsed,
            "prefill_time_sec": prefill_time,
            "decode_time_sec": max(0.0, elapsed - prefill_time),
            "total_gen_tokens": total_gen_tokens,
            "decode_steps": decode_steps,
            "tokens_per_sec": total_gen_tokens / elapsed if elapsed > 0 else 0.0,
            "batch_size_used": self.B,
            "kv_blocks_allocated": self.num_blocks,
            "cuda_graph_enabled": self.graph is not None,
        }
        return [r for r in results if r is not None], stats


# ---------------------------------------------------------------------------
# Official Qwen3.5 Prompt Construction & Scoring
# ---------------------------------------------------------------------------


def build_mmlu_thinking_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    options = row.get("options") or []
    letters = string.ascii_uppercase
    opt_lines = [f"{letters[i]}. {opt}" for i, opt in enumerate(options)]
    prompt = (
        f"{row.get('question', '')}\n\n"
        + "Options:\n"
        + "\n".join(opt_lines)
        + '\n\nPlease show your choice in the `answer` field with only the choice letter, e.g., "answer": "C".'
    )
    return [{"role": "user", "content": prompt}]


def build_messages(
    benchmark: str, row: dict[str, Any], enable_thinking: bool = True
) -> list[dict[str, str]]:
    eb = _get_eval_benchmarks()
    if benchmark == "mmlu_pro":
        if enable_thinking:
            return build_mmlu_thinking_messages(row)
        return eb.build_mmlu_messages(row)
    return eb.build_livebench_messages(row)


def extract_choice_letter_thinking(
    response: str, valid: str = "ABCDEFGHIJ"
) -> Optional[str]:
    eb = _get_eval_benchmarks()
    t = eb.strip_think(response).strip()
    if not t:
        return None
    valid_set = set(valid)
    # 1) Explicit JSON / official `answer` field format: "answer": "C", answer": "C", `answer`: "C"
    json_pats = [
        r'["`\']?\banswer["`\']?\s*:\s*["`\']?\s*([A-Ja-j])\s*["`\']?(?![A-Za-z0-9])',
    ]
    for pat in json_pats:
        matches = re.findall(pat, t, flags=re.IGNORECASE)
        if matches:
            c = matches[-1].upper()
            if c in valid_set:
                return c
    # 2) Fallback to eval_benchmarks robust extractor
    return eb.extract_choice_letter(response, valid=valid)


def score_mmlu_pro_thinking(
    row: dict[str, Any], response: str
) -> tuple[float, dict[str, Any]]:
    answer = str(row.get("answer", "")).strip().upper()
    options = row.get("options") or []
    valid = string.ascii_uppercase[: max(len(options), 10)]
    parsed = extract_choice_letter_thinking(response, valid=valid)
    score = 1.0 if parsed is not None and parsed == answer else 0.0
    return score, {"parsed_answer": parsed, "ground_truth": answer}


def render_chat(
    tokenizer, messages: list[dict[str, str]], enable_thinking: bool = True
) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


# ---------------------------------------------------------------------------
# Model Loading (conventions: dtype=bf16, low_cpu_mem_usage=True, .to(device), NO device_map)
# ---------------------------------------------------------------------------


def load_model_and_tokenizer(
    model_path: str,
    device: str = "cuda:0",
    dtype_arg: str = "bfloat16",
    checkpoint_path: Optional[str] = None,
):
    from transformers import AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_arg not in dtype_map:
        raise ValueError(f"Unsupported dtype: {dtype_arg}")
    dtype = dtype_map[dtype_arg]

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if checkpoint_path is not None:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from harness.pipeline import load_compressed_checkpoint

        model = load_compressed_checkpoint(checkpoint_path, device=device, dtype=dtype)
        model.eval()
        return model, tokenizer, device

    model = None
    errors = []
    common_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    try:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_path, **common_kwargs)
    except Exception as e:
        errors.append(f"AutoModelForImageTextToText: {type(e).__name__}: {e}")
    if model is None:
        try:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(model_path, **common_kwargs)
        except Exception as e:
            errors.append(f"AutoModelForCausalLM: {type(e).__name__}: {e}")
    if model is None:
        raise RuntimeError("Failed to load model:\n" + "\n".join(errors))

    model.eval()
    model.to(device)
    return model, tokenizer, device


# ---------------------------------------------------------------------------
# Reusable Benchmark Evaluator (accepts in-memory `model` directly!)
# ---------------------------------------------------------------------------


def evaluate_benchmark_fast(
    benchmark: str,
    model: nn.Module,
    tokenizer: Any,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    limit: Optional[int] = None,
    batch_size: int = 32,
    max_new_tokens: int = 16384,
    seed: int = 42,
    enable_thinking: bool = True,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 1.5,
    data_file: Optional[str] = None,
    use_cuda_graph: bool = True,
    engine: Optional[FastQwen35Engine] = None,
    max_prompt_headroom: int = 2048,
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluate an in-memory `model` on MMLU-Pro or LiveBench using FastQwen35Engine."""
    eb = _get_eval_benchmarks()
    data_dir = Path(data_dir)
    if data_file is None:
        env_key = "EVAL_MMLU_FILE" if benchmark == "mmlu_pro" else "EVAL_LB_FILE"
        data_file = os.environ.get(env_key) or (
            "mmlu_pro_100.jsonl" if benchmark == "mmlu_pro" else "livebench_100.jsonl"
        )
    p_file = Path(data_file)
    path = p_file if p_file.is_absolute() else (data_dir / p_file)
    rows = eb.load_jsonl(path)
    if limit is not None:
        rows = rows[:limit]

    prompts = [
        render_chat(
            tokenizer,
            build_messages(benchmark, r, enable_thinking=enable_thinking),
            enable_thinking=enable_thinking,
        )
        for r in rows
    ]

    # Measure max prompt token length so max_seq_len is exact + tight
    prompt_lens = [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
    max_prompt_tok = max(prompt_lens) if prompt_lens else 512
    needed_max_seq = max_new_tokens + max(max_prompt_tok + 32, min(max_prompt_headroom, max_prompt_tok + 256))
    # Round up to multiple of 64
    needed_max_seq = ((needed_max_seq + 63) // 64) * 64

    owns_engine = engine is None
    if owns_engine:
        eff_bs = min(batch_size, max(1, len(prompts)))
        engine = FastQwen35Engine(
            model=model,
            tokenizer=tokenizer,
            batch_size=eff_bs,
            max_seq_len=needed_max_seq,
            use_cuda_graph=use_cuda_graph,
        )

    def _progress(done: int, total: int, n_tok: int, dt: float) -> None:
        if verbose:
            print(
                f"[fast-eval:{benchmark}] done={done}/{total} gen_tok={n_tok} "
                f"elapsed={dt:.1f}s ({n_tok / max(dt, 1e-9):.1f} tok/s)",
                flush=True,
            )

    t0 = time.perf_counter()
    try:
        gen_outputs, gen_stats = engine.generate(
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            seed=seed,
            progress_cb=_progress if verbose else None,
        )
    finally:
        if owns_engine:
            engine.close()

    total_time = time.perf_counter() - t0
    records: list[dict[str, Any]] = []
    token_counts: list[int] = []
    think_closed_count = 0

    for r, prompt, g in zip(rows, prompts, gen_outputs):
        raw_resp = g["raw_text"]
        if benchmark == "mmlu_pro":
            if enable_thinking:
                score, parsed = score_mmlu_pro_thinking(r, raw_resp)
            else:
                score, parsed = eb.score_mmlu_pro(r, raw_resp)
        else:
            score, parsed = eb.score_livebench_example(r, raw_resp)

        token_counts.append(g["num_tokens"])
        if g["think_closed"]:
            think_closed_count += 1

        post_think = eb.strip_think(raw_resp) if g["think_closed"] else ""
        records.append(
            {
                "benchmark": benchmark,
                "question_id": r.get("question_id"),
                "category": r.get("category"),
                "task": r.get("task"),
                "prompt": eb._truncate(prompt, 3000),
                "response": eb._truncate(raw_resp, 4000),
                "post_think_response": eb._truncate(post_think, 2000),
                "score": float(score),
                "correct": bool(score >= 1.0 - 1e-9),
                "parsed": parsed,
                "num_tokens": g["num_tokens"],
                "think_closed": g["think_closed"],
                "stop_reason": g["stop_reason"],
            }
        )

    overall_acc = sum(x["score"] for x in records) / len(records) if records else 0.0
    by_cat: dict[str, list[float]] = defaultdict(list)
    by_task: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        if rec.get("category") is not None:
            by_cat[str(rec["category"])].append(rec["score"])
        if benchmark == "livebench" and rec.get("task"):
            by_task[f"{rec['category']}/{rec['task']}"].append(rec["score"])

    sorted_toks = sorted(token_counts)
    n_rec = len(sorted_toks)
    med_tok = float(statistics.median(sorted_toks)) if n_rec else 0.0
    p90_tok = float(sorted_toks[min(n_rec - 1, int(math.ceil(0.9 * n_rec)) - 1)]) if n_rec else 0.0
    max_tok = int(sorted_toks[-1]) if n_rec else 0
    mean_tok = float(sum(sorted_toks) / n_rec) if n_rec else 0.0

    out: dict[str, Any] = {
        "benchmark": benchmark,
        "data_file": str(path),
        "count": len(records),
        "accuracy": overall_acc,
        "think_closed_rate": think_closed_count / len(records) if records else 0.0,
        "think_closed_count": think_closed_count,
        "token_stats": {
            "total": sum(sorted_toks),
            "mean": mean_tok,
            "median": med_tok,
            "p90": p90_tok,
            "max": max_tok,
            "min": int(sorted_toks[0]) if n_rec else 0,
        },
        "by_category": {
            k: {"count": len(v), "accuracy": sum(v) / len(v)}
            for k, v in sorted(by_cat.items())
        },
        "records": records,
        "timing": {
            "total_time_sec": total_time,
            "generation_time_sec": gen_stats["elapsed_sec"],
            "prefill_time_sec": gen_stats["prefill_time_sec"],
            "decode_time_sec": gen_stats["decode_time_sec"],
            "generated_tokens_estimate": gen_stats["total_gen_tokens"],
            "decode_steps": gen_stats["decode_steps"],
            "tokens_per_sec": gen_stats["tokens_per_sec"],
            "batch_size_used": gen_stats["batch_size_used"],
            "kv_blocks_allocated": gen_stats["kv_blocks_allocated"],
            "cuda_graph_enabled": gen_stats["cuda_graph_enabled"],
        },
    }
    if benchmark == "livebench":
        out["by_task"] = {
            k: {"count": len(v), "accuracy": sum(v) / len(v)}
            for k, v in sorted(by_task.items())
        }
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="Path to local HF model directory.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional harness compressed checkpoint directory (loaded via harness.pipeline).",
    )
    parser.add_argument(
        "--benchmarks",
        default="mmlu_pro",
        help="Comma-separated list: mmlu_pro, livebench (or 'all').",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit examples per benchmark.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument(
        "--output", default=str(PROJECT_ROOT / "results" / "fast_thinking_eval.json")
    )
    parser.add_argument("--max-new-tokens", type=int, default=16384)
    parser.add_argument("--mmlu-max-new-tokens", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
    )
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Qwen3.5 thinking mode (default: True; pass --no-enable-thinking to disable).",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--presence-penalty", type=float, default=1.5)
    parser.add_argument("--greedy", action="store_true", help="Force greedy decoding (temperature=0).")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture.")
    parser.add_argument("--mmlu-file", default=None)
    parser.add_argument("--livebench-file", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    if "all" in benchmarks:
        benchmarks = ["mmlu_pro", "livebench"]
    for b in benchmarks:
        if b not in ("mmlu_pro", "livebench"):
            raise SystemExit(f"Unknown benchmark: {b}")

    temperature = 0.0 if args.greedy else args.temperature
    presence_penalty = 0.0 if args.greedy else args.presence_penalty

    print(
        f"[fast-eval] Loading model from {args.checkpoint or args.model} on {args.device} ({args.dtype}) ...",
        flush=True,
    )
    t0 = time.perf_counter()
    model, tokenizer, device = load_model_and_tokenizer(
        args.model, device=args.device, dtype_arg=args.dtype, checkpoint_path=args.checkpoint
    )
    load_time = time.perf_counter() - t0
    print(f"[fast-eval] Loaded in {load_time:.2f}s", flush=True)

    results: dict[str, Any] = {}
    for b in benchmarks:
        max_nt = (
            args.mmlu_max_new_tokens
            if (b == "mmlu_pro" and args.mmlu_max_new_tokens is not None)
            else args.max_new_tokens
        )
        print(
            f"[fast-eval] Evaluating {b} (limit={args.limit}, B={args.batch_size}, "
            f"max_new={max_nt}, thinking={args.enable_thinking}, "
            f"temp={temperature}, top_p={args.top_p}, top_k={args.top_k}, pp={presence_penalty}) ...",
            flush=True,
        )
        results[b] = evaluate_benchmark_fast(
            benchmark=b,
            model=model,
            tokenizer=tokenizer,
            data_dir=Path(args.data_dir),
            limit=args.limit,
            batch_size=args.batch_size,
            max_new_tokens=max_nt,
            seed=args.seed,
            enable_thinking=args.enable_thinking,
            temperature=temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=presence_penalty,
            data_file=args.mmlu_file if b == "mmlu_pro" else args.livebench_file,
            use_cuda_graph=not args.no_cuda_graph,
            verbose=True,
        )

    peak_vram = allocated = None
    if torch.cuda.is_available():
        peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
        allocated = torch.cuda.memory_allocated() / (1024**3)

    total_tokens = sum(
        r.get("timing", {}).get("generated_tokens_estimate", 0) for r in results.values()
    )
    total_gen_time = sum(
        r.get("timing", {}).get("generation_time_sec", 0.0) for r in results.values()
    )
    output = {
        "metadata": {
            "model": args.model,
            "checkpoint": args.checkpoint,
            "benchmarks": benchmarks,
            "limit": args.limit,
            "data_dir": str(args.data_dir),
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
            "mmlu_max_new_tokens": args.mmlu_max_new_tokens,
            "batch_size": args.batch_size,
            "device": device,
            "dtype": args.dtype,
            "enable_thinking": args.enable_thinking,
            "greedy_decoding": bool(temperature <= 0.0),
            "sampling": {
                "temperature": temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "presence_penalty": presence_penalty,
            },
            "cuda_graph": not args.no_cuda_graph,
            "model_load_time_sec": load_time,
            "generated_tokens_estimate": total_tokens,
            "generation_time_sec": total_gen_time,
            "tokens_per_sec": total_tokens / total_gen_time if total_gen_time > 0 else 0.0,
            "peak_vram_gb": peak_vram,
            "vram_allocated_gb": allocated,
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        },
        "results": results,
        "overall": {
            b: {
                "count": r["count"],
                "accuracy": r["accuracy"],
                "think_closed_rate": r["think_closed_rate"],
                "token_stats": r["token_stats"],
                "tokens_per_sec": r["timing"]["tokens_per_sec"],
                "generation_time_sec": r["timing"]["generation_time_sec"],
            }
            for b, r in results.items()
        },
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print(f"[fast-eval] Wrote {out_path}", flush=True)
    print(json.dumps({"overall": output["overall"], "peak_vram_gb": peak_vram}, indent=2), flush=True)


if __name__ == "__main__":
    main()
