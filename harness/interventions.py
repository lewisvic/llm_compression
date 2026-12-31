"""Compression interventions adapted from /workspace/compression.md.

Implemented for general transformer blocks, with explicit support for Qwen3.5's
gated MLP (gate_proj / up_proj / down_proj) and hybrid attention blocks.

Design principles:
  * operate on named modules discovered from the loaded model;
  * every compressed representation reports its real stored elements and bytes
    (including integer codes and index buffers, which in the blog are counted as
    parameters / bytes too);
  * custom modules support save/reload and fast cached inference.
"""
from __future__ import annotations

import math
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lattice import G_DIM as LAT_G, R_BOUND as LAT_R, lattice_unrank
from .model_utils import (
    find_decoder_layers,
    find_mlp_modules,
    get_module_by_name,
    get_text_model,
    module_device,
)


# ---------------------------------------------------------------------------
# Custom modules
# ---------------------------------------------------------------------------


class FactorizedLinear(nn.Module):
    """W (out, in) ~= weight_b (out, r) @ weight_a (r, in), optional bias."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        bias: bool = False,
        dtype: Optional[torch.dtype] = None,
        device=None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        kw = {"dtype": dtype, "device": device}
        self.weight_a = nn.Parameter(torch.empty(rank, in_features, **kw))
        self.weight_b = nn.Parameter(torch.empty(out_features, rank, **kw))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **kw))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.weight_a), self.weight_b, self.bias)

    @torch.no_grad()
    def dense_weight(self) -> torch.Tensor:
        return self.weight_b @ self.weight_a

    def storage_stats(self) -> Dict[str, Any]:
        tensors = [self.weight_a, self.weight_b]
        if self.bias is not None:
            tensors.append(self.bias)
        total_elems = sum(t.numel() for t in tensors)
        total_bytes = sum(t.numel() * t.element_size() for t in tensors)
        return {
            "kind": "factorized",
            "stored_params": total_elems,
            "integer_elements": 0,
            "integer_bytes": 0,
            "stored_bytes": total_bytes,
            "tensors": [(tuple(t.shape), str(t.dtype)) for t in tensors],
        }


class SparseLinear(nn.Module):
    """Compact unstructured sparse linear: values + int indices (COO-ish flat).

    Position indices are not counted as parameters (matching the blog), but are
    counted in stored bytes.  The dense matrix is reconstructed for matmul and
    cached for grad-free inference.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        nnz: int,
        bias: bool = False,
        dtype: Optional[torch.dtype] = None,
        device=None,
        index_dtype: torch.dtype = torch.int32,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.nnz = nnz
        self.register_buffer("indices", torch.zeros(nnz, dtype=index_dtype, device=device))
        self.values = nn.Parameter(torch.zeros(nnz, dtype=dtype or torch.float32, device=device))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype or torch.float32, device=device))
        else:
            self.register_parameter("bias", None)
        self._cache: Optional[torch.Tensor] = None

    def _apply(self, fn, recurse=True):
        self._cache = None
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._cache = None
        return super()._load_from_state_dict(*args, **kwargs)

    def invalidate_cache(self):
        self._cache = None

    def dense_weight(self) -> torch.Tensor:
        use_cache = (not self.training) and (not torch.is_grad_enabled())
        if use_cache and self._cache is not None:
            return self._cache
        w = torch.zeros(
            self.out_features * self.in_features,
            dtype=self.values.dtype,
            device=self.values.device,
        )
        w = w.scatter(0, self.indices.long(), self.values)
        w = w.view(self.out_features, self.in_features)
        if use_cache:
            self._cache = w.detach()
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dense_weight(), self.bias)

    def storage_stats(self) -> Dict[str, Any]:
        val_elems = self.values.numel() + (self.bias.numel() if self.bias is not None else 0)
        val_bytes = self.values.numel() * self.values.element_size()
        if self.bias is not None:
            val_bytes += self.bias.numel() * self.bias.element_size()
        idx_bytes = self.indices.numel() * self.indices.element_size()
        return {
            "kind": "sparse_compact",
            "stored_params": val_elems,
            "integer_elements": self.indices.numel(),
            "integer_bytes": idx_bytes,
            "stored_bytes": val_bytes + idx_bytes,
            "tensors": [
                (tuple(self.values.shape), str(self.values.dtype)),
                (tuple(self.indices.shape), str(self.indices.dtype)),
            ],
        }


def _factorials(g: int, device=None) -> torch.Tensor:
    vals = [1]
    for i in range(1, g + 1):
        vals.append(vals[-1] * i)
    return torch.tensor(vals, dtype=torch.int64, device=device)


def permutation_bits(g: int) -> int:
    return max(1, (math.factorial(g) - 1).bit_length())


def encode_permutations(order: torch.Tensor) -> torch.Tensor:
    """Lehmer rank for permutations in `order` (N, G)."""
    n, g = order.shape
    device = order.device
    fact = _factorials(g, device)
    rank = torch.zeros(n, dtype=torch.int64, device=device)
    avail = torch.ones((n, g), dtype=torch.bool, device=device)
    ar = torch.arange(g, dtype=torch.int64, device=device)
    for i in range(g):
        val = order[:, i]
        less = (avail & (ar.unsqueeze(0) < val.unsqueeze(1))).sum(dim=1)
        rank = rank + less * fact[g - 1 - i]
        avail.scatter_(1, val.unsqueeze(1), False)
    return rank


def decode_permutations(rank: torch.Tensor, g: int) -> torch.Tensor:
    n = rank.shape[0]
    device = rank.device
    fact = _factorials(g, device)
    r = rank.clone()
    order = torch.zeros((n, g), dtype=torch.int64, device=device)
    avail = torch.ones((n, g), dtype=torch.bool, device=device)
    for i in range(g):
        f = fact[g - 1 - i]
        idx = r // f
        r = r % f
        cum = avail.to(torch.int16).cumsum(dim=1)
        target = idx.unsqueeze(1) + 1
        pos = (cum == target).to(torch.uint8).argmax(dim=1)
        order[:, i] = pos
        avail.scatter_(1, pos.unsqueeze(1), False)
    return order


@torch.no_grad()
def canonicalize_groups(wgroups: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fold groups (N, G) under signed permutations to non-negative sorted vectors."""
    abs_w = wgroups.abs()
    order = torch.argsort(abs_w, dim=1, descending=True, stable=True)
    canonical = torch.gather(abs_w, 1, order)
    signed = torch.gather(wgroups, 1, order)
    signs_neg = signed < 0
    return canonical, order, signs_neg


@torch.no_grad()
def _assign_to_templates(canonical: torch.Tensor, templates: torch.Tensor, chunk: int = 32768) -> torch.Tensor:
    n = canonical.shape[0]
    device = canonical.device
    ids = torch.empty(n, dtype=torch.int64, device=device)
    t_sq = templates.pow(2).sum(dim=1)
    for s in range(0, n, chunk):
        c = canonical[s:s + chunk]
        d = c.pow(2).sum(dim=1, keepdim=True) - 2.0 * (c @ templates.t()) + t_sq.unsqueeze(0)
        ids[s:s + chunk] = d.argmin(dim=1)
    return ids


@torch.no_grad()
def kmeans_canonical(
    canonical: torch.Tensor,
    k: int,
    iters: int = 12,
    seed: int = 0,
    chunk: int = 32768,
) -> torch.Tensor:
    """K-means on sorted canonical vectors; returns templates sorted descending."""
    n, g = canonical.shape
    k = max(1, min(k, n))
    device = canonical.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    if n <= 2_000_000:
        perm = torch.randperm(n, device=device, generator=gen)[:k]
    else:
        perm = torch.randint(0, n, (k,), device=device, generator=gen)
    templates = canonical[perm].clone()
    templates, _ = torch.sort(templates, dim=1, descending=True)
    for _ in range(max(0, iters)):
        ids = _assign_to_templates(canonical, templates, chunk=chunk)
        sums = torch.zeros_like(templates)
        counts = torch.zeros(k, dtype=torch.float32, device=device)
        # Accumulate in chunks to avoid large indexed add memory.
        for s in range(0, n, chunk):
            c = canonical[s:s + chunk]
            i = ids[s:s + chunk]
            sums.index_add_(0, i, c)
            counts.index_add_(0, i, torch.ones(i.shape[0], dtype=torch.float32, device=device))
        empty = counts == 0
        if empty.any():
            # Reseed empty clusters from random canonical vectors.
            rnd = torch.randint(0, n, (int(empty.sum()),), device=device, generator=gen)
            sums[empty] = canonical[rnd]
            counts[empty] = 1.0
        templates = sums / counts.unsqueeze(1)
        templates, _ = torch.sort(templates, dim=1, descending=True)
    return templates


@torch.no_grad()
def choose_group_size(in_features: int, preferred: Sequence[int] = (16, 8, 4, 2)) -> int:
    for g in preferred:
        if in_features % g == 0:
            return g
    return 1


@torch.no_grad()
def vq_encode_weights(
    weight: torch.Tensor,
    k: int = 256,
    group_size: Optional[int] = None,
    iters: int = 12,
    seed: int = 0,
    device: Optional[torch.device] = None,
    provided_codebook: Optional[torch.Tensor] = None,
    chunk: int = 32768,
) -> Dict[str, Any]:
    """Encode a weight matrix with template + signed-permutation codes.

    Each group of G weights is stored as two integers: template id and a packed
    symmetry code (Lehmer permutation rank | sign bits).
    """
    out_f, in_f = weight.shape
    g = group_size or choose_group_size(in_f)
    if g < 1 or in_f % g != 0:
        raise ValueError(f"group_size={g} does not divide in_features={in_f}")
    if g > 20:
        raise ValueError("group_size too large for packed symmetry code")
    dev = device or weight.device
    wg = weight.detach().float().to(dev).reshape(-1, g)
    n_groups = wg.shape[0]
    canonical, order, signs_neg = canonicalize_groups(wg)
    if provided_codebook is not None:
        templates = provided_codebook.detach().float().to(dev)
        if templates.shape[1] != g:
            raise ValueError("codebook group size mismatch")
        k_eff = templates.shape[0]
        ids = _assign_to_templates(canonical, templates, chunk=chunk)
    else:
        k_eff = max(1, min(k, n_groups))
        templates = kmeans_canonical(canonical, k_eff, iters=iters, seed=seed, chunk=chunk)
        ids = _assign_to_templates(canonical, templates, chunk=chunk)
    pbits = permutation_bits(g)
    perm_rank = encode_permutations(order)
    sign_mask = torch.zeros(n_groups, dtype=torch.int64, device=dev)
    for j in range(g):
        sign_mask |= signs_neg[:, j].long() << j
    assert pbits + g <= 63, f"symmetry code overflow: pbits={pbits}, g={g}"
    sym = perm_rank | (sign_mask << pbits)
    id_dtype = torch.uint16 if k_eff <= 65535 else torch.int32
    codebook = templates.to(dtype=weight.dtype if weight.dtype.is_floating_point else torch.float32)
    return {
        "codebook": codebook,
        "template_ids": ids.to(id_dtype),
        "sym_codes": sym.to(torch.uint64),
        "group_size": g,
        "n_groups": n_groups,
        "rank": k_eff,
        "perm_bits": pbits,
        "shape": tuple(weight.shape),
    }


@torch.no_grad()
def vq_decode_weights(
    codebook: torch.Tensor,
    template_ids: torch.Tensor,
    sym_codes: torch.Tensor,
    shape: Tuple[int, int],
    group_size: int,
    perm_bits: Optional[int] = None,
    out_dtype: Optional[torch.dtype] = None,
    chunk: int = 65536,
) -> torch.Tensor:
    g = group_size
    out_f, in_f = shape
    n_groups = template_ids.numel()
    assert n_groups * g == out_f * in_f, (n_groups, g, shape)
    pbits = perm_bits if perm_bits is not None else permutation_bits(g)
    device = codebook.device
    target_dtype = out_dtype or codebook.dtype
    w_flat = torch.empty(n_groups * g, dtype=target_dtype, device=device)
    low_mask = (1 << pbits) - 1
    sign_mask_all = (1 << g) - 1
    for s in range(0, n_groups, chunk):
        e = min(n_groups, s + chunk)
        ids = template_ids[s:e].long()
        sym = sym_codes[s:e].to(torch.int64)
        rank = sym & low_mask
        sign_bits = (sym >> pbits) & sign_mask_all
        order = decode_permutations(rank, g)
        t = codebook[ids].float()  # (n, G)
        signs = torch.ones_like(t)
        for j in range(g):
            neg = ((sign_bits >> j) & 1).bool()
            signs[:, j] = torch.where(neg, -signs[:, j], signs[:, j])
        signed = t * signs
        out_g = torch.zeros_like(signed)
        out_g.scatter_(1, order, signed)
        w_flat[s * g:e * g] = out_g.reshape(-1).to(target_dtype)
    return w_flat.view(out_f, in_f)


class VQLinear(nn.Module):
    """Linear layer stored as permutation-code vector quantized weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int,
        rank: int,
        bias: bool = False,
        dtype: Optional[torch.dtype] = None,
        device=None,
        codebook: Optional[torch.Tensor] = None,
        perm_bits: Optional[int] = None,
        id_dtype: torch.dtype = torch.uint16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.rank = rank
        self.perm_bits = perm_bits if perm_bits is not None else permutation_bits(group_size)
        self.n_groups = (in_features * out_features) // group_size
        dt = dtype or torch.float32
        if codebook is None:
            codebook = torch.zeros(rank, group_size, dtype=dt, device=device)
        else:
            codebook = codebook.detach().to(dtype=dt, device=device)
            self.rank = codebook.shape[0]
        self.codebook = nn.Parameter(codebook, requires_grad=False)
        self.register_buffer("template_ids", torch.zeros(self.n_groups, dtype=id_dtype, device=device))
        self.register_buffer("sym_codes", torch.zeros(self.n_groups, dtype=torch.uint64, device=device))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=dt, device=device))
        else:
            self.register_parameter("bias", None)
        self._cache: Optional[torch.Tensor] = None

    def _apply(self, fn, recurse=True):
        self._cache = None
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._cache = None
        return super()._load_from_state_dict(*args, **kwargs)

    def invalidate_cache(self):
        self._cache = None

    def dense_weight(self) -> torch.Tensor:
        use_cache = (not self.training) and (not torch.is_grad_enabled())
        if use_cache and self._cache is not None:
            return self._cache
        dtype = self.codebook.dtype
        w = vq_decode_weights(
            self.codebook,
            self.template_ids,
            self.sym_codes,
            (self.out_features, self.in_features),
            self.group_size,
            perm_bits=self.perm_bits,
            out_dtype=dtype,
        )
        if use_cache:
            self._cache = w.detach()
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dense_weight(), self.bias)

    def storage_stats(self) -> Dict[str, Any]:
        codebook_elems = self.codebook.numel()
        id_elems = self.template_ids.numel()
        sym_elems = self.sym_codes.numel()
        codebook_bytes = self.codebook.numel() * self.codebook.element_size()
        id_bytes = self.template_ids.numel() * self.template_ids.element_size()
        sym_bytes = self.sym_codes.numel() * self.sym_codes.element_size()
        bias_elems = self.bias.numel() if self.bias is not None else 0
        bias_bytes = self.bias.numel() * self.bias.element_size() if self.bias is not None else 0
        # Blog convention: templates + both integer codes per group count as params.
        return {
            "kind": "vq_permutation",
            "stored_params": codebook_elems + id_elems + sym_elems + bias_elems,
            "integer_elements": id_elems + sym_elems,
            "integer_bytes": id_bytes + sym_bytes,
            "stored_bytes": codebook_bytes + id_bytes + sym_bytes + bias_bytes,
            "codebook_params": codebook_elems,
            "bias_params": bias_elems,
            "n_groups": self.n_groups,
            "group_size": self.group_size,
            "rank": self.rank,
            "tensors": [
                (tuple(self.codebook.shape), str(self.codebook.dtype)),
                (tuple(self.template_ids.shape), str(self.template_ids.dtype)),
                (tuple(self.sym_codes.shape), str(self.sym_codes.dtype)),
            ],
        }


class Int8Linear(nn.Module):
    """Simple reference baseline: per-row symmetric int8 weight quantization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        dtype: Optional[torch.dtype] = None,
        device=None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("qweight", torch.zeros((out_features, in_features), dtype=torch.int8, device=device))
        self.register_buffer("scales", torch.zeros(out_features, dtype=torch.float16, device=device))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype or torch.float16, device=device))
        else:
            self.register_parameter("bias", None)
        self._cache: Optional[torch.Tensor] = None

    def _apply(self, fn, recurse=True):
        self._cache = None
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._cache = None
        return super()._load_from_state_dict(*args, **kwargs)

    def dense_weight(self) -> torch.Tensor:
        if not torch.is_grad_enabled() and self._cache is not None:
            return self._cache
        w = self.qweight.float() * self.scales.float().unsqueeze(1)
        out_dtype = self.bias.dtype if self.bias is not None else torch.float16
        w = w.to(out_dtype)
        if not torch.is_grad_enabled():
            self._cache = w.detach()
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dense_weight().to(x.dtype), self.bias)

    def storage_stats(self) -> Dict[str, Any]:
        q_bytes = self.qweight.numel() * self.qweight.element_size()
        s_bytes = self.scales.numel() * self.scales.element_size()
        bias_elems = self.bias.numel() if self.bias is not None else 0
        bias_bytes = self.bias.numel() * self.bias.element_size() if self.bias is not None else 0
        return {
            "kind": "int8_row",
            "stored_params": self.qweight.numel() + self.scales.numel() + bias_elems,
            "integer_elements": self.qweight.numel(),
            "integer_bytes": q_bytes,
            "stored_bytes": q_bytes + s_bytes + bias_bytes,
            "tensors": [
                (tuple(self.qweight.shape), str(self.qweight.dtype)),
                (tuple(self.scales.shape), str(self.scales.dtype)),
            ],
        }



class GroupInt8Linear(nn.Module):
    """Per-group symmetric int8 weight quantization (reference extension).

    Groups of ``group_size`` weights along the input dimension of each output
    row share one fp16 scale.  This is still purely a quantization baseline,
    not the mechanistic intervention path.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 128,
        bias: bool = False,
        dtype: Optional[torch.dtype] = None,
        device=None,
    ):
        super().__init__()
        if in_features % group_size != 0:
            raise ValueError(f"group_size={group_size} does not divide in_features={in_features}")
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = int(group_size)
        self.n_groups_per_row = in_features // self.group_size
        self.register_buffer("qweight", torch.zeros((out_features, in_features), dtype=torch.int8, device=device))
        self.register_buffer("scales", torch.zeros((out_features, self.n_groups_per_row), dtype=torch.float16, device=device))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype or torch.float16, device=device))
        else:
            self.register_parameter("bias", None)
        self._cache: Optional[torch.Tensor] = None

    def _apply(self, fn, recurse=True):
        self._cache = None
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._cache = None
        return super()._load_from_state_dict(*args, **kwargs)

    def invalidate_cache(self):
        self._cache = None

    def dense_weight(self) -> torch.Tensor:
        if not torch.is_grad_enabled() and self._cache is not None:
            return self._cache
        w = self.qweight.float().reshape(self.out_features, self.n_groups_per_row, self.group_size)
        w = (w * self.scales.float().unsqueeze(2)).reshape(self.out_features, self.in_features)
        out_dtype = self.bias.dtype if self.bias is not None else torch.float16
        w = w.to(out_dtype)
        if not torch.is_grad_enabled():
            self._cache = w.detach()
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dense_weight().to(x.dtype), self.bias)

    def storage_stats(self) -> Dict[str, Any]:
        q_bytes = self.qweight.numel() * self.qweight.element_size()
        s_bytes = self.scales.numel() * self.scales.element_size()
        bias_elems = self.bias.numel() if self.bias is not None else 0
        bias_bytes = self.bias.numel() * self.bias.element_size() if self.bias is not None else 0
        return {
            "kind": "int8_group",
            "stored_params": self.qweight.numel() + self.scales.numel() + bias_elems,
            "integer_elements": self.qweight.numel(),
            "integer_bytes": q_bytes,
            "stored_bytes": q_bytes + s_bytes + bias_bytes,
            "group_size": self.group_size,
            "tensors": [
                (tuple(self.qweight.shape), str(self.qweight.dtype)),
                (tuple(self.scales.shape), str(self.scales.dtype)),
            ],
        }


class _LatticeRowScaleLinearFn(torch.autograd.Function):
    """Linear y = x W^T with W = (s1_f16 / div) * Q for fixed integer matrix Q.

    Stores Q directly (exact in bfloat16 for |Q| <= 256, else float32) and avoids
    materializing dense W or computing grad_W in backward. Since s is per-row:
      y_u = x @ Q^T,  y = y_u * s_f
      grad_x = (grad_out * s_f) @ Q
      grad_s = sum_tokens(grad_out * y_u) / div   (STE through fp16 scale cast)
    """
    @staticmethod
    def forward(ctx, x, Q_mat, s_fp32, scale_div: float):
        sd = float(scale_div)
        s_f = s_fp32.to(torch.float16).float() / sd  # (out_f,)
        Q_x = Q_mat if Q_mat.dtype == x.dtype else Q_mat.to(dtype=x.dtype)
        y_u = torch.nn.functional.linear(x, Q_x)
        y = (y_u.float() * s_f).to(x.dtype)
        ctx.save_for_backward(y_u, Q_mat, s_fp32)
        ctx.scale_div = sd
        ctx.x_dtype = x.dtype
        return y

    @staticmethod
    def backward(ctx, grad_out):
        y_u, Q_mat, s_fp32 = ctx.saved_tensors
        sd = ctx.scale_div
        s_f = s_fp32.to(torch.float16).float() / sd
        Q_x = Q_mat if Q_mat.dtype == ctx.x_dtype else Q_mat.to(dtype=ctx.x_dtype)
        grad_x = None
        if ctx.needs_input_grad[0]:
            go_s = (grad_out.float() * s_f).to(Q_x.dtype)
            grad_x = go_s.matmul(Q_x).to(ctx.x_dtype)
        out_f = s_fp32.shape[0]
        gs = (grad_out.reshape(-1, out_f).float() * y_u.reshape(-1, out_f).float()).sum(dim=0) / sd
        return grad_x, None, gs.to(s_fp32.dtype), None


class LatticeLinear(nn.Module):
    """16D lattice-coded linear layer (blog Step 9 + optional Step 11 residual code).

    Stored representation per output row:
      * codes: int64 (n_groups,) of indices in [0, 9019406024611131553) — one integer per 16 weights
      * scales: fp16 (1 per row, shared by all groups in that row)
      * codes2 (optional, residual=True): second integer per group at scale s1/scale2_div
    Decoded dense weights are cached during inference (torch.is_grad_enabled() == False)
    for speed, exactly like GroupInt8Linear / VQLinear. Storage stats count only the
    stored codes/scales/bias (never the runtime cache).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 16,
        residual: bool = False,
        scale2_div: float = 8.0,
        bias: bool = False,
        weight_dtype: torch.dtype = torch.bfloat16,
        device=None,
    ):
        super().__init__()
        if group_size != 16 or in_features % group_size != 0:
            raise ValueError(f"lattice code requires group_size=16 and 16 | in_features; got {group_size}, {in_features}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.n_groups = int(in_features) // 16
        self.residual = bool(residual)
        self.scale2_div = float(scale2_div)
        self.weight_dtype_str = str(weight_dtype).replace("torch.", "")
        self.register_buffer("codes", torch.zeros((out_features, self.n_groups), dtype=torch.int64, device=device))
        self.register_buffer("scales", torch.zeros(out_features, dtype=torch.float16, device=device))
        self.register_buffer("codes2", torch.zeros((out_features, self.n_groups), dtype=torch.int64, device=device) if residual else None)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=weight_dtype, device=device))
        else:
            self.register_parameter("bias", None)
        self._cache: Optional[torch.Tensor] = None
        self._non_owning_shared = False
        self._shared_source_name: Optional[str] = None

    @property
    def weight_dtype(self) -> torch.dtype:
        return getattr(torch, self.weight_dtype_str)

    def _apply(self, fn, recurse=True):
        self._cache = None
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._cache = None
        return super()._load_from_state_dict(*args, **kwargs)

    def invalidate_cache(self):
        self._cache = None

    def share_storage_from(self, other: "LatticeLinear", source_name: Optional[str] = None):
        """Share codes/scales buffers with another lattice module (e.g. tied embed/lm_head)."""
        assert other.group_size == self.group_size and other.n_groups == self.n_groups
        self.codes = other.codes
        self.scales = other.scales
        self.codes2 = other.codes2 if other.codes2 is not None else None
        self.residual = bool(other.residual and other.codes2 is not None)
        self.scale2_div = float(other.scale2_div)
        self.weight_dtype_str = other.weight_dtype_str
        self._non_owning_shared = True
        self._shared_source_name = source_name
        self._cache = None

    def _decode_rows_fp32(self, r0: int, r1: int) -> torch.Tensor:
        from .lattice import get_lattice_table
        table, _ = get_lattice_table(self.codes.device)
        nr = r1 - r0
        ng = self.n_groups
        z1 = lattice_unrank(self.codes[r0:r1].reshape(-1), table=table).reshape(nr, ng, LAT_G).float()
        # Round scale to fp16 in forward even during scale recovery (where master scales are fp32)
        # so training forward pass matches deployed fp16-scale decoding exactly.
        s1_f = self.scales[r0:r1].to(torch.float16).float()
        s1 = s1_f.view(nr, 1, 1)
        w = z1 * s1
        if self.codes2 is not None:
            z2 = lattice_unrank(self.codes2[r0:r1].reshape(-1), table=table).reshape(nr, ng, LAT_G).float()
            s2 = (s1_f / self.scale2_div).view(nr, 1, 1)
            w = w + z2 * s2
        return w.reshape(nr, self.in_features)

    def dense_weight(self) -> torch.Tensor:
        need_grad = bool(torch.is_grad_enabled() and self.scales.requires_grad)
        if not need_grad and self._cache is not None:
            return self._cache
        w = torch.empty((self.out_features, self.in_features), dtype=self.weight_dtype, device=self.codes.device)
        rows_per_chunk = max(1, min(self.out_features, 32768 // max(1, self.n_groups)))
        if need_grad:
            chunks = []
            for r0 in range(0, self.out_features, rows_per_chunk):
                r1 = min(self.out_features, r0 + rows_per_chunk)
                chunks.append(self._decode_rows_fp32(r0, r1).to(self.weight_dtype))
            w_out = torch.cat(chunks, dim=0)
        else:
            with torch.no_grad():
                for r0 in range(0, self.out_features, rows_per_chunk):
                    r1 = min(self.out_features, r0 + rows_per_chunk)
                    w[r0:r1].copy_(self._decode_rows_fp32(r0, r1).to(self.weight_dtype))
            w_out = w
            self._cache = w_out
        return w_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Q_tr = getattr(self, "_Q_train", None)
        alpha_tr = getattr(self, "_alpha_train", None)
        if Q_tr is not None and torch.is_grad_enabled():
            if alpha_tr is not None and alpha_tr.requires_grad:
                s_eff = self._s_init_train * alpha_tr
                y = _LatticeRowScaleLinearFn.apply(x, Q_tr, s_eff, float(getattr(self, "_train_scale_div", self.scale2_div)))
                return y + self.bias if self.bias is not None else y
            if self.scales.requires_grad:
                y = _LatticeRowScaleLinearFn.apply(x, Q_tr, self.scales, float(getattr(self, "_train_scale_div", self.scale2_div)))
                return y + self.bias if self.bias is not None else y
        w = self.dense_weight()
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
        return F.linear(x, w, self.bias)

    def storage_stats(self) -> Dict[str, Any]:
        c_bytes = self.codes.numel() * self.codes.element_size()
        s_bytes = self.scales.numel() * self.scales.element_size()
        c2_bytes = self.codes2.numel() * self.codes2.element_size() if self.codes2 is not None else 0
        c2_elems = self.codes2.numel() if self.codes2 is not None else 0
        bias_elems = self.bias.numel() if self.bias is not None else 0
        bias_bytes = self.bias.numel() * self.bias.element_size() if self.bias is not None else 0
        return {
            "kind": "lattice",
            "stored_params": self.codes.numel() + c2_elems + self.scales.numel() + bias_elems,
            "integer_elements": self.codes.numel() + c2_elems,
            "integer_bytes": c_bytes + c2_bytes,
            "stored_bytes": c_bytes + c2_bytes + s_bytes + bias_bytes,
            "group_size": self.group_size,
            "n_codes_per_group": 2 if self.codes2 is not None else 1,
            "code_dim": LAT_G,
            "radius_sq_max": LAT_R,
            "_non_owning_shared": bool(self._non_owning_shared),
            "tensors": [(tuple(t.shape), str(t.dtype)) for t in self.storage_tensors()],
        }

    def storage_tensors(self) -> List[torch.Tensor]:
        ts = [self.codes, self.scales]
        if self.codes2 is not None:
            ts.append(self.codes2)
        if self.bias is not None:
            ts.append(self.bias)
        return ts


class LatticeEmbedding(nn.Module):
    """Lattice-coded token embedding table.

    Unlike cached linear weights, forward() decodes only the unique token IDs in the
    current batch, so the full dense embedding table is NEVER materialized in HBM.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        group_size: int = 16,
        residual: bool = False,
        scale2_div: float = 8.0,
        weight_dtype: torch.dtype = torch.bfloat16,
        padding_idx: Optional[int] = None,
        device=None,
    ):
        super().__init__()
        if group_size != 16 or embedding_dim % group_size != 0:
            raise ValueError(f"lattice embedding requires group_size=16 and 16 | embedding_dim; got {group_size}, {embedding_dim}")
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.in_features = int(embedding_dim)
        self.out_features = int(num_embeddings)
        self.group_size = int(group_size)
        self.n_groups = int(embedding_dim) // 16
        self.residual = bool(residual)
        self.scale2_div = float(scale2_div)
        self.padding_idx = padding_idx
        self.weight_dtype_str = str(weight_dtype).replace("torch.", "")
        self.register_buffer("codes", torch.zeros((num_embeddings, self.n_groups), dtype=torch.int64, device=device))
        self.register_buffer("scales", torch.zeros(num_embeddings, dtype=torch.float16, device=device))
        self.register_buffer("codes2", torch.zeros((num_embeddings, self.n_groups), dtype=torch.int64, device=device) if residual else None)
        self.register_parameter("bias", None)
        self._non_owning_shared = False
        self._shared_source_name: Optional[str] = None

    @property
    def weight_dtype(self) -> torch.dtype:
        return getattr(torch, self.weight_dtype_str)

    def _decode_token_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        from .lattice import get_lattice_table
        table, _ = get_lattice_table(self.codes.device)
        ng = self.n_groups
        out = torch.empty(token_ids.numel(), self.embedding_dim, dtype=self.weight_dtype, device=self.codes.device)
        chunk = max(1, 131072 // max(1, ng))
        for s in range(0, token_ids.numel(), chunk):
            e = min(token_ids.numel(), s + chunk)
            ids = token_ids[s:e]
            z1 = lattice_unrank(self.codes[ids].reshape(-1), table=table).reshape(e - s, ng, LAT_G).float()
            s1 = self.scales[ids].float().view(e - s, 1, 1)
            w = z1 * s1
            if self.codes2 is not None:
                z2 = lattice_unrank(self.codes2[ids].reshape(-1), table=table).reshape(e - s, ng, LAT_G).float()
                w = w + z2 * (s1 / self.scale2_div)
            out[s:e].copy_(w.reshape(e - s, self.embedding_dim).to(self.weight_dtype))
        return out

    def invalidate_cache(self):
        # No dense table cache is kept; hook for generic cache-reset loops.
        return None

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat = input_ids.reshape(-1)
        uniq, inv = torch.unique(flat, sorted=True, return_inverse=True)
        out_u = self._decode_token_ids(uniq)
        out = out_u[inv].reshape(*input_ids.shape, self.embedding_dim)
        return out

    def storage_stats(self) -> Dict[str, Any]:
        c_bytes = self.codes.numel() * self.codes.element_size()
        s_bytes = self.scales.numel() * self.scales.element_size()
        c2_bytes = self.codes2.numel() * self.codes2.element_size() if self.codes2 is not None else 0
        c2_elems = self.codes2.numel() if self.codes2 is not None else 0
        return {
            "kind": "lattice_embedding",
            "stored_params": self.codes.numel() + c2_elems + self.scales.numel(),
            "integer_elements": self.codes.numel() + c2_elems,
            "integer_bytes": c_bytes + c2_bytes,
            "stored_bytes": c_bytes + c2_bytes + s_bytes,
            "group_size": self.group_size,
            "n_codes_per_group": 2 if self.codes2 is not None else 1,
            "_non_owning_shared": bool(self._non_owning_shared),
            "tensors": [(tuple(t.shape), str(t.dtype)) for t in self.storage_tensors()],
        }

    def storage_tensors(self) -> List[torch.Tensor]:
        ts = [self.codes, self.scales]
        if self.codes2 is not None:
            ts.append(self.codes2)
        return ts


class GroupInt4Linear(nn.Module):
    """Packed symmetric int4 group-quantized linear (two 4-bit weights per uint8 byte).

    Used as a quantization comparison/fallback against lattice codes.
    """

    def __init__(self, in_features: int, out_features: int, group_size: int = 64,
                 bias: bool = False, weight_dtype: torch.dtype = torch.bfloat16, device=None):
        super().__init__()
        if group_size <= 0 or in_features % group_size != 0 or in_features % 2 != 0:
            raise ValueError(f"invalid group_size={group_size} for in_features={in_features}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.n_groups = int(in_features) // int(group_size)
        self.weight_dtype_str = str(weight_dtype).replace("torch.", "")
        self.register_buffer("qweight", torch.zeros(out_features, in_features // 2, dtype=torch.uint8, device=device))
        self.register_buffer("scales", torch.zeros(out_features, self.n_groups, dtype=torch.float16, device=device))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=weight_dtype, device=device))
        else:
            self.register_parameter("bias", None)
        self._cache: Optional[torch.Tensor] = None

    @property
    def weight_dtype(self) -> torch.dtype:
        return getattr(torch, self.weight_dtype_str)

    def _apply(self, fn, recurse=True):
        self._cache = None
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._cache = None
        return super()._load_from_state_dict(*args, **kwargs)

    def invalidate_cache(self):
        self._cache = None

    def dense_weight(self) -> torch.Tensor:
        if not torch.is_grad_enabled() and self._cache is not None:
            return self._cache
        lo = (self.qweight & 0x0F).to(torch.int16)
        hi = ((self.qweight >> 4) & 0x0F).to(torch.int16)
        lo = torch.where(lo >= 8, lo - 16, lo).float()
        hi = torch.where(hi >= 8, hi - 16, hi).float()
        q = torch.stack([lo, hi], dim=-1).reshape(self.out_features, self.in_features)
        q = q.reshape(self.out_features, self.n_groups, self.group_size) * self.scales.float().unsqueeze(-1)
        w = q.reshape(self.out_features, self.in_features).to(self.weight_dtype)
        if not torch.is_grad_enabled():
            self._cache = w
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dense_weight()
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
        return F.linear(x, w, self.bias)

    def storage_stats(self) -> Dict[str, Any]:
        q_bytes = self.qweight.numel() * self.qweight.element_size()
        s_bytes = self.scales.numel() * self.scales.element_size()
        bias_elems = self.bias.numel() if self.bias is not None else 0
        bias_bytes = self.bias.numel() * self.bias.element_size() if self.bias is not None else 0
        return {
            "kind": "int4_group_packed",
            "stored_params": self.qweight.numel() + self.scales.numel() + bias_elems,
            "integer_elements": self.qweight.numel(),
            "integer_bytes": q_bytes,
            "stored_bytes": q_bytes + s_bytes + bias_bytes,
            "group_size": self.group_size,
            "weight_bits": 4,
            "tensors": [(tuple(t.shape), str(t.dtype)) for t in self.storage_tensors()],
        }

    def storage_tensors(self) -> List[torch.Tensor]:
        ts = [self.qweight, self.scales]
        if self.bias is not None:
            ts.append(self.bias)
        return ts



CUSTOM_MODULE_TYPES = (FactorizedLinear, SparseLinear, VQLinear, Int8Linear, GroupInt8Linear,
                       LatticeLinear, LatticeEmbedding, GroupInt4Linear)


# ---------------------------------------------------------------------------
# FFN activation-calibrated unit pruning
# ---------------------------------------------------------------------------


def _mlp_importance_hook(stats: Dict[str, Any], mlp: nn.Module):
    """Return a hook that accumulates squared output contribution per unit."""

    def hook(module, inputs, output):
        if not inputs:
            return
        x = inputs[0]
        if x.device.type == "meta":
            return
        with torch.no_grad():
            gate = module.gate_proj(x)
            up = module.up_proj(x)
            acts = module.act_fn(gate) * up  # (..., intermediate)
            # Contribution of unit j to MLP output is acts[..., j] * down_proj.weight[:, j].
            down_w = module.down_proj.weight.detach().float()
            col_norm2 = down_w.pow(2).sum(dim=0)  # (intermediate,)
            acts_f = acts.detach().float()
            per_unit_act2 = acts_f.pow(2).sum(dim=tuple(range(acts_f.dim() - 1)))
            stats["importance"] = stats.get("importance", 0) + (per_unit_act2 * col_norm2).cpu()
            stats["tokens"] = stats.get("tokens", 0) + int(acts_f.numel() // acts_f.shape[-1])

    return hook


@torch.no_grad()
def collect_mlp_importance(
    model: nn.Module,
    input_batches: Sequence[torch.Tensor],
    name_filter: Optional[str] = None,
    layer_indices: Optional[Iterable[int]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Run calibration forwards with hooks on gated MLP modules and rank units.

    Captures gate_proj and up_proj outputs (already computed by the model) and
    computes each unit's mean squared output contribution using down_proj column
    norms precomputed once per layer.
    """
    from .model_utils import forward_text_hidden

    entries = find_mlp_modules(model, name_filter=name_filter)
    if layer_indices is not None:
        s = set(layer_indices)
        entries = [e for e in entries if e[0] in s]
    hooks = []
    stats_by_idx: Dict[int, Dict[str, Any]] = {}
    for idx, name, mlp in entries:
        st: Dict[str, Any] = {}
        stats_by_idx[idx] = st
        col_norm2 = mlp.down_proj.weight.detach().float().pow(2).sum(dim=0).cpu()
        tmp: Dict[str, torch.Tensor] = {}

        def gate_hook(module, inputs, output, tmp=tmp):
            tmp["g"] = output.detach()

        def up_hook(module, inputs, output, tmp=tmp):
            tmp["u"] = output.detach()

        def mlp_hook(module, inputs, output, tmp=tmp, col=col_norm2, st=st):
            g = tmp.pop("g", None)
            u = tmp.pop("u", None)
            if g is None or u is None:
                return
            acts = module.act_fn(g) * u
            acts_f = acts.float()
            per_unit = acts_f.pow(2).sum(dim=tuple(range(acts_f.dim() - 1)))
            st["importance"] = st.get("importance", 0) + (per_unit.cpu() * col)
            st["tokens"] = st.get("tokens", 0) + int(acts_f.numel() // acts_f.shape[-1])

        hooks.append(mlp.gate_proj.register_forward_hook(gate_hook))
        hooks.append(mlp.up_proj.register_forward_hook(up_hook))
        hooks.append(mlp.register_forward_hook(mlp_hook))
    try:
        for batch in input_batches:
            forward_text_hidden(model, batch)
    finally:
        for h in hooks:
            h.remove()
    result = {}
    for idx, name, mlp in entries:
        st = stats_by_idx[idx]
        imp = st.get("importance")
        if imp is None:
            imp = torch.zeros(mlp.gate_proj.out_features)
        result[idx] = {
            "name": name,
            "importance": imp.float().cpu(),
            "tokens": st.get("tokens", 0),
            "intermediate_size": int(mlp.gate_proj.out_features),
        }
    return result

def prune_mlp_layer(mlp: nn.Module, keep_indices: Sequence[int]) -> Dict[str, Any]:
    """Structured-prune the gated MLP to the selected intermediate units.

    Slices gate_proj / up_proj rows and down_proj columns, removing exactly
    3 * kept * hidden params (plus any biases) from the layer's dense storage.
    """
    keep = torch.as_tensor(sorted(int(i) for i in keep_indices), dtype=torch.long)
    old_inter = int(mlp.gate_proj.out_features)
    keep = keep.to(mlp.gate_proj.weight.device)
    new_inter = int(keep.numel())
    if new_inter < 1:
        raise ValueError("must keep at least one MLP unit")

    old_params = sum(p.numel() for p in mlp.parameters())
    old_bytes = sum(p.numel() * p.element_size() for p in mlp.parameters())

    gate = mlp.gate_proj
    up = mlp.up_proj
    down = mlp.down_proj
    dt = gate.weight.dtype
    dev = gate.weight.device

    new_gate = nn.Linear(gate.in_features, new_inter, bias=gate.bias is not None, device=dev, dtype=dt)
    new_up = nn.Linear(up.in_features, new_inter, bias=up.bias is not None, device=dev, dtype=dt)
    new_down = nn.Linear(new_inter, down.out_features, bias=down.bias is not None, device=dev, dtype=dt)
    with torch.no_grad():
        new_gate.weight.copy_(gate.weight.index_select(0, keep))
        if gate.bias is not None:
            new_gate.bias.copy_(gate.bias.index_select(0, keep))
        new_up.weight.copy_(up.weight.index_select(0, keep))
        if up.bias is not None:
            new_up.bias.copy_(up.bias.index_select(0, keep))
        new_down.weight.copy_(down.weight.index_select(1, keep))
        if down.bias is not None:
            new_down.bias.copy_(down.bias)
    mlp.gate_proj = new_gate
    mlp.up_proj = new_up
    mlp.down_proj = new_down
    if hasattr(mlp, "intermediate_size"):
        mlp.intermediate_size = new_inter

    new_params = sum(p.numel() for p in mlp.parameters())
    new_bytes = sum(p.numel() * p.element_size() for p in mlp.parameters())
    return {
        "old_intermediate": old_inter,
        "new_intermediate": new_inter,
        "removed_units": old_inter - new_inter,
        "old_params": old_params,
        "new_params": new_params,
        "removed_params": old_params - new_params,
        "old_bytes": old_bytes,
        "new_bytes": new_bytes,
        "keep_indices": keep.cpu().tolist(),
    }


# ---------------------------------------------------------------------------
# Activation-weighted low-rank SVD
# ---------------------------------------------------------------------------


@torch.no_grad()
def collect_module_inputs(
    model: nn.Module,
    input_batches: Sequence[torch.Tensor],
    module_names: Sequence[str],
    max_tokens_per_module: int = 2048,
    storage_dtype: torch.dtype = torch.float16,
) -> Dict[str, torch.Tensor]:
    """Collect a subsample of each target module's input activations on CPU."""
    from .model_utils import forward_text_hidden

    wanted = set(module_names)
    samples: Dict[str, List[torch.Tensor]] = {n: [] for n in module_names}
    counts: Dict[str, int] = {n: 0 for n in module_names}
    n_batches = max(1, len(input_batches))

    def make_hook(name):
        def hook(module, inputs, output):
            if not inputs:
                return
            x = inputs[0].detach()
            if x.device.type == "meta":
                return
            flat = x.reshape(-1, x.shape[-1])
            remaining = max_tokens_per_module - counts[name]
            if remaining <= 0:
                return
            # Per-batch quota so sampled tokens cover all calibration batches.
            quota = max(1, math.ceil(max_tokens_per_module / n_batches))
            take = min(remaining, quota, flat.shape[0])
            if take < flat.shape[0]:
                idx = torch.linspace(0, flat.shape[0] - 1, steps=take, device=flat.device).long()
                flat = flat.index_select(0, idx)
            samples[name].append(flat.to(device="cpu", dtype=storage_dtype))
            counts[name] += int(flat.shape[0])

        return hook

    handles = []
    for name in module_names:
        mod = get_module_by_name(model, name)
        handles.append(mod.register_forward_hook(make_hook(name)))
    try:
        for batch in input_batches:
            forward_text_hidden(model, batch)
            if all(counts[n] >= max_tokens_per_module for n in module_names):
                break
    finally:
        for h in handles:
            h.remove()
    result = {}
    for n in module_names:
        if samples[n]:
            result[n] = torch.cat(samples[n], dim=0)
        else:
            result[n] = torch.zeros((0, get_module_by_name(model, n).in_features), dtype=storage_dtype)
    return result


@torch.no_grad()
def factorize_linear_activation_weighted(
    linear: nn.Linear,
    activations: torch.Tensor,
    rank: int,
    ridge: float = 1e-4,
    compute_device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Activation-weighted SVD: minimize ||(W - BA) L||_F with C = X^T X = L L^T.

    Returns factor tensors ready for FactorizedLinear and honest error metrics
    (both float32 and after casting back to the original dtype).
    """
    dev = compute_device or activations.device
    W = linear.weight.detach().float().to(dev)
    X = activations.detach().float().to(dev)
    out_f, in_f = W.shape
    n = X.shape[0]
    if n < 1:
        raise ValueError("no activation samples available")
    C = (X.t() @ X) / float(n)
    tau = float(torch.trace(C).item()) / max(1, in_f)
    jitter = max(ridge * tau, 1e-10)
    eye = torch.eye(in_f, dtype=torch.float32, device=dev)
    L = None
    for _ in range(5):
        try:
            L = torch.linalg.cholesky(C + jitter * eye)
            break
        except RuntimeError:
            jitter *= 10.0
    if L is None:
        raise RuntimeError("failed to factorize activation covariance")

    G = W @ L  # (out, in)
    U, S, Vh = torch.linalg.svd(G, full_matrices=False)
    r = int(min(rank, U.shape[1], out_f, in_f))
    if r < 1:
        raise ValueError("rank must be >= 1")
    U_r = U[:, :r]
    S_r = S[:r]
    Vh_r = Vh[:r]
    B = U_r * S_r.unsqueeze(0)  # (out, r)
    # A = S_r Vh_r L^{-1} folded into B = U_r S_r, so A = Vh_r L^{-1}
    X_sol = torch.linalg.solve_triangular(L.transpose(0, 1), Vh_r.transpose(0, 1), upper=True)
    A = X_sol.transpose(0, 1)  # (r, in)

    orig_dtype = linear.weight.dtype
    A_cast = A.to(dtype=orig_dtype)
    B_cast = B.to(dtype=orig_dtype)
    W_hat_fp32 = B @ A
    W_hat_cast = B_cast.float() @ A_cast.float()

    def rel(x, y):
        return float((x - y).pow(2).sum().sqrt() / (y.pow(2).sum().sqrt() + 1e-12))

    rel_frob_fp32 = rel(W_hat_fp32, W)
    rel_frob_cast = rel(W_hat_cast, W)
    # Activation-weighted output error on the calibration sample.
    out_err = (W_hat_cast @ X.t()) - (W @ X.t())
    ref_out = W @ X.t()
    rel_out_weighted = float(
        out_err.pow(2).sum().sqrt() / (ref_out.pow(2).sum().sqrt() + 1e-12)
    )
    energy = float(S_r.pow(2).sum() / (S.pow(2).sum() + 1e-12))
    return {
        "weight_a": A_cast.contiguous(),
        "weight_b": B_cast.contiguous(),
        "rank": r,
        "in_features": in_f,
        "out_features": out_f,
        "rel_frob_error_fp32": rel_frob_fp32,
        "rel_frob_error_cast": rel_frob_cast,
        "rel_output_error_weighted": rel_out_weighted,
        "energy_captured": energy,
        "old_params": int(W.numel() + (linear.bias.numel() if linear.bias is not None else 0)),
        "new_params": int(A.numel() + B.numel() + (linear.bias.numel() if linear.bias is not None else 0)),
    }


def replace_linear_with_factorized(linear: nn.Linear, info: Dict[str, Any]) -> FactorizedLinear:
    mod = FactorizedLinear(
        info["in_features"],
        info["out_features"],
        info["rank"],
        bias=linear.bias is not None,
        dtype=linear.weight.dtype,
        device=linear.weight.device,
    )
    with torch.no_grad():
        mod.weight_a.copy_(info["weight_a"])
        mod.weight_b.copy_(info["weight_b"])
        if linear.bias is not None:
            mod.bias.copy_(linear.bias.detach())
    return mod


# ---------------------------------------------------------------------------
# Weight sparsification
# ---------------------------------------------------------------------------


@torch.no_grad()
def sparsify_linear(
    linear: nn.Linear,
    sparsity: float,
    per_row: bool = False,
    mode: str = "compact",
) -> Dict[str, Any]:
    """Sparsify a linear by magnitude top-k.

    mode='compact' returns a SparseLinear storing only values + indices;
    mode='dense' zeros the dense weight in place (no byte savings, honest label).
    """
    sparsity = float(max(0.0, min(1.0, sparsity)))
    W = linear.weight.detach()
    out_f, in_f = W.shape
    flat = W.reshape(-1)
    if per_row:
        keep_per_row = max(1, int(math.ceil((1.0 - sparsity) * in_f)))
        abs_w = W.abs()
        idx = torch.topk(abs_w, k=keep_per_row, dim=1).indices
        keep_flat = (idx + torch.arange(out_f, device=W.device).unsqueeze(1) * in_f).reshape(-1)
    else:
        n_keep = max(1, int(math.ceil((1.0 - sparsity) * flat.numel())))
        if n_keep >= flat.numel():
            keep_flat = torch.arange(flat.numel(), device=W.device)
        else:
            keep_flat = torch.topk(flat.abs(), k=n_keep, largest=True, sorted=False).indices
    keep_flat = keep_flat.sort().values
    nnz = int(keep_flat.numel())
    old_params = W.numel() + (linear.bias.numel() if linear.bias is not None else 0)
    old_bytes = sum(t.numel() * t.element_size() for t in [W] + ([linear.bias] if linear.bias is not None else []))
    info: Dict[str, Any] = {
        "in_features": in_f,
        "out_features": out_f,
        "sparsity": sparsity,
        "nnz": nnz,
        "density": nnz / float(flat.numel()),
        "mode": mode,
        "old_params": int(old_params),
        "old_bytes": int(old_bytes),
    }
    if mode == "dense":
        mask = torch.zeros_like(flat, dtype=torch.bool)
        mask[keep_flat] = True
        new_w = torch.where(mask.view_as(W), W, torch.zeros_like(W))
        linear.weight.copy_(new_w)
        info.update({
            "new_params": int(old_params),
            "new_bytes": int(old_bytes),
            "stored_params": int(old_params),
            "stored_bytes": int(old_bytes),
            "integer_bytes": 0,
            "rel_frob_error": float((new_w - W).pow(2).sum().sqrt() / (W.pow(2).sum().sqrt() + 1e-12)),
            "module": linear,
        })
        return info

    vals = flat.index_select(0, keep_flat).contiguous()
    mod = SparseLinear(
        in_f,
        out_f,
        nnz,
        bias=linear.bias is not None,
        dtype=linear.weight.dtype,
        device=linear.weight.device,
    )
    with torch.no_grad():
        mod.values.copy_(vals)
        mod.indices.copy_(keep_flat.to(mod.indices.dtype))
        if linear.bias is not None:
            mod.bias.copy_(linear.bias.detach())
    W_hat = mod.dense_weight().detach()
    st = mod.storage_stats()
    info.update({
        "new_params": int(st["stored_params"]),
        "new_bytes": int(st["stored_bytes"]),
        "stored_params": int(st["stored_params"]),
        "stored_bytes": int(st["stored_bytes"]),
        "integer_bytes": int(st["integer_bytes"]),
        "rel_frob_error": float((W_hat - W).pow(2).sum().sqrt() / (W.pow(2).sum().sqrt() + 1e-12)),
        "module": mod,
    })
    return info


@torch.no_grad()
def quantize_linear_int8(linear: nn.Linear) -> Dict[str, Any]:
    W = linear.weight.detach().float()
    out_f, in_f = W.shape
    max_abs = W.abs().amax(dim=1).clamp_min(1e-8)
    scales = (max_abs / 127.0).to(torch.float16)
    q = torch.round(W / scales.float().unsqueeze(1)).clamp(-127, 127).to(torch.int8)
    mod = Int8Linear(in_f, out_f, bias=linear.bias is not None, dtype=linear.weight.dtype, device=linear.weight.device)
    with torch.no_grad():
        mod.qweight.copy_(q)
        mod.scales.copy_(scales)
        if linear.bias is not None:
            mod.bias.copy_(linear.bias.detach())
    W_hat = mod.dense_weight().detach().float()
    st = mod.storage_stats()
    old_bytes = W.numel() * linear.weight.element_size()
    return {
        "in_features": in_f,
        "out_features": out_f,
        "old_params": int(W.numel()),
        "new_params": int(st["stored_params"]),
        "old_bytes": int(old_bytes),
        "new_bytes": int(st["stored_bytes"]),
        "stored_params": int(st["stored_params"]),
        "stored_bytes": int(st["stored_bytes"]),
        "rel_frob_error": float((W_hat - W).pow(2).sum().sqrt() / (W.pow(2).sum().sqrt() + 1e-12)),
        "module": mod,
        "stats": st,
    }



@torch.no_grad()
def quantize_linear_int8_group(linear: nn.Linear, group_size: int = 128, mse_search: bool = False) -> Dict[str, Any]:
    W = linear.weight.detach().float()
    out_f, in_f = W.shape
    if in_f % group_size != 0:
        raise ValueError(f"group_size={group_size} does not divide in_features={in_f}")
    ng = in_f // group_size
    Wg = W.reshape(out_f, ng, group_size)
    max_abs = Wg.abs().amax(dim=2).clamp_min(1e-8)
    scales_f = max_abs / 127.0
    if mse_search:
        # Cheap per-group scale multiplier search over clipping factors.
        best_scales = scales_f.clone()
        best_err = torch.full_like(scales_f, float("inf"))
        for factor in (0.70, 0.78, 0.86, 0.92, 0.96, 1.0):
            s = (scales_f * factor).clamp_min(1e-8)
            q = torch.round(Wg / s.unsqueeze(2)).clamp(-127, 127)
            err = (q * s.unsqueeze(2) - Wg).pow(2).sum(dim=2)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scales = torch.where(better, s, best_scales)
        scales_f = best_scales
    q = torch.round(Wg / scales_f.unsqueeze(2)).clamp(-127, 127).to(torch.int8)
    scales = scales_f.to(torch.float16)
    mod = GroupInt8Linear(in_f, out_f, group_size, bias=linear.bias is not None,
                          dtype=linear.weight.dtype, device=linear.weight.device)
    with torch.no_grad():
        mod.qweight.copy_(q.reshape(out_f, in_f))
        mod.scales.copy_(scales)
        if linear.bias is not None:
            mod.bias.copy_(linear.bias.detach())
    W_hat = mod.dense_weight().detach().float()
    st = mod.storage_stats()
    old_bytes = W.numel() * linear.weight.element_size()
    return {
        "in_features": in_f,
        "out_features": out_f,
        "group_size": int(group_size),
        "old_params": int(W.numel()),
        "new_params": int(st["stored_params"]),
        "old_bytes": int(old_bytes),
        "new_bytes": int(st["stored_bytes"]),
        "stored_params": int(st["stored_params"]),
        "stored_bytes": int(st["stored_bytes"]),
        "rel_frob_error": float((W_hat - W).pow(2).sum().sqrt() / (W.pow(2).sum().sqrt() + 1e-12)),
        "module": mod,
        "stats": st,
    }

# ---------------------------------------------------------------------------
# Bounded hidden-state distillation / recovery
# ---------------------------------------------------------------------------


def distill_recover(
    model: nn.Module,
    input_batches: Sequence[torch.Tensor],
    teacher_targets: Dict[int, Sequence[torch.Tensor]],
    target_layer_indices: Sequence[int],
    steps: int = 10,
    lr: float = 1e-4,
    trainable: str = "custom",
    time_limit_s: Optional[float] = None,
    grad_clip: float = 1.0,
    seed: int = 0,
) -> Dict[str, Any]:
    """Short activation-matching recovery on calibration data.

    Minimizes MSE between student and teacher hidden states at selected decoder
    layers. Only compressed-module parameters are trainable by default.
    """
    from .model_utils import forward_text_hidden

    if not input_batches:
        return {"skipped": True, "reason": "no input batches"}
    torch.manual_seed(seed)
    layers = find_decoder_layers(model)
    layer_map = {idx: mod for idx, _, mod in layers}

    # Normalize teacher targets to dict idx -> list[tensor] of length len(batches)
    norm_targets: Dict[int, List[torch.Tensor]] = {}
    for idx in target_layer_indices:
        if idx not in layer_map:
            continue
        t = teacher_targets.get(idx) if isinstance(teacher_targets, dict) else None
        if t is None:
            continue
        if isinstance(t, torch.Tensor):
            t = [t]
        t = list(t)
        if len(t) == 1 and len(input_batches) > 1:
            t = t * len(input_batches)
        norm_targets[idx] = t
    target_layer_indices = [i for i in target_layer_indices if i in norm_targets]
    if not target_layer_indices:
        return {"skipped": True, "reason": "no teacher targets for requested layers"}

    # Freeze everything, then enable configured trainables.
    all_params = list(model.parameters())
    for p in all_params:
        p.requires_grad_(False)
    trainable_params: List[nn.Parameter] = []
    if trainable == "all":
        trainable_params = [p for p in all_params if p.is_floating_point()]
        for p in trainable_params:
            p.requires_grad_(True)
    elif trainable == "custom":
        for mod in model.modules():
            if isinstance(mod, CUSTOM_MODULE_TYPES):
                for p in mod.parameters():
                    if p.is_floating_point():
                        p.requires_grad_(True)
                        trainable_params.append(p)
            if isinstance(mod, (SparseLinear, VQLinear, Int8Linear, FactorizedLinear)):
                if hasattr(mod, "invalidate_cache"):
                    mod.invalidate_cache()
    else:
        rx = re.compile(trainable)
        for name, p in model.named_parameters():
            if rx.search(name) and p.is_floating_point():
                p.requires_grad_(True)
                trainable_params.append(p)
    if not trainable_params:
        return {"skipped": True, "reason": "no trainable parameters selected"}

    was_training = model.training
    model.eval()
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)
    t0 = time.time()
    loss_history: List[float] = []
    captured: Dict[int, torch.Tensor] = {}
    handles = []
    for idx in target_layer_indices:
        layer = layer_map[idx]

        def make_hook(i):
            def hook(module, inputs, output):
                o = output[0] if isinstance(output, (tuple, list)) else output
                captured[i] = o
            return hook

        handles.append(layer.register_forward_hook(make_hook(idx)))
    try:
        for step in range(int(steps)):
            if time_limit_s is not None and (time.time() - t0) > time_limit_s:
                break
            batch = input_batches[step % len(input_batches)].to(
                next(get_text_model(model).embed_tokens.parameters()).device
            )
            captured.clear()
            opt.zero_grad(set_to_none=True)
            hidden = forward_text_hidden(model, batch)
            loss = hidden.new_zeros(())
            n_terms = 0
            for idx in target_layer_indices:
                if idx not in captured:
                    continue
                tgt = norm_targets[idx][step % len(norm_targets[idx])]
                pred = captured[idx]
                tgt = tgt.to(device=pred.device, dtype=torch.float32)
                diff = pred.float() - tgt
                loss = loss + diff.pow(2).mean().to(device=hidden.device)
                n_terms += 1
            if n_terms == 0:
                break
            loss = loss / n_terms
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            opt.step()
            loss_history.append(float(loss.detach().cpu()))
            for mod in model.modules():
                if hasattr(mod, "invalidate_cache"):
                    mod.invalidate_cache()
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    return {
        "steps_run": len(loss_history),
        "initial_loss": loss_history[0] if loss_history else None,
        "final_loss": loss_history[-1] if loss_history else None,
        "loss_history": loss_history,
        "target_layers": list(target_layer_indices),
        "trainable_params": int(sum(p.numel() for p in trainable_params)),
        "lr": lr,
        "trainable_mode": trainable,
        "elapsed_s": time.time() - t0,
    }



@torch.no_grad()
def collect_recovery_teacher(
    model: nn.Module,
    input_batches: Sequence[torch.Tensor],
    topk: int = 256,
) -> Dict[str, Any]:
    """Precompute teacher top-k logits and lm_head input hidden states BEFORE compression."""
    was_training = model.training
    model.eval()
    lm_head = model.get_output_embeddings()
    captured_h: List[torch.Tensor] = []
    handle = lm_head.register_forward_pre_hook(
        lambda m, a: captured_h.append(a[0].detach().to("cpu", dtype=torch.float16))
    )
    vals_list, idx_list, hid_list = [], [], []
    dev = next(model.parameters()).device
    try:
        for b in input_batches:
            b_gpu = b.to(dev)
            captured_h.clear()
            out = model(input_ids=b_gpu, use_cache=False)
            logits = out.logits
            vals, idx = torch.topk(logits.float(), k=topk, dim=-1)
            vals_list.append(vals.to("cpu", dtype=torch.float16))
            idx_list.append(idx.to("cpu", dtype=torch.int32))
            hid_list.append(captured_h[-1])
            del out, logits
    finally:
        handle.remove()
        model.train(was_training)
    return {"vals": vals_list, "idx": idx_list, "hid": hid_list, "topk": topk}


def recover_lattice_scales(
    model: nn.Module,
    input_batches: Sequence[torch.Tensor],
    teacher: Dict[str, Any],
    steps: int = 200,
    micro_batch_size: int = 4,
    lr_scales: float = 1e-3,
    lr_norms: float = 5e-4,
    train_norms: bool = True,
    train_embedding_scales: bool = False,
    w_kl: float = 1.0,
    w_ce: float = 1.0,
    w_hid: float = 1.0,
    temp: float = 1.0,
    wrong_weight: float = 3.0,
    grad_clip: float = 1.0,
    logit_chunk_tokens: int = 128,
    warmup_steps: int = 10,
    time_limit_s: Optional[float] = None,
    seed: int = 0,
) -> Dict[str, Any]:
    """Brief recovery on dev/calibration text matching teacher probabilities, greedy tokens and hidden states.

    Trains multiplicative per-row scale factors `alpha` (s = s_init * alpha, initialized to 1.0,
    rounded to fp16 in forward) on owning LatticeLinear modules and optionally 1D text RMSNorm weights
    (via fp32 master parameters so bf16 norms do not underflow). Adds ZERO extra stored code integers.
    Uses token-chunked checkpointed lm_head loss to keep logit memory bounded (~130MB vs ~3.5GB).
    """
    import math
    import torch.nn.functional as F
    import torch.utils.checkpoint as _torch_ckpt
    from .model_utils import find_decoder_layers

    if not input_batches or not teacher:
        return {"skipped": True, "reason": "no input batches or teacher targets"}

    torch.manual_seed(seed)
    dev = next(model.parameters()).device
    lm_head = model.get_output_embeddings()

    flat_tokens, flat_v, flat_i, flat_h = [], [], [], []
    for b_idx, b in enumerate(input_batches):
        if b_idx >= len(teacher["vals"]):
            break
        bc = b.detach().to("cpu")
        if bc.ndim == 1:
            bc = bc.unsqueeze(0)
        v = teacher["vals"][b_idx]
        ii = teacher["idx"][b_idx]
        hh = teacher["hid"][b_idx]
        if bc.shape[0] != v.shape[0]:
            continue
        for s in range(0, bc.shape[0] - micro_batch_size + 1, micro_batch_size):
            flat_tokens.append(bc[s:s + micro_batch_size])
            flat_v.append(v[s:s + micro_batch_size])
            flat_i.append(ii[s:s + micro_batch_size])
            flat_h.append(hh[s:s + micro_batch_size])
    if not flat_tokens:
        return {"skipped": True, "reason": "no aligned microbatches"}

    n_micro = len(flat_tokens)

    # Freeze everything first
    for p in model.parameters():
        p.requires_grad_(False)

    # Prepare multiplicative scale factors `alpha` (init 1.0) on owning LatticeLinear modules.
    # Skip non-owning shared modules (e.g. tied lm_head) so buffer sharing is preserved.
    scale_mods: List[LatticeLinear] = []
    alpha_params: List[torch.Tensor] = []
    from .lattice import lattice_unrank, get_lattice_table
    table_t, _ = get_lattice_table(dev)
    for mname, mod in model.named_modules():
        if isinstance(mod, LatticeLinear):
            if getattr(mod, "_non_owning_shared", False) or "visual" in mname.lower() or "vision" in mname.lower():
                mod.invalidate_cache()
                continue
            mod.invalidate_cache()
            Di = int(round(float(mod.scale2_div)))
            z1 = lattice_unrank(mod.codes.detach().reshape(-1), table=table_t).reshape(mod.out_features, mod.in_features).float()
            if mod.codes2 is not None:
                z2 = lattice_unrank(mod.codes2.detach().reshape(-1), table=table_t).reshape(mod.out_features, mod.in_features).float()
                comb = z1 * Di + z2
                actual_sd = float(Di)
            else:
                comb = z1
                actual_sd = 1.0
            # All integers in [-256, 256] are bit-exact in bfloat16 (|8*16 + 16| = 144 <= 256).
            q_dtype = torch.bfloat16 if (comb.abs().max().item() <= 256.0 and mod.weight_dtype == torch.bfloat16) else torch.float32
            Q_mat = comb.to(q_dtype).to(device=dev).contiguous()
            del z1, comb
            mod._Q_train = Q_mat
            mod._train_scale_div = actual_sd
            mod._s_init_train = mod.scales.detach().to(device=dev, dtype=torch.float32).clone()
            mod._alpha_train = torch.ones_like(mod._s_init_train, dtype=torch.float32, device=dev).requires_grad_(True)
            scale_mods.append(mod)
            alpha_params.append(mod._alpha_train)

    # Text 1D RMSNorms with fp32 master copies so bf16 norms never underflow at small lr.
    norm_pairs: List[Tuple[nn.Parameter, torch.Tensor]] = []
    norm_masters: List[torch.Tensor] = []
    if train_norms:
        for pname, p in model.named_parameters():
            pl = pname.lower()
            if "visual" in pl or "vision" in pl:
                continue
            if "norm" in pl and p.ndim == 1 and p.is_floating_point():
                p.requires_grad_(True)
                master = p.detach().float().clone().requires_grad_(True)
                norm_pairs.append((p, master))
                norm_masters.append(master)

    param_groups = []
    if alpha_params:
        param_groups.append({"params": alpha_params, "lr": float(lr_scales)})
    if norm_masters:
        param_groups.append({"params": norm_masters, "lr": float(lr_norms)})
    if not param_groups:
        return {"skipped": True, "reason": "no trainable scales or norms found"}

    opt = torch.optim.AdamW(param_groups, weight_decay=0.0, eps=1e-8)
    total_steps = max(1, int(steps))
    w_steps = min(int(warmup_steps), max(0, total_steps // 4))

    def _lr_mult(st_idx: int) -> float:
        if w_steps > 0 and st_idx < w_steps:
            return float(st_idx + 1) / float(w_steps)
        prog = float(st_idx - w_steps) / float(max(1, total_steps - w_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    base_lrs = [g["lr"] for g in opt.param_groups]
    was_training = model.training
    model.eval()

    # Wrap decoder layers in activation checkpointing to bound activation VRAM.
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

    # Run text backbone without materializing full (B, T, V) logits; compute chunked checkpointed lm_head loss.
    from .model_utils import get_text_model
    text_model = get_text_model(model)
    chunk_tok = max(16, int(logit_chunk_tokens))

    def _chunk_loss_fn(sh_c: torch.Tensor, tv_c: torch.Tensor, ti_c: torch.Tensor):
        logits_c = lm_head(sh_c).float() / float(temp)
        with torch.no_grad():
            st1 = logits_c.argmax(dim=-1)
            wrong_c = st1 != ti_c[:, 0]
        log_p_s_top = torch.log_softmax(logits_c, dim=-1).gather(-1, ti_c)
        log_p_t_top = torch.log_softmax(tv_c / float(temp), dim=-1)
        p_t_top = log_p_t_top.exp()
        kl_sum = (p_t_top * (log_p_t_top - log_p_s_top)).sum(dim=-1).sum()
        ce_tok = -log_p_s_top[:, 0]
        pos_w = torch.where(wrong_c, torch.full_like(ce_tok, float(wrong_weight)), torch.ones_like(ce_tok))
        ce_sum = (ce_tok * pos_w).sum()
        w_sum = pos_w.sum()
        wrong_sum = wrong_c.float().sum()
        return kl_sum, ce_sum, w_sum, wrong_sum

    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_micro, generator=rng).tolist()
    ptr = 0
    t0 = time.time()
    hist = []
    all_opt_params = alpha_params + norm_masters

    try:
        for step in range(total_steps):
            if time_limit_s is not None and (time.time() - t0) > float(time_limit_s):
                break
            if ptr >= n_micro:
                perm = torch.randperm(n_micro, generator=rng).tolist()
                ptr = 0
            m_idx = perm[ptr]
            ptr += 1

            mult = _lr_mult(step)
            for g, blr in zip(opt.param_groups, base_lrs):
                g["lr"] = blr * mult

            tok = flat_tokens[m_idx].to(dev)
            tv = flat_v[m_idx].to(dev).float()
            ti = flat_i[m_idx].to(dev).long()
            th = flat_h[m_idx].to(dev).float()

            opt.zero_grad(set_to_none=True)
            for p, _ in norm_pairs:
                p.grad = None

            with torch.enable_grad():
                out = text_model(input_ids=tok, use_cache=False)
                sh = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                sh_flat = sh.reshape(-1, sh.shape[-1])
                tv_flat = tv.reshape(-1, tv.shape[-1])
                ti_flat = ti.reshape(-1, ti.shape[-1])
                n_tok = sh_flat.shape[0]

                kl_acc = sh_flat.new_zeros((), dtype=torch.float32)
                ce_acc = sh_flat.new_zeros((), dtype=torch.float32)
                w_acc = sh_flat.new_zeros((), dtype=torch.float32)
                wrong_acc = sh_flat.new_zeros((), dtype=torch.float32)
                for c0 in range(0, n_tok, chunk_tok):
                    c1 = min(n_tok, c0 + chunk_tok)
                    kc, cc, wc, wrc = _torch_ckpt.checkpoint(
                        _chunk_loss_fn, sh_flat[c0:c1], tv_flat[c0:c1], ti_flat[c0:c1], use_reentrant=False
                    )
                    kl_acc = kl_acc + kc
                    ce_acc = ce_acc + cc
                    w_acc = w_acc + wc
                    wrong_acc = wrong_acc + wrc

                kl_loss = kl_acc / float(max(1, n_tok))
                ce_loss = ce_acc / w_acc.clamp_min(1.0)
                wrong_frac = wrong_acc / float(max(1, n_tok))

                hid_loss = None
                if w_hid > 0:
                    sh_f = sh.float()
                    hid_loss = (sh_f - th).pow(2).sum(dim=-1).mean() / th.pow(2).sum(dim=-1).mean().clamp_min(1e-8)

                loss = float(w_kl) * kl_loss + float(w_ce) * ce_loss
                if hid_loss is not None:
                    loss = loss + float(w_hid) * (10.0 * hid_loss)
                loss.backward()

            # Transfer grads from bf16 norm params to fp32 masters.
            for p, master in norm_pairs:
                if p.grad is not None:
                    master.grad = p.grad.detach().float()
                    p.grad = None

            gn = torch.nn.utils.clip_grad_norm_(all_opt_params, float(grad_clip)) if grad_clip and grad_clip > 0 else torch.tensor(0.0)
            opt.step()

            # Write updated fp32 master norm weights back to model parameters.
            with torch.no_grad():
                for p, master in norm_pairs:
                    p.data.copy_(master.data.to(dtype=p.dtype))

            rec = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "kl": float(kl_loss.detach().cpu()),
                "ce": float(ce_loss.detach().cpu()),
                "hid_rel": float(hid_loss.detach().cpu()) if hid_loss is not None else 0.0,
                "wrong_frac": float(wrong_frac.detach().cpu()),
                "grad_norm": float(gn.detach().cpu()),
                "lr_mult": mult,
            }
            hist.append(rec)
            del out, sh, sh_flat
            if (step + 1) % 25 == 0 or step == 0:
                print(
                    f"[recover] step {step+1}/{total_steps} loss={rec['loss']:.4f} kl={rec['kl']:.4f} "
                    f"ce={rec['ce']:.4f} hid_rel={rec['hid_rel']:.5f} wrong_frac={rec['wrong_frac']:.3f} "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
    finally:
        for _lmod, orig_f in orig_layer_forwards:
            _lmod.forward = orig_f
        with torch.no_grad():
            for mod in scale_mods:
                s16 = (mod._s_init_train * mod._alpha_train).detach().to(dtype=torch.float16)
                mod.scales.copy_(s16)
                mod.scales.requires_grad_(False)
                mod._Q_train = None
                mod._s_init_train = None
                mod._alpha_train = None
                mod.invalidate_cache()
        for p in model.parameters():
            p.requires_grad_(False)
        model.train(was_training)
        torch.cuda.empty_cache()

    return {
        "steps_run": len(hist),
        "initial": hist[0] if hist else None,
        "final": hist[-1] if hist else None,
        "n_scale_tensors": len(alpha_params),
        "n_scale_values": int(sum(s.numel() for s in alpha_params)),
        "n_norm_values": int(sum(p.numel() for p in norm_masters)),
        "elapsed_s": time.time() - t0,
    }
