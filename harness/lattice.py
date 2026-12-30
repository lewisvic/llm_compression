"""16-dimensional lattice code (Step 9/11 of compression.md) and GPTQ encoders.

Code geometry (verified exactly against compression.md):
  z in Z^16 with ||z||_2^2 <= 280.
  Number of such integer vectors is 9,019,406,024,611,131,553 < 2^63
  (281 exceeds 2^63), so each vector has a unique index in [0, N_ball) that fits
  in one signed int64 / uint64 word -> 1 integer per 16 weights (4.0 bits/weight
  stored bytes at 8 bytes/code, 16x fewer stored items before scales).

  Step 11 residual: a second integer vector per group at scale s1 / 8 (or a
  separately stored per-row second scale s2), cutting quantization error from
  ~7-9% to ~1-2% for one extra integer per group.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch

G_DIM = 16
R_BOUND = 280
_V_MIN = -int(math.isqrt(R_BOUND))  # -16
_V_MAX = int(math.isqrt(R_BOUND))   # 16
_NUM_BINS = _V_MAX - _V_MIN + 1     # 33
_N_BALL = 9_019_406_024_611_131_553

_TABLE_CACHE: Dict[str, Tuple[torch.Tensor, int]] = {}


def n_ball_points() -> int:
    return _N_BALL


def build_lattice_table(device=None) -> Tuple[torch.Tensor, int]:
    R = R_BOUND
    G = G_DIM
    cnt = [[0] * (R + 1) for _ in range(G + 1)]
    for b in range(R + 1):
        cnt[0][b] = 1
    for d in range(1, G + 1):
        row = cnt[d]
        prev = cnt[d - 1]
        for b in range(R + 1):
            s = 0
            for z in range(-int(math.isqrt(b)), int(math.isqrt(b)) + 1):
                s += prev[b - z * z]
            row[b] = s
    total = cnt[G][R]
    assert total == _N_BALL and total < (1 << 63), total
    t = torch.tensor(cnt, dtype=torch.int64, device=device)
    return t, total


def get_lattice_table(device: torch.device) -> Tuple[torch.Tensor, int]:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    key = str(dev)
    if key not in _TABLE_CACHE:
        _TABLE_CACHE[key] = build_lattice_table(dev)
    return _TABLE_CACHE[key]


@torch.no_grad()
def lattice_rank(z: torch.Tensor, table: Optional[torch.Tensor] = None) -> torch.Tensor:
    """z: (N, 16) int tensor with ||z||^2 <= 280 -> int64 codes in [0, N_ball)."""
    if table is None:
        table, _ = get_lattice_table(z.device)
    n = z.shape[0]
    R = R_BOUND
    out = torch.zeros(n, dtype=torch.int64, device=z.device)
    rem = torch.full((n,), R, dtype=torch.int64, device=z.device)
    vs = torch.arange(_V_MIN, _V_MAX + 1, dtype=torch.int64, device=z.device)
    vs_sq = vs * vs
    zi_all = z.to(torch.int64)
    for i in range(G_DIM):
        zi = zi_all[:, i]
        less = vs.unsqueeze(0) < zi.unsqueeze(1)
        rem_v = rem.unsqueeze(1) - vs_sq.unsqueeze(0)
        valid = less & (rem_v >= 0)
        idx = rem_v.clamp_(0, R)
        contrib = table[G_DIM - 1 - i].index_select(0, idx.reshape(-1)).reshape(n, _NUM_BINS)
        out += (contrib * valid.long()).sum(dim=1)
        rem = rem - zi * zi
    return out


@torch.no_grad()
def lattice_unrank(codes: torch.Tensor, table: Optional[torch.Tensor] = None, chunk: int = 262144) -> torch.Tensor:
    """codes: (N,) integer codes -> (N, 16) int64 lattice vectors."""
    if table is None:
        table, _ = get_lattice_table(codes.device)
    codes = codes.reshape(-1)
    n = codes.shape[0]
    device = codes.device
    out = torch.empty(n, G_DIM, dtype=torch.int64, device=device)
    vs = torch.arange(_V_MIN, _V_MAX + 1, dtype=torch.int64, device=device)
    vs_sq = vs * vs
    zeros = torch.zeros(1, dtype=torch.int64, device=device)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        r = codes[s:e].to(torch.int64).clone()
        cn = e - s
        rem = torch.full((cn,), R_BOUND, dtype=torch.int64, device=device)
        z_chunk = out[s:e]
        for i in range(G_DIM):
            rem_v = rem.unsqueeze(1) - vs_sq.unsqueeze(0)
            valid = rem_v >= 0
            idx = rem_v.clamp(0, R_BOUND)
            contrib = table[G_DIM - 1 - i].index_select(0, idx.reshape(-1)).reshape(cn, _NUM_BINS) * valid.long()
            cum_inc = contrib.cumsum(dim=1)
            cum_before = torch.cat([zeros.expand(cn, 1), cum_inc[:, :-1]], dim=1)
            j = (cum_before <= r.unsqueeze(1)).long().sum(dim=1) - 1
            j = j.clamp_(0, _NUM_BINS - 1)
            zi = vs[j]
            z_chunk[:, i] = zi
            cb = cum_before.gather(1, j.unsqueeze(1)).squeeze(1)
            r = r - cb
            rem = rem - zi * zi
    return out


def decode_codes_to_group_matrix(codes: torch.Tensor, group_size: int = G_DIM) -> torch.Tensor:
    """codes: (out_f, n_groups) -> (out_f, n_groups, 16) float32, chunked over rows."""
    out_f, n_groups = codes.shape
    dev = codes.device
    table, _ = get_lattice_table(dev)
    rows_chunk = max(1, 131072 // max(1, n_groups))
    out = torch.empty(out_f, n_groups, group_size, dtype=torch.float32, device=dev)
    for r0 in range(0, out_f, rows_chunk):
        r1 = min(out_f, r0 + rows_chunk)
        c_flat = codes[r0:r1].reshape(-1)
        z = lattice_unrank(c_flat, table=table)
        out[r0:r1].copy_(z.reshape(r1 - r0, n_groups, group_size).float())
    return out


@torch.no_grad()
def nearest_in_ball(t: torch.Tensor, max_iter: int = 40) -> torch.Tensor:
    """Project/round float vectors (N, 16) into integer ball ||z||^2 <= 280."""
    z = torch.round(t).to(torch.int64)
    norm2 = z.pow(2).sum(dim=1)
    over = norm2 > R_BOUND
    if not over.any():
        return z
    t_over = t[over]
    z_over = z[over]
    for _ in range(max_iter):
        norm2_o = z_over.pow(2).sum(dim=1)
        active = norm2_o > R_BOUND
        if not active.any():
            break
        sgn = torch.sign(z_over)
        z_step = z_over - sgn.long()
        d_err = (t_over - z_step.float()).pow(2) - (t_over - z_over.float()).pow(2)
        d_norm = (z_over.pow(2) - z_step.pow(2)).float().clamp_min(1.0)
        score = torch.where(sgn != 0, d_err / d_norm, torch.full_like(d_err, 1e30))
        best_j = score.argmin(dim=1)
        best_j = torch.where(active, best_j, torch.zeros_like(best_j))
        cur = z_over.gather(1, best_j.unsqueeze(1)).squeeze(1)
        new_val = cur - torch.where(cur > 0, 1, -1)
        z_over.scatter_(1, best_j.unsqueeze(1), torch.where(active, new_val, cur).unsqueeze(1))
    z[over] = z_over
    return z


@torch.no_grad()
def encode_rtn_row_scale(W: torch.Tensor, target_norm2: float = 220.0, n_iter: int = 4,
                         residual: bool = False, scale2_div: float = 8.0, fit_scale2: bool = False):
    """Round-to-nearest lattice encoding of float32 W (out_f, in_f).

    Returns (codes1, scales1 fp16, codes2 or None, scales2 or None).
    """
    out_f, in_f = W.shape
    assert in_f % G_DIM == 0
    Wg = W.reshape(out_f, in_f // G_DIM, G_DIM).float()
    mean_norm2 = Wg.pow(2).sum(dim=2).mean(dim=1).clamp_min(1e-20)
    s = (mean_norm2 / float(target_norm2)).sqrt()
    flat_len = Wg.shape[1] * G_DIM
    for _ in range(n_iter):
        t = (Wg / s.view(out_f, 1, 1)).reshape(-1, G_DIM)
        z = nearest_in_ball(t)
        zf = z.reshape(out_f, flat_len).float()
        wf = W.reshape(out_f, flat_len)
        s_new = (wf * zf).sum(dim=1) / zf.pow(2).sum(dim=1).clamp_min(1e-12)
        s = s_new.clamp_min(1e-20)
    t = (Wg / s.view(out_f, 1, 1)).reshape(-1, G_DIM)
    z1 = nearest_in_ball(t)
    s1_fp16 = s.to(torch.float16)
    s1 = s1_fp16.float()

    table, _ = get_lattice_table(W.device)
    codes1 = lattice_rank(z1, table).reshape(out_f, in_f // G_DIM)

    codes2 = None
    scales2 = None
    if residual:
        s2 = s1 / float(scale2_div) if not fit_scale2 else (s1 / max(2.0, scale2_div / 2.0)).clone()
        t2 = (Wg - (z1.reshape(out_f, -1).float() * s1.view(out_f, 1)).reshape_as(Wg)) / s2.view(out_f, 1, 1).clamp_min(1e-20)
        if fit_scale2:
            for _ in range(3):
                z2_tmp = nearest_in_ball(t2.reshape(-1, G_DIM))
                z2f = z2_tmp.reshape(out_f, flat_len).float()
                wf = W.reshape(out_f, flat_len)
                z1f = z1.reshape(out_f, flat_len).float()
                # optimal s2 given fixed s1*z1: minimize ||(W - s1*z1) - s2*z2||^2
                s2 = ((wf - s1.view(-1, 1) * z1f) * z2f).sum(dim=1) / z2f.pow(2).sum(dim=1).clamp_min(1e-12)
                s2 = s2.clamp_min(1e-20)
                t2 = (Wg - (z1.reshape(out_f, -1).float() * s1.view(out_f, 1)).reshape_as(Wg)) / s2.view(out_f, 1, 1)
        z2 = nearest_in_ball(t2.reshape(-1, G_DIM))
        codes2 = lattice_rank(z2, table).reshape(out_f, in_f // G_DIM)
        if fit_scale2:
            scales2 = s2.to(torch.float16)
    return codes1, s1_fp16, codes2, scales2


@torch.no_grad()
def encode_gptq_lattice(
    W: torch.Tensor,
    C: torch.Tensor,
    target_norm2: float = 210.0,
    residual: bool = False,
    scale2_div: float = 8.0,
    fit_scale2: bool = False,
    budget_alpha: float = 1.0,
    weight_dtype: torch.dtype = torch.bfloat16,
    row_chunk: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Sequential GPTQ compensation with lattice ball-constrained integer codes.

    W: (out_f, in_f) float32 on CUDA; C: upper Cholesky of H^{-1} on same device.
    Returns codes1, scales1(fp16), codes2(or None), scales2(or None when fixed div).
    """
    out_f, in_f = W.shape
    assert in_f % G_DIM == 0
    dev = W.device
    n_groups = in_f // G_DIM

    # Initial per-row scale from mean group squared norm, refined by LS fit on rounded groups.
    mean_norm2 = W.reshape(out_f, n_groups, G_DIM).pow(2).sum(dim=2).mean(dim=1).clamp_min(1e-20)
    s_init = (mean_norm2 / float(target_norm2)).sqrt().clamp_min(1e-20)
    rows_per_chunk = max(1, min(row_chunk, 65536 // max(1, n_groups)))
    s_refined = s_init.clone()
    for rr0 in range(0, out_f, rows_per_chunk):
        rr1 = min(out_f, rr0 + rows_per_chunk)
        sub = W[rr0:rr1].reshape(rr1 - rr0, n_groups, G_DIM)
        s_row = s_refined[rr0:rr1].clone()
        for _ in range(3):
            z_s = nearest_in_ball((sub / s_row.view(rr1 - rr0, 1, 1).clamp_min(1e-20)).reshape(-1, G_DIM))
            zg = z_s.float().reshape(rr1 - rr0, n_groups, G_DIM)
            s_row = ((sub * zg).sum(dim=(1, 2)) / zg.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)).clamp_min(1e-20)
        s_refined[rr0:rr1] = s_row
    s1_fp16_all = s_refined.to(torch.float16)

    codes1_all = torch.empty(out_f, n_groups, dtype=torch.int64, device=dev)
    codes2_all = torch.empty(out_f, n_groups, dtype=torch.int64, device=dev) if residual else None
    table, _ = get_lattice_table(dev)

    # Pre-slice C rows lazily; C is contiguous so row slices are views.
    C_rows = C  # C[j, j:] used in loop

    for r0 in range(0, out_f, row_chunk):
        r1 = min(out_f, r0 + row_chunk)
        rc = r1 - r0
        Wg_mat = W[r0:r1].clone().float()  # (rc, in_f)
        s1 = s1_fp16_all[r0:r1].float()     # (rc,)
        codes1_chunk = torch.empty(rc, n_groups, dtype=torch.int64, device=dev)
        codes2_chunk = torch.empty(rc, n_groups, dtype=torch.int64, device=dev) if residual else None
        used1 = torch.zeros(rc, dtype=torch.int64, device=dev)
        used2 = torch.zeros(rc, dtype=torch.int64, device=dev)
        z1_vec = torch.zeros(rc, G_DIM, dtype=torch.int64, device=dev)
        z2_vec = torch.zeros(rc, G_DIM, dtype=torch.int64, device=dev)
        # Collect integer coordinates per column into temporary int16 buffer? Store directly into int64 (out_f, in_f) is too big for lm_head chunks -> chunk size bounds it.
        Z1_cols = torch.empty(rc, in_f, dtype=torch.int8, device=dev)  # |z|<=16 fits in int8!
        Z2_cols = torch.empty(rc, in_f, dtype=torch.int8, device=dev) if residual else None

        for j in range(in_f):
            k = j % G_DIM
            if k == 0:
                used1.zero_()
                used2.zero_()
            w = Wg_mat[:, j]  # (rc,) compensated target

            # --- code 1 integer choice ---
            t1 = w / s1.clamp_min(1e-20)
            if k == 0:
                avg_sq1 = float(target_norm2) / G_DIM
            else:
                avg_sq1 = used1.float() / float(k)
            rem_coords = G_DIM - 1 - k
            reserve1 = rem_coords * avg_sq1 * budget_alpha
            allow_sq1 = (R_BOUND - used1.float() - reserve1).clamp(min=0.0, max=float(R_BOUND))
            zmax1 = torch.floor(torch.sqrt(allow_sq1 + 1e-6)).long()
            z1k = torch.round(t1).clamp(min=-16, max=16).long()
            z1k = torch.maximum(torch.minimum(z1k, zmax1), -zmax1)
            used1 = used1 + z1k * z1k
            Z1_cols[:, j] = z1k.to(torch.int8)

            if residual:
                s2_eff = s1 / float(scale2_div)
                t2 = (w - s1 * z1k.float()) / s2_eff.clamp_min(1e-20)
                avg_sq2 = (float(target_norm2) / G_DIM) if k == 0 else (used2.float() / float(k))
                reserve2 = rem_coords * avg_sq2 * budget_alpha
                allow_sq2 = (R_BOUND - used2.float() - reserve2).clamp(min=0.0, max=float(R_BOUND))
                zmax2 = torch.floor(torch.sqrt(allow_sq2 + 1e-6)).long()
                z2k = torch.round(t2).clamp(min=-16, max=16).long()
                z2k = torch.maximum(torch.minimum(z2k, zmax2), -zmax2)
                used2 = used2 + z2k * z2k
                Z2_cols[:, j] = z2k.to(torch.int8)
                q = (s1 * z1k.float() + s2_eff * z2k.float()).to(weight_dtype).float()
            else:
                q = (s1 * z1k.float()).to(weight_dtype).float()

            err = (w - q) / C_rows[j, j]
            if j + 1 < in_f:
                Wg_mat[:, j:] -= err[:, None] * C_rows[j, j:][None, :]

        # Pack integer groups into Z^16 vectors and rank to codes.
        z1_groups = Z1_cols.reshape(rc, n_groups, G_DIM).to(torch.int64)
        assert (z1_groups.pow(2).sum(dim=2) <= R_BOUND).all(), "1-code norm bound exceeded"
        codes1_chunk.copy_(lattice_rank(z1_groups.reshape(-1, G_DIM), table).reshape(rc, n_groups))
        codes1_all[r0:r1].copy_(codes1_chunk)
        if residual:
            z2_groups = Z2_cols.reshape(rc, n_groups, G_DIM).to(torch.int64)
            assert (z2_groups.pow(2).sum(dim=2) <= R_BOUND).all(), "2-code norm bound exceeded"
            codes2_chunk.copy_(lattice_rank(z2_groups.reshape(-1, G_DIM), table).reshape(rc, n_groups))
            codes2_all[r0:r1].copy_(codes2_chunk)
        del Wg_mat, Z1_cols, Z2_cols

    return codes1_all, s1_fp16_all, codes2_all, None


@torch.no_grad()
def compute_cholesky_hinv(H_cpu: torch.Tensor, device: torch.device, damp_pct: float = 0.05,
                          damp_max_tries: int = 7) -> torch.Tensor:
    """Given CPU float32 Hessian H = X^T X, return upper Cholesky C of (H + damp I)^{-1} on GPU.

    Uses float64 factorization for numerical robustness (well-conditioned thanks to damping),
    then casts C to float32.
    """
    H = H_cpu.to(device=device, dtype=torch.float32)
    H = 0.5 * (H + H.transpose(0, 1))
    mean_diag = H.diag().mean().clamp_min(1e-12).item()
    damp = float(damp_pct) * mean_diag
    for attempt in range(damp_max_tries):
        Hd = H.clone()
        Hd.diagonal().add_(damp)
        try:
            # Use float64 for stable Cholesky + inverse (in_f <= 9216; ~1-3s worst case on 3090)
            L64 = torch.linalg.cholesky(Hd.double())
            Hinv64 = torch.cholesky_inverse(L64)
            Hinv64 = 0.5 * (Hinv64 + Hinv64.T)
            C64 = torch.linalg.cholesky(Hinv64, upper=True)
            return C64.float().contiguous()
        except Exception:
            damp *= 4.0
    # Final fallback in float32 with heavy damping
    Hdiag = H.diag().mean()
    for extra in (0.5, 2.0, 10.0):
        Hd = H + (damp * extra + float(Hdiag) * 0.1) * torch.eye(H.shape[0], device=device)
        try:
            L = torch.linalg.cholesky(Hd)
            Hinv = torch.cholesky_inverse(L)
            return torch.linalg.cholesky(0.5 * (Hinv + Hinv.T), upper=True).contiguous()
        except Exception:
            continue
    raise RuntimeError("Failed Cholesky factorization of Hessian inverse even with damping")
