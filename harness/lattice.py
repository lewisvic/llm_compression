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
    if (z.to(torch.int64).pow(2).sum(dim=1) > R_BOUND).any():
        raise ValueError("lattice_rank received vector with ||z||^2 > 280")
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
def nearest_in_ball(t: torch.Tensor, max_iter: int = 64) -> torch.Tensor:
    """Closest-ish integer vector z to t (in Euclidean norm) with ||z||^2 <= 280.

    Strategy:
      1. Round; for rows exceeding budget, initialize by radial scaling z = round(t * sqrt(275/||t||^2)).
      2. Greedy reduction of norm while norm^2 > 280 (bounded now because start norm is near 280).
      3. Exact fallback guarantee: zero coordinates with smallest marginal benefit on any row
         still over budget, then greedy budget-feasible coordinate additions for refinement.
    Guarantees (z.pow(2).sum(-1) <= 280).all() for every returned row.
    """
    t = t.float()
    z = torch.round(t).to(torch.int64)
    norm2 = z.pow(2).sum(dim=1)
    over = norm2 > R_BOUND
    if over.any():
        t_o = t[over]
        z_o = z[over]
        n2 = norm2[over].float()
        alpha = ((0.975 * R_BOUND) / n2.clamp_min(1e-9)).sqrt().unsqueeze(1)
        z_o = torch.round(t_o * alpha).to(torch.int64)
        # Greedy reduction loop while over budget (guaranteed to terminate in <=64 steps)
        for _ in range(max_iter):
            n2o = z_o.pow(2).sum(dim=1)
            active = n2o > R_BOUND
            if not active.any():
                break
            sgn = torch.sign(z_o)
            z_step = z_o - sgn.long()
            d_err = (t_o - z_step.float()).pow(2) - (t_o - z_o.float()).pow(2)
            d_norm = (z_o.pow(2) - z_step.pow(2)).float().clamp_min(1.0)
            score = torch.where(sgn != 0, d_err / d_norm, torch.full_like(d_err, 1e30))
            score = torch.where(active.unsqueeze(1), score, torch.full_like(score, 1e30))
            best_j = score.argmin(dim=1)
            best_row = active
            cur = z_o.gather(1, best_j.unsqueeze(1)).squeeze(1)
            dec = torch.where(cur > 0, -1, torch.where(cur < 0, 1, 0))
            new_z = z_o.scatter(1, best_j.unsqueeze(1), (cur + dec).unsqueeze(1))
            z_o = torch.where(best_row.unsqueeze(1), new_z, z_o)
        # Hard exact fallback for any stragglers: drop smallest-|t| coordinates until <=280
        still_over = z_o.pow(2).sum(dim=1) > R_BOUND
        if still_over.any():
            sub_t = t_o[still_over]
            sub_z = z_o[still_over].clone()
            # Order coordinates by |t| ascending (least important to approximate first)
            order = sub_t.abs().argsort(dim=1)
            z_sorted = torch.gather(sub_z, 1, order)
            sq = z_sorted.pow(2)
            # Remove cheapest coords from the front until remaining sum <= 280
            cum_from_end = torch.cumsum(sq.flip(1), dim=1).flip(1)
            # suffix_sums[j] = sum of sq[j:] (after removing first j coords)
            suffix_sums = torch.cat([cum_from_end, torch.zeros_like(cum_from_end[:, :1])], dim=1)
            k_remove = (suffix_sums > R_BOUND).long().sum(dim=1)  # first index with suffix<=280
            keep = torch.arange(sq.shape[1], device=t.device).unsqueeze(0) >= k_remove.unsqueeze(1)
            z_kept = z_sorted * keep.long()
            # Scatter back to original coordinate positions
            z_restored = torch.zeros_like(sub_z)
            z_restored.scatter_(1, order, z_kept)
            z_o[still_over] = z_restored
        z[over] = z_o

    # Greedy refinement on over-budget-projected rows: try single-coordinate moves toward t.
    # Vectorized coordinate selection: compute best coordinate move per row in 2 sweeps.
    for _ in range(2):
        zf = z.float()
        n2 = z.pow(2).sum(dim=1)
        # For +1 and -1 candidate moves on each coordinate, compute exact d_err and d_norm.
        d_norm_plus = (2 * z + 1).float()
        d_norm_minus = (-2 * z + 1).float()
        d_err_plus = (t - (zf + 1.0)).pow(2) - (t - zf).pow(2)
        d_err_minus = (t - (zf - 1.0)).pow(2) - (t - zf).pow(2)
        cand_dnorm = torch.stack([d_norm_plus, d_norm_minus], dim=-1)  # (N, 16, 2)
        cand_derr = torch.stack([d_err_plus, d_err_minus], dim=-1)
        ok = (n2.view(-1, 1, 1) + cand_dnorm <= R_BOUND) & (cand_derr < -1e-6)
        gain = torch.where(ok, -cand_derr, torch.full_like(cand_derr, -1e30))
        flat_gain = gain.reshape(gain.shape[0], -1)
        best = flat_gain.argmax(dim=1)
        has_improve = flat_gain.gather(1, best.unsqueeze(1)).squeeze(1) > -1e29
        coord_idx = best // 2
        dir_idx = best % 2  # 0 -> +1, 1 -> -1
        delta = torch.where(dir_idx == 0, 1, -1)
        z = torch.where(has_improve.unsqueeze(1), z.scatter(1, coord_idx.unsqueeze(1), z.gather(1, coord_idx.unsqueeze(1)) + delta.unsqueeze(1)), z)

    n_final = z.pow(2).sum(dim=1)
    assert int(n_final.max().item()) <= R_BOUND, f"nearest_in_ball violated bound: {n_final.max().item()}"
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
                          damp_max_tries: int = 6) -> torch.Tensor:
    """Given CPU float32 Hessian H = X^T X, return upper Cholesky C of (H + damp I)^{-1} on GPU (float32).

    Uses fast float32 factorization first (damped H is strongly PD); falls back to float64 and
    then heavier damping only if float32 Cholesky fails or returns non-finite values.
    """
    H = H_cpu.to(device=device, dtype=torch.float32)
    H = 0.5 * (H + H.transpose(0, 1))
    mean_diag = H.diag().mean().clamp_min(1e-12).item()
    damp = float(damp_pct) * mean_diag
    for _ in range(damp_max_tries):
        Hd = H.clone()
        Hd.diagonal().add_(damp)
        try:
            L = torch.linalg.cholesky(Hd)
            Hinv = torch.cholesky_inverse(L)
            Hinv = 0.5 * (Hinv + Hinv.T)
            C = torch.linalg.cholesky(Hinv, upper=True)
            if bool(torch.isfinite(C).all().item()):
                return C.contiguous()
        except Exception:
            pass
        damp *= 4.0
    # Float64 fallback for exceptionally ill-conditioned cases
    damp64 = float(damp_pct) * mean_diag
    for _ in range(damp_max_tries):
        Hd = H.double()
        Hd.diagonal().add_(damp64)
        try:
            L64 = torch.linalg.cholesky(Hd)
            Hinv64 = torch.cholesky_inverse(L64)
            C64 = torch.linalg.cholesky(0.5 * (Hinv64 + Hinv64.T), upper=True)
            return C64.float().contiguous()
        except Exception:
            damp64 *= 4.0
    raise RuntimeError("compute_cholesky_hinv failed after float32 and float64 retries")




def _nib_core(t: torch.Tensor, iters: int = 16) -> torch.Tensor:
    """Static-shape, sync-free nearest-in-ball approximation (compiled per shape).

    Guarantees ||z||^2 <= 280 via radial init, masked greedy norm reduction, and exact
    suffix-drop fallback; finishes with 2 budget-feasible single-coordinate error sweeps.
    """
    z = torch.round(t)
    n2 = (z * z).sum(dim=1, keepdim=True)
    alpha = torch.where(n2 > float(R_BOUND), ((0.975 * R_BOUND) / n2.clamp_min(1e-9)).sqrt(), torch.ones_like(n2))
    z = torch.round(t * alpha)
    for _ in range(iters):
        n2 = (z * z).sum(dim=1, keepdim=True)
        active = n2 > float(R_BOUND)
        sgn = torch.sign(z)
        z_step = z - sgn
        d_err = (t - z_step).pow(2) - (t - z).pow(2)
        d_norm = (z * z - z_step * z_step).clamp_min(1.0)
        score = torch.where(active & (sgn != 0), d_err / d_norm, torch.full_like(d_err, 1e30))
        best_j = score.argmin(dim=1, keepdim=True)
        cur = torch.gather(z, 1, best_j)
        dec = torch.where(cur > 0, -1.0, torch.where(cur < 0, 1.0, 0.0))
        z_new = torch.where(active, cur + dec, cur)
        z = torch.scatter(z, 1, best_j, z_new)

    n2 = (z * z).sum(dim=1, keepdim=True)
    still = (n2 > float(R_BOUND)).squeeze(1)
    order = t.abs().argsort(dim=1)
    z_s = torch.gather(z, 1, order)
    sq = z_s * z_s
    suffix = torch.cat([torch.cumsum(sq.flip(1), dim=1).flip(1), torch.zeros_like(sq[:, :1])], dim=1)
    k_rem = (suffix > float(R_BOUND)).long().sum(dim=1)
    keep = (torch.arange(sq.shape[1], device=t.device).unsqueeze(0) >= k_rem.unsqueeze(1)).to(z.dtype)
    z_rest = torch.gather(z_s * keep, 1, order.argsort(dim=1))
    z = torch.where(still.unsqueeze(1), z_rest, z)

    for _ in range(2):
        n2 = (z * z).sum(dim=1, keepdim=True)
        zp = z + 1.0
        zm = z - 1.0
        dn_p = (zp * zp - z * z).float()
        dn_m = (zm * zm - z * z).float()
        de_p = (t - zp).pow(2) - (t - z).pow(2)
        de_m = (t - zm).pow(2) - (t - z).pow(2)
        ok_p = (n2 + dn_p <= float(R_BOUND)) & (de_p < -1e-6)
        ok_m = (n2 + dn_m <= float(R_BOUND)) & (de_m < -1e-6)
        zero_u = torch.zeros_like(t).unsqueeze(-1)
        gain = torch.cat([
            torch.where(ok_p.unsqueeze(-1), -de_p.unsqueeze(-1), zero_u),
            torch.where(ok_m.unsqueeze(-1), -de_m.unsqueeze(-1), zero_u),
        ], dim=-1)
        flat_g = gain.reshape(gain.shape[0], -1)
        best = flat_g.argmax(dim=1)
        j_col = (best // 2).unsqueeze(1)
        is_p = (best % 2 == 0).unsqueeze(1)
        n2_best = n2 + torch.where(is_p, dn_p.gather(1, j_col), dn_m.gather(1, j_col))
        best_gain = torch.gather(flat_g, 1, best.unsqueeze(1))
        do = (best_gain > 1e-6) & (n2_best <= float(R_BOUND))
        cur = torch.gather(z, 1, j_col)
        step_v = torch.where(is_p, torch.ones_like(cur), -torch.ones_like(cur))
        z = torch.scatter(z, 1, j_col, torch.where(do, cur + step_v, cur))
    return torch.round(z).to(torch.int64)


def _rank_core(z: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Static-shape exact lattice rank for z with ||z||^2 <= R_BOUND (no host sync)."""
    n = z.shape[0]
    z64 = z.to(torch.int64)
    out = torch.zeros(n, dtype=torch.int64, device=z.device)
    rem = torch.full((n,), R_BOUND, dtype=torch.int64, device=z.device)
    vs = torch.arange(_V_MIN, _V_MAX + 1, dtype=torch.int64, device=z.device)
    vs_sq = vs * vs
    nbins = _NUM_BINS
    for i in range(G_DIM):
        zi = z64[:, i]
        less = vs.unsqueeze(0) < zi.unsqueeze(1)
        rem_v = rem.unsqueeze(1) - vs_sq.unsqueeze(0)
        valid = less & (rem_v >= 0)
        idx = rem_v.clamp(0, R_BOUND)
        contrib = table[G_DIM - 1 - i].index_select(0, idx.reshape(-1)).reshape(n, nbins)
        out = out + (contrib * valid.to(torch.int64)).sum(dim=1)
        rem = rem - zi * zi
    return out



_FAST_OPS_CACHE: Dict[str, Any] = {}


def _get_fast_ops(device: torch.device):
    key = str(device)
    if key not in _FAST_OPS_CACHE:
        import torch._dynamo
        torch._dynamo.config.cache_size_limit = max(128, int(torch._dynamo.config.cache_size_limit))
        table, _ = get_lattice_table(device)
        ops = {"table": table}
        try:
            ops["nib"] = torch.compile(_nib_core, fullgraph=True, dynamic=False)
            ops["rank"] = torch.compile(_rank_core, fullgraph=True, dynamic=False)
            # Warm common row counts once (Inductor disk cache persists across processes).
            # Inductor disk cache is shared across processes on this machine.
            for r in (1024, 2560, 3072, 4096, 8192, 9216, 262144):
                _x = torch.randn(r, G_DIM, device=device)
                _z = ops["nib"](_x).clone()
                _c = ops["rank"](_z, table).clone()
            torch.cuda.synchronize(device)
        except Exception as e:
            print(f"[lattice] static compile fallback to eager: {e!r}", flush=True)
            ops["nib"] = _nib_core
            ops["rank"] = _rank_core
        _FAST_OPS_CACHE[key] = ops
    return _FAST_OPS_CACHE[key]


@torch.no_grad()
def encode_gptq_lattice_groups(
    W: torch.Tensor,
    C: torch.Tensor,
    target_norm2: float = 210.0,
    residual: bool = False,
    scale2_div: float = 8.0,
    weight_dtype: torch.dtype = torch.bfloat16,
    row_chunk: int = 16384,
    superblock: int = 128,
    refit_scale_h: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Block-lazy exact GPTQ where each 16-group is quantized jointly in Z^16 ball.

    Given compensated group weights wg (rows, 16):
      z1 = nearest_in_ball(wg / s1); q1 = s1 * z1
      if residual: z2 = nearest_in_ball((wg - q1)/(s1/scale2_div)), q = q1 + s2*z2.
    Error d = wg - q is mapped via C_sub^{-1} to exact sequential GPTQ residuals so
    cross-group update inside a superblock and block update across superblocks match
    sequential per-column GPTQ exactly given identical Q.
    """
    assert superblock % G_DIM == 0
    out_f, in_f = W.shape
    assert in_f % G_DIM == 0 and C.shape == (in_f, in_f)
    dev = W.device
    n_groups = in_f // G_DIM

    ops = _get_fast_ops(dev)
    fn_nib = ops["nib"]
    fn_rank = ops["rank"]
    table = ops["table"]

    # Fit initial row scale s1 with compiled _nib_core on bounded flat vector chunks
    W3 = W.reshape(out_f, n_groups, G_DIM)
    s_row = (W3.pow(2).sum(dim=2).mean(dim=1).clamp_min(1e-20) / float(target_norm2)).sqrt().clamp_min(1e-20)
    s_fp = s_row.float()
    # Fixed LS tile shape -> compiles _nib_core at batch 262144 only once for the entire run.
    # Choose rc_ls so rc_ls * n_groups is a multiple of 262144 or use a fixed zero-padded 262144 block.
    LS_B = 262144
    for rr0 in range(0, out_f, max(1, LS_B // n_groups)):
        rc_ls = max(1, LS_B // n_groups)
        rr1 = min(out_f, rr0 + rc_ls)
        rc = rr1 - rr0
        sub = W3[rr0:rr1]
        sr = s_fp[rr0:rr1].clone()
        flat = (sub / sr.view(rc, 1, 1)).reshape(-1, G_DIM)
        zparts = []
        for v0 in range(0, flat.shape[0], LS_B):
            chunk_t = flat[v0:v0 + LS_B]
            n_pad = LS_B - chunk_t.shape[0]
            if n_pad > 0:
                chunk_t = torch.cat([chunk_t, torch.zeros(n_pad, G_DIM, device=dev, dtype=chunk_t.dtype)], dim=0)
            zparts.append(fn_nib(chunk_t)[:LS_B - n_pad].clone().float())
        zg = torch.cat(zparts, dim=0).reshape(rc, n_groups, G_DIM)
        # Keep LS iterations inside same loop (3 iterations refit on zg)
        for _ in range(2):
            sr = ((sub * zg).sum(dim=(1, 2)) / zg.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)).clamp_min(1e-20)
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
        del sub, sr, zg, flat, zparts
    s1_fp16_all = s_fp.to(torch.float16)

    codes1_all = torch.empty(out_f, n_groups, dtype=torch.int64, device=dev)
    codes2_all = torch.empty(out_f, n_groups, dtype=torch.int64, device=dev) if residual else None

    Cinv = torch.linalg.inv(C).float()
    H_mat = (Cinv @ Cinv.T).float() if refit_scale_h else None

    # Pre-slice contiguous C cross-blocks for clean GEMM in loop
    n_sb = (in_f + superblock - 1) // superblock
    C_cross_pre = []
    C_tail_pre = []
    for sb_i in range(n_sb):
        i1 = sb_i * superblock
        i2 = min(in_f, i1 + superblock)
        lst = []
        for c0 in range(i1, i2, G_DIM):
            l0 = c0 - i1
            lst.append(C[i1:c0, c0:c0 + G_DIM].contiguous() if l0 > 0 else None)
        C_cross_pre.append(lst)
        C_tail_pre.append(C[i1:i2, i2:].contiguous() if i2 < in_f else None)
    Cinv_diag_pre = [Cinv[c0:c0 + G_DIM, c0:c0 + G_DIM].contiguous() for c0 in range(0, in_f, G_DIM)]

    for r0 in range(0, out_f, row_chunk):
        r1 = min(out_f, r0 + row_chunk)
        rc = r1 - r0
        Wm = W[r0:r1].clone().float()
        s1 = s1_fp16_all[r0:r1].float()
        s1_col = s1.view(rc, 1)
        s2_col = (s1 / float(scale2_div)).view(rc, 1)
        Z_eff = torch.empty((rc, in_f), dtype=torch.float32, device=dev) if refit_scale_h else None

        for sb_i in range(n_sb):
            i1 = sb_i * superblock
            i2 = min(in_f, i1 + superblock)
            bw = i2 - i1
            Err_blk = torch.zeros(rc, bw, dtype=torch.float32, device=dev)
            ng_sb = bw // G_DIM
            for gl in range(ng_sb):
                l0 = gl * G_DIM
                l1 = l0 + G_DIM
                c0 = i1 + l0
                c1 = c0 + G_DIM
                wg = Wm[:, c0:c1]
                if l0 > 0:
                    wg = wg - Err_blk[:, :l0] @ C_cross_pre[sb_i][gl]
                z1 = fn_nib(wg / s1_col).clone()
                q1 = s1_col * z1.float()
                if residual:
                    z2 = fn_nib((wg - q1) / s2_col).clone()
                    q = (q1 + s2_col * z2.float()).to(weight_dtype).float()
                    codes2_all[r0:r1, c0 // G_DIM] = fn_rank(z2, table)
                    if refit_scale_h:
                        Z_eff[:, c0:c1] = z1.float() + z2.float() * (1.0 / float(scale2_div))
                else:
                    q = q1.to(weight_dtype).float()
                    if refit_scale_h:
                        Z_eff[:, c0:c1] = z1.float()
                Wm[:, c0:c1].copy_(q)
                Err_blk[:, l0:l1].copy_((wg - q) @ Cinv_diag_pre[c0 // G_DIM])
                codes1_all[r0:r1, c0 // G_DIM] = fn_rank(z1, table)

            if i2 < in_f:
                Wm[:, i2:] -= Err_blk @ C_tail_pre[sb_i]
        if refit_scale_h:
            WH = W[r0:r1].float() @ H_mat
            ZH = Z_eff @ H_mat
            num = (WH * Z_eff).sum(dim=1)
            den = (ZH * Z_eff).sum(dim=1).clamp_min(1e-12)
            s_new = (num / den).clamp_min(1e-20)
            s1_fp16_all[r0:r1] = s_new.to(torch.float16)
            del WH, ZH, Z_eff
        del Wm, Err_blk
    del Cinv, H_mat

    return codes1_all, s1_fp16_all, codes2_all, None
