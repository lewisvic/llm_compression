"""Prototype lattice code (blog Step 9/11) rank/unrank + encoding error tests."""
import math
import time
import torch

_R_BOUND = 280
_G_DIM = 16
_V_MIN = -int(math.isqrt(_R_BOUND))  # -16
_V_MAX = int(math.isqrt(_R_BOUND))    # 16
_NUM_BINS = _V_MAX - _V_MIN + 1      # 33


def build_lattice_table(device=None):
    R = _R_BOUND
    G = _G_DIM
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
    assert total < (1 << 63), total
    t = torch.tensor(cnt, dtype=torch.int64, device=device)
    return t, total


def lattice_rank(z: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """z: (N, 16) int64 integer vectors with ||z||^2 <= 280 -> codes in [0, N_ball)."""
    device = z.device
    n = z.shape[0]
    G = z.shape[1]
    R = _R_BOUND
    out = torch.zeros(n, dtype=torch.int64, device=device)
    rem = torch.full((n,), R, dtype=torch.int64, device=device)
    vs = torch.arange(_V_MIN, _V_MAX + 1, dtype=torch.int64, device=device)  # (33,)
    vs_sq = vs * vs
    for i in range(G):
        zi = z[:, i]
        # smaller values u < zi with u^2 <= rem
        less = vs.unsqueeze(0) < zi.unsqueeze(1)  # (n, 33)
        rem_v = rem.unsqueeze(1) - vs_sq.unsqueeze(0)
        valid = less & (rem_v >= 0)
        idx = rem_v.clamp_(0, R)
        contrib = table[G - 1 - i].index_select(0, idx.reshape(-1)).reshape(n, _NUM_BINS)
        out += (contrib * valid.long()).sum(dim=1)
        rem = rem - zi * zi
    return out


def lattice_unrank(codes: torch.Tensor, table: torch.Tensor, total: int, chunk: int = 65536) -> torch.Tensor:
    """codes: (N,) int64 -> (N, 16) int64 vectors."""
    device = codes.device
    n = codes.shape[0]
    G = _G_DIM
    R = _R_BOUND
    out = torch.empty(n, G, dtype=torch.int64, device=device)
    vs = torch.arange(_V_MIN, _V_MAX + 1, dtype=torch.int64, device=device)
    vs_sq = vs * vs
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        r = codes[s:e].clone().to(torch.int64)
        cn = e - s
        rem = torch.full((cn,), R, dtype=torch.int64, device=device)
        z_chunk = out[s:e]
        for i in range(G):
            # cum_before[j] = count of vectors with coord i < vs[j]
            rem_v = rem.unsqueeze(1) - vs_sq.unsqueeze(0)
            valid = rem_v >= 0
            idx = rem_v.clamp(0, R)
            contrib = table[G - 1 - i].index_select(0, idx.reshape(-1)).reshape(cn, _NUM_BINS) * valid.long()
            # cum inclusive then shift right by 1 -> cum_before with leading 0
            cum_inc = contrib.cumsum(dim=1)
            cum_before = torch.cat([torch.zeros(cn, 1, dtype=torch.int64, device=device), cum_inc[:, :-1]], dim=1)
            # find largest j such that cum_before[j] <= r
            j = (cum_before <= r.unsqueeze(1)).long().sum(dim=1) - 1
            j = j.clamp_(0, _NUM_BINS - 1)
            zi = vs[j]
            z_chunk[:, i] = zi
            cb = cum_before.gather(1, j.unsqueeze(1)).squeeze(1)
            r = r - cb
            rem = rem - zi * zi
    return out


@torch.no_grad()
def nearest_in_ball(t: torch.Tensor, max_iter: int = 40) -> torch.Tensor:
    """Approximate closest integer point with ||z||^2 <= 280 for t: (N, 16) float32."""
    z = torch.round(t).to(torch.int64)
    norm2 = z.pow(2).sum(dim=1)
    over = norm2 > _R_BOUND
    if not over.any():
        return z
    # Handle over-budget groups with greedy coordinate reduction toward 0
    t_over = t[over]
    z_over = z[over]
    ar = torch.arange(z.shape[1], device=z.device).unsqueeze(0).expand(z_over.shape[0], -1)
    for _ in range(max_iter):
        norm2_o = z_over.pow(2).sum(dim=1)
        active = norm2_o > _R_BOUND
        if not active.any():
            break
        # direction toward zero: -sign(z); for z==0 try +/-1? only reduce nonzero coords
        sgn = torch.sign(z_over)
        # if z_over all zero impossible since norm2>280
        z_step = z_over - sgn.long()  # move one integer toward 0
        d_err = (t_over - z_step.float()).pow(2) - (t_over - z_over.float()).pow(2)
        d_norm = (z_over.pow(2) - z_step.pow(2)).float().clamp_min(1.0)
        score = torch.where(sgn != 0, d_err / d_norm, torch.full_like(d_err, 1e30))
        # mask inactive rows to avoid index errors
        best_j = score.argmin(dim=1)
        best_j = torch.where(active, best_j, torch.zeros_like(best_j))
        cur = z_over.gather(1, best_j.unsqueeze(1)).squeeze(1)
        new_val = cur - torch.where(cur > 0, 1, -1)
        z_over.scatter_(1, best_j.unsqueeze(1), torch.where(active, new_val, cur).unsqueeze(1))
    z[over] = z_over
    return z


@torch.no_grad()
def encode_row_scale(Wg: torch.Tensor, n_iter: int = 4, init_target_norm2: float = 220.0):
    """Wg: (out_f, G_per_row, 16) float32 -> codes, scales(out_f,), z1."""
    out_f, gpr, g = Wg.shape
    flat = Wg.reshape(out_f * gpr, g)
    # Initial scale per row from mean group norm
    mean_norm2 = Wg.pow(2).sum(dim=2).mean(dim=1).clamp_min(1e-16)
    s = (mean_norm2 / init_target_norm2).sqrt()  # (out_f,)
    for it in range(n_iter):
        t = (Wg / s.view(out_f, 1, 1)).reshape(-1, g)
        z = nearest_in_ball(t)
        zf = z.reshape(out_f, gpr * g).float()
        wf = Wg.reshape(out_f, gpr * g)
        s_new = (wf * zf).sum(dim=1) / zf.pow(2).sum(dim=1).clamp_min(1e-12)
        s = s_new.clamp_min(1e-12)
    t = (Wg / s.view(out_f, 1, 1)).reshape(-1, g)
    z = nearest_in_ball(t)
    return z, s


def test_bijection():
    dev = torch.device("cuda:0")
    t0 = time.time()
    table, total = build_lattice_table(dev)
    print(f"table built in {time.time()-t0:.3f}s total={total} ({total/2**63:.4f} of 2^63)")
    torch.manual_seed(0)
    # random points via unrank of random codes
    codes = torch.randint(0, total, (200_000,), dtype=torch.int64, device=dev)
    # include edge codes
    edge = torch.tensor([0, 1, 2, total - 1, total - 2, (total // 2)], dtype=torch.int64, device=dev)
    codes[:edge.numel()] = edge
    z = lattice_unrank(codes, table, total)
    n2 = z.pow(2).sum(dim=1)
    assert (n2 <= _R_BOUND).all(), n2.max()
    t0 = time.time()
    r2 = lattice_rank(z, table)
    assert torch.equal(r2, codes), f"mismatch {(r2 != codes).sum()} maxdiff {(r2 - codes).abs().max()}"
    print(f"200k bijection OK, max ||z||^2={n2.max().item()} mean ||z||^2={n2.float().mean().item():.1f}, rank time={time.time()-t0:.3f}s")
    t0 = time.time()
    z_dec = lattice_unrank(codes, table, total)
    print(f"unrank 200k time={time.time()-t0:.3f}s")


if __name__ == "__main__":
    test_bijection()
