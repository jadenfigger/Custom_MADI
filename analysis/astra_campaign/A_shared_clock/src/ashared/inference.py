"""Inference: joint rank-one shared-rate test, separate per-channel tests, diagnostics.

Data layout: Y[b, c, t] with channel c = 3*i + j (i = preparation, j = detector).
Whitening S[j, t] (= 1/sigma for homoscedastic data). All residuals are returned in
noise units (chi-square scale).
"""
from __future__ import annotations

import numpy as np

DET = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
GOLD = (np.sqrt(5.0) - 1.0) / 2.0
MAX_LOCAL = 8

# Verification hook for the injected inference bug (skip offset projection). Never set in production.
_BUG_NO_CENTER = False


# ----------------------------------------------------------------------------- basis
def offset_dirs(S):
    return S / np.linalg.norm(S, axis=1, keepdims=True)


def exp_dirs(logk, S, O, times):
    """Unit whitened exponential directions orthogonal to the whitened offset.

    logk: (P,) log10 rates -> (P, 3, T). Uses expm1 so that small k keeps precision
    (the constant part is removed by the projection anyway)."""
    k = 10.0 ** np.asarray(logk, float)
    kt = k[:, None, None] * times[None, None, :]
    # expm1 keeps precision when exp(-kt) ~ 1; plain exp when it is not (the constant is projected out either way)
    small = (k * times.max() < 1.0)[:, None, None]
    g = S[None, :, :] * np.where(small, np.expm1(-kt), np.exp(-kt))
    if not _BUG_NO_CENTER:
        g = g - np.sum(g * O[None], axis=2, keepdims=True) * O[None]
    return g / np.linalg.norm(g, axis=2, keepdims=True)


def prepare(Y, S):
    O = offset_dirs(S)
    Yw = Y * S[DET][None, :, :]
    if _BUG_NO_CENTER:
        E0 = np.sum(Yw ** 2, axis=2)
    else:
        Yp = Yw - np.sum(Yw * O[DET][None], axis=2, keepdims=True) * O[DET][None]
        E0 = np.sum(Yp ** 2, axis=2)
    return Yw, O, E0


def coeffs(Yw_rows, U_rows):
    return np.sum(Yw_rows * U_rows, axis=-1)


def top_sv2(a):
    """Largest squared singular value of stacked (..., r, 3) matrices."""
    G = a @ np.swapaxes(a, -1, -2)
    return np.linalg.eigvalsh(G)[..., -1]


# ----------------------------------------------------------------------------- refinement
def local_max_pairs(G):
    K = G.shape[1]
    left = np.concatenate([np.full((G.shape[0], 1), -np.inf), G[:, :-1]], axis=1)
    right = np.concatenate([G[:, 1:], np.full((G.shape[0], 1), -np.inf)], axis=1)
    is_max = (G > left) & (G >= right)
    rows, cols = np.nonzero(is_max)
    vals = G[rows, cols]
    order = np.lexsort((-vals, rows))
    rows, cols = rows[order], cols[order]
    first = np.r_[0, np.flatnonzero(np.diff(rows)) + 1]
    rank = np.arange(rows.size) - np.repeat(first, np.diff(np.r_[first, rows.size]))
    keep = rank < MAX_LOCAL
    n_local = np.bincount(rows, minlength=G.shape[0])
    return rows[keep], cols[keep], n_local


def golden_max_clean(f, rows, lo, hi, iters):
    """Vectorised golden-section maximisation on per-row brackets."""
    lo = lo.astype(float).copy()
    hi = hi.astype(float).copy()
    c = hi - GOLD * (hi - lo)
    d = lo + GOLD * (hi - lo)
    fc, fd = f(rows, c), f(rows, d)
    for _ in range(iters):
        m = fc > fd  # max lies in [lo, d]
        new_lo = np.where(m, lo, c)
        new_hi = np.where(m, d, hi)
        new_c = np.where(m, new_hi - GOLD * (new_hi - new_lo), d)
        new_d = np.where(m, c, new_lo + GOLD * (new_hi - new_lo))
        x_eval = np.where(m, new_c, new_d)
        f_eval = f(rows, x_eval)
        fc_new = np.where(m, f_eval, fd)
        fd_new = np.where(m, fc, f_eval)
        lo, hi, c, d, fc, fd = new_lo, new_hi, new_c, new_d, fc_new, fd_new
    x = 0.5 * (lo + hi)
    return x, f(rows, x)


def profile(G, f, grid, iters):
    """Global max over the grid plus refinement of every interior/boundary local maximum.

    Returns best value, best log k, n_local, second best value (distinct optimum)."""
    nrow, K = G.shape
    rows, cols, n_local = local_max_pairs(G)
    lo = grid[np.maximum(cols - 1, 0)]
    hi = grid[np.minimum(cols + 1, K - 1)]
    x, fx = golden_max_clean(f, rows, lo, hi, iters)
    gv = G[rows, cols]
    use_grid = gv >= fx
    x = np.where(use_grid, grid[cols], x)
    fx = np.where(use_grid, gv, fx)
    best = np.full(nrow, -np.inf)
    np.maximum.at(best, rows, fx)
    is_best = fx >= best[rows]
    # first best per row
    order = np.lexsort((~is_best, rows))
    r_sorted = rows[order]
    first = np.r_[0, np.flatnonzero(np.diff(r_sorted)) + 1]
    best_idx = order[first]
    bx = np.full(nrow, np.nan)
    bx[rows[best_idx]] = x[best_idx]
    step = grid[1] - grid[0]
    distinct = np.abs(x - bx[rows]) > step
    second = np.full(nrow, -np.inf)
    if np.any(distinct):
        np.maximum.at(second, rows[distinct], fx[distinct])
    return best, bx, n_local, second


# ----------------------------------------------------------------------------- main fit
def fit_batch(Y, S, times, logk_min, logk_max, n_grid, iters, withheld=True, diagnostics=True):
    times = np.asarray(times, float)
    B = Y.shape[0]
    grid = np.linspace(logk_min, logk_max, n_grid)
    step = grid[1] - grid[0]
    Yw, O, E0 = prepare(Y, S)
    Ug = exp_dirs(grid, S, O, times)  # (K, 3, T)
    a_grid = np.einsum("bct,kct->bkc", Yw, Ug[:, DET])  # (B, K, 9)
    E0tot = E0.sum(axis=1)

    def f_joint(rows, x):
        U = exp_dirs(x, S, O, times)[:, DET]
        a = coeffs(Yw[rows], U).reshape(-1, 3, 3)
        return top_sv2(a)

    def f_common(rows, x):
        U = exp_dirs(x, S, O, times)[:, DET]
        return np.sum(coeffs(Yw[rows], U) ** 2, axis=1)

    out = {}
    Gj = top_sv2(a_grid.reshape(B, n_grid, 3, 3))
    bj, xj, nj, sj = profile(Gj, f_joint, grid, iters)
    out.update(_pack("joint", E0tot, bj, xj, nj, sj, grid, step, f_joint, B))
    Gc = np.sum(a_grid ** 2, axis=2)
    bc, xc, nc, sc = profile(Gc, f_common, grid, iters)
    out.update(_pack("common", E0tot, bc, xc, nc, sc, grid, step, f_common, B, light=True))
    out["T_offset"] = E0tot

    # separate per-channel fits
    Gs = np.transpose(a_grid, (0, 2, 1)).reshape(B * 9, n_grid) ** 2
    Yw_flat = Yw.reshape(B * 9, -1)
    det_flat = np.tile(DET, B)

    def f_sep(rows, x):
        U = exp_dirs(x, S, O, times)  # (P,3,T)
        u = U[np.arange(len(rows)), det_flat[rows]]
        return np.sum(Yw_flat[rows] * u, axis=1) ** 2

    bs, xs, ns, ss = profile(Gs, f_sep, grid, iters)
    Tsep = np.maximum(E0.reshape(-1) - bs, 0.0).reshape(B, 9)
    out["T_sep"] = Tsep
    out["T_sep_max"] = Tsep.max(axis=1)
    xs = xs.reshape(B, 9)
    zero_s = (bs.reshape(B, 9) <= 1e-18 * (1.0 + E0))
    out["logk_sep"] = np.where(zero_s, np.nan, xs)
    out["sep_at_bound"] = (xs - logk_min < step) | (logk_max - xs < step)
    out["sep_n_local"] = ns.reshape(B, 9)

    if diagnostics:
        out.update(_diagnostics(Y, Yw, S, O, times, out["logk_common_raw"]))
    if withheld:
        out.update(withheld_predict(Y, S, times, grid, iters))
    return out


def _pack(name, E0tot, best, bx, n_local, second, grid, step, f, B, light=False):
    lo, hi = grid[0], grid[-1]
    T = np.maximum(E0tot - best, 0.0)
    zero = best <= 1e-18 * (1.0 + E0tot)
    finite = np.isfinite(T) & np.isfinite(bx)
    at_lo = bx - lo < step
    at_hi = hi - bx < step
    reason = np.where(~finite, 4, np.where(zero, 3, np.where(at_lo, 1, np.where(at_hi, 2, 0))))
    d = {
        f"T_{name}": T,
        f"logk_{name}": np.where(zero, np.nan, bx),
        f"logk_{name}_raw": bx,
        f"{name}_reason": reason.astype(np.int8),  # 0 ok,1 at_lower,2 at_upper,3 zero_amplitude,4 nonfinite
    }
    if not light:
        h = 1e-4
        xp = np.clip(bx + h, lo, hi)
        xm = np.clip(bx - h, lo, hi)
        rows = np.arange(B)
        grad = -(f(rows, xp) - f(rows, xm)) / np.where(xp - xm > 0, xp - xm, np.nan)
        d[f"{name}_n_local"] = n_local
        d[f"{name}_second_T"] = np.where(np.isfinite(second), np.maximum(E0tot - second, 0.0), np.nan)
        d[f"{name}_grad"] = grad
        d[f"{name}_bound_dist_dec"] = np.minimum(bx - lo, hi - bx)
    return d


def _diagnostics(Y, Yw, S, O, times, logk_common):
    B = Y.shape[0]
    U = exp_dirs(logk_common, S, O, times)[:, DET]
    a = coeffs(Yw, U).reshape(B, 3, 3)
    sv = np.linalg.svd(a, compute_uv=False)
    na = np.linalg.norm(a.reshape(B, -1), axis=1)
    rank_res = np.where(na > 0, np.sqrt(sv[:, 1] ** 2 + sv[:, 2] ** 2) / np.where(na > 0, na, 1), np.nan)
    blk = np.flatnonzero(np.isclose(np.diff(times), times[1] - times[0]))
    idx = np.r_[blk, blk[-1] + 1]  # equally spaced block (4..44)
    Dlt = np.diff(Y[:, :, idx], axis=2)  # (B, 9, m)
    num_a, den_a = Dlt[:, :, 1:], Dlt[:, :, :-1]
    g = np.sum(num_a * den_a, axis=(1, 2)) / np.where(np.sum(den_a ** 2, axis=(1, 2)) > 0, np.sum(den_a ** 2, axis=(1, 2)), 1)
    r = num_a - g[:, None, None] * den_a
    den = np.sqrt(np.sum(num_a ** 2, axis=(1, 2)))
    scale_res = np.where(den > 0, np.sqrt(np.sum(r ** 2, axis=(1, 2))) / np.where(den > 0, den, 1), np.nan)
    s2_d1 = np.linalg.svd(Dlt[:, :, 0].reshape(B, 3, 3), compute_uv=False)[:, 1]
    s2_stack = np.linalg.svd(Dlt, compute_uv=False)[:, 1]
    return {
        "rank_res": rank_res,
        "scale_res": scale_res,
        "s2_amp": sv[:, 1],
        "s1_amp": sv[:, 0],
        "s2_diff1": s2_d1,
        "s2_diffstack": s2_stack,
        "rank_unresolved": ~(na > 0),
        "scale_unresolved": ~(den > 0),
    }


def withheld_predict(Y, S, times, grid, iters):
    """Fit shared k on preparations 1-2 (channels 0..5); anchor prep 3 at t[0], t[-1]; predict interior."""
    B = Y.shape[0]
    Y6 = Y[:, :6]
    Yw, O, E0 = prepare(np.concatenate([Y6, np.zeros((B, 3, Y.shape[2]))], axis=1), S)
    Yw6 = Yw[:, :6]
    Ug = exp_dirs(grid, S, O, times)
    a_grid = np.einsum("bct,kct->bkc", Yw6, Ug[:, DET[:6]])
    G = top_sv2(a_grid.reshape(B, len(grid), 2, 3))

    def f6(rows, x):
        U = exp_dirs(x, S, O, times)[:, DET[:6]]
        return top_sv2(coeffs(Yw6[rows], U).reshape(-1, 2, 3))

    best, bx, _, _ = profile(G, f6, grid, iters)
    zero = best <= 1e-18 * (1.0 + E0[:, :6].sum(axis=1))
    k = 10.0 ** bx
    e = np.exp(-k[:, None] * times[None, :])  # (B, T)
    y3 = Y[:, 6:9]  # (B, 3, T)
    den = e[:, 0] - e[:, -1]
    A = (y3[:, :, 0] - y3[:, :, -1]) / den[:, None]
    C = y3[:, :, 0] - A * e[:, 0][:, None]
    pred = C[:, :, None] + A[:, :, None] * e[:, None, :]
    inner = slice(1, len(times) - 1)
    sig = 1.0 / S[:, inner]  # (3, Ti) per-detector sigma at interior times
    z = (pred[:, :, inner] - y3[:, :, inner]) / sig[None]
    w2 = (e[:, None, inner] - e[:, -1][:, None, None]) / den[:, None, None]  # weight on y(t0)
    w1 = 1.0 - w2
    sig0 = 1.0 / S[:, 0]
    sigL = 1.0 / S[:, -1]
    anchor_var = (w2 ** 2) * (sig0[None, :, None] ** 2) + (w1 ** 2) * (sigL[None, :, None] ** 2)
    z = np.where(zero[:, None, None], np.nan, z)
    return {
        "wh_logk": np.where(zero, np.nan, bx),
        "wh_z": z.reshape(B, -1),
        "wh_Q": np.sum(z.reshape(B, -1) ** 2, axis=1),
        "wh_anchor_var_rel": (anchor_var / sig[None] ** 2).reshape(B, -1),
    }


def homoscedastic_S(sigma, T):
    return np.full((3, T), 1.0 / sigma)


def relaxation_S(sigma, times, T_det):
    """Whitening for compensated data: y' = y / exp(-t/T_j), var = sigma^2 exp(2t/T_j)."""
    times = np.asarray(times, float)
    return np.exp(-times[None, :] / np.asarray(T_det, float)[:, None]) / sigma
