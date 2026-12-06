"""Signal reductions from snapshot Y (numpy only).  dM = Y[i_delta] + Y[i_Delta] - Y[i_Delta+delta]."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from . import units as U

_WCHUNK = 2048


def dM_from_Y(Y):
    """Y (n, 13, 3) -> dM (8, n, 3)."""
    Y = np.asarray(Y)
    i = U.PAIR_SNAP_IDX
    return np.stack([Y[:, i[p, 0]] + Y[:, i[p, 1]] - Y[:, i[p, 2]] for p in range(U.N_PAIRS)], axis=0)


def sinc(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.ones_like(x)
    big = np.abs(x) >= 1e-4
    xb = x[big]
    out[big] = np.sin(xb) / xb
    sm = ~big
    out[sm] = 1.0 - x[sm] ** 2 / 6.0
    return out


def _powder_sum(dm_p, K):
    """dm_p (m,3), K (32,) -> sum over walkers of sinc(K |dM|), (32,)."""
    nrm = np.sqrt((dm_p ** 2).sum(axis=1))
    return sinc(K[:, None] * nrm[None, :]).sum(axis=1)


@njit(parallel=True, cache=True)
def _dir_sums_nb(dm_p, K, dirs):
    """Lead amendment (throughput): parallel over (b, direction) cells; each cell sums walkers in index order,
    so the result does not depend on the thread count."""
    nk, nd, n = K.shape[0], dirs.shape[0], dm_p.shape[0]
    cs = np.zeros((nk, nd))
    sn = np.zeros((nk, nd))
    proj = np.empty((nd, n))
    for j in prange(nd):
        for w in range(n):
            proj[j, w] = dm_p[w, 0] * dirs[j, 0] + dm_p[w, 1] * dirs[j, 1] + dm_p[w, 2] * dirs[j, 2]
    for c in prange(nk * nd):
        k = c // nd
        j = c % nd
        a = 0.0
        b = 0.0
        for w in range(n):
            ph = K[k] * proj[j, w]
            a += np.cos(ph)
            b += np.sin(ph)
        cs[k, j] = a
        sn[k, j] = b
    return cs, sn


def _dir_sums(dm_p, K, dirs=U.DIRS):
    """-> (cos_sum, sin_sum), each (32, 64)."""
    return _dir_sums_nb(np.ascontiguousarray(dm_p, dtype=np.float64), np.ascontiguousarray(K, dtype=np.float64),
                        np.ascontiguousarray(dirs, dtype=np.float64))


def _dir_sums_numpy(dm_p, K, dirs=U.DIRS):
    """Reference implementation (Role 2 original); used by the tests."""
    cs = np.zeros((K.size, dirs.shape[0]))
    sn = np.zeros_like(cs)
    for a in range(0, dm_p.shape[0], _WCHUNK):
        proj = dm_p[a:a + _WCHUNK] @ dirs.T                   # (c, 64)
        phi = K[None, :, None] * proj[:, None, :]              # (c, 32, 64)
        cs += np.cos(phi).sum(axis=0)
        sn += np.sin(phi).sum(axis=0)
    return cs, sn


def reduce(Y, mask=None, want_dirs=True):
    """Reduce per-walker Y to the ensemble signals (mean over the walkers selected by mask)."""
    Y = np.asarray(Y)
    if mask is not None:
        Y = Y[np.asarray(mask, dtype=bool)]
    n = Y.shape[0]
    dM = dM_from_Y(Y)
    out = {"n": n,
           "S_powder": np.zeros((U.N_PAIRS, U.N_B)),
           "M2": np.zeros((U.N_PAIRS, 3, 3))}
    if want_dirs:
        out["S_dir_cos"] = np.zeros((U.N_PAIRS, U.N_B, U.N_DIR_SET))
        out["S_dir_sin"] = np.zeros((U.N_PAIRS, U.N_B, U.N_DIR_SET))
    if n == 0:
        return out
    for p in range(U.N_PAIRS):
        out["S_powder"][p] = _powder_sum(dM[p], U.K_TABLE[p]) / n
        out["M2"][p] = dM[p].T @ dM[p] / n
        if want_dirs:
            cs, sn = _dir_sums(dM[p], U.K_TABLE[p])
            out["S_dir_cos"][p] = cs / n
            out["S_dir_sin"][p] = sn / n
    return out


def pair_stats(Y_A, Y_B, tau_step, ts_ms, want_dirs=True):
    """Locality-pair statistics A vs B for walkers simulated with identical RNG streams."""
    Y_A = np.asarray(Y_A)
    Y_B = np.asarray(Y_B)
    tau = np.asarray(tau_step)
    n = Y_A.shape[0]
    dA = dM_from_Y(Y_A)
    dB = dM_from_Y(Y_B)
    enc = np.zeros(U.N_PAIRS, np.int64)
    div = np.zeros(U.N_PAIRS, np.int64)
    dS = np.zeros((U.N_PAIRS, U.N_B))
    adS = np.zeros((U.N_PAIRS, U.N_B))
    dc = np.zeros((U.N_PAIRS, U.N_B, U.N_DIR_SET))
    ds = np.zeros_like(dc)
    adr = np.zeros_like(dc)
    for p in range(U.N_PAIRS):
        d, Dl = U.TIMING_PAIRS[p]
        enc[p] = int(((tau >= 0) & (tau * ts_ms <= d + Dl)).sum())
        diff = np.any(dA[p] != dB[p], axis=1)
        div[p] = int(diff.sum())
        idx = np.flatnonzero(diff)           # non-diverged walkers contribute exactly 0
        if idx.size == 0:
            continue
        K = U.K_TABLE[p]
        a, b = dA[p][idx], dB[p][idx]
        sa = sinc(K[:, None] * np.sqrt((a ** 2).sum(1))[None, :])
        sb = sinc(K[:, None] * np.sqrt((b ** 2).sum(1))[None, :])
        dS[p] = (sa - sb).sum(1) / n
        adS[p] = np.abs(sa - sb).sum(1) / n
        if want_dirs:
            for c0 in range(0, idx.size, _WCHUNK):
                pa = a[c0:c0 + _WCHUNK] @ U.DIRS.T
                pb = b[c0:c0 + _WCHUNK] @ U.DIRS.T
                pha = K[None, :, None] * pa[:, None, :]
                phb = K[None, :, None] * pb[:, None, :]
                ca, sa_ = np.cos(pha), np.sin(pha)
                cb, sb_ = np.cos(phb), np.sin(phb)
                dc[p] += (ca - cb).sum(0)
                ds[p] += (sa_ - sb_).sum(0)
                adr[p] += np.sqrt((ca - cb) ** 2 + (sa_ - sb_) ** 2).sum(0)
            dc[p] /= n
            ds[p] /= n
            adr[p] /= n
    identity_violations = int(((tau < 0) & np.any((Y_A != Y_B).reshape(n, -1), axis=1)).sum())
    hist = np.zeros(58, np.int64)
    t_ms = tau * ts_ms
    ok = tau >= 0
    bins = np.minimum(np.floor(t_ms[ok]).astype(np.int64), 56)
    hist[:57] = np.bincount(bins, minlength=57)[:57]
    hist[57] = int((~ok).sum())
    return {"enc_count": enc, "diverged": div, "identity_violations": identity_violations,
            "dS_powder": dS, "absdS_powder": adS, "dS_dir_cos": dc, "dS_dir_sin": ds, "absdS_dir": adr,
            "tau_hist": hist}
