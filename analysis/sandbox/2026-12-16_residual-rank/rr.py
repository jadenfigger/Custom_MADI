"""E-RES sandbox helpers (Class 2 only). Direct numpy V0 on the ORIGINAL library + profiled residual costs.

Library: data/libraries/madi_cdmd_d8_D19-49.npz, `vectors` columns pair-major (pair 0 = 8/19 ms, pair 1 = 8/49 ms),
b-major within pair over b_values [0,1500,2300,2400,3450,4250,4750,6000,6750,9850] s/mm^2. Signals normalized (b0 col = 1).
Candidates: 0.40 <= v_i <= 0.99, not free water, mass q = stored `weights`, label k = `kios` (s^-1).
V0: K = sum_c q_c exp(-||y - S_c||^2 / (2 sigma_m^2)) k_c / sum(...), sigma_m = 0.010934 fixed.
No side effects on import.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
LIB = REPO / "data/libraries/madi_cdmd_d8_D19-49.npz"
SIGMA_M = 0.010934
BV = [0.0, 1500.0, 2300.0, 2400.0, 3450.0, 4250.0, 4750.0, 6000.0, 6750.0, 9850.0]
# (pair, b, n_dir, timing)
SHELLS = {
    "A1": [(0, 2400, 64), (0, 4750, 64), (0, 6000, 64)],
    "A2": [(1, 2300, 32), (1, 4250, 64), (1, 6750, 64)],
    "UN": [(0, 1500, 32), (0, 3450, 64), (1, 9850, 64)],
}
N_B0 = 50


def col(pair, b):
    return pair * 10 + BV.index(float(b))


class Bank:
    def __init__(self):
        z = np.load(LIB)
        ok = (z["vis"] >= 0.40) & (z["vis"] <= 0.99) & ~z["is_free_water"]
        k, r, V, vi, q, X = (z[a][ok] for a in ("kios", "rhos", "Vs", "vis", "weights", "vectors"))
        self.fw = z["vectors"][z["is_free_water"]][0]
        self.b0cols = (X[:, col(0, 0)], X[:, col(1, 0)])
        _g, gix = np.unique(np.c_[r, V], axis=0, return_inverse=True)
        gix = gix.ravel()
        order = np.lexsort((k, gix))
        self.k, self.rho, self.V, self.vi, self.q, self.X = (a[order] for a in (k, r, V, vi, q, X))
        self.G = int(gix.max()) + 1
        self.nk = len(self.k) // self.G
        assert self.G * self.nk == len(self.k)
        self.kgrid = self.k.reshape(self.G, self.nk)[0]
        assert np.allclose(self.k.reshape(self.G, self.nk), self.kgrid[None])
        self.gV = self.V.reshape(self.G, self.nk)[:, 0]
        self.grho = self.rho.reshape(self.G, self.nk)[:, 0]
        self.gvi = self.vi.reshape(self.G, self.nk)[:, 0]
        self.logq = np.log(self.q)
        self.cols = {a: [col(p, b) for p, b, _ in s] for a, s in SHELLS.items()}
        self.ndir = {a: np.array([n for *_, n in s], float) for a, s in SHELLS.items()}

    def S(self, arm):
        return self.X[:, self.cols[arm]]

    def node(self, g, kval):
        """candidate index of geometry g at rate kval"""
        j = int(np.flatnonzero(self.kgrid == kval)[0])
        return g * self.nk + j


def post_mean(y, Sc, logq, vals, sigma_m=SIGMA_M, chunk=1024):
    """Posterior means of vals (C, p) for rows y (N, m)."""
    S2 = (Sc ** 2).sum(1)
    out = np.empty((len(y), vals.shape[1]))
    for s in range(0, len(y), chunk):
        x = y[s:s + chunk]
        sse = (x ** 2).sum(1)[:, None] + S2[None] - 2 * x @ Sc.T
        lw = logq[None] - np.maximum(sse, 0) / (2 * sigma_m ** 2)
        lw -= lw.max(1, keepdims=True)
        w = np.exp(lw)
        w /= w.sum(1, keepdims=True)
        out[s:s + chunk] = w @ vals
    return out


def chi2_all(y, Sc, ndir, sig, sig_b, chunk=512):
    """Whitened loss of every candidate for rows y (N, m) within ONE timing block.
    C = diag(sig^2/ndir) + sig_b^2 * u u^T, u = observed y (observable reference). Sherman-Morrison."""
    dinv = ndir / sig ** 2
    out = np.empty((len(y), len(Sc)))
    for s in range(0, len(y), chunk):
        x = y[s:s + chunk]
        r = x[:, None, :] - Sc[None]                       # (n, C, m)
        a = (r ** 2 * dinv).sum(-1)
        u = x * sig_b
        ud = (r * (u * dinv)[:, None, :]).sum(-1)
        den = 1 + (u ** 2 * dinv).sum(-1)
        out[s:s + chunk] = a - ud ** 2 / den[:, None]
    return out


def chi2_rows(y, pred, ndir, sig, sig_b):
    """Row-wise whitened loss of y against its own prediction (same covariance as chi2_all)."""
    dinv = ndir / sig ** 2
    r = y - pred
    u = y * sig_b
    return (r ** 2 * dinv).sum(-1) - (r * u * dinv).sum(-1) ** 2 / (1 + (u ** 2 * dinv).sum(-1))


def chi2_sigma_m(y, Sc, chunk=1024):
    S2 = (Sc ** 2).sum(1)
    out = np.empty((len(y), len(Sc)))
    for s in range(0, len(y), chunk):
        x = y[s:s + chunk]
        out[s:s + chunk] = np.maximum((x ** 2).sum(1)[:, None] + S2[None] - 2 * x @ Sc.T, 0) / SIGMA_M ** 2
    return out


def profile(chi, G, nk):
    """L(k): min over geometry at each grid rate. chi (N, G*nk) -> (N, nk)"""
    return chi.reshape(len(chi), G, nk).min(1)


def gap_costs(L1, L2, gap, ktie=0.0):
    """D_equal and opposite-or-tied cost for each pair. L1, L2 (N, nk) on a SORTED rate grid."""
    B = L1.min(1) + L2.min(1)
    D_eq = (L1 + L2).min(1) - B
    # k2 <= k1: for each k1 index i, min_{j<=i} L2[j]  (cumulative min)
    c2lo = np.minimum.accumulate(L2, axis=1)
    c2hi = np.minimum.accumulate(L2[:, ::-1], axis=1)[:, ::-1]
    opp_pos = (L1 + c2lo).min(1) - B   # reported positive gap -> rival k2 <= k1
    opp_neg = (L1 + c2hi).min(1) - B   # reported negative gap -> rival k2 >= k1
    D_opp = np.where(gap > ktie, opp_pos, np.where(gap < -ktie, opp_neg, np.nan))
    return D_eq, D_opp, B


def noisy(S_true_by_arm, sig, rng, R=1):
    """S_true_by_arm: dict arm->(N, 3). Returns dict arm->(N*R, 3), independent shell noise per direction-average,
    one shared baseline error per timing block (19 ms: A1 + UN[:2]; 49 ms: A2 + UN[2]) per specimen."""
    N = len(next(iter(S_true_by_arm.values())))
    eps19 = rng.normal(size=(N, R, 1)) * sig / np.sqrt(N_B0)
    eps49 = rng.normal(size=(N, R, 1)) * sig / np.sqrt(N_B0)
    out = {}
    for arm, S in S_true_by_arm.items():
        nd = np.array([n for *_, n in SHELLS[arm]], float)
        e = rng.normal(size=(N, R, 3)) * sig / np.sqrt(nd)
        eps = eps19 if arm == "A1" else eps49 if arm == "A2" else np.concatenate([eps19, eps19, eps49], -1)
        out[arm] = ((S[:, None, :] + e) / (1 + eps)).reshape(N * R, 3)
    return out
