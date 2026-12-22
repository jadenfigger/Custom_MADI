"""E-COH sandbox helpers: V0 posterior-mean rule on the ORIGINAL CDMD library, synthetic cohorts.

V0: candidates = cellular entries with 0.40 <= v_i = 1e-6*rho*V <= 0.99, no free water, no trust floor;
prior = stored quadrature mass q; Gaussian likelihood with fixed sigma_m = 0.010934 on the arm's three
normalized shell means (fixed S0, no b0 column); K = posterior mean of the realized k_io label (s^-1).
Arm columns follow the audit's controls.ARM_TRIPLES (read-only reference).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LIB = REPO / "data/libraries/madi_cdmd_d8_D19-49.npz"
LIB2X = REPO / "data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz"
SIGMA_M = 0.010934
VI_MIN, VI_MAX = 0.40, 0.99
ARMS = {"A1": (19.0, [2400.0, 4750.0, 6000.0], np.array([64, 64, 64.0])),
        "A2": (49.0, [2300.0, 4250.0, 6750.0], np.array([32, 64, 64.0]))}
N_B0 = 50  # baseline averaged volumes (shared across arms)


class Arm:
    def __init__(self, name, lib=LIB):
        D, bs, ndir = ARMS[name]
        z = np.load(lib, allow_pickle=False)
        self.name, self.ndir = name, ndir
        b = z["b_values"]; nb = int(z["n_b"]); pD = z["pair_Deltas"]
        p = int(np.flatnonzero(pD == D)[0])
        self.cols = [p * nb + int(np.flatnonzero(b == bb)[0]) for bb in bs]
        ok = (z["vis"] >= VI_MIN) & (z["vis"] <= VI_MAX) & ~z["is_free_water"]
        self.idx = np.flatnonzero(ok)
        self.L = z["vectors"][self.idx][:, self.cols].astype(float)
        self.k = z["kios"][self.idx].astype(float)
        self.rho = z["rhos"][self.idx].astype(float)
        self.V = z["Vs"][self.idx].astype(float)
        self.vi = z["vis"][self.idx].astype(float)
        self.q = z["weights"][self.idx].astype(float)
        self.logq = np.log(self.q)
        self.L2 = (self.L ** 2).sum(1)
        self.b0col = p * nb + int(np.flatnonzero(b == 0.0)[0])
        self.b0vals = z["vectors"][self.idx][:, self.b0col]
        # geometry index (rho, V realized pair)
        _, self.gix = np.unique(np.c_[self.rho, self.V], axis=0, return_inverse=True)
        self.gix = self.gix.ravel()
        self.G = self.gix.max() + 1

    def fit(self, m, chunk=4096, return_w=False):
        out = np.empty(len(m))
        s2 = 2 * SIGMA_M ** 2
        for s in range(0, len(m), chunk):
            x = m[s:s + chunk]
            sse = (x ** 2).sum(1)[:, None] + self.L2[None] - 2 * x @ self.L.T
            lw = self.logq[None] - np.maximum(sse, 0) / s2
            lw -= lw.max(1, keepdims=True)
            w = np.exp(lw)
            out[s:s + chunk] = (w @ self.k) / w.sum(1)
        return out

    def fit_direct(self, m):
        """Slow reference: explicit residual sum and weighted summation."""
        out = []
        for x in m:
            r = ((x[None] - self.L) ** 2).sum(1)
            w = self.q * np.exp(-(r - r.min()) / (2 * SIGMA_M ** 2))
            out.append((w * self.k).sum() / w.sum())
        return np.array(out)

    def fit_conditional(self, m, gidx):
        """Posterior mean of k given each voxel's true geometry (q renormalized over that geometry's rates)."""
        out = np.empty(len(m)); width = np.empty(len(m))
        s2 = 2 * SIGMA_M ** 2
        for g in np.unique(gidx):
            sel = np.flatnonzero(gidx == g); c = np.flatnonzero(self.gix == g)
            x = m[sel]; L = self.L[c]
            sse = (x ** 2).sum(1)[:, None] + (L ** 2).sum(1)[None] - 2 * x @ L.T
            lw = self.logq[c][None] - np.maximum(sse, 0) / s2
            lw -= lw.max(1, keepdims=True); w = np.exp(lw); w /= w.sum(1, keepdims=True)
            mu = w @ self.k[c]
            out[sel] = mu
            width[sel] = np.sqrt(np.maximum(w @ self.k[c] ** 2 - mu ** 2, 0))
        return out, width


def spearman(a, b):
    from scipy.stats import spearmanr
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def pair_counts(a, b, tol_a=0.0, tol_b=0.0):
    """Concordant / discordant / tied pairs between two rankings (tie if |gap| <= tol)."""
    i, j = np.triu_indices(len(a), 1)
    da, db = a[i] - a[j], b[i] - b[j]
    tie = (np.abs(da) <= tol_a) | (np.abs(db) <= tol_b)
    s = np.sign(da) * np.sign(db)
    return dict(n=len(i), conc=int(((s > 0) & ~tie).sum()), disc=int(((s < 0) & ~tie).sum()), tie=int(tie.sum()))


def dump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
