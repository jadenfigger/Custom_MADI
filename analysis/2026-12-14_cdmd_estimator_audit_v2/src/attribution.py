"""Packing-band attribution (RDR §3 bins: width 0.02 primary, 0.01 and 0.04 sensitivity, each with half-bin offset).

Voxel posterior mean K = sum_B P_B sum_{g in B} pi_{g|B} mu_g, with P_B the band mass, pi_{g|B} the geometry
distribution inside the band and mu_g = E[k | g, y] the conditional rate. Between two states (0 = reference,
1 = intervened, or arm A1 vs A2) the counterfactual K(a, b, c) takes P from state a, pi from state b and mu from
state c. Coalition index = 4a + 2b + c, i.e. player bits P = 4 (between-band redistribution), pi = 2 (within-band
geometry redistribution), mu = 1 (conditional rate change). K(0,0,0) and K(1,1,1) reproduce the two fitted
posterior means exactly; Shapley values over the three players close the total change by construction, both
voxelwise and for the regional median f(S) = median_v K_v(S).
All band normalization is done in log space, so a band whose mass underflows in one state is still defined.
"""
from __future__ import annotations

import numpy as np
import torch

PLAYERS = ("between_band_P", "within_band_pi", "conditional_mu")
BITS = (4, 2, 1)
_W = {0: 1 / 3, 1: 1 / 6, 2: 1 / 3}


def schemes(cfg: dict) -> list[dict]:
    out = []
    for w in cfg["attribution"]["widths"]:
        for half in (False, True):
            off = w / 2 if half else 0.0
            out.append(dict(name=f"w{w:g}_{'half' if half else 'zero'}", width=w, offset=off,
                            primary=(w == cfg["attribution"]["primary_width"] and not half)))
    return out


def band_index(geom_vi: np.ndarray, width: float, offset: float, lo: float = 0.40):
    """Occupied-band index per geometry (0..nB-1) and each band's [low, high) edges."""
    start = lo - offset
    raw = np.floor((geom_vi - start) / width + 1e-9).astype(int)
    used = np.unique(raw)
    idx = np.searchsorted(used, raw)
    edges = np.c_[start + used * width, start + (used + 1) * width]
    return idx, edges


def _band_lse(t_logp: torch.Tensor, idx: np.ndarray, nB: int) -> torch.Tensor:
    out = torch.empty(t_logp.shape[0], nB, dtype=torch.float64)
    for b in range(nB):
        out[:, b] = torch.logsumexp(t_logp[:, torch.from_numpy(np.flatnonzero(idx == b))], 1)
    return out


def band_stats(logp_g, mu_g, geom_vi, idx):
    """Per voxel and band: log P_B, M_B = E[k | B], V_B = E[v_i | B]."""
    nB = int(idx.max()) + 1
    lp = torch.from_numpy(np.asarray(logp_g, float))
    lP = _band_lse(lp, idx, nB)
    t_idx = torch.from_numpy(idx)
    pi = torch.exp(lp - lP[:, t_idx])
    H = torch.zeros(len(idx), nB, dtype=torch.float64)
    H[torch.arange(len(idx)), t_idx] = 1.0
    M = (pi * torch.from_numpy(np.asarray(mu_g, float))) @ H
    V = (pi * torch.from_numpy(np.asarray(geom_vi, float))[None]) @ H
    return lP.numpy(), M.numpy(), V.numpy()


def counterfactuals(s0: tuple, s1: tuple, idx: np.ndarray) -> np.ndarray:
    """(n, 8) counterfactual K for coalition index 4a + 2b + c; s = (logp_g, mu_g)."""
    nB = int(idx.max()) + 1
    t_idx = torch.from_numpy(idx)
    H = torch.zeros(len(idx), nB, dtype=torch.float64)
    H[torch.arange(len(idx)), t_idx] = 1.0
    lp = [torch.from_numpy(np.asarray(s[0], float)) for s in (s0, s1)]
    mu = [torch.from_numpy(np.asarray(s[1], float)) for s in (s0, s1)]
    lP = [_band_lse(x, idx, nB) for x in lp]
    pi = [torch.exp(lp[i] - lP[i][:, t_idx]) for i in (0, 1)]
    P = [torch.exp(x) for x in lP]
    out = np.empty((lp[0].shape[0], 8))
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                out[:, 4 * a + 2 * b + c] = (P[a] * ((pi[b] * mu[c]) @ H)).sum(1).numpy()
    return out


def shapley(f: np.ndarray) -> np.ndarray:
    """Shapley values of the three players for a value function given on the 8 coalitions (last axis)."""
    f = np.asarray(f, float)
    phi = []
    for bit in BITS:
        v = 0.0
        for S in range(8):
            if S & bit:
                continue
            v = v + _W[bin(S).count("1")] * (f[..., S | bit] - f[..., S])
        phi.append(v)
    return np.stack(phi, -1)


def shapley_median(kcf: np.ndarray) -> dict:
    """Shapley split of the change in the regional median (median over voxels of each coalition's K)."""
    f = np.median(kcf, axis=0)
    phi = shapley(f)
    return dict(f=f, phi=phi, total=f[7] - f[0], closure=float(phi.sum() - (f[7] - f[0])))
