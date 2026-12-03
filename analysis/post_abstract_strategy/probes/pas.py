"""Shared helpers for the post-abstract probes (12 Nov 2026).  Read-only on the repository's data and libraries.

Lib: an all-b protocol library (optionally 2x rho/V refined) with per-pair PCHIP interpolation of log S along b, so that
  (i) any acquired b can be evaluated, and (ii) a library for intrinsic diffusivity D0' = alpha * 3.0 is obtained from the
  scaling law  S(b, V, rho, k; alpha D0) = S_lib(alpha b, V alpha^-3/2, rho alpha^3/2, k; D0)  (same delta, Delta):
  evaluate at alpha*b and relabel V_true = V_lib alpha^1.5, rho_true = rho_lib alpha^-1.5 (v_i, k_io unchanged).
Likelihood helpers: fixed amplitude, or amplitude a marginalised analytically over a flat prior [lo, hi].
"""
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr

REPO = Path(__file__).resolve().parents[3]
WORK = REPO / "analysis/post_abstract_strategy/work"
SIGMA_M = 0.010934
D0 = 3.0


class Lib:
    def __init__(self, path, vi_min=0.40, vi_max=0.99):
        z = np.load(path)
        ok = (~z["is_free_water"]) & (z["vis"] >= vi_min) & (z["vis"] <= vi_max)
        self.kio = z["kios"][ok].astype(float)
        self.rho = z["rhos"][ok] / 1e6          # 1e6 cells/uL
        self.V = z["Vs"][ok].astype(float)      # pL
        self.vi = z["vis"][ok].astype(float)
        self.q = z["weights"][ok].astype(float)
        self.q = self.q / self.q.sum()
        self.bg = z["b_values"].astype(float); self.nb = int(z["n_b"])
        self.pD = z["pair_Deltas"].astype(float); self.pd = z["pair_deltas"].astype(float)
        logS = np.log(np.clip(z["vectors"][ok], 1e-12, None)).reshape(ok.sum(), len(self.pD), self.nb)
        self.itp = [PchipInterpolator(self.bg, logS[:, p, :], axis=1) for p in range(len(self.pD))]
        self.N = int(ok.sum())

    def signals(self, shells, alpha=1.0):
        """(N, k) signals for shells [(Delta, b), ...] of a D0' = alpha*D0 library (labels: see module docstring)."""
        cols = []
        for D, b in shells:
            p = int(np.argmin(np.abs(self.pD - D)))
            assert abs(self.pD[p] - D) < 0.6, (D, self.pD)
            assert alpha * b <= self.bg[-1] + 1e-6, (alpha, b)
            cols.append(np.exp(self.itp[p](alpha * b)))
        return np.stack(cols, 1)

    def true_params(self, alpha=1.0):
        return dict(kio=self.kio, rho=self.rho * alpha ** -1.5, V=self.V * alpha ** 1.5, vi=self.vi)

    def node(self, rho, V):
        d = np.log(self.rho / rho) ** 2 + np.log(self.V / V) ** 2
        return np.flatnonzero(np.isclose(d, d.min()))


def loglik(m, L, sig, amp=None):
    """Log-likelihood matrix (n_vox, N).  amp=None: a = 1.  amp=(lo, hi): amplitude marginalised over a flat prior."""
    X = m / sig; Y = L / sig
    XX = (X ** 2).sum(1)[:, None]; YY = (Y ** 2).sum(1)[None, :]; XY = X @ Y.T
    if amp is None:
        return -0.5 * (XX - 2 * XY + YY)
    lo, hi = amp
    ah = XY / YY; s = np.sqrt(YY)
    mass = np.clip(ndtr((hi - ah) * s) - ndtr((lo - ah) * s), 1e-300, None)
    return -0.5 * (XX - XY * XY / YY) + 0.5 * np.log(2 * np.pi / YY) + np.log(mass) - np.log(hi - lo)


def profile_chi2(m, L, sig, amp=None):
    """Best chi2, entry index and amplitude per voxel.  amp=(lo, hi) profiles a clipped amplitude."""
    X = m / sig; Y = L / sig
    XX = (X ** 2).sum(1)[:, None]; YY = (Y ** 2).sum(1)[None, :]; XY = X @ Y.T
    a = np.ones_like(XY) if amp is None else np.clip(XY / YY, amp[0], amp[1])
    chi = np.clip(XX - 2 * a * XY + a * a * YY, 0, None)
    i = chi.argmin(1); r = np.arange(len(m))
    return chi[r, i], i, a[r, i]


def posterior_moments(m, lib, shells, sig, alphas=(1.0,), amp=None, chunk=150):
    """Posterior mean/SD of true-parameter functionals, marginalising entries (prior q), amplitude (optional) and alpha (flat grid).
    Returns dict of arrays (n_vox,): mean and sd for rho, V, kio, ln(rho/V), ln(vi), alpha; plus n_eff at the best alpha."""
    names = ["rho", "V", "kio", "lnrv", "lnvi", "alpha"]
    n = len(m)
    logZ = np.full((len(alphas), n), -np.inf)
    M1 = np.zeros((len(alphas), len(names), n)); M2 = np.zeros_like(M1)
    for ia, al in enumerate(alphas):
        L = lib.signals(shells, al); P = lib.true_params(al)
        f = [P["rho"], P["V"], P["kio"], np.log(P["rho"] / P["V"]), np.log(P["vi"]), np.full(lib.N, al)]
        F = np.stack(f); F2 = F * F
        for c0 in range(0, n, chunk):
            ll = loglik(m[c0:c0 + chunk], L, sig, amp)
            mx = ll.max(1, keepdims=True)
            w = lib.q[None, :] * np.exp(ll - mx)
            Z = w.sum(1)
            logZ[ia, c0:c0 + chunk] = mx[:, 0] + np.log(Z)
            M1[ia, :, c0:c0 + chunk] = (w @ F.T).T / Z
            M2[ia, :, c0:c0 + chunk] = (w @ F2.T).T / Z
    pa = np.exp(logZ - logZ.max(0, keepdims=True)); pa /= pa.sum(0, keepdims=True)
    mean = (pa[:, None, :] * M1).sum(0); sq = (pa[:, None, :] * M2).sum(0)
    sd = np.sqrt(np.clip(sq - mean ** 2, 0, None))
    out = {}
    for j, nm in enumerate(names):
        out[nm + "_mean"] = mean[j]; out[nm + "_sd"] = sd[j]
    out["rho_cv"] = out["rho_sd"] / out["rho_mean"]; out["V_cv"] = out["V_sd"] / out["V_mean"]
    out["kio_cv"] = out["kio_sd"] / np.maximum(out["kio_mean"], 1e-9)
    return out
