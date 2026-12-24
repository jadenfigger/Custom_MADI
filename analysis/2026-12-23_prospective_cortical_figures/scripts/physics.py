"""Forward signal models for the prospective (synthetic) figures. No fitting to real data anywhere in this file.

Units: b in ms/um^2 (2.5 = 2500 s/mm^2), D in um^2/ms, times in ms, lengths in um (cells) or mm (cortical ribbon).
All signals are direction-averaged and normalised to an unweighted reference: E = S(b, t) / S(0, t).
"""
import numpy as np
from scipy.special import spherical_jn
from scipy.optimize import brentq

B = 2.5                      # ms/um^2, the C2 shell used throughout
DELTA_PULSE = 5.0            # ms, delta on Connectome 2.0 (ds008771)
T3 = np.array([12., 27., 45.])

# --------------------------------------------------------------------------------------------- phenomenological response
def f_exp(t, tau, t0=12.):
    """Common response f(t): single relaxation to a plateau, scaled so f(12 ms) = 1. tau is NOT an exchange time."""
    return np.exp(-(np.asarray(t, float) - t0) / tau)

def increments(E):
    """(u, v) = (E1 - E2, E2 - E3) for signals at three diffusion times (last axis)."""
    E = np.asarray(E); return E[..., 0] - E[..., 1], E[..., 1] - E[..., 2]

def det(ur, vr, us, vs):
    return ur * vs - vr * us

def angle_deg(u, v):
    return np.degrees(np.arctan2(v, u))

# ------------------------------------------------------------------------------- two exchanging pools with finite pulses
def exchange_signal(Delta, b=B, delta=DELTA_PULSE, tex=13., fn=.4, Dn=2.0, De=1.0, n_mu=24, dt=.05):
    """Direction-averaged signal of sticks (Dn along, 0 across) exchanging with an isotropic Gaussian pool (De).
    The coupled Bloch-Torrey rate equations are stepped through the actual rectangular-pulse q(t)^2, so finite
    pulses are included (the 'SMEX' form of the Kaerger model). tex = 1/(k_n + k_e)."""
    x, w = np.polynomial.legendre.leggauss(n_mu); mu = (x + 1) / 2; w = w / 2
    kn, ke = (1 - fn) / tex, fn / tex                     # detailed balance: fn*kn = fe*ke
    out = []
    for D_ in np.atleast_1d(Delta):
        T = D_ + delta; n = int(round(T / dt)); tm = (np.arange(n) + .5) * T / n; h = T / n
        g = np.minimum(np.minimum(tm, delta), np.maximum(T - tm, 0)) / delta          # q(t)/q_max, 0..1
        q2 = (g ** 2); q2 *= b / (q2.sum() * h)
        M = np.zeros((n_mu, 2)); M[:, 0], M[:, 1] = fn, 1 - fn
        for q in q2:                                      # exact 2x2 matrix exponential per step
            a11 = -kn - q * Dn * mu ** 2; a22 = np.full(n_mu, -ke - q * De); s = (a11 + a22) / 2
            r = np.sqrt(((a11 - a22) / 2) ** 2 + kn * ke); c, sh = np.cosh(r * h), np.sinh(r * h) / r; e = np.exp(s * h)
            m0 = e * ((c + sh * (a11 - s)) * M[:, 0] + sh * ke * M[:, 1]); m1 = e * (sh * kn * M[:, 0] + (c + sh * (a22 - s)) * M[:, 1])
            M[:, 0], M[:, 1] = m0, m1
        out.append((M.sum(1) * w).sum())
    return np.array(out)

# --------------------------------------------------------------------------------- impermeable sphere, Gaussian phase
def _roots(n=20):
    g = lambda x: spherical_jn(1, x) - x * spherical_jn(2, x)     # d/dx [x j1... ] => reflecting-sphere condition
    xs = np.linspace(.5, 70, 14000); y = g(xs); i = np.flatnonzero(np.sign(y[:-1]) != np.sign(y[1:]))
    return np.array([brentq(g, xs[k], xs[k + 1]) for k in i[:n]])
_A = _roots()

def sphere_signal(Delta, R=6., D=2.5, b=B, delta=DELTA_PULSE):
    """Murday-Cotts restricted sphere at FIXED b. Because the gradient is lowered as Delta grows, the signal RISES."""
    D_ = np.atleast_1d(np.asarray(Delta, float)); am = _A[:, None] / R
    g2 = b / (delta ** 2 * (D_ - delta / 3))              # (gamma G)^2
    e = lambda t: np.exp(-am ** 2 * D * t)
    s = 2 * delta / (am ** 2 * D) - (2 + e(D_ - delta) - 2 * e(delta) - 2 * e(D_) + e(D_ + delta)) / (am ** 2 * D) ** 2
    return np.exp(-2 * g2 * (s / (am ** 2 * (am ** 2 * R ** 2 - 2))).sum(0))

# ------------------------------------------------------------------------------------------------ pulsed-gradient limits
GAMMA = 267.522e6            # rad/s/T
def G_needed(b_smm2, Delta_ms, delta_ms):
    """Ideal rectangular pulses, no ramps: G in mT/m for b = (gamma G delta)^2 (Delta - delta/3)."""
    D_, d = np.asarray(Delta_ms) * 1e-3, np.asarray(delta_ms) * 1e-3
    return np.sqrt(b_smm2 * 1e6 / (D_ - d / 3)) / (GAMMA * d) * 1e3

def min_Delta(b_smm2, G_mTm, gap_ms):
    """Shortest pulse separation reaching b when delta is stretched as far as Delta - gap allows."""
    f = lambda D_: G_needed(b_smm2, D_, D_ - gap_ms) - G_mTm
    return brentq(f, gap_ms + .2, 400.)
