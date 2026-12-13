"""Tested model family and null controls (two-state equilibrium exchange)."""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm


def two_state_signal(f, k, ra, rb, times):
    """Analytic equilibrium two-state signal. State a: fraction f, outward rate (1-f)k, return rate fk."""
    ra, rb = np.asarray(ra, float), np.asarray(rb, float)
    times = np.asarray(times, float)
    pr = f * ra + (1 - f) * rb
    dr = ra - rb
    return np.outer(pr, pr)[:, :, None] + f * (1 - f) * np.outer(dr, dr)[:, :, None] * np.exp(-k * times)[None, None, :]


def two_state_expm(f, k, ra, rb, times):
    """Independent Markov propagator via matrix exponential of the generator."""
    Q = np.array([[-(1 - f) * k, (1 - f) * k], [f * k, -f * k]])  # rows: from state; cols: to state
    pi = np.array([f, 1 - f])
    R = np.vstack([ra, rb]).astype(float)  # (2 states, 3 filters)
    out = np.empty((3, 3, len(times)))
    for n, t in enumerate(times):
        P = expm(Q * t)
        # M_ij = sum_ab pi_a r_i(a) P_ab r_j(b)
        out[:, :, n] = R.T @ (pi[:, None] * P) @ R
    return out


def constant_signal(value, times):
    return np.full((3, 3, len(times)), float(value))


def perp_unit(ra, rb):
    d = np.asarray(ra, float) - np.asarray(rb, float)
    d /= np.linalg.norm(d)
    e1 = np.array([1.0, 0.0, 0.0])
    w = e1 - (e1 @ d) * d
    return w / np.linalg.norm(w)


def sensitivity_signal(cfg, alpha, times):
    n = cfg["nulls"]
    s = cfg["sensitivity"]
    base = two_state_signal(s["base_f"], s["base_k"], n["state_a_response"], n["state_b_response"], times)
    w = perp_unit(n["state_a_response"], n["state_b_response"])
    return base + alpha * np.outer(w, w)[:, :, None] * np.exp(-s["added_rate"] * np.asarray(times, float))[None, None, :]


def rank_one_model(C, A, k, times):
    return C[:, :, None] + A[:, :, None] * np.exp(-k * np.asarray(times, float))[None, None, :]
