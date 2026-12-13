"""Independent generator: conservative reflecting finite-volume heat solver.

Shares no numerical kernel with physics.py (no cosine series, no projections).
Filter weights are computed here from the segment angles directly.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh_tridiagonal


def _segment_weights(L, D, breaks, angles_deg, b, phi_deg):
    edges = np.concatenate([[0.0], np.asarray(breaks, float) * L, [L]])
    vals = np.exp(-b * D * np.cos(np.deg2rad(np.asarray(angles_deg, float)) - np.deg2rad(phi_deg)) ** 2)
    return edges, vals


def cell_averages(L, n_cells, edges, vals):
    """Exact cell averages of a piecewise-constant function."""
    x = np.linspace(0.0, L, n_cells + 1)
    out = np.zeros(n_cells)
    for a, b, v in zip(edges[:-1], edges[1:], vals):
        lo = np.clip(x[:-1], a, b)
        hi = np.clip(x[1:], a, b)
        out += v * (hi - lo)
    return out / np.diff(x)


def operator(n_cells, L, D):
    """Symmetric tridiagonal FV operator with zero-flux ends (pairwise antisymmetric fluxes)."""
    h = L / n_cells
    d = np.full(n_cells, -2.0)
    d[0] = d[-1] = -1.0
    e = np.ones(n_cells - 1)
    return d * D / h ** 2, e * D / h ** 2


def dense_operator(n_cells, L, D):
    d, e = operator(n_cells, L, D)
    return np.diag(d) + np.diag(e, 1) + np.diag(e, -1)


def fv_signal(L, D, breaks, angles_deg, filters, times, n_cells):
    d, e = operator(n_cells, L, D)
    w, V = eigh_tridiagonal(d, e)
    h = L / n_cells
    Fbar = []
    for f in filters:
        edges, vals = _segment_weights(L, D, breaks, angles_deg, f["b"], f["phi_deg"])
        Fbar.append(cell_averages(L, n_cells, edges, vals))
    Fbar = np.array(Fbar)  # (3, n)
    P = Fbar @ V  # (3, n) modal coordinates
    times = np.asarray(times, float)
    E = np.exp(np.outer(w, times))  # (n, T)
    M = (h / L) * np.einsum("in,jn,nt->ijt", P, P, E)
    return M, Fbar


def evolve(u0, L, D, times):
    n = u0.size
    d, e = operator(n, L, D)
    w, V = eigh_tridiagonal(d, e)
    coef = V.T @ u0
    return np.stack([V @ (np.exp(w * t) * coef) for t in times])
