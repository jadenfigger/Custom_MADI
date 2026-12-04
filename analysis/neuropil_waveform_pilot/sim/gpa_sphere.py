"""Gaussian-phase approximation (GPA) for restricted diffusion in an impermeable sphere, arbitrary 3-D waveform.

Per Cartesian axis the displacement autocorrelation inside a sphere of radius R is
    <x(t) x(t')> = const + R^2 sum_n B_n exp(-mu_n^2 D |t-t'| / R^2),   B_n = 2 / (mu_n^2 (mu_n^2 - 2)),
with mu_n the positive roots of j1'(mu) = 0 (2.0816, 5.9404, 9.2058, ...). For a zero-moment effective gradient
g(t) the constant drops out and
    ln E = -(gamma^2 / 2) R^2 sum_n B_n sum_axes  int int g_k(t) g_k(t') exp(-a_n |t - t'|) dt dt',  a_n = mu_n^2 D / R^2.
Narrowing limit (a_n -> inf): ln E = -(8/175) gamma^2 R^4/D int |g|^2 dt (Neuman 1974), used as a self-check.
The double integral is exact for piecewise-constant (cell-average) waveforms.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import toeplitz
from scipy.optimize import brentq
from scipy.special import spherical_jn

GAMMA = 2.6752218744e8


def sphere_roots(n: int = 60) -> np.ndarray:
    f = lambda x: spherical_jn(1, x, derivative=True)
    xs = np.linspace(0.5, math.pi * (n + 2), 40 * (n + 2))
    v = f(xs)
    roots = [brentq(f, xs[i], xs[i + 1]) for i in range(len(xs) - 1) if v[i] * v[i + 1] < 0]
    return np.array(roots[:n])


MU = sphere_roots(60)
B = 2.0 / (MU ** 2 * (MU ** 2 - 2.0))


def _kernel_lags(a: float, h: float, n: int) -> np.ndarray:
    """K(L) = int_cell_i int_cell_j exp(-a|t-t'|) for |i-j| = L (seconds)."""
    e = math.exp(-a * h)
    k = np.empty(n)
    k[0] = 2.0 * (h / a - (1.0 - e) / a ** 2)
    if n > 1:
        k[1:] = ((1.0 - e) ** 2 / a ** 2) * np.exp(-a * h * np.arange(0, n - 1))
    return k


def ln_E(g: np.ndarray, h_ms: float, R_um: float, D_um2_ms: float, n_modes: int = 60) -> float:
    """g: (n_cells, 3) effective gradient [T/m] (cell averages); returns ln E for the impermeable sphere."""
    g = np.asarray(g, float)
    nz = np.nonzero(np.any(g != 0, axis=1))[0]
    if nz.size == 0:
        return 0.0
    g = g[nz[0]:nz[-1] + 1]
    h = h_ms * 1e-3
    R = R_um * 1e-6
    D = D_um2_ms * 1e-9
    tot = 0.0
    for mu, bn in zip(MU[:n_modes], B[:n_modes]):
        a = mu * mu * D / (R * R)
        T = toeplitz(_kernel_lags(a, h, g.shape[0]))
        tot += bn * float(np.einsum("ik,ij,jk->", g, T, g))
    return -0.5 * GAMMA ** 2 * R * R * tot


def ln_E_narrowing(g: np.ndarray, h_ms: float, R_um: float, D_um2_ms: float) -> float:
    R = R_um * 1e-6
    D = D_um2_ms * 1e-9
    return -(8.0 / 175.0) * GAMMA ** 2 * R ** 4 / D * float(np.sum(np.asarray(g, float) ** 2) * h_ms * 1e-3)
