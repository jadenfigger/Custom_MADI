"""Reference physics: impermeable folded tube, analytic Neumann cosine series.

Units: um, ms, um^2/ms, ms/um^2, 1/ms.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Verification hook for the injected domain bug (coefficient sign error). Never set in production.
_BUG_SIGN_ERROR = False


@dataclass(frozen=True)
class Tube:
    L: float
    D: float
    breaks: tuple  # fractions of L, increasing, e.g. (0.2, 0.7)
    angles_deg: tuple  # one per segment

    def edges(self) -> np.ndarray:
        return np.array([0.0] + [b * self.L for b in self.breaks] + [self.L])


def filter_values(tube: Tube, filters) -> np.ndarray:
    """F[i, m] = exp(-b_i D cos^2(theta_m - phi_i)) on segment m."""
    th = np.deg2rad(np.asarray(tube.angles_deg, float))
    out = np.empty((len(filters), len(th)))
    for i, f in enumerate(filters):
        phi = np.deg2rad(f["phi_deg"])
        out[i] = np.exp(-f["b"] * tube.D * np.cos(th - phi) ** 2)
    return out


def projections(tube: Tube, filters, n_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Analytic c[i, n] for n = 0..n_max under the uniform probability measure ds/L.

    Returns (c, norm2) where norm2[i] = L^-1 int F_i^2 ds (exact)."""
    Fv = filter_values(tube, filters)
    e = tube.edges()
    a, b = e[:-1], e[1:]
    L = tube.L
    n = np.arange(1, n_max + 1, dtype=float)
    # sqrt2/(n pi) [sin(n pi b/L) - sin(n pi a/L)] per segment
    seg = (np.sqrt(2.0) / (n[:, None] * np.pi)) * (np.sin(np.outer(n, np.pi * b / L)) - np.sin(np.outer(n, np.pi * a / L)))
    if _BUG_SIGN_ERROR:
        seg[1, 1] = -seg[1, 1]  # injected: wrong sign of segment-2 contribution to mode n=2
    c = np.empty((Fv.shape[0], n_max + 1))
    c[:, 0] = Fv @ ((b - a) / L)
    c[:, 1:] = Fv @ seg.T
    norm2 = (Fv ** 2) @ ((b - a) / L)
    return c, norm2


def rates(tube: Tube, n_max: int) -> np.ndarray:
    n = np.arange(0, n_max + 1, dtype=float)
    return tube.D * (n * np.pi / tube.L) ** 2


def tail_norms(c: np.ndarray, norm2: np.ndarray) -> np.ndarray:
    """R_i = sum_{n>N} c_in^2 via Parseval, floored for rounding."""
    R = norm2 - np.sum(c ** 2, axis=1)
    return np.maximum(R, 0.0) + 1e-15


def choose_n(tube: Tube, filters, t_min: float, tol: float, n_min: int = 64, n_max: int = 2_000_000) -> int:
    N = n_min
    while True:
        c, norm2 = projections(tube, filters, N)
        R = tail_norms(c, norm2)
        lam_next = tube.D * ((N + 1) * np.pi / tube.L) ** 2
        bound = np.exp(-lam_next * t_min) * np.sqrt(np.outer(R, R)).max()
        if bound < tol:
            return N
        if N >= n_max:
            raise RuntimeError(f"series did not converge to {tol} within {n_max} modes")
        N = min(2 * N, n_max)


def signal(tube: Tube, filters, times, tol: float = 1e-10, n_min: int = 64, N: int | None = None) -> dict:
    """M[i, j, t] from the cosine series with explicit tail bound at each delay."""
    times = np.asarray(times, float)
    tpos = times[times > 0]
    if N is None:
        N = choose_n(tube, filters, tpos.min() if tpos.size else 1.0, tol, n_min)
    c, norm2 = projections(tube, filters, N)
    lam = rates(tube, N)
    E = np.exp(-np.outer(lam, times))  # (N+1, T)
    M = np.einsum("in,jn,nt->ijt", c, c, E)
    R = tail_norms(c, norm2)
    lam_next = tube.D * ((N + 1) * np.pi / tube.L) ** 2
    bound = np.exp(-lam_next * times)[None, None, :] * np.sqrt(np.outer(R, R))[:, :, None]
    return {"M": M, "N": N, "tail_bound": bound, "c": c, "lam": lam, "norm2": norm2}


def plateau(tube: Tube, filters) -> np.ndarray:
    c, _ = projections(tube, filters, 1)
    return np.outer(c[:, 0], c[:, 0])


def t0_exact(tube: Tube, filters) -> np.ndarray:
    """L^-1 int F_i F_j ds by direct segment integration."""
    Fv = filter_values(tube, filters)
    e = tube.edges()
    w = np.diff(e) / tube.L
    return (Fv * w) @ Fv.T


def mode_terms(tube: Tube, filters, times, n_list=(1, 2, 3)) -> np.ndarray:
    c, _ = projections(tube, filters, max(n_list))
    lam = rates(tube, max(n_list))
    times = np.asarray(times, float)
    return np.stack([np.einsum("i,j,t->ijt", c[:, n], c[:, n], np.exp(-lam[n] * times)) for n in n_list])
