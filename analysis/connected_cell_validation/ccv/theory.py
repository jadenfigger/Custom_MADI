"""Analytic references for the connected-cell validation (Role 1). scipy allowed here only.

Units: um, ms, um^2/ms. Rectangular PGSE: dM = Y(delta) + Y(Delta) - Y(Delta+delta) = int g(t) x(t) dt
with g = +1 on [0, delta], -1 on [Delta, Delta+delta] (int g = 0, so the start offset cancels).

Second moment through the autocorrelation (stationary process, uniform start in the pore)
    E[(n.dM)^2] = int int g(t) g(t') C(|t-t'|) dt dt',      C(tau) = E[x(0) x(tau)] = sum_m B_m exp(-lam_m tau)
with lam_m = D alpha_m^2 and, for the rectangular pulses, int int g g' exp(-lam|t-t'|) =
    Q(lam) = 2 [ 2 delta/lam - (2 - 2 e^{-lam delta} + e^{-lam(Delta-delta)} - 2 e^{-lam Delta}
                                + e^{-lam(Delta+delta)}) / lam^2 ]
(the m = 0 mode, the mean, drops because int g = 0 and E x = 0). Hence M2 = sum_m B_m Q(lam_m).

Identities that pin the prefactor (tested):
    sum_m B_m          = E[x^2]       (sphere R^2/5, disc r^2/4)
    sum_m B_m alpha_m^2 = 1           (C(0) - C(tau) = D|tau| at small tau  <=>  sum B_m lam_m = D)
Sphere (Neumann eigenfunctions j1(alpha r) cos(theta), j1'(alpha R) = 0, i.e. x J'_{3/2}(x) - J_{3/2}(x)/2 = 0):
    B_m = 2 / (alpha_m^2 (alpha_m^2 R^2 - 2));   Disc (J1(alpha rho) cos(phi), J1'(alpha r) = 0):
    B_m = 2 / (alpha_m^2 (alpha_m^2 r^2 - 1)).
References: Murday & Cotts, J Chem Phys 48:4938 (1968); Neuman, J Chem Phys 60:4508 (1974); Grebenkov,
Rev Mod Phys 79:1077 (2007).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy import optimize, special, stats


# ----------------------------------------------------------------------------------------------
def free_M2(D, delta, Delta):
    """E[(n.dM)^2] for free diffusion = 2 D delta^2 (Delta - delta/3)."""
    return 2.0 * D * delta ** 2 * (Delta - delta / 3.0)


def _Q(lam, delta, Delta):
    """int int g(t) g(t') exp(-lam |t-t'|) for the rectangular PGSE waveform (vectorised in lam)."""
    lam = np.asarray(lam, dtype=np.float64)
    T = Delta + delta
    out = np.empty_like(lam)
    small = lam * T < 1e-2
    # Taylor for tiny lam*T (int g = 0): Q = 2 lam delta^2 (Delta - delta/3) - lam^2 Delta^2 delta^2 + O((lam T)^3)
    out[small] = (lam[small] * 2.0 * delta ** 2 * (Delta - delta / 3.0)
                  - lam[small] ** 2 * Delta ** 2 * delta ** 2)
    ls = lam[~small]
    br = (2.0 * delta / ls
          - (2.0 - 2.0 * np.exp(-ls * delta) + np.exp(-ls * (Delta - delta)) - 2.0 * np.exp(-ls * Delta)
             + np.exp(-ls * (Delta + delta))) / ls ** 2)
    out[~small] = 2.0 * br
    return out


@lru_cache(maxsize=None)
def _roots_sphere(n_roots):
    """First n_roots positive roots x of j1'(x) = 0 (= x J'_{3/2} - J_{3/2}/2 = 0)."""
    f = lambda x: special.spherical_jn(1, x, derivative=True)
    return _bracket_roots(f, n_roots, x0=1.0)


@lru_cache(maxsize=None)
def _roots_disc(n_roots):
    """First n_roots positive roots of J1'(x) = 0."""
    f = lambda x: special.jvp(1, x)
    return _bracket_roots(f, n_roots, x0=1.0)


def _bracket_roots(f, n_roots, x0):
    step = 0.05
    xmax = x0 + (n_roots + 3) * math.pi + 5.0
    xs = np.arange(x0, xmax, step)
    fx = f(xs)
    idx = np.nonzero(fx[:-1] * fx[1:] < 0)[0]
    roots = [optimize.brentq(f, xs[i], xs[i + 1], xtol=1e-14, rtol=1e-14) for i in idx]
    if len(roots) < n_roots:
        raise RuntimeError("root bracketing found too few roots")
    return tuple(roots[:n_roots])


def sphere_B(R, n_roots=200):
    """(alpha_m (1/um), B_m (um^2)) for one Cartesian coordinate in a sphere of radius R."""
    x = np.array(_roots_sphere(int(n_roots)))
    return x / R, 2.0 * R ** 2 / (x ** 2 * (x ** 2 - 2.0))


def disc_B(r, n_roots=200):
    """(alpha_m, B_m) for one transverse Cartesian coordinate in a disc/infinite cylinder of radius r."""
    x = np.array(_roots_disc(int(n_roots)))
    return x / r, 2.0 * r ** 2 / (x ** 2 * (x ** 2 - 1.0))


def sphere_M2(R, D, delta, Delta, n_roots=200):
    """Exact E[(n.dM)^2] for diffusion in a reflecting sphere (any unit n), rectangular pulses."""
    alpha, B = sphere_B(R, n_roots)
    return float(np.sum(B * _Q(D * alpha ** 2, delta, Delta)))


def cylinder_M2_perp(r, D, delta, Delta, n_roots=200):
    """Exact E[(n.dM)^2] for n perpendicular to the axis of an infinite reflecting cylinder."""
    alpha, B = disc_B(r, n_roots)
    return float(np.sum(B * _Q(D * alpha ** 2, delta, Delta)))


def capsule_axial_M2_free(D, delta, Delta):
    """Along a long cylinder/capsule axis (length >> sqrt(2 D T)) diffusion is free: = free_M2."""
    return free_M2(D, delta, Delta)


def gaussian_phase_signal(K, M2):
    """Gaussian phase approximation exp(-K^2 M2 / 2) from the exact second moment."""
    return np.exp(-0.5 * np.asarray(K) ** 2 * np.asarray(M2))


def stick_powder(b_ms_um2, D):
    """Powder average of exp(-b D cos^2 t): sqrt(pi/(4 b D)) erf(sqrt(b D)); b in ms/um^2, D um^2/ms."""
    b = np.asarray(b_ms_um2, dtype=np.float64)
    z = b * D
    safe = np.where(z > 1e-12, z, 1.0)
    return np.where(z > 1e-12, np.sqrt(np.pi / (4.0 * safe)) * special.erf(np.sqrt(safe)), 1.0 - z / 3.0)


def free_powder(b_ms_um2, D):
    return np.exp(-np.asarray(b_ms_um2) * D)


# ---------------------------------------------------------------------------------------------- encounter
def first_passage_1d(x0, d, D, T):
    """P(1-D Brownian motion started at x0 reaches threshold d (> x0) within time T) = erfc(x/sqrt(4DT)),
    x = d - x0 = 2 * Phibar(x / sqrt(2DT)). Absorbing-threshold reflection principle."""
    x = np.abs(np.asarray(d, dtype=np.float64) - np.asarray(x0, dtype=np.float64))
    return special.erfc(x / np.sqrt(4.0 * D * T))


def window_encounter_prob(d_enc, window_len, D, T, wall=None, n_images=25, n_quad=64):
    """Probability of reaching a threshold within T, averaged over a uniform start in a window whose
    NEAR edge is d_enc from the threshold and which extends window_len away from it.

    wall: None (free line) or w >= 0 = distance of a reflecting wall behind the window's far edge
    (method of images; the wall unfolds the line into absorbing points at 0, 2L, 4L, ... with
    L = d_enc + window_len + w, summed over +-n_images images)."""
    a, b = float(d_enc), float(d_enc) + float(window_len)
    if wall is None:
        s = math.sqrt(4.0 * D * T)

        def prim(y):  # antiderivative of erfc(y/s)
            return y * special.erfc(y / s) - s / math.sqrt(math.pi) * math.exp(-(y / s) ** 2)

        return (prim(b) - prim(a)) / (b - a)
    L = b + float(wall)
    sig = math.sqrt(2.0 * D * T)
    xg, wg = np.polynomial.legendre.leggauss(n_quad)
    y0 = 0.5 * (b - a) * xg + 0.5 * (b + a)
    wq = 0.5 * wg
    k = np.arange(-n_images, n_images + 1)[None, :]
    y = y0[:, None]
    Phi = special.ndtr
    # survival of a walker in (0, 2L) with absorbing ends = sum of images (first-passage to 0 or 2L is
    # equivalent to reaching 0 with a reflecting wall at L)
    first = Phi((2 * L - y + 4 * L * k) / sig) - Phi((-y + 4 * L * k) / sig)
    second = Phi((2 * L + y + 4 * L * k) / sig) - Phi((y + 4 * L * k) / sig)
    surv = np.sum(first - second, axis=1)
    return float(np.sum(wq * (1.0 - surv)))


# ---------------------------------------------------------------------------------------------- permeability
def sphere_exit_integral(R, sigma):
    """I = (3/R^3) int_0^R rho^2 P_out(rho) d rho, P_out = P(|rho e + sigma N(0,I3)| > R)
    = ncx2.sf(R^2/sigma^2, df=3, nc=rho^2/sigma^2): the exit-attempt probability per step of a walker
    uniformly distributed in the sphere."""
    xg, wg = np.polynomial.legendre.leggauss(400)
    lo = max(0.0, R - 12.0 * sigma)      # P_out is < 1e-30 deeper than ~12 sigma: integrate the boundary layer
    rho = lo + 0.5 * (R - lo) * (xg + 1.0)
    P = stats.ncx2.sf(R ** 2 / sigma ** 2, 3, rho ** 2 / sigma ** 2)
    return float(3.0 / R ** 3 * np.sum(0.5 * (R - lo) * wg * rho ** 2 * P))


def p_exact(kappa, R, D, ts):
    """Per-attempt transmission p such that a uniformly filled sphere has realised outflux kappa*3/R
    (outflux rate = I p / ts = 3 kappa / R)."""
    sigma = math.sqrt(2.0 * D * ts)
    return kappa * (3.0 / R) * ts / sphere_exit_integral(R, sigma)


def p_eq5(kappa, R, D, ts):
    """MADI I Eq. 3/5 inverse: p = kappa / sqrt(D / (6 ts))  (R-independent). Shown for comparison."""
    return kappa / math.sqrt(D / (6.0 * ts))


def p_planar(kappa, D, ts):
    """Planar-wall limit of p_exact (R >> sigma): kappa sqrt(pi ts / D)."""
    return kappa * math.sqrt(math.pi * ts / D)


def sphere_msd_long(R):
    """Long-time 3-D MSD of a uniformly started walker in a sphere: 6 R^2 / 5 (per axis 2 R^2/5)."""
    return 6.0 * R ** 2 / 5.0


def sphere_msd_long_axis(R):
    return 2.0 * R ** 2 / 5.0
