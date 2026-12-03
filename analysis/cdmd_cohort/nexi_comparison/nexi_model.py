"""NEXI / SMEX forward model: two-compartment Kärger exchange, powder-averaged, exact PGSE gradient waveform.

Model (Jelescu 2022 NEXI; Olesen 2022 SMEX; Uhl 2024 "NEXI wide pulses", same equations as graymatter_swissknife
smex_signal, re-implemented independently here):
  - neurites: sticks, axial diffusivity Di, zero radial diffusivity, signal fraction f
  - extra-neurite space: isotropic, diffusivity De, fraction 1 - f
  - exchange: r_ie = (1-f)/t_ex (neurite -> extra), r_ei = f/t_ex, so 1/t_ex = r_ie + r_ei (detailed balance)
  - for a stick at cos(angle) = xi to the gradient:  dm/dt = (R - q(t)^2 D(xi)) m,  m(0) = [f, 1-f],
    D = diag(Di xi^2, De),  R = [[-r_ie, r_ei], [r_ie, -r_ei]];  S = 1^T m(Delta + delta)
  - PGSE: q(t) = q t/delta (0..delta), q (delta..Delta), q (Delta+delta-t)/delta (Delta..Delta+delta),
    q^2 = b / (Delta - delta/3)
  - powder average: Gauss-Legendre on xi in [0, 1]

Units: b in ms/um^2, times in ms, diffusivities in um^2/ms.  The pulse segments are integrated with the 4th-order
Magnus integrator (2 Gauss points per step, closed-form 2x2 matrix exponential); the constant-q segment is exact.
Narrow-pulse NEXI (closed form, t = Delta - delta/3) and a scipy solve_ivp reference are included for validation.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

N_XI = 20
N_RAMP = 6

# bounds (Uhl 2024 / graymatter_swissknife classic_limits): t_ex [ms], Di, De [um^2/ms], f
LO = np.array([1.0, 0.1, 0.1, 0.1])
HI = np.array([150.0, 3.5, 3.5, 0.9])
PARAM_NAMES = ["tex", "Di", "De", "f"]


def legendre01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


XI, WXI = legendre01(N_XI)


@njit(cache=True, inline="always")
def _expm2(a, b, c, d):
    """exp([[a, b], [c, d]]) for a real 2x2 matrix (closed form, handles complex eigenvalues)."""
    m = 0.5 * (a + d)
    h = 0.5 * (a - d)
    disc = h * h + b * c
    em = np.exp(m)
    if disc > 1e-14:
        s = np.sqrt(disc)
        ch = np.cosh(s)
        sh = np.sinh(s) / s
    elif disc < -1e-14:
        s = np.sqrt(-disc)
        ch = np.cos(s)
        sh = np.sin(s) / s
    else:
        ch = 1.0 + 0.5 * disc
        sh = 1.0 + disc / 6.0
    return (em * (ch + sh * h), em * sh * b, em * sh * c, em * (ch - sh * h))


@njit(cache=True, inline="always")
def _apply(e, v0, v1):
    return e[0] * v0 + e[1] * v1, e[2] * v0 + e[3] * v1


@njit(cache=True)
def _stick_signal(d1, de, rie, rei, f, q2, Delta, delta, n_ramp):
    """Kärger signal for one orientation; d1 = Di xi^2."""
    v0 = f
    v1 = 1.0 - f
    h = delta / n_ramp
    g1 = 0.5 - np.sqrt(3.0) / 6.0
    g2 = 0.5 + np.sqrt(3.0) / 6.0
    c3 = np.sqrt(3.0) / 12.0 * h * h
    # first pulse: k(t) = q2 (t/delta)^2 ; A(t) = R - k(t) D
    for seg in range(2):
        for j in range(n_ramp):
            t0 = j * h
            ta = t0 + g1 * h
            tb = t0 + g2 * h
            if seg == 0:
                ka = q2 * (ta / delta) ** 2
                kb = q2 * (tb / delta) ** 2
            else:
                ka = q2 * ((delta - ta) / delta) ** 2
                kb = q2 * ((delta - tb) / delta) ** 2
            # Omega = h/2 (A_a + A_b) + sqrt(3)/12 h^2 [A_b, A_a]
            km = 0.5 * (ka + kb)
            oa = h * (-rie - km * d1)
            ob = h * rei
            oc = h * rie
            od = h * (-rei - km * de)
            # [R, D] = R D - D R ; R = [[-rie, rei], [rie, -rei]], D = diag(d1, de)
            # (RD)01 = rei*de, (DR)01 = d1*rei -> [R,D]01 = rei (de - d1); [R,D]10 = rie (d1 - de); diag = 0
            # [A_b, A_a] = [R - kb D, R - ka D] = -ka [R, D] - kb [D, R] = (kb - ka) [R, D]
            dk = kb - ka
            ob += c3 * dk * rei * (de - d1)
            oc += c3 * dk * rie * (d1 - de)
            e = _expm2(oa, ob, oc, od)
            v0, v1 = _apply(e, v0, v1)
        if seg == 0:
            tm = Delta - delta
            e = _expm2(tm * (-rie - q2 * d1), tm * rei, tm * rie, tm * (-rei - q2 * de))
            v0, v1 = _apply(e, v0, v1)
    return v0 + v1


@njit(cache=True)
def smex_signal(tex, Di, De, f, b, Delta, delta, xi, wxi, n_ramp):
    """Powder-averaged SMEX signal (normalised, S(b=0) = 1) for arrays b, Delta (same length)."""
    nb = b.shape[0]
    out = np.empty(nb)
    rie = (1.0 - f) / tex
    rei = f / tex
    for i in range(nb):
        if b[i] <= 0.0:
            out[i] = 1.0
            continue
        q2 = b[i] / (Delta[i] - delta / 3.0)
        s = 0.0
        for k in range(xi.shape[0]):
            s += wxi[k] * _stick_signal(Di * xi[k] * xi[k], De, rie, rei, f, q2, Delta[i], delta, n_ramp)
        out[i] = s
    return out


@njit(parallel=True, cache=True)
def smex_dictionary(P, b, Delta, delta, xi, wxi, n_ramp):
    """Signals for many parameter sets P (n, 4) -> (n, nb)."""
    n = P.shape[0]
    out = np.empty((n, b.shape[0]))
    for i in prange(n):
        out[i] = smex_signal(P[i, 0], P[i, 1], P[i, 2], P[i, 3], b, Delta, delta, xi, wxi, n_ramp)
    return out


def nexi_narrow_signal(tex, Di, De, f, b, t, n_xi=200):
    """Narrow-pulse NEXI (closed-form Kärger eigen-solution), t = diffusion time."""
    xi, w = legendre01(n_xi)
    b = np.atleast_1d(np.asarray(b, float))[:, None]
    t = np.broadcast_to(np.atleast_1d(np.asarray(t, float))[:, None], b.shape)
    d1 = b * Di * xi ** 2
    d2 = b * De + 0 * xi
    r = t / tex
    disc = np.sqrt((r * (1 - 2 * f) + d1 - d2) ** 2 + 4 * r ** 2 * f * (1 - f))
    lp = 0.5 * (r + d1 + d2) + 0.5 * disc
    lm = 0.5 * (r + d1 + d2) - 0.5 * disc
    pp = (f * d1 + (1 - f) * d2 - lm) / disc
    return ((pp * np.exp(-lp) + (1 - pp) * np.exp(-lm)) * w).sum(-1)


def smex_reference(tex, Di, De, f, b, Delta, delta, n_xi=40):
    """scipy solve_ivp reference (rtol 1e-11) of the same ODE, for validation only."""
    from scipy.integrate import solve_ivp
    xi, w = legendre01(n_xi)
    rie, rei = (1 - f) / tex, f / tex
    R = np.array([[-rie, rei], [rie, -rei]])
    out = []
    for bb, DD in zip(np.atleast_1d(b), np.atleast_1d(Delta)):
        q2 = bb / (DD - delta / 3)

        def k(t):
            if t < delta:
                return q2 * (t / delta) ** 2
            if t < DD:
                return q2
            if t < DD + delta:
                return q2 * ((DD + delta - t) / delta) ** 2
            return 0.0

        s = 0.0
        for x, ww in zip(xi, w):
            Dm = np.diag([Di * x * x, De])
            sol = solve_ivp(lambda t, m: (R - k(t) * Dm) @ m, (0, DD + delta), [f, 1 - f], rtol=1e-11, atol=1e-13,
                            method="DOP853", t_eval=[DD + delta], max_step=delta / 20)
            s += ww * sol.y[:, -1].sum()
        out.append(s)
    return np.array(out)
