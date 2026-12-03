"""Forward models closer to MADI than NEXI: sphere + Kärger exchange ("analytic MADI") and SANDIX.

Units throughout: b in ms/um^2, times in ms, diffusivities in um^2/ms, lengths in um, rates in 1/ms inside the
kernels (the fit scripts report 1/s).  PGSE with rectangular lobes, q(t)^2 profile as in nexi_model.py.

1. Restricted sphere, Gaussian phase distribution (Murday & Cotts 1968, J Chem Phys 48:4938; Neuman 1974):
     ln S = -2 g^2 sum_m  1/(a_m^2 (a_m^2 R^2 - 2)) * [ 2 delta/(a_m^2 D)
             - (2 + e^{-a_m^2 D (Delta-delta)} - 2 e^{-a_m^2 D delta} - 2 e^{-a_m^2 D Delta} + e^{-a_m^2 D (Delta+delta)})
               / (a_m^2 D)^2 ],
   g^2 = gamma^2 G^2 = b / (delta^2 (Delta - delta/3)),  a_m R = roots mu of j1'(mu) = 0 (2.0816, 5.9404, ...).

2. Sphere + exchange (Jiang et al. 2022 NMR Biomed 35:e4799, "joint" IMPULSED + exchange model; Kärger 1988;
   Stanisz 1997).  Two compartments, intracellular fraction v_in, extracellular Gaussian D_ex:
     dm_in/dt = -(k(t) ADC_in + k_io) m_in + k_oi m_ex
     dm_ex/dt = -(k(t) D_ex  + k_oi) m_ex + k_io m_in,   k(t) = q(t)^2, k_oi = k_io v_in/(1 - v_in)
   with the effective (b-, Delta-, delta-dependent) intracellular diffusivity ADC_in = -ln S_sphere(b) / b held
   constant over the sequence, m(0) = [v_in, 1 - v_in], S = m_in + m_ex at the echo.  k_io = 1/tau_in.
   The ODE is integrated over the exact PGSE waveform (same Magnus/expm integrator as SMEX), which is Jiang's
   interval-wise Kärger solution with finite pulses.  `sphere_exchange_signal(..., narrow=True)` gives the
   closed-form narrow-pulse Kärger with t = Delta - delta/3 for comparison.
   Limits: k_io = 0 -> v_in S_sphere + (1 - v_in) exp(-b D_ex) exactly; k_io -> inf -> exp(-b (v_in ADC_in +
   (1 - v_in) D_ex)), a population-weighted ADC (NOT the free/tortuous diffusion a real permeable tissue tends to).
   Validity (Jiang 2022; Fieremans 2010; Nilsson 2013): requires tau_in >> time to sample the cell
   (R^2/D_in) and, strictly, tau_in >> t_diff, because a spin that leaves the cell keeps the phase of a
   *restricted* walker only on average.  Mapping to MADI: V = pi d^3/6, v_i <-> v_in, k_io <-> 1/tau_in
   (MADI I Eq. 5: k_io = P <A/V>; for a sphere 6P/d, the barrier-limited 1/tau_in).

3. SANDIX (Olesen et al. 2022 NeuroImage 251:118976): SMEX sticks <-> extra-neurite exchange (nexi_model.py) plus
   an impermeable soma sphere (radius r_s, D_s fixed):
     S = f_s S_sphere(r_s, D_s) + (1 - f_s) SMEX(t_ex, Di, De, f),
   f = neurite fraction of the exchanging (non-soma) water; r_ie = (1 - f)/t_ex as in NEXI.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "nexi_comparison"))
import nexi_model as nm  # noqa: E402

N_ROOTS = 60


def sphere_roots(n=N_ROOTS):
    """Positive roots of j1'(x) = 0, j1' = j0 - 2 j1/x  (x sin x ... form avoided for stability)."""
    def f(x):
        j0 = np.sin(x) / x
        j1 = np.sin(x) / x ** 2 - np.cos(x) / x
        return j0 - 2.0 * j1 / x
    roots = []
    x = np.linspace(0.5, np.pi * (n + 3), 40 * (n + 3))
    v = f(x)
    for i in range(len(x) - 1):
        if v[i] * v[i + 1] < 0:
            roots.append(brentq(f, x[i], x[i + 1], xtol=1e-14))
            if len(roots) == n:
                break
    return np.array(roots)


MU = sphere_roots()


@njit(cache=True)
def gpd_sphere_lnS(b, Delta, delta, R, D, mu):
    """Murday-Cotts GPD log-signal of an impermeable sphere (radius R, intrinsic D), PGSE, b in ms/um^2."""
    if b <= 0.0:
        return 0.0
    g2 = b / (delta * delta * (Delta - delta / 3.0))
    s = 0.0
    for m in range(mu.shape[0]):
        a2 = (mu[m] / R) ** 2
        aD = a2 * D
        num = (2.0 + np.exp(-aD * (Delta - delta)) - 2.0 * np.exp(-aD * delta) - 2.0 * np.exp(-aD * Delta)
               + np.exp(-aD * (Delta + delta)))
        s += (2.0 * delta / aD - num / (aD * aD)) / (a2 * (mu[m] * mu[m] - 2.0))
    return -2.0 * g2 * s


@njit(cache=True)
def sphere_signal(R, D, b, Delta, delta, mu):
    out = np.empty(b.shape[0])
    for i in range(b.shape[0]):
        out[i] = np.exp(gpd_sphere_lnS(b[i], Delta[i], delta, R, D, mu))
    return out


@njit(cache=True, inline="always")
def _expm2s(a, b, c, d):
    """exp([[a, b], [c, d]]) in an overflow-free form (eigenvalues m +- s are <= 0 for the Kärger generator).

    nexi_model._expm2 forms e^m cosh(s), which overflows once s > ~700 (fast k_oi when v_in -> 1); here the two
    exponentials e^{m+s}, e^{m-s} are formed directly.
    """
    m = 0.5 * (a + d)
    h = 0.5 * (a - d)
    disc = h * h + b * c
    if disc > 1e-14:
        s = np.sqrt(disc)
        ep = np.exp(m + s)
        en = np.exp(m - s)
        ch = 0.5 * (ep + en)
        sh = 0.5 * (ep - en) / s
    elif disc < -1e-14:
        s = np.sqrt(-disc)
        em = np.exp(m)
        ch = em * np.cos(s)
        sh = em * np.sin(s) / s
    else:
        em = np.exp(m)
        ch = em * (1.0 + 0.5 * disc)
        sh = em * (1.0 + disc / 6.0)
    return (ch + sh * h, sh * b, sh * c, ch - sh * h)


@njit(cache=True)
def _karger_pgse(d1, de, k12, k21, f, q2, Delta, delta, n_ramp):
    """Kärger ODE over the PGSE waveform; same scheme as nexi_model._stick_signal (4th-order Magnus on the
    lobes, exact plateau) but with the overflow-free _expm2s and a lobe step count raised to keep
    h (k12 + k21) <= 0.25: the Magnus commutator correction is only accurate for non-stiff steps."""
    v0 = f
    v1 = 1.0 - f
    n_ramp = max(n_ramp, int(np.ceil(4.0 * delta * (k12 + k21))))
    h = delta / n_ramp
    g1 = 0.5 - np.sqrt(3.0) / 6.0
    g2 = 0.5 + np.sqrt(3.0) / 6.0
    c3 = np.sqrt(3.0) / 12.0 * h * h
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
            km = 0.5 * (ka + kb)
            dk = kb - ka
            e = _expm2s(h * (-k12 - km * d1), h * k21 + c3 * dk * k21 * (de - d1),
                        h * k12 + c3 * dk * k12 * (d1 - de), h * (-k21 - km * de))
            v0, v1 = nm._apply(e, v0, v1)
        if seg == 0:
            tm = Delta - delta
            e = _expm2s(tm * (-k12 - q2 * d1), tm * k21, tm * k12, tm * (-k21 - q2 * de))
            v0, v1 = nm._apply(e, v0, v1)
    return v0 + v1


@njit(cache=True)
def _karger_narrow(d1, d2, k12, k21, f, b, t):
    """Closed-form two-compartment Kärger, narrow pulses: S = 1^T expm(t (R - q^2 D)) m0, q^2 = b/t."""
    q2 = b / t
    e = _expm2s(t * (-k12 - q2 * d1), t * k21, t * k12, t * (-k21 - q2 * d2))
    v0, v1 = nm._apply(e, f, 1.0 - f)
    return v0 + v1


@njit(cache=True)
def sphere_exchange_signal(d, vin, Din, Dex, kio, b, Delta, delta, mu, n_ramp, narrow):
    """Sphere (diameter d) + Gaussian extracellular + Kärger exchange; kio in 1/ms. Returns S/S0."""
    nb = b.shape[0]
    out = np.empty(nb)
    R = 0.5 * d
    kio_ = kio
    koi = kio_ * vin / (1.0 - vin)
    for i in range(nb):
        if b[i] <= 0.0:
            out[i] = 1.0
            continue
        adc_in = -gpd_sphere_lnS(b[i], Delta[i], delta, R, Din, mu) / b[i]
        if narrow:
            out[i] = _karger_narrow(adc_in, Dex, kio_, koi, vin, b[i], Delta[i] - delta / 3.0)
        else:
            q2 = b[i] / (Delta[i] - delta / 3.0)
            out[i] = _karger_pgse(adc_in, Dex, kio_, koi, vin, q2, Delta[i], delta, n_ramp)
    return out


@njit(cache=True)
def sandix_signal(tex, Di, De, f, fs, rs, Ds, b, Delta, delta, xi, wxi, mu, n_ramp):
    """SANDIX: impermeable soma sphere (fraction fs, radius rs, diffusivity Ds) + SMEX sticks/extra-neurite."""
    sm = nm.smex_signal(tex, Di, De, f, b, Delta, delta, xi, wxi, n_ramp)
    ss = sphere_signal(rs, Ds, b, Delta, delta, mu)
    return fs * ss + (1.0 - fs) * sm


# --------------------------------------------------------------------------------------------- references
def sphere_exchange_reference(d, vin, Din, Dex, kio, b, Delta, delta):
    """solve_ivp (DOP853, rtol 1e-11) of the same Kärger ODE with ADC_in from the GPD sphere (validation only)."""
    from scipy.integrate import solve_ivp
    koi = kio * vin / (1 - vin)
    R = np.array([[-kio, koi], [kio, -koi]])
    out = []
    for bb, DD in zip(np.atleast_1d(b), np.atleast_1d(Delta)):
        q2 = bb / (DD - delta / 3)
        adc = -gpd_sphere_lnS(bb, DD, delta, 0.5 * d, Din, MU) / bb
        Dm = np.diag([adc, Dex])

        def k(t):
            if t < delta:
                return q2 * (t / delta) ** 2
            if t < DD:
                return q2
            if t < DD + delta:
                return q2 * ((DD + delta - t) / delta) ** 2
            return 0.0

        sol = solve_ivp(lambda t, m: (R - k(t) * Dm) @ m, (0, DD + delta), [vin, 1 - vin], rtol=1e-11,
                        atol=1e-13, method="DOP853", t_eval=[DD + delta], max_step=delta / 20)
        out.append(sol.y[:, -1].sum())
    return np.array(out)


@njit(cache=True)
def mc_sphere_signal(R, D, b, Delta, delta, n_walk, dt, seed):
    """Monte Carlo PGSE signal of an impermeable sphere (elastic reflection), real part of <exp(i phi)>.

    Walkers start uniform in the sphere, Gaussian steps sqrt(2 D dt) per axis; a step that leaves the sphere is
    reflected radially (r -> 2R - r; adequate for sqrt(2 D dt) << R).  Gradient along x, midpoint-rule phase.
    """
    np.random.seed(seed)
    nb = b.shape[0]
    out = np.empty(nb)
    sig = np.sqrt(2.0 * D * dt)
    for i in range(nb):
        g = np.sqrt(b[i] / (delta * delta * (Delta[i] - delta / 3.0)))   # gamma G in 1/(um ms)
        T = Delta[i] + delta
        nst = int(round(T / dt))
        acc = 0.0
        for w in range(n_walk):
            while True:
                x = (2.0 * np.random.random() - 1.0) * R
                y = (2.0 * np.random.random() - 1.0) * R
                z = (2.0 * np.random.random() - 1.0) * R
                if x * x + y * y + z * z < R * R:
                    break
            ph = 0.0
            for s in range(nst):
                tm = (s + 0.5) * dt
                xo = x
                x += sig * np.random.standard_normal()
                y += sig * np.random.standard_normal()
                z += sig * np.random.standard_normal()
                r2 = x * x + y * y + z * z
                if r2 > R * R:
                    # reflect: mirror the point through the tangent plane at the radial projection
                    r = np.sqrt(r2)
                    fac = (2.0 * R - r) / r
                    x *= fac
                    y *= fac
                    z *= fac
                xm = 0.5 * (x + xo)
                if tm < delta:
                    ph += g * xm * dt
                elif tm >= Delta[i] and tm < Delta[i] + delta:
                    ph -= g * xm * dt
            acc += np.cos(ph)
        out[i] = acc / n_walk
    return out
