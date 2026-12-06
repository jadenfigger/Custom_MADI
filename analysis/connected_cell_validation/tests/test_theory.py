"""Tests for ccv.theory (Role 1)."""
import math
import os
import sys

import numpy as np
import pytest
from scipy import integrate, special

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ccv import theory as T  # noqa: E402


def test_roots_known():
    x = T._roots_sphere(5)
    assert x[0] == pytest.approx(2.0815759778, abs=1e-8)
    assert x[1] == pytest.approx(5.9403699, abs=1e-6)
    assert x[2] == pytest.approx(9.2058, abs=1e-4)
    y = T._roots_disc(3)
    assert y[0] == pytest.approx(1.8411838, abs=1e-6) and y[1] == pytest.approx(5.3314428, abs=1e-6)


@pytest.mark.parametrize("R", [3.0, 6.0])
def test_sphere_B_identities(R):
    al, B = T.sphere_B(R, 3000)
    assert B.sum() == pytest.approx(R ** 2 / 5.0, rel=1e-7)          # E[x^2] uniform ball
    s1 = float(np.sum(B * al ** 2))
    assert 0.0 < 1.0 - s1 < 3e-4                                      # sum B alpha^2 = 1 (tail ~ 2/(pi^2 N))
    # B_m against its defining projection integrals (independent of the closed form)
    for m in range(4):
        k = al[m]
        I1 = integrate.quad(lambda r: r ** 3 * special.spherical_jn(1, k * r), 0, R)[0]
        I2 = integrate.quad(lambda r: r ** 2 * special.spherical_jn(1, k * r) ** 2, 0, R)[0]
        assert B[m] == pytest.approx(I1 ** 2 / (I2 * R ** 3), rel=1e-6)


@pytest.mark.parametrize("r", [1.5, 4.0])
def test_disc_B_identities(r):
    al, B = T.disc_B(r, 3000)
    assert B.sum() == pytest.approx(r ** 2 / 4.0, rel=1e-7)
    assert 0.0 < 1.0 - float(np.sum(B * al ** 2)) < 3e-4
    for m in range(4):
        k = al[m]
        I1 = integrate.quad(lambda x: x ** 2 * special.jv(1, k * x), 0, r)[0]
        I2 = integrate.quad(lambda x: x * special.jv(1, k * x) ** 2, 0, r)[0]
        assert B[m] == pytest.approx(I1 ** 2 / (I2 * r ** 2), rel=1e-6)


def test_Q_kernel_quadrature():
    delta, Delta, lam = 3.0, 7.0, 0.4
    g = lambda t: 1.0 if 0 <= t <= delta else (-1.0 if Delta <= t <= Delta + delta else 0.0)
    # exact piecewise integral by fine midpoint rule
    n = 1400
    tt = (np.arange(n) + 0.5) * ((Delta + delta) / n)
    gg = np.array([g(t) for t in tt])
    K = np.exp(-lam * np.abs(tt[:, None] - tt[None, :]))
    num = gg @ K @ gg * ((Delta + delta) / n) ** 2
    assert float(T._Q(np.array([lam]), delta, Delta)[0]) == pytest.approx(num, rel=2e-3)
    # small-lam series branch continuity
    lo = T._Q(np.array([0.99e-2 / (Delta + delta)]), delta, Delta)[0]
    hi = T._Q(np.array([1.01e-2 / (Delta + delta)]), delta, Delta)[0]
    assert hi / lo == pytest.approx(1.01 / 0.99, rel=1e-4)


def test_sphere_limits():
    D = 1.0
    # narrow pulse, long time: E -> delta^2 * 2R^2/5
    for R in (3.0, 5.0):
        v = T.sphere_M2(R, D, 1e-4, 400.0)
        assert v == pytest.approx(1e-8 * 2 * R ** 2 / 5.0, rel=2e-3)
    # short-time (large pore) limit approaches free diffusion
    v = T.sphere_M2(400.0, 2.0, 1.0, 3.0, n_roots=4000)
    assert v == pytest.approx(T.free_M2(2.0, 1.0, 3.0), rel=2e-2)
    # restricted second moment never exceeds the free one and decreases with smaller R
    d, Dl, Dif = 8.0, 19.0, 2.0
    vals = [T.sphere_M2(R, Dif, d, Dl) for R in (2, 4, 8, 16, 64)]
    assert all(v1 < v2 for v1, v2 in zip(vals, vals[1:])) and vals[-1] < T.free_M2(Dif, d, Dl)
    # long delta, long Delta: M2 -> 4 delta sum B/lam  (leading term) for delta >> R^2/D
    R, Dif = 3.0, 2.0
    al, B = T.sphere_B(R, 500)
    d = 400.0
    lead = 4.0 * d * np.sum(B / (Dif * al ** 2))
    assert T.sphere_M2(R, Dif, d, 2 * d) == pytest.approx(lead, rel=2e-2)


def test_cylinder_limits_and_axial():
    for r in (1.0, 2.5):
        v = T.cylinder_M2_perp(r, 1.0, 1e-4, 300.0)
        assert v == pytest.approx(1e-8 * 2 * r ** 2 / 4.0, rel=2e-3)
    assert T.cylinder_M2_perp(300.0, 2.0, 1.0, 3.0, n_roots=4000) == pytest.approx(T.free_M2(2.0, 1.0, 3.0), rel=3e-2)
    assert T.capsule_axial_M2_free(2.0, 8.0, 19.0) == T.free_M2(2.0, 8.0, 19.0)


def test_free_M2_and_signal_consistency():
    from ccv import units
    d, Dl, Dif = 8.0, 19.0, 2.2
    K = units.k_of_b(3450.0, d, Dl)
    assert float(T.gaussian_phase_signal(K, T.free_M2(Dif, d, Dl))) == pytest.approx(math.exp(-3.45 * Dif), rel=1e-12)


def test_powders():
    b = np.array([0.0, 0.1, 1.0, 5.0, 12.0])
    D = 2.0
    num = [integrate.quad(lambda c: math.exp(-x * D * c * c), 0, 1)[0] for x in b]
    assert np.allclose(T.stick_powder(b, D), num, rtol=1e-9)
    assert T.stick_powder(np.array([0.0]), D)[0] == 1.0
    assert T.stick_powder(np.array([1e5]), D)[0] == pytest.approx(math.sqrt(math.pi / (4e5 * D)), rel=1e-6)
    assert np.allclose(T.free_powder(b, D), np.exp(-b * D))


def test_first_passage_and_window():
    x, D, Tt = 3.0, 2.0, 10.0
    assert T.first_passage_1d(0.0, x, D, Tt) == pytest.approx(2 * (1 - special.ndtr(x / math.sqrt(2 * D * Tt))), rel=1e-12)
    assert T.first_passage_1d(0.0, 1e-9, D, Tt) == pytest.approx(1.0, abs=1e-6)
    d_enc, wl = 4.0, 2.0
    num = integrate.quad(lambda y: T.first_passage_1d(0.0, y, D, Tt), d_enc, d_enc + wl)[0] / wl
    assert T.window_encounter_prob(d_enc, wl, D, Tt) == pytest.approx(num, rel=1e-10)
    assert T.window_encounter_prob(d_enc, wl, D, 1e-3) < 1e-30
    # reflecting wall: images vs independent eigen-expansion, and the large-wall limit
    for w in (0.5, 3.0, 20.0):
        L = d_enc + wl + w

        def hit(y0):
            n = np.arange(0, 4000)
            k = (2 * n + 1) * math.pi / (2 * L)
            return 1.0 - float(np.sum(4.0 / ((2 * n + 1) * math.pi) * np.sin(k * y0) * np.exp(-D * k ** 2 * Tt)))

        ref = integrate.quad(hit, d_enc, d_enc + wl)[0] / wl
        assert T.window_encounter_prob(d_enc, wl, D, Tt, wall=w) == pytest.approx(ref, rel=1e-8)
    free = T.window_encounter_prob(d_enc, wl, D, Tt)
    assert T.window_encounter_prob(d_enc, wl, D, Tt, wall=1e4) == pytest.approx(free, rel=1e-6)
    assert T.window_encounter_prob(d_enc, wl, D, Tt, wall=0.5) > free   # a wall can only increase returns


def test_permeability_formulas():
    D, ts = 2.0, 0.01
    sig = math.sqrt(2 * D * ts)
    R = 2000.0
    I = T.sphere_exit_integral(R, sig)
    assert I == pytest.approx(3.0 * sig / (R * math.sqrt(2 * math.pi)), rel=2e-3)   # planar leading order
    kappa = 0.01
    assert T.p_exact(kappa, R, D, ts) == pytest.approx(T.p_planar(kappa, D, ts), rel=3e-3)
    # finite R: realised outflux kappa 3/R by construction; p_exact < planar limit for small R? just consistent
    Rs = 6.0
    p = T.p_exact(kappa, Rs, D, 0.05)
    assert p == pytest.approx(kappa * 3 / Rs * 0.05 / T.sphere_exit_integral(Rs, math.sqrt(2 * D * 0.05)))
    assert T.p_eq5(kappa, Rs, D, ts) == pytest.approx(kappa * math.sqrt(6 * ts / D))
    assert T.sphere_msd_long(5.0) == pytest.approx(30.0) and T.sphere_msd_long_axis(5.0) == pytest.approx(10.0)
