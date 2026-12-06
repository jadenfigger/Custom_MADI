"""Role 4 audit: independent restricted/free-diffusion references for the walk engine (CPU only).

Own code for: PGSE timing/snapshot indexing, K from b, sphere second moment by eigen-expansion
(own quadrature projections, own Q kernel), sinc.  Engine is used only as the system under test.
"""
import math
import os
import sys

import numpy as np
import pytest
from scipy import optimize, special

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ccv import engine, morphologies  # noqa: E402  (system under test / geometry arrays only)

PAIRS = [(8, 19), (8, 49), (6, 13), (6, 30), (8, 13), (8, 30), (6, 19), (6, 49)]
SNAP = sorted({float(t) for d, D in PAIRS for t in (d, D, D + d)})          # 13 snapshot times (ms)
IDX = [[SNAP.index(float(d)), SNAP.index(float(D)), SNAP.index(float(D + d))] for d, D in PAIRS]


def dM_own(Y, p):
    i, j, k = IDX[p]
    return Y[:, i] + Y[:, j] - Y[:, k]


def K_own(b_s_mm2, delta, Delta):
    """b = (gamma G)^2 delta^2 (Delta - delta/3) for rectangular PGSE;  K = gamma G (1/(um ms)).
    b[s/mm^2] -> ms/um^2: 1 s/mm^2 = 1e3 ms / 1e6 um^2 = 1e-3 ms/um^2."""
    return math.sqrt(b_s_mm2 * 1e-3 / (delta ** 2 * (Delta - delta / 3.0)))


def Q_own(lam, delta, Delta):
    """int int g(t) g(t') exp(-lam |t-t'|) for g = +1 on [0,delta], -1 on [Delta, Delta+delta]."""
    same = 2.0 * (delta / lam - (1.0 - math.exp(-lam * delta)) / lam ** 2)      # one lobe, both integrals
    cross = (1.0 - math.exp(-lam * delta)) ** 2 * math.exp(-lam * (Delta - delta)) / lam ** 2
    return 2.0 * same - 2.0 * cross


_MODES = {}


def _modes(R, n_roots=200):
    """(lambda-free) mode data: alpha_m and amplitudes b_m for one Cartesian coordinate, own quadrature."""
    key = (R, n_roots)
    if key in _MODES:
        return _MODES[key]
    f = lambda x: special.spherical_jn(1, x, derivative=True)
    xs = np.arange(0.5, (n_roots + 3) * math.pi + 5, 0.02)
    fx = f(xs)
    roots = [optimize.brentq(f, xs[i], xs[i + 1], xtol=1e-13) for i in np.nonzero(fx[:-1] * fx[1:] < 0)[0]]
    roots = np.array(roots[:n_roots])
    xg, wg = np.polynomial.legendre.leggauss(4000)
    r = 0.5 * R * (xg + 1.0)
    w = 0.5 * R * wg
    al, bm = [], []
    for x in roots:
        a = x / R
        j1 = special.spherical_jn(1, a * r)
        c = np.sum(w * r * j1 * r ** 2)           # projection of the radial profile r of x = r cos(theta)
        N = np.sum(w * j1 ** 2 * r ** 2)
        al.append(a)
        bm.append((1.0 / R ** 3) * c * c / N)     # (1/3 angular) * (3 / R^3) volume normalisation
    _MODES[key] = (np.array(al), np.array(bm))
    return _MODES[key]


def sphere_M2_own(R, D, delta, Delta, n_roots=200):
    al, bm = _modes(R, n_roots)
    return float(sum(b * Q_own(D * a * a, delta, Delta) for a, b in zip(al, bm))), float(bm.sum())


def free_M2_own(D, delta, Delta):
    return 2 * D * delta ** 2 * (Delta - delta / 3.0)


def test_own_reference_sum_rules_and_limit():
    R = 6.0
    M2, sumB = sphere_M2_own(R, 3.0, 8.0, 19.0)
    assert abs(sumB / (R * R / 5.0) - 1) < 2e-4        # E[x^2] = R^2/5  (mode sum rule)
    # second sum rule  sum_m b_m alpha_m^2 = 1  (C(0) - C(tau) = D tau at small tau); slow tail -> 3% tolerance
    al, bm = _modes(R, 200)
    assert abs(float(np.sum(bm * al ** 2)) - 1.0) < 0.03


def _run_sphere(R, D, n, nb, seed0):
    g = morphologies.sphere(R, n_est=2000)
    per_pair = []
    for b in range(nb):
        rng = np.random.default_rng([777, seed0, b])
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1)[:, None]
        x0 = v * (R * rng.random(n) ** (1 / 3))[:, None]
        res = engine.run_batch(g.prims, g.nbr_ptr, g.nbr_idx, g.cell_id, g.soma_idx, g.flag, x0,
                               np.zeros(n, np.int64), D, 1e-3, 424242 + seed0, b, "cpu")
        Y = res.Y
        per_pair.append([np.mean(np.sum(dM_own(Y, p) ** 2, axis=1)) / 3.0 for p in range(8)])
    return np.array(per_pair)   # (nb, 8)  M2 = <|dM|^2>/3 per axis


@pytest.mark.slow
def test_sphere_M2_vs_own_eigen_expansion():
    R, D = 6.0, 3.0
    ref = np.array([sphere_M2_own(R, D, d, Dl)[0] for d, Dl in PAIRS])
    per = _run_sphere(R, D, 16384, 4, 0)
    m = per.mean(0)
    se = per.std(0, ddof=1) / math.sqrt(per.shape[0])
    rel = m / ref - 1
    # report (printed with -s); loose pass criteria: |bias| < 3% and compatible with the 0.4-1.1% claim
    print("sphere R=6 rel err", np.round(rel, 4), "rel SE", np.round(se / ref, 4))
    assert np.all(np.abs(rel) < 0.03)


@pytest.mark.slow
def test_free_powder_is_exp_minus_bD():
    D = 3.0
    n = 20000
    rng = np.random.default_rng(5)
    x0 = np.zeros((n, 3))
    res = engine.run_batch(None, None, None, None, None, None, x0, np.zeros(n, np.int64), D, 1e-2, 99, 0,
                           "cpu", mode="free")
    for p in (0, 3):       # two timing pairs
        d, Dl = PAIRS[p]
        dm = dM_own(res.Y, p)
        nrm = np.linalg.norm(dm, axis=1)
        for b in (500.0, 1000.0, 2000.0):
            k = K_own(b, d, Dl)
            x = k * nrm
            s = np.where(x < 1e-8, 1.0, np.sin(x) / np.where(x < 1e-8, 1, x))
            m = s.mean()
            se = s.std(ddof=1) / math.sqrt(n)
            ref = math.exp(-b * 1e-3 * D)
            assert abs(m - ref) < 4 * se + 1e-4, (p, b, m, ref, se)
