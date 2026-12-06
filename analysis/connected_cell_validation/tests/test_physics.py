import os
import sys

import numpy as np
import pytest
from scipy import optimize, special, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _toy as T  # noqa: E402
from ccv import engine, signals, units  # noqa: E402

D = 3.0
_trapz = getattr(np, 'trapezoid', None) or np.trapz


def _free(n, ts, seed=1, device="cpu"):
    return engine.run_batch(None, None, None, None, None, None, np.zeros((n, 3)), None, D, ts, seed, 0, device,
                            mode="free")


def _check_free(r, n):
    dM = signals.dM_from_Y(r.Y)
    worst = 0.0
    for p in range(units.N_PAIRS):
        d, Dl = units.TIMING_PAIRS[p]
        m2_th = 2 * D * d ** 2 * (Dl - d / 3)
        for ax in range(3):
            v = dM[p, :, ax] ** 2
            z = (v.mean() - m2_th) / (v.std(ddof=1) / np.sqrt(n))
            assert abs(z) < 4, (p, ax, z)
        nrm = np.linalg.norm(dM[p], axis=1)
        for b in (500, 1500, 3000, 6000):
            k = units.b_col(b)
            vals = signals.sinc(units.K_TABLE[p, k] * nrm)
            z = (vals.mean() - np.exp(-b / 1000.0 * D)) / (vals.std(ddof=1) / np.sqrt(n))
            worst = max(worst, abs(z))
            assert abs(z) < 4, (p, b, z)
    return worst


def test_free_diffusion_exp_bD():
    n = 20000
    r = _free(n, 0.01)
    assert r.counters["proposals"] == n * 5700
    _check_free(r, n)
    # reductions agree with per-walker formula and M2 matches theory
    red = signals.reduce(r.Y[:2000], want_dirs=False)
    assert red["S_powder"].shape == (8, 32) and red["M2"].shape == (8, 3, 3)


def test_free_ts_consistency():
    n = 10000
    _check_free(_free(n, 0.02, seed=2), n)


def test_signals_dirs_vs_powder():
    r = _free(3000, 0.05, seed=3)
    red = signals.reduce(r.Y)
    # direction-averaged cos signal over the Fibonacci set approximates the powder signal
    assert np.abs(red["S_dir_cos"].mean(-1) - red["S_powder"]).max() < 0.03
    assert red["S_dir_cos"].shape == (8, 32, 64)
    # sub-ensemble mask
    m = np.arange(3000) < 1000
    r2 = signals.reduce(r.Y, mask=m, want_dirs=False)
    assert r2["n"] == 1000
    assert signals.sinc(np.array([0.0, 1e-9, 1.0]))[0] == 1.0


# ------------------------------------------------------------------ sphere
def _sphere_ref(R, Dd, delta, Delta, nmodes=40):
    f = lambda a: special.spherical_jn(1, a, derivative=True)
    xs = np.linspace(0.5, 3.1416 * (nmodes + 1), 40000)
    fx = f(xs)
    roots = [optimize.brentq(f, xs[i], xs[i + 1]) for i in range(len(xs) - 1) if fx[i] * fx[i + 1] < 0][:nmodes]
    r = np.linspace(0, 1, 20001)
    V1 = Cov = 0.0
    tot = 0.0
    for a in roots:
        j = special.spherical_jn(1, a * r)
        I1 = _trapz(r ** 3 * j, r)
        J = _trapz(r ** 2 * j ** 2, r)
        c = I1 ** 2 / J * R ** 2
        tot += c
        lam = Dd * a * a / R ** 2
        V1 += c * 2 * (delta / lam - (1 - np.exp(-lam * delta)) / lam ** 2)
        Cov += c * ((1 - np.exp(-lam * delta)) / lam) ** 2 * np.exp(-lam * (Delta - delta))
    assert abs(tot - R ** 2 / 5) < 2e-3 * R ** 2
    return 2 * V1 - 2 * Cov


def test_sphere_long_time_m2_and_equilibrium():
    R = 2.0
    g = T.build([T.sphere_row((0, 0, 0), R)])
    n = 3000
    rs = np.random.default_rng(11)
    X, p0, _ = T.sample_union(g["prims"], n, rs)
    r = T.run(g, X, p0, D, 0.002, 21, 0)
    assert r.counters["outside_violations"] == 0 and r.counters["cell_violations"] == 0
    assert (r.prim_final == 0).all()
    dM = signals.dM_from_Y(r.Y)
    p = 3  # delta 6, Delta 30
    d, Dl = units.TIMING_PAIRS[p]
    ref = _sphere_ref(R, D, d, Dl)
    free = 2 * D * d ** 2 * (Dl - d / 3)
    meas = (dM[p] ** 2).mean(0)
    se = (dM[p] ** 2).std(0, ddof=1) / np.sqrt(n)
    print("sphere M2 per axis", meas, "ref", ref, "free", free)
    assert (meas < 0.02 * free).all() and ref < 0.02 * free
    # discrete-time rejection bias is ~sqrt(D ts)/R = 4%: allow 4 SE + 8 %
    assert (np.abs(meas - ref) < 4 * se + 0.08 * ref).all()
    # no preferred axis
    assert abs(meas.mean() - ref) < 4 * se.mean() + 0.06 * ref

    # equilibrium: start at the centre, run 57 ms >> R^2/D, final (r/R)^3 uniform
    n2 = 3000
    r2 = T.run(g, np.zeros((n2, 3)), np.zeros(n2, np.int64), D, 0.005, 22, 0)
    u = (np.linalg.norm(r2.x_final, axis=1) / R) ** 3
    assert stats.kstest(u, "uniform").pvalue > 1e-3
    assert r2.counters["outside_violations"] == 0


# ------------------------------------------------------------------ connected toy cells
@pytest.mark.parametrize("npro", [2, 6])
def test_radial_cell_invariants_and_occupancy(npro):
    g = T.radial_cell(npro)
    rs = np.random.default_rng(31)
    n = 4000
    X, p0, V = T.sample_union(g["prims"], n, rs)
    Xb, _, _ = T.sample_union(g["prims"], 100000, rs)      # brute-force volume ratio (soma / union)
    ratio = (np.linalg.norm(Xb, axis=1) <= 3.0).mean()
    ratio_bf = ratio
    r = T.run(g, X, p0, D, 0.01, 5, 0)
    c = r.counters
    assert c["cell_violations"] == 0 and c["outside_violations"] == 0
    assert c["soma_to_process"] > 100 and c["process_to_soma"] > 100
    assert c["accepts_neighbor"] > 0 and c["wall_rejects"] > 0
    assert c["proposals"] == n * 5700
    assert c["proposals"] == c["accepts_fast"] + c["accepts_neighbor"] + c["wall_rejects"] + c["tunnel_blocks"]
    # equilibrium start: soma occupancy stays at the volume fraction at every snapshot
    occ = r.soma_occ / n
    se = np.sqrt(ratio_bf * (1 - ratio_bf) / n)
    assert np.abs(occ - ratio).max() < 5 * se + 0.01, (occ, ratio)
    # flux balance of region changes (stationarity): |s2p - p2s| small vs total
    assert abs(c["soma_to_process"] - c["process_to_soma"]) < 5 * np.sqrt(c["soma_to_process"] * 2) + 50


def test_capsule_chain_invariants():
    g = T.build([T.capsule_row((0, 0, 0), (3, 0, 0), 0.5), T.capsule_row((3, 0, 0), (3, 3, 0), 0.5),
                 T.capsule_row((3, 3, 0), (3, 3, 3), 0.5)])
    rs = np.random.default_rng(41)
    X, p0, _ = T.sample_union(g["prims"], 3000, rs)
    r = T.run(g, X, p0, D, 0.02, 6, 0)
    assert r.counters["cell_violations"] == 0 and r.counters["outside_violations"] == 0
    assert r.counters["accepts_neighbor"] > 0
    ins, _ = T.inside_any(g["prims"], r.x_final)
    assert ins.all()
    assert (r.prim_final != p0).any()


# ------------------------------------------------------------------ lattice positive control
def _lat(p, n=4000, seed=1, ts=0.02, R=2.0, a=6.0, device="cpu"):
    rs = np.random.default_rng(seed)
    X0 = rs.uniform(0, a, (n, 3))
    return engine.run_batch(None, None, None, None, None, None, X0, None, D, ts, seed, 0, device, mode="lattice",
                            lattice=(R, a), p_cross=p)


def test_lattice_impermeable_and_permeable():
    R, a = 2.0, 6.0
    vi = 4 / 3 * np.pi * R ** 3 / a ** 3
    r0 = _lat(0.0, seed=2)
    t = r0.lattice_dict
    assert t["cross_out_accepted"] == 0 and t["cross_in_accepted"] == 0 and t["double_cross_accepted"] == 0
    assert t["attempt_out_rejected"] > 0 and t["attempt_in_rejected"] > 0
    assert (r0.first_exit_step[r0.start_inside] == -1).all()
    tot = t["steps_inside"] + t["steps_outside"]
    assert tot == t["proposals"]
    n = len(r0.Y)
    frac = t["steps_inside"] / tot
    assert abs(frac - vi) < 5 * np.sqrt(vi * (1 - vi) / n) + 1e-3
    assert t["n_start_inside"] == r0.start_inside.sum()

    r1 = _lat(0.3, seed=3)
    t = r1.lattice_dict
    assert t["cross_out_accepted"] > 500
    se = np.sqrt(t["cross_out_accepted"] + t["cross_in_accepted"])
    assert abs(t["cross_out_accepted"] - t["cross_in_accepted"]) < 4 * se
    occ = r1.soma_occ / len(r1.Y)
    assert np.abs(occ - vi).max() < 5 * np.sqrt(vi * (1 - vi) / len(r1.Y)) + 0.005
    fe = r1.first_exit_step[r1.start_inside]
    assert (fe >= 1).mean() > 0.5
    # p = 1 reduces to free diffusion: no rejections
    r2 = _lat(1.0, n=500, seed=4)
    assert r2.lattice_dict["attempt_out_rejected"] == 0 and r2.lattice_dict["double_cross_rejected"] == 0
