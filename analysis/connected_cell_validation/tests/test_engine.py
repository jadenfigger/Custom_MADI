import os
import sys

import numpy as np
import pytest
from numba import cuda

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _toy as T  # noqa: E402
from ccv import engine, rng, schema, signals, units  # noqa: E402

HAS_GPU = cuda.is_available()
gpu = pytest.mark.skipif(not HAS_GPU, reason="no CUDA")


# ------------------------------------------------------------------ RNG
def test_rng_deterministic_and_distinct():
    a = rng.init_states(50, 7, 3)
    b = rng.init_states(50, 7, 3)
    assert np.array_equal(a[0], b[0])
    assert not np.array_equal(a[0], rng.init_states(50, 7, 4)[0])
    assert not np.array_equal(a[0], rng.init_states(50, 8, 3)[0])
    assert len({tuple(r) for r in a[0]}) == 50


def test_rng_normals_moments():
    st, sp, h = rng.init_states(2000, 11, 0)
    vals = np.empty((2000, 300, 3))
    from numba import njit

    @njit
    def draw(st, sp, h, out):
        for w in range(st.shape[0]):
            for k in range(out.shape[1]):
                a, b, c = rng.normal3(st[w], sp, h, w)
                out[w, k, 0] = a
                out[w, k, 1] = b
                out[w, k, 2] = c
    draw(st, sp, h, vals)
    v = vals.ravel()
    n = v.size
    assert abs(v.mean()) < 4 / np.sqrt(n)
    assert abs(v.var() - 1) < 4 * np.sqrt(2 / n)
    # components uncorrelated
    assert abs(np.mean(vals[..., 0] * vals[..., 2])) < 4 / np.sqrt(vals[..., 0].size)


def test_step_consumption_independent_of_rejections():
    ts, D = 0.05, 3.0
    n = 40
    x0 = np.zeros((n, 3))
    rf = engine.run_batch(None, None, None, None, None, None, x0, None, D, ts, 5, 2, "cpu", mode="free",
                          debug_incr=50)
    g = T.build([T.sphere_row((0, 0, 0), 0.3)])
    rs = T.run(g, x0, np.zeros(n, np.int64), D, ts, 5, 2, debug_incr=50)
    assert rs.counters["wall_rejects"] > 0
    assert np.array_equal(rf.incr, rs.incr)
    # different batch -> different stream
    r2 = engine.run_batch(None, None, None, None, None, None, x0, None, D, ts, 5, 3, "cpu", mode="free",
                          debug_incr=50)
    assert not np.array_equal(rf.incr, r2.incr)


# ------------------------------------------------------------------ geometry sanity helpers
def test_private_geometry_vs_brute_force():
    rs = np.random.default_rng(1)
    g = T.build([T.capsule_row((0, 0, 0), (3, 0, 0), 0.5), T.capsule_row((3, 0, 0), (3, 3, 1), 0.7),
                 T.sphere_row((1, 1, 0), 0.9)])
    P = g["prims"]
    for i in range(3):
        pts = rs.uniform(-1.5, 5, (400, 3))
        ins = T.inside_any(P[i:i + 1], pts)[0]
        got = np.array([engine._inside(P, i, *p) for p in pts])
        assert np.array_equal(ins, got)
        # segment intervals vs dense sampling
        for _ in range(150):
            p = rs.uniform(-1.5, 5, 3)
            d = rs.normal(size=3) * rs.choice([0.3, 1.5, 4.0])
            has, t0, t1 = engine._seg_interval(P, i, *p, *d)
            ts_ = np.linspace(0, 1, 2001)
            m = T.inside_any(P[i:i + 1], p + ts_[:, None] * d)[0]
            if not m.any():
                assert (not has) or (t1 - t0) < 2e-3
            else:
                assert has
                assert abs(ts_[m].min() - t0) < 1.5e-3 and abs(ts_[m].max() - t1) < 1.5e-3


# ------------------------------------------------------------------ tunnelling
def test_two_spheres_gap_no_tunnelling():
    g = T.build([T.sphere_row((0, 0, 0), 1.0), T.sphere_row((2.05, 0, 0), 1.0)])
    assert g["nbr_ptr"][-1] == 0
    n = 3000
    rs = np.random.default_rng(2)
    x0 = rs.normal(size=(n, 3))
    x0 = 0.9 * x0 / np.linalg.norm(x0, axis=1)[:, None] * rs.random(n)[:, None] ** (1 / 3)
    r = T.run(g, x0, np.zeros(n, np.int64), 3.0, 0.05, 1, 0)
    assert r.counters["cell_violations"] == 0 and r.counters["outside_violations"] == 0
    assert (r.prim_final == 0).all()
    assert r.counters["wall_rejects"] > 0


def test_concave_corner_tunnel_blocks():
    g = T.build([T.capsule_row((-6, 0, 0), (0, 0, 0), 0.5), T.capsule_row((0, 0, 0), (0, 6, 0), 0.5)])
    assert g["nbr_ptr"][1] == 1
    n = 2000
    rs = np.random.default_rng(3)
    x0 = np.zeros((n, 3))
    x0[:, 0] = rs.uniform(-0.4, 0.0, n)
    x0[:, 1] = rs.uniform(-0.45, 0.0, n)       # near the interior corner region; in capsule 0
    ok = T.inside_any(g["prims"][:1], x0)[0]
    x0, n = x0[ok], int(ok.sum())
    ts = 0.05
    r = T.run(g, x0, np.zeros(n, np.int64), 3.0, ts, 9, 0)
    assert r.counters["tunnel_blocks"] > 0
    assert r.counters["outside_violations"] == 0 and r.counters["cell_violations"] == 0
    # direct comparison of step_cell against a brute-force segment sampler (cur = capsule 0, nbr = {1})
    P = g["prims"]
    rs2 = np.random.default_rng(4)
    xs = rs2.uniform([-2.0, -0.5, -0.5], [0.0, 0.5, 0.5], (20000, 3))
    xs = xs[T.inside_any(P[:1], xs)[0]]
    qs = xs + rs2.normal(size=xs.shape) * 1.5
    mism = n_block = n_acc = 0
    s = np.linspace(0, 1, 1201)
    for x, q in zip(xs, qs):
        code, j = engine.step_cell(P, g["nbr_ptr"], g["nbr_idx"], 0, *x, *q)
        if not T.inside_any(P, q[None])[0][0]:
            assert code == 0
            continue
        path_ok = T.inside_any(P, x + s[:, None] * (q - x))[0].all()
        if (code >= 2) != path_ok:
            mism += 1
        n_block += code == 1
        n_acc += code >= 2
    assert n_block > 20 and n_acc > 20
    assert mism <= 2          # only knife-edge segments may differ from the sampled path


# ------------------------------------------------------------------ locality coupling
def _chain(extra):
    prims = [T.capsule_row((0, 0, 0), (4, 0, 0), 0.5), T.capsule_row((4, 0, 0), (8, 0, 0), 0.5),
             T.capsule_row((8, 0, 0), (12, 0, 0), 0.5)]
    flag = [0, 0, 1]
    if extra:
        prims.append(T.capsule_row((12, 0, 0), (16, 0, 0), 0.5))
        flag.append(1)
    return T.build(prims, flag=flag)


def test_locality_identity():
    gA, gB = _chain(False), _chain(True)
    n = 4000
    x0 = np.zeros((n, 3))
    x0[:, 0] = np.linspace(0, 2, n)
    p0 = np.zeros(n, np.int64)
    rA = T.run(gA, x0, p0, 3.0, 0.02, 4, 0, record_tau=True)
    rB = T.run(gB, x0, p0, 3.0, 0.02, 4, 0, record_tau=True)
    assert np.array_equal(rA.tau_step, rB.tau_step)
    assert (rA.tau_step >= 0).sum() > 100
    assert (rA.tau_step < 0).sum() > 100
    never = rA.tau_step < 0
    assert np.array_equal(rA.Y[never], rB.Y[never])
    ps = signals.pair_stats(rA.Y, rB.Y, rB.tau_step, 0.02)
    assert ps["identity_violations"] == 0
    assert ps["tau_hist"].sum() == n and ps["tau_hist"][57] == never.sum()
    assert ps["enc_count"].max() > 0


# ------------------------------------------------------------------ CPU/GPU parity
@gpu
def test_cpu_gpu_parity_cell_and_lattice():
    g = T.radial_cell(6, ell=4.0)
    rs = np.random.default_rng(5)
    X, p0, _ = T.sample_union(g["prims"], 200, rs)
    a = T.run(g, X, p0, 3.0, 0.05, 3, 1, device="cpu", record_tau=True)
    b = T.run(g, X, p0, 3.0, 0.05, 3, 1, device="gpu", record_tau=True, max_steps_per_launch=300)
    assert np.array_equal(a.counters_arr, b.counters_arr)
    assert np.array_equal(a.prim_final, b.prim_final) and np.array_equal(a.tau_step, b.tau_step)
    assert np.array_equal(a.soma_occ, b.soma_occ)
    scale = np.abs(a.Y).max()
    assert np.abs(a.Y - b.Y).max() <= 1e-9 * scale
    X0 = rs.uniform(0, 6, (200, 3))
    kw = dict(mode="lattice", lattice=(2.0, 6.0), p_cross=0.4)
    la = engine.run_batch(None, None, None, None, None, None, X0, None, 3.0, 0.05, 3, 1, "cpu", **kw)
    lb = engine.run_batch(None, None, None, None, None, None, X0, None, 3.0, 0.05, 3, 1, "gpu",
                          max_steps_per_launch=250, **kw)
    assert np.array_equal(la.lattice_tallies, lb.lattice_tallies)
    assert np.array_equal(la.first_exit_step, lb.first_exit_step)
    assert np.abs(la.Y - lb.Y).max() <= 1e-9 * np.abs(la.Y).max()


@gpu
def test_gpu_rng_stream_matches_cpu():
    x0 = np.zeros((64, 3))
    a = engine.run_batch(None, None, None, None, None, None, x0, None, 3.0, 0.05, 1, 0, "cpu", mode="free",
                         debug_incr=50)
    b = engine.run_batch(None, None, None, None, None, None, x0, None, 3.0, 0.05, 1, 0, "gpu", mode="free",
                         debug_incr=50, max_steps_per_launch=400)
    # GPU libdevice log/cos may differ from the CPU in the last ulp; the uint64 stream is identical
    assert np.abs(a.incr - b.incr).max() <= 1e-12 * np.abs(a.incr).max()
