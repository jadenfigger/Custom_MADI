"""Role 4 audit: crafted continuity / tunnelling cases for engine.step_cell, and locality coupling checks."""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ccv import engine, geometry as G, morphologies as M  # noqa: E402
import _toy as T  # noqa: E402


def _L_shape():
    # capsule A along +x (0..10), capsule B along +y starting at the end of A: concave inner corner
    return T.build([T.capsule_row((0, 0, 0), (10, 0, 0), 1.0), T.capsule_row((10, 0, 0), (10, 10, 0), 1.0)])


def _step(g, cur, p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return engine.step_cell(g["prims"], g["nbr_ptr"], g["nbr_idx"], cur, p[0], p[1], p[2], q[0], q[1], q[2])


def test_concave_corner_blocks_notch_crossing():
    g = _L_shape()
    # inside A, near the inner corner notch; endpoint inside B; the straight segment leaves the union
    code, j = _step(g, 0, (8.5, 0.9, 0.0), (9.1, 1.5, 0.0))
    assert (code, j) == (1, 1)             # tunnel block, target primitive is B
    # control: same pair of primitives but the segment stays inside the union (through the shared ball)
    code, j = _step(g, 0, (9.5, 0.5, 0.0), (9.5, 1.5, 0.0))
    assert code == 3 and j == 1
    # mirror image: from B across the notch into A
    code, j = _step(g, 1, (9.1, 1.5, 0.0), (8.5, 0.9, 0.0))
    assert code == 1


def test_gap_cannot_be_crossed_even_with_huge_proposal():
    g = T.build([T.sphere_row((0, 0, 0), 2.0), T.sphere_row((4.5, 0, 0), 2.0)])   # gap 0.5, not neighbours
    assert len(g["nbr_idx"]) == 0
    code, j = _step(g, 0, (1.9, 0, 0), (4.5, 0, 0))
    assert code == 0 and j == -1           # wall reject, never moves to the other cell


def test_reach_sweep_chain_through_third_primitive():
    # A big sphere with two overlapping neighbours: segment from A through B into C (both nbr of A)
    g = T.build([T.sphere_row((0, 0, 0), 3.0), T.sphere_row((3.0, 0, 0), 1.0), T.sphere_row((3.0, 1.9, 0), 1.0)])
    assert set(g["nbr_idx"][g["nbr_ptr"][0]:g["nbr_ptr"][1]]) == {1, 2}
    code, j = _step(g, 0, (2.5, 0, 0), (3.0, 2.5, 0))
    assert code in (1, 3)                   # either accepted (covered) or blocked; must be decided, no crash


def test_false_wall_reject_for_non_neighbour_of_cur_documented():
    """A proposal that lands in a primitive that is a neighbour of j but not of cur is a wall reject even if
    the segment lies inside the union (needs a step longer than the primitive's thickness; irrelevant at
    sigma = 0.077 um with the production geometries). Documented as a note, not a defect."""
    g = T.build([T.sphere_row((0, 0, 0), 2.0), T.sphere_row((2.5, 0, 0), 1.0), T.sphere_row((3.4, 0, 0), 1.0)])
    code, j = _step(g, 0, (1.9, 0, 0), (3.9, 0, 0))
    assert code == 0


def _pair(variant, d_enc):
    return M.locality_pair(variant, d_enc, n_est=2000)


@pytest.mark.parametrize("variant,d_enc", [("extent", 1.0), ("connectivity", 1.0)])
def test_locality_coupling_tau_not_late(variant, d_enc):
    gA, gB, region = _pair(variant, d_enc)
    n = 1500
    rng = np.random.default_rng(11)
    x0, p0 = G.sample_uniform_in_region(gA, region, n, rng)
    ts = 1e-3
    rA = engine.run_batch(gA.prims, gA.nbr_ptr, gA.nbr_idx, gA.cell_id, gA.soma_idx, gA.flag, x0, p0, 3.0, ts, 321, 0,
                          "cpu", record_tau=True)
    rB = engine.run_batch(gB.prims, gB.nbr_ptr, gB.nbr_idx, gB.cell_id, gB.soma_idx, gB.flag, x0, p0, 3.0, ts, 321, 0,
                          "cpu", record_tau=True)
    assert np.array_equal(rA.tau_step, rB.tau_step)
    never = rA.tau_step < 0
    assert never.sum() > 0
    assert np.array_equal(rA.Y[never], rB.Y[never])            # identity for tau = -1
    # snapshot-level 'not late': no snapshot strictly before tau may differ
    snaps = np.array(sorted({float(t) for d, D in [(8, 19), (8, 49), (6, 13), (6, 30), (8, 13), (8, 30), (6, 19), (6, 49)]
                             for t in (d, D, D + d)}))
    for k, tk in enumerate(snaps):
        differs = np.any(rA.Y[:, k] != rB.Y[:, k], axis=1)
        early = rA.tau_step * ts > tk + 1e-12
        early |= rA.tau_step < 0
        assert not np.any(differs & early), (k, tk)
    # fraction diverged by the end must be <= fraction with a recorded tau
    assert (np.any(rA.Y[:, -1] != rB.Y[:, -1], axis=1)).sum() <= (~never).sum()


# ------------------------------------------------------------------ randomized junction stress (own ground truth)
def _own_inside(P, X):
    """Own point-in-union: distance to core (point or segment) <= radius."""
    ok = np.zeros(X.shape[0], bool)
    for row in P:
        a, b, r = row[1:4], row[4:7], row[7]
        if row[0] < 0.5:
            d = np.linalg.norm(X - a, axis=1)
        else:
            ab = b - a
            t = np.clip(((X - a) @ ab) / (ab @ ab), 0, 1)
            d = np.linalg.norm(X - (a + t[:, None] * ab), axis=1)
        ok |= d <= r
    return ok


def test_junction_stress_no_tunnelling_no_false_blocks():
    g = M.radial(6.0, 6, 1.0, 40.0, n_est=2000)
    P, ptr, idx = g.prims, g.nbr_ptr, g.nbr_idx
    rng = np.random.default_rng(2026)
    n = 20000
    # start points inside the union, concentrated near the soma/process ring (z ~ sqrt(R^2-r^2) = 5.916)
    ring = rng.uniform(5.3, 6.6, n)
    rho = np.sqrt(rng.random(n)) * 1.15
    ph = rng.uniform(0, 2 * np.pi, n)
    p = np.stack([rho * np.cos(ph), rho * np.sin(ph), ring], 1)
    p = p[_own_inside(P, p)]
    sigma = 0.0775
    q = p + sigma * rng.normal(size=p.shape) * rng.choice([1.0, 3.0, 6.0], p.shape[0])[:, None]
    n_acc_bad = n_block_false = n_acc = n_block = 0
    ns = 161
    ts = np.linspace(0.0, 1.0, ns)[:, None, None]
    pts = p[None] + ts * (q - p)[None]                                  # (ns, m, 3)
    inside_all = _own_inside(P, pts.reshape(-1, 3)).reshape(ns, -1).all(axis=0)
    for i in range(p.shape[0]):
        # current primitive: lowest index containing p (the engine only needs one containing primitive)
        cur = int(np.argmax(_own_inside_each(P, p[i])))
        code, j = engine.step_cell(P, ptr, idx, cur, p[i, 0], p[i, 1], p[i, 2], q[i, 0], q[i, 1], q[i, 2])
        if code >= 2:
            n_acc += 1
            if not inside_all[i]:
                n_acc_bad += 1
        elif code == 1:
            n_block += 1
            if inside_all[i]:
                # coarse sampling can miss thin outside slivers: re-check at 20001 points
                tt = np.linspace(0.0, 1.0, 20001)[:, None]
                if _own_inside(P, p[i] + tt * (q[i] - p[i])).all():
                    n_block_false += 1
    print("junction stress: trials", p.shape[0], "accepted", n_acc, "blocked", n_block,
          "accepted-but-outside", n_acc_bad, "blocked-but-inside", n_block_false)
    assert n_acc_bad == 0
    assert n_block > 0
    assert n_block_false == 0


def _own_inside_each(P, x):
    out = np.zeros(P.shape[0], bool)
    for k, row in enumerate(P):
        a, b, r = row[1:4], row[4:7], row[7]
        if row[0] < 0.5:
            out[k] = np.linalg.norm(x - a) <= r
        else:
            ab = b - a
            t = np.clip(((x - a) @ ab) / (ab @ ab), 0, 1)
            out[k] = np.linalg.norm(x - (a + t * ab)) <= r
    return out


def test_walk_stays_in_union_and_equilibrium_radial():
    g = M.radial(6.0, 6, 1.0, 40.0, n_est=2000)
    n = 4096
    rng = np.random.default_rng(8)
    x0, p0 = G.sample_uniform_in_union(g, n, rng)
    res = engine.run_batch(g.prims, g.nbr_ptr, g.nbr_idx, g.cell_id, g.soma_idx, g.flag, x0, p0, 3.0, 1e-3, 5, 0, "cpu")
    assert _own_inside(g.prims, res.x_final).all()
    assert res.counters["cell_violations"] == 0 and res.counters["outside_violations"] == 0
    # own occupancy of the soma sphere at the end vs V_soma / V_cell (exact uniform stationary distribution)
    frac = (np.linalg.norm(res.x_final, axis=1) <= 6.0).mean()
    f0 = (4 / 3 * np.pi * 216) / 1672.1163643865802
    assert abs(frac - f0) < 4 * np.sqrt(f0 * (1 - f0) / n)
    # no net soma<->process drift in equilibrium (flux symmetry), z-score of the difference of counts
    s2p, p2s = res.counters["soma_to_process"], res.counters["process_to_soma"]
    assert s2p > 100
    assert abs(s2p - p2s) < 5 * np.sqrt(s2p + p2s)
