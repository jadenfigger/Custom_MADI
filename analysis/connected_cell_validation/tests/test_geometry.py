"""Tests for ccv.geometry and ccv.morphologies (Role 1)."""
import math
import os
import sys

import numpy as np
import pytest
from numba import njit
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ccv import geometry as G  # noqa: E402
from ccv import morphologies as M  # noqa: E402
from ccv.geometry import capsule_row, sphere_row  # noqa: E402


# ---- njit wrappers prove njit compatibility (scalars + P only) --------------------------------
@njit
def _w_inside(P, i, x, y, z):
    return G.inside_prim(P, i, x, y, z)


@njit
def _w_seg(P, i, px, py, pz, dx, dy, dz):
    h, t0, t1 = G.seg_interval(P, i, px, py, pz, dx, dy, dz)
    return h, t0, t1


@njit
def _w_soma(P, s, x, y, z):
    return G.point_in_soma(P, s, x, y, z)


@pytest.fixture(scope="module")
def rad4():
    return M.radial(6.0, 4, 1.0, 20.0, n_est=50_000)


@pytest.fixture(scope="module")
def pair_extent():
    return M.locality_pair("extent", 8.0, n_est=40_000)


def _union_cover(P, p, d, eps=1e-12):
    """Exact union coverage of the segment from the per-primitive intervals. Returns (covered, uncovered_len)."""
    iv = []
    for i in range(P.shape[0]):
        h, t0, t1 = _w_seg(P, i, p[0], p[1], p[2], d[0], d[1], d[2])
        if h:
            iv.append((t0, t1))
    iv.sort()
    pos = 0.0
    unc = 0.0
    for a, b in iv:
        if a > pos + eps:
            unc += a - pos
        pos = max(pos, b)
    if pos < 1.0 - eps:
        unc += 1.0 - pos
    return unc <= 1e-9, unc


def test_inside_and_seg_interval_vs_brute(rad4, pair_extent):
    rng = np.random.default_rng(1)
    for geom in (rad4, pair_extent[1]):
        P = geom.prims
        # points: njit vs brute
        X = rng.uniform(-9, 9, size=(3000, 3)) + 0.0
        Xs, _ = G.sample_uniform_in_union(geom, 1500, rng)
        X = np.vstack([X, Xs + 0.8 * rng.standard_normal(Xs.shape)])
        br = G.inside_union_brute(P, X)
        nj = np.array([any(_w_inside(P, i, *x) for i in range(P.shape[0])) for x in X])
        direct = np.array([any(G.inside_prim(P, i, *x) for i in range(P.shape[0])) for x in X[:300]])
        assert np.array_equal(br, nj) and np.array_equal(br[:300], direct)
        # segments near boundaries / junctions / branch points
        n_cov = 0
        n_unc = 0
        for k in range(120):
            base, own = G.sample_uniform_in_union(geom, 1, rng)
            p = base[0] + (0.7 * rng.standard_normal(3) if k % 2 else 0.0)
            d = rng.standard_normal(3)
            d *= rng.uniform(0.05, 5.0) / np.linalg.norm(d)
            t = np.linspace(0, 1, 2000)
            pts = p + t[:, None] * d
            dense_all = bool(G.inside_union_brute(P, pts, eps=1e-9).all())
            covered, unc = _union_cover(P, p, d)
            if covered:
                n_cov += 1
                assert dense_all
            elif unc > 2.0 / 1999 + 1e-9:
                n_unc += 1
                assert not dense_all
            # per-primitive interval versus dense points
            for i in range(P.shape[0]):
                h, t0, t1 = _w_seg(P, i, *p, *d)
                one = P[i:i + 1]
                ins = G.inside_union_brute(one, pts, eps=0.0)
                exp = (t >= t0) & (t <= t1) if h else np.zeros_like(ins)
                bad = exp != ins
                if bad.any():
                    tb = t[bad]
                    ends = np.array([t0, t1]) if h else np.array([-9.0])
                    assert np.all(np.min(np.abs(tb[:, None] - ends[None, :]), axis=1) < 2e-9), (i, h, t0, t1)
        assert n_cov > 15 and n_unc > 15  # both outcomes were exercised


def test_seg_interval_degenerate():
    P = G._normalize_rows([capsule_row((0, 0, 0), (0, 0, 10), 1.0), sphere_row((0, 0, 0), 2.0)])
    h, t0, t1 = _w_seg(P, 0, 0.0, 0.0, -5.0, 0.0, 0.0, 20.0)     # parallel to the axis, through the caps
    assert h and abs(t0 - 0.2) < 1e-12 and abs(t1 - 0.8) < 1e-12  # z from -1 to 11
    h, t0, t1 = _w_seg(P, 0, 0.5, 0.0, 3.0, 0.0, 0.0, 0.0)       # zero-length segment inside
    assert h and t0 == 0.0 and t1 == 1.0
    h, t0, t1 = _w_seg(P, 0, 2.0, 0.0, 3.0, 0.0, 0.0, 0.0)       # zero-length segment outside
    assert not h
    h, t0, t1 = _w_seg(P, 0, 1.0, 0.0, -20.0, 0.0, 0.0, 40.0)     # tangent line to the cylinder
    assert np.isfinite(t0) and np.isfinite(t1)
    h, t0, t1 = _w_seg(P, 0, 0.0, -3.0, 5.0, 0.0, 6.0, 0.0)       # perpendicular through the body
    assert h and abs(t0 - 1.0 / 3.0) < 1e-12 and abs(t1 - 2.0 / 3.0) < 1e-12
    assert _w_soma(P, 1, 1.0, 1.0, 0.0) and not _w_soma(P, 1, 2.0, 1.0, 0.0) and not _w_soma(P, -1, 0.0, 0.0, 0.0)


def test_seg_seg_distance_exact():
    rng = np.random.default_rng(5)
    for k in range(200):
        a = rng.uniform(-3, 3, (4, 3))
        if k % 10 == 0:
            a[1] = a[0] + (a[3] - a[2]) * rng.uniform(0.5, 2)   # parallel segments
            a[1] = a[0] + 2.0 * (a[3] - a[2])
        if k % 17 == 0:
            a[1] = a[0]   # degenerate point
        s = np.linspace(0, 1, 301)
        A = a[0] + s[:, None] * (a[1] - a[0])
        B = a[2] + s[:, None] * (a[3] - a[2])
        dd = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min()
        ex = math.sqrt(G._seg_seg_dist2(*a.ravel()))
        assert ex <= dd + 1e-9 and ex >= dd - 0.03 * (1 + np.linalg.norm(a[1] - a[0]) + np.linalg.norm(a[3] - a[2]))


def test_validate_rules():
    def mk(rows, soma=None):
        g = G.Geometry.from_primitives(rows, soma)
        return g
    # gap < 0.5 between non-overlapping capsules
    g = mk([capsule_row((0, 0, 0), (0, 0, 5), 1.0), capsule_row((2.3, 0, 0), (2.3, 0, 5), 1.0)])
    with pytest.raises(ValueError):
        G.validate(g)
    g = mk([capsule_row((0, 0, 0), (0, 0, 5), 1.0), capsule_row((2.6, 0, 0), (2.6, 0, 5), 1.0)])
    G.validate(g)
    assert abs(g.meta["gap_min"] - 0.6) < 1e-12
    with pytest.raises(ValueError):   # capsule overlapping a sphere with r >= R
        G.validate(mk([sphere_row((0, 0, 0), 1.0), capsule_row((0, 0, 0), (0, 0, 5), 1.0)], [True, False]))
    with pytest.raises(ValueError):   # L <= 0
        G.validate(mk([capsule_row((0, 0, 0), (0, 0, 0), 1.0)]))
    with pytest.raises(ValueError):   # r <= 0
        G.validate(mk([sphere_row((0, 0, 0), 0.0)]))
    # sphere-capsule gap below 0.5 (5.3 - 3 - 1 = 1.3 passes, 4.4 - 3 - 1 = 0.4 raises)
    with pytest.raises(ValueError):
        G.validate(mk([sphere_row((0, 0, 0), 3.0), capsule_row((4.4, 0, 0), (4.4, 0, 4), 1.0)], [True, False]))


def test_validate_sphere_capsule_gap_value():
    g = G.Geometry.from_primitives([sphere_row((0, 0, 0), 3.0), capsule_row((5.2, 0, 0), (5.2, 0, 4), 1.0)],
                                   [True, False])
    G.validate(g)
    assert abs(g.meta["gap_min"] - 1.2) < 1e-12


def test_csr_cells_and_soma(rad4):
    g = rad4
    assert g.cell_id.max() == 0 and np.all(g.soma_idx == 0) and g.nbr_ptr[-1] == g.nbr_idx.size
    for i in range(g.n_prim):
        for j in g.neighbors(i):
            assert i in g.neighbors(j)
    assert g.meta["prims_sha256"] and g.meta["gap_min"] >= 0.5 - 1e-9
    tw = M.capped_twin(g)
    assert tw.cell_id.max() + 1 == 1 + 4 and tw.meta["n_cells"] == 5
    assert np.all(tw.soma_idx[tw.cell_id > 0] == -1)


def test_uniform_sampling_chi_square(rad4):
    g = rad4
    rng = np.random.default_rng(11)
    n = 65536
    X, own = G.sample_uniform_in_union(g, n, rng)
    assert G.inside_union_brute(g.prims, X, eps=1e-9).all()
    for k in range(0, n, 997):
        assert G.inside_prim(g.prims, own[k], *X[k]) or G.inside_prim(g.prims, own[k], *(X[k] * (1 - 1e-12)))
    R, r, tip = 6.0, 1.0, 26.0
    u = np.array(M.directions(4)[0])
    s = X @ u
    perp = np.linalg.norm(X - s[:, None] * u, axis=1)
    V = g.meta["V_um3"]
    bins = [(10, 13), (13, 16), (16, 19), (19, 22), (22, 25)]
    probs = [math.pi * r * r * (b - a) / V for a, b in bins]
    in_soma = np.linalg.norm(X, axis=1) <= R
    obs = [int(np.sum((s >= a) & (s < b) & (perp <= r))) for a, b in bins]
    obs.append(int(in_soma.sum()))
    probs.append(4.0 / 3.0 * math.pi * R ** 3 / V)
    obs.append(n - sum(obs))
    probs.append(1.0 - sum(probs))
    exp = np.array(probs) * n
    chi2 = float(((np.array(obs) - exp) ** 2 / exp).sum())
    assert stats.chi2.sf(chi2, len(obs) - 1) > 1e-4, (obs, exp)
    # sphere octants
    sp = M.sphere(5.0, n_est=10_000)
    Xs, _ = G.sample_uniform_in_union(sp, 40000, rng)
    code = (Xs[:, 0] > 0) * 4 + (Xs[:, 1] > 0) * 2 + (Xs[:, 2] > 0)
    cnt = np.bincount(code, minlength=8)
    assert stats.chi2.sf(((cnt - 5000.0) ** 2 / 5000.0).sum(), 7) > 1e-4
    # capsule-only: axial slabs of an isolated capsule incl. hemispherical ends
    cp = M.isolated_capsules(1.0, 6.0, 1, n_est=10_000)
    Xc, _ = G.sample_uniform_in_union(cp, 60000, rng)
    z = Xc[:, 2]
    e = np.linspace(-1.0, 7.0, 5)
    cnt = np.histogram(z, e)[0]
    def vol_below(zz):  # volume of the capsule with z <= zz, r=1, L=6
        zz = np.clip(zz, -1, 7)
        if zz <= 0:
            return math.pi * (zz + 1) ** 2 * (1 - (zz + 1) / 3)
        if zz <= 6:
            return 2.0 * math.pi / 3 + math.pi * zz
        h = 7 - zz
        return 2.0 * math.pi / 3 + 6 * math.pi + 2.0 * math.pi / 3 - math.pi * h ** 2 * (1 - h / 3)
    ex = np.diff([vol_below(x) for x in e]) / cp.meta["V_um3"] * 60000
    assert stats.chi2.sf(((cnt - ex) ** 2 / ex).sum(), 3) > 1e-4


def test_region_sampling(rad4):
    g = rad4
    rng = np.random.default_rng(3)
    u = M.directions(4)[0]
    reg = dict(kind="capsule_window", a=(0, 0, 0), u=tuple(u), s0=12.0, s1=14.0, r=1.0)
    X, own = G.sample_uniform_in_region(g, reg, 20000, rng)
    s = X @ u
    assert s.min() >= 12 - 1e-9 and s.max() <= 14 + 1e-9
    assert np.linalg.norm(X - s[:, None] * u, axis=1).max() <= 1 + 1e-9
    assert G.inside_union_brute(g.prims, X, eps=1e-9).all()
    assert abs(np.mean(s) - 13.0) < 0.03
    # sub-window of the soma region: the window straddling the soma surface is clipped to the union
    reg2 = dict(kind="capsule_window", a=(0, 0, 0), u=tuple(u), s0=4.0, s1=8.0, r=2.0)
    X2, _ = G.sample_uniform_in_region(g, reg2, 5000, rng)
    assert G.inside_union_brute(g.prims, X2, eps=1e-9).all()


@pytest.mark.parametrize("args", [(6.0, 6, 1.0, 40.0), (6.0, 12, 0.5, 80.0)])
def test_exact_vs_ownership_radial(args):
    g = M.radial(*args, n_est=20_000)
    V, A = G.exact_volume_area(g)
    rng = np.random.default_rng(7)
    Ve, Vse = G.union_volume(g, 300_000, rng)
    Ae, Ase = G.union_area(g, 300_000, rng)
    assert abs(Ve - V) <= 3 * Vse and abs(Ve - V) / V < 2e-3
    assert abs(Ae - A) <= 3 * Ase and abs(Ae - A) / A < 2e-3
    assert g.meta["estimator"] == "exact" and g.meta["d0"] > 0


def test_exact_other_kinds():
    rng = np.random.default_rng(9)
    for g in (M.sphere(5.0, 1000), M.isolated_capsules(0.7, 12.0, 3, 1000)):
        V, A = G.exact_volume_area(g)
        Ve, Vse = G.union_volume(g, 200_000, rng)
        Ae, Ase = G.union_area(g, 200_000, rng)
        assert abs(Ve - V) <= 3 * Vse + 1e-9 and abs(Ae - A) <= 3 * Ase + 1e-9
    assert M.isolated_capsules(1.0, 10.0, 3, 1000).meta["n_cells"] == 3
    # unknown structure -> None
    b = M.branched(6.0, 4, lengths=(8, 8, 8), n_est=5000)
    assert G.exact_volume_area(b) is None


def test_capped_twin_volume():
    for args in [(6.0, 6, 1.0, 40.0), (6.0, 12, 0.5, 80.0), (6.0, 4, 1.0, 30.0)]:
        c = M.radial(*args, n_est=5000)
        t = M.capped_twin(c, n_est=5000)
        Vc, _ = G.exact_volume_area(c)
        Vt, At = G.exact_volume_area(t)
        assert abs(Vt - Vc) / Vc < 1e-6 and abs(t.meta["match_residual_rel"]) < 1e-6
        assert t.meta["gap_min"] >= 0.5 - 1e-9 and t.meta["n_cells"] == 1 + args[1]
        rng = np.random.default_rng(2)
        Ve, Vse = G.union_volume(t, 200_000, rng)
        Ae, Ase = G.union_area(t, 200_000, rng)
        assert abs(Ve - Vt) <= 3 * Vse and abs(Ae - At) <= 3 * Ase
        assert At > G.exact_volume_area(c)[1]   # detached ends add surface


def test_branched_matched_and_twin():
    b = M.branched_matched(6.0, 754.0, n_est=600_000)
    assert abs(b.meta["V_process_um3"] / 754.0 - 1.0) < 0.005
    assert b.meta["gap_min"] >= 0.5 - 1e-9 and b.meta["n_primary"] == 4
    # radii ordering rule
    with pytest.raises(ValueError):
        M.branched(6.0, 4, radii=(1.0, 1.2, 0.6))
    t = M.capped_twin(b, n_est=600_000)
    assert abs(t.meta["match_residual_rel"]) < 0.002 + 3 * t.meta["match_residual_SE_rel"]
    assert t.meta["n_cells"] == 1 + 4 and t.meta["gap_min"] >= 0.5 - 1e-9
    # independent volume from a fresh estimator
    rng = np.random.default_rng(99)
    Vb, sb = G.union_volume(b, 400_000, rng)
    Vt, st = G.union_volume(t, 400_000, rng)
    assert abs(Vt - Vb) < 4 * math.hypot(sb, st) + 0.001 * Vb
    # branched meta complete
    for k in ("V_um3", "V_SE", "A_um2", "A_SE", "V_soma_um3", "V_process_um3", "process_radius_um",
              "process_length_um", "n_primary", "topology", "n_cells", "cell_volumes_um3", "d0", "directions",
              "gap_min", "A_over_V", "V_AVeq_um3", "prims_sha256"):
        assert k in b.meta, k


def _neigh_rows(g, i):
    return {tuple(g.prims[j]) for j in g.neighbors(i)}


@pytest.mark.parametrize("variant", ["extent", "connectivity"])
@pytest.mark.parametrize("d_enc", [2.0, 12.0, 30.0])
def test_locality_pair_invariants(variant, d_enc):
    A, B, reg = M.locality_pair(variant, d_enc, n_est=20_000)
    ns = A.meta["locality"]["n_shared"]
    assert np.array_equal(A.prims[:ns], B.prims[:ns])             # identical rows, order, indices
    assert np.array_equal(A.flag[:ns], B.flag[:ns])
    assert np.all(A.flag[ns:] == 1) and np.all(B.flag[ns:] == 1)  # non-shared all flagged
    for i in range(ns):                                           # flagged iff neighbour set differs
        assert bool(A.flag[i]) == (_neigh_rows(A, i) != _neigh_rows(B, i))
    for g in (A, B):
        assert g.meta["gap_min"] >= 0.5 - 1e-9
    # window lies in unflagged primitives, inside the union, with d_enc to the first flagged ball
    rng = np.random.default_rng(4)
    for g in (A, B):
        X, own = G.sample_uniform_in_region(g, reg, 4000, rng)
        m = np.empty(X.shape[0], dtype=np.int64)
        G.count_containing(g.prims, X, m)
        assert np.all(g.flag[own] == 0)
        for j in np.nonzero(g.flag)[0]:   # no flagged primitive contains any window point
            assert not G.inside_union_brute(g.prims[j:j + 1], X).any()
    u = np.array(reg["u"])
    fl = np.nonzero(A.flag[:ns])[0]
    lo, hi = M._axial_extent(A.prims, fl, u)
    if variant == "extent":
        assert abs(lo - (reg["s1"] + d_enc)) < 1e-9
    else:
        assert abs(hi - (reg["s0"] - d_enc)) < 1e-9
    assert reg["s1"] - reg["s0"] == pytest.approx(2.0) and reg["s0"] >= 6.0 + 5.0
    # window >= 5 um from non-probe structure (other processes, soma)
    probe_dir = u
    other = [i for i in range(A.n_prim) if A.prims[i, 0] > 0.5 and
             not np.allclose(np.cross(A.prims[i, 8:11], probe_dir), 0.0, atol=1e-9)]
    # distance from window axis segment to other-process capsules
    for i in other:
        a_, b_ = np.array(reg["a"]) + reg["s0"] * u, np.array(reg["a"]) + reg["s1"] * u
        gap = math.sqrt(G._seg_seg_dist2(*a_, *b_, *A.prims[i, 1:4], *A.prims[i, 4:7])) - 1.0 - A.prims[i, 7]
        assert gap >= 5.0
    if variant == "connectivity":
        assert A.meta["n_cells"] == 1 and B.meta["n_cells"] == 2
        assert reg["s1"] - (A.meta["locality"]["probe_tip_axial"]) <= -3 * (d_enc + 2.0) + 1e-9
    else:
        assert A.meta["n_cells"] == 1 and B.meta["n_cells"] == 1
        assert A.meta["locality"]["B_minus_A_volume_um3"] > 300


def test_njit_exact_agree_with_python_dense():
    P = G._normalize_rows([capsule_row((0, 0, 0), (3, 1, 2), 0.8)])
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 5, (500, 3))
    a = np.array([_w_inside(P, 0, *x) for x in X])
    assert np.array_equal(a, G.inside_union_brute(P, X))
