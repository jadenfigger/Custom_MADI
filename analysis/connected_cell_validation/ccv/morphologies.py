"""Morphology builders (Role 1). numpy only. Every builder returns a validated `Geometry` with rich meta.

Units um. Soma = sphere of radius R_s at the origin. Processes are collinear capsule chains.
"""
from __future__ import annotations

import math

import numpy as np

from . import geometry as G
from .geometry import Geometry, capsule_row, sphere_row

_PI = math.pi
_PHI = (1.0 + math.sqrt(5.0)) / 2.0
N_EST_DEFAULT = 200_000


# ---------------------------------------------------------------------------------------------- directions
def directions(n_p: int) -> np.ndarray:
    """Fixed unit direction sets: 4 tetrahedral, 6 octahedral (+-x,+-y,+-z), 12 icosahedral vertices."""
    if n_p == 4:
        d = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)
    elif n_p == 6:
        d = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    elif n_p == 12:
        v = []
        for s1 in (1, -1):
            for s2 in (1, -1):
                v += [[0, s1 * 1, s2 * _PHI], [s1 * 1, s2 * _PHI, 0], [s2 * _PHI, 0, s1 * 1]]
        d = np.array(v, dtype=np.float64)
    elif n_p == 1:
        d = np.array([[0, 0, 1]], dtype=np.float64)
    else:
        raise ValueError("n_p must be 1, 4, 6 or 12")
    return d / np.linalg.norm(d, axis=1)[:, None]


def _half_sin_min(dirs: np.ndarray) -> float:
    """sin(theta_min/2), theta_min = smallest angle between two directions."""
    if dirs.shape[0] < 2:
        return 1.0
    C = dirs @ dirs.T
    np.fill_diagonal(C, -1.0)
    return math.sqrt((1.0 - C.max()) / 2.0)


def choose_d0(R_s: float, r_p: float, dirs: np.ndarray) -> float:
    """Smallest d0 s.t. the start balls of different processes are >= 0.5 um apart
    (2 d0 sin(theta_min/2) >= 2 r_p + 0.5), the start ball is inside the soma (d0 + r_p <= R_s - 0.05) and
    d0 <= z1 = sqrt(R_s^2 - r_p^2). A 1e-4 um margin keeps the gap strictly above GAP_MIN."""
    s = _half_sin_min(dirs)
    d0 = (2.0 * r_p + G.GAP_MIN) / (2.0 * s) + 1e-4 if dirs.shape[0] > 1 else 0.0
    z1 = math.sqrt(R_s ** 2 - r_p ** 2)
    if d0 + r_p > R_s - 0.05 or d0 > z1:
        raise ValueError(f"no admissible d0 (need {d0:.3f}) for R_s={R_s}, r_p={r_p}")
    return d0


def _perp(u):
    h = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(h, u)
    return e1 / np.linalg.norm(e1)


def _chain_rows(p0, p1, r, seg_len):
    """Equal-split collinear capsule chain from p0 to p1 with segments <= seg_len."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    L = float(np.linalg.norm(p1 - p0))
    n = max(1, int(math.ceil(L / seg_len - 1e-12)))
    pts = [p0 + (p1 - p0) * (k / n) for k in range(n + 1)]
    return [capsule_row(pts[k], pts[k + 1], r) for k in range(n)]


def _axial_chain(u, s_a, s_b, r, seg_len):
    return _chain_rows(np.asarray(u) * s_a, np.asarray(u) * s_b, r, seg_len)


# ---------------------------------------------------------------------------------------------- meta
def _fill_meta(geom: Geometry, meta: dict, exact_spec=None, n_est: int = N_EST_DEFAULT, seed: int = 20261206,
               n_primary=None):
    """Compute V, A (exact if a spec applies, else ownership estimates) and the rich meta."""
    P = geom.prims
    geom.meta.update(meta)
    if exact_spec is not None:
        spec = dict(exact_spec)
        spec["prims_sha256"] = geom.meta["prims_sha256"]
        geom.meta["exact"] = spec
    rng = np.random.default_rng(seed)
    ex = G.exact_volume_area(geom)
    Vp = G.prim_volumes(P)
    is_soma = geom.soma_idx == np.arange(P.shape[0])
    # per-cell volumes
    if ex is not None:
        V, A = ex
        V_se = A_se = 0.0
        spec = geom.meta["exact"]
        if spec["kind"] == "twin":
            cell_vols = [(4.0 / 3.0) * _PI * spec["R"] ** 3] + [
                _PI * r * r * L + (4.0 / 3.0) * _PI * r ** 3 for r, L in spec["fragments"]]
        elif spec["kind"] == "isolated":
            cell_vols = [_PI * r * r * L + (4.0 / 3.0) * _PI * r ** 3 for r, L in spec["fragments"]]
        else:
            cell_vols = [V]
        geom.meta["estimator"] = "exact"
    else:
        val, var = G.volume_by_prim(geom, n_est, rng)
        V, V_se = float(val.sum()), float(np.sqrt(var.sum()))
        A, A_se = G.union_area(geom, n_est, rng)
        nc = int(geom.cell_id.max()) + 1 if P.shape[0] else 0
        cell_vols = [float(val[geom.cell_id == c].sum()) for c in range(nc)]
        geom.meta["estimator"] = f"ownership n={n_est}"
    V_soma = float(Vp[is_soma].sum())
    cap = P[:, 0] > 0.5
    geom.meta.update(
        V_um3=float(V), V_SE=float(V_se), A_um2=float(A), A_SE=float(A_se),
        V_soma_um3=V_soma, V_process_um3=float(V - V_soma),
        process_length_um=float(P[cap, 11].sum()),
        n_cells=int(geom.cell_id.max()) + 1, cell_volumes_um3=[float(x) for x in cell_vols],
        A_over_V=float(A / V), V_AVeq_um3=float((4.0 / 3.0) * _PI * (3.0 * V / A) ** 3),
    )
    if n_primary is not None:
        geom.meta["n_primary"] = int(n_primary)
    return geom


def _build(prims, soma_flags, meta, exact_spec=None, n_est=N_EST_DEFAULT, n_primary=None, flags=None):
    g = Geometry.from_primitives(prims, soma_flags, flags, {})
    G.validate(g)
    return _fill_meta(g, meta, exact_spec, n_est, n_primary=n_primary)


# ---------------------------------------------------------------------------------------------- simple cells
def sphere(R: float, n_est: int = N_EST_DEFAULT) -> Geometry:
    meta = dict(morph=dict(kind="sphere", R=R), topology="sphere", R_s=R, n_primary=0, process_radius_um=0.0,
                d0=None, directions=[])
    return _build([sphere_row((0, 0, 0), R)], [True], meta, dict(kind="sphere", R=R), n_est, n_primary=0)


def isolated_capsules(r: float, ell: float, n: int = 1, n_est: int = N_EST_DEFAULT) -> Geometry:
    """n separate capsules of radius r and length ell (parallel to z, spaced so the gap is 1.0 um)."""
    pitch = 2.0 * r + 1.0
    prims = [capsule_row((i * pitch, 0, 0), (i * pitch, 0, ell), r) for i in range(n)]
    meta = dict(morph=dict(kind="isolated", r=r, ell=ell, n=n), topology="isolated_capsules",
                process_radius_um=r, n_primary=n, d0=None, directions=[[0, 0, 1]] * n)
    return _build(prims, [False] * n, meta, dict(kind="isolated", fragments=[(r, ell)] * n), n_est, n_primary=n)


# ---------------------------------------------------------------------------------------------- radial
def radial(R_s: float, n_p: int, r_p: float, ell_p: float, seg_len: float = 10.0,
           n_est: int = N_EST_DEFAULT) -> Geometry:
    """Soma + n_p straight radial processes; each chain runs from axial d0 to tip = R_s + ell_p."""
    dirs = directions(n_p)
    d0 = choose_d0(R_s, r_p, dirs)
    tip = R_s + ell_p
    prims = [sphere_row((0, 0, 0), R_s)]
    for u in dirs:
        prims += _axial_chain(u, d0, tip, r_p, seg_len)
    soma = [True] + [False] * (len(prims) - 1)
    meta = dict(morph=dict(kind="radial", R_s=R_s, n_p=n_p, r_p=r_p, ell_p=ell_p, seg_len=seg_len),
                topology=f"radial_{n_p}", R_s=R_s, process_radius_um=r_p, d0=float(d0), tip_axial_um=float(tip),
                directions=dirs.tolist(), ell_p=ell_p)
    return _build(prims, soma, meta, dict(kind="radial", R=R_s, r=r_p, d0=d0, tips=[tip] * n_p), n_est,
                  n_primary=n_p)


# ---------------------------------------------------------------------------------------------- branched
def _branched_prims(dirs, radii, L2, L3, angle_deg, seg_len, s_start, s_end):
    """Primary chain axial s_start->s_end then two daughters (L2) and four granddaughters (L3)."""
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)
    rows = []
    for u in dirs:
        e1 = _perp(u)
        e2 = np.cross(u, e1)
        node1 = u * s_end
        rows += _chain_rows(u * s_start, node1, radii[0], seg_len)
        for sg1 in (1.0, -1.0):
            v1 = c * u + sg1 * s * e1
            node2 = node1 + L2 * v1
            rows += _chain_rows(node1, node2, radii[1], seg_len)
            for sg2 in (1.0, -1.0):
                v2 = c * v1 + sg2 * s * e2   # plane (v1, e2): rotated 90 deg w.r.t. generation 1
                node3 = node2 + L3 * v2
                rows += _chain_rows(node2, node3, radii[2], seg_len)
    return rows


def branched(R_s: float = 6.0, n_primary: int = 4, radii=(1.0, 0.8, 0.6), lengths=(14.0, 14.0, 14.0),
             angle_deg: float = 35.0, seg_len: float = 10.0, n_est: int = N_EST_DEFAULT) -> Geometry:
    """Soma + n_primary radial primaries (start d0 inside the soma, end at axial R_s + L1), each bifurcating
    twice (daughters radius radii[1], length L2; granddaughters radii[2], L3; +-angle; planes rotated 90 deg)."""
    if not (radii[0] >= radii[1] >= radii[2]):
        raise ValueError("child radius must not exceed parent radius")
    dirs = directions(n_primary)
    d0 = choose_d0(R_s, radii[0], dirs)
    L1, L2, L3 = lengths
    prims = [sphere_row((0, 0, 0), R_s)] + _branched_prims(dirs, radii, L2, L3, angle_deg, seg_len, d0, R_s + L1)
    soma = [True] + [False] * (len(prims) - 1)
    meta = dict(morph=dict(kind="branched", R_s=R_s, n_primary=n_primary, radii=list(radii),
                           lengths=list(lengths), angle_deg=angle_deg, seg_len=seg_len),
                topology=f"branched_{n_primary}x2x2", R_s=R_s, process_radius_um=radii[0], d0=float(d0),
                directions=dirs.tolist(), radii=list(radii), lengths=list(lengths), angle_deg=angle_deg)
    return _build(prims, soma, meta, None, n_est, n_primary=n_primary)


def branched_matched(R_s: float = 6.0, target_process_volume_um3: float = 754.0, n_primary: int = 4,
                     radii=(1.0, 0.8, 0.6), angle_deg: float = 35.0, tol: float = 0.002,
                     n_est: int = 1_000_000, seg_len: float = 10.0) -> Geometry:
    """branched() with L1 = L2 = L3 = lam chosen so that (union volume - soma volume) = target within tol
    (default 0.2%; contract 0.5%). Uses the exact slope n (pi r1^2 + 2 pi r2^2 + 4 pi r3^2) per unit lam
    (the branch-point corrections are lam-independent) and the ownership estimator for the intercept."""
    slope = n_primary * _PI * (radii[0] ** 2 + 2 * radii[1] ** 2 + 4 * radii[2] ** 2)
    lam = 12.0
    for _ in range(8):
        g = branched(R_s, n_primary, radii, (lam, lam, lam), angle_deg, seg_len, n_est)
        vp = g.meta["V_process_um3"]
        resid = (vp - target_process_volume_um3) / target_process_volume_um3
        if abs(resid) < tol / 4.0 or (abs(resid) < tol and g.meta["V_SE"] / vp < tol / 4.0):
            break
        lam += (target_process_volume_um3 - vp) / slope
    g.meta.update(target_process_volume_um3=float(target_process_volume_um3), match_residual_rel=float(resid),
                  lam_um=float(lam))
    if abs(resid) > tol:
        raise RuntimeError(f"branched_matched did not converge: residual {resid:.4g}")
    return g


# ---------------------------------------------------------------------------------------------- capped twin
def _overlap_p(R, r, d0):
    z1 = math.sqrt(R * R - r * r)
    return ((2.0 / 3.0) * _PI * r ** 3 + _PI * r * r * (z1 - d0)
            + _PI * (R * R * (R - z1) - (R ** 3 - z1 ** 3) / 3.0))


def capped_twin(geom_connected: Geometry, gap: float = 0.5, n_est: int = N_EST_DEFAULT) -> Geometry:
    """Same soma / directions / process radius; every process detached to start `gap` from the soma
    surface (start hemisphere gap away) with its length adjusted so the union volume equals the connected
    cell's. radial: exact (< 1e-12 relative). branched: each primary subtree is translated outward and the
    primary shortened by the soma-overlap volume / (pi r1^2) (exact, as the branch complex is rigid); the
    residual is verified by the ownership estimator and stored in meta['match_residual_rel']."""
    mp = geom_connected.meta.get("morph")
    if not mp or mp["kind"] not in ("radial", "branched"):
        raise ValueError("capped_twin needs a radial or branched geometry built by morphologies")
    R = mp["R_s"]
    seg_len = mp.get("seg_len", 10.0)
    if mp["kind"] == "radial":
        n_p, r = mp["n_p"], mp["r_p"]
        dirs = directions(n_p)
        V_conn = geom_connected.meta["V_um3"]
        V_s = (4.0 / 3.0) * _PI * R ** 3
        v_proc = (V_conn - V_s) / n_p
        Ltw = (v_proc - (4.0 / 3.0) * _PI * r ** 3) / (_PI * r * r)
        if Ltw <= 0:
            raise ValueError("twin process length would be <= 0")
        s0 = R + gap + r
        prims = [sphere_row((0, 0, 0), R)]
        for u in dirs:
            prims += _axial_chain(u, s0, s0 + Ltw, r, seg_len)
        soma = [True] + [False] * (len(prims) - 1)
        meta = dict(morph=dict(kind="radial_twin", R_s=R, n_p=n_p, r_p=r, gap=gap, seg_len=seg_len),
                    topology=f"capped_twin_radial_{n_p}", R_s=R, process_radius_um=r,
                    d0=float(s0), directions=dirs.tolist(), twin_gap_um=gap, twin_fragment_length_um=float(Ltw))
        g = _build(prims, soma, meta, dict(kind="twin", R=R, fragments=[(r, Ltw)] * n_p), n_est, n_primary=n_p)
        g.meta["match_residual_rel"] = float((g.meta["V_um3"] - V_conn) / V_conn)
        return g
    # branched
    radii = mp["radii"]
    L1, L2, L3 = mp["lengths"]
    n_p = mp["n_primary"]
    dirs = directions(n_p)
    d0 = geom_connected.meta["d0"]
    r1 = radii[0]
    Lp = R + L1 - d0
    Lp_tw = Lp - _overlap_p(R, r1, d0) / (_PI * r1 * r1)
    if Lp_tw <= 0:
        raise ValueError("twin primary length would be <= 0")
    s0 = R + gap + r1
    prims = [sphere_row((0, 0, 0), R)] + _branched_prims(dirs, radii, L2, L3, mp["angle_deg"], seg_len, s0,
                                                          s0 + Lp_tw)
    soma = [True] + [False] * (len(prims) - 1)
    meta = dict(morph=dict(kind="branched_twin", R_s=R, gap=gap), topology=f"capped_twin_branched_{n_p}x2x2",
                R_s=R, process_radius_um=r1, d0=float(s0), directions=dirs.tolist(), twin_gap_um=gap,
                twin_primary_length_um=float(Lp_tw))
    g = _build(prims, soma, meta, None, n_est, n_primary=n_p)
    V_conn = geom_connected.meta["V_um3"]
    res = (g.meta["V_um3"] - V_conn) / V_conn
    g.meta["match_residual_rel"] = float(res)
    g.meta["match_residual_SE_rel"] = float(np.hypot(g.meta["V_SE"], geom_connected.meta["V_SE"]) / V_conn)
    if abs(res) > 0.002 + 3 * g.meta["match_residual_SE_rel"]:
        raise RuntimeError(f"branched twin volume mismatch {res:.4g}")
    return g


# ---------------------------------------------------------------------------------------------- locality pairs
def _compute_flags(gA: Geometry, gB: Geometry, n_shared: int):
    """flag rule of INTERFACES section 5. Returns (flagA, flagB)."""
    PA, PB = gA.prims, gB.prims
    if not np.array_equal(PA[:n_shared], PB[:n_shared]):
        raise AssertionError("shared prefix rows differ")

    def rows(g, i):
        return {PA_or_B_key(g.prims[j]) for j in g.neighbors(i)}

    def PA_or_B_key(row):
        return tuple(row.tolist())

    fA = np.ones(PA.shape[0], dtype=np.int8)
    fB = np.ones(PB.shape[0], dtype=np.int8)
    for i in range(n_shared):
        f = 1 if rows(gA, i) != rows(gB, i) else 0
        fA[i] = f
        fB[i] = f
    return fA, fB


def _axial_extent(P, idx, u):
    """(min, max) axial coordinate (along u from the origin) of the union of primitives idx."""
    lo, hi = np.inf, -np.inf
    for i in idx:
        r = P[i, 7]
        a, b = P[i, 1:4] @ u, P[i, 4:7] @ u
        lo = min(lo, min(a, b) - r)
        hi = max(hi, max(a, b) + r)
    return float(lo), float(hi)


def locality_pair(variant: str, d_enc: float, R_s: float = 6.0, r_p: float = 1.0, n_p: int = 4,
                  probe_len=None, flag_len: float = 0.5, window_len: float = 2.0, other_len: float = 40.0,
                  seg_len: float = 10.0, n_est: int = 100_000, D=None):
    """Build (geom_A, geom_B, region) per INTERFACES section 5. See meta['locality'] for the bookkeeping.

    Process 0 (direction dirs[0]) is the probe; the other n_p-1 processes are radial chains of length
    `other_len`. Shared primitives come first (same rows, order, indices) in both geometries; the
    differing ones come last. Flags follow the neighbour-set rule and are computed, not assumed;
    `d_enc` is measured against the actual flagged set (INTERFACES section 5), see meta['locality'].
    min segment length near the change is max(2, 2 r_p + 1) um (shorter non-adjacent segments would
    violate the 0.5 um gap rule). `D` is accepted and ignored (geometry is D independent).
    variant 'extent': window start s0 = R_s + 20; the probe ends in the flagged capsule(s) at X_end; B
    continues 100 um then bifurcates twice (radius 0.8, 0.6; 30 um each).
    variant 'connectivity': A = probe joined to the soma; B = probe detached, starting at R_s+0.5+r_p;
    the window is distal of the flagged region by d_enc (near edge) and the probe continues >= 3 (d_enc +
    window_len) beyond the window.
    `probe_len` (connectivity only): total axial tip R_s + probe_len if larger than the minimum."""
    if variant not in ("extent", "connectivity"):
        raise ValueError("variant must be 'extent' or 'connectivity'")
    dirs = directions(n_p)
    d0 = choose_d0(R_s, r_p, dirs)
    u = dirs[0]
    Lmin = max(2.0, 2.0 * r_p + 1.0)
    others = []
    for v in dirs[1:]:
        others += _axial_chain(v, d0, R_s + other_len, r_p, seg_len)
    base = [sphere_row((0, 0, 0), R_s)] + others
    n_base = len(base)

    def build(X):
        """Return (A prims, B prims, n_shared) for the layout parameter X."""
        if variant == "extent":
            X_P0 = X - flag_len - Lmin
            probe = _axial_chain(u, d0, X_P0, r_p, seg_len) + [
                capsule_row(u * X_P0, u * (X_P0 + Lmin), r_p), capsule_row(u * (X - flag_len), u * X, r_p)]
            shared = base + probe
            e1 = _perp(u)
            e2 = np.cross(u, e1)
            th = math.radians(35.0)
            c, s = math.cos(th), math.sin(th)
            extra = _chain_rows(u * X, u * (X + 100.0), r_p, seg_len)
            node1 = u * (X + 100.0)
            for sg1 in (1.0, -1.0):
                v1 = c * u + sg1 * s * e1
                node2 = node1 + 30.0 * v1
                extra += _chain_rows(node1, node2, 0.8, seg_len)
                for sg2 in (1.0, -1.0):
                    v2 = c * v1 + sg2 * s * e2
                    extra += _chain_rows(node2, node2 + 30.0 * v2, 0.6, seg_len)
            return shared, shared + extra, len(shared), None
        # connectivity: X = tip axial coordinate of the probe
        X_c = R_s + G.GAP_MIN + r_p + Lmin
        sA = capsule_row(u * X_c, u * (X_c + flag_len), r_p)
        sN = capsule_row(u * (X_c + flag_len), u * (X_c + flag_len + Lmin), r_p)
        rest = _axial_chain(u, X_c + flag_len + Lmin, X, r_p, seg_len)
        shared = base + [sA, sN] + rest
        A_only = _axial_chain(u, d0, X_c, r_p, seg_len)
        B_only = [capsule_row(u * (R_s + G.GAP_MIN + r_p), u * X_c, r_p)]
        return shared + A_only, shared + B_only, len(shared), X_c

    def make(X):
        pa, pb, ns, X_c = build(X)
        sf = lambda p: [True] + [False] * (len(p) - 1)
        gA = Geometry.from_primitives(pa, sf(pa), None, {})
        gB = Geometry.from_primitives(pb, sf(pb), None, {})
        G.validate(gA)
        G.validate(gB)
        fA, fB = _compute_flags(gA, gB, ns)
        gA.flag[:] = fA
        gB.flag[:] = fB
        return gA, gB, ns, X_c

    if variant == "extent":
        s0 = R_s + 20.0
        s1 = s0 + window_len
        X0 = R_s + 60.0
        gA, gB, ns, _ = make(X0)
        flagged = [i for i in range(ns) if gA.flag[i]]
        xf0, _ = _axial_extent(gA.prims, flagged, u)
        X = X0 + (s1 + d_enc - xf0)
        if X - flag_len - Lmin - d0 < 2.0 * Lmin:
            raise ValueError("d_enc too small for the extent layout")
        gA, gB, ns, X_c = make(X)
        flagged = [i for i in range(ns) if gA.flag[i]]
        xf, _ = _axial_extent(gA.prims, flagged, u)
        assert abs(xf - (s1 + d_enc)) < 1e-9
    else:
        gA, gB, ns, _ = make(R_s + 60.0)
        flagged = [i for i in range(ns) if gA.flag[i]]
        _, xf_hi = _axial_extent(gA.prims, flagged, u)
        s0 = xf_hi + d_enc
        s1 = s0 + window_len
        X = s1 + 3.0 * (d_enc + window_len)
        if probe_len is not None:
            X = max(X, R_s + probe_len)
        gA, gB, ns, X_c = make(X)
        flagged = [i for i in range(ns) if gA.flag[i]]
        _, xf = _axial_extent(gA.prims, flagged, u)
        assert abs(xf - (s0 - d_enc)) < 1e-9
    # the window must sit in unflagged primitives and clear of every non-probe structure
    if s0 < R_s + 5.0:
        raise ValueError("window overlaps the soma neighbourhood")
    region = dict(kind="capsule_window", a=(0.0, 0.0, 0.0), u=tuple(float(x) for x in u), s0=float(s0),
                  s1=float(s1), r=float(r_p))
    tag = dict(variant=variant, d_enc=float(d_enc), n_shared=int(ns), n_flagged_shared=int(len(flagged)),
               flagged_shared_idx=[int(i) for i in flagged], window=[float(s0), float(s1)],
               probe_tip_axial=float(X), flag_len=float(flag_len), window_len=float(window_len))
    for name, g in (("A", gA), ("B", gB)):
        meta = dict(morph=dict(kind="locality", variant=variant, side=name), topology=f"locality_{variant}_{name}",
                    R_s=R_s, process_radius_um=r_p, d0=float(d0), directions=dirs.tolist(), locality=dict(tag),
                    n_flagged=int(g.flag.sum()))
        _fill_meta(g, meta, None, n_est, n_primary=n_p)
    extra = gB.meta["V_um3"] - gA.meta["V_um3"]
    extra_se = float(np.hypot(gA.meta["V_SE"], gB.meta["V_SE"]))
    for g in (gA, gB):
        g.meta["locality"]["B_minus_A_volume_um3"] = float(extra)
        g.meta["locality"]["B_minus_A_volume_SE"] = extra_se
    return gA, gB, region
