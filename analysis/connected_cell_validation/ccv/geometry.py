"""Connected-cell geometry: sphere/capsule primitives, union tests, sampling, exact references.

Role 1 (geometry) module. numpy + numba only (no scipy). Units: um.

Primitive row layout (float64, 12 columns):
    [type, ax, ay, az, bx, by, bz, r, ux, uy, uz, L]
type 0 = sphere (centre a, radius r; b = a, u = 0, L = 0);
type 1 = capsule = {x : dist(x, segment a->b) <= r}, u = (b - a)/L, L = |b - a| > 0.

The njit functions (`inside_prim`, `seg_interval`, `point_in_soma`, ...) take scalar arguments plus the
2-D array ``P`` only, allocate nothing and never raise, so they can be called from numba CPU kernels and
from numba.cuda kernels alike.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit

GAP_MIN = 0.5          # um, minimum gap between non-overlapping primitives
_GAP_TOL = 1e-9        # numerical slack on the gap test
SPHERE = 0
CAPSULE = 1
_PI = math.pi


# =============================================================================================
# njit scalar kernels
# =============================================================================================
@njit
def _dist2_core(P, i, x, y, z):
    """Squared distance from (x,y,z) to the core of primitive i (sphere centre / capsule segment)."""
    px = x - P[i, 1]
    py = y - P[i, 2]
    pz = z - P[i, 3]
    if P[i, 0] < 0.5:
        return px * px + py * py + pz * pz
    ux = P[i, 8]
    uy = P[i, 9]
    uz = P[i, 10]
    L = P[i, 11]
    s = px * ux + py * uy + pz * uz
    if s < 0.0:
        s = 0.0
    elif s > L:
        s = L
    qx = px - s * ux
    qy = py - s * uy
    qz = pz - s * uz
    return qx * qx + qy * qy + qz * qz


@njit
def inside_prim(P, i, x, y, z):
    """Closed-set membership of point in primitive i."""
    r = P[i, 7]
    return _dist2_core(P, i, x, y, z) <= r * r


@njit
def inside_prim_strict(P, i, x, y, z):
    """Strict interior membership (distance < r - 1e-9)."""
    r = P[i, 7]
    return _dist2_core(P, i, x, y, z) < r * r - 1e-9


@njit
def point_in_soma(P, soma_i, x, y, z):
    """True iff soma_i >= 0 and the point lies in that soma sphere (closed)."""
    if soma_i < 0:
        return False
    return inside_prim(P, soma_i, x, y, z)


@njit
def _quad_interval(A, B, C):
    """t in [0,1] with A t^2 + 2 B t + C <= 0 (A >= 0). Returns (has, t0, t1)."""
    if A <= 1e-18:
        if C <= 0.0:
            return True, 0.0, 1.0
        return False, 0.0, 0.0
    disc = B * B - A * C
    if disc < 0.0:
        return False, 0.0, 0.0
    sq = math.sqrt(disc)
    lo = (-B - sq) / A
    hi = (-B + sq) / A
    if lo < 0.0:
        lo = 0.0
    if hi > 1.0:
        hi = 1.0
    if lo > hi:
        return False, 0.0, 0.0
    return True, lo, hi


@njit
def _ball_interval(px, py, pz, dx, dy, dz, cx, cy, cz, r):
    wx = px - cx
    wy = py - cy
    wz = pz - cz
    return _quad_interval(dx * dx + dy * dy + dz * dz, wx * dx + wy * dy + wz * dz,
                          wx * wx + wy * wy + wz * wz - r * r)


@njit
def seg_interval(P, i, px, py, pz, dx, dy, dz):
    """Parameter interval of the segment p + t d, t in [0,1], that lies inside primitive i.

    Returns (has, t0, t1). The primitive is convex, so the intersection is one interval. For a capsule
    it is the hull of the intervals of the finite flat cylinder body (cylinder AND slab 0<=s<=L) and of
    the two end balls (the union of those three convex pieces is the convex capsule)."""
    r = P[i, 7]
    if P[i, 0] < 0.5:
        return _ball_interval(px, py, pz, dx, dy, dz, P[i, 1], P[i, 2], P[i, 3], r)
    ax = P[i, 1]
    ay = P[i, 2]
    az = P[i, 3]
    ux = P[i, 8]
    uy = P[i, 9]
    uz = P[i, 10]
    L = P[i, 11]
    has = False
    lo = 1e300
    hi = -1e300
    # end ball a
    h, t0, t1 = _ball_interval(px, py, pz, dx, dy, dz, ax, ay, az, r)
    if h:
        has = True
        if t0 < lo:
            lo = t0
        if t1 > hi:
            hi = t1
    # end ball b
    h, t0, t1 = _ball_interval(px, py, pz, dx, dy, dz, P[i, 4], P[i, 5], P[i, 6], r)
    if h:
        has = True
        if t0 < lo:
            lo = t0
        if t1 > hi:
            hi = t1
    # cylinder body
    wx = px - ax
    wy = py - ay
    wz = pz - az
    s0 = wx * ux + wy * uy + wz * uz
    sd = dx * ux + dy * uy + dz * uz
    slab_ok = True
    ta = 0.0
    tb = 1.0
    if abs(sd) > 1e-300:
        ta = (0.0 - s0) / sd
        tb = (L - s0) / sd
        if ta > tb:
            tmp = ta
            ta = tb
            tb = tmp
    else:
        if s0 < 0.0 or s0 > L:
            slab_ok = False
    if slab_ok:
        w0x = wx - s0 * ux
        w0y = wy - s0 * uy
        w0z = wz - s0 * uz
        vx = dx - sd * ux
        vy = dy - sd * uy
        vz = dz - sd * uz
        h, t0, t1 = _quad_interval(vx * vx + vy * vy + vz * vz, w0x * vx + w0y * vy + w0z * vz,
                                   w0x * w0x + w0y * w0y + w0z * w0z - r * r)
        if h:
            if ta > t0:
                t0 = ta
            if tb < t1:
                t1 = tb
            if t0 < 0.0:
                t0 = 0.0
            if t1 > 1.0:
                t1 = 1.0
            if t0 <= t1:
                has = True
                if t0 < lo:
                    lo = t0
                if t1 > hi:
                    hi = t1
    if not has:
        return False, 0.0, 0.0
    return True, lo, hi


@njit
def _seg_seg_dist2(p1x, p1y, p1z, q1x, q1y, q1z, p2x, p2y, p2z, q2x, q2y, q2z):
    """Exact squared distance between segments p1-q1 and p2-q2 (Ericson, Real-Time Collision Detection)."""
    d1x = q1x - p1x
    d1y = q1y - p1y
    d1z = q1z - p1z
    d2x = q2x - p2x
    d2y = q2y - p2y
    d2z = q2z - p2z
    rx = p1x - p2x
    ry = p1y - p2y
    rz = p1z - p2z
    a = d1x * d1x + d1y * d1y + d1z * d1z
    e = d2x * d2x + d2y * d2y + d2z * d2z
    f = d2x * rx + d2y * ry + d2z * rz
    s = 0.0
    t = 0.0
    if a <= 1e-14 and e <= 1e-14:
        s = 0.0
        t = 0.0
    elif a <= 1e-14:
        s = 0.0
        t = f / e
        t = min(max(t, 0.0), 1.0)
    else:
        c = d1x * rx + d1y * ry + d1z * rz
        if e <= 1e-14:
            t = 0.0
            s = min(max(-c / a, 0.0), 1.0)
        else:
            b = d1x * d2x + d1y * d2y + d1z * d2z
            denom = a * e - b * b
            if denom > 1e-12 * a * e:
                s = min(max((b * f - c * e) / denom, 0.0), 1.0)
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = min(max(-c / a, 0.0), 1.0)
            elif t > 1.0:
                t = 1.0
                s = min(max((b - c) / a, 0.0), 1.0)
    cx = rx + d1x * s - d2x * t
    cy = ry + d1y * s - d2y * t
    cz = rz + d1z * s - d2z * t
    return cx * cx + cy * cy + cz * cz


@njit
def _pair_gap(P, i, j):
    """Minimum distance between solids i and j (negative if they share interior volume)."""
    bix = P[i, 4]
    biy = P[i, 5]
    biz = P[i, 6]
    bjx = P[j, 4]
    bjy = P[j, 5]
    bjz = P[j, 6]
    if P[i, 0] < 0.5:
        bix = P[i, 1]
        biy = P[i, 2]
        biz = P[i, 3]
    if P[j, 0] < 0.5:
        bjx = P[j, 1]
        bjy = P[j, 2]
        bjz = P[j, 3]
    d2 = _seg_seg_dist2(P[i, 1], P[i, 2], P[i, 3], bix, biy, biz,
                        P[j, 1], P[j, 2], P[j, 3], bjx, bjy, bjz)
    return math.sqrt(d2) - P[i, 7] - P[j, 7]


@njit
def _gap_matrix(P):
    n = P.shape[0]
    G = np.empty((n, n))
    for i in range(n):
        G[i, i] = -1e300
        for j in range(i + 1, n):
            g = _pair_gap(P, i, j)
            G[i, j] = g
            G[j, i] = g
    return G


@njit
def count_containing(P, X, out):
    """out[k] = number of primitives containing X[k] (closed)."""
    for k in range(X.shape[0]):
        m = 0
        for j in range(P.shape[0]):
            if inside_prim(P, j, X[k, 0], X[k, 1], X[k, 2]):
                m += 1
        out[k] = m


@njit
def first_containing(P, X, out):
    """out[k] = lowest index of a primitive containing X[k], or -1."""
    for k in range(X.shape[0]):
        out[k] = -1
        for j in range(P.shape[0]):
            if inside_prim(P, j, X[k, 0], X[k, 1], X[k, 2]):
                out[k] = j
                break


@njit
def _strictly_in_other(P, owner, X, out):
    """out[k] = 1 if X[k] is strictly inside some primitive other than `owner`."""
    for k in range(X.shape[0]):
        out[k] = 0
        for j in range(P.shape[0]):
            if j != owner and inside_prim_strict(P, j, X[k, 0], X[k, 1], X[k, 2]):
                out[k] = 1
                break


# =============================================================================================
# Geometry container
# =============================================================================================
def sphere_row(c, r):
    c = np.asarray(c, dtype=np.float64)
    return np.array([SPHERE, c[0], c[1], c[2], c[0], c[1], c[2], r, 0.0, 0.0, 0.0, 0.0])


def capsule_row(a, b, r):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = b - a
    L = float(np.linalg.norm(d))
    u = d / L if L > 0 else np.zeros(3)
    return np.array([CAPSULE, a[0], a[1], a[2], b[0], b[1], b[2], r, u[0], u[1], u[2], L])


def _normalize_rows(prims) -> np.ndarray:
    arr = np.array([np.asarray(p, dtype=np.float64).ravel()[:8] for p in prims], dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 8:
        raise ValueError("each primitive needs at least [type, a(3), b(3), r]")
    out = np.zeros((arr.shape[0], 12), dtype=np.float64)
    out[:, :8] = arr
    sph = out[:, 0] < 0.5
    out[sph, 4:7] = out[sph, 1:4]
    cap = ~sph
    d = out[cap, 4:7] - out[cap, 1:4]
    L = np.linalg.norm(d, axis=1)
    out[cap, 11] = L
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.where(L[:, None] > 0, d / np.where(L > 0, L, 1.0)[:, None], 0.0)
    out[cap, 8:11] = u
    return np.ascontiguousarray(out)


def prim_volumes(prims: np.ndarray) -> np.ndarray:
    r = prims[:, 7]
    return (4.0 / 3.0) * _PI * r ** 3 + np.where(prims[:, 0] > 0.5, _PI * r ** 2 * prims[:, 11], 0.0)


def prim_areas(prims: np.ndarray) -> np.ndarray:
    r = prims[:, 7]
    return 4.0 * _PI * r ** 2 + np.where(prims[:, 0] > 0.5, 2.0 * _PI * r * prims[:, 11], 0.0)


@dataclass
class Geometry:
    prims: np.ndarray
    nbr_ptr: np.ndarray
    nbr_idx: np.ndarray
    cell_id: np.ndarray
    soma_idx: np.ndarray
    flag: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def n_prim(self) -> int:
        return int(self.prims.shape[0])

    def neighbors(self, i: int) -> np.ndarray:
        return self.nbr_idx[self.nbr_ptr[i]:self.nbr_ptr[i + 1]]

    @classmethod
    def from_primitives(cls, prims, soma_flags=None, flags=None, meta=None) -> "Geometry":
        """Build from primitives: rows [type, a, b, r] (extra columns ignored; u and L recomputed)."""
        P = _normalize_rows(prims)
        n = P.shape[0]
        G = _gap_matrix(P) if n else np.zeros((0, 0))
        ov = G < 0.0
        np.fill_diagonal(ov, False)
        nbr_ptr = np.zeros(n + 1, dtype=np.int64)
        nbr_ptr[1:] = np.cumsum(ov.sum(axis=1))
        nbr_idx = np.nonzero(ov)[1].astype(np.int64)
        # connected components of the overlap graph
        cell_id = -np.ones(n, dtype=np.int64)
        c = 0
        for s in range(n):
            if cell_id[s] >= 0:
                continue
            stack = [s]
            cell_id[s] = c
            while stack:
                v = stack.pop()
                for w in nbr_idx[nbr_ptr[v]:nbr_ptr[v + 1]]:
                    if cell_id[w] < 0:
                        cell_id[w] = c
                        stack.append(int(w))
            c += 1
        sf = np.zeros(n, dtype=bool) if soma_flags is None else np.asarray(soma_flags, dtype=bool)
        if sf.shape != (n,):
            raise ValueError("soma_flags length mismatch")
        if np.any(sf & (P[:, 0] > 0.5)):
            raise ValueError("a soma primitive must be a sphere")
        soma_of_cell = {}
        for i in np.nonzero(sf)[0]:
            soma_of_cell.setdefault(int(cell_id[i]), int(i))
        soma_idx = np.array([soma_of_cell.get(int(cell_id[i]), -1) for i in range(n)], dtype=np.int64)
        fl = np.zeros(n, dtype=np.int8) if flags is None else np.asarray(flags, dtype=np.int8).copy()
        m = dict(meta or {})
        m["prims_sha256"] = hashlib.sha256(P.tobytes()).hexdigest()
        m["n_prim"] = int(n)
        return cls(P, nbr_ptr, nbr_idx, cell_id, soma_idx, fl, m)


def validate(geom: Geometry) -> Geometry:
    """Raise ValueError on invalid geometry; records meta['gap_min'] (inf if no non-overlapping pair)."""
    P = geom.prims
    n = P.shape[0]
    if not np.all(np.isfinite(P)):
        raise ValueError("non-finite primitive data")
    if np.any(P[:, 7] <= 0):
        raise ValueError("primitive radius must be > 0")
    cap = P[:, 0] > 0.5
    if np.any(P[cap, 11] <= 0):
        raise ValueError("capsule length L must be > 0")
    G = _gap_matrix(P)
    ov = G < 0.0
    np.fill_diagonal(ov, False)
    # CSR consistency
    ov_csr = np.zeros((n, n), dtype=bool)
    for i in range(n):
        ov_csr[i, geom.neighbors(i)] = True
    if not np.array_equal(ov, ov_csr):
        raise ValueError("neighbour CSR inconsistent with primitive overlap")
    iu = np.triu_indices(n, 1)
    g = G[iu]
    non = ~ov[iu]
    gmin = float(g[non].min()) if np.any(non) else float("inf")
    if gmin < GAP_MIN - _GAP_TOL:
        k = np.argmin(np.where(non, g, np.inf))
        raise ValueError(f"gap between non-overlapping primitives {iu[0][k]},{iu[1][k]} = {gmin:.4f} um "
                         f"< GAP_MIN {GAP_MIN}")
    ii, jj = np.nonzero(np.triu(ov, 1))
    for i, j in zip(ii, jj):
        if P[i, 0] < 0.5 and P[j, 0] > 0.5 and P[j, 7] >= P[i, 7]:
            raise ValueError(f"capsule {j} (r={P[j, 7]}) overlaps sphere {i} (R={P[i, 7]}) with r >= R")
        if P[j, 0] < 0.5 and P[i, 0] > 0.5 and P[i, 7] >= P[j, 7]:
            raise ValueError(f"capsule {i} (r={P[i, 7]}) overlaps sphere {j} (R={P[j, 7]}) with r >= R")
    geom.meta["gap_min"] = gmin
    return geom


def inside_union_brute(prims: np.ndarray, X: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Vectorised numpy reference: X (n,3) -> bool (n,). `eps` inflates every radius (tolerance)."""
    P = np.asarray(prims, dtype=np.float64)
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    res = np.zeros(X.shape[0], dtype=bool)
    for row in P:
        w = X - row[1:4]
        if row[0] < 0.5:
            d2 = np.einsum("ij,ij->i", w, w)
        else:
            u = row[8:11]
            s = np.clip(w @ u, 0.0, row[11])
            q = w - s[:, None] * u
            d2 = np.einsum("ij,ij->i", q, q)
        res |= d2 <= (row[7] + eps) ** 2
    return res


# =============================================================================================
# sampling
# =============================================================================================
def _frame(u):
    u = np.asarray(u, dtype=np.float64)
    h = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u, h)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    return e1, e2


def _unit_vectors(n, rng):
    g = rng.standard_normal((n, 3))
    return g / np.linalg.norm(g, axis=1)[:, None]


def _hemi_reflect(q, u, sign):
    """Reflect points so that sign * (q . u) >= 0 (preserves uniformity on ball / sphere)."""
    c = q @ u
    flip = sign * c < 0
    q = q.copy()
    q[flip] -= 2.0 * c[flip, None] * u
    return q


def sample_in_prim(row, n, rng):
    """n points uniform in the solid primitive `row` (exact)."""
    r = row[7]
    a = row[1:4]
    if n <= 0:
        return np.zeros((0, 3))
    if row[0] < 0.5:
        return a + _unit_vectors(n, rng) * (r * rng.random(n) ** (1.0 / 3.0))[:, None]
    u = row[8:11]
    L = row[11]
    Vc = _PI * r * r * L
    Vb = (4.0 / 3.0) * _PI * r ** 3
    nc = int(rng.binomial(n, Vc / (Vc + Vb)))
    nb = n - nc
    e1, e2 = _frame(u)
    s = rng.random(nc) * L
    rho = r * np.sqrt(rng.random(nc))
    ph = 2.0 * _PI * rng.random(nc)
    cyl = a + s[:, None] * u + (rho * np.cos(ph))[:, None] * e1 + (rho * np.sin(ph))[:, None] * e2
    q = _unit_vectors(nb, rng) * (r * rng.random(nb) ** (1.0 / 3.0))[:, None]
    endb = rng.random(nb) < 0.5
    q = np.where(endb[:, None], _hemi_reflect(q, u, 1.0), _hemi_reflect(q, u, -1.0))
    ball = np.where(endb[:, None], row[4:7], a) + q
    return np.concatenate([cyl, ball], axis=0)


def sample_on_surface(row, n, rng):
    """n points uniform on the surface of primitive `row` (sphere; capsule = lateral + two hemispheres)."""
    r = row[7]
    a = row[1:4]
    if n <= 0:
        return np.zeros((0, 3))
    if row[0] < 0.5:
        return a + r * _unit_vectors(n, rng)
    u = row[8:11]
    L = row[11]
    Al = 2.0 * _PI * r * L
    Ab = 4.0 * _PI * r * r
    nl = int(rng.binomial(n, Al / (Al + Ab)))
    nb = n - nl
    e1, e2 = _frame(u)
    s = rng.random(nl) * L
    ph = 2.0 * _PI * rng.random(nl)
    lat = a + s[:, None] * u + r * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2)
    q = _unit_vectors(nb, rng) * r
    endb = rng.random(nb) < 0.5
    q = np.where(endb[:, None], _hemi_reflect(q, u, 1.0), _hemi_reflect(q, u, -1.0))
    cap = np.where(endb[:, None], row[4:7], a) + q
    return np.concatenate([lat, cap], axis=0)


def sample_uniform_in_union(geom: Geometry, n: int, rng):
    """Exactly uniform points in the union by primitive ownership.

    Choose primitive i with prob V_i / sum V_j, draw a uniform point in it, accept with prob 1/m(x),
    m = number of primitives containing x. Returns (xyz (n,3) float64, prim (n,) int64) where prim is the
    owning primitive (it contains the point)."""
    P = geom.prims
    V = prim_volumes(P)
    w = V / V.sum()
    xs, ps = [], []
    got = 0
    acc_guess = 0.7
    while got < n:
        draw = int((n - got) / acc_guess * 1.15) + 64
        cnt = rng.multinomial(draw, w)
        pts = np.concatenate([sample_in_prim(P[i], int(cnt[i]), rng) for i in range(P.shape[0])], axis=0)
        own = np.repeat(np.arange(P.shape[0], dtype=np.int64), cnt)
        m = np.empty(pts.shape[0], dtype=np.int64)
        count_containing(P, np.ascontiguousarray(pts), m)
        m = np.maximum(m, 1)
        ok = rng.random(pts.shape[0]) * m < 1.0
        xs.append(pts[ok])
        ps.append(own[ok])
        got += int(ok.sum())
        acc_guess = max(0.05, got / max(draw, 1)) if got else 0.3
    X = np.concatenate(xs, axis=0)
    O = np.concatenate(ps, axis=0)
    perm = rng.permutation(X.shape[0])[:n]
    return np.ascontiguousarray(X[perm]), O[perm].astype(np.int64)


def sample_uniform_in_region(geom: Geometry, region: dict, n: int, rng):
    """Uniform over {x in union : s0 <= (x-a).u <= s1, |(x-a) - ((x-a).u) u| <= r} (straight window).

    Rejection from the window cylinder. Returns (xyz (n,3), prim (n,) int64 lowest-index containing prim)."""
    if region.get("kind") != "capsule_window":
        raise ValueError("unsupported region kind")
    a = np.asarray(region["a"], dtype=np.float64)
    u = np.asarray(region["u"], dtype=np.float64)
    u = u / np.linalg.norm(u)
    s0, s1, r = float(region["s0"]), float(region["s1"]), float(region["r"])
    e1, e2 = _frame(u)
    P = geom.prims
    xs, ps = [], []
    got = 0
    acc = 0.5
    tries = 0
    while got < n:
        draw = int((n - got) / acc * 1.2) + 64
        s = s0 + (s1 - s0) * rng.random(draw)
        rho = r * np.sqrt(rng.random(draw))
        ph = 2.0 * _PI * rng.random(draw)
        pts = a + s[:, None] * u + (rho * np.cos(ph))[:, None] * e1 + (rho * np.sin(ph))[:, None] * e2
        idx = np.empty(draw, dtype=np.int64)
        first_containing(P, np.ascontiguousarray(pts), idx)
        ok = idx >= 0
        xs.append(pts[ok])
        ps.append(idx[ok])
        got += int(ok.sum())
        acc = max(1e-3, ok.mean())
        tries += 1
        if tries > 200:
            raise RuntimeError("region sampling acceptance too low (window mostly outside the union)")
    X = np.concatenate(xs, axis=0)
    O = np.concatenate(ps, axis=0)
    perm = rng.permutation(X.shape[0])[:n]
    return np.ascontiguousarray(X[perm]), O[perm]


# =============================================================================================
# volume / area estimators and exact closed forms
# =============================================================================================
def _alloc(w, n, nmin=2000):
    return np.maximum(np.ceil(w * n).astype(np.int64), nmin)


def volume_by_prim(geom: Geometry, n: int, rng):
    """Per-primitive ownership estimates V_i E_i[1/m]: returns (value (n_prim,), variance (n_prim,))."""
    P = geom.prims
    V = prim_volumes(P)
    ni = _alloc(V / V.sum(), n)
    val = np.zeros(P.shape[0])
    var = np.zeros(P.shape[0])
    for i in range(P.shape[0]):
        pts = np.ascontiguousarray(sample_in_prim(P[i], int(ni[i]), rng))
        m = np.empty(pts.shape[0], dtype=np.int64)
        count_containing(P, pts, m)
        f = 1.0 / np.maximum(m, 1)
        val[i] = V[i] * f.mean()
        var[i] = V[i] ** 2 * f.var(ddof=1) / ni[i]
    return val, var


def union_volume(geom: Geometry, n: int, rng):
    """(V, SE) of the union volume by the ownership estimator."""
    val, var = volume_by_prim(geom, n, rng)
    return float(val.sum()), float(np.sqrt(var.sum()))


def union_area(geom: Geometry, n: int, rng):
    """(A, SE) union surface area (internal junction surfaces excluded): sum_i A_i P(surface pt of i not
    strictly inside another primitive)."""
    P = geom.prims
    Ar = prim_areas(P)
    ni = _alloc(Ar / Ar.sum(), n)
    tot = 0.0
    var = 0.0
    for i in range(P.shape[0]):
        pts = np.ascontiguousarray(sample_on_surface(P[i], int(ni[i]), rng))
        ins = np.empty(pts.shape[0], dtype=np.int64)
        _strictly_in_other(P, i, pts, ins)
        p = 1.0 - ins.mean()
        tot += Ar[i] * p
        var += Ar[i] ** 2 * p * (1.0 - p) / ni[i]
    return float(tot), float(np.sqrt(var))


def exact_volume_area(geom: Geometry):
    """Closed-form (V, A) or None. Uses the structure spec the builders store in meta['exact']
    (verified against the prims sha256):
      kind 'sphere'   : R
      kind 'isolated' : fragments [(r, L_total)]  (separate capsules / collinear capsule chains)
      kind 'radial'   : R, r, d0, tips [axial tip coordinates]  (soma + straight radial chains, non-overlapping)
      kind 'twin'     : R (soma), fragments [(r, L_total)] (soma sphere + detached chains)
    """
    spec = geom.meta.get("exact")
    if not spec or spec.get("prims_sha256") != geom.meta.get("prims_sha256"):
        return None
    kind = spec["kind"]
    if kind == "sphere":
        R = spec["R"]
        return (4.0 / 3.0) * _PI * R ** 3, 4.0 * _PI * R * R
    if kind in ("isolated", "twin"):
        V = 0.0
        A = 0.0
        if kind == "twin":
            R = spec["R"]
            V += (4.0 / 3.0) * _PI * R ** 3
            A += 4.0 * _PI * R * R
        for r, L in spec["fragments"]:
            V += _PI * r * r * L + (4.0 / 3.0) * _PI * r ** 3
            A += 2.0 * _PI * r * L + 4.0 * _PI * r * r
        return V, A
    if kind == "radial":
        R, r, d0 = spec["R"], spec["r"], spec["d0"]
        z1 = math.sqrt(R * R - r * r)
        V = (4.0 / 3.0) * _PI * R ** 3
        A = 4.0 * _PI * R * R
        for tip in spec["tips"]:
            Lp = tip - d0
            ov = ((2.0 / 3.0) * _PI * r ** 3 + _PI * r * r * (z1 - d0)
                  + _PI * (R * R * (R - z1) - (R ** 3 - z1 ** 3) / 3.0))
            V += _PI * r * r * Lp + (4.0 / 3.0) * _PI * r ** 3 - ov
            A += -2.0 * _PI * R * (R - z1) + 2.0 * _PI * r * (tip - z1) + 2.0 * _PI * r * r
        return V, A
    return None
