"""Monte Carlo walk engine: one @njit physics core shared by a prange CPU launcher and a CUDA kernel.

Modes: 0 "free" (no geometry), 1 "cell" (union of overlapping spheres/capsules), 2 "lattice"
(periodic cube with one permeable sphere, positive control).  See INTERFACES.md section 3.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numba import cuda, njit, prange

from . import schema, units
from .rng import init_states, normal3, uniform53

MODE_FREE, MODE_CELL, MODE_LATTICE = 0, 1, 2
N_CNT = 10
NDBG_MAX = 64


# ------------------------------------------------------------------ private geometry helpers
@njit
def _inside(P, i, x, y, z):
    dx = x - P[i, 1]
    dy = y - P[i, 2]
    dz = z - P[i, 3]
    r = P[i, 7]
    if P[i, 0] < 0.5:
        return dx * dx + dy * dy + dz * dz <= r * r
    ux = P[i, 8]
    uy = P[i, 9]
    uz = P[i, 10]
    s = dx * ux + dy * uy + dz * uz
    if s < 0.0:
        s = 0.0
    elif s > P[i, 11]:
        s = P[i, 11]
    qx = dx - s * ux
    qy = dy - s * uy
    qz = dz - s * uz
    return qx * qx + qy * qy + qz * qz <= r * r


@njit
def _ball_interval(cx, cy, cz, r, px, py, pz, dx, dy, dz):
    wx = px - cx
    wy = py - cy
    wz = pz - cz
    A = dx * dx + dy * dy + dz * dz
    B = wx * dx + wy * dy + wz * dz
    C = wx * wx + wy * wy + wz * wz - r * r
    if A < 1e-300:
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
    return lo <= hi, lo, hi


@njit
def _seg_interval(P, i, px, py, pz, dx, dy, dz):
    """Interval of t in [0,1] with p + t d inside primitive i: (has, t0, t1)."""
    r = P[i, 7]
    if P[i, 0] < 0.5:
        return _ball_interval(P[i, 1], P[i, 2], P[i, 3], r, px, py, pz, dx, dy, dz)
    ax = P[i, 1]
    ay = P[i, 2]
    az = P[i, 3]
    ux = P[i, 8]
    uy = P[i, 9]
    uz = P[i, 10]
    L = P[i, 11]
    h1, a0, a1 = _ball_interval(ax, ay, az, r, px, py, pz, dx, dy, dz)
    h2, b0, b1 = _ball_interval(P[i, 4], P[i, 5], P[i, 6], r, px, py, pz, dx, dy, dz)
    has = False
    t0 = 2.0
    t1 = -1.0
    if h1:
        has = True
        t0 = a0
        t1 = a1
    if h2:
        if (not has) or b0 < t0:
            t0 = b0
        if (not has) or b1 > t1:
            t1 = b1
        has = True
    # flat-ended finite cylinder body
    wx = px - ax
    wy = py - ay
    wz = pz - az
    wu = wx * ux + wy * uy + wz * uz
    du = dx * ux + dy * uy + dz * uz
    qx = wx - wu * ux
    qy = wy - wu * uy
    qz = wz - wu * uz
    ex = dx - du * ux
    ey = dy - du * uy
    ez = dz - du * uz
    lo = 0.0
    hi = 1.0
    ok = True
    A = ex * ex + ey * ey + ez * ez
    B = qx * ex + qy * ey + qz * ez
    C = qx * qx + qy * qy + qz * qz - r * r
    if A < 1e-300:
        if C > 0.0:
            ok = False
    else:
        disc = B * B - A * C
        if disc < 0.0:
            ok = False
        else:
            sq = math.sqrt(disc)
            l2 = (-B - sq) / A
            h2_ = (-B + sq) / A
            if l2 > lo:
                lo = l2
            if h2_ < hi:
                hi = h2_
    if ok:
        if abs(du) < 1e-300:
            if wu < 0.0 or wu > L:
                ok = False
        else:
            s0 = -wu / du
            s1 = (L - wu) / du
            if s0 > s1:
                tmp = s0
                s0 = s1
                s1 = tmp
            if s0 > lo:
                lo = s0
            if s1 < hi:
                hi = s1
    if ok and lo <= hi:
        if (not has) or lo < t0:
            t0 = lo
        if (not has) or hi > t1:
            t1 = hi
        has = True
    return has, t0, t1


@njit
def _covered(P, nbr_ptr, nbr_idx, cur, px, py, pz, dx, dy, dz):
    """Is the segment p + t d, t in [0,1], covered by the union of cur and nbr(cur)? (reach sweep)"""
    q0 = nbr_ptr[cur]
    q1 = nbr_ptr[cur + 1]
    reach = 0.0
    for _ in range(q1 - q0 + 2):
        changed = False
        has, t0, t1 = _seg_interval(P, cur, px, py, pz, dx, dy, dz)
        if has and t0 <= reach + 1e-12 and t1 > reach:
            reach = t1
            changed = True
        for q in range(q0, q1):
            has, t0, t1 = _seg_interval(P, nbr_idx[q], px, py, pz, dx, dy, dz)
            if has and t0 <= reach + 1e-12 and t1 > reach:
                reach = t1
                changed = True
        if reach >= 1.0 - 1e-12 or not changed:
            break
    return reach >= 1.0 - 1e-12


@njit
def step_cell(P, nbr_ptr, nbr_idx, cur, x, y, z, qx, qy, qz):
    """INTERFACES section 3 cell rule.  Returns (code, j): code 0 wall reject, 1 tunnel block,
    2 accept (fast path, j = cur), 3 accept (neighbour j).  j = primitive containing the proposal
    (found even when the step is tunnel-blocked), -1 when none."""
    if _inside(P, cur, qx, qy, qz):
        return 2, cur
    j = -1
    for q in range(nbr_ptr[cur], nbr_ptr[cur + 1]):
        k = nbr_idx[q]
        if _inside(P, k, qx, qy, qz):
            j = k
            break
    if j < 0:
        return 0, -1
    if _covered(P, nbr_ptr, nbr_idx, cur, x, y, z, qx - x, qy - y, qz - z):
        return 3, j
    return 1, j


@njit
def _lattice_geom(x, y, z, qx, qy, qz, R, a):
    """(m, in_start, in_end) relative to the sphere image nearest the segment midpoint."""
    mx = 0.5 * (x + qx)
    my = 0.5 * (y + qy)
    mz = 0.5 * (z + qz)
    cx = a * (math.floor(mx / a) + 0.5)
    cy = a * (math.floor(my / a) + 0.5)
    cz = a * (math.floor(mz / a) + 0.5)
    R2 = R * R
    d0 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
    d1 = (qx - cx) ** 2 + (qy - cy) ** 2 + (qz - cz) ** 2
    in0 = d0 <= R2
    in1 = d1 <= R2
    if in0 != in1:
        return 1, in0, in1
    if in0:
        return 0, in0, in1
    dx = qx - x
    dy = qy - y
    dz = qz - z
    A = dx * dx + dy * dy + dz * dz
    if A < 1e-300:
        return 0, in0, in1
    t = ((cx - x) * dx + (cy - y) * dy + (cz - z) * dz) / A
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    ex = x + t * dx - cx
    ey = y + t * dy - cy
    ez = z + t * dz - cz
    if ex * ex + ey * ey + ez * ez < R2:
        return 2, in0, in1
    return 0, in0, in1


@njit
def _region(mode, P, soma_idx, cur, x, y, z, lat):
    """1 if in the soma region (cell) / inside the sphere (lattice), else 0."""
    if mode == 1:
        s = soma_idx[cur]
        if s >= 0 and _inside(P, s, x, y, z):
            return 1
        return 0
    if mode == 2:
        a = lat[1]
        cx = a * (math.floor(x / a) + 0.5)
        cy = a * (math.floor(y / a) + 0.5)
        cz = a * (math.floor(z / a) + 0.5)
        if (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= lat[0] * lat[0]:
            return 1
    return 0


@njit
def run_chunk(w, step_lo, step_hi, n_steps, mode, ts, sigma, record_tau, nrec, p_cross,
              P, nbr_ptr, nbr_idx, soma_idx, flag, lat,
              pos, x0, cur, rng, spare, hasp, Ycur, Ysnap, nsnap, snap_steps, occ, cnt, aux, dbg):
    """Advance walker w from step_lo to step_hi (exclusive).  Shared by CPU and GPU launchers."""
    st = rng[w]
    x = pos[w, 0]
    y = pos[w, 1]
    z = pos[w, 2]
    X0 = x0[w, 0]
    Y0 = x0[w, 1]
    Z0 = x0[w, 2]
    c = cur[w]
    Yx = Ycur[w, 0]
    Yy = Ycur[w, 1]
    Yz = Ycur[w, 2]
    ns = nsnap[w]
    nsn = _n_snaps(snap_steps)
    if step_lo == 0:
        occ[w, 0] = _region(mode, P, soma_idx, c, x, y, z, lat)
    for step in range(step_lo, step_hi):
        n1, n2, n3 = normal3(st, spare, hasp, w)
        ix = sigma * n1
        iy = sigma * n2
        iz = sigma * n3
        if step < nrec:
            dbg[w, step, 0] = ix
            dbg[w, step, 1] = iy
            dbg[w, step, 2] = iz
        qx = x + ix
        qy = y + iy
        qz = z + iz
        nx = x
        ny = y
        nz = z
        if mode == 0:
            nx = qx
            ny = qy
            nz = qz
            cnt[w, 0] += 1
            cnt[w, 1] += 1
        elif mode == 1:
            code, j = step_cell(P, nbr_ptr, nbr_idx, c, x, y, z, qx, qy, qz)
            cnt[w, 0] += 1
            if record_tau != 0 and aux[w] < 0:
                if flag[c] != 0 or (j >= 0 and flag[j] != 0):
                    aux[w] = step + 1
            if code >= 2:
                nc = c
                if code == 3:
                    nc = j
                    cnt[w, 2] += 1
                else:
                    cnt[w, 1] += 1
                s = soma_idx[c]
                if s >= 0:
                    r0 = _inside(P, s, x, y, z)
                    r1 = _inside(P, soma_idx[nc], qx, qy, qz)
                    if r0 and not r1:
                        cnt[w, 5] += 1
                    elif r1 and not r0:
                        cnt[w, 6] += 1
                nx = qx
                ny = qy
                nz = qz
                c = nc
            elif code == 0:
                cnt[w, 3] += 1
            else:
                cnt[w, 4] += 1
        else:
            cnt[w, 0] += 1
            m, in0, in1 = _lattice_geom(x, y, z, qx, qy, qz, lat[0], lat[1])
            acc = True
            if m > 0:
                u = uniform53(st)
                pm = p_cross if m == 1 else p_cross * p_cross
                acc = u < pm
            if acc:
                nx = qx
                ny = qy
                nz = qz
                if m == 1:
                    if in0:
                        cnt[w, 1] += 1
                        if cnt[w, 9] == 1 and aux[w] < 0:
                            aux[w] = step + 1
                    else:
                        cnt[w, 2] += 1
                elif m == 2:
                    cnt[w, 3] += 1
                side = in1
            else:
                if m == 1:
                    if in0:
                        cnt[w, 4] += 1
                    else:
                        cnt[w, 5] += 1
                else:
                    cnt[w, 6] += 1
                side = in0
            if side:
                cnt[w, 7] += 1
            else:
                cnt[w, 8] += 1
        Yx += 0.5 * ((x - X0) + (nx - X0)) * ts
        Yy += 0.5 * ((y - Y0) + (ny - Y0)) * ts
        Yz += 0.5 * ((z - Z0) + (nz - Z0)) * ts
        x = nx
        y = ny
        z = nz
        n = step + 1
        while ns < nsn and snap_steps[ns] <= n:
            Ysnap[w, ns, 0] = Yx
            Ysnap[w, ns, 1] = Yy
            Ysnap[w, ns, 2] = Yz
            occ[w, ns + 1] = _region(mode, P, soma_idx, c, x, y, z, lat)
            ns += 1
    pos[w, 0] = x
    pos[w, 1] = y
    pos[w, 2] = z
    cur[w] = c
    Ycur[w, 0] = Yx
    Ycur[w, 1] = Yy
    Ycur[w, 2] = Yz
    nsnap[w] = ns
    if step_hi >= n_steps and mode == 1:
        if not _inside(P, c, x, y, z):
            cnt[w, 8] += 1


@njit
def _n_snaps(snap_steps):
    return snap_steps.shape[0]


@njit(parallel=True)
def _cpu_launch(step_lo, step_hi, n_steps, mode, ts, sigma, record_tau, nrec, p_cross,
                P, nbr_ptr, nbr_idx, soma_idx, flag, lat,
                pos, x0, cur, rng, spare, hasp, Ycur, Ysnap, nsnap, snap_steps, occ, cnt, aux, dbg):
    for w in prange(pos.shape[0]):
        run_chunk(w, step_lo, step_hi, n_steps, mode, ts, sigma, record_tau, nrec, p_cross,
                  P, nbr_ptr, nbr_idx, soma_idx, flag, lat,
                  pos, x0, cur, rng, spare, hasp, Ycur, Ysnap, nsnap, snap_steps, occ, cnt, aux, dbg)


@cuda.jit
def _gpu_kernel(step_lo, step_hi, n_steps, mode, ts, sigma, record_tau, nrec, p_cross,
                P, nbr_ptr, nbr_idx, soma_idx, flag, lat,
                pos, x0, cur, rng, spare, hasp, Ycur, Ysnap, nsnap, snap_steps, occ, cnt, aux, dbg):
    w = cuda.grid(1)
    if w >= pos.shape[0]:
        return
    run_chunk(w, step_lo, step_hi, n_steps, mode, ts, sigma, record_tau, nrec, p_cross,
              P, nbr_ptr, nbr_idx, soma_idx, flag, lat,
              pos, x0, cur, rng, spare, hasp, Ycur, Ysnap, nsnap, snap_steps, occ, cnt, aux, dbg)


# ------------------------------------------------------------------ host side
@dataclass
class BatchResult:
    Y: np.ndarray                 # (n, 13, 3) f8
    prim_final: np.ndarray        # (n,) i8
    x_final: np.ndarray           # (n, 3) f8 (unwrapped for lattice)
    tau_step: np.ndarray          # (n,) i8, -1 if never / not recorded
    soma_occ: np.ndarray          # (14,) i8 (lattice: inside-sphere occupancy)
    counters: dict                # schema.CELL_COUNTERS name -> int
    counters_arr: np.ndarray      # (9,) i8 in schema.CELL_COUNTERS order
    lattice_tallies: np.ndarray = None   # (10,) i8 in schema.LATTICE_TALLIES order (lattice only)
    lattice_dict: dict = None
    first_exit_step: np.ndarray = None   # (n,) i8 (lattice only)
    start_inside: np.ndarray = None      # (n,) bool (lattice only)
    occ_walker: np.ndarray = None        # (n, 14) i1 per-walker occupancy
    incr: np.ndarray = None              # (n, nrec, 3) first recorded proposal increments (debug)
    n_steps: int = 0
    ts_ms: float = 0.0
    extra: dict = field(default_factory=dict)


def _c(a, dt):
    return np.ascontiguousarray(a, dtype=dt)


def run_batch(prims, nbr_ptr, nbr_idx, cell_id, soma_idx, flag, x0, prim0, D, ts_ms, seed, batch, device,
              mode="cell", lattice=None, p_cross=0.0, record_tau=False, max_steps_per_launch=20000,
              debug_incr=0):
    """Run one batch of walkers.  device in {"cpu", "gpu"}.  lattice = (R, a) for mode "lattice".

    Geometry arrays may be None for modes "free"/"lattice".  x0 (n,3); prim0 (n,) containing primitive
    indices (cell mode).  Returns BatchResult."""
    mode_i = {"free": MODE_FREE, "cell": MODE_CELL, "lattice": MODE_LATTICE}[mode]
    x0 = _c(x0, np.float64)
    n = x0.shape[0]
    ts = float(ts_ms)
    sigma = math.sqrt(2.0 * float(D) * ts)
    n_steps = int(round(units.T_MAX_MS / ts))
    snap_steps = np.rint(units.SNAP_TIMES_MS / ts).astype(np.int64)
    if mode_i == MODE_CELL:
        P = _c(prims, np.float64)
        nbr_ptr = _c(nbr_ptr, np.int64)
        nbr_idx = _c(nbr_idx, np.int64) if len(nbr_idx) else np.zeros(1, np.int64)
        soma_idx = _c(soma_idx, np.int64)
        flag = _c(flag, np.int8)
        cur = _c(prim0, np.int64).copy()
        cell_id = _c(cell_id, np.int64)
    else:
        P = np.zeros((1, 12))
        nbr_ptr = np.zeros(2, np.int64)
        nbr_idx = np.zeros(1, np.int64)
        soma_idx = np.full(1, -1, np.int64)
        flag = np.zeros(1, np.int8)
        cur = np.zeros(n, np.int64)
    lat = np.zeros(3)
    start_inside = None
    if mode_i == MODE_LATTICE:
        lat[0], lat[1] = float(lattice[0]), float(lattice[1])
        c0 = lat[1] * (np.floor(x0 / lat[1]) + 0.5)
        start_inside = (((x0 - c0) ** 2).sum(1) <= lat[0] ** 2)
    nrec = int(min(debug_incr, NDBG_MAX))
    st, spare, hasp = init_states(n, seed, batch)
    pos = x0.copy()
    Ycur = np.zeros((n, 3))
    Ysnap = np.zeros((n, units.N_SNAP, 3))
    nsnap = np.zeros(n, np.int64)
    occ = np.zeros((n, units.N_SNAP + 1), np.int8)
    cnt = np.zeros((n, N_CNT), np.int64)
    if start_inside is not None:
        cnt[:, 9] = start_inside.astype(np.int64)
    aux = np.full(n, -1, np.int64)
    dbg = np.zeros((n, max(nrec, 1), 3))
    rt = 1 if record_tau else 0
    scal = (np.int64(n_steps), np.int64(mode_i), ts, sigma, np.int64(rt), np.int64(nrec), float(p_cross))
    chunk = max(1, int(max_steps_per_launch))

    if device == "cpu":
        _cpu_launch(np.int64(0), np.int64(n_steps), *scal, P, nbr_ptr, nbr_idx, soma_idx, flag, lat,
                    pos, x0, cur, st, spare, hasp, Ycur, Ysnap, nsnap, snap_steps, occ, cnt, aux, dbg)
    elif device == "gpu":
        d = cuda.to_device
        dP, dptr, didx, dsoma, dflag, dlat = d(P), d(nbr_ptr), d(nbr_idx), d(soma_idx), d(flag), d(lat)
        dpos, dx0, dcur, dst, dsp, dh = d(pos), d(x0), d(cur), d(st), d(spare), d(hasp)
        dY, dYs, dns, dss, docc, dcnt, daux, ddbg = (d(Ycur), d(Ysnap), d(nsnap), d(snap_steps), d(occ),
                                                      d(cnt), d(aux), d(dbg))
        blocks = (n + 127) // 128
        for lo in range(0, n_steps, chunk):
            hi = min(n_steps, lo + chunk)
            _gpu_kernel[blocks, 128](np.int64(lo), np.int64(hi), *scal, dP, dptr, didx, dsoma, dflag, dlat,
                                     dpos, dx0, dcur, dst, dsp, dh, dY, dYs, dns, dss, docc, dcnt, daux, ddbg)
            cuda.synchronize()
        dpos.copy_to_host(pos)
        dcur.copy_to_host(cur)
        dYs.copy_to_host(Ysnap)
        docc.copy_to_host(occ)
        dcnt.copy_to_host(cnt)
        daux.copy_to_host(aux)
        ddbg.copy_to_host(dbg)
    else:
        raise ValueError("device must be 'cpu' or 'gpu'")

    tot = cnt.sum(axis=0)
    counters_arr = np.zeros(len(schema.CELL_COUNTERS), np.int64)
    lt = None
    ltd = None
    if mode_i == MODE_CELL:
        counters_arr[:7] = tot[:7]
        counters_arr[7] = int((cell_id[cur] != cell_id[_c(prim0, np.int64)]).sum())
        counters_arr[8] = tot[8]
    elif mode_i == MODE_FREE:
        counters_arr[:2] = tot[:2]
    else:
        lt = tot.astype(np.int64)
        ltd = dict(zip(schema.LATTICE_TALLIES, (int(v) for v in lt)))
        counters_arr[0] = tot[0]
    counters = dict(zip(schema.CELL_COUNTERS, (int(v) for v in counters_arr)))
    return BatchResult(
        Y=Ysnap, prim_final=cur, x_final=pos, tau_step=aux if (mode_i == MODE_CELL) else np.full(n, -1, np.int64),
        soma_occ=occ.sum(axis=0).astype(np.int64), counters=counters, counters_arr=counters_arr,
        lattice_tallies=lt, lattice_dict=ltd, first_exit_step=aux.copy() if mode_i == MODE_LATTICE else None,
        start_inside=start_inside, occ_walker=occ, incr=dbg[:, :nrec] if nrec else None,
        n_steps=n_steps, ts_ms=ts)
