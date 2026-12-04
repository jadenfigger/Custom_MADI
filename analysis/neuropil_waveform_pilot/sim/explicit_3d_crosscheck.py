"""Explicit-3D packed-geometry Monte Carlo cross-check (SPEC section 5).

Periodic cubic box with RSA spheres (soma) and a 3-family rod lattice (neurites, r_n = 0.5 um) clipped by
the spheres (flat caps, 0.2 um clearance).  Rejection-wall dynamics with detailed-balance entry
probabilities; ECS free diffusivity D0.  The W-accumulation / signal evaluation is copied from
`walker_neuropil.simulate_walker` so outputs have the same format.  One @njit physics core is shared by a
CPU prange launcher and a cuda.jit kernel (one thread per walker).

Units: um, ms, um^2/ms, kappa um/ms, G in T/m, W in um*ms.  Occupancy class order: (ECS, SOMA, NEURITE).
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import cuda, njit, prange

from .walker_neuropil import (  # noqa: F401  (validated boundary-hit helpers, not modified)
    D0, GAMMA, H_STRIDE, N_OCC, N_ROT, N_STRIDES, OCC_EVERY, R_N, ROT32,
    _bm, _prep_enc, _quat_to_mat, _randn3, _seed_state, _unif, calibrate_membrane)

GAP_ROD = 0.1       # um, minimum rod-rod surface gap
GAP_SPH = 0.2       # um, sphere-sphere gap and sphere-rod clearance
A_MIN = 2.0 * (2.0 * R_N + GAP_ROD)   # 2.2 um: nearest cross-family axis separation is a/2 >= 2 r_n + gap
L_MIN = 20.0
L_MAX = 64.0
MAX_INT = 8         # max excluded intervals per rod
MAX_CELL = 16       # max sphere ids per grid cell
_BIG = 1e30


# ============================================================ geometry (numpy side)
def _rsa(L, R, N, rng, gap=GAP_SPH, batch=512, max_batches=400):
    """Random sequential addition of N spheres (centre distance >= 2R+gap, periodic min image)."""
    P = np.zeros((0, 3))
    dmin2 = (2.0 * R + gap) ** 2
    for _ in range(N):
        ok = False
        for _b in range(max_batches):
            C = rng.random((batch, 3)) * L
            if len(P):
                d = C[:, None, :] - P[None, :, :]
                d -= L * np.round(d / L)
                good = ((d * d).sum(2) >= dmin2).all(1)
            else:
                good = np.ones(batch, bool)
            if good.any():
                c = C[np.argmax(good)]
                P = np.vstack([P, c])
                ok = True
                break
        if not ok:
            break
    return P


def _merge_circ(ivs, L):
    """ivs: list of (lo, hi) arbitrary real; returns merged circular intervals [(lo in [0,L), hi up to lo+len)]."""
    if not ivs:
        return []
    pieces = []
    for lo, hi in ivs:
        if hi - lo >= L:
            return [(0.0, L)]
        lw = lo - L * math.floor(lo / L)
        hw = lw + (hi - lo)
        if hw > L:
            pieces += [(lw, L), (0.0, hw - L)]
        else:
            pieces.append((lw, hw))
    pieces.sort()
    out = [list(pieces[0])]
    for lo, hi in pieces[1:]:
        if lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    if len(out) > 1 and out[0][0] <= 0.0 and out[-1][1] >= L:
        comb = [out[-1][0], out[0][1] + L]
        out = out[1:-1] + [comb]
    elif len(out) == 1 and out[0][0] <= 0.0 and out[0][1] >= L:
        return [(0.0, L)]
    return [tuple(o) for o in out]


_FAM = ((0, 1, 2, 0.0, 0.0), (1, 0, 2, 0.0, 0.5), (2, 0, 1, 0.5, 0.5))   # axis, t1, t2, o1, o2 (units of a)


def _build_once(L, n, a, R_s, N_s, f_rods, rng_seed):
    rng = np.random.default_rng(rng_seed)
    P = _rsa(L, R_s, N_s, rng) if (N_s > 0 and R_s > 0) else np.zeros((0, 3))
    Rc = R_s + R_N + GAP_SPH
    rod_n = np.zeros((3, n, n), np.int32)
    rod_lo = np.zeros((3, n, n, MAX_INT))
    rod_hi = np.zeros((3, n, n, MAX_INT))
    excl_total = 0.0
    n_rods = 3 * n * n if f_rods else 0
    for fam, (ax, t1, t2, o1, o2) in enumerate(_FAM):
        for i in range(n):
            for j in range(n):
                ivs = []
                if len(P):
                    d1 = P[:, t1] - (i + o1) * a
                    d2 = P[:, t2] - (j + o2) * a
                    d1 -= L * np.round(d1 / L)
                    d2 -= L * np.round(d2 / L)
                    d = np.hypot(d1, d2)
                    for k in np.nonzero(d < Rc)[0]:
                        w = math.sqrt(Rc * Rc - d[k] ** 2)
                        ivs.append((P[k, ax] - w, P[k, ax] + w))
                mg = _merge_circ(ivs, L)
                if len(mg) > MAX_INT:
                    raise RuntimeError("more than %d excluded intervals on a rod" % MAX_INT)
                rod_n[fam, i, j] = len(mg)
                tot = 0.0
                for t, (lo, hi) in enumerate(mg):
                    rod_lo[fam, i, j, t] = lo
                    rod_hi[fam, i, j, t] = hi
                    tot += hi - lo
                excl_total += min(tot, L)
    rod_len = (n_rods * L - excl_total) if f_rods else 0.0
    f_n = rod_len * math.pi * R_N ** 2 / L ** 3
    return P, rod_n, rod_lo, rod_hi, f_n


def _sphere_grid(P, L, R_s):
    ng = max(1, int(math.floor(L / R_s)))
    cs = L / ng
    cell = -np.ones((ng ** 3, MAX_CELL), np.int32)
    cnt = np.zeros(ng ** 3, int)
    h = R_s + GAP_SPH
    for k, c in enumerate(P):
        rngs = []
        for dim in range(3):
            i0 = int(math.floor((c[dim] - h) / cs))
            i1 = int(math.floor((c[dim] + h) / cs))
            idx = sorted({i % ng for i in range(i0, i1 + 1)})
            rngs.append(idx)
        for ix in rngs[0]:
            for iy in rngs[1]:
                for iz in rngs[2]:
                    q = (ix * ng + iy) * ng + iz
                    if cnt[q] >= MAX_CELL:
                        raise RuntimeError("sphere grid cell overflow")
                    cell[q, cnt[q]] = k
                    cnt[q] += 1
    return cell, ng, cs, int(cnt.max()) if len(cnt) else 0


def build_geometry(theta, seed, n_vol=2_000_000):
    """Build the packed geometry for theta = (v_i, phi, R_s, kappa, D_i).

    Returns dict with numpy arrays (sph_c, cell_list, rod_n, rod_lo, rod_hi, gp, gi) and metadata."""
    v_i, phi, R_s, kappa, D_i = [float(x) for x in theta]
    f_s_t = v_i * phi
    f_n_t = v_i * (1.0 - phi)
    have_s = f_s_t > 0.0
    have_n = f_n_t > 1e-9
    V_sph = 4.0 / 3.0 * math.pi * R_s ** 3
    L_need = L_MIN
    if have_s:
        L_need = max(L_MIN, (8.0 * V_sph / f_s_t) ** (1.0 / 3.0))
    a = max(A_MIN, math.sqrt(3.0 * math.pi * R_N ** 2 / f_n_t)) if have_n else A_MIN
    best = None
    for it in range(8):
        n = int(math.ceil(L_need / a - 1e-9))
        n = max(1, min(n, int(math.floor(L_MAX / a + 1e-9))))
        L = n * a
        N_s = int(round(f_s_t * L ** 3 / V_sph)) if have_s else 0
        P, rod_n, rod_lo, rod_hi, f_n = _build_once(L, n, a, R_s, N_s, have_n, int(seed) + 7919)
        err = abs(f_n - f_n_t) / f_n_t if have_n else 0.0
        if best is None or err < best[0]:
            best = (err, a, n, L, N_s, P, rod_n, rod_lo, rod_hi, f_n)
        if not have_n or err < 0.01 or (a <= A_MIN + 1e-12 and f_n < f_n_t):
            break
        a_new = max(A_MIN, a * math.sqrt(max(f_n, 1e-6) / f_n_t))
        if abs(a_new - a) < 1e-4:
            break
        a = a_new
    err, a, n, L, N_s, P, rod_n, rod_lo, rod_hi, f_n = best
    n_placed = len(P)
    cell, ng, cs, maxc = _sphere_grid(P, L, R_s) if n_placed else (-np.ones((1, MAX_CELL), np.int32), 1, L, 0)
    f_s = n_placed * V_sph / L ** 3 if n_placed else 0.0
    gp = np.array([L, a, R_s, R_N, cs], np.float64)
    gi = np.array([n, ng, n_placed, 1 if have_n else 0], np.int64)
    geo = dict(sph_c=np.ascontiguousarray(P if n_placed else np.zeros((1, 3))), cell_list=cell, rod_n=rod_n,
               rod_lo=rod_lo, rod_hi=rod_hi, gp=gp, gi=gi)
    # --- volume sampling of realised fractions (uses the same classifier as the walkers)
    rng = np.random.default_rng(int(seed) + 31337)
    pts = rng.random((n_vol, 3)) * L
    cls = _classify_many(pts, *[geo[k] for k in ('sph_c', 'cell_list', 'rod_n', 'rod_lo', 'rod_hi', 'gp', 'gi')])
    mc = np.array([(cls == c).mean() for c in range(3)])
    mc_se = np.sqrt(mc * (1 - mc) / n_vol)
    v_i_real = f_s + f_n
    meta = dict(L=L, a=a, n_cells=n, N_s_target=int(round(f_s_t * L ** 3 / V_sph)) if have_s else 0, N_s_placed=n_placed,
                f_s_target=f_s_t, f_n_target=f_n_t, f_s=f_s, f_n=f_n, v_i=v_i_real,
                phi=(f_s / v_i_real if v_i_real > 0 else 0.0), ecs_fraction=1.0 - v_i_real,
                rod_fraction_unclipped=3.0 * math.pi * R_N ** 2 / a ** 2 if have_n else 0.0,
                f_mc=dict(ecs=mc[0], sphere=mc[1], rod=mc[2]), f_mc_se=dict(ecs=mc_se[0], sphere=mc_se[1], rod=mc_se[2]),
                n_vol_samples=n_vol, sphere_grid=dict(ng=ng, cell_size=cs, max_per_cell=maxc),
                max_excluded_intervals=int(rod_n.max()), theta_target=[v_i, phi, R_s, kappa, D_i],
                a_iterations_rel_err=err)
    geo['meta'] = meta
    return geo


# ============================================================ classifier + physics core (njit)
@njit
def _pick(i, x, y, z):
    if i == 0:
        return x
    elif i == 1:
        return y
    return z


@njit
def _fam_axes(fam):
    if fam == 0:
        return 0, 1, 2, 0.0, 0.0
    elif fam == 1:
        return 1, 0, 2, 0.0, 0.5
    return 2, 0, 1, 0.5, 0.5


@njit
def _classify(gx, gy, gz, sph_c, cell_list, rod_n, rod_lo, rod_hi, gp, gi):
    """Returns (comp, i1, i2, i3, f1, f2, f3).
    sphere: (1, sid, 0, 0, ux, uy, uz) with u the min-image offset from the centre;
    rod:    (2, fam, ci, cj, seg_lo, seg_hi, 0) with unwrapped lattice indices / axial segment bounds."""
    L = gp[0]
    a = gp[1]
    R_s = gp[2]
    rn = gp[3]
    cs = gp[4]
    n = gi[0]
    ng = gi[1]
    if gi[2] > 0:
        wx = gx - L * math.floor(gx / L)
        wy = gy - L * math.floor(gy / L)
        wz = gz - L * math.floor(gz / L)
        cx = min(int(wx / cs), ng - 1)
        cy = min(int(wy / cs), ng - 1)
        cz = min(int(wz / cs), ng - 1)
        cell = (cx * ng + cy) * ng + cz
        R2 = R_s * R_s
        for k in range(cell_list.shape[1]):
            sid = cell_list[cell, k]
            if sid < 0:
                break
            dx = wx - sph_c[sid, 0]
            dy = wy - sph_c[sid, 1]
            dz = wz - sph_c[sid, 2]
            dx -= L * math.floor(dx / L + 0.5)
            dy -= L * math.floor(dy / L + 0.5)
            dz -= L * math.floor(dz / L + 0.5)
            if dx * dx + dy * dy + dz * dz <= R2:
                return 1, np.int64(sid), np.int64(0), np.int64(0), dx, dy, dz
    if gi[3] != 0:
        rn2 = rn * rn
        for fam in range(3):
            ax, t1, t2, o1, o2 = _fam_axes(fam)
            g1 = _pick(t1, gx, gy, gz)
            g2 = _pick(t2, gx, gy, gz)
            ci = np.int64(math.floor(g1 / a - o1 + 0.5))
            cj = np.int64(math.floor(g2 / a - o2 + 0.5))
            d1 = g1 - (ci + o1) * a
            d2 = g2 - (cj + o2) * a
            if d1 * d1 + d2 * d2 <= rn2:
                s = _pick(ax, gx, gy, gz)
                kk = math.floor(s / L)
                ii = ((ci % n) + n) % n
                jj = ((cj % n) + n) % n
                lo = -_BIG
                hi = _BIG
                excl = False
                for t in range(rod_n[fam, ii, jj]):
                    for m in range(-1, 2):
                        e0 = rod_lo[fam, ii, jj, t] + (kk + m) * L
                        e1 = rod_hi[fam, ii, jj, t] + (kk + m) * L
                        if e0 <= s and s < e1:
                            excl = True
                        elif e1 <= s:
                            if e1 > lo:
                                lo = e1
                        elif e0 > s:
                            if e0 < hi:
                                hi = e0
                if not excl:
                    return 2, np.int64(fam), ci, cj, lo, hi, 0.0
    return 0, np.int64(0), np.int64(0), np.int64(0), 0.0, 0.0, 0.0


@njit(parallel=True)
def _classify_many_nb(pts, sph_c, cell_list, rod_n, rod_lo, rod_hi, gp, gi, out):
    for i in prange(pts.shape[0]):
        c, a1, a2, a3, f1, f2, f3 = _classify(pts[i, 0], pts[i, 1], pts[i, 2], sph_c, cell_list, rod_n, rod_lo,
                                              rod_hi, gp, gi)
        out[i] = c


def _classify_many(pts, sph_c, cell_list, rod_n, rod_lo, rod_hi, gp, gi):
    out = np.zeros(pts.shape[0], np.int8)
    _classify_many_nb(np.ascontiguousarray(pts), sph_c, cell_list, rod_n, rod_lo, rod_hi, gp, gi, out)
    return out


@njit
def simulate_walker3d(wid, ens, base_seed, ipar, par, gp, gi, sph_c, cell_list, rod_n, rod_lo, rod_hi,
                      shapes, col_ng, term_shape, term_G, term_n, rot32, W, st, sc, out_sig, out_occ, out_cnt):
    """ipar = [n_sim, sps, n_shapes, C, n_rot];
    par = [sig_i, sig_e, p_s, p_n, p_cap, pei_s, pei_n, pei_cap, ts]
    out_cnt = [exits_s, exits_n, entries_s, entries_n, steps_ecs, steps_soma, steps_neu, 0]"""
    n_sim = ipar[0]
    sps = ipar[1]
    n_shapes = ipar[2]
    C = ipar[3]
    n_rot = ipar[4]
    sig_i = par[0]
    sig_e = par[1]
    p_s = par[2]
    p_n = par[3]
    p_cap = par[4]
    pei_s = par[5]
    pei_n = par[6]
    pei_cap = par[7]
    ts = par[8]
    L = gp[0]
    a = gp[1]
    R_s = gp[2]
    rn = gp[3]
    R2 = R_s * R_s
    rn2 = rn * rn

    _seed_state(st, base_seed, ens, wid)
    sc[20] = 0.0
    sc[21] = 0.0
    # --- initial position uniform in the box, classify
    x0 = L * _unif(st)
    y0 = L * _unif(st)
    z0 = L * _unif(st)
    comp, i1, i2, i3, f1, f2, f3 = _classify(x0, y0, z0, sph_c, cell_list, rod_n, rod_lo, rod_hi, gp, gi)
    ux = 0.0
    uy = 0.0
    uz = 0.0
    fam = 0
    ci = 0
    cj = 0
    slo = 0.0
    shi = 0.0
    if comp == 1:
        ux = f1
        uy = f2
        uz = f3
    elif comp == 2:
        fam = i1
        ci = i2
        cj = i3
        slo = f1
        shi = f2
    # --- Haar random base rotation
    a0, a1, a2, a3 = 0.0, 0.0, 0.0, 1.0
    while True:
        g0, g1 = _bm(st)
        g2, g3 = _bm(st)
        nq = g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3
        if nq > 1e-24:
            nq = math.sqrt(nq)
            a0 = g0 / nq
            a1 = g1 / nq
            a2 = g2 / nq
            a3 = g3 / nq
            break
    _quat_to_mat(a0, a1, a2, a3, sc, 0)

    for i in range(n_shapes):
        W[i, 0] = 0.0
        W[i, 1] = 0.0
        W[i, 2] = 0.0
    for i in range(8):
        out_cnt[i] = 0.0

    rx = 0.0
    ry = 0.0
    rz = 0.0
    n_ex_s = 0
    n_ex_n = 0
    n_en_s = 0
    n_en_n = 0
    n_t0 = 0
    n_t1 = 0
    n_t2 = 0
    for m in range(n_sim + 1):
        if m % OCC_EVERY == 0:
            out_occ[comp, m // OCC_EVERY] += 1
        if m == n_sim:
            break
        dyx = 0.0
        dyy = 0.0
        dyz = 0.0
        for _s in range(sps):
            px = rx
            py = ry
            pz = rz
            gx = x0 + rx
            gy = y0 + ry
            gz = z0 + rz
            if comp == 0:
                n_t0 += 1
                nx, ny, nz = _randn3(st, sc)
                dx = sig_e * nx
                dy = sig_e * ny
                dz = sig_e * nz
                c2, j1, j2, j3, h1, h2, h3 = _classify(gx + dx, gy + dy, gz + dz, sph_c, cell_list, rod_n, rod_lo,
                                                       rod_hi, gp, gi)
                if c2 == 0:
                    rx += dx
                    ry += dy
                    rz += dz
                elif c2 == 1:
                    if _unif(st) < pei_s:
                        comp = 1
                        n_en_s += 1
                        ux = h1
                        uy = h2
                        uz = h3
                        rx += dx
                        ry += dy
                        rz += dz
                else:
                    # cap crossing iff the start point is already within the rod's transverse radius
                    ax_, t1_, t2_, o1_, o2_ = _fam_axes(j1)
                    q1 = _pick(t1_, gx, gy, gz) - (j2 + o1_) * a
                    q2 = _pick(t2_, gx, gy, gz) - (j3 + o2_) * a
                    pe = pei_n
                    if q1 * q1 + q2 * q2 <= rn2:
                        pe = pei_cap
                    if _unif(st) < pe:
                        comp = 2
                        n_en_n += 1
                        fam = j1
                        ci = j2
                        cj = j3
                        slo = h1
                        shi = h2
                        rx += dx
                        ry += dy
                        rz += dz
            elif comp == 1:
                n_t1 += 1
                nx, ny, nz = _randn3(st, sc)
                dx = sig_i * nx
                dy = sig_i * ny
                dz = sig_i * nz
                qx = ux + dx
                qy = uy + dy
                qz = uz + dz
                if qx * qx + qy * qy + qz * qz <= R2:
                    ux = qx
                    uy = qy
                    uz = qz
                    rx += dx
                    ry += dy
                    rz += dz
                elif _unif(st) < p_s:
                    c2, j1, j2, j3, h1, h2, h3 = _classify(gx + dx, gy + dy, gz + dz, sph_c, cell_list, rod_n,
                                                           rod_lo, rod_hi, gp, gi)
                    if c2 == 0:
                        comp = 0
                        n_ex_s += 1
                        rx += dx
                        ry += dy
                        rz += dz
            else:
                n_t2 += 1
                nx, ny, nz = _randn3(st, sc)
                dx = sig_i * nx
                dy = sig_i * ny
                dz = sig_i * nz
                ax, t1, t2, o1, o2 = _fam_axes(fam)
                d1 = _pick(t1, gx, gy, gz) - (ci + o1) * a
                d2 = _pick(t2, gx, gy, gz) - (cj + o2) * a
                D1 = _pick(t1, dx, dy, dz)
                D2 = _pick(t2, dx, dy, dz)
                s2 = _pick(ax, gx, gy, gz) + _pick(ax, dx, dy, dz)
                trans_ok = (d1 + D1) * (d1 + D1) + (d2 + D2) * (d2 + D2) <= rn2
                ax_ok = (s2 >= slo) and (s2 <= shi)
                if trans_ok and ax_ok:
                    rx += dx
                    ry += dy
                    rz += dz
                else:
                    ex = False
                    if not trans_ok:
                        if _unif(st) < p_n:
                            ex = True
                    if not ax_ok:
                        if _unif(st) < p_cap:
                            ex = True
                    if ex:
                        c2, j1, j2, j3, h1, h2, h3 = _classify(gx + dx, gy + dy, gz + dz, sph_c, cell_list, rod_n,
                                                               rod_lo, rod_hi, gp, gi)
                        if c2 == 0:
                            comp = 0
                            n_ex_n += 1
                            rx += dx
                            ry += dy
                            rz += dz
                    else:
                        # reject the violating component(s) only
                        if ax == 0:
                            if ax_ok:
                                rx += dx
                            if trans_ok:
                                ry += dy
                                rz += dz
                        elif ax == 1:
                            if ax_ok:
                                ry += dy
                            if trans_ok:
                                rx += dx
                                rz += dz
                        else:
                            if ax_ok:
                                rz += dz
                            if trans_ok:
                                rx += dx
                                ry += dy
            dyx += px + rx
            dyy += py + ry
            dyz += pz + rz
        dyx *= 0.5 * ts
        dyy *= 0.5 * ts
        dyz *= 0.5 * ts
        for i in range(n_shapes):
            f = shapes[i, m]
            if f != 0.0:
                W[i, 0] += f * dyx
                W[i, 1] += f * dyy
                W[i, 2] += f * dyz
    out_cnt[0] = n_ex_s
    out_cnt[1] = n_ex_n
    out_cnt[2] = n_en_s
    out_cnt[3] = n_en_n
    out_cnt[4] = n_t0
    out_cnt[5] = n_t1
    out_cnt[6] = n_t2

    # --- signal evaluation (identical to walker_neuropil.simulate_walker)
    for c in range(C):
        out_sig[c] = 0.0
    for j in range(n_rot):
        for i in range(3):
            for k in range(3):
                v = 0.0
                for l in range(3):
                    v += rot32[j, i, l] * sc[l * 3 + k]
                sc[9 + i * 3 + k] = v
        for c in range(C):
            ng_ = col_ng[c]
            sig = 1.0
            for g in range(ng_):
                phi = 0.0
                for t in range(3):
                    s_i = term_shape[c, g, t]
                    if s_i < 0:
                        continue
                    n0 = term_n[c, g, t, 0]
                    n1 = term_n[c, g, t, 1]
                    n2 = term_n[c, g, t, 2]
                    q0 = sc[9] * n0 + sc[12] * n1 + sc[15] * n2
                    q1 = sc[10] * n0 + sc[13] * n1 + sc[16] * n2
                    q2 = sc[11] * n0 + sc[14] * n1 + sc[17] * n2
                    phi += GAMMA * term_G[c, g, t] * 1e-9 * (W[s_i, 0] * q0 + W[s_i, 1] * q1 + W[s_i, 2] * q2)
                sig *= math.cos(phi)
            out_sig[c] += sig
    inv = 1.0 / n_rot
    for c in range(C):
        out_sig[c] *= inv


# ============================================================ launchers
@njit(parallel=True)
def _cpu_launch(n_walkers, ens, base_seed, ipar, par, gp, gi, sph_c, cell_list, rod_n, rod_lo, rod_hi,
                shapes, col_ng, term_shape, term_G, term_n, rot32, out_sig, out_occ, out_cnt):
    n_shapes = shapes.shape[0]
    for w in prange(n_walkers):
        st = np.empty(4, np.uint64)
        sc = np.empty(24, np.float64)
        W = np.empty((n_shapes, 3), np.float64)
        simulate_walker3d(w, ens, base_seed, ipar, par, gp, gi, sph_c, cell_list, rod_n, rod_lo, rod_hi, shapes,
                          col_ng, term_shape, term_G, term_n, rot32, W, st, sc, out_sig[w], out_occ[w], out_cnt[w])


@cuda.jit
def _gpu_kernel(n_total, n_per_ens, ens, base_seed, ipar, par, gp, gi, sph_c, cell_list, rod_n, rod_lo, rod_hi,
                shapes, col_ng, term_shape, term_G, term_n, rot32, Wscr, out_sig, out_occ, out_cnt):
    w = cuda.grid(1)
    if w >= n_total:
        return
    st = cuda.local.array(4, np.uint64)
    sc = cuda.local.array(24, np.float64)
    simulate_walker3d(w % n_per_ens, ens + w // n_per_ens, base_seed, ipar, par, gp, gi, sph_c, cell_list, rod_n,
                      rod_lo, rod_hi, shapes, col_ng, term_shape, term_G, term_n, rot32, Wscr[w], st, sc,
                      out_sig[w], out_occ[w], out_cnt[w])


# ============================================================ run
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    return o


def _params(theta, ts):
    v_i, phi, R_s, kappa, D_i = [float(x) for x in theta]
    cal = calibrate_membrane(R_s, R_N, D_i, ts, kappa)
    p_s, p_n = cal['p_s'], cal['p_n']
    p_cap = kappa * math.sqrt(math.pi * ts / D_i)
    r = math.sqrt(D_i / D0)
    par = np.array([math.sqrt(2 * D_i * ts), math.sqrt(2 * D0 * ts), p_s, p_n, p_cap, p_s * r, p_n * r, p_cap * r, ts])
    return par, cal, dict(p_s=p_s, p_n=p_n, p_cap=p_cap, p_ei_s=p_s * r, p_ei_n=p_n * r, p_ei_cap=p_cap * r)


def run_walkers3d(geo, theta, enc, ens, n_walkers, seed, ts=1e-3, device='cpu', n_strides=N_STRIDES, n_batch=1):
    """Per-walker outputs for ensembles ens..ens+n_batch-1: (sig (n,C), occ (n,3,35) int32, cnt (n,8))."""
    par, cal, pinfo = _params(theta, ts)
    shapes, ng, tsh, tG, tn = _prep_enc(enc)
    if shapes.shape[1] < n_strides:
        raise ValueError("encoding shorter than n_strides")
    C = ng.shape[0]
    sps = int(round(H_STRIDE / ts))
    ipar = np.array([n_strides, sps, shapes.shape[0], C, N_ROT], np.int64)
    n_tot = n_walkers * n_batch
    out_sig = np.zeros((n_tot, C))
    out_occ = np.zeros((n_tot, 3, N_OCC), np.int32)
    out_cnt = np.zeros((n_tot, 8))
    g = [geo[k] for k in ('gp', 'gi', 'sph_c', 'cell_list', 'rod_n', 'rod_lo', 'rod_hi')]
    if device == 'cpu':
        _cpu_launch(n_walkers, ens, seed, ipar, par, *g, shapes, ng, tsh, tG, tn, ROT32, out_sig, out_occ, out_cnt)
    else:
        d = cuda.to_device
        d_sig = d(out_sig)
        d_occ = d(out_occ)
        d_cnt = d(out_cnt)
        d_W = cuda.device_array((n_tot, shapes.shape[0], 3), np.float64)
        bs = 128
        _gpu_kernel[(n_tot + bs - 1) // bs, bs](n_tot, n_walkers, ens, seed, d(ipar), d(par), *[d(x) for x in g],
                                                 d(shapes), d(ng), d(tsh), d(tG), d(tn), d(ROT32), d_W, d_sig,
                                                 d_occ, d_cnt)
        out_sig = d_sig.copy_to_host()
        out_occ = d_occ.copy_to_host()
        out_cnt = d_cnt.copy_to_host()
        del d_W
    return out_sig, out_occ, out_cnt, cal, pinfo


def run_x3d_point(theta, enc, n_ens, n_walkers, seed, ts=1e-3, device='gpu', n_strides=N_STRIDES, geometry=None,
                  max_threads=200000, max_scratch_bytes=1.0e9):
    """Run the explicit-3D cross-check for one theta.  Geometry is built from `seed` (or passed in)."""
    t_start = time.time()
    geo = geometry if geometry is not None else build_geometry(theta, seed)
    meta = geo['meta']
    shapes = _prep_enc(enc)[0]
    n_shapes = shapes.shape[0]
    nb = 1
    if device == 'gpu':
        nb = max(1, min(n_ens, max_threads // max(n_walkers, 1),
                        int(max_scratch_bytes // (n_walkers * n_shapes * 24))))
    S_ens, occ_ens, kr_ens = [], [], []
    ent = np.zeros(2)
    ext = np.zeros(2)
    steps = np.zeros(3)
    t_sim = time.time()
    for e0 in range(0, n_ens, nb):
        b = min(nb, n_ens - e0)
        sig_all, occ_all, cnt_all, cal, pinfo = run_walkers3d(geo, theta, enc, e0, n_walkers, seed, ts, device,
                                                              n_strides, n_batch=b)
        for j in range(b):
            sl = slice(j * n_walkers, (j + 1) * n_walkers)
            S_ens.append(sig_all[sl].sum(0) / n_walkers)
            o = occ_all[sl].sum(0).astype(np.float64) / n_walkers
            o[:, n_strides // OCC_EVERY + 1:] = np.nan
            occ_ens.append(o)
            c = cnt_all[sl].sum(0)
            t_s = c[5] * ts * 1e-3
            t_n = c[6] * ts * 1e-3
            kr_ens.append([c[0] / t_s if t_s > 0 else np.nan, c[1] / t_n if t_n > 0 else np.nan])
            ext += c[0:2]
            ent += c[2:4]
            steps += c[4:7]
    t_sim = time.time() - t_sim
    S_ens = np.array(S_ens)
    occ_ens = np.array(occ_ens)
    kr_ens = np.array(kr_ens)
    sd = lambda x: (x.std(axis=0, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else np.full(x.shape[1:], np.nan)
    theta_real = [meta['v_i'], meta['phi'], float(theta[2]), float(theta[3]), float(theta[4])]
    meta_out = dict(meta, p=pinfo, calibration=cal, entries=ent, exits=ext, walker_steps_by_class=steps,
                    n_strides=n_strides, ts=ts)
    return dict(S_mean=S_ens.mean(0), S_se=sd(S_ens).astype(np.float32), S_ens=S_ens,
                occ_mean=np.nanmean(occ_ens, axis=0) if len(occ_ens) else None, occ_se=sd(occ_ens), occ_ens=occ_ens,
                k_real=np.nanmean(kr_ens, axis=0) if np.any(np.isfinite(kr_ens)) else np.full(2, np.nan),
                k_real_ens=kr_ens, theta_realised=theta_real, geometry=_jsonable(meta_out),
                walker_steps_per_s=float(steps.sum() / t_sim), runtime_s=time.time() - t_start, sim_time_s=t_sim)
