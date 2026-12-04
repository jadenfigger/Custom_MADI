"""Boundary-hit geometric-exchange Monte Carlo walker (SPEC sections 0-2.4).

Units: um, ms, um^2/ms, kappa um/ms, G in T/m, W in um*ms.  One physics core
(`simulate_walker`, numba njit) is shared by the CPU launcher (prange) and the
GPU kernel (one thread per walker), with a pure-uint64 splitmix64/xoshiro256**
RNG so both devices follow the same stream for the same (seed, ensemble, walker).
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import cuda, njit, prange
from scipy import integrate
from scipy.stats import ncx2, qmc

GAMMA = 2.6752218744e8
H_STRIDE = 0.5
N_STRIDES = 680
N_OCC = 35
OCC_EVERY = 20
N_ROT = 32
D0 = 3.0
R_N = 0.5

# ---------------------------------------------------------------- RNG
_GOLD = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_K2 = np.uint64(0xD6E8FEB86659FD93)
_K3 = np.uint64(0xA0761D6478BD642F)
_FIVE = np.uint64(5)
_NINE = np.uint64(9)
_INV53 = 1.0 / 9007199254740992.0
_TWO_PI = 2.0 * math.pi


@njit
def _sm64(x):
    x = x + _GOLD
    z = x
    z = (z ^ (z >> np.uint64(30))) * _M1
    z = (z ^ (z >> np.uint64(27))) * _M2
    z = z ^ (z >> np.uint64(31))
    return x, z


@njit
def _seed_state(st, base_seed, ens, wid):
    s = np.uint64(base_seed)
    s, z = _sm64(s)
    s = z ^ (np.uint64(ens + 1) * _K2)
    s, z = _sm64(s)
    s = z ^ (np.uint64(wid + 1) * _K3)
    s, z = _sm64(s)
    x = z
    for i in range(4):
        x, z = _sm64(x)
        st[i] = z
    if st[0] == np.uint64(0) and st[1] == np.uint64(0):
        st[0] = _GOLD


@njit
def _next_u64(st):
    s0 = st[0]
    s1 = st[1]
    s2 = st[2]
    s3 = st[3]
    r = s1 * _FIVE
    r = (r << np.uint64(7)) | (r >> np.uint64(57))
    r = r * _NINE
    t = s1 << np.uint64(17)
    s2 = s2 ^ s0
    s3 = s3 ^ s1
    s1 = s1 ^ s2
    s0 = s0 ^ s3
    s2 = s2 ^ t
    s3 = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
    st[0] = s0
    st[1] = s1
    st[2] = s2
    st[3] = s3
    return r


@njit
def _unif(st):
    return np.float64(_next_u64(st) >> np.uint64(11)) * _INV53


@njit
def _bm(st):
    u1 = (np.float64(_next_u64(st) >> np.uint64(11)) + 1.0) * _INV53
    u2 = np.float64(_next_u64(st) >> np.uint64(11)) * _INV53
    r = math.sqrt(-2.0 * math.log(u1))
    th = _TWO_PI * u2
    return r * math.cos(th), r * math.sin(th)


@njit
def _randn3(st, sc):
    """3 normals from 1.5 Box-Muller pairs on average: the spare normal is cached in sc[20] (flag sc[21])."""
    a, b = _bm(st)
    if sc[21] != 0.0:
        sc[21] = 0.0
        return a, b, sc[20]
    c, d = _bm(st)
    sc[20] = d
    sc[21] = 1.0
    return a, b, c


@njit
def _isotropic(st, sc):
    while True:
        x, y, z = _randn3(st, sc)
        n2 = x * x + y * y + z * z
        if n2 > 1e-24:
            n = math.sqrt(n2)
            return x / n, y / n, z / n


@njit
def _basis(ax, ay, az):
    if abs(az) < 0.9:
        # a x z
        ex, ey, ez = ay, -ax, 0.0
    else:
        # a x x
        ex, ey, ez = 0.0, az, -ay
    n = math.sqrt(ex * ex + ey * ey + ez * ez)
    ex /= n
    ey /= n
    ez /= n
    fx = ay * ez - az * ey
    fy = az * ex - ax * ez
    fz = ax * ey - ay * ex
    return ex, ey, ez, fx, fy, fz


@njit
def _home_axis(wid):
    z = 1.0 - 2.0 * (((wid + 0.5) * 0.6180339887498949) % 1.0)
    ph = _TWO_PI * ((wid * 0.6180339887498949) % 1.0)
    s = math.sqrt(max(0.0, 1.0 - z * z))
    return s * math.cos(ph), s * math.sin(ph), z


@njit
def _place_soma(st, sc, R, sig, L):
    lo3 = (R - L) ** 3
    hi3 = R ** 3
    R2 = R * R
    x = R
    y = 0.0
    z = 0.0
    for _ in range(20000):
        rho = (lo3 + (hi3 - lo3) * _unif(st)) ** (1.0 / 3.0)
        dx, dy, dz = _isotropic(st, sc)
        x = rho * dx
        y = rho * dy
        z = rho * dz
        nx, ny, nz = _randn3(st, sc)
        px = x + sig * nx
        py = y + sig * ny
        pz = z + sig * nz
        if px * px + py * py + pz * pz > R2:
            return x, y, z
    return x, y, z


@njit
def _place_neurite(st, sc, rn, sig, L, ax, ay, az):
    lo2 = (rn - L) ** 2
    hi2 = rn * rn
    ex, ey, ez, fx, fy, fz = _basis(ax, ay, az)
    x = rn * ex
    y = rn * ey
    z = rn * ez
    for _ in range(20000):
        rho = math.sqrt(lo2 + (hi2 - lo2) * _unif(st))
        ph = _TWO_PI * _unif(st)
        c = rho * math.cos(ph)
        s = rho * math.sin(ph)
        x = c * ex + s * fx
        y = c * ey + s * fy
        z = c * ez + s * fz
        nx, ny, nz = _randn3(st, sc)
        dd = nx * ax + ny * ay + nz * az
        px = x + sig * (nx - dd * ax)
        py = y + sig * (ny - dd * ay)
        pz = z + sig * (nz - dd * az)
        if px * px + py * py + pz * pz > hi2:
            return x, y, z
    return x, y, z


@njit
def simulate_walker(wid, ens, base_seed, ipar, par, shapes, col_ng, term_shape, term_G, term_n,
                    rot32, W, st, sc, out_sig, out_occ, out_cnt, snap_at, out_snap):
    """Simulate one walker and write its signal row / occupancy / counters / kappa-score snapshots.

    ipar = [n_sim, sps, axis_mode, n_shapes, C, n_rot]
    par  = [R_s, r_n, sig_i, sig_e, p_s, p_n, h_s, h_n, f_s, f_n, f_e, ts, L_s, L_n, kappa, c_s, c_n, a_h]
           c_s = dp_s/dkappa, c_n = dp_n/dkappa, a_h = d(h_s+h_n)/dkappa (all probabilities are linear in kappa)
    out_cnt = [exits_s, exits_n, entries_s, entries_n, steps_ecs, steps_soma, steps_neu, 0]
    snap_at[m] = k >= 0: after stride m, write the likelihood-ratio score d log P(path)/dkappa to out_snap[k].
    The score uses only the Bernoulli membrane / influx decisions (no extra random draws), so trajectories are
    unchanged: accepted event +1/kappa, rejected wall hit -c/(1-p), ECS step without entry -a_h/(1-h_s-h_n).
    """
    n_sim = ipar[0]
    sps = ipar[1]
    axis_mode = ipar[2]
    n_shapes = ipar[3]
    C = ipar[4]
    n_rot = ipar[5]
    R_s = par[0]
    r_n = par[1]
    sig_i = par[2]
    sig_e = par[3]
    p_s = par[4]
    p_n = par[5]
    h_s = par[6]
    h_n = par[7]
    f_s = par[8]
    f_n = par[9]
    ts = par[11]
    L_s = par[12]
    L_n = par[13]
    kap = par[14]
    w_rs = par[15] / (1.0 - p_s)
    w_rn = par[16] / (1.0 - p_n)
    w_e = par[17] / (1.0 - (h_s + h_n))
    inv_kap = 1.0 / kap if kap > 0.0 else 0.0
    R2 = R_s * R_s
    rn2 = r_n * r_n
    hsn = h_s + h_n

    _seed_state(st, base_seed, ens, wid)
    sc[20] = 0.0
    sc[21] = 0.0
    hx, hy, hz = _home_axis(np.float64(wid))
    # --- initial state
    U = _unif(st)
    comp = 0
    if U < f_s:
        comp = 1
    elif U < f_s + f_n:
        comp = 2
    ax = hx
    ay = hy
    az = hz
    ux = 0.0
    uy = 0.0
    uz = 0.0
    if comp == 1:
        dx, dy, dz = _isotropic(st, sc)
        rho = R_s * _unif(st) ** (1.0 / 3.0)
        ux = rho * dx
        uy = rho * dy
        uz = rho * dz
    elif comp == 2:
        ex, ey, ez, fx, fy, fz = _basis(ax, ay, az)
        rho = r_n * math.sqrt(_unif(st))
        ph = _TWO_PI * _unif(st)
        c = rho * math.cos(ph)
        s = rho * math.sin(ph)
        ux = c * ex + s * fx
        uy = c * ey + s * fy
        uz = c * ez + s * fz
    # --- Haar random base rotation (unit quaternion from 4 normals)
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
    n_rj_s = 0
    n_rj_n = 0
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
            if comp == 0:
                n_t0 += 1
                U = _unif(st)
                if U < h_s:
                    comp = 1
                    n_en_s += 1
                    ux, uy, uz = _place_soma(st, sc, R_s, sig_i, L_s)
                elif U < hsn:
                    comp = 2
                    n_en_n += 1
                    if axis_mode == 0:
                        ax, ay, az = _isotropic(st, sc)
                    else:
                        ax = hx
                        ay = hy
                        az = hz
                    ux, uy, uz = _place_neurite(st, sc, r_n, sig_i, L_n, ax, ay, az)
                else:
                    nx, ny, nz = _randn3(st, sc)
                    rx += sig_e * nx
                    ry += sig_e * ny
                    rz += sig_e * nz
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
                    comp = 0
                    n_ex_s += 1
                    rx += dx
                    ry += dy
                    rz += dz
                else:
                    n_rj_s += 1
            else:
                n_t2 += 1
                nx, ny, nz = _randn3(st, sc)
                dx = sig_i * nx
                dy = sig_i * ny
                dz = sig_i * nz
                da = dx * ax + dy * ay + dz * az
                tx = dx - da * ax
                ty = dy - da * ay
                tz = dz - da * az
                qx = ux + tx
                qy = uy + ty
                qz = uz + tz
                if qx * qx + qy * qy + qz * qz <= rn2:
                    ux = qx
                    uy = qy
                    uz = qz
                    rx += dx
                    ry += dy
                    rz += dz
                elif _unif(st) < p_n:
                    comp = 0
                    n_ex_n += 1
                    rx += dx
                    ry += dy
                    rz += dz
                else:
                    n_rj_n += 1
                    rx += da * ax
                    ry += da * ay
                    rz += da * az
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
        k_snap = snap_at[m]
        if k_snap >= 0:
            out_snap[k_snap] = ((n_ex_s + n_ex_n + n_en_s + n_en_n) * inv_kap - n_rj_s * w_rs - n_rj_n * w_rn
                                - (n_t0 - n_en_s - n_en_n) * w_e)
    out_cnt[0] = n_ex_s
    out_cnt[1] = n_ex_n
    out_cnt[2] = n_en_s
    out_cnt[3] = n_en_n
    out_cnt[4] = n_t0
    out_cnt[5] = n_t1
    out_cnt[6] = n_t2

    # --- signal evaluation: R = ROT32[j] @ Q_w ; phase = GAMMA*G*1e-9*(W . R^T n)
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
            ng = col_ng[c]
            sig = 1.0
            for g in range(ng):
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


@njit
def _quat_to_mat(w, x, y, z, sc, off):
    sc[off + 0] = 1.0 - 2.0 * (y * y + z * z)
    sc[off + 1] = 2.0 * (x * y - z * w)
    sc[off + 2] = 2.0 * (x * z + y * w)
    sc[off + 3] = 2.0 * (x * y + z * w)
    sc[off + 4] = 1.0 - 2.0 * (x * x + z * z)
    sc[off + 5] = 2.0 * (y * z - x * w)
    sc[off + 6] = 2.0 * (x * z - y * w)
    sc[off + 7] = 2.0 * (y * z + x * w)
    sc[off + 8] = 1.0 - 2.0 * (x * x + y * y)


# ---------------------------------------------------------------- launchers
@njit(parallel=True)
def _cpu_launch(n_walkers, ens, base_seed, ipar, par, shapes, col_ng, term_shape, term_G, term_n,
                rot32, out_sig, out_occ, out_cnt, snap_at, out_snap):
    n_shapes = shapes.shape[0]
    for w in prange(n_walkers):
        st = np.empty(4, np.uint64)
        sc = np.empty(24, np.float64)
        W = np.empty((n_shapes, 3), np.float64)
        simulate_walker(w, ens, base_seed, ipar, par, shapes, col_ng, term_shape, term_G, term_n,
                        rot32, W, st, sc, out_sig[w], out_occ[w], out_cnt[w], snap_at, out_snap[w])


@cuda.jit
def _gpu_kernel(n_total, n_per_ens, ens, base_seed, ipar, par, shapes, col_ng, term_shape, term_G, term_n,
                rot32, Wscr, out_sig, out_occ, out_cnt, snap_at, out_snap):
    w = cuda.grid(1)
    if w >= n_total:
        return
    st = cuda.local.array(4, np.uint64)
    sc = cuda.local.array(24, np.float64)
    simulate_walker(w % n_per_ens, ens + w // n_per_ens, base_seed, ipar, par, shapes, col_ng, term_shape, term_G, term_n,
                    rot32, Wscr[w], st, sc, out_sig[w], out_occ[w], out_cnt[w], snap_at, out_snap[w])


# ---------------------------------------------------------------- calibration / tissue
def make_rot32():
    """32 deterministic rotation matrices: Sobol(3) points 1..32 (0 skipped) -> Shoemake quaternions."""
    u = qmc.Sobol(d=3, scramble=False).random_base2(6)[1:N_ROT + 1]
    out = np.empty((N_ROT, 3, 3))
    for j, (u1, u2, u3) in enumerate(u):
        q = np.array([math.sqrt(1 - u1) * math.sin(2 * math.pi * u2), math.sqrt(1 - u1) * math.cos(2 * math.pi * u2),
                      math.sqrt(u1) * math.sin(2 * math.pi * u3), math.sqrt(u1) * math.cos(2 * math.pi * u3)])
        x, y, z, w = q
        out[j] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    return out


ROT32 = make_rot32()


def calibrate_membrane(R_s, r_n, D_i, ts, kappa=None, f_s=None, f_n=None, f_e=None):
    """Exact Gaussian-step flux factor (SPEC 2.1). kappa/f_* optional (needed for p and h)."""
    sig = math.sqrt(2.0 * D_i * ts)
    s2 = sig * sig
    lo = max(0.0, R_s - 14.0 * sig)
    fs = lambda r: r * r * ncx2.sf(R_s ** 2 / s2, 3, r * r / s2)
    I_sph = 3.0 / R_s ** 3 * integrate.quad(fs, lo, R_s, epsabs=0, epsrel=1e-11, limit=400)[0]
    lo = max(0.0, r_n - 14.0 * sig)
    fc = lambda r: r * ncx2.sf(r_n ** 2 / s2, 2, r * r / s2)
    I_cyl = 2.0 / r_n ** 2 * integrate.quad(fc, lo, r_n, epsabs=0, epsrel=1e-11, limit=400)[0]
    out = dict(I_sphere=I_sph, I_cyl=I_cyl, sigma_i=sig, ts=ts)
    if kappa is None:
        return out
    ks = kappa * 3.0 / R_s
    kn = kappa * 2.0 / r_n
    p_s = 0.0 if kappa == 0 else ks * ts / I_sph
    p_n = 0.0 if kappa == 0 else kn * ts / I_cyl
    p_eq5 = kappa * math.sqrt(6.0 * ts / D_i)
    if p_s >= 1 or p_n >= 1:
        raise ValueError(f"transmission probability >= 1 (p_s={p_s}, p_n={p_n})")
    out.update(p_s=p_s, p_n=p_n, p_eq5=p_eq5, p_eq5_ratio_s=(p_eq5 / p_s if p_s > 0 else float('nan')),
               p_eq5_ratio_n=(p_eq5 / p_n if p_n > 0 else float('nan')), k_se_nom=ks, k_ne_nom=kn)
    if f_e is not None:
        if f_e <= 0:
            raise ValueError("f_e = 0")
        h_s = (f_s / f_e) * ks * ts
        h_n = (f_n / f_e) * kn * ts
        if h_s + h_n >= 0.05:
            raise ValueError(f"h_s+h_n = {h_s + h_n} >= 0.05")
        out.update(h_s=h_s, h_n=h_n)
    return out


def tissue_params(theta, ts):
    v_i, phi, R_s, kappa, D_i = [float(x) for x in theta]
    f_s = v_i * phi
    f_n = v_i * (1.0 - phi)
    f_e = 1.0 - v_i
    D_e = D0 / (1.0 + 0.8 * v_i)
    cal = calibrate_membrane(R_s, R_N, D_i, ts, kappa, f_s, f_n, f_e)
    return dict(v_i=v_i, phi=phi, R_s=R_s, r_n=R_N, kappa=kappa, D_i=D_i, D_e=D_e, f_s=f_s, f_n=f_n, f_e=f_e,
                sig_i=math.sqrt(2 * D_i * ts), sig_e=math.sqrt(2 * D_e * ts), p_s=cal['p_s'], p_n=cal['p_n'],
                h_s=cal['h_s'], h_n=cal['h_n'], k_se_nom=cal['k_se_nom'], k_ne_nom=cal['k_ne_nom'], calibration=cal,
                # kappa-derivatives of the (kappa-linear) transition probabilities, for the likelihood-ratio score
                dps_dk=3.0 / R_s * ts / cal['I_sphere'], dpn_dk=2.0 / R_N * ts / cal['I_cyl'],
                dh_dk=(f_s / f_e) * 3.0 / R_s * ts + (f_n / f_e) * 2.0 / R_N * ts)


def column_end_strides(shapes, term_shape):
    """Last stride (0-based) carrying gradient for each column; -1 for columns with no gradient terms (b=0)."""
    shapes = np.asarray(shapes)
    nz = shapes != 0.0
    last = np.where(nz.any(axis=1), shapes.shape[1] - 1 - np.argmax(nz[:, ::-1], axis=1), -1)
    ts_ = np.asarray(term_shape)
    end = np.full(ts_.shape[0], -1, np.int64)
    for c in range(ts_.shape[0]):
        used = ts_[c][ts_[c] >= 0]
        if used.size:
            end[c] = int(last[used].max())
    return end


def score_snapshot_map(shapes, term_shape, n_sim):
    """snap_at (n_sim,) int32: snapshot slot after stride m, or -1; col_k (C,) slot used by each column."""
    end = column_end_strides(shapes, term_shape)
    end = np.where(end < 0, 0, end)  # b=0 columns: any slot works (signal is constant, covariance exactly 0)
    uniq = np.unique(end)
    snap_at = -np.ones(max(int(n_sim), 1), np.int32)
    snap_at[uniq] = np.arange(uniq.size, dtype=np.int32)
    col_k = np.searchsorted(uniq, end).astype(np.int64)
    return snap_at, col_k, uniq


# ---------------------------------------------------------------- encodings
def _get(enc, key):
    return enc[key] if isinstance(enc, dict) else getattr(enc, key)


def _lobe(n_cells, h=H_STRIDE, delta=10.0):
    k = int(round(delta / h))
    v = np.ones(k + 1)
    v[0] = v[-1] = 0.5
    return v


def shape_b_unit(f, h=H_STRIDE):
    """Exact integral of Q(t)^2 dt (ms^3) for piecewise-constant cell-average f (dimensionless)."""
    q = np.concatenate([[0.0], np.cumsum(f) * h])
    return float(np.sum(h * (q[:-1] ** 2 + q[:-1] * q[1:] + q[1:] ** 2) / 3.0))


def G_from_b(b_smm2, f, h=H_STRIDE):
    Iq = shape_b_unit(f, h) * 1e-9  # s^3
    return math.sqrt(b_smm2 * 1e6 / (GAMMA ** 2 * Iq))


def make_test_encoding(delta=10.0, Delta=20.0, bvals=(0.0, 500.0, 1000.0, 2000.0), t0_ms=1.0):
    """Tiny PGSE encoding for tests: x-gradient PGSE columns + 2-term and 2-group columns."""
    h = H_STRIDE
    lobe = _lobe(None, h, delta)
    s0 = np.zeros(N_STRIDES)
    c0 = int(round(t0_ms / h))
    s0[c0:c0 + len(lobe)] = lobe
    c1 = c0 + int(round(Delta / h))
    s0[c1:c1 + len(lobe)] = -lobe
    s1 = np.zeros(N_STRIDES)
    off = c1 + len(lobe) + 4
    s1[off:off + len(lobe)] = lobe
    s1[off + int(round(Delta / h)):off + int(round(Delta / h)) + len(lobe)] = -lobe
    shapes = np.vstack([s0, s1])
    cols = []  # (ngroups, [(shape,b,n) per group-terms])
    x, y, z = np.array([1., 0, 0]), np.array([0., 1, 0]), np.array([0., 0, 1])
    meta = []
    C = len(bvals) + 3
    ng = np.ones(C, np.int32)
    ts_ = -np.ones((C, 2, 3), np.int32)
    tG = np.zeros((C, 2, 3))
    tn = np.zeros((C, 2, 3, 3))
    bexp = np.zeros(C)
    for i, b in enumerate(bvals):
        ts_[i, 0, 0] = 0
        tG[i, 0, 0] = G_from_b(b, s0) if b > 0 else 0.0
        tn[i, 0, 0] = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0)][i % 4]
        bexp[i] = b
    i = len(bvals)
    # two terms on one group: G x + G y same shape -> b_eff = 2 b
    b = 500.0
    G = G_from_b(b, s0)
    ts_[i, 0, 0] = 0; tG[i, 0, 0] = G; tn[i, 0, 0] = x
    ts_[i, 0, 1] = 0; tG[i, 0, 1] = G; tn[i, 0, 1] = y
    bexp[i] = 2 * b
    # two groups: shape0 (x) then shape1 (z), b=500 each -> product, b_eff = 1000
    i += 1
    ng[i] = 2
    ts_[i, 0, 0] = 0; tG[i, 0, 0] = G_from_b(500.0, s0); tn[i, 0, 0] = x
    ts_[i, 1, 0] = 1; tG[i, 1, 0] = G_from_b(500.0, s1); tn[i, 1, 0] = z
    bexp[i] = 1000.0
    # single group shape1 diag direction b=1000
    i += 1
    ts_[i, 0, 0] = 1; tG[i, 0, 0] = G_from_b(1000.0, s1); tn[i, 0, 0] = np.array([1., 1., 1.]) / math.sqrt(3)
    bexp[i] = 1000.0
    return dict(shapes=shapes, col_ngroups=ng, term_shape=ts_, term_G=tG, term_n=tn, b_exp_smm2=bexp)


def make_dummy_encoding(n_shapes=60, C=200, seed=0):
    """Fabricated full-duration encoding for benchmarking."""
    rng = np.random.default_rng(seed)
    shapes = rng.normal(size=(n_shapes, N_STRIDES))
    shapes /= np.abs(shapes).max()
    ng = np.where(rng.random(C) < 0.3, 2, 1).astype(np.int32)
    ts_ = -np.ones((C, 2, 3), np.int32)
    tG = np.zeros((C, 2, 3))
    tn = np.zeros((C, 2, 3, 3))
    for c in range(C):
        for g in range(ng[c]):
            for t in range(rng.integers(1, 4)):
                ts_[c, g, t] = rng.integers(0, n_shapes)
                tG[c, g, t] = rng.uniform(0.005, 0.08)
                v = rng.normal(size=3)
                tn[c, g, t] = v / np.linalg.norm(v)
    return dict(shapes=shapes, col_ngroups=ng, term_shape=ts_, term_G=tG, term_n=tn)


# ---------------------------------------------------------------- run
def _prep_enc(enc):
    shapes = np.ascontiguousarray(_get(enc, 'shapes'), dtype=np.float64)
    ng = np.ascontiguousarray(_get(enc, 'col_ngroups'), dtype=np.int32)
    tsh = np.ascontiguousarray(_get(enc, 'term_shape'), dtype=np.int32)
    tG = np.ascontiguousarray(_get(enc, 'term_G'), dtype=np.float64)
    tn = np.ascontiguousarray(_get(enc, 'term_n'), dtype=np.float64)
    return shapes, ng, tsh, tG, tn


def _n_sim(shapes, T_max_ms, full_duration):
    n_max = int(round(T_max_ms / H_STRIDE))
    nz = np.nonzero(np.any(shapes != 0.0, axis=0))[0]
    needed = int(nz.max()) + 1 if nz.size else 1
    if needed > n_max:
        raise ValueError(f"encoding extends to stride {needed} > T_max strides {n_max}")
    return n_max if full_duration else needed


def run_walkers(theta, enc, ens, n_walkers, seed, ts=1e-3, device='cpu', axis_mode='fresh', T_max_ms=340.0,
                full_duration=False, n_batch=1):
    """Run ONE ensemble (GPU: n_batch consecutive ensembles ens..ens+n_batch-1 in one launch, rows stacked).

    Returns (sig (n,C), occ (n,3,N_OCC) int32, cnt (n,8), tp, n_sim, snap (n,K), col_k (C,)): snap[:, col_k[c]] is
    each walker's kappa score d log P/dkappa (ms/um) at the end of column c's gradient waveform.
    """
    tp = tissue_params(theta, ts)
    shapes, ng, tsh, tG, tn = _prep_enc(enc)
    n_sim = _n_sim(shapes, T_max_ms, full_duration)
    sps = int(round(H_STRIDE / ts))
    C = ng.shape[0]
    L_s = min(6 * tp['sig_i'], tp['R_s'])
    L_n = min(6 * tp['sig_i'], tp['r_n'])
    par = np.array([tp['R_s'], tp['r_n'], tp['sig_i'], tp['sig_e'], tp['p_s'], tp['p_n'], tp['h_s'], tp['h_n'],
                    tp['f_s'], tp['f_n'], tp['f_e'], ts, L_s, L_n, tp['kappa'], tp['dps_dk'], tp['dpn_dk'],
                    tp['dh_dk']], np.float64)
    ipar = np.array([n_sim, sps, 0 if axis_mode == 'fresh' else 1, shapes.shape[0], C, N_ROT], np.int64)
    snap_at, col_k, uniq = score_snapshot_map(shapes, tsh, n_sim)
    n_tot = n_walkers * n_batch
    out_sig = np.zeros((n_tot, C))
    out_occ = np.zeros((n_tot, 3, N_OCC), np.int32)
    out_cnt = np.zeros((n_tot, 8))
    out_snap = np.zeros((n_tot, uniq.size))
    if device == 'cpu':
        _cpu_launch(n_walkers, ens, seed, ipar, par, shapes, ng, tsh, tG, tn, ROT32, out_sig, out_occ, out_cnt,
                    snap_at, out_snap)
    else:
        d = cuda.to_device
        d_sig = d(out_sig); d_occ = d(out_occ); d_cnt = d(out_cnt); d_snap = d(out_snap)
        d_W = cuda.device_array((n_tot, shapes.shape[0], 3), np.float64)
        bs = 128
        _gpu_kernel[(n_tot + bs - 1) // bs, bs](n_tot, n_walkers, ens, seed, d(ipar), d(par), d(shapes), d(ng), d(tsh),
                                                     d(tG), d(tn), d(ROT32), d_W, d_sig, d_occ, d_cnt, d(snap_at),
                                                     d_snap)
        out_sig = d_sig.copy_to_host(); out_occ = d_occ.copy_to_host(); out_cnt = d_cnt.copy_to_host()
        out_snap = d_snap.copy_to_host()
    return out_sig, out_occ, out_cnt, tp, n_sim, out_snap, col_k


def run_point(theta, enc, n_ens, n_walkers, seed, ts=1e-3, device='gpu', axis_mode='fresh', T_max_ms=340.0,
              full_duration=False, max_threads=200000):
    t_start = time.time()
    S_ens, occ_ens, kr_ens, ent_tot, ex_tot = [], [], [], np.zeros(2), np.zeros(2)
    dk_ens, score_ens = [], []
    # GPU: batch ensembles into one launch so small per-ensemble walker counts still fill the device
    nb = max(1, min(n_ens, max_threads // max(n_walkers, 1))) if device == 'gpu' else 1
    for e0 in range(0, n_ens, nb):
        b = min(nb, n_ens - e0)
        sig_all, occ_all, cnt_all, tp, n_sim, snap_all, col_k = run_walkers(
            theta, enc, e0, n_walkers, seed, ts, device, axis_mode, T_max_ms, full_duration, n_batch=b)
        for j in range(b):
            sl = slice(j * n_walkers, (j + 1) * n_walkers)
            sig, occ, cnt = sig_all[sl], occ_all[sl], cnt_all[sl]
            # likelihood-ratio dS/dkappa = Cov(cos phi, score) per ensemble (E[score] = 0; centring removes its noise)
            snap = snap_all[sl]
            scol = snap[:, col_k]
            dk_ens.append((sig * scol).mean(0) - sig.mean(0) * scol.mean(0))
            score_ens.append(snap.mean(0))
            S_ens.append(sig.sum(0) / n_walkers)
            o = occ.sum(0).astype(np.float64) / n_walkers
            o[:, n_sim // OCC_EVERY + 1:] = np.nan
            occ_ens.append(o)
            c = cnt.sum(0)
            t_soma = c[5] * ts * 1e-3
            t_neu = c[6] * ts * 1e-3
            kr_ens.append([c[0] / t_soma if t_soma > 0 else np.nan, c[1] / t_neu if t_neu > 0 else np.nan])
            ex_tot += c[0:2]
            ent_tot += c[2:4]
    S_ens = np.array(S_ens)
    occ_ens = np.array(occ_ens)
    kr_ens = np.array(kr_ens)
    dk_ens = np.array(dk_ens)
    score_ens = np.array(score_ens)
    nE = max(n_ens, 1)
    sd = lambda a: (a.std(axis=0, ddof=1) / math.sqrt(nE)) if n_ens > 1 else np.full(a.shape[1:], np.nan)
    return dict(S_mean=S_ens.mean(0), S_se=sd(S_ens).astype(np.float32), S_ens=S_ens,
                dSdk_mean=dk_ens.mean(0), dSdk_se=sd(dk_ens), dSdk_ens=dk_ens,
                score_mean=score_ens.mean(0), score_se=sd(score_ens),
                occ_mean=occ_ens.mean(0), occ_se=sd(occ_ens), occ_ens=occ_ens,
                k_real=np.nanmean(kr_ens, axis=0) if np.any(np.isfinite(kr_ens)) else np.full(2, np.nan),
                k_real_se=sd(kr_ens), k_real_ens=kr_ens, entries=ent_tot, exits=ex_tot,
                calibration=tp['calibration'], tissue=tp, n_sim_strides=n_sim, runtime_s=time.time() - t_start)
