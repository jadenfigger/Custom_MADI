import math
import os
import time

import numpy as np
import pytest
from numba import cuda

from analysis.neuropil_waveform_pilot.sim import explicit_3d_crosscheck as x3
from analysis.neuropil_waveform_pilot.sim import walker_neuropil as wn

GPU = cuda.is_available()
DEV = 'gpu' if GPU else 'cpu'
GM = (0.6, 0.25, 4.0, 0.06, 2.0)       # GM-like point used for geometry / equilibrium / replay
DENSE = (0.7, 0.25, 6.0, 0.02, 2.0)    # x3d entry 0 (f_n target above the a=2.2 limit)
RN = x3.R_N


@pytest.fixture(scope='module')
def enc():
    return wn.make_test_encoding()


def _geo(theta, seed):
    return x3.build_geometry(theta, seed)


def _line_dist_other_fams(p, fam, a, L):
    """Distance from points p (N,3) to the nearest axis of every family != fam (infinite periodic lattice)."""
    out = np.full(len(p), np.inf)
    for g, (ax, t1, t2, o1, o2) in enumerate(x3._FAM):
        if g == fam:
            continue
        d1 = p[:, t1] / a - o1
        d2 = p[:, t2] / a - o2
        r1 = (d1 - np.round(d1)) * a
        r2 = (d2 - np.round(d2)) * a
        out = np.minimum(out, np.hypot(r1, r2))
    return out


@pytest.mark.parametrize("theta,seed", [(GM, 5), (DENSE, 7), ((0.5, 0.3, 3.0, 0.03, 2.0), 3)])
def test_geometry(theta, seed):
    geo = _geo(theta, seed)
    M = geo['meta']
    L, a = M['L'], M['a']
    assert a >= 2.2 - 1e-12 and abs(L - M['n_cells'] * a) < 1e-9 and L <= 64.0 + 1e-9
    rng = np.random.default_rng(1)
    # -- spheres do not overlap (periodic min image)
    P = geo['sph_c'][:M['N_s_placed']]
    R = theta[2]
    if len(P) > 1:
        d = P[:, None] - P[None]
        d -= L * np.round(d / L)
        D = np.sqrt((d ** 2).sum(2)) + np.eye(len(P)) * 1e9
        assert D.min() >= 2 * R + 0.2 - 1e-9
    # -- rod-rod: points on rod lateral surfaces keep >= r_n + 0.1 from every other-family axis
    worst = np.inf
    for fam, (ax, t1, t2, o1, o2) in enumerate(x3._FAM):
        N = 20000
        i = rng.integers(0, M['n_cells'], N)
        j = rng.integers(0, M['n_cells'], N)
        ph = rng.random(N) * 2 * np.pi
        p = np.zeros((N, 3))
        p[:, ax] = rng.random(N) * L
        p[:, t1] = (i + o1) * a + RN * np.cos(ph)
        p[:, t2] = (j + o2) * a + RN * np.sin(ph)
        worst = min(worst, (_line_dist_other_fams(p, fam, a, L) - RN).min())
    assert worst >= 0.1 - 1e-9, worst
    # -- rods clipped away from spheres: lateral-surface AND flat-cap points of rod segments stay >= 0.2 from spheres
    gargs = [geo[k] for k in ('sph_c', 'cell_list', 'rod_n', 'rod_lo', 'rod_hi', 'gp', 'gi')]
    min_clear = np.inf
    n_checked = 0
    for fam, (ax, t1, t2, o1, o2) in enumerate(x3._FAM):
        pts_axis = np.zeros((40000, 3))
        ii = rng.integers(0, M['n_cells'], 40000)
        jj = rng.integers(0, M['n_cells'], 40000)
        pts_axis[:, ax] = rng.random(40000) * L
        pts_axis[:, t1] = (ii + o1) * a
        pts_axis[:, t2] = (jj + o2) * a
        cls = x3._classify_many(pts_axis, *gargs)
        keep = cls == 2
        pa = pts_axis[keep]
        ph = rng.random(len(pa)) * 2 * np.pi
        for rho in (RN, 0.5 * RN):
            q = pa.copy()
            q[:, t1] += rho * np.cos(ph)
            q[:, t2] += rho * np.sin(ph)
            if len(P):
                dd = q[:, None, :] - P[None]
                dd -= L * np.round(dd / L)
                min_clear = min(min_clear, (np.sqrt((dd ** 2).sum(2)).min(1) - R).min())
            n_checked += len(q)
    # cap faces: walk along each rod axis to segment ends
    for fam, (ax, t1, t2, o1, o2) in enumerate(x3._FAM):
        for (i, j) in [(rng.integers(0, M['n_cells']), rng.integers(0, M['n_cells'])) for _ in range(60)]:
            for t in range(geo['rod_n'][fam, i, j]):
                for e in (geo['rod_lo'][fam, i, j, t], geo['rod_hi'][fam, i, j, t]):
                    for sgn in (-1.0, 1.0):          # free side of the cap
                        s = e + sgn * 1e-7
                        for rho in (RN, 0.3):
                            for ph in np.linspace(0, 2 * np.pi, 9):
                                q = np.zeros((1, 3))
                                q[0, ax] = s
                                q[0, t1] = (i + o1) * a + rho * math.cos(ph)
                                q[0, t2] = (j + o2) * a + rho * math.sin(ph)
                                if x3._classify_many(q, *gargs)[0] != 2:
                                    continue
                                dd = q - P
                                dd -= L * np.round(dd / L)
                                min_clear = min(min_clear, np.sqrt((dd ** 2).sum(1)).min() - R)
                                n_checked += 1
    if len(P):
        assert min_clear >= 0.2 - 1e-6, min_clear
    # -- grid classification agrees with brute force for sphere membership
    q = rng.random((20000, 3)) * L
    cl = x3._classify_many(q, *gargs)
    if len(P):
        dd = q[:, None, :] - P[None]
        dd -= L * np.round(dd / L)
        inside = ((dd ** 2).sum(2) <= R * R).any(1)
        assert np.array_equal(inside, cl == 1)
    print('\n[geometry] theta=%s L=%.1f a=%.3f Ns=%d f_s=%.4f f_n=%.4f (targets %.4f %.4f) min rod-rod surface gap %.4f '
          'min rod-sphere clearance %.4f (%d pts)' % (np.round(theta, 3), L, a, M['N_s_placed'], M['f_s'], M['f_n'],
                                                     M['f_s_target'], M['f_n_target'], worst, min_clear, n_checked))
    # -- analytic realised fractions agree with volume sampling
    for key, ana in (('sphere', M['f_s']), ('rod', M['f_n']), ('ecs', 1 - M['f_s'] - M['f_n'])):
        assert abs(M['f_mc'][key] - ana) < 4 * M['f_mc_se'][key] + 1e-9, (key, M['f_mc'][key], ana)


def test_fractions_walker_init_vs_volume(enc):
    geo = _geo(GM, 11)
    M = geo['meta']
    r = x3.run_x3d_point(GM, enc, 8, 5000, 3, device=DEV, n_strides=1, geometry=geo)
    N = 8 * 5000
    zs = []
    for c, key in enumerate(('ecs', 'sphere', 'rod')):
        p = M['f_mc'][key]
        se = math.sqrt(p * (1 - p) / N + M['f_mc_se'][key] ** 2)
        zs.append((r['occ_mean'][c, 0] - p) / se)
    print('\n[init fractions] walker init %s vs MC volume %s  z=%s' % (np.round(r['occ_mean'][:, 0], 4),
          [round(M['f_mc'][k], 4) for k in ('ecs', 'sphere', 'rod')], np.round(zs, 2)))
    assert np.all(np.abs(zs) < 3.0)


def test_free_water_like(enc):
    """kappa = 0, no spheres, very sparse rods (f_n 0.02): ECS signal ~ exp(-b D0) with small tortuosity.

    Rod walkers are made (almost) immobile (D_i = 1e-3, kappa = 0 -> signal 1) so the ECS signal is recovered as
    S_ecs = (S - f_n) / (1 - f_n)."""
    theta = (0.02, 0.0, 5.0, 0.0, 1e-3)
    sh = np.ascontiguousarray(enc['shapes'][:1, :90])
    sub = dict(shapes=sh, col_ngroups=enc['col_ngroups'][:4], term_shape=enc['term_shape'][:4],
               term_G=enc['term_G'][:4], term_n=enc['term_n'][:4])
    b = enc['b_exp_smm2'][:4]
    r = x3.run_x3d_point(theta, sub, 8, 1000, 21, device=DEV, n_strides=88)
    M = r['geometry']
    fn = M['f_mc']['rod']
    S_e = (r['S_mean'] - fn) / (1 - fn)
    se = r['S_se'].astype(float) / (1 - fn)
    expect = np.exp(-b / 1000.0 * 3.0)
    z = (S_e - expect) / np.where(se > 0, se, np.inf)
    Dapp = -np.log(np.maximum(S_e[1:3], 1e-12)) / (b[1:3] / 1000.0)
    print('\n[free water-like] f_n=%.4f a=%.2f L=%.1f S_ecs=%s expect=%s z=%s D_app(b=500,1000)=%s (D0=3) -> tortuosity %.3f' % (
        fn, M['a'], M['L'], np.round(S_e, 4), np.round(expect, 4), np.round(z, 2), np.round(Dapp, 3),
        float(np.mean(Dapp)) / 3.0))
    assert abs(r['S_mean'][0] - 1) < 1e-12
    # ECS is free except for 2% impermeable rods: D_app slightly below D0 (<= 8% lower, never higher beyond noise)
    assert np.all(Dapp > 0.92 * 3.0) and np.all(Dapp < 3.0 * 1.03)


def test_equilibrium_gate_b0(enc):
    """b = 0 compartment occupancy must stay at the initial fraction over 340 ms (GM-like packed geometry)."""
    ts = 2e-3                                       # 2 us step for test speed (production uses 1 us)
    geo = _geo(GM, 13)
    r = x3.run_x3d_point(GM, enc, 8, 800, 17, ts=ts, device=DEV, geometry=geo)
    occ = r['occ_ens']                              # (ens, 3, 35)
    M = geo['meta']
    f0 = np.array([M['f_mc']['ecs'], M['f_mc']['sphere'], M['f_mc']['rod']])
    diff = occ - occ[:, :, :1]                      # paired vs own t=0 fractions (same walkers)
    mean = diff.mean(0)
    se = diff.std(0, ddof=1) / math.sqrt(occ.shape[0])
    z = np.where(se > 0, mean / np.where(se > 0, se, 1), 0.0)[:, 1:]
    zmax = np.abs(z).max()
    n25 = int((np.abs(z) > 2.5).sum())
    late = occ[:, :, -5:].mean((0, 2))
    print('\n[equilibrium b=0, 340 ms, ts=2us] f0(MC)=%s walker t0=%s mean(last5)=%s  max|z|=%.2f  n(|z|>2.5)=%d of %d  '
          'k_real=%s s^-1 (nominal %.1f, %.1f) throughput=%.3g steps/s' % (
              np.round(f0, 4), np.round(occ[:, :, 0].mean(0), 4), np.round(late, 4), zmax, n25, z.size,
              np.round(r['k_real'], 1), GM[3] * 3 / GM[2] * 1000, GM[3] * 4 * 1000, r['walker_steps_per_s']))
    assert zmax < 3.5


def test_cpu_gpu_replay(enc):
    if not GPU:
        pytest.skip('no GPU')
    geo = _geo(GM, 19)
    outs = {}
    outs['gpu'] = x3.run_walkers3d(geo, GM, enc, 0, 256, 23, ts=1e-3, device='gpu', n_strides=20, n_batch=2)  # 2 ensembles
    cpu = [x3.run_walkers3d(geo, GM, enc, e, 256, 23, ts=1e-3, device='cpu', n_strides=20) for e in (0, 1)]
    outs['cpu'] = tuple(np.concatenate([c[k] for c in cpu]) for k in range(3))
    sc, oc, cc = outs['cpu'][:3]
    sg, og, cg = outs['gpu'][:3]
    same_occ = (oc == og).all((1, 2))
    same_cnt = (cc == cg).all(1)
    close = np.all(np.isclose(sc, sg, rtol=1e-10, atol=1e-12), axis=1)
    n = len(sc)
    print('\n[cpu/gpu replay] %d walkers: occupancy identical %d, counters identical %d, signal rtol1e-10 %d; max|dS|=%.3g' % (
        n, same_occ.sum(), same_cnt.sum(), close.sum(), np.abs(sc - sg).max()))
    assert same_occ.mean() > 0.97 and close.mean() > 0.97


@pytest.mark.skipif(not os.environ.get('X3D_BENCH'), reason='set X3D_BENCH=1 to run the ~5 min real-encoding job')
def test_x3d0_real_encoding_job():
    from analysis.neuropil_waveform_pilot.sim.manifest import build_manifest
    from analysis.neuropil_waveform_pilot.sim.waveforms import EncodingSet
    enc = EncodingSet.from_npz(os.path.join(os.path.dirname(x3.__file__), 'encodings', 'encodings.npz'))
    th = build_manifest()['x3d'][0]['theta']
    geo = x3.build_geometry(th, 1)
    x3.run_x3d_point(th, enc, 1, 128, 1, device='gpu', n_strides=2, geometry=geo)     # compile
    r = x3.run_x3d_point(th, enc, 4, 4000, 1, device='gpu', geometry=geo)
    wk = 4 * 4000
    proj = r["sim_time_s"] / wk * 16 * 12500
    print('\n[x3d0 real enc] C=%d runtime=%.1fs sim=%.1fs throughput=%.3g walker-steps/s; per-point (16x12500 walkers) '
          'projected %.0f s on this GPU; S range %.3f..%.3f; geometry L=%.1f a=%.2f f_s=%.3f f_n=%.3f' % (
              len(r['S_mean']), r['runtime_s'], r['sim_time_s'], r['walker_steps_per_s'], proj, r['S_mean'].min(),
              r['S_mean'].max(), r['geometry']['L'], r['geometry']['a'], r['geometry']['f_s'], r['geometry']['f_n']))
    assert np.all(np.isfinite(r['S_mean']))
