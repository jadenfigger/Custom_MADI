import math
import time

import numpy as np
import pytest
from numba import cuda

from analysis.neuropil_waveform_pilot.sim import walker_neuropil as wn

GPU = cuda.is_available()
DEV = 'gpu' if GPU else 'cpu'


@pytest.fixture(scope='module')
def enc():
    return wn.make_test_encoding()


def test_calibration_planar_and_eq5():
    ts, D = 1e-3, 2.0
    kappa = 0.05
    cal = wn.calibrate_membrane(10.0, 0.5, D, ts, kappa)
    planar = kappa * math.sqrt(math.pi * ts / D)
    assert abs(cal['p_s'] / planar - 1) < 0.02
    assert abs(cal['p_eq5'] / cal['p_s'] / math.sqrt(6 / math.pi) - 1) < 0.02
    assert wn.calibrate_membrane(5.0, 0.5, D, ts, 0.0)['p_s'] == 0.0
    with pytest.raises(ValueError):
        wn.calibrate_membrane(5.0, 0.5, D, ts, 40.0)
    print('\n[calib] p_s=%.5g planar=%.5g ratio eq5/exact=%.4f (sqrt(6/pi)=%.4f)' %
          (cal['p_s'], planar, cal['p_eq5'] / cal['p_s'], math.sqrt(6 / math.pi)))


def test_free_water(enc):
    r = wn.run_point((0.0, 0.5, 5.0, 0.0, 2.0), enc, 8, 2500, 11, device=DEV)
    expect = np.exp(-enc['b_exp_smm2'] / 1000.0 * 3.0)
    z = (r['S_mean'] - expect) / np.where(r['S_se'] > 0, r['S_se'], np.inf)
    print('\n[free water] S=', np.round(r['S_mean'], 4), 'expect', np.round(expect, 4), 'z=', np.round(z, 2))
    assert r['S_se'][0] == 0 and abs(r['S_mean'][0] - 1) < 1e-12
    assert np.all(np.abs(z) < 3.0), z


@pytest.mark.parametrize('name,theta,idx,nominal', [
    ('neurite+ECS', (0.6, 0.0, 5.0, 0.05, 2.0), 1, 4 * 0.05 * 1000),
    ('soma-only', (0.6, 1.0, 4.0, 0.05, 2.0), 0, 3 * 0.05 / 4.0 * 1000),
])
def test_realised_exchange(enc, name, theta, idx, nominal):
    r = wn.run_point(theta, enc, 8, 4000 if DEV == 'gpu' else 600, 5, device=DEV)
    k, se = r['k_real'][idx], r['k_real_se'][idx]
    print('\n[exchange %s] realised k=%.2f +- %.2f nominal %.2f z=%.2f entries=%s' % (name, k, se, nominal, (k - nominal) / se, r['entries']))
    assert abs(k - nominal) < 3 * se
    assert abs(k / nominal - 1) < 0.03


def test_equilibrium_gate():
    """b=0, full 340 ms: occupancies stay at (f_e, f_s, f_n) at all 35 times (SPEC mandatory gate).

    At b=0 walkers are independent, so the exact SE of an occupancy fraction is binomial, sqrt(f(1-f)/N).
    Gates: (i) every one of the 105 class x time values within the family-wise 5% normal bound (Bonferroni,
    |z| < 3.49); (ii) the time-averaged deviation of each class within 2.5 SE (SE of the mean of 35 samples,
    treated as independent - conservative because the samples are positively correlated). The count above 2.5 SE
    is reported. The ensemble SE is checked against the binomial SE.
    """
    from scipy.stats import norm
    e0 = wn.make_test_encoding(bvals=(0.0,))
    sub = dict(shapes=e0['shapes'], col_ngroups=e0['col_ngroups'][:1], term_shape=e0['term_shape'][:1],
               term_G=e0['term_G'][:1], term_n=e0['term_n'][:1])
    pts = {'GM-like': (0.7, 0.25, 6.0, 0.06, 2.0), 'WM-like': (0.7, 0.0, 6.0, 0.06, 2.0),
           'tumour-like': (0.85, 1.0, 3.0, 0.06, 2.0)}
    n_ens, n_w = (16, 2500) if GPU else (6, 150)
    z_crit = float(norm.ppf(1 - 0.05 / (2 * 3 * wn.N_OCC)))
    worst = 0.0
    for name, th in pts.items():
        r = wn.run_point(th, sub, n_ens, n_w, 123, device=DEV, full_duration=True)
        tp = r['tissue']
        target = np.array([tp['f_e'], tp['f_s'], tp['f_n']])[:, None]
        N = n_ens * n_w
        se_b = np.sqrt(target * (1 - target) / N)
        dev = r['occ_mean'] - target
        live = se_b[:, 0] > 0
        assert np.all(np.abs(dev[~live]) < 1e-12)  # absent compartments stay exactly empty / full
        zb = dev[live] / se_b[live]
        z_avg = dev[live].mean(1) / (se_b[live, 0] / math.sqrt(dev.shape[1]))
        ratio = (r['occ_se'][live] / se_b[live]).mean()
        mx, n25 = float(np.abs(zb).max()), int((np.abs(zb) > 2.5).sum())
        print('\n[equilibrium %s] occ(t=340)=%s target=%s max|z_binom|=%.2f (bound %.2f) n(|z|>2.5)=%d of %d; '
              'time-avg z=%s; ensemble/binomial SE=%.3f' % (name, np.round(r['occ_mean'][:, -1], 4),
              np.round(target.ravel(), 4), mx, z_crit, n25, zb.size, np.round(z_avg, 2), ratio))
        worst = max(worst, mx)
        assert mx < z_crit
        assert np.all(np.abs(z_avg) < 2.5)
        assert 0.7 < ratio < 1.3
    print('[equilibrium] worst max|z| = %.2f' % worst)


def test_cpu_gpu_parity(enc):
    if not GPU:
        pytest.skip('no cuda')
    th = (0.7, 0.3, 5.0, 0.05, 2.0)
    n = 1000
    wn.run_walkers(th, enc, 0, 128, 9, device='cpu')
    wn.run_walkers(th, enc, 0, 128, 9, device='gpu')
    t = time.time(); c = wn.run_walkers(th, enc, 3, n, 9, device='cpu'); tc = time.time() - t
    t = time.time(); g = wn.run_walkers(th, enc, 3, n, 9, device='gpu'); tg = time.time() - t
    steps = n * c[4] * 500
    d = np.abs(c[0] - g[0]).max(axis=1)
    mism = int((d > 1e-10).sum())
    cnt_mism = int((c[2] != g[2]).any(axis=1).sum())
    print('\n[parity] walkers diverged (|dS|>1e-10): %d/%d, counter mismatches %d, max|dS| %.3g' % (mism, n, cnt_mism, d.max()))
    print('[speed] CPU %.1f Msteps/s, GPU %.1f Msteps/s (short run incl. launch overhead)' % (steps / tc / 1e6, steps / tg / 1e6))
    if mism:
        sc, sg = c[0].mean(0), g[0].mean(0)
        se = c[0].std(0, ddof=1) / math.sqrt(n)
        assert np.all(np.abs(sc - sg) < 3 * np.maximum(se, 1e-12) + 1e-3)
        assert mism < 0.02 * n
    else:
        assert np.allclose(c[0], g[0], rtol=1e-10, atol=1e-12)
        # kappa likelihood-ratio score snapshots are integer counters x fixed weights: identical on both devices
        assert np.allclose(c[5], g[5], rtol=1e-12, atol=1e-9)
        assert np.array_equal(c[6], g[6])
    assert np.array_equal(c[1], g[1]) or mism
