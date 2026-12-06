"""Role 4 audit: ccv.signals / ccv.units checked against an independent re-derivation (random synthetic Y)."""
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ccv import signals, units  # noqa: E402

PAIRS = [(8, 19), (8, 49), (6, 13), (6, 30), (8, 13), (8, 30), (6, 19), (6, 49)]
SNAP = sorted({float(t) for d, D in PAIRS for t in (d, D, D + d)})
B_COLS = sorted(set(np.arange(0, 12001, 500.0)) | {1500., 2400., 3450., 4750., 6000., 2300., 4250., 6750., 9850.})


def test_units_tables_independent():
    assert np.allclose(units.SNAP_TIMES_MS, SNAP)
    assert np.allclose(units.B_COLUMNS, B_COLS)
    for p, (d, D) in enumerate(PAIRS):
        want = [SNAP.index(float(d)), SNAP.index(float(D)), SNAP.index(float(D + d))]
        assert list(units.PAIR_SNAP_IDX[p]) == want
        for c, b in enumerate(B_COLS):
            k = math.sqrt(b * 1e-3 / (d * d * (D - d / 3.0)))
            assert abs(units.K_TABLE[p, c] - k) <= 1e-15 * max(1.0, k)


def test_b_from_gradient_roundtrip():
    # b = (gamma G)^2 delta^2 (Delta - delta/3) with gamma = 2.675e8 rad/s/T, G in T/m -> s/m^2 -> s/mm^2
    gamma = 2.6752218744e8
    for p, (d, D) in enumerate(PAIRS):
        for c, b in enumerate(B_COLS):
            if b == 0:
                continue
            G = units.K_TABLE[p, c] / (gamma * 1e-9)       # K [1/(um ms)] = gamma[1/(T s)] * 1e-9 ... -> T/m
            b_si = (gamma * G) ** 2 * (d * 1e-3) ** 2 * ((D - d / 3.0) * 1e-3)     # s/m^2
            assert abs(b_si * 1e-6 / b - 1) < 1e-12        # s/m^2 -> s/mm^2


def test_constant_drift_G4():
    v = np.array([0.7, -0.2, 0.4])
    n = 3
    t = np.array(SNAP)
    Y = 0.5 * v[None, None, :] * (t ** 2)[None, :, None] * np.ones((n, 1, 1))
    dm = signals.dM_from_Y(Y)
    for p, (d, D) in enumerate(PAIRS):
        assert np.allclose(dm[p, 0], -v * d * D, rtol=1e-12)    # Y(d)+Y(D)-Y(D+d) = -v d D


def test_reduce_against_own_code():
    rng = np.random.default_rng(3)
    n = 400
    Y = rng.normal(size=(n, 13, 3)) * 30.0
    red = signals.reduce(Y)
    t_idx = lambda x: SNAP.index(float(x))
    dirs = units.DIRS
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0)
    for p, (d, D) in enumerate(PAIRS):
        dm = Y[:, t_idx(d)] + Y[:, t_idx(D)] - Y[:, t_idx(D + d)]
        nrm = np.linalg.norm(dm, axis=1)
        for c, b in enumerate(B_COLS):
            K = math.sqrt(b * 1e-3 / (d * d * (D - d / 3.0)))
            x = K * nrm
            s = np.where(x == 0, 1.0, np.sin(x) / np.where(x == 0, 1.0, x)).mean()
            assert abs(red["S_powder"][p, c] - s) < 1e-13
        assert np.allclose(red["M2"][p], dm.T @ dm / n, rtol=1e-12)
        K = units.K_TABLE[p, 20]
        ph = K * (dm @ dirs.T)
        assert np.allclose(red["S_dir_cos"][p, 20], np.cos(ph).mean(0), atol=1e-12)
        assert np.allclose(red["S_dir_sin"][p, 20], np.sin(ph).mean(0), atol=1e-12)


def test_sinc_small_branch_continuity():
    x = np.array([0.999e-4, 1.001e-4, 0.0, 5e-5])
    exact = np.sin(x) / np.where(x == 0, 1, x)
    exact[2] = 1.0
    assert np.allclose(signals.sinc(x), exact, atol=1e-15, rtol=0)


def test_pair_stats_against_own_code():
    rng = np.random.default_rng(4)
    n = 300
    YA = rng.normal(size=(n, 13, 3)) * 20.0
    YB = YA.copy()
    div = rng.random(n) < 0.4
    YB[div] += rng.normal(size=(div.sum(), 13, 3)) * 5.0
    tau = np.where(div, rng.integers(1, 57000, n), -1)
    ts = 1e-3
    st = signals.pair_stats(YA, YB, tau, ts, want_dirs=False)
    for p, (d, D) in enumerate(PAIRS):
        ia = lambda Y: Y[:, SNAP.index(float(d))] + Y[:, SNAP.index(float(D))] - Y[:, SNAP.index(float(D + d))]
        na, nb = np.linalg.norm(ia(YA), axis=1), np.linalg.norm(ia(YB), axis=1)
        for c in (5, 17, 29):
            K = units.K_TABLE[p, c]
            sa = np.where(K * na == 0, 1, np.sin(K * na) / np.where(K * na == 0, 1, K * na))
            sb = np.where(K * nb == 0, 1, np.sin(K * nb) / np.where(K * nb == 0, 1, K * nb))
            assert abs(st["dS_powder"][p, c] - (sa - sb).mean()) < 1e-13
        enc = int(((tau >= 0) & (np.round(tau) <= round((d + D) / ts))).sum())
        assert st["enc_count"][p] == enc
        assert st["diverged"][p] == int(np.any(ia(YA) != ia(YB), axis=1).sum())
    assert st["identity_violations"] == 0
