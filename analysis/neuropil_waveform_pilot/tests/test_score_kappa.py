"""Likelihood-ratio dS/dkappa gates (amendment 2026-12-04).

The score adds no random draws, so trajectories and signals are unchanged; it is checked against
(1) E[score] = 0, (2) dS/dkappa = 0 for b = 0, (3) common-random-number central finite differences at a GM-like and
a soma-rich point, (4) the analytic kappa-derivative of SMEX in the phi_soma = 0, axis_mode='memory' limit.
Thresholds: family-wise (Bonferroni) normal bounds over the tested columns / slots.
"""
import json
import math

import numpy as np
import pytest
from scipy.stats import norm

from analysis.neuropil_waveform_pilot.sim import diag_score_kappa as D
from analysis.neuropil_waveform_pilot.sim import walker_neuropil as wn

try:
    from numba import cuda
    GPU = cuda.is_available()
except Exception:  # pragma: no cover
    GPU = False

pytestmark = pytest.mark.skipif(not GPU, reason="score gates run at 16 x 2500 walkers on the GPU")


class _A:
    n_ens, n_walkers, dk, device = 16, 2500, 0.005, "gpu"


def _bonf(n):
    return float(norm.ppf(1 - 0.05 / (2 * n)))


def test_snapshot_map():
    snap_at, col_k, uniq = wn.score_snapshot_map(D.ENC.shapes, D.ENC.term_shape, wn.N_STRIDES)
    end = wn.column_end_strides(D.ENC.shapes, D.ENC.term_shape)
    assert np.all(uniq[col_k][end >= 0] == end[end >= 0])
    assert np.all(snap_at[uniq] == np.arange(uniq.size))
    assert (snap_at >= 0).sum() == uniq.size


@pytest.fixture(scope="module")
def results():
    res = D.main(["--n-ens", "16", "--n-walkers", "2500"])
    print("\n" + json.dumps(res, indent=1, default=float))
    return res


@pytest.mark.parametrize("name", list(D.POINTS))
def test_score_vs_crn_fd(results, name):
    r = results[f"crn_fd_{name}"]
    assert r["b0_dSdk"] < 1e-12
    assert r["score_zero_mean"]["max_abs_z"] < _bonf(r["score_zero_mean"]["n_slots"]), r["score_zero_mean"]
    v = r["vs_fd"]
    assert v["max_abs_z"] < _bonf(v["n"]), r["worst"]
    assert abs(v["mean_z"]) < 3.0 / math.sqrt(v["n"]) * 4, v  # no systematic offset (columns are correlated: loose)


def test_score_vs_smex(results):
    r = results["smex"]
    assert r["score_zero_mean"]["max_abs_z"] < _bonf(r["score_zero_mean"]["n_slots"]), r["score_zero_mean"]
    v = r["vs_smex"]
    # local run 2026-12-04 (16 x 2500): max|z| 2.50 over 59 PGSE columns (bound 3.19), median rel. err 5% (noise)
    assert v["max_abs_z"] < _bonf(v["n"]), r["worst"]
