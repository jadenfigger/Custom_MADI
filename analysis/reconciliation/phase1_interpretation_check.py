"""Post hoc checks, separate from Phase 1. Run with python -B phase1_interpretation_check.py.

Reads the completed screen and original dictionary. Prints tables to stdout.
The two bounds apply only to the frozen EVAL weights, homogeneous Gaussian
experiment and the step+_same vs null60_down comparison. Either is sufficient
to rule out the full six-stratum goal when it falls below 0.8.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq, linprog
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent / "phase1_dictionary_screen" / "src"))
import common as c
import s02_panel as panel
import s03_expA as info
import s05_noisy as noisy


def capacity_bound(d, w, v, penalty=2.0):
    """Upper bound for an increase call with average null call rate <= 5%.

    For every pair, P_alt(call) - L P_null(call) <= integral (f_alt-L f_null)_+.
    This is 1-h below by the Gaussian likelihood ratio test. Sum over a
    partial pairing with masses x, allow unmatched steps power one, and
    charge the matched nulls at most L*0.05 in total. Any feasible x works.
    """
    h = ndtr(np.log(penalty)/d - d/2) + penalty*ndtr(-np.log(penalty)/d - d/2)
    i, j = np.nonzero(h > 1e-7)
    k = np.arange(len(i))
    A = coo_matrix((np.ones(2*len(k)), (np.r_[i, len(w)+j], np.r_[k, k])),
                   shape=(len(w)+len(v), len(k)))
    limits = np.r_[w, v]
    sol = linprog(-h[i, j], A_ub=A, b_ub=limits, method="highs")
    assert sol.success
    x = np.maximum(0, sol.x)
    x /= max(1.0, np.max((A @ x) / limits))
    assert np.all(A @ x <= limits + 1e-14)
    return 1 + penalty*.05 - x @ h[i, j]


def oracle_bound(d, w, v):
    """Independent check. Match nearest pairs first, preserving both marginals.

    Tell an ideal observer the pair identity under either hypothesis. The
    marginal probability of seeing a given pair is identical under both.
    Conditional log likelihood ratios have means +/- d^2/2 and SD d.
    A single likelihood ratio threshold spends 5% across the entire null.
    Hiding the identity can only reduce the best attainable power.
    """
    a, b = w.copy(), v.copy()
    plan = np.zeros_like(d)
    for i, j in zip(*np.unravel_index(np.argsort(d.ravel(), kind="stable"), d.shape)):
        plan[i, j] = mass = min(a[i], b[j])
        a[i] -= mass
        b[j] -= mass
    np.testing.assert_allclose(plan.sum(1), w, rtol=0, atol=1e-12)
    np.testing.assert_allclose(plan.sum(0), v, rtol=0, atol=1e-12)
    mass, gap = plan[plan > 0], d[plan > 0]
    def size(t):
        return mass @ ndtr(-gap/2 - t/gap)
    t = brentq(lambda t: size(t)-.05, -100, 100)
    assert abs(size(t)-.05) < 1e-10
    return mass @ ndtr(gap/2 - t/gap)


def signals(D, cases, cols):
    return np.hstack([D.S[cases[g], np.searchsorted(D.kgrid, cases[k])][:, cols]
                      for g, k in (("g1", "k1"), ("g2", "k2"))])


def bounds(D, cases):
    a = cases[cases.stratum == "step+_same"]
    z = cases[cases.stratum == "null60_down"]
    w, v = (t.w.to_numpy()/t.w.sum() for t in (a, z))
    designs = c.all_protocols() + [p for p, _ in c.amended_protocols(c._selected_triplets())]
    results = []
    for p in designs:
        y, u = signals(D, a, p.cols), signals(D, z, p.cols)
        for n in (16, 64):
            sd = np.tile(c.thermal_sd(p), 2)/np.sqrt(n)
            d = cdist(y/sd, u/sd)
            assert np.all(d > 0)
            C = np.kron(np.eye(2), c.sample_cov(p, np.ones(len(p.cols)), n_eff=n))
            check = cdist(y, u, metric="mahalanobis", VI=np.linalg.inv(C))
            np.testing.assert_allclose(check, d, atol=1e-10)
            results.append((p.name, p.n_dwi, n, capacity_bound(d, w, v), oracle_bound(check, w, v)))
    out = pd.DataFrame(results, columns=["protocol", "DWI", "n_eff", "capacity", "oracle"])
    print(out.round(6).to_string(index=False))
    print("Largest upper bounds across protocol labels (including controls and repeats)")
    print(out.groupby("n_eff")[["capacity", "oracle"]].max())


def geometry_check(D, rows, cases):
    """Stratify by noiseless ADC eligibility. Never filter the rival bank or recalibrate."""
    pairs = panel.adjacent_null_pairs(rows)
    i, j = pairs.T
    bank = pd.DataFrame([(a, k, b, k) for k in (60, 65, 70) for a, b in zip(i, j)],
                        columns=["g1", "k1", "g2", "k2"])
    assert not np.any(np.isclose(D.V_nom[pairs], panel.HIGHLIGHT_V))
    flags = signals(D, cases, [c.col(19, 1500)]) >= np.exp(-2.25)
    groups = {"all": np.ones(len(cases), bool), "both": flags.all(1), "neither": ~flags.any(1)}
    for p, folder in [(c.protocol_by_name("SIX"), c.RESULTS),
                      (c.protocol_by_name("A2+1500"), c.RESULTS / "amendment")]:
        sd = np.tile(c.thermal_sd(p), 2)/4
        steps = cases.stratum.str.startswith("step").to_numpy()
        separated = np.zeros(len(cases), bool)
        ds = cdist(signals(D, cases[steps], p.cols)/sd, signals(D, bank, p.cols)/sd).min(1)
        separated[steps] = ds >= info.D_CRIT
        saved = pd.read_csv(folder / "noisy" / "noisy_strata.csv")
        ref = saved[(saved.protocol == p.name) & (saved.variant == "ORD") &
                    (saved.scenario == info.PRIMARY) & (saved.threshold == "calibrated") &
                    (saved.rows == "EVAL") & (saved.endpoint == "K")].set_index("stratum")
        threshold, = ref.t.unique()
        with np.load(folder / "noisy" / f"K_{p.name}_ORD_{info.PRIMARY}.npz") as fits:
            G = noisy.gaps(D, fits["K"], cases)
        assert np.isfinite(G).all()
        called = np.where(steps[:, None], G*np.sign(cases.step.to_numpy())[:, None],
                          abs(G)) > threshold
        table = []
        for s, idx in cases.groupby("stratum").indices.items():
            for name, mask in groups.items():
                sub = idx[mask[idx]]
                w = cases.w.to_numpy()[sub]
                rate = np.average(called[sub].mean(1), weights=w)
                if name == "all":
                    np.testing.assert_allclose(rate, ref.loc[s, "correct" if s.startswith("step") else "false_call"])
                frac = np.average(separated[sub], weights=w) if s.startswith("step") else np.nan
                table.append((s, name, w.sum()/cases.w.to_numpy()[idx].sum(), frac, rate))
        print(p.name, "threshold", threshold)
        print(pd.DataFrame(table, columns=["stratum", "ADC", "mass", "separated", "correct_or_false"])
              .round(5).to_string(index=False))


if __name__ == "__main__":
    D = c.load_dictionary()
    rows = panel.assign_families(panel.rows_and_edges(D))
    cases = panel.build_cases(D, rows, 60, 70).query("family == 'EVAL'").reset_index(drop=True)
    bounds(D, cases)
    geometry_check(D, rows, cases)
