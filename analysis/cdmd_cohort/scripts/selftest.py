"""Self-test: statistics unit checks + a synthetic full-cohort region_medians.csv pushed through steps 2-6 and the
region-table figures. Writes ONLY to a scratch directory (CDMD_ANALYSIS_OUT), never to analysis/cdmd_cohort/outputs.

    python analysis/cdmd_cohort/scripts/selftest.py [scratch_dir]
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

scratch = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="cdmd_selftest_"))
os.environ["CDMD_ANALYSIS_OUT"] = str(scratch)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import common as C
import s02_regional_stats as S2
import s09_figures as F9


def unit_checks():
    rng = np.random.default_rng(0)
    # wCV: pairs (10, 11), (20, 18): s^2 = .5, 2 ; m = 10.5, 19 -> sqrt(mean(.5/110.25, 2/361))
    w = C.wcv_pairs([10, 20], [11, 18])
    assert abs(w - np.sqrt(np.mean([0.5 / 10.5 ** 2, 2 / 19 ** 2]))) < 1e-12
    # ICC(3,1) vs pingouin on random data, several n
    mx = 0
    for n in (3, 7, 26):
        t = rng.normal(5, 2, n)
        a, b = t + rng.normal(0, 0.7, n), t + rng.normal(0.3, 0.7, n)
        mx = max(mx, abs(C.icc31(a, b) - S2._pingouin_icc3(a, b)))
    assert mx < 1e-10, mx
    # perfect agreement -> ICC 1, wCV 0
    t = rng.normal(5, 2, 8)
    assert abs(C.icc31(t, t) - 1) < 1e-12 and C.wcv_pairs(t, t) == 0
    # batch axis
    X = rng.normal(5, 1, (4, 7))
    Y = X + 0.3 * rng.normal(size=X.shape)
    assert np.allclose(C.icc31(X, Y), [C.icc31(X[k], Y[k]) for k in range(4)])
    assert np.allclose(C.wcv_pairs(X, Y), [C.wcv_pairs(X[k], Y[k]) for k in range(4)])
    print(f"unit checks OK (max |ICC - pingouin ICC3| = {mx:.1e})")


def synthetic_table(seed=1):
    rng = np.random.default_rng(seed)
    base = {"kio": dict(zip(C.REGION_NAMES, [60, 25, 30, 45, 40, 42, 33, 20, 19])),
            "rho": dict(zip(C.REGION_NAMES, [1.1, 1.15, 1.0, 1.0, 1.1, 0.9, 1.2, 1.4, 1.25])),
            "V": dict(zip(C.REGION_NAMES, [0.76, 0.55, 0.64, 0.71, 0.69, 0.77, 0.58, 0.44, 0.47])),
            "vi": dict(zip(C.REGION_NAMES, [0.86, 0.62, 0.62, 0.74, 0.76, 0.70, 0.70, 0.60, 0.56]))}
    noise = {"A1_D19": 0.20, "A2_D49": 0.22, "A3_mixA": 0.10, "A4_mixB": 0.11, "A8_all": 0.05}
    rows = []
    subj_factor = {C.PARAM_KEYS[i]: {} for i in range(4)}
    for i in range(1, 27):
        s = f"sub-{i:03d}"
        for p in C.PARAM_KEYS:
            for r in C.REGION_NAMES:
                subj_factor[p][(s, r)] = np.exp(rng.normal(0, 0.12))
    for sub, ses in C.all_sessions():
        for part in C.parts_for(sub):
            for arm in C.BAYES_ARMS + ["A8_all_MAP"]:
                method = "map" if arm.endswith("MAP") else "bayes"
                a = "A8_all" if method == "map" else arm
                sd = noise[a] * (1.5 if part == "mag" else 1.0)
                for r in C.REGION_NAMES:
                    row = dict(sub=sub, ses=ses, part=part, arm=a, method=method, region=r, n_vox=1000)
                    for p in C.PARAM_KEYS:
                        v = base[p][r] * subj_factor[p][(sub, r)] * np.exp(rng.normal(0, sd))
                        if part == "mag":
                            v *= 1.07
                        row[f"med_{p}"] = v
                        row[f"relsd_{p}"] = noise[a] * 2 if p != "vi" else np.nan
                    rows.append(row)
    return pd.DataFrame(rows)


def main():
    unit_checks()
    C.OUTPUTS.mkdir(parents=True, exist_ok=True)
    df = synthetic_table()
    f = C.OUTPUTS / "region_medians.csv"
    df.to_csv(f, index=False)
    status = S2.run(region_medians=f, n_boot=500)
    F9.fig_boxstrip(C.long_params(df))
    F9.fig_retest(C.long_params(df))
    F9.fig_multidelta()
    import s10_report
    s10_report.run()
    tr = pd.read_csv(C.OUTPUTS / "test_retest_regional.csv")
    # synthetic truth: wCV of A8 ~ sqrt(2)*0.05*... check ordering A8 < A3/A4 < A1/A2 for real wCV, median across cells
    g = tr[(tr.part == "real") & (tr.method == "bayes")].groupby("arm").wcv.median()
    print(g.round(3).to_dict())
    assert g["A8_all"] < g["A3_mixA"] < g["A1_D19"], "synthetic ordering of wCV not recovered"
    assert float(tr.icc_pingouin.sub(tr.icc).abs().max()) < 1e-9
    print("selftest OK; scratch dir:", scratch)


if __name__ == "__main__":
    main()
