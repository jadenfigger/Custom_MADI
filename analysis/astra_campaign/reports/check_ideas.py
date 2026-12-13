"""Exploratory calculations for post_campaign_ideas.md. Run with python -B.
Reads local returns, prints summaries, and never changes any study files.
"""
import csv
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares
from scipy.stats import chi2, norm, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def rho(x, y):
    return round(float(spearmanr(x, y).statistic), 4)


def check_c():
    root = ROOT / "C_neck_wall"
    report = root / "reports/review01"
    raw = root / "work/r01/raw"
    cfg = json.loads((root / "config/design.json").read_text())
    axes = cfg["train"]
    params = np.array(list(product(*cfg["test"])))
    cases = read_csv(report / "cases.csv")
    observed = np.array([float(r["real"]) for r in read_csv(report / "echoes.csv")
                         if int(r["channel"]) < 20]).reshape(20, 20)
    mismatch = np.array([[float(r[f"ch{j}"]) for j in range(20)]
                         for r in read_csv(report / "mismatch.csv") if r["decoder"] == "primary"])

    def echoes(stage, i):
        values = []
        for j in range(20):
            key = f"{stage}-{i:03}-{j:02}"
            with np.load(raw / (key + ".npz")) as x:
                assert str(x["id"]) == key
                values.append(float(x["echo"].real))
        return values

    # C's coarse widths are indices 0, 3 and 6 in the seven-width archive.
    signals = np.array([echoes("train", i * 18 + k) for i in [0, 3, 6]
                        for k in range(18)]).reshape(3, 6, 3, 20)
    linear = RegularGridInterpolator(axes, signals)
    np.testing.assert_allclose(linear(params) - observed, mismatch, atol=1e-12, rtol=0)
    plane = RegularGridInterpolator(axes[:2], signals)
    assert axes[2] == [1, 1.5, 2]

    def quadratic(x):
        d = x[:, 2]
        weights = np.stack([2*(d-1.5)*(d-2), -4*(d-1)*(d-2), 2*(d-1)*(d-1.5)], axis=1)
        return np.einsum("ndk,nd->nk", plane(x[:, :2]), weights)

    np.testing.assert_allclose(quadratic(np.array(list(product(*axes)))),
                               signals.reshape(-1, 20), atol=1e-12, rtol=0)
    arms = {"D": [*range(12), *range(4), *range(8, 12)],
            "AA": [*range(16), *range(12, 16)], "AB": list(range(20))}
    shifted = np.array([echoes("shift", i) for i in range(20)])
    cutoff = next(float(r["cutoff"]) for r in read_csv(report / "calibration.csv")
                  if r["panel"] == "cal0" and r["arm"] == "AB")
    for label, data in [("primary", observed), ("shift", shifted)]:
        for model in [linear, quadratic]:
            baseline = model(params)
            jac = np.stack([(model(params + step) - baseline) / 1e-6
                            for step in np.eye(3) * 1e-6], axis=2)
            print("\nC", label, "linear" if model is linear else "quadratic D",
                  "RMS", np.sqrt(np.mean((baseline-data)**2)))
            for arm, idx in arms.items():
                error = (data - baseline)[:, idx]
                assert np.all(np.linalg.matrix_rank(jac[:, idx]) == 3)
                w = np.linalg.pinv(jac[:, idx])[:, 1, :] * 125
                sd = np.linalg.norm(w, axis=1) * .0025
                bias = np.sum(w * error, axis=1)
                print(arm, "mean |projected shift|, mean local SD", abs(bias).mean(), sd.mean())
                if model is linear:
                    subset = sorted((r for r in cases if r["panel"] == label and r["arm"] == arm),
                                    key=lambda r: int(r["case"]))
                    median = np.array([float(r["rate_median"]) - float(r["truth_s"]) for r in subset])
                    print("positive medians", sum(median > 0), "mean |shift - median error|",
                          abs(bias-median).mean(), "rank correlations projected, raw RMS",
                          rho(abs(bias), abs(median)), rho(np.linalg.norm(error, axis=1), abs(median)))
                    if arm == "AB":
                        z = (bias/sd)[params[:, 1] == 0]
                        print("Pearson", np.corrcoef(bias, median)[0, 1], "median z", np.median(bias/sd))
                        print("sealed z, approximate call probabilities", z, norm.sf(np.sqrt(cutoff)-z))
                        for i, r in enumerate(subset):
                            print(i, "projection, median shift", bias[i], median[i])

            # A small local diagnostic, not the exhaustive signed decoder. No truth initialization.
            # Start from the three nearest distinct dictionary nodes for each real 20-vector.
            nodes = np.array(list(product(*axes)))
            lo, hi = nodes.min(axis=0), nodes.max(axis=0)
            for arm, idx in arms.items():
                fits = []
                for y in data[:, idx]:
                    nearest = np.argsort(np.linalg.norm(signals.reshape(-1, 20)[:, idx] - y, axis=1))[:3]
                    trials = [least_squares(lambda p: model(p[None, :])[0, idx] - y,
                                            nodes[i], bounds=(lo, hi), x_scale=hi-lo,
                                            ftol=1e-11, xtol=1e-11, gtol=1e-11) for i in nearest]
                    assert all(t.success for t in trials)
                    fits.append(min(trials, key=lambda t: t.cost).x)
                errors = 125 * (np.array(fits)[:, 1] - params[:, 1])
                print(arm, "noiseless three-start MAE, max, sealed errors",
                      abs(errors).mean(), abs(errors).max(), errors[params[:, 1] == 0])


def check_b():
    root = ROOT / "B_solver_audit"
    work = root / "work/r02"
    sys.path.insert(0, str(work / "src"))
    from bsolver.design import get_train_grid
    from bsolver.estimators import PreparedEstimator, make_standard_arm_specs
    grid = get_train_grid(json.loads((work / "config/config.json").read_text()))
    rows = read_csv(root / "reports/review_r02_v1/tables/per_truth_contrasts.csv")
    assert len(rows) == 128
    for name, spec in make_standard_arm_specs("cf4", 8).items():
        model = PreparedEstimator(grid, spec)
        results = []
        for row in rows:
            theta = np.array([float(row[k]) for k in ("f", "Dn", "De", "tau_ms")])
            with np.load(work / "raw/sol_prod/truth_cache" / (row["truth_id"] + "_ref.npz")) as x:
                ref = x["train_signal"]
            pred, jac = model.evaluate(theta, with_jac=True)  # last derivative is wrt log time
            assert np.linalg.matrix_rank(jac) == 4
            err = ref - pred
            projected = abs(np.linalg.lstsq(jac, err, rcond=None)[0][-1])
            results.append([np.sqrt(np.mean(err**2)), projected, float(row["ell_noiseless_" + name]),
                            float(row["ell_snr50_" + name])])
        rms, projected, loss, noisy = np.array(results).T
        print("B", name, "rho RMS/clean, projected/clean, projected/noisy",
              rho(rms, loss), rho(projected, loss), rho(projected, noisy),
              "mean |projection - clean loss|", np.mean(abs(projected-loss)))


def check_a():
    root = ROOT / "A_shared_clock/raw/run_20261212T094946/shards"
    for stage in ["03", "04", "05", "06", "07", "08", "12"]:
        for compensate in ([False, True] if stage in ["08", "12"] else [False]):
            counts = []
            for path in sorted(root.glob(stage + "_*.npz")):
                with np.load(path) as x:
                    y = x["Y"].reshape(-1, 3, 3, 7)
                    t = x["times"][[0, -1]]
                    assert tuple(t) == (4, 164)
                    gain = np.exp(-t / np.array([800, 1100, 1500])[:, None]) if compensate else np.ones((3, 2))
                    noise = x["sigma"] * np.hypot(1/gain[:, 0], 1/gain[:, 1])
                    z = (y[..., 0]/gain[:, 0] - y[..., -1]/gain[:, 1]) / noise
                    s = np.linalg.svd(z, compute_uv=False)
                    hits = (s[:, 1:]**2).sum(axis=1) > chi2.ppf(.95, 4)
                    counts.append((path.stem, hits.sum(), len(hits)))
            assert len(counts) == (7 if stage in ["03", "12"] else 36)
            print("A", stage, "compensated", compensate, sum(c for _, c, _ in counts),
                  "/", sum(n for _, _, n in counts), "range", min(c/n for _, c, n in counts),
                  max(c/n for _, c, n in counts))
            if stage == "04":
                print("long slow", np.mean([c/n for key, c, n in counts if "L96_D1_" in key]))


if __name__ == "__main__":
    check_c()
    check_b()
    check_a()
