"""Read-only, exploratory diagnostics for research_decision_record.md.

Run with python -B check_ordering.py. Paths resolve from this file.
Reports only group summaries. No participant data or fits are written.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[4]
H = ROOT / "analysis/cdmd_cohort"
ARMS = ("A1_D19", "A2_D49")
SIGMA = 0.010934


def read(name):
    with (H / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def differences(x):
    i, j = np.triu_indices(len(x), 1)
    return x[i] - x[j]


def summary(tag, x, y):
    dx, dy = differences(x), differences(y)
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
    print(f"{tag:36} rho {spearmanr(x,y).statistic:+.4f}, "
          f"{sum(dx*dy < 0)}/{len(dx)} opposite, {sum(dx*dy == 0)} tied")


def regional(rows, key, subjects, arms=ARMS, region="cortical_GM"):
    result = []
    for arm in arms:
        values = []
        for sub in subjects:
            val, = [float(r[key]) for r in rows if r["sub"] == sub
                    and r["region"] == region and r["arm"] == arm]
            values.append(val)
        result.append(values)
    return np.array(result)


def subjects(n, first=1):
    return [f"sub-{i:03}" for i in range(first, n+1)]


def real_data():
    first = read("pi_update/sd_region_medians_allrois_rhoV2x.csv")
    repeat = read("abstract/table1_retest_medians_rhoV2x.csv")
    original = read("outputs/region_medians.csv")
    results = []
    for visit, n in [(1, 14), (2, 7)]:
        ses = f"ses-0{visit}"
        values = []
        for sub in subjects(n):
            both = []
            for arm in ARMS:
                with np.load(H / "finegrid/fits" / f"{sub}_{ses}_{arm}.npz") as z:
                    use = z["region"] == 0
                    idx = z["ras_idx"][use]
                    if arm == ARMS[0]:
                        ref = idx
                    else:
                        np.testing.assert_array_equal(ref, idx)
                    k = z["mean_kio"][use]
                    assert np.isfinite(k).all()
                    both.append([np.median(k), k.mean(), np.median(z["mean_vi"][use]),
                                 np.median(z["mean_V"][use]), len(k)])
            values.append(both)
        # (summary, arm, subject)
        a = np.array(values).transpose(2, 1, 0)
        if visit == 1:
            np.testing.assert_allclose(a[0], regional(first, "mean_kio", subjects(n)),
                                       rtol=0, atol=6e-5)
        pairs = [r for r in repeat if r["ses"] == ses]
        np.testing.assert_allclose(a[0, :, :7], regional(pairs, "kio", subjects(7)),
                                   rtol=0, atol=6e-5)
        results.append(a)

    first_maps, rescan = results
    for tag, (x, y), (u, v) in zip(["k median", "k mean", "vi median", "V median"],
                                  first_maps, rescan):
        summary(tag + " first", x, y)
        summary(tag + " repeat A1", x[:7], u)
        summary(tag + " repeat A2", y[:7], v)
        summary(tag + " cross A1.1 vs A2.2", x[:7], v)
        summary(tag + " cross A2.1 vs A1.2", y[:7], u)
    x, y = first_maps[0]
    u, v = rescan[0]
    a, b, c, d = [np.sign(differences(t)) for t in [x[:7], y[:7], u, v]]
    keep = (a == c) & (b == d) & (a*b != 0)
    print("Stable in both, reversed among stable", sum(keep), sum(keep & (a != b)))
    print("First-visit between-person SD", np.std([x, y], axis=1, ddof=1))
    print("Overlap among four highest", len(set(np.argsort(x)[-4:]) & set(np.argsort(y)[-4:])))
    for region in sorted({r["region"] for r in first}):
        summary(region + " first", *regional(first, "mean_kio", subjects(14), region=region))
    summary("A6 vs A7", *regional(first, "mean_kio", subjects(14), ("A6_D19_all", "A7_D49_all")))
    for part, lo, hi in [("real", 1, 14), ("mag", 1, 14), ("mag", 15, 26), ("mag", 1, 26)]:
        rows = [r for r in original if r["method"] == "bayes" and r["part"] == part
                and r["ses"] == "ses-01"]
        summary(f"Original {part} {lo}-{hi}", *regional(rows, "med_kio", subjects(hi, lo)))
    return results


def probe(m, lib, valid, cols, order):
    # A discrete Gaussian posterior split into geometry mass and conditional rates.
    # Fixed support, no free water. Each nominal (density, volume) has 51 rates.
    k = lib["kios"][valid][order].reshape(-1, 51)
    logq = np.log(lib["weights"][valid][order]).reshape(k.shape)
    L = lib["vectors"][valid][order][:, cols].reshape(*k.shape, 3)
    def fit(y):
        logw = logq - np.sum((y[:, None, None, :] - L)**2, axis=-1)/(2*SIGMA**2)
        w = softmax(logw, axis=(1, 2))
        p = w.sum(axis=2)
        mu = (softmax(logw, axis=2)*k).sum(axis=2)
        total = (p*mu).sum(axis=1)
        np.testing.assert_allclose(total, (w*k).sum(axis=(1, 2)), atol=1e-10, rtol=0)
        return p, mu, total, w
    p, mu, total, w = fit(m)
    i, j = np.triu_indices(len(m), 1)
    within = ((p[i]+p[j])*(mu[i]-mu[j])).sum(axis=1)/2
    between = ((p[i]-p[j])*(mu[i]+mu[j])).sum(axis=1)/2
    np.testing.assert_allclose(within+between, differences(total), atol=1e-10, rtol=0)
    overlap = np.minimum(p[i], p[j]).sum(axis=1)
    print("  median geometry overlap, within vs total flips",
          round(float(np.median(overlap)), 4), sum(within*differences(total) < 0))
    # Derivative of E[k] with respect to the highest-b signal, times 0.001.
    def deriv(center):
        return (w*(k-center)*L[:, :, 2]).sum(axis=(1, 2))*.001/SIGMA**2
    full = deriv(total[:, None, None])
    conditional = deriv(mu[:, :, None])
    delta = np.array([0., 0., .001])
    actual = fit(m+delta)[2]-total
    check = (fit(m+.001*delta)[2]-fit(m-.001*delta)[2])/.002
    np.testing.assert_allclose(check, full, rtol=1e-5, atol=1e-7)
    print("  high b sensitivity medians (within, between, total), actual +.001 shift range",
          np.round([np.median(conditional), np.median(full-conditional), np.median(full)], 4),
          np.round([actual.min(), actual.max()], 4))
    return total, within, between


def proxy(results):
    f = ROOT / "analysis/phisoma_transect_validation/work/cdmd_roi_signals.npz"
    with np.load(f) as x:
        assert x["roi_names"][8] == "Cortical_GM_Mean" and x["erode_levels"][0] == 0
        for suffix in ["_rhoV2x", ""]:
            with np.load(ROOT / f"data/libraries/madi_cdmd_d8_D19-49{suffix}.npz") as lib:
                valid = (lib["vis"] >= .4) & (lib["vis"] <= .99) & ~lib["is_free_water"]
                assert np.all(lib["weights"][valid] > 0)
                geometry = np.stack([lib["nominal_rhos"][valid], lib["nominal_Vs"][valid]], axis=1)
                _, labels, counts = np.unique(geometry, axis=0, return_inverse=True, return_counts=True)
                assert np.all(counts == 51)
                order = np.argsort(labels.ravel())
                print("Library", suffix or "original", "groups", len(counts))
                for visit in (1, 2):
                    key = f"real_ses0{visit}__"
                    n = 14 if visit == 1 else 7
                    np.testing.assert_array_equal(x[key+"subs"], subjects(n))
                    np.testing.assert_array_equal(x[key+"n_vox"][:, 8, 0], results[visit-1][4, 0])
                    m = x[key+"median_S9"][:, 8, 0, :]
                    assert np.isfinite(m).all()
                    pairs = []
                    for delay, bvals in [(19, [2400, 4750, 6000]), (49, [2300, 4250, 6750])]:
                        print("  visit", visit, "delay", delay)
                        idx = [np.flatnonzero((x["shells_delta"] == delay) & (x["shells_b"] == b)).item()
                               for b in bvals]
                        offset = np.flatnonzero(lib["pair_Deltas"] == delay).item()*int(lib["n_b"])
                        cols = [offset + np.flatnonzero(lib["b_values"] == b).item() for b in bvals]
                        pairs.append(probe(m[:, idx], lib, valid, cols, order))
                    summary("Regional proxy", pairs[0][0], pairs[1][0])
                    print("  opposite within, opposite between",
                          sum(pairs[0][1]*pairs[1][1] < 0), sum(pairs[0][2]*pairs[1][2] < 0))


if __name__ == "__main__":
    proxy(real_data())
