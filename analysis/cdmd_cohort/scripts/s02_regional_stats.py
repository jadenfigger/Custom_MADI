"""Steps 2-6: inter-subject, real-vs-magnitude, regional test-retest, multi-Delta comparison, Delta-consistency.

Reads outputs/region_medians.csv. Writes (outputs/):
  intersubject.csv, real_vs_mag.csv, test_retest_regional.csv, multidelta_cells.csv, multidelta_summary.csv,
  multidelta_summary.md, delta_consistency.csv
Every step is skipped with a note when there are too few subjects / pairs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import common as C

KEY = ["method", "arm", "region", "param"]


# ----------------------------------------------------------------------------------------------- step 2
def intersubject(L: pd.DataFrame, min_n=2):
    rows = []
    for which in C.SETS:
        d = C.subset_set(L, which)
        if not len(d):
            continue
        for k, g in d.groupby(KEY):
            v = g.value.to_numpy(float)
            v = v[np.isfinite(v)]
            if len(v) < min_n:
                continue
            m, sd = v.mean(), v.std(ddof=1)
            rows.append(dict(set=which, **dict(zip(KEY, k)), n_subjects=len(v),
                             n_real=int((g.part == "real").sum()), n_mag=int((g.part == "mag").sum()),
                             mean=m, sd=sd, cv=sd / m if m > 0 else np.nan, median=float(np.median(v)),
                             q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)),
                             min=v.min(), max=v.max()))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- step 3
def real_vs_mag(L: pd.DataFrame, min_n=2):
    d = L[L.ses == "ses-01"]
    piv = d.pivot_table(index=["sub"] + KEY, columns="part", values="value", aggfunc="first")
    if not {"real", "mag"} <= set(piv.columns):
        return pd.DataFrame()
    piv = piv.dropna(subset=["real", "mag"]).reset_index()
    rows = []
    for k, g in piv.groupby(KEY):
        if len(g) < min_n:
            continue
        r, m = g.real.to_numpy(float), g.mag.to_numpy(float)
        ok = r > 0
        rel = (m[ok] - r[ok]) / r[ok]
        mean_pair = (m + r) / 2
        ba_rel = (m - r)[mean_pair > 0] / mean_pair[mean_pair > 0]
        ba_abs = m - r
        rows.append(dict(**dict(zip(KEY, k)), n_sessions=len(g), mean_real=r.mean(), mean_mag=m.mean(),
                         rel_diff_mean=rel.mean() if rel.size else np.nan,
                         rel_diff_sd=rel.std(ddof=1) if rel.size > 1 else np.nan,
                         ba_rel_bias=ba_rel.mean() if ba_rel.size else np.nan,
                         ba_rel_loa_lo=ba_rel.mean() - 1.96 * ba_rel.std(ddof=1) if ba_rel.size > 1 else np.nan,
                         ba_rel_loa_hi=ba_rel.mean() + 1.96 * ba_rel.std(ddof=1) if ba_rel.size > 1 else np.nan,
                         ba_abs_bias=ba_abs.mean(),
                         ba_abs_loa_lo=ba_abs.mean() - 1.96 * ba_abs.std(ddof=1) if len(ba_abs) > 1 else np.nan,
                         ba_abs_loa_hi=ba_abs.mean() + 1.96 * ba_abs.std(ddof=1) if len(ba_abs) > 1 else np.nan))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- step 4
def _pingouin_icc3(x1, x2):
    import pingouin as pg
    n = len(x1)
    df = pd.DataFrame({"t": np.r_[np.arange(n), np.arange(n)], "r": np.r_[np.zeros(n), np.ones(n)],
                       "y": np.r_[x1, x2]})
    res = pg.intraclass_corr(df, targets="t", raters="r", ratings="y")
    return float(res.set_index("Type").loc["ICC3", "ICC"])


def retest_pairs(L: pd.DataFrame):
    d = L[L.ses.isin(["ses-01", "ses-02"])]
    piv = d.pivot_table(index=["part", "sub"] + KEY, columns="ses", values="value", aggfunc="first")
    if not {"ses-01", "ses-02"} <= set(piv.columns):
        return pd.DataFrame()
    return piv.dropna(subset=["ses-01", "ses-02"]).reset_index()


def test_retest(L: pd.DataFrame, min_pairs=2, n_boot=2000):
    P = retest_pairs(L)
    if not len(P):
        return pd.DataFrame(), 0.0
    rows, maxdiff = [], 0.0
    for k, g in P.groupby(["part"] + KEY):
        n = len(g)
        if n < min_pairs:
            continue
        x1, x2 = g["ses-01"].to_numpy(float), g["ses-02"].to_numpy(float)
        w = float(C.wcv_pairs(x1, x2))
        i3 = float(C.icc31(x1, x2)) if n >= 2 else np.nan
        wl, wh = C.boot_ci(x1, x2, C.wcv_pairs, n_boot=n_boot, min_n=4)
        il, ih = C.boot_ci(x1, x2, C.icc31, n_boot=n_boot, min_n=4)
        try:
            ip = _pingouin_icc3(x1, x2) if n >= 3 else np.nan
            if np.isfinite(ip) and np.isfinite(i3):
                maxdiff = max(maxdiff, abs(ip - i3))
        except Exception:
            ip = np.nan
        mean_pair = (x1 + x2) / 2
        okm = mean_pair > 0
        rd = (x2[okm] - x1[okm]) / mean_pair[okm]
        rows.append(dict(part=k[0], **dict(zip(KEY, k[1:])), n_pairs=n, wcv=w, wcv_lo=wl, wcv_hi=wh, icc=i3, icc_lo=il,
                         icc_hi=ih, icc_pingouin=ip, mean_rel_diff=rd.mean() if rd.size else np.nan,
                         sd_rel_diff=rd.std(ddof=1) if rd.size > 1 else np.nan,
                         ba_loa_lo=rd.mean() - 1.96 * rd.std(ddof=1) if rd.size > 1 else np.nan,
                         ba_loa_hi=rd.mean() + 1.96 * rd.std(ddof=1) if rd.size > 1 else np.nan,
                         mean_ses01=x1.mean(), mean_ses02=x2.mean()))
    return pd.DataFrame(rows), maxdiff


# ----------------------------------------------------------------------------------------------- step 5
LOWER_BETTER = {"wcv_real": True, "icc_real": False, "wcv_mag": True, "icc_mag": False,
                "bcv_main": True, "bcv_mag_all": True, "bcv_real_only": True, "relsd_real": True, "relsd_main": True}


def multidelta(L: pd.DataFrame, TR: pd.DataFrame, IS: pd.DataFrame):
    cells = []

    def add(metric, df, col, extra_filter=None):
        if df is None or not len(df):
            return
        d = df[df.method == "bayes"]
        if extra_filter is not None:
            d = extra_filter(d)
        for (region, param), g in d.groupby(["region", "param"]):
            vals = {a: np.nan for a in C.BAYES_ARMS}
            for _, r in g.iterrows():
                vals[r.arm] = r[col]
            cells.append(dict(metric=metric, region=region, param=param, **vals))

    add("wcv_real", TR, "wcv", lambda d: d[d.part == "real"])
    add("icc_real", TR, "icc", lambda d: d[d.part == "real"])
    add("wcv_mag", TR, "wcv", lambda d: d[d.part == "mag"])
    add("icc_mag", TR, "icc", lambda d: d[d.part == "mag"])
    if len(IS):
        for s in C.SETS:
            add(f"bcv_{s}", IS, "cv", lambda d, s=s: d[d["set"] == s])
    # median relative posterior SD over subjects (part-real set, ses-01)
    ms = C.subset_set(L, "real_only")
    ms = ms[ms.method == "bayes"]
    if len(ms) and "relsd" in ms:
        g = ms[ms.param.isin(C.RELSD_PARAMS)].groupby(["method", "arm", "region", "param"]).relsd.median().reset_index()
        g["method"] = "bayes"
        add("relsd_real", g, "relsd")
    cells = pd.DataFrame(cells)
    if not len(cells):
        return cells, pd.DataFrame()
    cells = cells.dropna(subset=C.BAYES_ARMS, how="all")
    cells["single_mean"] = cells[["A1_D19", "A2_D49"]].mean(axis=1, skipna=False)
    cells["mixed_mean"] = cells[["A3_mixA", "A4_mixB"]].mean(axis=1, skipna=False)
    lower = cells.metric.map(lambda m: LOWER_BETTER.get(m, True))
    cells["mixed_better"] = np.where(cells.single_mean.isna() | cells.mixed_mean.isna(), np.nan,
                                     np.where(lower, cells.mixed_mean < cells.single_mean,
                                              cells.mixed_mean > cells.single_mean).astype(float))
    cells["a8_better_than_mixed"] = np.where(cells.A8_all.isna() | cells.mixed_mean.isna(), np.nan,
                                             np.where(lower, cells.A8_all < cells.mixed_mean,
                                                      cells.A8_all > cells.mixed_mean).astype(float))
    # summary: median across regions per metric x param, count of cells
    rows = []
    for (metric, param), g in cells.groupby(["metric", "param"]):
        r = dict(metric=metric, param=param, n_regions=len(g))
        for a in C.BAYES_ARMS:
            r[a] = g[a].median() if g[a].notna().any() else np.nan
        r["single_mean"] = g.single_mean.median()
        r["mixed_mean"] = g.mixed_mean.median()
        mb = g.mixed_better.dropna()
        r["n_cells_compared"] = len(mb)
        r["n_mixed_better"] = int(mb.sum())
        r["sign_test_p"] = float(stats.binomtest(int(mb.sum()), len(mb), 0.5).pvalue) if len(mb) else np.nan
        ab = g.a8_better_than_mixed.dropna()
        r["n_a8_better_than_mixed"] = int(ab.sum())
        r["n_a8_compared"] = len(ab)
        rows.append(r)
    summ = pd.DataFrame(rows)
    # pooled over parameters
    rows = []
    for metric, g in cells.groupby("metric"):
        r = dict(metric=metric, param="ALL", n_regions=len(g))
        for a in C.BAYES_ARMS:
            r[a] = g[a].median() if g[a].notna().any() else np.nan
        r["single_mean"], r["mixed_mean"] = g.single_mean.median(), g.mixed_mean.median()
        mb = g.mixed_better.dropna()
        r["n_cells_compared"], r["n_mixed_better"] = len(mb), int(mb.sum())
        r["sign_test_p"] = float(stats.binomtest(int(mb.sum()), len(mb), 0.5).pvalue) if len(mb) else np.nan
        ab = g.a8_better_than_mixed.dropna()
        r["n_a8_better_than_mixed"], r["n_a8_compared"] = int(ab.sum()), len(ab)
        rows.append(r)
    summ = pd.concat([summ, pd.DataFrame(rows)], ignore_index=True)
    summ["metric_order"] = summ.metric.map({m: i for i, m in enumerate(LOWER_BETTER)})
    summ["param_order"] = summ.param.map({**{p: i for i, p in enumerate(C.PARAM_KEYS)}, "ALL": 9})
    summ = summ.sort_values(["metric_order", "param_order"]).drop(columns=["metric_order", "param_order"]).reset_index(drop=True)
    return cells, summ


def multidelta_md(summ: pd.DataFrame) -> str:
    if not len(summ):
        return "_No multi-Delta comparison available yet (needs Bayes fits of A1-A4 and A8 for >= 2 subjects/pairs)._\n"
    out = ["Median across regions of each metric (rows) and arm (columns). `mixed < single` = number of region x parameter "
           "cells where the mean of the two mixed-Delta arms (A3, A4) is better than the mean of the two single-Delta "
           "arms (A1, A2) (lower wCV / CV / relSD, higher ICC). Cells share subjects and regions, so they are NOT independent: "
           "counts and the sign-test p are descriptive only.\n"]
    desc = {"wcv_real": "test-retest wCV, part-real (primary)", "icc_real": "test-retest ICC(3,1), part-real",
            "wcv_mag": "test-retest wCV, magnitude", "icc_mag": "test-retest ICC(3,1), magnitude",
            "bcv_main": "between-subject CV, main data", "bcv_mag_all": "between-subject CV, all magnitude",
            "bcv_real_only": "between-subject CV, part-real only", "relsd_real": "median relative posterior SD, part-real", "relsd_main": "median relative posterior SD, pooled main data"}
    d = summ[~summ.metric.isin(["bcv_main", "relsd_main"])].copy()  # pooled main set stays in the CSV only
    d["metric"] = d.metric.map(lambda m: desc.get(m, m))
    d["better"] = [f"{int(a)}/{int(b)}" if np.isfinite(b) and b > 0 else "" for a, b in zip(d.n_mixed_better, d.n_cells_compared)]
    d["p"] = d.sign_test_p
    d = d.rename(columns={a: C.ARM_SHORT[a] for a in C.BAYES_ARMS})
    d["param"] = d.param.map(lambda p: C.PARAM_PLAIN.get(p, p))
    d = d[["metric", "param", "A1", "A2", "A3", "A4", "A8", "better", "p"]]
    d = d.rename(columns={"better": "mixed better (cells)", "p": "sign-test p"})
    out.append(C.md_table(d, "{:.3g}"))
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------------------------- step 6
def delta_consistency(L: pd.DataFrame, min_n=2):
    pairs = [("A2_D49", "A1_D19", "A2/A1 (single-Delta pair)"), ("A4_mixB", "A3_mixA", "A4/A3 (mixed pair)")]
    rows = []
    for which in C.SETS:
        d = C.subset_set(L, which)
        d = d[d.method == "bayes"]
        if not len(d):
            continue
        piv = d.pivot_table(index=["sub", "region", "param"], columns="arm", values="value", aggfunc="first")
        for num, den, lab in pairs:
            if num not in piv or den not in piv:
                continue
            q = piv[[num, den]].dropna().reset_index()
            q = q[q[den] > 0]
            q["ratio"] = q[num] / q[den]
            for (region, param), g in q.groupby(["region", "param"]):
                if len(g) < min_n:
                    continue
                rows.append(dict(set=which, pair=lab, region=region, param=param, n_subjects=len(g),
                                 ratio_mean=g.ratio.mean(), ratio_sd=g.ratio.std(ddof=1), ratio_median=g.ratio.median(),
                                 ratio_min=g.ratio.min(), ratio_max=g.ratio.max()))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- driver
def run(region_medians=None, n_boot=2000):
    out = C.OUTPUTS
    out.mkdir(parents=True, exist_ok=True)
    df = C.load_region_medians(region_medians)
    L = C.long_params(df)
    status = {}

    IS = intersubject(L)
    if len(IS):
        IS.to_csv(out / "intersubject.csv", index=False, float_format="%.6g")
        status["intersubject"] = f"{len(IS)} rows; N subjects per set: " + ", ".join(
            f"{s}={int(IS[IS['set'] == s].n_subjects.max())}" for s in C.SETS if (IS['set'] == s).any())
    else:
        status["intersubject"] = "SKIPPED (fewer than 2 subjects with the same fit in ses-01)"

    RM = real_vs_mag(L)
    if len(RM):
        RM.to_csv(out / "real_vs_mag.csv", index=False, float_format="%.6g")
        status["real_vs_mag"] = f"{len(RM)} rows; max sessions per cell {int(RM.n_sessions.max())}"
    else:
        status["real_vs_mag"] = "SKIPPED (fewer than 2 sessions with both real and magnitude fits)"

    TR, maxdiff = test_retest(L, n_boot=n_boot)
    if len(TR):
        TR.to_csv(out / "test_retest_regional.csv", index=False, float_format="%.6g")
        status["test_retest_regional"] = (f"{len(TR)} rows; max pairs per cell {int(TR.n_pairs.max())}; "
                                          f"max |ICC(own) - ICC3(pingouin)| = {maxdiff:.2e}")
        if maxdiff > 1e-6:
            C.note(f"ICC cross-check against pingouin differs by {maxdiff:.3g}")
    else:
        status["test_retest_regional"] = "SKIPPED (fewer than 2 test-retest pairs with the same fit in both sessions)"

    cells, summ = multidelta(L, TR, IS)
    if len(cells):
        cells.to_csv(out / "multidelta_cells.csv", index=False, float_format="%.6g")
        summ.to_csv(out / "multidelta_summary.csv", index=False, float_format="%.6g")
        (out / "multidelta_summary.md").write_text(multidelta_md(summ), encoding="utf-8")
        status["multidelta"] = f"{len(cells)} cells, {len(summ)} summary rows"
    else:
        (out / "multidelta_summary.md").write_text(multidelta_md(summ), encoding="utf-8")
        status["multidelta"] = "SKIPPED (no arm has >= 2 subjects / pairs yet)"

    DC = delta_consistency(L)
    if len(DC):
        DC.to_csv(out / "delta_consistency.csv", index=False, float_format="%.6g")
        status["delta_consistency"] = f"{len(DC)} rows"
    else:
        status["delta_consistency"] = "SKIPPED (needs A1-A4 Bayes fits for >= 2 subjects)"
    for k, v in status.items():
        print(f"step 2-6 [{k}]: {v}")
    return status


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--region-medians", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    run(**{k.replace("-", "_"): v for k, v in vars(ap.parse_args()).items()})
