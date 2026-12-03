"""Step 3c: aggregation of the 'information' diagnostics (all from CSVs written earlier; no image reading).

  prior_shrinkage_summary.csv / .md : median over part-real sessions of the posterior-to-prior SD ratio and of the distance
                                      of the posterior mean from the prior mean (units of prior SD), by arm, region, parameter
  agreement_with_A8.csv   : level 'subject' - ratio arm/A8 of regional medians (mean +- SD over subjects, real_only ses-01) and
                            Pearson r across subjects between arm and A8 regional medians; level 'voxel' - median over
                            sessions of the within-session voxelwise Pearson r and median |arm - A8|/A8 (part-real)
  discriminability.csv    : tissue contrasts d = median(R1) - median(R2): mean over subjects, between-subject SD, within-subject
                            test-retest SD (7 pairs), contrast-to-retest-noise, contrast-to-between-subject-SD, d relative to A8
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import warnings

import common as C

warnings.filterwarnings("ignore", category=RuntimeWarning)

ARMS = C.BAYES_ARMS
MATCHED = ["A1_D19", "A2_D49", "A3_mixA", "A4_mixB"]
CONTRASTS = [("cortical_GM", "cerebral_WM"), ("thalamus", "cerebral_WM"), ("putamen", "cerebral_WM"),
             ("cortical_GM", "thalamus")]
SUMMARY_REGIONS = ["cortical_GM", "cerebral_WM", "thalamus", "putamen", "caudate"]


def prior_summary():
    f = C.OUTPUTS / "prior_shrinkage.csv"
    if not f.exists():
        return pd.DataFrame()
    ps = pd.read_csv(f)
    ps = ps[ps.part == "real"]
    if ps.empty:
        return pd.DataFrame()
    rows = []
    for (arm, region), g in ps.groupby(["arm", "region"]):
        for p in C.PARAM_KEYS:
            rows.append(dict(arm=arm, region=region, param=p, n_sessions=g[["sub", "ses"]].drop_duplicates().shape[0],
                             sd_ratio=g[f"sdratio_{p}"].median(), sd_ratio_robust=g[f"sdratio_robust_{p}"].median(),
                             mean_dist_prior=g[f"absdev_{p}"].median()))
    out = pd.DataFrame(rows)
    out.to_csv(C.OUTPUTS / "prior_shrinkage_summary.csv", index=False, float_format="%.5g")
    return out


def prior_md(out):
    if out.empty:
        return "_Prior-shrinkage diagnostic not available yet._\n"
    lines = []
    for p in C.PARAM_KEYS:
        lines.append(f"\n**{C.PARAM_PLAIN[p]}**: median over part-real sessions; cells = posterior/prior SD ratio"
                     + (" (n/a: v_i posterior SD is not saved)" if p == "vi" else "") + " / distance of posterior mean from prior mean in prior SDs\n")
        rows = []
        for r in SUMMARY_REGIONS + ["__median9__"]:
            row = {"region": "median of 9 regions" if r == "__median9__" else C.REGION_PRETTY[r]}
            for a in ARMS:
                q = out[(out.arm == a) & (out.param == p)]
                q = q if r == "__median9__" else q[q.region == r]
                if q.empty:
                    row[C.ARM_SHORT[a]] = ""
                    continue
                sdr = q.sd_ratio.median()
                row[C.ARM_SHORT[a]] = (f"{sdr:.3f} / " if np.isfinite(sdr) else "n/a / ") + f"{q.mean_dist_prior.median():.2f}"
            rows.append(row)
        lines.append(C.md_table(pd.DataFrame(rows)))
    return "\n".join(lines) + "\n"


def agreement():
    L = C.long_params(C.load_region_medians())
    rows = []
    d = C.subset_set(L, "real_only")
    d = d[d.method == "bayes"]
    piv = d.pivot_table(index=["sub", "region", "param"], columns="arm", values="value", aggfunc="first")
    if "A8_all" in piv:
        for arm in MATCHED:
            if arm not in piv:
                continue
            for (region, param), g in piv.reset_index().groupby(["region", "param"]):
                g = g.dropna(subset=[arm, "A8_all"])
                if len(g) < 2:
                    continue
                ratio = g[arm] / g["A8_all"]
                r = float(np.corrcoef(g[arm], g["A8_all"])[0, 1]) if g[arm].std() > 0 and g["A8_all"].std() > 0 else np.nan
                rows.append(dict(level="subject", arm=arm, region=region, param=param, n=len(g), ratio_mean=ratio.mean(),
                                 ratio_sd=ratio.std(ddof=1), r_across_subjects=r))
    f = C.OUTPUTS / "agreement_voxelwise_by_session.csv"
    if f.exists():
        v = pd.read_csv(f)
        v = v[v.part == "real"]
        for (arm, region, param), g in v.groupby(["arm", "region", "param"]):
            rows.append(dict(level="voxel", arm=arm, region=region, param=param, n=g[["sub", "ses"]].drop_duplicates().shape[0],
                             r_voxel_median=g.r.median(), madrel_voxel_median=g.madrel.median()))
    out = pd.DataFrame(rows)
    if len(out):
        out.to_csv(C.OUTPUTS / "agreement_with_A8.csv", index=False, float_format="%.5g")
    return out


def agreement_md(ag):
    if ag.empty:
        return "_Agreement with A8 not available yet._\n"
    out = []
    s = ag[ag.level == "subject"]
    v = ag[ag.level == "voxel"]
    for p in C.PARAM_KEYS:
        out.append(f"\n**{C.PARAM_PLAIN[p]}**: arm/A8 ratio of regional medians, mean ± SD over subjects (real_only, ses-01); r = Pearson r across "
                   "subjects; vox r = within-session voxelwise Pearson r (median over sessions); mad = median absolute relative difference "
                   "(arm−A8)/A8 per voxel (median over sessions)\n")
        rows = []
        for r in SUMMARY_REGIONS:
            row = {"region": C.REGION_PRETTY[r]}
            for a in MATCHED:
                q = s[(s.arm == a) & (s.region == r) & (s.param == p)]
                w = v[(v.arm == a) & (v.region == r) & (v.param == p)]
                t1 = f"{q.ratio_mean.iloc[0]:.2f}±{q.ratio_sd.iloc[0]:.2f}; r {q.r_across_subjects.iloc[0]:.2f}" if len(q) else "n/a"
                t2 = f"vox r {w.r_voxel_median.iloc[0]:.2f}; mad {w.madrel_voxel_median.iloc[0]:.2f}" if len(w) else "n/a"
                row[C.ARM_SHORT[a]] = f"{t1}; {t2}"
            rows.append(row)
        out.append(C.md_table(pd.DataFrame(rows)))
    return "\n".join(out) + "\n"


def discriminability():
    L = C.long_params(C.load_region_medians())
    L = L[(L.part == "real") & (L.method == "bayes")]
    piv = L.pivot_table(index=["sub", "ses", "arm", "param"], columns="region", values="value", aggfunc="first").reset_index()
    rows = []
    for arm in ARMS:
        for p in C.PARAM_KEYS:
            q = piv[(piv.arm == arm) & (piv.param == p)]
            for r1, r2 in CONTRASTS:
                if r1 not in q or r2 not in q:
                    continue
                q1 = q[q.ses == "ses-01"].set_index("sub")
                q2 = q[q.ses == "ses-02"].set_index("sub")
                d1 = (q1[r1] - q1[r2]).dropna()
                if len(d1) < 2:
                    continue
                common = d1.index.intersection((q2[r1] - q2[r2]).dropna().index)
                sdw = np.nan
                if len(common) >= 2:
                    a1 = d1[common].to_numpy()
                    a2 = (q2[r1] - q2[r2])[common].to_numpy()
                    sdw = float(np.sqrt(np.mean((a1 - a2) ** 2 / 2)))
                sdb = float(d1.std(ddof=1))
                rows.append(dict(arm=arm, param=p, region1=r1, region2=r2, n_subjects=len(d1), n_pairs=len(common),
                                 d_mean=float(d1.mean()), sd_between=sdb, sd_within=sdw,
                                 contrast_to_retest_noise=d1.mean() / sdw if sdw and sdw > 0 else np.nan,
                                 contrast_to_between_sd=d1.mean() / sdb if sdb > 0 else np.nan))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    a8 = out[out.arm == "A8_all"].set_index(["param", "region1", "region2"]).d_mean
    def rel(d, p, r1, r2):
        ref = a8.get((p, r1, r2), np.nan)
        return d / ref if np.isfinite(ref) and ref != 0 else np.nan

    out["d_rel_to_A8"] = [rel(d, p, r1, r2) for d, p, r1, r2 in zip(out.d_mean, out.param, out.region1, out.region2)]
    out.to_csv(C.OUTPUTS / "discriminability.csv", index=False, float_format="%.5g")
    return out


def discr_md(out):
    if out.empty:
        return "_Discriminability not available yet._\n"
    lines = ["\nCells: contrast-to-retest-noise (mean d / within-subject SD of d) | contrast-to-between-subject SD | d relative to A8's d. "
             "d = median(R1) − median(R2), real_only, ses-01 (N subjects), retest SD from the test-retest pairs.\n"]
    for p in C.PARAM_KEYS:
        rows = []
        for r1, r2 in CONTRASTS:
            row = {"contrast": f"{p}: {C.REGION_PRETTY[r1]} − {C.REGION_PRETTY[r2]}"}
            for a in ARMS:
                q = out[(out.arm == a) & (out.param == p) & (out.region1 == r1) & (out.region2 == r2)]
                row[C.ARM_SHORT[a]] = (f"{q.contrast_to_retest_noise.iloc[0]:.1f} / {q.contrast_to_between_sd.iloc[0]:.1f} / "
                                       f"{q.d_rel_to_A8.iloc[0]:.2f}") if len(q) else ""
            rows.append(row)
        lines.append(C.md_table(pd.DataFrame(rows)))
        lines.append("")
    return "\n".join(lines)


def run():
    ps = prior_summary()
    ag = agreement()
    dc = discriminability()
    (C.OUTPUTS / "prior_shrinkage_summary.md").write_text(prior_md(ps), encoding="utf-8")
    (C.OUTPUTS / "agreement_with_A8.md").write_text(agreement_md(ag), encoding="utf-8")
    (C.OUTPUTS / "discriminability.md").write_text(discr_md(dc), encoding="utf-8")
    print(f"step 3c: prior summary {len(ps)} rows, agreement {len(ag)} rows, discriminability {len(dc)} rows")


if __name__ == "__main__":
    run()
