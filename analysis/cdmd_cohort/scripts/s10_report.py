"""Step 10: assemble analysis/cdmd_cohort/report.md from outputs/*.csv (regenerated on every run)."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

import common as C

PN = C.PARAM_PLAIN


def _read(name):
    f = C.OUTPUTS / name
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def fmt_ms(m, s, n, nd=3):
    if not np.isfinite(m):
        return ""
    return f"{m:.{nd}g} ± {s:.{nd}g} (N={n})" if np.isfinite(s) else f"{m:.{nd}g} (N={n})"


def table_cohort(IS, which="real_only"):
    out = []
    d = IS[(IS["set"] == which) & (IS.method == "bayes")]
    if d.empty:
        return f"_No Bayes fit has >= 2 subjects in the {which} set yet._\n"
    for p in C.PARAM_KEYS:
        out.append(f"\n**{C.PARAM_PLAIN[p]}** ({[x[3] for x in C.PARAMS if x[0] == p][0]}), mean ± SD across subjects (N); "
                   "CV = SD/mean in `intersubject.csv`\n")
        rows = []
        for r in C.REGION_NAMES:
            row = {"region": C.REGION_PRETTY[r]}
            for a in C.BAYES_ARMS:
                q = d[(d.region == r) & (d.arm == a) & (d.param == p)]
                row[C.ARM_SHORT[a]] = fmt_ms(q["mean"].iloc[0], q["sd"].iloc[0], int(q.n_subjects.iloc[0])) if len(q) else ""
            rows.append(row)
        out.append(C.md_table(pd.DataFrame(rows)))
    return "\n".join(out) + "\n"


def table_map_cohort(IS, which="real_only"):
    d = IS[(IS["set"] == which) & (IS.method == "map") & (IS.arm == "A8_all")]
    if d.empty:
        return ""
    rows = []
    for r in C.REGION_NAMES:
        row = {"region": C.REGION_PRETTY[r]}
        for p in C.PARAM_KEYS:
            q = d[(d.region == r) & (d.param == p)]
            row[PN[p]] = fmt_ms(q["mean"].iloc[0], q["sd"].iloc[0], int(q.n_subjects.iloc[0])) if len(q) else ""
        rows.append(row)
    return ("\nA8 **MAP** (part-real, ses-01):\n\n" + C.md_table(pd.DataFrame(rows)) + "\n")


def table_retest(TR):
    if TR.empty:
        return "_Test-retest not available yet (needs >= 2 subjects with the same fit in ses-01 and ses-02)._\n"
    out = []
    for part, lab in (("real", "part-real (primary)"), ("mag", "magnitude (secondary)")):
        d = TR[(TR.part == part) & (TR.method == "bayes")]
        if d.empty:
            continue
        out.append(f"\n**{lab}**, wCV (ICC(3,1)); n pairs = {int(d.n_pairs.max())}. 95% CIs (bootstrap over subjects) are in "
                   "`test_retest_regional.csv`.\n")
        for p in C.PARAM_KEYS:
            rows = []
            for r in C.REGION_NAMES:
                row = {"region": f"{C.REGION_PRETTY[r]} [{PN[p]}]"}
                for a in C.BAYES_ARMS:
                    q = d[(d.region == r) & (d.arm == a) & (d.param == p)]
                    row[C.ARM_SHORT[a]] = f"{q.wcv.iloc[0]:.2f} ({q.icc.iloc[0]:.2f})" if len(q) else ""
                rows.append(row)
            out.append(C.md_table(pd.DataFrame(rows)))
            out.append("")
    if not out:
        return "_No Bayes test-retest pairs yet._\n"
    return "\n".join(out)


def table_realmag(RM):
    if RM.empty:
        return "_Not available yet (needs >= 2 ses-01 sessions fitted for both real and magnitude)._\n"
    out = []
    for method, arm in (("bayes", "A8_all"), ("map", "A8_all"), ("bayes", "A3_mixA")):
        d = RM[(RM.method == method) & (RM.arm == arm)]
        if d.empty:
            continue
        out.append(f"\n**{arm} {method.upper()}**: mean ± SD of (mag − real)/real across sessions (N sessions)\n")
        rows = []
        for r in C.REGION_NAMES:
            row = {"region": C.REGION_PRETTY[r]}
            for p in C.PARAM_KEYS:
                q = d[(d.region == r) & (d.param == p)]
                row[PN[p]] = (f"{100 * q.rel_diff_mean.iloc[0]:+.0f}% ± {100 * q.rel_diff_sd.iloc[0]:.0f}% (N={int(q.n_sessions.iloc[0])})"
                              if len(q) and np.isfinite(q.rel_diff_sd.iloc[0]) else
                              (f"{100 * q.rel_diff_mean.iloc[0]:+.0f}% (N={int(q.n_sessions.iloc[0])})" if len(q) else ""))
            rows.append(row)
        out.append(C.md_table(pd.DataFrame(rows)))
    return "\n".join(out) + "\n"


def table_delta(DC):
    if DC.empty:
        return "_Not available yet (needs A1-A4 Bayes fits for >= 2 subjects)._\n"
    out = []
    for s in C.SETS:
        d = DC[DC["set"] == s]
        if d.empty:
            continue
        out.append(f"\nSet `{s}` (ses-01): ratio of regional medians, mean ± SD across subjects\n")
        rows = []
        for r in C.REGION_NAMES:
            row = {"region": C.REGION_PRETTY[r]}
            for pair in sorted(d.pair.unique()):
                for p in C.PARAM_KEYS:
                    q = d[(d.region == r) & (d.param == p) & (d.pair == pair)]
                    row[f"{pair.split(' ')[0]} {PN[p]}"] = (f"{q.ratio_mean.iloc[0]:.2f} ± {q.ratio_sd.iloc[0]:.2f}" if len(q) else "")
            rows.append(row)
        out.append(C.md_table(pd.DataFrame(rows)))
    return "\n".join(out) + "\n"


def qc_text(fov, regq):
    out = []
    if fov.empty:
        return "_QC not run._\n"
    f = fov
    out.append(f"- FOV: {len(f)} session x part masks examined; in-plane (A-P, S-I) 220 mm, left-right (slice axis) "
               f"{', '.join(sorted(f.fov_mm.str.split('x').str[0].unique()))} mm. The brain mask touches a lateral (left-right) FOV face in "
               f"{int(f.touches_lateral.sum())}/{len(f)} masks; median fraction of brain-mask voxels in the outermost 2 slices of the two "
               f"lateral faces: {100 * f.lateral_clip_frac.median():.2f}% (max {100 * f.lateral_clip_frac.max():.2f}%). "
               f"Anterior-posterior / superior-inferior faces touched in "
               f"{int((f[['touch_y_lo', 'touch_y_hi', 'touch_z_lo', 'touch_z_hi']].any(axis=1)).sum())} masks "
               "(full per-face fractions in `outputs/qc_fov.csv`).")
    e = f[f.a8_method.astype(str).isin(["bayes", "map"])]
    if len(e):
        nb = int((e.a8_method == "bayes").sum())
        out.append(f"- Lateral-edge description (no automatic flag): for {len(e)} session-parts ({nb} with A8 Bayes, {len(e) - nb} with the MAP "
                   "fallback while Bayes is missing), median A8 v_i, rho and k_io of cortical GM within 10 mm of each lateral FOV face versus the "
                   "interior (>= 10 mm from both faces), in `outputs/qc_fov.csv` (`med_{vi,rho,kio}_gm_{left10mm,right10mm,interior}`; the k_io "
                   "fraction above the cohort P99 is kept as `frac_kio_gt_p99_*`). The montages are judged visually.")
        d = e[["sub", "ses", "part", "a8_method", "med_vi_gm_left10mm", "med_vi_gm_right10mm", "med_vi_gm_interior",
               "med_rho_gm_left10mm", "med_rho_gm_right10mm", "med_rho_gm_interior"]].copy()
        d.columns = ["sub", "ses", "part", "A8", "v_i L", "v_i R", "v_i int.", "rho L", "rho R", "rho int."]
        out.append("\nMedian cortical-GM A8 values within 10 mm of the left (L) / right (R) FOV face versus interior (int.):\n")
        out.append(C.md_table(d, "{:.3g}"))
        out.append("")
    out.append("- Montages `figures/qc_edge_artifact_montage.png` (part-real sessions) and `figures/qc_edge_artifact_montage_mag.png` "
               "(magnitude-only sessions): per session the axial slice with most thalamus voxels, row 1 = A8 v_i, row 2 = A8 rho, identical display "
               "limits. In sub-001 the patch is in right middle/inferior temporal cortex about 6-24 mm from the right lateral FOV face "
               "(slice z about 69), most visible in v_i and rho.")
    if not regq.empty:
        out.append("\n**Registration QC (ses-02 -> ses-01, rigid, mutual information)**\n")
        d = regq[["sub", "ncc_b0_before", "ncc_b0_after", "ncc_highb_before", "ncc_highb_after", "trans_norm_mm", "rot_angle_deg"]].copy()
        d.columns = ["sub", "NCC b0 before", "NCC b0 after", "NCC b2400 before", "NCC b2400 after", "|translation| mm", "rotation deg"]
        out.append(C.md_table(d, "{:.3f}"))
    return "\n".join(out) + "\n"


def voxel_text(VX):
    if VX.empty:
        return "_Voxelwise test-retest not available yet (needs >= 1 subject with part-real fits in both sessions)._\n"
    m = VX[VX["sub"] == "MEAN"]
    out = [f"Mean over {int(m.n_pairs.max())} pair(s); cortical GM and cerebral WM shown (all regions in `test_retest_voxelwise.csv`). "
           "Entries: Pearson r / voxelwise wCV / ICC(3,1) across voxels; in brackets r and wCV with ses-01 smoothed by sigma = 0.41 voxel "
           "(the equivalent of linear interpolation applied to ses-02).\n"]
    rows = []
    for (method, arm), g in m.groupby(["method", "arm"], sort=False):
        for r in ("cortical_GM", "cerebral_WM"):
            row = {"fit": f"{arm} {method}", "region": C.REGION_PRETTY[r]}
            for p in C.PARAM_KEYS:
                q = g[(g.region == r) & (g.param == p)]
                row[PN[p]] = (f"{q.r.iloc[0]:.2f} / {q.wcv.iloc[0]:.2f} / {q.icc.iloc[0]:.2f} [{q.r_ses01_smoothed.iloc[0]:.2f}, "
                              f"{q.wcv_ses01_smoothed.iloc[0]:.2f}]") if len(q) else ""
            rows.append(row)
    out.append(C.md_table(pd.DataFrame(rows)))
    return "\n".join(out) + "\n"


def sigma_text(sig):
    base = ("- **σ_m:** ALL Bayes fits (every session, both parts) use the single global σ_m = 0.010934 (decision recorded by the coordinator; "
            "= sub-001 part-real tissue-residual σ). The per-session σ_m rule (`outputs/sigma/sigma_summary.csv`) is reported but **not used** for the fits.")
    if sig.empty:
        return base
    r = sig.rms_over_sigma_noise
    rows = "; ".join(f"{a} {b} {c}: {d:.5f} ({e:.2f})" for a, b, c, d, e in zip(sig["sub"], sig.ses, sig.part, sig.sigma_m_5g, r))
    return (base + f" Over {len(sig)} session x part entries, the median tissue MAP residual / noise-implied σ ratio is {r.median():.2f} "
            f"(range {r.min():.2f}-{r.max():.2f}) and the per-session σ_m ranges {sig.sigma_m.min():.5f}-{sig.sigma_m.max():.5f} "
            f"(global/session = {1 / sig.sigma_m_over_global.max():.2f}-{1 / sig.sigma_m_over_global.min():.2f}). "
            f"Per-session σ_m (residual/noise ratio): {rows}.")


def caveats(sig, shell, region_df, fov=None):
    sg = ""
    if not sig.empty:
        r = sig.rms_over_sigma_noise
        sg = (f" (`outputs/sigma/sigma_summary.csv`: tissue MAP residual RMS / shell-noise sigma = {r.median():.2f} median, "
              f"range {r.min():.2f}-{r.max():.2f} over {len(sig)} session x part entries; this is where the global sigma_m = 0.010934 comes from, "
              "about 1.7x the noise-implied sigma of sub-001)")
    if not shell.empty:
        lst = "; ".join(f"{a} {b} {c} delta {d} b={e}: {g}/{f} directions" for a, b, c, d, e, f, g in
                        zip(shell["sub"], shell.ses, shell.part, shell.Delta, shell.b, shell.n_ref, shell.n_this))
        sd = f" Deviations from sub-001's direction counts (`outputs/shell_deviations.csv`): {lst}."
    else:
        sd = " `outputs/shell_deviations.csv` was not present when this report was generated."
    lat = lateral_text(fov) if fov is not None else ""
    return f"""
1. **FOV clipping.** The DWI field of view is only 132-140 mm wide in the left-right direction (66-70 slices of 2 mm), so the lateral brain
   edges (temporal/lateral convexity cortex) are clipped in every session; see the QC section for the fraction of mask voxels in the outer slices.
   Lateral cortical estimates are therefore less reliable and the regional medians of cortical GM include these edge voxels.
2. **sub-001 right lateral temporal artifact.** In sub-001 a patch of high k_io, rho, V and v_i is seen in the right lateral temporal lobe near the
   FOV edge (A2-A8; `analysis/cdmd_delta_comparison/figures/fig_maps_bayes_grid.png`). Whether other subjects show it is addressed by the montage
   and `outputs/qc_fov.csv`; see the QC section. It is part of sub-001's regional medians and not removed.
3. **Direction averaging.** The b = 1500 and 2300 shells average 32 directions, all other shells 64 (the prep step records the true counts), so
   per-shell noise is not uniform while the fit uses a single sigma_m. {sd}
4. **Library window.** The b = 2300 and 2400 columns are interpolated library columns just below the validated b window of the library; every arm
   contains at least one of them (A1, A3: b = 2400; A2, A4: b = 2300; A8: both).
5. **MAP residuals ~1.7x noise.** MAP residuals of the A8 fit are about 1.7x what the measured noise predicts{sg}. The Bayes posterior SDs
   are computed at the global sigma_m, which is chosen to match this residual level, so the relative posterior SD reflects model misfit as well as noise.
6. **Cortical GM versus literature.** Cortical GM estimates disagree with Springer's MADI II by about a factor of 10 (cause unresolved; see
   `literature_expected_values.md`), so absolute values should not be interpreted as cell densities without that being resolved.
7. **Test-retest power.** n = 7 same-day rescan pairs (sub-001..007; the rescan includes repositioning) gives wide confidence intervals for wCV
   and especially for ICC (the between-subject range of only 7 subjects is small for many regions; rescan subset age 22-72 y, see `demographics.md`). Same-day test-retest excludes biological and day-to-day variability; wCV is a lower bound for longitudinal reproducibility.
   Cells in the multi-Delta comparison share subjects and regions and are not independent.
8. **Magnitude noise floor.** Magnitude data (all 26 subjects; the only data for sub-015..026) are biased by the Rician noise floor at high b and
   are noisier in the fit; the real-vs-magnitude table quantifies the bias on the 14 subjects with both. The pooled `main` set (CSVs only, not recommended) mixes part-real
   (sub-001..014) and magnitude (sub-015..026) subjects: this is a confound for between-subject CV and for any group comparison, and `real_only` /
   `mag_all` sets are provided for sensitivity.
9. **Voxelwise registration.** ses-02 maps are rigidly resampled (linear, with mask-normalised interpolation) into ses-01 space; interpolation smooths
   ses-02 only, i.e. ses-02 noise is reduced relative to ses-01 (asymmetric noise), which biases voxelwise r and wCV relative to a retest without resampling and cannot be removed exactly. A sensitivity analysis smooths ses-01
   with the equivalent Gaussian (sigma = 0.41 voxel). Residual misregistration (sub-voxel, plus slice-wise distortion/eddy residuals that a rigid
   transform cannot model) lowers voxelwise agreement.
10. **Demographics.** Only group summaries are public (age 22-72 y, mean 36.8, 17 F / 9 M); per-subject age and sex are not available, so no age or sex
    analyses were done.
11. **Exclusions.** CSF is removed by ADC > 1.5e-3 mm^2/s (from the delta = 19 ms b = 1500 shell of the same part), b0 <= 0 and non-positive
    b = 1500 voxels are excluded; exclusion counts per region are in `region_medians.csv`.
12. **Global sigma_m.** All Bayes fits use the single global sigma_m = 0.010934 (sub-001 part-real); per-session sigma_m values differ (see
    `outputs/sigma/sigma_summary.csv`), so the posterior width does not track each session's own noise level.
13. **Lateral-edge elevation is not unique to sub-001.** Elevated v_i / k_io in cortical GM adjacent to the left-right FOV faces occurs in several sessions:
    sub-001 ses-01 shows a strong right-temporal patch, while sub-002 ses-01/02 and sub-004 ses-02 show milder lateral-edge elevation in the montage
    (visual impression, `figures/qc_edge_artifact_montage.png`). Edge versus interior medians across sessions: {lat or 'not available'}
    Part of the edge-minus-interior difference is expected from anatomy (lateral convexity cortex versus medial/deep cortex), so the difference alone does not isolate an artifact. The cause is not established. One untested hypothesis is a residual spatial b-value error from gradient nonlinearity far from isocenter on the
    Connectom scanner; the CDMD zips contain no per-voxel gradient-deviation maps, so this cannot be tested or corrected here.
14. **Repeatability is not information.** Single-Delta arms (A1, A2) have the lowest test-retest wCV for k_io, rho and v_i and the lowest between-subject CV for k_io, but their posteriors are
    close to the library prior for rho (posterior/prior SD ratio about 1) and wide for k_io; low variability across repeated scans or subjects is
    expected for a prior-dominated posterior mean. See the prior-shrinkage, agreement-with-A8 and discriminability tables above.
"""


def _optional_text(name):
    """Verbatim content of a coordinator-written file in analysis/cdmd_cohort/ (read only, never written here), or None."""
    f = C.COHORT_DIR / name
    if f.is_file():
        t = f.read_text(encoding="utf-8").strip()
        return t or None
    return None


def _optional_section(heading, name, fallback):
    t = _optional_text(name)
    if t is None:
        return [] if fallback is None else [heading, "", fallback, ""]
    return [heading, "", t, ""]


def _read_md(name, fallback):
    f = C.OUTPUTS / name
    return f.read_text(encoding="utf-8") if f.exists() else fallback


def information_section():
    na = "_not available yet_"
    pri = {}
    pf = C.OUTPUTS / "prior_info.json"
    if pf.exists():
        pri = json.loads(pf.read_text())
    ptxt = ""
    if pri:
        pp = pri["params"]
        ptxt = (f"Prior used by `scripts/fit_data.py --method bayes` (read from the code, not edited): the {pri['n_candidates']} cellular library entries of "
                f"`{pri['library']}` with v_i = rho*V*1e-6 in [{pri['vi_limits'][0]}, {pri['vi_limits'][1]}] (defaults; no free-water atom, no rho cap), each weighted by "
                "the per-entry quadrature weight stored in the library (midpoint elements rho*V*dlogrho*dlogV*dk, i.e. a prior uniform in physical rho, V, k_io; "
                f"prior n_eff = {pri['prior_n_eff']:.0f}); the posterior is weight x exp(-residual/(2 sigma_m^2)). Marginal prior mean (SD): "
                + "; ".join(f"{C.PARAM_PLAIN[p]} {pp[p]['mean']:.4g} ({pp[p]['sd']:.4g})" for p in C.PARAM_KEYS)
                + ". The rho and V priors are very heavy tailed (prior medians "
                + ", ".join(f"{C.PARAM_PLAIN[p]} {pp[p]['median']:.3g}" for p in ('rho', 'V'))
                + ") so SD ratios for V are tiny for every arm and the robust variant (prior IQR/1.349) is in `prior_shrinkage_summary.csv`.")
    return [
        "### Beyond repeatability: prior shrinkage, agreement with A8 and tissue discriminability",
        "",
        "Repeatability (wCV, ICC) measures how much an estimate changes when the same data are acquired again. It does not measure how much the data "
        "constrain the estimate: a posterior mean that sits close to the prior mean for any data (prior-dominated posterior, strong shrinkage) is "
        "highly repeatable and between-subject-homogeneous but carries little information. The following metrics therefore ask how informative each arm is.",
        "",
        "**(A) Prior shrinkage.** Posterior-to-prior SD ratio (median over voxels of the posterior SD divided by the prior SD; 1 = the data did not narrow "
        "the prior at all, small = informative) and the distance of the posterior mean from the prior mean in prior SDs. v_i posterior SD is not saved by "
        "`fit_data.py`, so its SD ratio is not available. " + ptxt,
        _read_md("prior_shrinkage_summary.md", na),
        "**(B) Agreement with the all-shell reference A8.** For each matched arm: ratio arm/A8 of the regional medians (mean ± SD over the real_only subjects, ses-01), "
        "Pearson r across subjects between the arm's and A8's regional medians, and, within each session on the same voxels (no registration), the voxelwise "
        "Pearson r and the median absolute relative difference |arm − A8|/A8 (median over sessions). Caveat: A8 contains all A1-A4 shells, so agreement is "
        "partly built in, but equally for the four arms (each uses 3 of A8's 9 shells). A8 is our best estimate, not ground truth.",
        _read_md("agreement_with_A8.md", na),
        "**(C) Tissue discriminability.** For region pairs (GM-WM, thalamus-WM, putamen-WM, GM-thalamus), d = median(R1) − median(R2) per subject (real_only, ses-01): "
        "contrast-to-retest-noise = mean d divided by the within-subject test-retest SD of d (SD_w = sqrt(mean((d1−d2)^2/2)) over the pairs), "
        "contrast-to-between-subject SD = mean d / SD of d across subjects, and d relative to A8's d (1 = the arm reproduces the A8 contrast, sign flips and "
        "values far from 1 mean it does not).",
        _read_md("discriminability.md", na),
        "![information beyond repeatability](figures/multidelta_information.png)",
        "",
    ]


def lateral_text(fov):
    if fov.empty or "med_vi_gm_interior" not in fov:
        return ""
    e = fov[fov.a8_method.astype(str) == "bayes"]
    e = e.dropna(subset=["med_vi_gm_interior"])
    if e.empty:
        return ""
    out = []
    for part in ("real", "mag"):
        q = e[e.part == part]
        if q.empty:
            continue
        out.append(f"{part} (n = {len(q)} sessions): median cortical-GM A8 v_i left edge / right edge / interior = "
                   f"{q.med_vi_gm_left10mm.median():.3f} / {q.med_vi_gm_right10mm.median():.3f} / {q.med_vi_gm_interior.median():.3f}, k_io = "
                   f"{q.med_kio_gm_left10mm.median():.0f} / {q.med_kio_gm_right10mm.median():.0f} / {q.med_kio_gm_interior.median():.0f} s^-1, rho = "
                   f"{q.med_rho_gm_left10mm.median():.2f} / {q.med_rho_gm_right10mm.median():.2f} / {q.med_rho_gm_interior.median():.2f}; "
                   f"edge > interior in v_i for {int((q.med_vi_gm_left10mm > q.med_vi_gm_interior).sum())}/{len(q)} (left) and "
                   f"{int((q.med_vi_gm_right10mm > q.med_vi_gm_interior).sum())}/{len(q)} (right) sessions")
    r = e[e.part == "real"].copy()
    s1 = r[(r["sub"] == "sub-001") & (r.ses == "ses-01")]
    extra = ""
    if len(s1):
        x = s1.iloc[0]
        extra = (f" sub-001 ses-01: v_i {x.med_vi_gm_left10mm:.3f} / {x.med_vi_gm_right10mm:.3f} / {x.med_vi_gm_interior:.3f}, k_io "
                 f"{x.med_kio_gm_left10mm:.0f} / {x.med_kio_gm_right10mm:.0f} / {x.med_kio_gm_interior:.0f}.")
    return ("; ".join(out) + "." + extra + " (`outputs/qc_fov.csv`, columns `med_{vi,rho,kio}_gm_{left10mm,right10mm,interior}`; cortical GM within 10 mm "
            "of the left / right FOV face versus >= 10 mm from both faces.)")


def run():
    rm = _read("region_medians.csv")
    if rm.empty:
        C.note("report: no region_medians.csv")
        return
    IS, RM, TR = _read("intersubject.csv"), _read("real_vs_mag.csv"), _read("test_retest_regional.csv")
    DC, VX, FOV = _read("delta_consistency.csv"), _read("test_retest_voxelwise.csv"), _read("qc_fov.csv")
    REGQ = _read("registration_qc.csv")
    sig = pd.read_csv(C.OUTPUTS / "sigma" / "sigma_summary.csv") if (C.OUTPUTS / "sigma" / "sigma_summary.csv").exists() else pd.DataFrame()
    sig_path = C.COHORT_DIR / "outputs" / "sigma" / "sigma_summary.csv"
    if sig.empty and sig_path.exists():
        sig = pd.read_csv(sig_path)
    sh_path = C.COHORT_DIR / "outputs" / "shell_deviations.csv"
    shell = pd.read_csv(sh_path) if sh_path.exists() else pd.DataFrame()
    md_f = C.OUTPUTS / "multidelta_summary.md"
    md_sum = md_f.read_text(encoding="utf-8") if md_f.exists() else "_n/a_\n"
    val_f = C.OUTPUTS / "validation_slide_table_v2.txt"
    val = val_f.read_text(encoding="utf-8").strip() if val_f.exists() else "not run"
    rep_f = C.OUTPUTS / "representative_subject.json"
    rep = json.loads(rep_f.read_text()) if rep_f.exists() else {}

    sp = rm[["sub", "ses", "part"]].drop_duplicates()
    fits = rm[["sub", "ses", "part", "arm", "method"]].drop_duplicates()
    n_sub = rm["sub"].nunique()
    n_pairs = int(TR.n_pairs.max()) if len(TR) else 0
    hdr = [
        "# CDMD cohort: multi-Δ MADI analysis report",
        "",
        f"_Generated {dt.datetime.now().strftime('%Y-%m-%d %H:%M')} by `analysis/cdmd_cohort/scripts/run_analysis.py` (regenerated on every run)._",
        "",
        f"**Included:** {len(fits)} finished fits ({int((fits.method == 'bayes').sum())} Bayes, {int((fits.method == 'map').sum())} MAP) in "
        f"{len(sp)} session x part combinations ({int((sp.part == 'real').sum())} part-real, {int((sp.part == 'mag').sum())} magnitude) from "
        f"{n_sub} subjects; {int(sp.groupby('sub').ses.nunique().gt(1).sum())} subjects with both sessions; maximum test-retest pairs per cell: {n_pairs}. "
        "Cohort target: 26 subjects (ses-01), 7 rescans, 14 with part-real data.",
        "",
        "Interim results while fits are incomplete should not be interpreted; N is shown in every table.",
        "",
        "## Methods summary",
        "",
        "- **Data (sessions):** 33 sessions verified (26 subjects, ses-01, plus 7 same-day rescans, sub-001..007 ses-02). Part-real data exist for "
        "sub-001..014 ses-01 and all 7 ses-02 (21 session-parts); magnitude data for all 33 sessions. Demographics are available only as a group summary "
        "(26 healthy adults, 22-72 y, 17 F / 9 M; Tian et al. 2022, Sci Data 9:7); per-subject age and sex are not public, so no age or sex correlations "
        "were computed.",
        "- **Data:** MGH Connectome Diffusion Microstructure Dataset (26 healthy adults, 3T Connectome, δ = 8 ms, Δ = 19 and 49 ms, 9 b-shells 1500-9850 "
        "s/mm²). sub-001..026 ses-01; sub-001..007 ses-02 (same-day rescan after repositioning). Part-real (phase-corrected real-valued) data for sub-001..014, "
        "magnitude for all. `main` = part-real where available else magnitude (labelled).",
        "- **Fits:** `scripts/fit_data.py --fit`, library `madi_cdmd_d8_D19-49.npz`, shell-averaged data (prescanner-averaged directions), fixed S0, linear residual, "
        "no free water, no Rician. Arms with matched 3 shells: A1 Δ19 {2400, 4750, 6000}; A2 Δ49 {2300, 4250, 6750}; A3 mixed (Δ19 {2400, 6000} + Δ49 {4250}); "
        "A4 mixed (Δ19 {4750} + Δ49 {2300, 6750}); A8 all 9 shells. Bayes with global σ_m = 0.010934 (decision recorded by the coordinator); "
        "MAP of A8 provided for residuals. Only fits with `timing.json` returncode 0 are used.",
        "- **Voxels:** brain mask, b0 > 0, ADC ≤ 1.5e-3 mm²/s (ADC = ln(S0/S1500)/1500 from the part's Δ19 shell average; S1500 ≤ 0 excluded), and FreeSurfer "
        "aparc+aseg region (cortical GM 1000-1035/2000-2035; cerebral WM 2/41; thalamus 10/49; caudate 11/50; putamen 12/51; hippocampus 17/53; "
        "cerebellar cortex 8/47; cerebellar WM 7/46; brainstem 16). Voxel-level summary statistic: median per region and session (Bayes posterior means; v_i = "
        "posterior mean of ρV·1e-6). Units: k_io s⁻¹, ρ 10⁶ cells/µL, V pL, v_i unitless.",
        "- **Statistics:** between-subject mean, SD and CV of regional medians (ses-01, one value per subject). Test-retest (ses-01 vs ses-02): "
        "within-subject CV wCV = sqrt(mean(s²/m²)) with s² = (x1−x2)²/2, m = pair mean; ICC(3,1) (two-way mixed, consistency, single measure; own implementation, "
        "cross-checked against pingouin ICC3 on every cell); 95% bootstrap CIs over subjects (2000 resamples, fixed seed, only for ≥ 4 pairs). Real vs magnitude: "
        "paired relative difference (mag − real)/real, ses-01 only, plus Bland-Altman bias and 95% limits of agreement. Voxelwise: rigid registration "
        "(dipy, mutual information) of ses-02 to ses-01, Pearson r, wCV and ICC(3,1) across voxels per region.",
        sigma_text(sig),
        f"- **Validation:** {val}.",
        "",
        "## Cohort summary (ses-01, Bayes)",
        "",
        "Primary set for absolute values and between-subject statistics: **part-real subjects only (`real_only`, n = 14)**. Magnitude data are biased "
        "relative to part-real (k_io about 21-35% lower in GM / deep GM, see the real-vs-magnitude section), so the pooled `main` set (part-real for "
        "sub-001..014 + magnitude for sub-015..026) mixes a data-type bias into between-subject statistics: it is kept in the CSVs only (pooled, not "
        "recommended). `mag_all` (all 26 magnitude sessions) is the homogeneous secondary set.",
        "",
        "### Part-real subjects (real_only, n = 14)",
        table_cohort(IS, "real_only") + table_map_cohort(IS, "real_only"),
        "### All magnitude sessions (mag_all, n = 26)",
        table_cohort(IS, "mag_all") + table_map_cohort(IS, "mag_all"),
        "## Test-retest: wCV (ICC) per region, arm and parameter",
        table_retest(TR),
        "## Does multi-Δ improve reproducibility at a matched shell count?",
        "",
        md_sum,
        "![multi-delta reproducibility](figures/multidelta_reproducibility.png)",
        "",
        *information_section(),
        "## Real versus magnitude data",
        table_realmag(RM),
        "## Δ-consistency (A2/A1 single-Δ pair, A4/A3 mixed pair)",
        table_delta(DC),
        "## Voxelwise test-retest",
        voxel_text(VX),
        "## QC",
        qc_text(FOV, REGQ),
        "![edge artifact montage](figures/qc_edge_artifact_montage.png)",
        "",
        "## Representative subject for the map grid",
        ("" if not rep else
         (f"Selected **{rep['subject']}** (ses-01 part-real; root-sum-square relative deviation of its A8 GM/WM medians from the cohort median "
          f"{rep.get('score_root_sum_sq_rel_dev', float('nan')):.3f}; cohort of {rep.get('n_cohort')}). See `figures/map_grid_representative.png`."
          if rep.get("subject") else f"Not yet available: {rep.get('note')}")),
        "",
        "## Figures",
        "",
        "`cohort_boxstrip_{kio,rho,V,vi}.png`, `test_retest_scatter.png`, `test_retest_bland_altman.png`, `multidelta_reproducibility.png`, "
        "`map_grid_representative.png`, `qc_edge_artifact_montage.png`, `qc_registration_sub-NNN.png` (those present in `figures/`).",
        "",
        "## Caveats",
        caveats(sig, shell, rm, FOV),
        *_optional_section("## Comparison with literature", "literature_comparison.md", None),
        "## Interpretation",
        "",
        _optional_text("interpretation.md") or "to be written by coordinator",
        "",
    ]
    (C.OUT_ROOT / "report.md").write_text("\n".join(hdr), encoding="utf-8")
    print(f"step 10: report.md written ({len(fits)} fits, {len(sp)} session-parts)")


if __name__ == "__main__":
    run()
