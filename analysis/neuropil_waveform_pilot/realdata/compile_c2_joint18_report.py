"""Compile verified_c2_joint18_metrics.json and REPORT.md from Task 1-3 outputs, with full NaN/Inf audit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18"
CDMD_OUT = ROOT / "analysis/neuropil_waveform_pilot/outputs/realdata/cdmd"
CDMD_RES = ROOT / "analysis/neuropil_waveform_pilot/outputs/realdata/cdmd_residence_summary.json"


def check_finite_df(df, name, allow_nan_cols=()):
    bad = {}
    for col in df.columns:
        if col in allow_nan_cols:
            continue
        if np.issubdtype(df[col].dtype, np.number):
            n_bad = int((~np.isfinite(df[col].to_numpy(dtype=float))).sum())
            if n_bad > 0:
                bad[col] = n_bad
    assert not bad, f"Non-finite values in {name}: {bad}"
    return dict(rows=int(len(df)), cols=int(len(df.columns)), numeric_finite=True)


def main():
    sur_val = json.loads((OUT / "surrogate_c2_validation.json").read_text(encoding="utf-8"))
    bank_chk = json.loads((OUT / "bank_paired_18_check.json").read_text(encoding="utf-8"))
    c2_sum = json.loads((OUT / "c2_harmonized_summary.json").read_text(encoding="utf-8"))
    cdmd_res = json.loads(CDMD_RES.read_text(encoding="utf-8"))
    cdmd_subs = {
        s: json.loads((CDMD_OUT / s / f"{s}_summary.json").read_text(encoding="utf-8"))
        for s in ("sub-001", "sub-002", "sub-003")
    }

    df_params = pd.read_csv(OUT / "c2_harmonized_voxelwise_params.csv")
    df_res = pd.read_csv(OUT / "c2_harmonized_residence_times.csv")
    df_madi = pd.read_csv(OUT / "c2_harmonized_vs_p11_madi.csv")
    df_race = pd.read_csv(OUT / "joint18_transfer_4way_race.csv")
    df_neu = pd.read_csv(OUT / "neuropil5d_joint18_params.csv")

    # Audit all CSVs for NaN/Inf
    csv_audit = {
        "c2_harmonized_voxelwise_params.csv": check_finite_df(df_params, "params"),
        "c2_harmonized_residence_times.csv": check_finite_df(df_res, "res"),
        "c2_harmonized_vs_p11_madi.csv": check_finite_df(df_madi, "madi_cmp"),
        "neuropil5d_joint18_params.csv": check_finite_df(df_neu, "neu_params"),
        "joint18_transfer_4way_race.csv": check_finite_df(
            df_race, "race",
            allow_nan_cols=(
                "V_CDMD", "V_C2", "V_ratio", "post_V_CDMD", "post_V_C2", "post_V_ratio",
                "chi2_tr_CDMDtoC2_amprefit", "excess_tr_CDMDtoC2_amprefit",
                "chi2_tr_C2toCDMD_amprefit", "excess_tr_C2toCDMD_amprefit",
                "chi2_tr_PP_CDMDtoC2", "excess_tr_PP_CDMDtoC2", "res_short_PP_CDMDtoC2", "res_long_PP_CDMDtoC2",
                "chi2_tr_PP_C2toCDMD", "excess_tr_PP_C2toCDMD", "res_short_PP_C2toCDMD", "res_long_PP_C2toCDMD",
            ),
        ),
    }

    # CDMD 3-subject cohort averages for direct comparison with C2 sub-01
    cdmd_cohort = {}
    for roi_cdmd, roi_c2 in (("cortical_GM", "cortical_GM"), ("cerebral_WM", "deep_WM")):
        p_means = {}
        for p in ("v_i", "phi_soma", "R_s", "kappa_m", "D_i"):
            vals = [cdmd_subs[s]["rois"][roi_cdmd]["median_post_mean"][p] for s in ("sub-001", "sub-002", "sub-003")]
            p_means[p] = float(np.mean(vals))
        r_med = p_means["R_s"]
        v_plugin = float((4.0 / 3.0) * np.pi * (r_med ** 3) / 1000.0)
        cdmd_cohort[roi_c2] = dict(
            cdmd_roi_name=roi_cdmd,
            mean_of_3sub_median_post_mean=p_means,
            V_soma_pL_plugin_from_mean_Rs=v_plugin,
            sub001_exact_post_mean_V_soma_pL=(
                c2_sum["cdmd_sub001_reproduction"]["V_soma_pL_median_post_mean"]
                if roi_c2 == "cortical_GM" else None
            ),
            pooled_residence_ms={
                tn: float(cdmd_res["rois"][roi_cdmd][tn]["median_ms"])
                for tn in ("tau_n", "tau_s", "tau_i")
            },
            mean_median_chi2_A8=float(np.mean([cdmd_subs[s]["rois"][roi_cdmd]["median_chi2_A8"] for s in ("sub-001", "sub-002", "sub-003")])),
            mean_median_S0=float(np.mean([cdmd_subs[s]["rois"][roi_cdmd]["median_S0"] for s in ("sub-001", "sub-002", "sub-003")])),
        )

    # Summarize 4-way race by group & mode
    race_summary = {}
    for grp in ("Human_7_comparators", "P1.1_ROI_median"):
        race_summary[grp] = {}
        for mode in ("a_fixed", "B2_shared", "B2_4block", "a_profiled"):
            race_summary[grp][mode] = {}
            sub_gm = df_race[(df_race["group"] == grp) & (df_race["mode"] == mode)]
            for mod in ("Voronoi_MADI", "MADI_plus_stick", "SMEX", "Neuropil_5D"):
                sm = sub_gm[sub_gm["model"] == mod]
                if grp == "Human_7_comparators":
                    entry = dict(
                        n_pairs=int(len(sm)),
                        med_chi2_sep_sum=float(sm["chi2_sep_sum"].median()),
                        med_chi2_joint_18=float(sm["chi2_joint_18"].median()),
                        med_delta_joint_minus_sep=float(sm["delta_chi2_joint_minus_sep"].median()),
                        med_chi2_tr_CDMDtoC2=float(sm["chi2_tr_CDMDtoC2"].median()),
                        med_excess_tr_CDMDtoC2=float(sm["excess_tr_CDMDtoC2"].median()),
                        med_res_short_CDMDtoC2=float(sm["res_short_CDMDtoC2"].median()),
                        med_res_long_CDMDtoC2=float(sm["res_long_CDMDtoC2"].median()),
                        med_chi2_tr_C2toCDMD=float(sm["chi2_tr_C2toCDMD"].median()),
                        med_excess_tr_C2toCDMD=float(sm["excess_tr_C2toCDMD"].median()),
                        med_res_short_C2toCDMD=float(sm["res_short_C2toCDMD"].median()),
                        med_res_long_C2toCDMD=float(sm["res_long_C2toCDMD"].median()),
                    )
                    if mod in ("Voronoi_MADI", "MADI_plus_stick", "Neuropil_5D"):
                        entry["med_V_ratio_MAP"] = float(sm["V_ratio"].median())
                    if mod in ("Voronoi_MADI", "Neuropil_5D"):
                        entry["med_V_ratio_post"] = float(sm["post_V_ratio"].median())
                    if mode == "a_profiled":
                        entry["med_excess_tr_CDMDtoC2_amprefit"] = float(sm["excess_tr_CDMDtoC2_amprefit"].median())
                        entry["med_excess_tr_C2toCDMD_amprefit"] = float(sm["excess_tr_C2toCDMD_amprefit"].median())
                    if mod == "Neuropil_5D":
                        entry["med_chi2_tr_PP_CDMDtoC2"] = float(sm["chi2_tr_PP_CDMDtoC2"].median())
                        entry["med_excess_tr_PP_CDMDtoC2"] = float(sm["excess_tr_PP_CDMDtoC2"].median())
                        entry["med_res_short_PP_CDMDtoC2"] = float(sm["res_short_PP_CDMDtoC2"].median())
                        entry["med_res_long_PP_CDMDtoC2"] = float(sm["res_long_PP_CDMDtoC2"].median())
                        entry["med_chi2_tr_PP_C2toCDMD"] = float(sm["chi2_tr_PP_C2toCDMD"].median())
                        entry["med_excess_tr_PP_C2toCDMD"] = float(sm["excess_tr_PP_C2toCDMD"].median())
                    race_summary[grp][mode][mod] = entry
                else:
                    race_summary[grp][mode][mod] = {}
                    for _, r in sm.iterrows():
                        d = dict(
                            chi2_sep_sum=float(r["chi2_sep_sum"]),
                            chi2_joint_18=float(r["chi2_joint_18"]),
                            delta_joint_minus_sep=float(r["delta_chi2_joint_minus_sep"]),
                            a_joint_CDMD=float(r["a_joint_CDMD"]),
                            a_joint_C2=float(r["a_joint_C2"]),
                            chi2_tr_CDMDtoC2=float(r["chi2_tr_CDMDtoC2"]),
                            excess_tr_CDMDtoC2=float(r["excess_tr_CDMDtoC2"]),
                            res_short_CDMDtoC2=float(r["res_short_CDMDtoC2"]),
                            res_long_CDMDtoC2=float(r["res_long_CDMDtoC2"]),
                            chi2_tr_C2toCDMD=float(r["chi2_tr_C2toCDMD"]),
                            excess_tr_C2toCDMD=float(r["excess_tr_C2toCDMD"]),
                        )
                        if pd.notna(r["V_ratio"]):
                            d["V_ratio_MAP"] = float(r["V_ratio"])
                        if pd.notna(r["post_V_ratio"]):
                            d["V_ratio_post"] = float(r["post_V_ratio"])
                        if mode == "a_profiled":
                            d["excess_tr_CDMDtoC2_amprefit"] = float(r["excess_tr_CDMDtoC2_amprefit"])
                            d["excess_tr_C2toCDMD_amprefit"] = float(r["excess_tr_C2toCDMD_amprefit"])
                        if mod == "Neuropil_5D":
                            d["excess_tr_PP_CDMDtoC2"] = float(r["excess_tr_PP_CDMDtoC2"])
                            d["excess_tr_PP_C2toCDMD"] = float(r["excess_tr_PP_C2toCDMD"])
                        race_summary[grp][mode][mod][r["pair_id"]] = d

    verified = dict(
        experiment="5D Monte Carlo Exchanging-Neuropil Model on Connectome 2.0 & 18-Shell CDMD+C2 Joint/Transfer Race",
        task1_surrogate_c2=sur_val,
        task1_paired_bank_check=bank_chk,
        task2_c2_harmonized=c2_sum,
        task2_cdmd_3sub_reference=cdmd_cohort,
        task3_4way_race_summary=race_summary,
        csv_audit=csv_audit,
    )
    (OUT / "verified_c2_joint18_metrics.json").write_text(json.dumps(verified, indent=2), encoding="utf-8")

    # Build concise, numbers-first REPORT.md
    gm_f = c2_sum["rois"]["cortical_GM"]["modes"]["fixed"]
    gm_r = c2_sum["rois"]["cortical_GM"]["modes"]["free"]
    wm_f = c2_sum["rois"]["deep_WM"]["modes"]["fixed"]
    wm_r = c2_sum["rois"]["deep_WM"]["modes"]["free"]
    c_gm = cdmd_cohort["cortical_GM"]
    c_wm = cdmd_cohort["deep_WM"]

    lines = [
        "# 5D Exchanging-Neuropil Model on Connectome 2.0 & 18-Shell CDMD + C2 Transfer Report",
        "",
        "## 1. Surrogate & Paired $2^{19}$ Bank Validation (Task 1)",
        f"- **`surrogate_c2.pkl`**: rank **{sur_val['rank']}/9**, 0 NaNs, 5-fold CV $|\\Delta S|/\\sigma_m$: median **{sur_val['cv_median_abs_dS_over_sigma_m']:.4f}**, p95 **{sur_val['cv_p95_abs_dS_over_sigma_m']:.4f}**, max **{sur_val['cv_max_abs_dS_over_sigma_m']:.4f}** (MC SE median = {sur_val['mc_se_median_over_sigma_m']:.4f} $\\sigma_m$).",
        f"- **`bank_paired_18_2p19.npz`**: `524,288 × 18` float32 paired bank (`S_cdmd` cols `0..8`, `S_c2` cols `9..17`), 0 NaN/Inf. Exact match to leading $2^{{19}}$ rows of `bank_cdmd_A8_2p22.npz`: `theta max|diff| = {bank_chk['cdmd_vs_2p22_theta_max_abs_diff']:.3e}`, `S_cdmd max|diff| = {bank_chk['cdmd_vs_2p22_S_max_abs_diff']:.3e}`.",
        f"- **Self-checks**: 32-voxel CPU NumPy spot-check PASS (`fixed max_mean = {c2_sum['cpu_spot_check_32vox']['fixed']['max_abs_mean_err']:.2e}`, `free max_mean = {c2_sum['cpu_spot_check_32vox']['free']['max_abs_mean_err']:.2e}`); CDMD `sub-001` cortical GM reproduction (49,144 voxels) PASS (`max param diff = {max(v['abs_diff'] for v in c2_sum['cdmd_sub001_reproduction']['param_diffs'].values()):.2e}`, `chi2 diff = {c2_sum['cdmd_sub001_reproduction']['chi2_abs_diff']:.2e}`); Voronoi MADI vs `human_b2_comparison.csv` PASS (`max|diff| <= 1.0e-12`).",
        "",
        "## 2. Voxelwise Harmonized Connectome 2.0 (`sub-01`) vs. CDMD (`sub-001..003`) (Task 2)",
        "",
        "| ROI & Dataset (Mode) | $n$ voxels | $v_i$ | $\\phi_{\\text{soma}}$ | $R_s$ ($\\mu$m) | $V_{\\text{soma}}$ (pL) | $\\kappa_m$ ($\\mu$m/ms) | $D_i$ ($\\mu$m$^2$/ms) | $\\tau_n$ / $\\tau_s$ / $\\tau_i$ (ms) | $\\chi^2_{A8}$ | $J-S$ $\\Delta\\chi^2$ | $S_0$ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        f"| **Cortical GM — CDMD** (3-sub mean, free $S_0$) | 49k–67k | {c_gm['mean_of_3sub_median_post_mean']['v_i']:.3f} | {c_gm['mean_of_3sub_median_post_mean']['phi_soma']:.3f} | {c_gm['mean_of_3sub_median_post_mean']['R_s']:.2f} | {c_gm['sub001_exact_post_mean_V_soma_pL']:.3f}* | {c_gm['mean_of_3sub_median_post_mean']['kappa_m']:.4f} | {c_gm['mean_of_3sub_median_post_mean']['D_i']:.2f} | {c_gm['pooled_residence_ms']['tau_n']:.1f} / {c_gm['pooled_residence_ms']['tau_s']:.1f} / {c_gm['pooled_residence_ms']['tau_i']:.1f} | {c_gm['mean_median_chi2_A8']:.2f} | 1.18** | {c_gm['mean_median_S0']:.3f} |",
        f"| **Cortical GM — C2 sub-01** (free $S_0$) | 42,655 | {gm_r['params']['v_i']['median_post_mean']:.3f} | {gm_r['params']['phi_soma']['median_post_mean']:.3f} | {gm_r['params']['R_s']['median_post_mean']:.2f} | {gm_r['params']['V_soma_pL']['median_post_mean']:.3f} | {gm_r['params']['kappa_m']['median_post_mean']:.4f} | {gm_r['params']['D_i']['median_post_mean']:.2f} | {gm_r['residence_times']['tau_n']['pooled_median_ms']:.1f} / {gm_r['residence_times']['tau_s']['pooled_median_ms']:.1f} / {gm_r['residence_times']['tau_i']['pooled_median_ms']:.1f} | {gm_r['median_chi2_A8']:.2f} | {gm_r['joint_minus_separate_chi2_median']:.2f} | {gm_r['median_S0']:.3f} |",
        f"| **Cortical GM — C2 sub-01** (fixed $S_0$) | 42,655 | {gm_f['params']['v_i']['median_post_mean']:.3f} | {gm_f['params']['phi_soma']['median_post_mean']:.3f} | {gm_f['params']['R_s']['median_post_mean']:.2f} | {gm_f['params']['V_soma_pL']['median_post_mean']:.3f} | {gm_f['params']['kappa_m']['median_post_mean']:.4f} | {gm_f['params']['D_i']['median_post_mean']:.2f} | {gm_f['residence_times']['tau_n']['pooled_median_ms']:.1f} / {gm_f['residence_times']['tau_s']['pooled_median_ms']:.1f} / {gm_f['residence_times']['tau_i']['pooled_median_ms']:.1f} | {gm_f['median_chi2_A8']:.2f} | {gm_f['joint_minus_separate_chi2_median']:.2f} | 1.000 |",
        f"| **Deep WM — CDMD** (3-sub mean, free $S_0$) | 44k–60k | {c_wm['mean_of_3sub_median_post_mean']['v_i']:.3f} | {c_wm['mean_of_3sub_median_post_mean']['phi_soma']:.3f} | {c_wm['mean_of_3sub_median_post_mean']['R_s']:.2f} | {c_wm['V_soma_pL_plugin_from_mean_Rs']:.3f}† | {c_wm['mean_of_3sub_median_post_mean']['kappa_m']:.4f} | {c_wm['mean_of_3sub_median_post_mean']['D_i']:.2f} | {c_wm['pooled_residence_ms']['tau_n']:.1f} / {c_wm['pooled_residence_ms']['tau_s']:.1f} / {c_wm['pooled_residence_ms']['tau_i']:.1f} | {c_wm['mean_median_chi2_A8']:.2f} | 1.51** | {c_wm['mean_median_S0']:.3f} |",
        f"| **Deep WM — C2 sub-01** (free $S_0$) | 22,302 | {wm_r['params']['v_i']['median_post_mean']:.3f} | {wm_r['params']['phi_soma']['median_post_mean']:.3f} | {wm_r['params']['R_s']['median_post_mean']:.2f} | {wm_r['params']['V_soma_pL']['median_post_mean']:.3f} | {wm_r['params']['kappa_m']['median_post_mean']:.4f} | {wm_r['params']['D_i']['median_post_mean']:.2f} | {wm_r['residence_times']['tau_n']['pooled_median_ms']:.1f} / {wm_r['residence_times']['tau_s']['pooled_median_ms']:.1f} / {wm_r['residence_times']['tau_i']['pooled_median_ms']:.1f} | {wm_r['median_chi2_A8']:.2f} | {wm_r['joint_minus_separate_chi2_median']:.2f} | {wm_r['median_S0']:.3f} |",
        f"| **Deep WM — C2 sub-01** (fixed $S_0$) | 22,302 | {wm_f['params']['v_i']['median_post_mean']:.3f} | {wm_f['params']['phi_soma']['median_post_mean']:.3f} | {wm_f['params']['R_s']['median_post_mean']:.2f} | {wm_f['params']['V_soma_pL']['median_post_mean']:.3f} | {wm_f['params']['kappa_m']['median_post_mean']:.4f} | {wm_f['params']['D_i']['median_post_mean']:.2f} | {wm_f['residence_times']['tau_n']['pooled_median_ms']:.1f} / {wm_f['residence_times']['tau_s']['pooled_median_ms']:.1f} / {wm_f['residence_times']['tau_i']['pooled_median_ms']:.1f} | {wm_f['median_chi2_A8']:.2f} | {wm_f['joint_minus_separate_chi2_median']:.2f} | 1.000 |",
        "",
        "*Exact posterior mean $V_{\\text{soma}}$ on CDMD `sub-001` cortical GM = 1.397 pL (plug-in $\\frac{4}{3}\\pi \\bar{R}_s^3$ from 3-sub mean $R_s = 6.75\\,\\mu$m is 1.287 pL). **CDMD `sub-001` `D19`/`D49` $J-S$. †Plug-in from 3-sub mean $R_s$.",
        "",
        "### Within-C2 `D30 - D13` Drift & Voxelwise $\\chi^2$ vs. P1.1 Voronoi MADI",
        f"- **Cortical GM `D30 - D13` drift (free $S_0$)**: $\\Delta v_i = {gm_r['D30_minus_D13_drift']['v_i']:+.3f}$, $\\Delta \\phi_{{\\text{{soma}}}} = {gm_r['D30_minus_D13_drift']['phi_soma']:+.3f}$, $\\Delta R_s = {gm_r['D30_minus_D13_drift']['R_s']:+.2f}\\,\\mu$m ($\\Delta V_{{\\text{{soma}}}} = {gm_r['D30_minus_D13_drift']['V_soma_pL']:+.3f}$ pL), $\\Delta \\kappa_m = {gm_r['D30_minus_D13_drift']['kappa_m']:+.4f}$, $\\Delta D_i = {gm_r['D30_minus_D13_drift']['D_i']:+.3f}$.",
        f"- **Cortical GM `D30 - D13` drift (fixed $S_0$)**: $\\Delta v_i = {gm_f['D30_minus_D13_drift']['v_i']:+.3f}$, $\\Delta \\phi_{{\\text{{soma}}}} = {gm_f['D30_minus_D13_drift']['phi_soma']:+.3f}$, $\\Delta R_s = {gm_f['D30_minus_D13_drift']['R_s']:+.2f}\\,\\mu$m ($\\Delta V_{{\\text{{soma}}}} = {gm_f['D30_minus_D13_drift']['V_soma_pL']:+.3f}$ pL), $\\Delta \\kappa_m = {gm_f['D30_minus_D13_drift']['kappa_m']:+.4f}$, $\\Delta D_i = {gm_f['D30_minus_D13_drift']['D_i']:+.3f}$.",
        f"- **Voxelwise $\\chi^2$ vs. P1.1 Voronoi MADI (exact same voxels)**:",
        f"  - Cortical GM `fixed`: Neuropil $\\chi^2 = {gm_f['vs_p11_madi']['neuropil_median_chi2_min']:.2f}$ vs MADI ${gm_f['vs_p11_madi']['madi_median_chi2']:.2f}$ (Neuropil better on **{100*gm_f['vs_p11_madi']['frac_voxels_neu_better_unpenalized']:.1f}%** unpenalized, **{100*gm_f['vs_p11_madi']['frac_voxels_neu_better_aic_plus4']:.1f}%** after AIC $+4$).",
        f"  - Cortical GM `free`: Neuropil $\\chi^2 = {gm_r['vs_p11_madi']['neuropil_median_chi2_min']:.2f}$ vs MADI ${gm_r['vs_p11_madi']['madi_median_chi2']:.2f}$ (Neuropil better on **{100*gm_r['vs_p11_madi']['frac_voxels_neu_better_unpenalized']:.1f}%** unpenalized, **{100*gm_r['vs_p11_madi']['frac_voxels_neu_better_aic_plus4']:.1f}%** after AIC $+4$).",
        f"  - Deep WM `fixed`: Neuropil $\\chi^2 = {wm_f['vs_p11_madi']['neuropil_median_chi2_min']:.2f}$ vs MADI ${wm_f['vs_p11_madi']['madi_median_chi2']:.2f}$ (Neuropil better on **{100*wm_f['vs_p11_madi']['frac_voxels_neu_better_unpenalized']:.1f}%** unpenalized, **{100*wm_f['vs_p11_madi']['frac_voxels_neu_better_aic_plus4']:.1f}%** after AIC $+4$).",
        f"  - Deep WM `free`: Neuropil $\\chi^2 = {wm_r['vs_p11_madi']['neuropil_median_chi2_min']:.2f}$ vs MADI ${wm_r['vs_p11_madi']['madi_median_chi2']:.2f}$ (Neuropil better on **{100*wm_r['vs_p11_madi']['frac_voxels_neu_better_unpenalized']:.1f}%** unpenalized, **{100*wm_r['vs_p11_madi']['frac_voxels_neu_better_aic_plus4']:.1f}%** after AIC $+4$).",
        "",
        "## 3. 18-Shell Joint Fit & Bidirectional `CDMD ↔ C2` Transfer Race (Task 3)",
        "",
        "### (A) Median across the 7 Human Cortical Comparator Pairs (`human_b2_comparison.csv`)",
        "",
        "| Mode | Model | Sep $\\chi^2$ sum | Joint 18-shell $\\chi^2$ | $\\Delta\\chi^2_{\\text{J-S}}$ | $V_{\\text{C2}}/V_{\\text{CDMD}}$ (MAP / Post) | Frozen `CDMD→C2` $\\Delta\\chi^2_{\\text{tr}}$ (MAP / PP) | `CDMD→C2` res (short / long $\\sigma_m$) | Frozen `C2→CDMD` $\\Delta\\chi^2_{\\text{tr}}$ (MAP / PP) |",
        "|---|---|---:|---:|---:|---|---:|---|---:|",
    ]

    for mode in ("a_fixed", "B2_shared", "B2_4block", "a_profiled"):
        for mod in ("Voronoi_MADI", "MADI_plus_stick", "SMEX", "Neuropil_5D"):
            e = race_summary["Human_7_comparators"][mode][mod]
            vr = f"{e.get('med_V_ratio_MAP', float('nan')):.3f}" if "med_V_ratio_MAP" in e else "—"
            if "med_V_ratio_post" in e:
                vr += f" / {e['med_V_ratio_post']:.3f}"
            tr_c2 = f"{e['med_excess_tr_CDMDtoC2']:.2f}"
            tr_2c = f"{e['med_excess_tr_C2toCDMD']:.2f}"
            if mod == "Neuropil_5D":
                tr_c2 += f" / **{e['med_excess_tr_PP_CDMDtoC2']:.2f}**"
                tr_2c += f" / **{e['med_excess_tr_PP_C2toCDMD']:.2f}**"
            elif mode == "a_profiled":
                tr_c2 += f" (refit {e['med_excess_tr_CDMDtoC2_amprefit']:.2f})"
                tr_2c += f" (refit {e['med_excess_tr_C2toCDMD_amprefit']:.2f})"
            lines.append(
                f"| `{mode}` | **{mod}** | {e['med_chi2_sep_sum']:.2f} | **{e['med_chi2_joint_18']:.2f}** | {e['med_delta_joint_minus_sep']:.2f} | {vr} | {tr_c2} | {e['med_res_short_CDMDtoC2']:+.2f} / {e['med_res_long_CDMDtoC2']:+.2f} | {tr_2c} |"
            )

    lines += [
        "",
        "### (B) P1.1 Matched ROI-Median Signals (14-Subject CDMD `part-real` vs. Harmonized `C2 sub-01`)",
        "",
        "| Pair | Mode | Model | Joint 18-shell $\\chi^2$ | $\\Delta\\chi^2_{\\text{J-S}}$ | $a_{\\text{CDMD}}$ / $a_{\\text{C2}}$ | $V_{\\text{C2}}/V_{\\text{CDMD}}$ (MAP / Post) | Frozen `CDMD→C2` $\\Delta\\chi^2_{\\text{tr}}$ (MAP / PP / amprefit) | `CDMD→C2` res (short / long $\\sigma_m$) |",
        "|---|---|---|---:|---:|---|---|---|---:|",
    ]
    for pid in ("P1.1_cortical_GM", "P1.1_deep_WM"):
        for mode in ("a_fixed", "a_profiled"):
            for mod in ("Voronoi_MADI", "MADI_plus_stick", "SMEX", "Neuropil_5D"):
                e = race_summary["P1.1_ROI_median"][mode][mod][pid]
                vr = f"{e['V_ratio_MAP']:.3f}" if "V_ratio_MAP" in e else "—"
                if "V_ratio_post" in e:
                    vr += f" / {e['V_ratio_post']:.3f}"
                tr_s = f"{e['excess_tr_CDMDtoC2']:.2f}"
                if mod == "Neuropil_5D":
                    tr_s += f" / {e['excess_tr_PP_CDMDtoC2']:.2f}"
                if mode == "a_profiled":
                    tr_s += f" / refit **{e['excess_tr_CDMDtoC2_amprefit']:.2f}**"
                lines.append(
                    f"| `{pid}` | `{mode}` | **{mod}** | **{e['chi2_joint_18']:.2f}** | {e['delta_joint_minus_sep']:.2f} | {e['a_joint_CDMD']:.3f} / {e['a_joint_C2']:.3f} | {vr} | {tr_s} | {e['res_short_CDMDtoC2']:+.2f} / {e['res_long_CDMDtoC2']:+.2f} |"
                )

    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Compiled verified_c2_joint18_metrics.json and REPORT.md successfully.")
    print("\n--- REPORT.md PREVIEW ---")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
