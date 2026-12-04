import json
import os
import numpy as np
import pandas as pd

BASE = "analysis/priority1_audits"
P11 = os.path.join(BASE, "p1_1_discrepancy_and_transfer")
OUT = os.path.join(BASE, "verification", "results_p1_1.json")

with open(os.path.join(P11, "metrics.json"), "r", encoding="utf-8") as f:
    m = json.load(f)

# Final CSVs per P1.1 README
FINAL_CSVS = [
    "subject_tiers_canonical.csv",
    "subject_tiers_rhoV2x.csv",
    "subject_tier_summary.csv",
    "thermal_proxy_by_subject_region.csv",
    "c2_full_fit_summary.csv",
    "c2_full_block_bootstrap.csv",
    "c2_full_transfer_residuals.csv",
    "c2_full_transfer_block_bootstrap.csv",
]

SUPERSEDED_NAMES = [
    "tiers_canonical.csv",
    "tiers_rhoV2x.csv",
    "tiers_sub002_canonical.csv",
    "tiers_sub002_rhoV2x.csv",
    "canonical_sampled_map.csv",
    "canonical_loso_residual_diagnostic.csv",
    "c2_sampled_fit_summary.csv",
    "c2_sampled_transfer.csv",
    "c2_profiled_transfer.csv",
]

# Check if metrics.json references any superseded file (exact string token match)
metrics_str = json.dumps(m)
superseded_refs = [s for s in SUPERSEDED_NAMES if f'"{s}"' in metrics_str or f"/{s}" in metrics_str or f"\\{s}" in metrics_str]

# Load final CSVs
st_can = pd.read_csv(os.path.join(P11, "subject_tiers_canonical.csv"))
st_r2x = pd.read_csv(os.path.join(P11, "subject_tiers_rhoV2x.csv"))
st_sum = pd.read_csv(os.path.join(P11, "subject_tier_summary.csv"))
therm = pd.read_csv(os.path.join(P11, "thermal_proxy_by_subject_region.csv"))
c2_fit = pd.read_csv(os.path.join(P11, "c2_full_fit_summary.csv"))
c2_bb = pd.read_csv(os.path.join(P11, "c2_full_block_bootstrap.csv"))
c2_tr = pd.read_csv(os.path.join(P11, "c2_full_transfer_residuals.csv"))
c2_tr_bb = pd.read_csv(os.path.join(P11, "c2_full_transfer_block_bootstrap.csv"))

# Recompute thermal_proxy_median_sigma from subject_noise_covariances.npz and thermal_proxy_by_subject_region.csv
cov_npz = np.load(os.path.join(P11, "subject_noise_covariances.npz"))
cov_arr = cov_npz[list(cov_npz.keys())[0]]
# Diagonal SDs across (14, 6, 9, 9)
diag_sds = np.sqrt(np.diagonal(cov_arr, axis1=2, axis2=3))
recomp_therm_median = float(np.median(diag_sds))

# Also check thermal_proxy_by_subject_region.csv shell SD columns
shell_cols = [c for c in therm.columns if c.startswith("shell_") or "sd" in c.lower() or "sigma" in c.lower()]
shell_vals = therm[[c for c in therm.columns if c not in ("subject", "region", "region_id", "n_vox", "b0_rel_sd_median")]].select_dtypes(include=[np.number]).to_numpy()

# Recompute cortical_GM canonical T0/T1/T2 medians & width ratios from subject_tiers_canonical.csv
gm_can_t0 = st_can[(st_can["region"] == "cortical_GM") & (st_can["tier"] == "T0")].sort_values("subject")
gm_can_t1 = st_can[(st_can["region"] == "cortical_GM") & (st_can["tier"] == "T1")].sort_values("subject")
gm_can_t2 = st_can[(st_can["region"] == "cortical_GM") & (st_can["tier"] == "T2")].sort_values("subject")

sum_gm_t0 = st_sum[(st_sum["library"] == "canonical") & (st_sum["region"] == "cortical_GM") & (st_sum["tier"] == "T0")].iloc[0]
sum_gm_t2 = st_sum[(st_sum["library"] == "canonical") & (st_sum["region"] == "cortical_GM") & (st_sum["tier"] == "T2")].iloc[0]

recomp_gm_t0_kio = float(gm_can_t0["kio_mean_median_s-1"].median())
recomp_gm_t2_kio_ratio = float((gm_can_t2["kio_90width_median"].to_numpy() / gm_can_t0["kio_90width_median"].to_numpy()).mean() if False else np.median(gm_can_t2["kio_90width_median"].to_numpy() / gm_can_t0["kio_90width_median"].to_numpy()))

# Recompute C2 full fit medians directly from saved NPZ files
c2_gm_fixed = np.load(os.path.join(P11, "c2_cortical_GM_fixed_full.npz"))
c2_gm_free = np.load(os.path.join(P11, "c2_cortical_GM_free_full.npz"))
c2_wm_fixed = np.load(os.path.join(P11, "c2_deep_WM_fixed_full.npz"))
c2_wm_free = np.load(os.path.join(P11, "c2_deep_WM_free_full.npz"))

# Inspect keys of c2_gm_fixed
gm_fixed_keys = list(c2_gm_fixed.keys())

# Summary column order from summarize_c2_fits.py
SUMMARY_COLS = ['map_kio','map_rho','map_V','map_vi','bayes_kio','bayes_rho','bayes_V','bayes_vi','map_amp','map_chi2']
COL_IDX = {c: i for i, c in enumerate(SUMMARY_COLS)}

def get_npz_median(npz, col_name):
    return float(np.median(npz["summary"][:, COL_IDX[col_name]]))

# Check c2_full_fit_summary.csv vs NPZ
row_gm_fixed_bV = c2_fit[(c2_fit["region"] == "cortical_GM") & (c2_fit["mode"] == "fixed") & (c2_fit["parameter"] == "bayes_V")].iloc[0]
row_gm_free_bkio = c2_fit[(c2_fit["region"] == "cortical_GM") & (c2_fit["mode"] == "free") & (c2_fit["parameter"] == "bayes_kio")].iloc[0]
row_wm_fixed_bV = c2_fit[(c2_fit["region"] == "deep_WM") & (c2_fit["mode"] == "fixed") & (c2_fit["parameter"] == "bayes_V")].iloc[0]
row_gm_free_amp = c2_fit[(c2_fit["region"] == "cortical_GM") & (c2_fit["mode"] == "free") & (c2_fit["parameter"] == "map_amp")].iloc[0]

# Check block bootstrap CSV matches fit summary CSV
bb_merge = pd.merge(
    c2_fit[["region", "mode", "parameter", "median", "block_bootstrap_lo", "block_bootstrap_hi"]],
    c2_bb[["region", "mode", "parameter", "median", "block_bootstrap_lo", "block_bootstrap_hi"]],
    on=["region", "mode", "parameter"],
    suffixes=("_fit", "_bb"),
)
bb_max_diff = float(np.max(np.abs(bb_merge["block_bootstrap_lo_fit"] - bb_merge["block_bootstrap_lo_bb"])))

recomp_gm_fixed_bV = get_npz_median(c2_gm_fixed, "bayes_V")
recomp_gm_free_bkio = get_npz_median(c2_gm_free, "bayes_kio")
recomp_wm_fixed_bV = get_npz_median(c2_wm_fixed, "bayes_V")
recomp_gm_free_lb = float(np.mean(np.isclose(c2_gm_free["summary"][:, COL_IDX["map_amp"]], 0.5)))

consistency_checks = [
    {
        "quantity": "thermal_proxy_median_sigma (NPZ diagonal SDs vs metrics.json & README 0.00721)",
        "readme_value": m["thermal_proxy_median_sigma"],
        "recomputed_value": recomp_therm_median,
        "match": abs(recomp_therm_median - m["thermal_proxy_median_sigma"]) < 1e-12,
    },
    {
        "quantity": "CDMD canonical cortical_GM T0 median k_io (s^-1)",
        "readme_value": float(sum_gm_t0["median_kio_mean_s-1"]),
        "recomputed_value": recomp_gm_t0_kio,
        "match": abs(recomp_gm_t0_kio - float(sum_gm_t0["median_kio_mean_s-1"])) < 1e-12,
    },
    {
        "quantity": "CDMD canonical cortical_GM T2 k_io 90%-width ratio vs T0",
        "readme_value": float(sum_gm_t2["kio_width_ratio_vs_T0"]),
        "recomputed_value": recomp_gm_t2_kio_ratio,
        "match": abs(recomp_gm_t2_kio_ratio - float(sum_gm_t2["kio_width_ratio_vs_T0"])) < 1e-12,
    },
    {
        "quantity": "C2 cortical_GM fixed bayes_V median (pL) from NPZ vs c2_full_fit_summary.csv",
        "readme_value": float(row_gm_fixed_bV["median"]),
        "recomputed_value": recomp_gm_fixed_bV,
        "match": abs(recomp_gm_fixed_bV - float(row_gm_fixed_bV["median"])) < 1e-12,
    },
    {
        "quantity": "C2 cortical_GM free bayes_kio median (s^-1) from NPZ vs c2_full_fit_summary.csv",
        "readme_value": float(row_gm_free_bkio["median"]),
        "recomputed_value": recomp_gm_free_bkio,
        "match": abs(recomp_gm_free_bkio - float(row_gm_free_bkio["median"])) < 1e-12,
    },
    {
        "quantity": "C2 deep_WM fixed bayes_V median (pL) from NPZ vs c2_full_fit_summary.csv",
        "readme_value": float(row_wm_fixed_bV["median"]),
        "recomputed_value": recomp_wm_fixed_bV,
        "match": abs(recomp_wm_fixed_bV - float(row_wm_fixed_bV["median"])) < 1e-12,
    },
    {
        "quantity": "C2 cortical_GM free map_amp lower-bound fraction (amp==0.5)",
        "readme_value": float(row_gm_free_amp["amp_lower_bound_fraction"]),
        "recomputed_value": recomp_gm_free_lb,
        "match": abs(recomp_gm_free_lb - float(row_gm_free_amp["amp_lower_bound_fraction"])) < 1e-12,
    },
    {
        "quantity": "c2_full_fit_summary.csv vs c2_full_block_bootstrap.csv max CI diff",
        "readme_value": 0.0,
        "recomputed_value": bb_max_diff,
        "match": bb_max_diff < 1e-12,
    },
]

# Unit sanity checks
unit_checks = {
    "sigma_m_exact": m["c2_reproduction"]["sigma_m"] == 0.010934,
    "thermal_proxy_median_sigma_plausible_0.004_0.01": 0.004 <= recomp_therm_median <= 0.01,
    "thermal_proxy_median_sigma": recomp_therm_median,
    "thermal_cov_shape_14_6_9_9": list(cov_arr.shape) == [14, 6, 9, 9],
    "c2_delta_ms_in_13_30": set(c2_tr["delta_ms"].unique().tolist()) == {13.0, 30.0},
    "c2_b_s_mm2_range": [float(c2_tr["b_s_mm2"].min()), float(c2_tr["b_s_mm2"].max())],
    "c2_fit_fractions_in_0_1": bool(
        (c2_fit["amp_lower_bound_fraction"].between(0, 1).all())
        and (c2_fit["amp_upper_bound_fraction"].between(0, 1).all())
        and (c2_fit[c2_fit["parameter"].str.endswith("_vi")]["median"].between(0, 1).all())
    ),
    "c2_chi2_positive": bool((c2_fit[c2_fit["parameter"] == "map_chi2"]["median"] > 0).all()),
    "cdmd_kio_range_s-1": [float(st_sum["median_kio_mean_s-1"].min()), float(st_sum["median_kio_mean_s-1"].max())],
    "cdmd_V_range_pL": [float(st_sum["median_V_mean_pL"].min()), float(st_sum["median_V_mean_pL"].max())],
    "superseded_refs_in_metrics_json": superseded_refs,
    "npz_keys_sample": gm_fixed_keys,
}

out = {
    "consistency_checks": consistency_checks,
    "unit_checks": unit_checks,
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print("P1.1 CHECKS:")
for c in consistency_checks:
    print(f"  [{c['match']}] {c['quantity']}: readme={c['readme_value']} recomp={c['recomputed_value']}")
print("P1.1 UNIT CHECKS:", json.dumps(unit_checks, indent=2))
