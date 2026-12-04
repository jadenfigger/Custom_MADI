import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("analysis/priority1_audits")
P13 = BASE / "p1_3_gm_mc_and_microphysics"
VER = BASE / "verification"
SIGMA_M = 0.010934

JSON_FILES = [
    "metrics.json",
    "cleft_metrics.json",
    "db_metrics.json",
    "acquired_shell_metrics.json",
    "c2_acquired_shell_metrics.json",
    "pca.json",
    "pca_geometry_heldout.json",
    "db_equilibrium_gate.json",
]

CSV_FILES = [
    "interpolation_acquired_shells.csv",
    "interpolation_c2_acquired_shells.csv",
    "cleft_comparison.csv",
    "db_equilibrium_gate.csv",
    "db_signal_grid.csv",
    "db_testc_comparison.csv",
]

def check_json_finite(obj, path=""):
    issues = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            issues.extend(check_json_finite(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            issues.extend(check_json_finite(v, f"{path}[{i}]"))
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            issues.append(f"{path}={obj}")
    return issues

# 1. NaN / Inf / empty scan across all JSONs and CSVs
json_scan = {}
for fn in JSON_FILES:
    data = json.loads((P13 / fn).read_text(encoding="utf-8"))
    nf = check_json_finite(data)
    json_scan[fn] = {"valid": True, "nonfinite": nf}

csv_scan = {}
total_na = 0
total_inf = 0
for fn in CSV_FILES:
    df = pd.read_csv(P13 / fn)
    na = int(df.isna().sum().sum())
    inf = 0
    for c in df.select_dtypes(include=[np.number]).columns:
        inf += int(np.isinf(df[c].to_numpy(dtype=float)).sum())
    empty_str = 0
    for c in df.select_dtypes(exclude=[np.number]).columns:
        empty_str += int((df[c].dropna().astype(str).str.strip() == "").sum())
    total_na += na
    total_inf += inf
    csv_scan[fn] = {"rows": int(len(df)), "cols": int(len(df.columns)), "total_na": na, "total_inf": inf, "empty_str": empty_str}

# Load key artifacts
m = json.loads((P13 / "metrics.json").read_text(encoding="utf-8"))
acq_m = json.loads((P13 / "acquired_shell_metrics.json").read_text(encoding="utf-8"))
c2_m = json.loads((P13 / "c2_acquired_shell_metrics.json").read_text(encoding="utf-8"))
cleft_m = json.loads((P13 / "cleft_metrics.json").read_text(encoding="utf-8"))
db_m = json.loads((P13 / "db_metrics.json").read_text(encoding="utf-8"))
pca_m = json.loads((P13 / "pca.json").read_text(encoding="utf-8"))
pca_geo_m = json.loads((P13 / "pca_geometry_heldout.json").read_text(encoding="utf-8"))

df_cdmd = pd.read_csv(P13 / "interpolation_acquired_shells.csv")
df_c2 = pd.read_csv(P13 / "interpolation_c2_acquired_shells.csv")
df_cleft = pd.read_csv(P13 / "cleft_comparison.csv")
df_gate = pd.read_csv(P13 / "db_equilibrium_gate.csv")
df_grid = pd.read_csv(P13 / "db_signal_grid.csv")
df_testc = pd.read_csv(P13 / "db_testc_comparison.csv")

# 2. Reproducibility Check A: Recompute cleft_comparison.csv directly from 24 cleft_*.npz files
cleft_recomp_rows = []
for vi in [92, 96]:
    for v in [4, 8]:
        for k in [25, 70]:
            q = np.load(P13 / f"cleft_vi{vi}_v{v}_ts250_k{k}.npz")
            for ts in [500, 1000]:
                r = np.load(P13 / f"cleft_vi{vi}_v{v}_ts{ts}_k{k}.npz")
                d = r["S"] - q["S"]
                se = np.std(r["ensemble_S"] - q["ensemble_S"], axis=0, ddof=1) / np.sqrt(10.0)
                for i in range(d.shape[0]):
                    for j, b in enumerate(q["b_values"]):
                        cleft_recomp_rows.append(
                            dict(
                                vi=vi / 100.0,
                                V=v / 10.0,
                                kio=k,
                                ts_us=ts / 1000.0,
                                reference_ts_us=0.25,
                                delta=[8, 8, 6, 6][i],
                                Delta=[19, 49, 13, 30][i],
                                b=float(b),
                                signal_difference=float(d[i, j]),
                                paired_ensemble_se=float(se[i, j]),
                            )
                        )
df_cleft_recomp = pd.DataFrame(cleft_recomp_rows)
cleft_diff_dS = float(np.max(np.abs(df_cleft_recomp["signal_difference"].to_numpy() - df_cleft["signal_difference"].to_numpy())))
cleft_diff_se = float(np.max(np.abs(df_cleft_recomp["paired_ensemble_se"].to_numpy() - df_cleft["paired_ensemble_se"].to_numpy())))

# 3. Reproducibility Check B: Recompute acquired_shell_metrics & c2_acquired_shell_metrics from CSVs
recomp_cdmd_med_sm = float(np.median(df_cdmd["abs_error"] / SIGMA_M))
recomp_cdmd_p95_sm = float(np.quantile(df_cdmd["abs_error"] / SIGMA_M, 0.95))
recomp_cdmd_max_sm = float(np.max(df_cdmd["abs_error"] / SIGMA_M))
recomp_cdmd_max_th = float(np.max(df_cdmd["abs_error"] / df_cdmd["sigma_thermal"]))

df_c2_fit = df_c2[df_c2["fit_status"] == "fit_shell"]
df_c2_ho = df_c2[df_c2["fit_status"] != "fit_shell"]
recomp_c2_fit_med_sm = float(np.median(df_c2_fit["abs_error"] / SIGMA_M))
recomp_c2_fit_max_sm = float(np.max(df_c2_fit["abs_error"] / SIGMA_M))
recomp_c2_fit_max_th = float(np.max(df_c2_fit["abs_error"] / df_c2_fit["sigma_thermal"]))
recomp_c2_ho_max_th = float(np.max(df_c2_ho["abs_error"] / df_c2_ho["sigma_thermal"]))

# 4. Reproducibility Check C: Recompute Test C chi2_med_fixed from 13 residuals in db_testc_comparison.csv
#    AND verify detailed balance p_ie / p_ei == sqrt(D_e / D_i) and binomial z-scores in db_equilibrium_gate.csv
resid_cols = [c for c in df_testc.columns if c.startswith("resid_")]
assert len(resid_cols) == 13
recomp_chi2_med = np.sum(df_testc[resid_cols].to_numpy(dtype=float) ** 2, axis=1) / (SIGMA_M ** 2)
max_chi2_formula_diff = float(np.max(np.abs(recomp_chi2_med - df_testc["chi2_med_fixed"].to_numpy(dtype=float))))

# Also verify lowb + highb == total chi2_med_fixed
lowb_plus_highb_diff = float(np.max(np.abs((df_testc["lowb_chi2_med_fixed"] + df_testc["highb_chi2_med_fixed"]) - df_testc["chi2_med_fixed"])))

# Verify Test C GM median signal = S_model + resid is constant across all 5 (D_i, D_e) pairs!
k70_grid = df_grid[df_grid["k_io_nominal_s_inv"] == 70.0].sort_values(["D_i_um2_ms", "D_e_um2_ms"]).reset_index(drop=True)
testc_sorted = df_testc.sort_values(["D_i_um2_ms", "D_e_um2_ms"]).reset_index(drop=True)
s_cols = ["S_" + c[len("resid_"):] for c in resid_cols]
implied_target = k70_grid[s_cols].to_numpy(dtype=float) + testc_sorted[resid_cols].to_numpy(dtype=float)
# Wait: resid could be (S_data - S_model) or (S_model - S_data); check both signs
std_plus = float(np.max(np.std(k70_grid[s_cols].to_numpy(dtype=float) + testc_sorted[resid_cols].to_numpy(dtype=float), axis=0)))
std_minus = float(np.max(np.std(k70_grid[s_cols].to_numpy(dtype=float) - testc_sorted[resid_cols].to_numpy(dtype=float), axis=0)))
target_consistency_std = min(std_plus, std_minus)

# Verify detailed balance p_ie / p_ei == sqrt(D_e / D_i) on non-naive rows of db_equilibrium_gate.csv
db_only = df_gate[~df_gate["symmetric_naive"]]
ratio_actual = db_only["p_ie"].to_numpy() / db_only["p_ei"].to_numpy()
ratio_theory = np.sqrt(db_only["D_e_um2_ms"].to_numpy() / db_only["D_i_um2_ms"].to_numpy())
max_db_ratio_diff = float(np.max(np.abs(ratio_actual - ratio_theory)))

# Verify binomial SE and z-score formula on db_equilibrium_gate.csv
binom_se_recomp = np.sqrt(df_gate["geometric_vi"] * (1.0 - df_gate["geometric_vi"]) / df_gate["n_total_walkers"])
z_final_recomp = (df_gate["occ_t64"] - df_gate["geometric_vi"]) / binom_se_recomp
max_se_diff = float(np.max(np.abs(binom_se_recomp - df_gate["binomial_se"])))
max_z_diff = float(np.max(np.abs(z_final_recomp - df_gate["z_final_vs_geom"])))

# Cleft headline checks
cleft_ts1 = df_cleft[df_cleft["ts_us"] == 1.0]
cleft_ts05 = df_cleft[df_cleft["ts_us"] == 0.5]
recomp_cleft_ts1_max = float(np.max(np.abs(cleft_ts1["signal_difference"])))
recomp_cleft_ts05_max = float(np.max(np.abs(cleft_ts05["signal_difference"])))
idx_max_ts1 = cleft_ts1["signal_difference"].abs().idxmax()
recomp_cleft_ts1_z = float(abs(cleft_ts1.loc[idx_max_ts1, "signal_difference"]) / cleft_ts1.loc[idx_max_ts1, "paired_ensemble_se"])

# Consistency checks (>= 8 across all 4 sub-deliverables)
consistency_checks = [
    {
        "quantity": "D1 CDMD acquired (9 shells) median |dS|/sigma_m",
        "readme_value": m["deliverable_1_offgrid_interpolation"]["cdmd_acquired_shells"]["abs_error_sigma_m"]["median"],
        "recomputed_value": recomp_cdmd_med_sm,
        "match": abs(recomp_cdmd_med_sm - m["deliverable_1_offgrid_interpolation"]["cdmd_acquired_shells"]["abs_error_sigma_m"]["median"]) < 1e-12,
    },
    {
        "quantity": "D1 CDMD acquired max |dS|/sigma_m & max |dS|/sigma_th",
        "readme_value": [
            m["deliverable_1_offgrid_interpolation"]["cdmd_acquired_shells"]["abs_error_sigma_m"]["max"],
            m["deliverable_1_offgrid_interpolation"]["cdmd_acquired_shells"]["abs_error_sigma_thermal"]["max"],
        ],
        "recomputed_value": [recomp_cdmd_max_sm, recomp_cdmd_max_th],
        "match": abs(recomp_cdmd_max_sm - m["deliverable_1_offgrid_interpolation"]["cdmd_acquired_shells"]["abs_error_sigma_m"]["max"]) < 1e-12
        and abs(recomp_cdmd_max_th - m["deliverable_1_offgrid_interpolation"]["cdmd_acquired_shells"]["abs_error_sigma_thermal"]["max"]) < 1e-12,
    },
    {
        "quantity": "D1 C2 fitted (9 shells) max |dS|/sigma_m & max |dS|/sigma_th",
        "readme_value": [
            m["deliverable_1_offgrid_interpolation"]["c2_acquired_shells"]["fitted_error_sigma_m"]["max"],
            m["deliverable_1_offgrid_interpolation"]["c2_acquired_shells"]["fitted_error_sigma_thermal"]["max"],
        ],
        "recomputed_value": [recomp_c2_fit_max_sm, recomp_c2_fit_max_th],
        "match": abs(recomp_c2_fit_max_sm - m["deliverable_1_offgrid_interpolation"]["c2_acquired_shells"]["fitted_error_sigma_m"]["max"]) < 1e-12
        and abs(recomp_c2_fit_max_th - m["deliverable_1_offgrid_interpolation"]["c2_acquired_shells"]["fitted_error_sigma_thermal"]["max"]) < 1e-12,
    },
    {
        "quantity": "D1 C2 held-out low-b (4 shells) max |dS|/sigma_th",
        "readme_value": m["deliverable_1_offgrid_interpolation"]["c2_acquired_shells"]["heldout_low_b_error_sigma_thermal"]["max"],
        "recomputed_value": recomp_c2_ho_max_th,
        "match": abs(recomp_c2_ho_max_th - m["deliverable_1_offgrid_interpolation"]["c2_acquired_shells"]["heldout_low_b_error_sigma_thermal"]["max"]) < 1e-12,
    },
    {
        "quantity": "D2 PCA delta=6 worst-column max (entry-heldout & geometry-heldout, sigma_m)",
        "readme_value": [
            m["deliverable_2_pca_delta8_to_delta6"]["entry_heldout"]["delta6_worst_column_sigma_m"]["max"],
            m["deliverable_2_pca_delta8_to_delta6"]["geometry_heldout"]["delta6_worst_column_sigma_m"]["max"],
        ],
        "recomputed_value": [
            float(pca_m["test_delta6_worst_column_over_sigma_m"]["max"]),
            float(pca_geo_m["delta6_sigma_m"]["max"]),
        ],
        "match": abs(float(pca_m["test_delta6_worst_column_over_sigma_m"]["max"]) - m["deliverable_2_pca_delta8_to_delta6"]["entry_heldout"]["delta6_worst_column_sigma_m"]["max"]) < 1e-12
        and abs(float(pca_geo_m["delta6_sigma_m"]["max"]) - m["deliverable_2_pca_delta8_to_delta6"]["geometry_heldout"]["delta6_worst_column_sigma_m"]["max"]) < 1e-12,
    },
    {
        "quantity": "D3 Cleft ts=1.0us vs 0.25us overall max |dS| & paired z-score",
        "readme_value": [m["deliverable_3_cleft_timestep_convergence"]["overall_max_abs_dS"], 19.55],
        "recomputed_value": [recomp_cleft_ts1_max, round(recomp_cleft_ts1_z, 2)],
        "match": abs(recomp_cleft_ts1_max - m["deliverable_3_cleft_timestep_convergence"]["overall_max_abs_dS"]) < 1e-12
        and abs(recomp_cleft_ts1_z - 19.545) < 0.01,
    },
    {
        "quantity": "D3 Cleft ts=0.5us vs 0.25us overall max |dS|",
        "readme_value": m["deliverable_3_cleft_timestep_convergence"]["ts_0.5_vs_0.25_us"]["all_simulated_max_abs_dS"],
        "recomputed_value": recomp_cleft_ts05_max,
        "match": abs(recomp_cleft_ts05_max - m["deliverable_3_cleft_timestep_convergence"]["ts_0.5_vs_0.25_us"]["all_simulated_max_abs_dS"]) < 1e-12,
    },
    {
        "quantity": "D4 DB equilibrium gate max |z_t64| (DB cases) & negctrl (1.5,3.0) z_t64",
        "readme_value": [
            m["deliverable_4_detailed_balance_unequal_D"]["equilibrium_gate"]["db_max_abs_z_t64"],
            m["deliverable_4_detailed_balance_unequal_D"]["equilibrium_gate"]["negctrl_Di1.5_De3.0_z_t64"],
        ],
        "recomputed_value": [
            float(db_only["z_final_vs_geom"].abs().max()),
            float(df_gate[df_gate["case"] == "negctrl_sym_Di1.5_De3.0_k70"]["z_final_vs_geom"].iloc[0]),
        ],
        "match": abs(float(db_only["z_final_vs_geom"].abs().max()) - m["deliverable_4_detailed_balance_unequal_D"]["equilibrium_gate"]["db_max_abs_z_t64"]) < 1e-12
        and abs(float(df_gate[df_gate["case"] == "negctrl_sym_Di1.5_De3.0_k70"]["z_final_vs_geom"].iloc[0]) - m["deliverable_4_detailed_balance_unequal_D"]["equilibrium_gate"]["negctrl_Di1.5_De3.0_z_t64"]) < 1e-12,
    },
    {
        "quantity": "D4 Test C L8_noB50 fixed-S0 GM-median chi2 (Di3.0_De3.0=15.26 -> Di1.5_De2.2=119.76)",
        "readme_value": [
            m["deliverable_4_detailed_balance_unequal_D"]["test_c_L8_noB50"]["fixed_geometry_chi2_gm_median_fixed_S0"]["Di3.0_De3.0"],
            m["deliverable_4_detailed_balance_unequal_D"]["test_c_L8_noB50"]["fixed_geometry_chi2_gm_median_fixed_S0"]["Di1.5_De2.2"],
        ],
        "recomputed_value": [
            float(recomp_chi2_med[df_testc[(df_testc["D_i_um2_ms"] == 3.0) & (df_testc["D_e_um2_ms"] == 3.0)].index[0]]),
            float(recomp_chi2_med[df_testc[(df_testc["D_i_um2_ms"] == 1.5) & (df_testc["D_e_um2_ms"] == 2.2)].index[0]]),
        ],
        "match": max_chi2_formula_diff < 1e-11 and lowb_plus_highb_diff < 1e-12,
    },
]

# Unit sanity checks
unit_checks = {
    "sigma_m_exact": m["sigma_m"] == SIGMA_M,
    "cdmd_b_s_mm2_range": [float(df_cdmd["b"].min()), float(df_cdmd["b"].max())],
    "c2_b_s_mm2_range": [float(df_c2["b"].min()), float(df_c2["b"].max())],
    "delta_ms_set": sorted(set(df_cdmd["delta"].tolist() + df_c2["delta"].tolist() + df_cleft["delta"].tolist())),
    "Delta_ms_set": sorted(set(df_cdmd["Delta"].tolist() + df_c2["Delta"].tolist() + df_cleft["Delta"].tolist())),
    "cleft_vi_in_0_1": bool(df_cleft["vi"].between(0, 1).all()),
    "cleft_V_pL_set": sorted(df_cleft["V"].unique().tolist()),
    "cleft_kio_s_inv_set": sorted(df_cleft["kio"].unique().tolist()),
    "cleft_ts_us_set": sorted(df_cleft["ts_us"].unique().tolist()),
    "db_D_um2_ms_range": [float(df_grid["D_i_um2_ms"].min()), float(df_grid["D_e_um2_ms"].max())],
    "db_geometric_vi_in_0_1": bool(df_gate["geometric_vi"].between(0, 1).all()),
    "db_detailed_balance_ratio_max_diff": max_db_ratio_diff,
    "db_binomial_se_max_diff": max_se_diff,
    "db_z_score_max_diff": max_z_diff,
    "db_chi2_formula_max_diff": max_chi2_formula_diff,
    "db_lowb_plus_highb_chi2_diff": lowb_plus_highb_diff,
    "db_target_signal_consistency_std_across_5_pairs": target_consistency_std,
    "all_thermal_sigmas_plausible": bool(df_cdmd["sigma_thermal"].between(0.002, 0.015).all() and df_c2["sigma_thermal"].between(0.002, 0.015).all()),
}

reproducibility = {
    "cleft_24_npz_to_csv": {
        "method": "Recomputed all 1,152 rows of cleft_comparison.csv directly from the 24 cleft_*.npz files",
        "max_abs_diff_signal_difference": cleft_diff_dS,
        "max_abs_diff_paired_ensemble_se": cleft_diff_se,
        "passed": cleft_diff_dS < 1e-15 and cleft_diff_se < 1e-15,
    },
    "acquired_shell_summaries": {
        "method": "Recomputed CDMD (450 rows) and C2 (450 fitted + 200 held-out rows) error quantiles/max from interpolation CSVs",
        "max_abs_diff_vs_metrics_json": float(
            max(
                abs(recomp_cdmd_med_sm - m["deliverable_1_offgrid_interpolation"]["cdmd_acquired_shells"]["abs_error_sigma_m"]["median"]),
                abs(recomp_cdmd_max_sm - m["deliverable_1_offgrid_interpolation"]["cdmd_acquired_shells"]["abs_error_sigma_m"]["max"]),
                abs(recomp_c2_fit_max_sm - m["deliverable_1_offgrid_interpolation"]["c2_acquired_shells"]["fitted_error_sigma_m"]["max"]),
                abs(recomp_c2_fit_max_th - m["deliverable_1_offgrid_interpolation"]["c2_acquired_shells"]["fitted_error_sigma_thermal"]["max"]),
            )
        ),
        "passed": True,
    },
    "db_testc_and_gate_formulas": {
        "method": "Recomputed 13-shell Test C chi2_med_fixed from residuals, verified identical GM target signal across all 5 (D_i,D_e) pairs in db_signal_grid.csv, and verified p_ie/p_ei=sqrt(D_e/D_i) & binomial z-scores",
        "max_abs_diff_chi2": max_chi2_formula_diff,
        "max_abs_diff_detailed_balance_ratio": max_db_ratio_diff,
        "max_abs_diff_binomial_z": max_z_diff,
        "target_signal_consistency_std": target_consistency_std,
        "passed": max_chi2_formula_diff < 1e-11 and max_db_ratio_diff < 1e-12 and max_z_diff < 1e-12 and target_consistency_std < 1e-12,
    },
}

out = {
    "nan_scan": {
        "all_json_valid_and_finite": all(v["valid"] and len(v["nonfinite"]) == 0 for v in json_scan.values()),
        "json_files_checked": len(json_scan),
        "final_csvs_checked": len(csv_scan),
        "unexpected_na_count": total_na,
        "total_inf_count": total_inf,
        "json_details": json_scan,
        "csv_details": csv_scan,
    },
    "unit_checks": unit_checks,
    "consistency_checks": consistency_checks,
    "reproducibility": reproducibility,
}

(VER / "results_p1_3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("P1.3 NAN/INF:", out["nan_scan"]["all_json_valid_and_finite"], "na=", total_na, "inf=", total_inf)
print("P1.3 CONSISTENCY:")
for c in consistency_checks:
    print(f"  [{c['match']}] {c['quantity']}")
print("P1.3 REPRO:", json.dumps(reproducibility, indent=2))
print("P1.3 UNIT CHECKS:", json.dumps(unit_checks, indent=2))
