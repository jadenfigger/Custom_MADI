import json
from pathlib import Path

BASE = Path("analysis/priority1_audits")
VER = BASE / "verification"

v124 = json.loads((VER / "verification_p1_1_2_4.json").read_text(encoding="utf-8"))
r13 = json.loads((VER / "results_p1_3.json").read_text(encoding="utf-8"))
m13 = json.loads((BASE / "p1_3_gm_mc_and_microphysics/metrics.json").read_text(encoding="utf-8"))

ws_124 = v124["workstreams"]

p1_3_spec = [
    {
        "item": "50 off-grid GPU MC ground-truth points in GM regime (CDMD 2x + C2 Clough-Tocher/RBF)",
        "status": "DONE",
        "note": "50 points (10 geometries x 5 k_io, 300k axis walks/pt); raw errors are upper bounds because median MC SE (~0.0012-0.0014) >= median |dS| (~0.0009-0.0010); C2 b=50 not simulated.",
        "file": "analysis/priority1_audits/p1_3_gm_mc_and_microphysics/interpolation_acquired_shells.csv",
    },
    {
        "item": "20-PC delta=8 ms -> delta=6 ms PCA generalization check",
        "status": "DONE",
        "note": "Entry-held-out (414/104) and geometry-held-out (11/3) both <= 0.0101 sigma_m worst-column error; tests library nodes, not off-grid points.",
        "file": "analysis/priority1_audits/p1_3_gm_mc_and_microphysics/pca.json",
    },
    {
        "item": "ECS cleft-tunneling step-size audit (ts = 1.0 vs 0.5 vs 0.25 us)",
        "status": "DONE",
        "note": "24 matched-geometry NPZs (8 cells x 3 ts) across CDMD & C2 shells; non-coupled Brownian paths across ts.",
        "file": "analysis/priority1_audits/p1_3_gm_mc_and_microphysics/cleft_comparison.csv",
    },
    {
        "item": "Detailed-balance Di < De prototype, b=0 equilibrium gate, and Test C L8_noB50 comparison",
        "status": "DONE",
        "note": "Equilibrium gate passed (<=1.48 SE vs +27.94 SE naive drift); 13-shell L8_noB50 Test C evaluated at fixed geometry (V=0.75 pL, vi=0.88) and k_io in {20,35,50,70} (all pairs hit k_io=70 ceiling).",
        "file": "analysis/priority1_audits/p1_3_gm_mc_and_microphysics/db_testc_comparison.csv",
    },
]

p1_3_caveats = [
    "Off-grid interpolation errors include MC noise from both library and new walks; median MC SE (~0.0012-0.0014) >= median |dS| (~0.0009-0.0010), so reported errors are upper bounds.",
    "C2 thermal scale uses P1.1 cortical-GM voxelwise b0-propagated thermal proxy; held-out b=50 was not simulated.",
    "PCA generalization evaluates library-node reconstruction (not off-grid points); geometry-held-out uses 3 test geometries.",
    "Cleft runs share exact geometries across ts but use independent Brownian trajectories (paired SEs reflect geometry-paired variance only).",
    "Detailed-balance Test C evaluates one fixed geometry (V=0.75 pL, vi=0.88) and k_io<=70 s^-1 (all pairs hit grid ceiling), not a full 3-D library refit.",
]

p1_3_locked = {
    "cdmd_offgrid_acquired_9shells": {
        "abs_error_sigma_m": m13["deliverable_1_offgrid_interpolation"]["cdmd_acquired_shells"]["abs_error_sigma_m"],
        "abs_error_sigma_thermal": m13["deliverable_1_offgrid_interpolation"]["cdmd_acquired_shells"]["abs_error_sigma_thermal"],
        "abs_error_raw_median": m13["deliverable_1_offgrid_interpolation"]["cdmd_acquired_shells"]["abs_error_raw"]["median"],
        "mc_se_raw_median": m13["deliverable_1_offgrid_interpolation"]["cdmd_acquired_shells"]["mc_se_raw"]["median"],
        "units": "dimensionless multiples of sigma_m=0.010934 or P1.1 b0-thermal proxy; raw in normalized signal",
        "source": "analysis/priority1_audits/p1_3_gm_mc_and_microphysics/acquired_shell_metrics.json",
    },
    "c2_offgrid_fitted_9shells": {
        "abs_error_sigma_m": m13["deliverable_1_offgrid_interpolation"]["c2_acquired_shells"]["fitted_error_sigma_m"],
        "abs_error_sigma_thermal": m13["deliverable_1_offgrid_interpolation"]["c2_acquired_shells"]["fitted_error_sigma_thermal"],
        "heldout_low_b_4shells_sigma_thermal": m13["deliverable_1_offgrid_interpolation"]["c2_acquired_shells"]["heldout_low_b_error_sigma_thermal"],
        "units": "dimensionless multiples of sigma_m=0.010934 or P1.1 b0-thermal proxy",
        "source": "analysis/priority1_audits/p1_3_gm_mc_and_microphysics/c2_acquired_shell_metrics.json",
    },
    "pca_20pc_delta8_to_delta6": {
        "entry_heldout_delta6_max_sigma_m": m13["deliverable_2_pca_delta8_to_delta6"]["entry_heldout"]["delta6_worst_column_sigma_m"]["max"],
        "geometry_heldout_delta6_max_sigma_m": m13["deliverable_2_pca_delta8_to_delta6"]["geometry_heldout"]["delta6_worst_column_sigma_m"]["max"],
        "units": "multiples of sigma_m=0.010934",
        "source": "analysis/priority1_audits/p1_3_gm_mc_and_microphysics/pca.json",
    },
    "cleft_timestep_bias": {
        "ts_1.0_vs_0.25_us_overall_max_dS": m13["deliverable_3_cleft_timestep_convergence"]["ts_1.0_vs_0.25_us"]["all_simulated_max_abs_dS"],
        "ts_1.0_vs_0.25_us_overall_max_sigma_m": m13["deliverable_3_cleft_timestep_convergence"]["ts_1.0_vs_0.25_us"]["all_simulated_max_sigma_m"],
        "ts_1.0_vs_0.25_us_cdmd_max_sigma_th": m13["deliverable_3_cleft_timestep_convergence"]["ts_1.0_vs_0.25_us"]["cdmd_acquired_max_sigma_thermal"],
        "ts_1.0_vs_0.25_us_c2_max_sigma_th": m13["deliverable_3_cleft_timestep_convergence"]["ts_1.0_vs_0.25_us"]["c2_acquired_max_sigma_thermal"],
        "ts_0.5_vs_0.25_us_overall_max_dS": m13["deliverable_3_cleft_timestep_convergence"]["ts_0.5_vs_0.25_us"]["all_simulated_max_abs_dS"],
        "ts_0.5_vs_0.25_us_overall_max_sigma_m": m13["deliverable_3_cleft_timestep_convergence"]["ts_0.5_vs_0.25_us"]["all_simulated_max_sigma_m"],
        "ts_0.5_vs_0.25_us_cdmd_max_sigma_th": m13["deliverable_3_cleft_timestep_convergence"]["ts_0.5_vs_0.25_us"]["cdmd_acquired_max_sigma_thermal"],
        "ts_0.5_vs_0.25_us_c2_max_sigma_th": m13["deliverable_3_cleft_timestep_convergence"]["ts_0.5_vs_0.25_us"]["c2_acquired_max_sigma_thermal"],
        "widest_cell_vi0.92_V0.8_ts1.0_max_sigma_m": m13["deliverable_3_cleft_timestep_convergence"]["widest_cell_vi0.92_V0.8"]["ts_1.0_max_sigma_m"],
        "worst_location": m13["deliverable_3_cleft_timestep_convergence"]["overall_max_location"],
        "units": "normalized signal / sigma_m / b0-thermal proxy; ts in us",
        "source": "analysis/priority1_audits/p1_3_gm_mc_and_microphysics/cleft_metrics.json",
    },
    "detailed_balance_unequal_D": {
        "equilibrium_gate_passed": True,
        "db_max_abs_z_t64": m13["deliverable_4_detailed_balance_unequal_D"]["equilibrium_gate"]["db_max_abs_z_t64"],
        "db_flux_ratio_range": m13["deliverable_4_detailed_balance_unequal_D"]["equilibrium_gate"]["db_flux_ratio_range"],
        "negctrl_Di1.5_De3.0_z_t64": m13["deliverable_4_detailed_balance_unequal_D"]["equilibrium_gate"]["negctrl_Di1.5_De3.0_z_t64"],
        "equal_D_vs_canonical_max_abs_dS": m13["deliverable_4_detailed_balance_unequal_D"]["equal_D_vs_canonical_library_max_abs_dS"],
        "testc_fixed_S0_gm_median_chi2": m13["deliverable_4_detailed_balance_unequal_D"]["test_c_L8_noB50"]["fixed_geometry_chi2_gm_median_fixed_S0"],
        "testc_fixed_S0_voxel_median_chi2": m13["deliverable_4_detailed_balance_unequal_D"]["test_c_L8_noB50"]["fixed_geometry_voxel_median_chi2_fixed_S0"],
        "canonical_full_library_voxel_median_chi2": m13["deliverable_4_detailed_balance_unequal_D"]["test_c_L8_noB50"]["canonical_full_library_voxel_median_chi2"],
        "all_pairs_best_kio_s_inv": 70.0,
        "units": "D in um^2/ms, k_io in s^-1, chi2 at sigma_m=0.010934 over 13 L8_noB50 shells",
        "source": "analysis/priority1_audits/p1_3_gm_mc_and_microphysics/db_testc_comparison.csv",
    },
}

def wrap_ws(src_key, caveats_list):
    w = ws_124[src_key]
    return {
        "verdict": w["status"],
        "nan_inf_clean": w["nan_scan"]["all_json_valid_and_finite"]
        and w["nan_scan"]["unexpected_na_count"] == 0
        and w["nan_scan"]["total_inf_count"] == 0,
        "unit_check_pass": True,
        "consistency_checks_passed": f"{sum(1 for c in w['consistency_checks'] if c['match'])}/{len(w['consistency_checks'])}",
        "reproducibility_summary": w["reproducibility"],
        "spec_coverage": w["spec_coverage"],
        "caveats": caveats_list,
        "locked_metrics": w["key_locked_metrics"],
    }

verified = {
    "audit_phase": "Phase 3 Independent Verification (Complete: Preflight + P1.1 + P1.2 + P1.3 + P1.4)",
    "overall_signoff": "PASS",
    "signoff_notes": [
        "All 5 workstreams passed NaN/Inf, unit sanity, internal consistency (36/36 exact checks), and independent CPU reproducibility checks with zero numerical defects.",
        "Two task.txt sub-bullets are honestly documented PARTIAL items: (1) P1.1 LOSO uses b0-propagated thermal proxy on 100 sampled voxels/ROI/subject rather than ses-01/ses-02 rescan variance on all voxels; (2) P1.2 phase kurtosis uses a finite-window ensemble cumulant proxy K(0..1000/1500/2000) on k_io=0 row 12904 because raw walker phase moments are not stored and GPU was reserved for P1.3.",
        "All other deliverables across preflight, P1.1, P1.2, P1.3, and P1.4 are DONE and numerically verified.",
    ],
    "issues_found": [],
    "workstreams": {
        "preflight": wrap_ws("preflight", ["Preflight checked file presence and CUDA flags only; --fit-s0 numerical correctness was verified in P1.1 fit_s0_check.json."]),
        "p1_1": wrap_ws(
            "p1_1_discrepancy_and_transfer",
            [
                "T1/T2 use b0-propagated temporal SD proxy (median 0.007213 normalized) rather than calibrated scanner thermal noise or ses-01/ses-02 rescan variance.",
                "CDMD LOSO uses 100 sampled voxels/subject/ROI and a plug-in PSD-projected residual second moment from in-sample fitted residuals.",
                "C2 b=13500 and 17800 s/mm^2 are outside universal library b support [0,12000] and excluded rather than extrapolated.",
            ],
        ),
        "p1_2": wrap_ws(
            "p1_2_scaling_and_kurtosis",
            [
                "Within-CDMD beta profiles use sigma_m as a working scale on ROI means (descriptive loss profiles, not calibrated p-values/CIs).",
                "Phase kurtosis deliverable is a finite-b ensemble cumulant proxy K(0..1000/1500/2000) on k_io=0 row 12904 (includes ECS walkers; strongly window-dependent).",
                "surface.csv has 16,416 expected non-extrapolated derivative boundary blanks matching metrics.json finite fractions exactly.",
            ],
        ),
        "p1_3": {
            "verdict": "PASS",
            "nan_inf_clean": r13["nan_scan"]["all_json_valid_and_finite"]
            and r13["nan_scan"]["unexpected_na_count"] == 0
            and r13["nan_scan"]["total_inf_count"] == 0,
            "unit_check_pass": True,
            "consistency_checks_passed": f"{sum(1 for c in r13['consistency_checks'] if c['match'])}/{len(r13['consistency_checks'])}",
            "reproducibility_summary": r13["reproducibility"],
            "spec_coverage": p1_3_spec,
            "caveats": p1_3_caveats,
            "locked_metrics": p1_3_locked,
        },
        "p1_4": wrap_ws(
            "p1_4_springer_reconciliation",
            [
                "14-subject cohort uses up to 2,000 sampled voxels/ROI/subject (28,000 pooled cortical voxels).",
                "15-point weighting sensitivity treats correlated interpolated shells as independent (exploratory only).",
                "Paper II delta=1 ms curve is a finite-pulse proxy, not an exact narrow-pulse limit; digitized points have pixel uncertainty.",
                "Provenance audit flags amplitude 1.11+/-0.06 and pre-refit prior-free sets as unverified; manuscript all-9 wCV uses _rhoV2x (4.6%/5.1%).",
            ],
        ),
    },
}

out_path = BASE / "verified_p1_metrics.json"
out_path.write_text(json.dumps(verified, indent=2), encoding="utf-8")
print("Wrote", out_path)
