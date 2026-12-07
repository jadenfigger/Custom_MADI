"""Phase 5: Preregistered Statistical Analysis & Publication-Quality Figures.

Reads Phase 1-4 CSVs and Sobol Phase Diagram:
  - analysis/phisoma_transect_validation/tables/cdmd_roi_qc.csv
  - analysis/phisoma_transect_validation/tables/c2_roi_qc.csv
  - analysis/phisoma_transect_validation/tables/neuropil5d_roi_summary.csv
  - analysis/phisoma_transect_validation/tables/neuropil5d_cdmd_subjects.csv
  - analysis/phisoma_transect_validation/tables/voronoi_crosswindow_12roi.csv
  - analysis/phisoma_transect_validation/tables/boundary_transects_and_mixing.csv
  - analysis/phisoma_transect_validation/tables/cdmd_within_beta_subjects.csv
  - analysis/phisoma_transect_validation/tables/cdmd_within_beta_summary.csv
  - analysis/phisoma_transect_validation/tables/synthetic_noise_null.csv
  - analysis/phisoma_transect_validation/tables/synthetic_noise_null_summary.csv
  - analysis/post_abstract_strategy/neuropil_phantom_validation/tables/sobol_phase_diagram.csv

Also evaluates Voronoi_MADI post_V_CDMD for CDMD_mag_raw_ses01 (read-only from
work/cdmd_roi_signals.npz and lib_d8_D19-49_allb_rhoV2x.npz) so the Rician/SNR
control compares part-real vs mag_raw vs mag_rice identically on both Neuropil_5D
and Voronoi_MADI post_V_ratio.

Outputs (strictly inside analysis/phisoma_transect_validation/):
  - tables/statistical_tests_summary.csv (zero NaNs)
  - figures/fig1_cytoarchitectonic_transect.png
  - figures/fig2_phase_diagram_overlay.png
  - figures/fig3_boundary_transects_and_mixing.png
  - figures/fig4_anticircularity_and_controls.png

Usage:
  python analysis/phisoma_transect_validation/scripts/05_stats_and_figures.py
"""
from __future__ import annotations

import importlib.util
import itertools
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy.stats import f as f_dist
from scipy.stats import mannwhitneyu, pearsonr, rankdata, spearmanr

REPO = Path(__file__).resolve().parents[3]
STUDY_ROOT = REPO / "analysis/phisoma_transect_validation"
TABLES_DIR = STUDY_ROOT / "tables"
FIGURES_DIR = STUDY_ROOT / "figures"
WORK_DIR = STUDY_ROOT / "work"

SOBOL_CSV = REPO / "analysis/post_abstract_strategy/neuropil_phantom_validation/tables/sobol_phase_diagram.csv"
LIB_CDMD_PATH = REPO / "analysis/post_abstract_strategy/work/lib_d8_D19-49_allb_rhoV2x.npz"
CDMD_NPZ_PATH = WORK_DIR / "cdmd_roi_signals.npz"
C2_NPZ_PATH = WORK_DIR / "c2_sub01_roi_signals.npz"

ROI_ORDER_12 = [
    "Brainstem",
    "Cerebellar_WM",
    "Cerebral_WM",
    "Thalamus",
    "Putamen",
    "Hippocampus",
    "Caudate",
    "Precentral_M1",
    "Cortical_GM_Mean",
    "Postcentral_S1",
    "Pericalcarine_V1",
    "Cerebellar_Cortex",
]
ROI_SHORT = {
    "Brainstem": "Brainstem",
    "Cerebellar_WM": "Cereb.\nWM",
    "Cerebral_WM": "Cerebral\nWM",
    "Thalamus": "Thalamus",
    "Putamen": "Putamen",
    "Hippocampus": "Hippo-\ncampus",
    "Caudate": "Caudate",
    "Precentral_M1": "M1\n(Precent.)",
    "Cortical_GM_Mean": "Cortical\nGM Mean",
    "Postcentral_S1": "S1\n(Postcent.)",
    "Pericalcarine_V1": "V1\n(Pericalc.)",
    "Cerebellar_Cortex": "Cereb.\nCortex",
}
ROI_COMPACT = {
    "Brainstem": "BS",
    "Cerebellar_WM": "CbWM",
    "Cerebral_WM": "CerWM",
    "Thalamus": "Thal",
    "Putamen": "Put",
    "Hippocampus": "Hipp",
    "Caudate": "Caud",
    "Precentral_M1": "M1",
    "Cortical_GM_Mean": "cGM",
    "Postcentral_S1": "S1",
    "Pericalcarine_V1": "V1",
    "Cerebellar_Cortex": "CbCtx",
}
NONMYEL_GM_ROIS = [
    "Precentral_M1",
    "Cortical_GM_Mean",
    "Postcentral_S1",
    "Pericalcarine_V1",
    "Cerebellar_Cortex",
]
WM_TRAP_ROIS = ["Brainstem", "Cerebellar_WM", "Cerebral_WM", "Thalamus"]
SUBCORT_GM_ROIS = ["Putamen", "Hippocampus", "Caudate"]
CORT_CEREB_ROIS = NONMYEL_GM_ROIS

PERM_SEED = 20261206
MC_PERMS = 100_000


# --------------------------------------------------------------------------- Statistical Helpers
def spearman_perm_test(x: np.ndarray, y: np.ndarray, seed: int = PERM_SEED) -> tuple[float, float, str, int]:
    """Spearman rho_S with exact two-sided permutation p (n <= 9) or 100k MC permutation p (n >= 10).

    Handles ties properly via average ranks and Pearson correlation of ranked vectors.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return 0.0, 1.0, "degenerate", 0

    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx_c ** 2) * np.sum(ry_c ** 2)))
    if denom <= 0.0:
        return 0.0, 1.0, "degenerate", 0

    rho_obs = float(np.dot(rx_c, ry_c) / denom)
    abs_obs = abs(rho_obs) - 1e-12

    if n <= 9:
        # Exact enumeration over all n! permutations
        # Pre-normalize rx_c and ry_c so permutation is just dot(rx_c, ry_perm)
        rx_u = rx_c / np.linalg.norm(rx_c)
        ry_u = ry_c / np.linalg.norm(ry_c)
        n_perm = math.factorial(n)
        # Vectorized in chunks to stay fast even for 9! = 362,880
        ge_count = 0
        chunk_size = 60_000
        buf = np.empty((chunk_size, n), dtype=np.float64)
        k = 0
        for perm in itertools.permutations(ry_u):
            buf[k] = perm
            k += 1
            if k == chunk_size:
                dots = np.abs(buf @ rx_u)
                ge_count += int(np.sum(dots >= abs_obs))
                k = 0
        if k > 0:
            dots = np.abs(buf[:k] @ rx_u)
            ge_count += int(np.sum(dots >= abs_obs))
        p_val = float(ge_count / n_perm)
        return rho_obs, p_val, "exact_perm", n_perm
    else:
        rng = np.random.default_rng(seed)
        rx_u = rx_c / np.linalg.norm(rx_c)
        ry_u = ry_c / np.linalg.norm(ry_c)
        ge_count = 0
        batch = 20_000
        for b0 in range(0, MC_PERMS, batch):
            nb = min(batch, MC_PERMS - b0)
            # Generate nb random permutations via argsort of uniform draws
            perms = np.argsort(rng.random((nb, n)), axis=1)
            ry_p = ry_u[perms]
            dots = np.abs(ry_p @ rx_u)
            ge_count += int(np.sum(dots >= abs_obs))
        p_val = float((ge_count + 1) / (MC_PERMS + 1))
        return rho_obs, p_val, "mc_perm_100k", MC_PERMS


def paired_signflip_perm_p(diff: np.ndarray, seed: int = PERM_SEED) -> tuple[float, str, int]:
    """Two-sided paired permutation p-value on the mean difference."""
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return 1.0, "empty", 0
    obs = abs(float(np.mean(d))) - 1e-12
    if n <= 16:
        n_perm = 1 << n
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
        means = np.abs((signs @ d) / n)
        p_val = float(np.mean(means >= obs))
        return p_val, "exact_signflip_perm", n_perm
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(MC_PERMS, n))
    means = np.abs((signs @ d) / n)
    p_val = float((np.sum(means >= obs) + 1) / (MC_PERMS + 1))
    return p_val, "mc_signflip_100k", MC_PERMS


def icc_3_1_with_p(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Shrout-Fleiss ICC(3,1) consistency, F-test p-value, wSD, wCV."""
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = np.asarray(x[ok], dtype=np.float64), np.asarray(y[ok], dtype=np.float64)
    M = np.column_stack([xv, yv])
    n, k = M.shape
    if n < 3:
        return 0.0, 1.0, 0.0, 0.0
    grand = M.mean()
    rm = M.mean(axis=1, keepdims=True)
    cm = M.mean(axis=0, keepdims=True)
    ss_rows = k * float(np.sum((rm - grand) ** 2))
    ss_err = float(np.sum((M - rm - cm + grand) ** 2))
    bms = ss_rows / (n - 1)
    ems = ss_err / ((n - 1) * (k - 1))
    denom = bms + (k - 1) * ems
    icc = float((bms - ems) / denom) if denom > 0.0 else 0.0
    if ems > 0.0:
        f_stat = bms / ems
        p_val = float(f_dist.sf(f_stat, n - 1, (n - 1) * (k - 1)))
    else:
        p_val = 0.0 if bms > 0.0 else 1.0
    wsd = float(np.sqrt(np.mean(0.5 * (xv - yv) ** 2)))
    gmean = float(np.mean(np.concatenate([xv, yv])))
    wcv = float(wsd / abs(gmean)) if abs(gmean) > 1e-12 else 0.0
    return icc, p_val, wsd, wcv


def make_row(
    test_family: str,
    subtest: str,
    dataset: str,
    mode: str,
    roi_subset: str,
    erode: str | int,
    x_metric: str,
    y_metric: str,
    n_obs: int,
    stat_type: str,
    estimate: float,
    p_value: float,
    p_method: str,
    ex1_name: str = "none",
    ex1_val: float = 0.0,
    ex2_name: str = "none",
    ex2_val: float = 0.0,
    ex3_name: str = "none",
    ex3_val: float = 0.0,
    notes: str = "",
) -> dict:
    return {
        "test_family": test_family,
        "subtest": subtest,
        "dataset": dataset,
        "mode": mode,
        "roi_subset": roi_subset,
        "erode": str(erode),
        "x_metric": x_metric,
        "y_metric": y_metric,
        "n_obs": int(n_obs),
        "stat_type": stat_type,
        "estimate": float(estimate),
        "p_value": float(p_value),
        "p_method": p_method,
        "extra_stat_1_name": ex1_name,
        "extra_stat_1_val": float(ex1_val),
        "extra_stat_2_name": ex2_name,
        "extra_stat_2_val": float(ex2_val),
        "extra_stat_3_name": ex3_name,
        "extra_stat_3_val": float(ex3_val),
        "notes": notes if notes else "ok",
    }


# --------------------------------------------------------------------------- Helper: Voronoi_MADI for mag_raw
def compute_mag_raw_voronoi(vc_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Voronoi_MADI post_V_CDMD and post_V_ratio for CDMD_mag_raw_ses01 (read-only)."""
    sys.path.insert(0, str(REPO / "analysis/post_abstract_strategy/probes"))
    sys.path.insert(0, str(REPO / "analysis/neuropil_waveform_pilot/realdata"))
    import pas

    spec = importlib.util.spec_from_file_location(
        "run03", STUDY_ROOT / "scripts/03_run_transect_fits.py"
    )
    run03 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run03)

    cdmd_npz = np.load(CDMD_NPZ_PATH, allow_pickle=True)
    c2_npz = np.load(C2_NPZ_PATH, allow_pickle=True)
    roi_names = cdmd_npz["roi_names"].tolist()
    hist_ranks = cdmd_npz["roi_hist_rank"].astype(int).tolist()
    roi_groups = cdmd_npz["roi_group"].tolist()

    lib_c = pas.Lib(LIB_CDMD_PATH, vi_min=0.40, vi_max=0.99)
    X_c = lib_c.signals(run03.SH_CDMD)
    Q_c = np.column_stack([lib_c.rho, lib_c.V, lib_c.kio, np.log(lib_c.vi)])
    bank_c = run03.PrecomputedBank(X_c, Q=Q_c, taus=None, log_prior=np.log(lib_c.q))

    meta_rows = []
    Y_list = []
    nv_c = cdmd_npz["group__mag_raw_ses01__median_nvox"]
    s9_c = cdmd_npz["group__mag_raw_ses01__median_S9"]
    for ero in (0, 1, 2):
        nv_2 = c2_npz[f"n_vox_e{ero}"]
        for ri, (rname, hrank, rgrp) in enumerate(zip(roi_names, hist_ranks, roi_groups)):
            if float(nv_c[ri, ero]) < 20.0 or int(nv_2[ri]) < 20:
                continue
            meta_rows.append({
                "cdmd_group": "CDMD_mag_raw_ses01",
                "roi_name": rname,
                "hist_rank": int(hrank),
                "roi_group": rgrp,
                "erode": int(ero),
            })
            Y_list.append(s9_c[ri, ero].astype(np.float64))
    Y_mat = np.vstack(Y_list)

    out_rows = []
    for mode_name, blk in [
        ("B2_shared", run03.CDMD_BLOCK),
        ("a_fixed", None),
        ("B2_4block", run03.CDMD_BLOCK),
        ("a_profiled", None),
    ]:
        res = run03.fit_batch(Y_mat, bank_c, mode_name, blk, compute_quantiles=False, return_weights=False)
        vc_ref = vc_df[(vc_df["cdmd_group"] == "CDMD_real_ses01") & (vc_df["mode"] == mode_name)]
        ref_map = vc_ref.set_index(["roi_name", "erode"])
        for k, m in enumerate(meta_rows):
            ref = ref_map.loc[(m["roi_name"], m["erode"])]
            pV_c = float(res["q_mean"][k, 1])
            pV_2 = float(ref["post_V_C2"])
            V_c = float(lib_c.V[int(res["idx"][k])])
            V_2 = float(ref["V_C2"])
            out_rows.append({
                **m,
                "mode": mode_name,
                "V_CDMD": V_c,
                "V_C2": V_2,
                "V_ratio": V_2 / V_c,
                "post_V_CDMD": pV_c,
                "post_V_C2": pV_2,
                "post_V_ratio": pV_2 / pV_c,
                "post_V_sd_CDMD": float(res["q_sd"][k, 1]),
                "post_V_sd_C2": float(ref["post_V_sd_C2"]),
            })
    return pd.DataFrame(out_rows)


# --------------------------------------------------------------------------- Part 1: Compute All Preregistered Stats
def compute_all_stats(
    cd_qc: pd.DataFrame,
    c2_qc: pd.DataFrame,
    n5_sum: pd.DataFrame,
    n5_sub: pd.DataFrame,
    vc: pd.DataFrame,
    vc_mag_raw: pd.DataFrame,
    cb_sum: pd.DataFrame,
    cb_sub: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []

    # -----------------------------------------------------------------------
    # H1: Neuropil_5D phi_soma_mean vs hist_rank
    # -----------------------------------------------------------------------
    for ds in ("CDMD_real_ses01", "C2_sub01"):
        for mode in ("B2_shared", "a_fixed", "a_profiled"):
            for ero in (0, 1):
                sub = n5_sum[
                    (n5_sum["dataset"] == ds)
                    & (n5_sum["mode"] == mode)
                    & (n5_sum["erode"] == ero)
                    & (n5_sum["roi_group"] == "B_GM")
                ].sort_values("hist_rank")
                rho, pval, pmeth, nperm = spearman_perm_test(sub["hist_rank"].values, sub["phi_soma_mean"].values)
                span = float(sub["phi_soma_mean"].max() - sub["phi_soma_mean"].min())
                rows.append(make_row(
                    "H1_neuropil5d_vs_histrank", "GroupB_all_GM", ds, mode,
                    f"Group_B_GM_all_{len(sub)}ROI", ero,
                    "hist_rank", "phi_soma_mean", len(sub), "spearman_rho",
                    rho, pval, pmeth,
                    "phi_min", float(sub["phi_soma_mean"].min()),
                    "phi_max", float(sub["phi_soma_mean"].max()),
                    "phi_span", span,
                    f"n_perm={nperm}",
                ))

                # Sensitivity check: non-myelinated cortical+cerebellar GM ROIs
                sub_nm = sub[sub["roi_name"].isin(NONMYEL_GM_ROIS)].sort_values("hist_rank")
                rho_nm, p_nm, pm_nm, np_nm = spearman_perm_test(sub_nm["hist_rank"].values, sub_nm["phi_soma_mean"].values)
                span_nm = float(sub_nm["phi_soma_mean"].max() - sub_nm["phi_soma_mean"].min())
                rows.append(make_row(
                    "H1_neuropil5d_vs_histrank", "Sensitivity_nonmyelinated_GM", ds, mode,
                    f"Group_B_nonmyelinated_{len(sub_nm)}ROI", ero,
                    "hist_rank", "phi_soma_mean", len(sub_nm), "spearman_rho",
                    rho_nm, p_nm, pm_nm,
                    "phi_min", float(sub_nm["phi_soma_mean"].min()),
                    "phi_max", float(sub_nm["phi_soma_mean"].max()),
                    "phi_span", span_nm,
                    f"Removes myelinated subcortical nuclei; n_perm={np_nm}",
                ))

    # -----------------------------------------------------------------------
    # H2: Voronoi_MADI post_V_ratio & excess_tr_CDMDtoC2 vs hist_rank
    # -----------------------------------------------------------------------
    for mode in ("B2_shared", "a_fixed", "B2_4block", "a_profiled"):
        for ero in (0, 1):
            sub = vc[
                (vc["cdmd_group"] == "CDMD_real_ses01")
                & (vc["mode"] == mode)
                & (vc["erode"] == ero)
                & (vc["roi_group"] == "B_GM")
            ].sort_values("hist_rank")
            for ym in ("post_V_ratio", "V_ratio", "excess_tr_CDMDtoC2"):
                rho, pval, pmeth, nperm = spearman_perm_test(sub["hist_rank"].values, sub[ym].values)
                rows.append(make_row(
                    "H2_voronoi_vs_histrank", f"GroupB_{ym}_vs_rank", "CDMD_real_ses01_vs_C2", mode,
                    f"Group_B_GM_all_{len(sub)}ROI", ero,
                    "hist_rank", ym, len(sub), "spearman_rho",
                    rho, pval, pmeth,
                    "y_min", float(sub[ym].min()),
                    "y_max", float(sub[ym].max()),
                    "y_span", float(sub[ym].max() - sub[ym].min()),
                    f"n_perm={nperm}",
                ))
            # Non-myelinated GM subset check for post_V_ratio & excess_tr
            sub_nm = sub[sub["roi_name"].isin(NONMYEL_GM_ROIS)].sort_values("hist_rank")
            for ym in ("post_V_ratio", "excess_tr_CDMDtoC2"):
                rho, pval, pmeth, nperm = spearman_perm_test(sub_nm["hist_rank"].values, sub_nm[ym].values)
                rows.append(make_row(
                    "H2_voronoi_vs_histrank", f"Sensitivity_nonmyel_{ym}_vs_rank", "CDMD_real_ses01_vs_C2", mode,
                    f"Group_B_nonmyelinated_{len(sub_nm)}ROI", ero,
                    "hist_rank", ym, len(sub_nm), "spearman_rho",
                    rho, pval, pmeth,
                    "y_min", float(sub_nm[ym].min()),
                    "y_max", float(sub_nm[ym].max()),
                    "y_span", float(sub_nm[ym].max() - sub_nm[ym].min()),
                    f"n_perm={nperm}",
                ))

    # -----------------------------------------------------------------------
    # H2 Anti-Circularity: Split-half & Cross-session Neuropil_5D phi_soma vs Voronoi_MADI
    # -----------------------------------------------------------------------
    noncirc_pairs = [
        ("H2_anticirc_splithalf", "splithalf_N5D_sub1to7_vs_MADI_sub8to14", "CDMD_real_ses01_sub1to7", "CDMD_real_ses01_sub8to14"),
        ("H2_anticirc_splithalf", "splithalf_swapped_N5D_sub8to14_vs_MADI_sub1to7", "CDMD_real_ses01_sub8to14", "CDMD_real_ses01_sub1to7"),
        ("H2_anticirc_crosssession", "crosssess_N5D_ses01_1to7_vs_MADI_ses02", "CDMD_real_ses01_sub1to7", "CDMD_real_ses02"),
        ("H2_anticirc_crosssession", "crosssess_swapped_N5D_ses02_vs_MADI_ses01_1to7", "CDMD_real_ses02", "CDMD_real_ses01_sub1to7"),
    ]
    for fam, subtest_lbl, ds_phi, ds_madi in noncirc_pairs:
        for mode in ("B2_shared", "a_fixed", "a_profiled"):
            for ero in (0, 1):
                a = n5_sum[
                    (n5_sum["dataset"] == ds_phi)
                    & (n5_sum["mode"] == mode)
                    & (n5_sum["erode"] == ero)
                    & (n5_sum["roi_group"] == "B_GM")
                ]
                b = vc[
                    (vc["cdmd_group"] == ds_madi)
                    & (vc["mode"] == mode)
                    & (vc["erode"] == ero)
                    & (vc["roi_group"] == "B_GM")
                ]
                m = a.merge(b, on=["roi_name", "hist_rank", "roi_group", "erode"]).sort_values("hist_rank")
                for ym in ("post_V_ratio", "excess_tr_CDMDtoC2"):
                    rho, pval, pmeth, nperm = spearman_perm_test(m["phi_soma_mean"].values, m[ym].values)
                    rows.append(make_row(
                        fam, f"{subtest_lbl}_{ym}", f"{ds_phi}__vs__{ds_madi}", mode,
                        f"Group_B_GM_all_{len(m)}ROI", ero,
                        f"phi_soma_mean({ds_phi})", ym, len(m), "spearman_rho",
                        rho, pval, pmeth,
                        "x_min", float(m["phi_soma_mean"].min()),
                        "x_max", float(m["phi_soma_mean"].max()),
                        "n_perm", float(nperm),
                        "Non-circular independent sample/session pairing",
                    ))
                # Also non-myelinated subset
                m_nm = m[m["roi_name"].isin(NONMYEL_GM_ROIS)].sort_values("hist_rank")
                rho_nm, p_nm, pm_nm, np_nm = spearman_perm_test(m_nm["phi_soma_mean"].values, m_nm["post_V_ratio"].values)
                rows.append(make_row(
                    fam, f"{subtest_lbl}_nonmyel_post_V_ratio", f"{ds_phi}__vs__{ds_madi}", mode,
                    f"Group_B_nonmyelinated_{len(m_nm)}ROI", ero,
                    f"phi_soma_mean({ds_phi})", "post_V_ratio", len(m_nm), "spearman_rho",
                    rho_nm, p_nm, pm_nm,
                    "x_min", float(m_nm["phi_soma_mean"].min()),
                    "x_max", float(m_nm["phi_soma_mean"].max()),
                    "n_perm", float(np_nm),
                    "Non-circular, non-myelinated cortical+cerebellar GM",
                ))

    # -----------------------------------------------------------------------
    # H3: Within-CDMD Fixed-TE beta, Voronoi dchi2, model-free S49/S19
    # -----------------------------------------------------------------------
    h3_metrics = [
        ("subj_beta_median", "P1.2_subj_median_beta_hat"),
        ("cohort_med_beta_hat", "P1.2_cohort_median_beta_hat"),
        ("cohort_med_dchi2_A8_minus_sep", "Voronoi_dchi2_A8_minus_sep_cohort"),
        ("subj_dchi2_A8_minus_sep_median", "Voronoi_dchi2_A8_minus_sep_subjmed"),
        ("cohort_med_S49_over_S19_b4250", "model_free_S49_over_S19_b4250"),
    ]
    for ero in (0, 1):
        sub_all = cb_sum[(cb_sum["group"] == "real_ses01") & (cb_sum["erode"] == ero)].sort_values("hist_rank")
        sub_gm = sub_all[sub_all["roi_group"] == "B_GM"].sort_values("hist_rank")
        sub_wm = sub_all[sub_all["roi_group"] == "A_WM"].sort_values("hist_rank")

        for col_m, lbl_m in h3_metrics:
            # vs hist_rank (Group B GM & All ROIs)
            for subset_lbl, df_u in [(f"Group_B_GM_all_{len(sub_gm)}ROI", sub_gm), (f"All_{len(sub_all)}_ROIs", sub_all)]:
                rho, pval, pmeth, nperm = spearman_perm_test(df_u["hist_rank"].values, df_u[col_m].values)
                rows.append(make_row(
                    "H3_within_cdmd_vs_histrank", f"{lbl_m}_vs_rank", "CDMD_real_ses01", "within_CDMD",
                    subset_lbl, ero, "hist_rank", col_m, len(df_u), "spearman_rho",
                    rho, pval, pmeth,
                    "y_min", float(df_u[col_m].min()),
                    "y_max", float(df_u[col_m].max()),
                    "n_perm", float(nperm),
                    f"Within-CDMD vs hist_rank; n_perm={nperm}",
                ))

            # WM vs GM separation (Mann-Whitney U exact)
            u_stat, u_pval = mannwhitneyu(sub_wm[col_m].values, sub_gm[col_m].values, alternative="two-sided", method="exact")
            rows.append(make_row(
                "H3_wm_vs_gm_separation", f"{lbl_m}_WM_vs_GM", "CDMD_real_ses01", "within_CDMD",
                f"GroupA_{len(sub_wm)}vsGroupB_{len(sub_gm)}", ero,
                "roi_group(A_WM_vs_B_GM)", col_m, len(sub_all), "mannwhitney_u",
                float(u_stat), float(u_pval), "mannwhitney_exact",
                "median_A_WM", float(np.median(sub_wm[col_m].values)),
                "median_B_GM", float(np.median(sub_gm[col_m].values)),
                "diff_GM_minus_WM", float(np.median(sub_gm[col_m].values) - np.median(sub_wm[col_m].values)),
                "WM vs GM separation test",
            ))

            # vs Cross-session Neuropil_5D phi_soma (ses01 H3 vs ses02 N5D B2_shared)
            n5_s2 = n5_sum[(n5_sum["dataset"] == "CDMD_real_ses02") & (n5_sum["mode"] == "B2_shared") & (n5_sum["erode"] == ero)]
            m_all = sub_all.merge(n5_s2[["roi_name", "phi_soma_mean"]], on="roi_name")
            m_gm = m_all[m_all["roi_group"] == "B_GM"]
            for subset_lbl, df_u in [(f"Group_B_GM_all_{len(m_gm)}ROI", m_gm), (f"All_{len(m_all)}_ROIs", m_all)]:
                rho, pval, pmeth, nperm = spearman_perm_test(df_u["phi_soma_mean"].values, df_u[col_m].values)
                rows.append(make_row(
                    "H3_within_cdmd_vs_crosssession_phi", f"{lbl_m}_vs_ses02_phi", "CDMD_ses01_H3_vs_ses02_N5D", "B2_shared",
                    subset_lbl, ero, "phi_soma_mean(real_ses02)", col_m, len(df_u), "spearman_rho",
                    rho, pval, pmeth,
                    "x_min", float(df_u["phi_soma_mean"].min()),
                    "x_max", float(df_u["phi_soma_mean"].max()),
                    "n_perm", float(nperm),
                    f"Cross-session ses-01 H3 vs ses-02 N5D; n_perm={nperm}",
                ))

        # Also split-half within ses01: sub8to14 H3 (from cdmd_within_beta_subjects) vs sub1to7 N5D phi_soma
        cb_s814 = cb_sub[
            (cb_sub["group"] == "real_ses01")
            & (cb_sub["subject"].isin([f"sub-{i:03d}" for i in range(8, 15)]))
            & (cb_sub["erode"] == ero)
            & (cb_sub["n_vox"] >= 20)
        ].groupby(["roi_name", "hist_rank", "roi_group"], as_index=False)[
            ["beta_hat", "dchi2_A8_minus_sep", "model_free_S49_over_S19_b4250"]
        ].median()
        n5_s17 = n5_sum[(n5_sum["dataset"] == "CDMD_real_ses01_sub1to7") & (n5_sum["mode"] == "B2_shared") & (n5_sum["erode"] == ero)]
        m_sh = cb_s814.merge(n5_s17[["roi_name", "phi_soma_mean"]], on="roi_name")
        m_sh_gm = m_sh[m_sh["roi_group"] == "B_GM"]
        for col_m in ("beta_hat", "dchi2_A8_minus_sep", "model_free_S49_over_S19_b4250"):
            for subset_lbl, df_u in [(f"Group_B_GM_all_{len(m_sh_gm)}ROI", m_sh_gm), (f"All_{len(m_sh)}_ROIs", m_sh)]:
                rho, pval, pmeth, nperm = spearman_perm_test(df_u["phi_soma_mean"].values, df_u[col_m].values)
                rows.append(make_row(
                    "H3_within_cdmd_vs_crosssession_phi", f"splithalf_{col_m}_sub8to14_vs_sub1to7_phi",
                    "CDMD_ses01_sub8to14_vs_sub1to7", "B2_shared",
                    subset_lbl, ero, "phi_soma_mean(sub1to7)", col_m, len(df_u), "spearman_rho",
                    rho, pval, pmeth,
                    "x_min", float(df_u["phi_soma_mean"].min()),
                    "x_max", float(df_u["phi_soma_mean"].max()),
                    "n_perm", float(nperm),
                    "Split-half non-circular within-CDMD test",
                ))

    # -----------------------------------------------------------------------
    # Test-Retest Reproducibility (sub-001..007, ses-01 vs ses-02)
    # -----------------------------------------------------------------------
    rescan_subs = [f"sub-{i:03d}" for i in range(1, 8)]
    trt_params = ["phi_soma_mean", "R_s_mean", "kappa_m_mean", "v_i_mean", "D_i_mean"]

    for mode in ("B2_shared", "a_fixed", "a_profiled"):
        s1 = n5_sub[(n5_sub["session"] == "real_ses01") & (n5_sub["subject"].isin(rescan_subs)) & (n5_sub["mode"] == mode)]
        s2 = n5_sub[(n5_sub["session"] == "real_ses02") & (n5_sub["subject"].isin(rescan_subs)) & (n5_sub["mode"] == mode)]
        m_trt = s1.merge(s2, on=["subject", "roi_name", "hist_rank", "roi_group", "erode", "mode"], suffixes=("_1", "_2"))

        for ero in (0, 1):
            for subset_lbl, sub_df in [
                ("All_ROIs_pooled", m_trt[m_trt["erode"] == ero]),
                ("Group_B_GM_pooled", m_trt[(m_trt["erode"] == ero) & (m_trt["roi_group"] == "B_GM")]),
            ]:
                for p in trt_params:
                    x, y = sub_df[f"{p}_1"].values, sub_df[f"{p}_2"].values
                    icc, icc_p, wsd, wcv = icc_3_1_with_p(x, y)
                    rho_s, _, _, _ = spearman_perm_test(x, y)
                    rows.append(make_row(
                        "TestRetest_pooled", f"TRT_{p}", "CDMD_rescan_sub1to7", mode,
                        subset_lbl, ero, f"{p}_ses01", f"{p}_ses02", len(sub_df), "ICC_3_1",
                        icc, icc_p, "icc_F_test",
                        "wCV", wcv, "wSD", wsd, "spearman_rho", rho_s,
                        f"7 subjects pooled across ROIs (n_pairs={len(sub_df)})",
                    ))

            # Per-ROI test-retest (all 5 params for B2_shared; phi_soma_mean for a_fixed/a_profiled)
            params_roi = trt_params if mode == "B2_shared" else ["phi_soma_mean"]
            sub_ero = m_trt[m_trt["erode"] == ero]
            for rname in [r for r in ROI_ORDER_12 if r in sub_ero["roi_name"].values]:
                rdf = sub_ero[sub_ero["roi_name"] == rname]
                for p in params_roi:
                    x, y = rdf[f"{p}_1"].values, rdf[f"{p}_2"].values
                    icc, icc_p, wsd, wcv = icc_3_1_with_p(x, y)
                    rho_s, rho_p, _, _ = spearman_perm_test(x, y)
                    rows.append(make_row(
                        "TestRetest_per_roi", f"TRT_roi_{p}", "CDMD_rescan_sub1to7", mode,
                        rname, ero, f"{p}_ses01", f"{p}_ses02", len(rdf), "ICC_3_1",
                        icc, icc_p, "icc_F_test",
                        "wCV", wcv, "wSD", wsd, "spearman_rho", rho_s,
                        f"Per-ROI 7 rescan subjects; spearman_p={rho_p:.4f}",
                    ))

    # -----------------------------------------------------------------------
    # Rician / SNR Control Summary (part-real vs mag_raw vs mag_rice)
    # -----------------------------------------------------------------------
    for ero in (0, 1):
        # SNR and sigma_b0 summary across ROIs
        for grp_lbl in ("real_ses01", "mag_raw_ses01", "mag_rice_ses01"):
            qc_sub = cd_qc[(cd_qc["group"] == grp_lbl) & (cd_qc["erode"] == ero)]
            rows.append(make_row(
                "Rician_SNR_control", f"SNR_b0_{grp_lbl}", f"CDMD_{grp_lbl}", "qc",
                f"All_{len(qc_sub)}_ROIs", ero, "roi_name", "median_b0_snr", len(qc_sub),
                "median_snr_b0", float(qc_sub["median_b0_snr"].median()), 1.0, "descriptive",
                "min_snr_b0", float(qc_sub["median_b0_snr"].min()),
                "max_snr_b0", float(qc_sub["median_b0_snr"].max()),
                "median_b0sd_norm", float(qc_sub["median_b0sd_norm"].median()),
                "ROI median SNR_b0 and normalized b0 SD across 14 paired subjects",
            ))

        # Neuropil_5D phi_soma deltas
        for mode in ("B2_shared", "a_fixed", "a_profiled"):
            d_real = n5_sum[(n5_sum["dataset"] == "CDMD_real_ses01") & (n5_sum["mode"] == mode) & (n5_sum["erode"] == ero)].set_index("roi_name")
            d_raw = n5_sum[(n5_sum["dataset"] == "CDMD_mag_raw_ses01") & (n5_sum["mode"] == mode) & (n5_sum["erode"] == ero)].set_index("roi_name")
            d_rice = n5_sum[(n5_sum["dataset"] == "CDMD_mag_rice_ses01") & (n5_sum["mode"] == mode) & (n5_sum["erode"] == ero)].set_index("roi_name")
            common = [r for r in ROI_ORDER_12 if r in d_real.index and r in d_raw.index and r in d_rice.index]
            for lbl, a_df, b_df in [
                ("part_real_vs_mag_raw", d_real, d_raw),
                ("mag_rice_vs_mag_raw", d_rice, d_raw),
                ("part_real_vs_mag_rice", d_real, d_rice),
            ]:
                diff = a_df.loc[common, "phi_soma_mean"].values - b_df.loc[common, "phi_soma_mean"].values
                abs_d = np.abs(diff)
                pval, pmeth, _ = paired_signflip_perm_p(diff)
                rows.append(make_row(
                    "Rician_SNR_control", f"delta_phi_soma_{lbl}", f"CDMD_{lbl}", mode,
                    f"All_{len(common)}_ROIs", ero, lbl, "abs_delta_phi_soma", len(common),
                    "median_abs_delta", float(np.median(abs_d)), pval, pmeth,
                    "max_abs_delta", float(np.max(abs_d)),
                    "median_signed_delta", float(np.median(diff)),
                    "iqr_abs_delta", float(np.percentile(abs_d, 75) - np.percentile(abs_d, 25)),
                    f"Max ROI: {common[int(np.argmax(abs_d))]}",
                ))

        # Voronoi_MADI post_V_ratio deltas
        for mode in ("B2_shared", "a_fixed", "B2_4block", "a_profiled"):
            v_real = vc[(vc["cdmd_group"] == "CDMD_real_ses01") & (vc["mode"] == mode) & (vc["erode"] == ero)].set_index("roi_name")
            v_rice = vc[(vc["cdmd_group"] == "CDMD_mag_rice_ses01") & (vc["mode"] == mode) & (vc["erode"] == ero)].set_index("roi_name")
            v_raw = vc_mag_raw[(vc_mag_raw["mode"] == mode) & (vc_mag_raw["erode"] == ero)].set_index("roi_name")
            common = [r for r in ROI_ORDER_12 if r in v_real.index and r in v_raw.index and r in v_rice.index]
            for lbl, a_df, b_df in [
                ("part_real_vs_mag_raw", v_real, v_raw),
                ("mag_rice_vs_mag_raw", v_rice, v_raw),
                ("part_real_vs_mag_rice", v_real, v_rice),
            ]:
                diff = a_df.loc[common, "post_V_ratio"].values - b_df.loc[common, "post_V_ratio"].values
                abs_d = np.abs(diff)
                pval, pmeth, _ = paired_signflip_perm_p(diff)
                rows.append(make_row(
                    "Rician_SNR_control", f"delta_post_V_ratio_{lbl}", f"CDMD_{lbl}_vs_C2", mode,
                    f"All_{len(common)}_ROIs", ero, lbl, "abs_delta_post_V_ratio", len(common),
                    "median_abs_delta", float(np.median(abs_d)), pval, pmeth,
                    "max_abs_delta", float(np.max(abs_d)),
                    "median_signed_delta", float(np.median(diff)),
                    "iqr_abs_delta", float(np.percentile(abs_d, 75) - np.percentile(abs_d, 25)),
                    f"Max ROI: {common[int(np.argmax(abs_d))]}",
                ))

    # -----------------------------------------------------------------------
    # Erosion Sensitivity Summary (e0 vs e1 vs e2)
    # -----------------------------------------------------------------------
    for ds_n5, ds_vc in [("CDMD_real_ses01", "CDMD_real_ses01"), ("C2_sub01", "CDMD_real_ses01")]:
        for e_hi, e_lo in [(1, 0), (2, 0), (2, 1)]:
            elbl = f"e{e_hi}_vs_e{e_lo}"
            sub_hi = n5_sum[(n5_sum["dataset"] == ds_n5) & (n5_sum["mode"] == "B2_shared") & (n5_sum["erode"] == e_hi)].set_index("roi_name")
            sub_lo = n5_sum[(n5_sum["dataset"] == ds_n5) & (n5_sum["mode"] == "B2_shared") & (n5_sum["erode"] == e_lo)].set_index("roi_name")
            common = [r for r in ROI_ORDER_12 if r in sub_hi.index and r in sub_lo.index]
            for metric, metric_lbl in [("phi_soma_mean", "phi_soma"), ("adc_median_1e3", "ADC_1e3")]:
                diff = sub_hi.loc[common, metric].values - sub_lo.loc[common, metric].values
                pval, pmeth, _ = paired_signflip_perm_p(diff)
                rows.append(make_row(
                    "Erosion_sensitivity", f"erosion_shift_{metric_lbl}", ds_n5, "B2_shared",
                    f"All_{len(common)}_ROIs", elbl, f"e{e_lo}", f"e{e_hi}", len(common),
                    "median_signed_shift", float(np.median(diff)), pval, pmeth,
                    "max_abs_shift", float(np.max(np.abs(diff))),
                    "min_signed_shift", float(np.min(diff)),
                    "max_signed_shift", float(np.max(diff)),
                    f"Max |shift| ROI: {common[int(np.argmax(np.abs(diff)))]}",
                ))
        # post_V_ratio erosion shift (shared cross-window)
        for e_hi, e_lo in [(1, 0), (2, 0), (2, 1)]:
            elbl = f"e{e_hi}_vs_e{e_lo}"
            v_hi = vc[(vc["cdmd_group"] == "CDMD_real_ses01") & (vc["mode"] == "B2_shared") & (vc["erode"] == e_hi)].set_index("roi_name")
            v_lo = vc[(vc["cdmd_group"] == "CDMD_real_ses01") & (vc["mode"] == "B2_shared") & (vc["erode"] == e_lo)].set_index("roi_name")
            common = [r for r in ROI_ORDER_12 if r in v_hi.index and r in v_lo.index]
            diff = v_hi.loc[common, "post_V_ratio"].values - v_lo.loc[common, "post_V_ratio"].values
            pval, pmeth, _ = paired_signflip_perm_p(diff)
            rows.append(make_row(
                "Erosion_sensitivity", "erosion_shift_post_V_ratio", "CDMD_real_ses01_vs_C2", "B2_shared",
                f"All_{len(common)}_ROIs", elbl, f"e{e_lo}", f"e{e_hi}", len(common),
                "median_signed_shift", float(np.median(diff)), pval, pmeth,
                "max_abs_shift", float(np.max(np.abs(diff))),
                "min_signed_shift", float(np.min(diff)),
                "max_signed_shift", float(np.max(diff)),
                f"Max |shift| ROI: {common[int(np.argmax(np.abs(diff)))]}",
            ))

    df = pd.DataFrame(rows)
    assert int(df.isna().sum().sum()) == 0, f"NaNs detected in statistical_tests_summary: {df.isna().sum()}"
    return df


# --------------------------------------------------------------------------- Styling
def set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
        "figure.titlesize": 12.5,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": ":",
        "savefig.dpi": 300,
    })


# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_VERM = "#D55E00"
C_ORANGE = "#E69F00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_DARK = "#222222"
C_GREY = "#7F7F7F"


# --------------------------------------------------------------------------- Figure 1
def make_fig1(
    n5_sum: pd.DataFrame,
    vc: pd.DataFrame,
    cb_sum: pd.DataFrame,
    stats_df: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(
        3, 1, figsize=(13.8, 11.2), sharex=True,
        gridspec_kw={"height_ratios": [1.12, 1.0, 1.0], "hspace": 0.16},
    )
    x = np.arange(1, 13, dtype=np.float64)

    # Background zones & dividers across all 3 panels
    for ax in axes:
        ax.axvspan(0.5, 3.5, color="#ECECEC", alpha=0.65, zorder=0)
        ax.axvspan(3.5, 7.5, color="#FFF3E0", alpha=0.45, zorder=0)
        ax.axvspan(7.5, 12.5, color="#E3F2FD", alpha=0.45, zorder=0)
        ax.axvline(3.5, color="#666666", ls="--", lw=1.0, zorder=1)
        ax.axvline(7.5, color="#666666", ls="--", lw=1.0, zorder=1)
        ax.set_xlim(0.45, 12.55)

    # Top banners on Panel A
    ax1 = axes[0]
    ax1.text(2.0, 0.725, "Group A: Coherent WM\n(Isotropic-Neurite Trap)", ha="center", va="top",
             fontsize=8.8, fontweight="bold", color="#444444",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F5F5F5", ec="#BBBBBB", lw=0.8))
    ax1.text(5.5, 0.725, "Group B₁: Subcortical GM\n(Myelinated Nuclei)", ha="center", va="top",
             fontsize=8.8, fontweight="bold", color="#8D4E00",
             bbox=dict(boxstyle="round,pad=0.22", fc="#FFF8EE", ec="#E0B070", lw=0.8))
    ax1.text(10.0, 0.725, "Group B₂: Neocortex & Cerebellum\n(Non-Myelinated Cytoarchitectonic Ladder)", ha="center", va="top",
             fontsize=8.8, fontweight="bold", color="#004C7A",
             bbox=dict(boxstyle="round,pad=0.22", fc="#EEF7FF", ec="#7BB4DC", lw=0.8))

    # --- Panel A: Neuropil_5D phi_soma +/- SD (B2_shared, e0 & e1) ---
    cd_e0 = n5_sum[(n5_sum["dataset"] == "CDMD_real_ses01") & (n5_sum["mode"] == "B2_shared") & (n5_sum["erode"] == 0)].set_index("roi_name")
    cd_e1 = n5_sum[(n5_sum["dataset"] == "CDMD_real_ses01") & (n5_sum["mode"] == "B2_shared") & (n5_sum["erode"] == 1)].set_index("roi_name")
    c2_e0 = n5_sum[(n5_sum["dataset"] == "C2_sub01") & (n5_sum["mode"] == "B2_shared") & (n5_sum["erode"] == 0)].set_index("roi_name")
    c2_e1 = n5_sum[(n5_sum["dataset"] == "C2_sub01") & (n5_sum["mode"] == "B2_shared") & (n5_sum["erode"] == 1)].set_index("roi_name")

    offsets = [-0.21, -0.07, 0.07, 0.21]
    series_a = [
        ("CDMD ses-01 (n=14, e0)", cd_e0, offsets[0], C_BLUE, "o", "full"),
        ("CDMD ses-01 (n=14, e1)", cd_e1, offsets[1], C_SKY, "D", "none"),
        ("C2 sub-01 (e0)", c2_e0, offsets[2], C_VERM, "s", "full"),
        ("C2 sub-01 (e1)", c2_e1, offsets[3], C_ORANGE, "^", "none"),
    ]
    for label, df_s, dx, col, mk, fstyle in series_a:
        xs, ys, es = [], [], []
        for idx_r, rname in enumerate(ROI_ORDER_12, start=1):
            if rname in df_s.index:
                xs.append(idx_r + dx)
                ys.append(float(df_s.loc[rname, "phi_soma_mean"]))
                es.append(float(df_s.loc[rname, "phi_soma_sd"]))
        mfc = col if fstyle == "full" else "white"
        ax1.errorbar(
            xs, ys, yerr=es, fmt=mk, color=col, mfc=mfc, mec=col, mew=1.4,
            ms=6.0, lw=1.3, capsize=2.5, label=label, zorder=4,
        )

    # Annotate posterior-to-prior SD contraction cleanly in a bottom strip
    ax1.axhline(0.055, color="#DDDDDD", lw=0.7, ls="-", zorder=1)
    ax1.text(0.55, 0.068, "CDMD c = post/prior SD:", ha="left", va="bottom", fontsize=7.4, fontweight="bold", color="#333333")
    for idx_r, rname in enumerate(ROI_ORDER_12, start=1):
        c_txt = f"{cd_e0.loc[rname, 'phi_soma_sd_over_prior_sd']:.2f}"
        ax1.text(idx_r, 0.015, c_txt, ha="center", va="center", fontsize=7.5, color=C_BLUE, fontweight="bold")

    # Annotation box for H1 stats
    r_cd = stats_df[(stats_df["test_family"] == "H1_neuropil5d_vs_histrank") & (stats_df["subtest"] == "Sensitivity_nonmyelinated_GM") & (stats_df["dataset"] == "CDMD_real_ses01") & (stats_df["mode"] == "B2_shared") & (stats_df["erode"] == "0")].iloc[0]
    r_all = stats_df[(stats_df["test_family"] == "H1_neuropil5d_vs_histrank") & (stats_df["subtest"] == "GroupB_all_GM") & (stats_df["dataset"] == "CDMD_real_ses01") & (stats_df["mode"] == "B2_shared") & (stats_df["erode"] == "0")].iloc[0]
    ax1.text(
        8.05, 0.565,
        f"Group B all GM (e0): $\\rho_S = {r_all['estimate']:+.3f}$ ($p = {r_all['p_value']:.3f}$)\n"
        f"Group B₂ non-myel. (e0, CDMD & C2): $\\rho_S = {r_cd['estimate']:+.3f}$ ($p = {r_cd['p_value']:.4f}$)",
        ha="left", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", alpha=0.92),
    )

    ax1.set_ylim(-0.04, 0.75)
    ax1.set_ylabel("Neuropil_5D $\\hat{\\phi}_{\\mathrm{soma}}$\n(mean $\\pm$ post. SD)")
    ax1.set_title("A. Neuropil_5D Cytoarchitectonic Recovery (B2_shared, e0 & e1)", loc="left", pad=6)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.80), ncol=2, frameon=True, framealpha=0.92)

    # --- Panel B: Voronoi_MADI cross-window post_V_ratio ---
    ax2 = axes[1]
    ax2.axhline(1.0, color=C_DARK, ls="--", lw=1.3, zorder=2, label="Full invariance ($V_{\\mathrm{C2}} / V_{\\mathrm{CDMD}} = 1.0$)")
    ax2.axhspan(0.48, 0.58, color=C_TEAL, alpha=0.14, zorder=1, label="Sobol healthy-GM band [0.48, 0.58]")

    vc_c = vc[vc["cdmd_group"] == "CDMD_real_ses01"]
    madi_specs = [
        ("B2_shared (e0)", "B2_shared", 0, -0.22, C_BLUE, "o", "full"),
        ("B2_shared (e1)", "B2_shared", 1, -0.09, C_BLUE, "o", "none"),
        ("a_fixed (e0)", "a_fixed", 0, 0.04, C_TEAL, "s", "full"),
        ("a_fixed (e1)", "a_fixed", 1, 0.14, C_TEAL, "s", "none"),
        ("a_profiled (e0)", "a_profiled", 0, 0.24, C_VERM, "^", "full"),
        ("a_profiled (e1)", "a_profiled", 1, 0.32, C_VERM, "^", "none"),
    ]
    for lbl, mname, ero, dx, col, mk, fstyle in madi_specs:
        sub_m = vc_c[(vc_c["mode"] == mname) & (vc_c["erode"] == ero)].set_index("roi_name")
        xs, ys = [], []
        for idx_r, rname in enumerate(ROI_ORDER_12, start=1):
            if rname in sub_m.index:
                xs.append(idx_r + dx)
                ys.append(float(sub_m.loc[rname, "post_V_ratio"]))
        mfc = col if fstyle == "full" else "white"
        ax2.plot(xs, ys, ls="none", marker=mk, color=col, mfc=mfc, mec=col, mew=1.3, ms=5.6, label=lbl, zorder=4)

    r_h2_0 = stats_df[(stats_df["test_family"] == "H2_voronoi_vs_histrank") & (stats_df["subtest"] == "GroupB_post_V_ratio_vs_rank") & (stats_df["mode"] == "B2_shared") & (stats_df["erode"] == "0")].iloc[0]
    r_h2_1 = stats_df[(stats_df["test_family"] == "H2_voronoi_vs_histrank") & (stats_df["subtest"] == "GroupB_post_V_ratio_vs_rank") & (stats_df["mode"] == "B2_shared") & (stats_df["erode"] == "1")].iloc[0]
    ax2.text(
        6.15, 0.88,
        f"Group B post_$V_{{\\mathrm{{ratio}}}}$ vs. hist_rank (B2_shared):\n"
        f"  e0 (9 ROIs): $\\rho_S = {r_h2_0['estimate']:+.3f}$ ($p = {r_h2_0['p_value']:.3f}$)\n"
        f"  e1 (8 ROIs): $\\rho_S = {r_h2_1['estimate']:+.3f}$ ($p = {r_h2_1['p_value']:.4f}$)\n"
        f"All healthy ROIs remain $\\leq 0.583$ (plateau $< 0.65$)",
        ha="left", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", alpha=0.92),
    )

    ax2.set_ylim(0.35, 1.07)
    ax2.set_ylabel("Voronoi_MADI\npost_$V_{\\mathrm{ratio}}$ ($V_{\\mathrm{C2}}/V_{\\mathrm{CDMD}}$)")
    ax2.set_title("B. Cross-Window Voronoi_MADI Volume Ratio (CDMD ses-01 vs. C2 sub-01)", loc="left", pad=6)
    ax2.legend(loc="upper left", ncol=3, frameon=True, framealpha=0.92, fontsize=7.8)

    # --- Panel C: Within-CDMD Fixed-TE beta_hat + model-free S49/S19 ---
    ax3 = axes[2]
    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)

    cb0 = cb_sum[(cb_sum["group"] == "real_ses01") & (cb_sum["erode"] == 0)].set_index("roi_name")
    cb1 = cb_sum[(cb_sum["group"] == "real_ses01") & (cb_sum["erode"] == 1)].set_index("roi_name")

    ax3.axhline(0.0, color=C_BLUE, ls="--", lw=1.0, alpha=0.6, zorder=1)
    ax3_r.axhline(1.0, color=C_VERM, ls=":", lw=1.0, alpha=0.6, zorder=1)

    for ero, df_c, dx, fstyle, lbl_b, lbl_s in [
        (0, cb0, -0.15, "full", "P1.2 $\\hat{\\beta}$ median±IQR (e0)", "$S_{49}/S_{19}$ at $b=4250$ (e0)"),
        (1, cb1, -0.02, "none", "P1.2 $\\hat{\\beta}$ median±IQR (e1)", "$S_{49}/S_{19}$ at $b=4250$ (e1)"),
    ]:
        xs_b, ys_b, lo_b, hi_b = [], [], [], []
        xs_s, ys_s = [], []
        for idx_r, rname in enumerate(ROI_ORDER_12, start=1):
            if rname in df_c.index:
                med = float(df_c.loc[rname, "subj_beta_median"])
                q25 = float(df_c.loc[rname, "subj_beta_q25"])
                q75 = float(df_c.loc[rname, "subj_beta_q75"])
                xs_b.append(idx_r + dx)
                ys_b.append(med)
                lo_b.append(max(0.0, med - q25))
                hi_b.append(max(0.0, q75 - med))
                xs_s.append(idx_r + dx + 0.22)
                ys_s.append(float(df_c.loc[rname, "cohort_med_S49_over_S19_b4250"]))
        mfc_b = C_BLUE if fstyle == "full" else "white"
        mfc_s = C_VERM if fstyle == "full" else "white"
        ax3.errorbar(
            xs_b, ys_b, yerr=[lo_b, hi_b], fmt="o", color=C_BLUE, mfc=mfc_b, mec=C_BLUE,
            mew=1.4, ms=5.8, lw=1.3, capsize=2.5, label=lbl_b, zorder=4,
        )
        ax3_r.plot(
            xs_s, ys_s, ls="none", marker="D", color=C_VERM, mfc=mfc_s, mec=C_VERM,
            mew=1.4, ms=5.4, label=lbl_s, zorder=5,
        )

    ax3.set_ylim(-1.12, 0.85)
    ax3_r.set_ylim(0.79, 1.06)
    ax3.set_ylabel("Within-CDMD P1.2 $\\hat{\\beta}$\n(n=14 subj. median & IQR)", color=C_BLUE)
    ax3_r.set_ylabel("Model-free $S(\\Delta_{49},4250)/S(\\Delta_{19},4250)$", color=C_VERM)
    ax3.tick_params(axis="y", colors=C_BLUE)
    ax3_r.tick_params(axis="y", colors=C_VERM)

    # Combined legend for Panel C
    h_l, l_l = ax3.get_legend_handles_labels()
    h_r, l_r = ax3_r.get_legend_handles_labels()
    ax3.legend(h_l + h_r, l_l + l_r, loc="lower right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.8)

    r_wm_b = stats_df[(stats_df["test_family"] == "H3_wm_vs_gm_separation") & (stats_df["subtest"] == "P1.2_subj_median_beta_hat_WM_vs_GM") & (stats_df["erode"] == "0")].iloc[0]
    r_wm_s = stats_df[(stats_df["test_family"] == "H3_wm_vs_gm_separation") & (stats_df["subtest"] == "model_free_S49_over_S19_b4250_WM_vs_GM") & (stats_df["erode"] == "0")].iloc[0]
    ax3.text(
        3.65, 0.78,
        f"WM vs. GM separation (e0):\n"
        f"  $\\hat{{\\beta}}$: WM med $-0.60$ vs. GM $+0.00$ ($p = {r_wm_b['p_value']:.4f}$)\n"
        f"  $S_{{49}}/S_{{19}}$: WM med $0.979$ vs. GM $0.886$ ($p = {r_wm_s['p_value']:.4f}$)",
        ha="left", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", alpha=0.92),
    )

    ax3.set_title("C. Within-CDMD Fixed-TE (TE=77 ms) Time-Dependence: P1.2 $\\hat{\\beta}$ & Model-Free Ratio", loc="left", pad=6)
    ax3.set_xticks(x)
    ax3.set_xticklabels([ROI_SHORT[r] for r in ROI_ORDER_12], fontsize=8.3)
    ax3.set_xlabel("Locked 12-ROI Cytoarchitectonic Ladder (a priori hist_rank 1 $\\rightarrow$ 12)")

    fig.suptitle("Cytoarchitectonic & Cross-Window Transect Across 12 Locked Human Brain ROIs", y=0.985)
    fig.subplots_adjust(left=0.075, right=0.925, top=0.94, bottom=0.075)
    out_path = FIGURES_DIR / "fig1_cytoarchitectonic_transect.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  Saved {out_path.name}", flush=True)


# --------------------------------------------------------------------------- Figure 2
def make_fig2(sobol_df: pd.DataFrame, vc: pd.DataFrame) -> None:
    sob = sobol_df[sobol_df["mode"] == "B2_shared"].copy()
    vc_sub = vc[(vc["cdmd_group"] == "CDMD_real_ses01") & (vc["mode"] == "B2_shared") & (vc["erode"].isin([0, 1]))].copy()

    # Binned median and IQR of Sobol points in phi_soma bins of width 0.1
    bins = np.linspace(0.0, 1.0, 11)
    bc = 0.5 * (bins[:-1] + bins[1:])
    sob["bin"] = pd.cut(sob["phi_soma"], bins=bins, include_lowest=True)
    grp = sob.groupby("bin", observed=True)
    pvr_med = grp["post_V_ratio"].median().values
    pvr_q25 = grp["post_V_ratio"].quantile(0.25).values
    pvr_q75 = grp["post_V_ratio"].quantile(0.75).values

    exc_pos = sob.copy()
    exc_pos["exc_clip"] = np.maximum(exc_pos["excess_tr_CDMDtoC2"], 0.25)
    grp_e = exc_pos.groupby("bin", observed=True)
    exc_med = grp_e["exc_clip"].median().values
    exc_q25 = grp_e["exc_clip"].quantile(0.25).values
    exc_q75 = grp_e["exc_clip"].quantile(0.75).values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.0), gridspec_kw={"wspace": 0.24})

    for ax in (ax1, ax2):
        ax.axvspan(0.15, 0.45, color=C_TEAL, alpha=0.11, zorder=0, label="Healthy 2 mm GM span ($\\phi_{\\mathrm{soma}}\\in[0.15,0.45]$)")
        ax.axvspan(0.65, 1.02, color=C_VERM, alpha=0.11, zorder=0, label="Solid-glioma crossover ($\\phi_{\\mathrm{soma}}\\geq 0.65$)")
        ax.set_xlim(0.0, 1.01)
        ax.set_xlabel("Neuropil_5D $\\phi_{\\mathrm{soma}}$ (Sobol truth / human $\\hat{\\phi}_{\\mathrm{soma}}$)")

    # Panel A: post_V_ratio vs phi_soma
    ax1.scatter(sob["phi_soma"], sob["post_V_ratio"], s=10, color="#999999", alpha=0.22, edgecolors="none", zorder=1, label="Sobol 1,024-pt cloud")
    ax1.fill_between(bc, pvr_q25, pvr_q75, color=C_DARK, alpha=0.16, zorder=2, label="Sobol binned IQR")
    ax1.plot(bc, pvr_med, color=C_DARK, lw=2.0, zorder=3, label="Sobol binned median")
    ax1.axhline(1.0, color=C_DARK, ls="--", lw=1.2, zorder=2, label="Invariance ($V_{\\mathrm{ratio}} = 1.0$)")
    ax1.axhspan(0.48, 0.58, color=C_SKY, alpha=0.12, zorder=0)

    # Panel B: excess_tr_CDMDtoC2 vs phi_soma (log y)
    ax2.scatter(exc_pos["phi_soma"], exc_pos["exc_clip"], s=10, color="#999999", alpha=0.22, edgecolors="none", zorder=1)
    ax2.fill_between(bc, exc_q25, exc_q75, color=C_DARK, alpha=0.16, zorder=2)
    ax2.plot(bc, exc_med, color=C_DARK, lw=2.0, zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylim(0.22, 480.0)
    ax1.set_ylim(0.22, 1.48)

    # Plot human ROIs (e0 & e1) on both panels with e0->e1 arrows
    e0_df = vc_sub[vc_sub["erode"] == 0].set_index("roi_name")
    e1_df = vc_sub[vc_sub["erode"] == 1].set_index("roi_name")

    # Custom non-overlapping annotation offsets (dx, dy) in display points
    offsets_a = {
        "Brainstem": (18, 12),
        "Cerebellar_WM": (-26, 12),
        "Cerebral_WM": (12, 8),
        "Thalamus": (14, -12),
        "Putamen": (14, 6),
        "Hippocampus": (-16, -20),
        "Caudate": (10, -18),
        "Precentral_M1": (-22, 16),
        "Cortical_GM_Mean": (-28, -4),
        "Postcentral_S1": (-16, 22),
        "Pericalcarine_V1": (8, -18),
        "Cerebellar_Cortex": (10, 10),
    }
    offsets_b = {
        "Brainstem": (-18, 12),
        "Cerebellar_WM": (-22, 8),
        "Cerebral_WM": (10, -4),
        "Thalamus": (12, 8),
        "Putamen": (14, 4),
        "Hippocampus": (-20, -16),
        "Caudate": (12, -16),
        "Precentral_M1": (-24, -12),
        "Cortical_GM_Mean": (-26, -22),
        "Postcentral_S1": (14, -4),
        "Pericalcarine_V1": (10, 6),
        "Cerebellar_Cortex": (10, 8),
    }

    for rname in ROI_ORDER_12:
        if rname in WM_TRAP_ROIS:
            col, mk_e0, mk_e1, fill_e0, fill_e1, grp_tag = C_GREY, "^", "^", "none", "none", "WM / Thalamus trap"
        elif rname in SUBCORT_GM_ROIS:
            col, mk_e0, mk_e1, fill_e0, fill_e1, grp_tag = C_ORANGE, "s", "s", "full", "none", "Subcortical GM"
        else:
            col, mk_e0, mk_e1, fill_e0, fill_e1, grp_tag = C_BLUE, "o", "o", "full", "none", "Cortical + Cerebellar GM"

        x0 = float(e0_df.loc[rname, "neu_post_phi_soma_CDMD"])
        ya0 = float(e0_df.loc[rname, "post_V_ratio"])
        yb0 = float(e0_df.loc[rname, "excess_tr_CDMDtoC2"])

        for ax, y0, off_map in [(ax1, ya0, offsets_a), (ax2, yb0, offsets_b)]:
            mfc0 = col if fill_e0 == "full" else "white"
            ax.plot(x0, y0, marker=mk_e0, ms=7.2, color=col, mfc=mfc0, mec=col, mew=1.6, zorder=6)
            if rname in e1_df.index:
                x1 = float(e1_df.loc[rname, "neu_post_phi_soma_CDMD"])
                y1 = float(e1_df.loc[rname, "post_V_ratio"]) if ax is ax1 else float(e1_df.loc[rname, "excess_tr_CDMDtoC2"])
                mfc1 = col if fill_e1 == "full" else "white"
                ax.plot(x1, y1, marker=mk_e1, ms=5.8, color=col, mfc=mfc1, mec=col, mew=1.4, zorder=5)
                ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                            arrowprops=dict(arrowstyle="->", color=col, lw=1.0, alpha=0.75, shrinkA=3, shrinkB=3), zorder=4)
            dx_pt, dy_pt = off_map[rname]
            tcol = col if col != C_GREY else "#444444"
            ax.annotate(
                ROI_COMPACT[rname], xy=(x0, y0), xytext=(dx_pt, dy_pt),
                textcoords="offset points", fontsize=7.5, fontweight="bold", color=tcol,
                ha="left" if dx_pt >= 0 else "right", va="center",
                arrowprops=dict(arrowstyle="-", color=tcol, lw=0.6, alpha=0.55, shrinkA=0, shrinkB=3),
                zorder=7,
            )

    # Custom legend combining Sobol + Human overlay markers
    handles_1, labels_1 = ax1.get_legend_handles_labels()
    custom_h = [
        plt.Line2D([0], [0], marker="^", ls="none", color=C_GREY, mfc="white", mec=C_GREY, mew=1.6, ms=7, label="WM & Thalamus trap (e0$\\rightarrow$e1)"),
        plt.Line2D([0], [0], marker="s", ls="none", color=C_ORANGE, mfc=C_ORANGE, mec=C_ORANGE, ms=6.8, label="Subcortical GM (e0 filled $\\rightarrow$ e1 hollow)"),
        plt.Line2D([0], [0], marker="o", ls="none", color=C_BLUE, mfc=C_BLUE, mec=C_BLUE, ms=7.0, label="Cortical + Cerebellar GM (e0$\\rightarrow$e1)"),
    ]
    ax1.legend(handles=handles_1 + custom_h, loc="upper left", fontsize=7.5, frameon=True, framealpha=0.93, ncol=1)

    ax2.text(
        0.67, 290,
        "Neocortex (M1, cGM, S1, V1)\nlands on Sobol curve\n($\\Delta\\chi^2_{\\mathrm{tr}} \\approx 26\\text{--}49$);\nSubcortical/WM/CbCtx\nshow extra non-Voronoi\ntransfer residual",
        ha="left", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", alpha=0.92),
    )

    ax1.set_ylabel("Voronoi_MADI post_$V_{\\mathrm{ratio}}$ ($V_{\\mathrm{C2}}/V_{\\mathrm{CDMD}}$)")
    ax2.set_ylabel("Frozen Transfer Excess $\\Delta\\chi^2_{\\mathrm{tr}}$ (CDMD $\\rightarrow$ C2, log scale)")
    ax1.set_title("A. Volume Ratio vs. $\\phi_{\\mathrm{soma}}$ Phase Diagram", loc="left", pad=6)
    ax2.set_title("B. Cross-Window Transfer Excess vs. $\\phi_{\\mathrm{soma}}$", loc="left", pad=6)

    fig.suptitle("12-ROI Human Overlay on the 1,024-Point Sobol Phase Diagram (B2_shared)", y=0.98)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.88, bottom=0.11)
    out_path = FIGURES_DIR / "fig2_phase_diagram_overlay.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  Saved {out_path.name}", flush=True)


# --------------------------------------------------------------------------- Figure 3
def make_fig3(bt: pd.DataFrame, n5_sum: pd.DataFrame, vc: pd.DataFrame) -> None:
    b_cd = bt[(bt["dataset"] == "CDMD_real_ses01") & (bt["mode"] == "B2_shared")].copy()
    b_c2 = bt[(bt["dataset"] == "C2_sub01") & (bt["mode"] == "B2_shared")].copy()
    b_pair = b_cd.merge(b_c2, on=["curve_type", "curve_name", "mode", "bin_or_f"], suffixes=("_CDMD", "_C2"))
    b_pair["post_V_ratio"] = b_pair["madi_post_V_C2"] / b_pair["madi_post_V_CDMD"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.9), gridspec_kw={"wspace": 0.24})

    transect_styles = [
        ("cerebral_wm_gm", "Transect: Cerebral WM$\\leftrightarrow$GM", C_BLUE, "-", "o"),
        ("cerebellar_wm_gm", "Transect: Cerebellar WM$\\leftrightarrow$Ctx", C_TEAL, "-", "s"),
        ("cerebral_gm_csf", "Transect: Cerebral GM$\\leftrightarrow$CSF", C_SKY, "-", "^"),
        ("cerebellar_gm_csf", "Transect: Cereb. Ctx$\\leftrightarrow$CSF", C_PURPLE, "-", "D"),
    ]
    mix_styles = [
        ("mix_cerebral_wm_gm", "Synth. mix: Cerebral WM+GM", C_VERM, "--", "x"),
        ("mix_cerebellar_wm_gm", "Synth. mix: Cereb. WM+Ctx", C_ORANGE, "--", "+"),
        ("mix_gm_csf", "Synth. mix: cGM+CSF", C_DARK, "-.", "*"),
    ]

    # Panel A: (ADC, phi_soma) on CDMD_real_ses01
    for cname, lbl, col, ls, mk in transect_styles:
        sub = b_cd[(b_cd["curve_type"] == "transect") & (b_cd["curve_name"] == cname)].sort_values("bin_or_f")
        ax1.plot(sub["adc_median_1e3"], sub["neu_phi_soma_mean"], ls=ls, marker=mk, color=col, lw=2.0, ms=6.0, label=lbl, zorder=4)
        # Endpoint labels
        r_first, r_last = sub.iloc[0], sub.iloc[-1]
        dx1, dy1 = (0, -10)
        dx2, dy2 = (0, 8)
        if cname == "cerebral_gm_csf":
            dx1, dy1 = (10, -8)
            dx2, dy2 = (10, 6)
        elif cname == "cerebellar_wm_gm":
            dx2, dy2 = (12, 4)
        ax1.annotate(f"d={int(r_first['bin_or_f'])}", xy=(r_first["adc_median_1e3"], r_first["neu_phi_soma_mean"]),
                     xytext=(dx1, dy1), textcoords="offset points", fontsize=7.0, color=col, fontweight="bold", ha="center", va="center")
        ax1.annotate(f"d={int(r_last['bin_or_f'])}", xy=(r_last["adc_median_1e3"], r_last["neu_phi_soma_mean"]),
                     xytext=(dx2, dy2), textcoords="offset points", fontsize=7.0, color=col, fontweight="bold", ha="center", va="center")

    for cname, lbl, col, ls, mk in mix_styles:
        sub = b_cd[(b_cd["curve_type"] == "synthetic_mix") & (b_cd["curve_name"] == cname)].sort_values("bin_or_f")
        ax1.plot(sub["adc_median_1e3"], sub["neu_phi_soma_mean"], ls=ls, marker=mk, color=col, lw=1.7, ms=5.5, label=lbl, zorder=3)

    ax1.text(
        0.84, 0.45,
        "Linear mixing WM+GM\ncreates a spurious $\\hat{\\phi}_{\\mathrm{soma}}$\nbulge ($\\rightarrow 0.43$);\nGM+CSF shifts ADC $\\rightarrow 1.07$\nwith flat $\\hat{\\phi}_{\\mathrm{soma}} \\approx 0.20$",
        ha="left", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", alpha=0.92),
    )
    ax1.set_xlim(0.56, 1.11)
    ax1.set_ylim(0.04, 0.53)
    ax1.set_xlabel("Median $\\mathrm{ADC}_{b\\leq 1500}$ ($\\mu\\mathrm{m}^2/\\mathrm{ms}$)")
    ax1.set_ylabel("Neuropil_5D $\\hat{\\phi}_{\\mathrm{soma}}$ (CDMD ses-01)")
    ax1.set_title("A. Distance Transects vs. Synthetic Mixing in $(\\mathrm{ADC}, \\hat{\\phi}_{\\mathrm{soma}})$", loc="left", pad=6)
    ax1.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.93)

    # Panel B: (phi_soma, post_V_ratio) + e0->e1->e2 erosion arrows for key ROIs
    for cname, lbl, col, ls, mk in transect_styles:
        sub = b_pair[(b_pair["curve_type"] == "transect") & (b_pair["curve_name"] == cname)].sort_values("bin_or_f")
        ax2.plot(sub["neu_phi_soma_mean_CDMD"], sub["post_V_ratio"], ls=ls, marker=mk, color=col, lw=1.8, ms=5.5, alpha=0.85, zorder=3)
    for cname, lbl, col, ls, mk in mix_styles:
        sub = b_pair[(b_pair["curve_type"] == "synthetic_mix") & (b_pair["curve_name"] == cname)].sort_values("bin_or_f")
        ax2.plot(sub["neu_phi_soma_mean_CDMD"], sub["post_V_ratio"], ls=ls, marker=mk, color=col, lw=1.6, ms=5.0, alpha=0.85, zorder=3)

    # Key ROI erosion trajectories e0 -> e1 -> e2
    ero_rois = [
        ("Cerebellar_Cortex", "#882255", (8, 8)),
        ("Cortical_GM_Mean", "#117733", (-24, -14)),
        ("Thalamus", "#332288", (8, 4)),
        ("Caudate", "#AA4499", (8, -10)),
        ("Cerebral_WM", "#444444", (-14, -14)),
        ("Cerebellar_WM", "#666600", (6, -18)),
    ]
    n5_c = n5_sum[(n5_sum["dataset"] == "CDMD_real_ses01") & (n5_sum["mode"] == "B2_shared")].set_index(["roi_name", "erode"])
    vc_c = vc[(vc["cdmd_group"] == "CDMD_real_ses01") & (vc["mode"] == "B2_shared")].set_index(["roi_name", "erode"])

    for rname, col, (dx_pt, dy_pt) in ero_rois:
        pts_x, pts_y, pts_e = [], [], []
        for ero in (0, 1, 2):
            if (rname, ero) in n5_c.index and (rname, ero) in vc_c.index:
                pts_x.append(float(n5_c.loc[(rname, ero), "phi_soma_mean"]))
                pts_y.append(float(vc_c.loc[(rname, ero), "post_V_ratio"]))
                pts_e.append(ero)
        for j in range(len(pts_x)):
            ms = 7.5 if j == 0 else (6.0 if j == 1 else 5.2)
            mfc = col if j == 0 else ("#CCCCCC" if j == 1 else "white")
            ax2.plot(pts_x[j], pts_y[j], marker="o", ms=ms, color=col, mfc=mfc, mec=col, mew=1.5, zorder=6)
            if j > 0:
                ax2.annotate("", xy=(pts_x[j], pts_y[j]), xytext=(pts_x[j - 1], pts_y[j - 1]),
                             arrowprops=dict(arrowstyle="->", color=col, lw=1.6, shrinkA=3, shrinkB=3), zorder=5)
        ax2.annotate(
            f"{ROI_COMPACT[rname]} (e0$\\rightarrow$e{pts_e[-1]})",
            xy=(pts_x[-1], pts_y[-1]), xytext=(dx_pt, dy_pt),
            textcoords="offset points", fontsize=7.6, fontweight="bold", color=col, zorder=7,
        )

    ax2.axhspan(0.48, 0.58, color=C_TEAL, alpha=0.10, zorder=0)
    ax2.set_xlim(0.08, 0.49)
    ax2.set_ylim(0.31, 0.61)
    ax2.set_xlabel("Neuropil_5D $\\hat{\\phi}_{\\mathrm{soma}}$ (CDMD ses-01)")
    ax2.set_ylabel("Voronoi_MADI post_$V_{\\mathrm{ratio}}$ ($V_{\\mathrm{C2}}/V_{\\mathrm{CDMD}}$)")
    ax2.set_title("B. Transects, Mixing Nulls & $e_0\\rightarrow e_1\\rightarrow e_2$ Erosion Paths", loc="left", pad=6)
    ax2.text(
        0.095, 0.322,
        "CSF PV lowers post_$V_{\\mathrm{ratio}}$ ($0.50\\rightarrow 0.40$);\n"
        "Erosion (e0$\\rightarrow$e1$\\rightarrow$e2) lifts Cereb. Ctx ($0.544\\rightarrow 0.583$)\n"
        "& strips Cereb. WM cortex PV ($\\hat{\\phi}_{\\mathrm{soma}}: 0.30\\rightarrow 0.11$)",
        ha="left", va="bottom", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", alpha=0.92),
    )

    fig.suptitle("Partial-Volume Boundary Transects, Synthetic Linear-Mixing Nulls & Erosion Trajectories", y=0.98)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.88, bottom=0.11)
    out_path = FIGURES_DIR / "fig3_boundary_transects_and_mixing.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  Saved {out_path.name}", flush=True)


# --------------------------------------------------------------------------- Figure 4
def make_fig4(
    syn_df: pd.DataFrame,
    syn_sum: pd.DataFrame,
    n5_sub: pd.DataFrame,
    n5_sum: pd.DataFrame,
    vc: pd.DataFrame,
    vc_mag_raw: pd.DataFrame,
    stats_df: pd.DataFrame,
) -> None:
    fig = plt.figure(figsize=(15.5, 5.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.25], hspace=0.22, wspace=0.27)

    axA = fig.add_subplot(gs[:, 0])
    axB = fig.add_subplot(gs[:, 1])
    axC1 = fig.add_subplot(gs[0, 2])
    axC2 = fig.add_subplot(gs[1, 2], sharex=axC1)

    # --- Panel A: Synthetic fixed-phi_soma=0.25 noisy-draw null (B2_shared, voxel_noise) ---
    s_b2 = syn_df[(syn_df["noise_level"] == "voxel_noise") & (syn_df["mode"] == "B2_shared")].sort_values("draw")
    x_c2 = s_b2["phi_soma_C2"].values
    y_pvr = s_b2["post_V_ratio"].values
    y_ind = np.roll(y_pvr, -1)

    r_same_b2 = syn_sum[(syn_sum["noise_level"] == "voxel_noise") & (syn_sum["mode"] == "B2_shared") & (syn_sum["pairing"] == "same_draw") & (syn_sum["metric_pair"] == "phi_soma_C2_vs_post_V_ratio")].iloc[0]
    r_ind_b2 = syn_sum[(syn_sum["noise_level"] == "voxel_noise") & (syn_sum["mode"] == "B2_shared") & (syn_sum["pairing"] == "indep_draw") & (syn_sum["metric_pair"] == "phi_soma_C2_vs_post_V_ratio")].iloc[0]
    r_same_af = syn_sum[(syn_sum["noise_level"] == "voxel_noise") & (syn_sum["mode"] == "a_fixed") & (syn_sum["pairing"] == "same_draw") & (syn_sum["metric_pair"] == "phi_soma_C2_vs_post_V_ratio")].iloc[0]
    r_ind_af = syn_sum[(syn_sum["noise_level"] == "voxel_noise") & (syn_sum["mode"] == "a_fixed") & (syn_sum["pairing"] == "indep_draw") & (syn_sum["metric_pair"] == "phi_soma_C2_vs_post_V_ratio")].iloc[0]

    axA.scatter(x_c2, y_ind, s=16, color=C_SKY, alpha=0.45, edgecolors="none",
                label=f"indep_draw null (r={r_ind_b2['pearson_r']:+.3f}, p={r_ind_b2['pearson_p']:.2f})", zorder=2)
    axA.scatter(x_c2, y_pvr, s=18, color=C_VERM, alpha=0.55, edgecolors="none",
                label=f"same_draw circular (r={r_same_b2['pearson_r']:+.3f}, p={r_same_b2['pearson_p']:.1e})", zorder=3)

    # Trendlines
    xs_fit = np.linspace(x_c2.min(), x_c2.max(), 50)
    m_s, b_s = np.polyfit(x_c2, y_pvr, 1)
    m_i, b_i = np.polyfit(x_c2, y_ind, 1)
    axA.plot(xs_fit, m_s * xs_fit + b_s, color=C_VERM, lw=2.0, zorder=4)
    axA.plot(xs_fit, m_i * xs_fit + b_i, color=C_BLUE, lw=1.8, ls="--", zorder=4)
    axA.axvline(0.25, color=C_DARK, ls=":", lw=1.2, label="True fixed $\\phi_{\\mathrm{soma}} = 0.25$")

    axA.text(
        0.04, 0.04,
        f"a_fixed check (M=200):\n"
        f"  same_draw r={r_same_af['pearson_r']:+.3f} (p={r_same_af['pearson_p']:.1e})\n"
        f"  indep_draw r={r_ind_af['pearson_r']:+.3f} (p={r_ind_af['pearson_p']:.2f})",
        transform=axA.transAxes, ha="left", va="bottom", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#BBBBBB", alpha=0.92),
    )
    axA.set_xlabel("C2 Neuropil_5D $\\hat{\\phi}_{\\mathrm{soma}}$ (fixed truth $= 0.25$)")
    axA.set_ylabel("Voronoi_MADI post_$V_{\\mathrm{ratio}}$")
    axA.set_title("A. Synthetic Noise Null (M=200, B2_shared)", loc="left", pad=6)
    axA.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.92)

    # --- Panel B: Test-Retest ses-01 vs ses-02 (7 subjects x 12 ROIs, e0, B2_shared) ---
    rescan_subs = [f"sub-{i:03d}" for i in range(1, 8)]
    s1 = n5_sub[(n5_sub["session"] == "real_ses01") & (n5_sub["subject"].isin(rescan_subs)) & (n5_sub["mode"] == "B2_shared") & (n5_sub["erode"] == 0)]
    s2 = n5_sub[(n5_sub["session"] == "real_ses02") & (n5_sub["subject"].isin(rescan_subs)) & (n5_sub["mode"] == "B2_shared") & (n5_sub["erode"] == 0)]
    m_trt = s1.merge(s2, on=["subject", "roi_name", "hist_rank", "roi_group", "erode", "mode"], suffixes=("_1", "_2"))

    for lbl, rlist, col, mk in [
        ("Group A WM (n=21)", ["Brainstem", "Cerebellar_WM", "Cerebral_WM"], C_GREY, "^"),
        ("Group B₁ Subcort. GM (n=28)", ["Thalamus", "Putamen", "Hippocampus", "Caudate"], C_ORANGE, "s"),
        ("Group B₂ Cort.+Cereb. GM (n=35)", CORT_CEREB_ROIS, C_BLUE, "o"),
    ]:
        sub_g = m_trt[m_trt["roi_name"].isin(rlist)]
        axB.scatter(sub_g["phi_soma_mean_1"], sub_g["phi_soma_mean_2"], s=28, color=col, marker=mk, alpha=0.82, edgecolors="white", lw=0.4, label=lbl, zorder=4)

    lims = [0.12, 0.56]
    axB.plot(lims, lims, color=C_DARK, ls="--", lw=1.2, zorder=2, label="Identity ($y=x$)")
    axB.set_xlim(lims)
    axB.set_ylim(lims)

    trt_row = stats_df[(stats_df["test_family"] == "TestRetest_pooled") & (stats_df["subtest"] == "TRT_phi_soma_mean") & (stats_df["mode"] == "B2_shared") & (stats_df["roi_subset"] == "All_ROIs_pooled") & (stats_df["erode"] == "0")].iloc[0]
    trt_gm = stats_df[(stats_df["test_family"] == "TestRetest_pooled") & (stats_df["subtest"] == "TRT_phi_soma_mean") & (stats_df["mode"] == "B2_shared") & (stats_df["roi_subset"] == "Group_B_GM_pooled") & (stats_df["erode"] == "1")].iloc[0]
    axB.text(
        0.96, 0.05,
        f"Pooled 12 ROIs (e0, N=84):\n"
        f"  ICC(3,1) = {trt_row['estimate']:.3f}\n"
        f"  wCV = {trt_row['extra_stat_1_val']*100:.2f}%, wSD = {trt_row['extra_stat_2_val']:.4f}\n"
        f"  $\\rho_S$ = {trt_row['extra_stat_3_val']:.3f}\n"
        f"Group B GM (e1, N=56): ICC = {trt_gm['estimate']:.3f}",
        transform=axB.transAxes, ha="right", va="bottom", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#BBBBBB", alpha=0.92),
    )
    axB.set_xlabel("CDMD ses-01 $\\hat{\\phi}_{\\mathrm{soma}}$")
    axB.set_ylabel("CDMD ses-02 $\\hat{\\phi}_{\\mathrm{soma}}$")
    axB.set_title("B. Test-Retest Reproducibility (7 Subjects $\\times$ 12 ROIs)", loc="left", pad=6)
    axB.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.92)

    # --- Panel C: Rician / SNR Control (part-real vs mag_raw vs mag_rice across 12 ROIs, e0, B2_shared) ---
    xr = np.arange(1, 13, dtype=np.float64)
    n_real = n5_sum[(n5_sum["dataset"] == "CDMD_real_ses01") & (n5_sum["mode"] == "B2_shared") & (n5_sum["erode"] == 0)].set_index("roi_name")
    n_raw = n5_sum[(n5_sum["dataset"] == "CDMD_mag_raw_ses01") & (n5_sum["mode"] == "B2_shared") & (n5_sum["erode"] == 0)].set_index("roi_name")
    n_rice = n5_sum[(n5_sum["dataset"] == "CDMD_mag_rice_ses01") & (n5_sum["mode"] == "B2_shared") & (n5_sum["erode"] == 0)].set_index("roi_name")

    v_real = vc[(vc["cdmd_group"] == "CDMD_real_ses01") & (vc["mode"] == "B2_shared") & (vc["erode"] == 0)].set_index("roi_name")
    v_rice = vc[(vc["cdmd_group"] == "CDMD_mag_rice_ses01") & (vc["mode"] == "B2_shared") & (vc["erode"] == 0)].set_index("roi_name")
    v_raw = vc_mag_raw[(vc_mag_raw["mode"] == "B2_shared") & (vc_mag_raw["erode"] == 0)].set_index("roi_name")

    for lbl, df_n, df_v, col, ls, mk in [
        ("part-real (primary)", n_real, v_real, C_BLUE, "-", "o"),
        ("mag_raw (uncorrected)", n_raw, v_raw, C_VERM, "--", "s"),
        ("mag_rice (debiased)", n_rice, v_rice, C_TEAL, "-.", "^"),
    ]:
        y_n = [float(df_n.loc[r, "phi_soma_mean"]) for r in ROI_ORDER_12]
        y_v = [float(df_v.loc[r, "post_V_ratio"]) for r in ROI_ORDER_12]
        axC1.plot(xr, y_n, ls=ls, marker=mk, color=col, lw=1.6, ms=5.0, label=lbl, zorder=4)
        axC2.plot(xr, y_v, ls=ls, marker=mk, color=col, lw=1.6, ms=5.0, label=lbl, zorder=4)

    d_n = stats_df[(stats_df["test_family"] == "Rician_SNR_control") & (stats_df["subtest"] == "delta_phi_soma_part_real_vs_mag_rice") & (stats_df["mode"] == "B2_shared") & (stats_df["erode"] == "0")].iloc[0]
    d_nr = stats_df[(stats_df["test_family"] == "Rician_SNR_control") & (stats_df["subtest"] == "delta_phi_soma_part_real_vs_mag_raw") & (stats_df["mode"] == "B2_shared") & (stats_df["erode"] == "0")].iloc[0]
    d_v = stats_df[(stats_df["test_family"] == "Rician_SNR_control") & (stats_df["subtest"] == "delta_post_V_ratio_part_real_vs_mag_rice") & (stats_df["mode"] == "B2_shared") & (stats_df["erode"] == "0")].iloc[0]
    d_vr = stats_df[(stats_df["test_family"] == "Rician_SNR_control") & (stats_df["subtest"] == "delta_post_V_ratio_part_real_vs_mag_raw") & (stats_df["mode"] == "B2_shared") & (stats_df["erode"] == "0")].iloc[0]

    axC1.text(
        0.98, 0.96,
        f"med $|\\Delta\\hat{{\\phi}}|$: real-rice {d_n['estimate']:.3f}, real-raw {d_nr['estimate']:.3f}",
        transform=axC1.transAxes, ha="right", va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CCCCCC", alpha=0.9),
    )
    axC2.text(
        0.98, 0.05,
        f"med $|\\Delta pV_r|$: real-rice {d_v['estimate']:.3f}, real-raw {d_vr['estimate']:.3f}",
        transform=axC2.transAxes, ha="right", va="bottom", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CCCCCC", alpha=0.9),
    )

    axC1.set_ylim(0.15, 0.50)
    axC2.set_ylim(0.38, 0.59)
    axC1.set_ylabel("Neuropil_5D $\\hat{\\phi}_{\\mathrm{soma}}$")
    axC2.set_ylabel("Voronoi post_$V_{\\mathrm{ratio}}$")
    axC1.set_title("C. Rician / SNR Control (n=14 Paired Subjects, e0)", loc="left", pad=6)
    axC1.legend(loc="lower left", fontsize=7.1, frameon=True, framealpha=0.92)
    plt.setp(axC1.get_xticklabels(), visible=False)
    axC2.set_xticks(xr)
    axC2.set_xticklabels([ROI_COMPACT[r] for r in ROI_ORDER_12], rotation=40, ha="right", fontsize=7.8)
    axC2.set_xlabel("12-ROI Ladder (BS $\\rightarrow$ CbCtx)")

    fig.suptitle("Anti-Circularity Validation, Test-Retest Reproducibility & Rician/SNR Controls", y=0.98)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.87, bottom=0.14)
    out_path = FIGURES_DIR / "fig4_anticircularity_and_controls.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  Saved {out_path.name}", flush=True)


# --------------------------------------------------------------------------- Main
def main() -> None:
    t0 = time.time()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    set_pub_style()

    print("[05] Loading Phase 1-4 CSVs & Sobol Phase Diagram...", flush=True)
    cd_qc = pd.read_csv(TABLES_DIR / "cdmd_roi_qc.csv")
    c2_qc = pd.read_csv(TABLES_DIR / "c2_roi_qc.csv")
    n5_sum = pd.read_csv(TABLES_DIR / "neuropil5d_roi_summary.csv")
    n5_sub = pd.read_csv(TABLES_DIR / "neuropil5d_cdmd_subjects.csv")
    vc = pd.read_csv(TABLES_DIR / "voronoi_crosswindow_12roi.csv")
    bt = pd.read_csv(TABLES_DIR / "boundary_transects_and_mixing.csv")
    cb_sub = pd.read_csv(TABLES_DIR / "cdmd_within_beta_subjects.csv")
    cb_sum = pd.read_csv(TABLES_DIR / "cdmd_within_beta_summary.csv")
    syn_df = pd.read_csv(TABLES_DIR / "synthetic_noise_null.csv")
    syn_sum = pd.read_csv(TABLES_DIR / "synthetic_noise_null_summary.csv")
    sobol_df = pd.read_csv(SOBOL_CSV)

    print("[05] Computing Voronoi_MADI post_V_CDMD for CDMD_mag_raw_ses01 (read-only)...", flush=True)
    vc_mag_raw = compute_mag_raw_voronoi(vc)

    print("[05] Computing all preregistered statistical tests with exact/MC permutation p-values...", flush=True)
    stats_df = compute_all_stats(cd_qc, c2_qc, n5_sum, n5_sub, vc, vc_mag_raw, cb_sum, cb_sub)
    stats_path = TABLES_DIR / "statistical_tests_summary.csv"
    stats_df.to_csv(stats_path, index=False)
    rt_nans = int(pd.read_csv(stats_path).isna().sum().sum())
    assert rt_nans == 0, f"Round-trip NaNs in {stats_path.name}: {rt_nans}"
    print(f"  Saved {stats_path.name} ({len(stats_df)} rows, round-trip NaNs={rt_nans})", flush=True)

    print("[05] Generating 4 publication-quality figures (300 DPI)...", flush=True)
    make_fig1(n5_sum, vc, cb_sum, stats_df)
    make_fig2(sobol_df, vc)
    make_fig3(bt, n5_sum, vc)
    make_fig4(syn_df, syn_sum, n5_sub, n5_sum, vc, vc_mag_raw, stats_df)

    print(f"[05] Completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
