"""Phase 4: Within-CDMD fixed-TE P1.2 beta-scaling across 12 locked ROIs &
anti-circularity synthetic fixed-phi_soma noise null check (M = 200 draws).

Preregistered script for:
  analysis/phisoma_transect_validation/DESIGN_AND_PREREGISTRATION.md

Strictly reads archived libraries/surrogates/ROI signals and writes exclusively to:
  analysis/phisoma_transect_validation/tables/
    - cdmd_within_beta_subjects.csv
    - cdmd_within_beta_summary.csv
    - synthetic_noise_null.csv
    - synthetic_noise_null_summary.csv
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.spatial import Delaunay
from scipy.stats import pearsonr, spearmanr

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "analysis/post_abstract_strategy/probes"))

import pas  # noqa: E402
from analysis.neuropil_waveform_pilot.stage2 import common as C_NWP  # noqa: E402

STUDY_ROOT = REPO / "analysis/phisoma_transect_validation"
WORK_DIR = STUDY_ROOT / "work"
TABLES_DIR = STUDY_ROOT / "tables"

CDMD_ROI_NPZ = WORK_DIR / "cdmd_roi_signals.npz"
LIB_CDMD_PATH = REPO / "analysis/post_abstract_strategy/work/lib_d8_D19-49_allb_rhoV2x.npz"
LIB_C2_PATH = REPO / "analysis/post_abstract_strategy/work/lib_d6_D13-30_allb_rhoV2x.npz"
SUR_CDMD_PATH = REPO / "analysis/neuropil_waveform_pilot/outputs/stage2/surrogate.pkl"
SUR_C2_PATH = REPO / "analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/surrogate_c2.pkl"
BANK_18_PATH = REPO / "analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/bank_paired_18_2p19.npz"

SIGMA_M = 0.010934
VI_MIN = 0.40
VI_MAX = 0.99
MIN_NVOX = 20

B_SHORT = [1500.0, 2400.0, 3450.0, 4750.0, 6000.0]
B_LONG = [2300.0, 4250.0, 6750.0, 9850.0]
SH_CDMD = [(19.0, b) for b in B_SHORT] + [(49.0, b) for b in B_LONG]
SH_C2 = [(13.0, b) for b in B_SHORT] + [(30.0, b) for b in B_LONG]

BETA_RATIO = (49.0 - 8.0 / 3.0) / (19.0 - 8.0 / 3.0)
BETA_GRID = np.round(np.linspace(-1.0, 6.0, 71), 1)

# Surrogate column indices matching build_paired_bank_18.py
SUR_CDMD_COLS = np.array([3, 4, 5, 6, 7, 11, 14, 17, 18], dtype=int)
SUR_C2_COLS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=int)

# Bretthorst B2 shared-b0 block weights matching run_neuropil_to_madi.py / run_joint18_transfer.py
N_DIR_9 = np.array([32, 64, 64, 64, 64, 32, 64, 64, 64], dtype=np.float64)
CDMD_B2_BLOCKS = [([0, 1, 2, 3, 4, 5, 6, 7, 8], 50.0)]
C2_B2_BLOCKS = [([0, 1, 2, 3, 4, 5, 6, 7, 8], 86.0)]

# Synthetic fixed-phi_soma archetype: cortical_GM (v_i, phi_soma, R_s, kappa_m, D_i)
ARCHETYPE_NAME = "cortical_GM"
ARCHETYPE_THETA = np.array([0.70, 0.25, 6.0, 0.020, 2.0], dtype=np.float64)
N_DRAWS = 200
SYN_SEED = 20261206
NOISE_LEVELS = [
    ("voxel_noise", 0.010934),
    ("roi_noise", 0.0020),
]


# --------------------------------------------------------------------------- Helpers
def log_pchip_ratio_4250(s9: np.ndarray) -> float:
    """Compute S(D49, b=4250) / S_interp(D19, b=4250) via log-PCHIP on D19 shells."""
    if s9 is None or not np.all(np.isfinite(s9)):
        return np.nan
    s19 = s9[:5]
    s49_4250 = s9[6]
    if np.any(s19 <= 0.0) or s49_4250 <= 0.0:
        return np.nan
    interp = PchipInterpolator(np.asarray(B_SHORT, dtype=np.float64), np.log(s19))
    s19_4250 = float(np.exp(interp(4250.0)))
    if not np.isfinite(s19_4250) or s19_4250 <= 0.0:
        return np.nan
    return float(s49_4250 / s19_4250)


def icc_3_1(x: np.ndarray, y: np.ndarray) -> float:
    """Shrout-Fleiss ICC(3,1): two-way mixed, single measure, consistency."""
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    M = np.column_stack([x[ok], y[ok]])
    n, k = M.shape
    grand = M.mean()
    row_mean = M.mean(axis=1, keepdims=True)
    col_mean = M.mean(axis=0, keepdims=True)
    ss_rows = k * float(np.sum((row_mean - grand) ** 2))
    ss_err = float(np.sum((M - row_mean - col_mean + grand) ** 2))
    bms = ss_rows / (n - 1)
    ems = ss_err / ((n - 1) * (k - 1))
    denom = bms + (k - 1) * ems
    if denom <= 0.0:
        return np.nan
    return float((bms - ems) / denom)


def test_retest_stats(x: np.ndarray, y: np.ndarray) -> dict:
    """Compute wSD, wCV, ICC(3,1), mean diff (y - x), and Spearman r for paired measurements."""
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 3:
        return dict(
            n_pairs=n, wSD=np.nan, wCV=np.nan, ICC31=np.nan,
            mean_diff=np.nan, spearman_r=np.nan,
        )
    xv, yv = x[ok], y[ok]
    wsd = float(np.sqrt(np.mean(0.5 * (xv - yv) ** 2)))
    gmean = float(np.mean(np.concatenate([xv, yv])))
    wcv = float(wsd / abs(gmean)) if abs(gmean) > 1e-6 else np.nan
    rho, _ = spearmanr(xv, yv)
    return dict(
        n_pairs=n,
        wSD=wsd,
        wCV=wcv,
        ICC31=icc_3_1(xv, yv),
        mean_diff=float(np.mean(yv - xv)),
        spearman_r=float(rho) if np.isfinite(rho) else np.nan,
    )


def min_chi2_subset(Y: np.ndarray, X_sub: np.ndarray, chunk: int = 128) -> np.ndarray:
    """Exact minimum chi2 (a=1, sigma=SIGMA_M) across library rows for batch Y."""
    Y = np.atleast_2d(np.asarray(Y, dtype=np.float64))
    Xs = np.ascontiguousarray(X_sub, dtype=np.float64) / SIGMA_M
    sq = (Xs * Xs).sum(axis=1)
    out = np.empty(len(Y), dtype=np.float64)
    for c0 in range(0, len(Y), chunk):
        c1 = min(len(Y), c0 + chunk)
        Ys = Y[c0:c1] / SIGMA_M
        yy = (Ys * Ys).sum(axis=1)
        C = yy[:, None] + sq[None, :] - 2.0 * (Ys @ Xs.T)
        out[c0:c1] = np.maximum(C.min(axis=1), 0.0)
    return out


# --------------------------------------------------------------------------- Part 1: Within-CDMD beta scaling
def run_within_cdmd_beta(lib_cdmd: pas.Lib) -> None:
    t0 = time.time()
    print("[Part 1] Loading CDMD ROI signals and building Delaunay triangulations...", flush=True)
    cdmd = np.load(CDMD_ROI_NPZ, allow_pickle=True)
    raw_lib = np.load(LIB_CDMD_PATH)

    roi_names = [str(r) for r in cdmd["roi_names"]]
    roi_ranks = cdmd["roi_hist_rank"].astype(int)
    roi_groups = [str(g) for g in cdmd["roi_group"]]
    erode_levels = cdmd["erode_levels"].astype(int)  # [0, 1, 2]
    erode_keep = [0, 1]

    # Exact admissible mask matching beta_full.py & pas.Lib
    good = (~raw_lib["is_free_water"]) & (raw_lib["vis"] >= VI_MIN) & (raw_lib["vis"] <= VI_MAX)
    ids = np.flatnonzero(good)
    vs = raw_lib["Vs"][ids].astype(np.float64)
    vi = raw_lib["vis"][ids].astype(np.float64)
    ki = raw_lib["kios"][ids].astype(np.float64)
    kn = raw_lib["nominal_kios"][ids].astype(np.float64)

    assert len(ids) == lib_cdmd.N == 74613
    assert np.allclose(vs, lib_cdmd.V) and np.allclose(vi, lib_cdmd.vi) and np.allclose(ki, lib_cdmd.kio)

    short = lib_cdmd.signals([(19.0, b) for b in B_SHORT]).astype(np.float64)  # (74613, 5)
    long = lib_cdmd.signals([(49.0, b) for b in B_LONG]).astype(np.float64)   # (74613, 4)

    pts = np.column_stack((vi, np.log(vs)))
    groups = []
    for k in np.unique(kn):
        idx = np.flatnonzero(kn == k)
        tri = Delaunay(pts[idx])
        groups.append((idx, tri))
    print(f"  Delaunay groups: {len(groups)}, admissible nodes: {len(ids)}", flush=True)

    # Collect all signals to evaluate (individual subjects + cohort medians)
    cases = []
    Y_list = []

    for grp_name in ("real_ses01", "real_ses02"):
        subs = [str(s) for s in cdmd[f"{grp_name}__subs"]]
        nv_arr = cdmd[f"{grp_name}__n_vox"]
        s9_arr = cdmd[f"{grp_name}__median_S9"]
        rat_arr = cdmd[f"{grp_name}__S49_4250_over_S19_interp4250"]
        for si, sub in enumerate(subs):
            for ri, rname in enumerate(roi_names):
                for ei in erode_keep:
                    nv = int(nv_arr[si, ri, ei])
                    if nv < MIN_NVOX:
                        continue
                    s9 = s9_arr[si, ri, ei].astype(np.float64)
                    if not np.all(np.isfinite(s9)):
                        continue
                    cases.append(dict(
                        kind="subject",
                        group=grp_name,
                        subject=sub,
                        hist_rank=int(roi_ranks[ri]),
                        roi_group=roi_groups[ri],
                        roi_name=rname,
                        erode=int(erode_levels[ei]),
                        n_vox=nv,
                        ri=ri,
                        ei=ei,
                        model_free_S49_over_S19_b4250=float(rat_arr[si, ri, ei]),
                    ))
                    Y_list.append(s9)

    for grp_name in ("real_ses01", "real_ses02", "mag_raw_ses01", "mag_rice_ses01"):
        n_subs_arr = cdmd[f"group__{grp_name}__n_subs"]
        med_nv_arr = cdmd[f"group__{grp_name}__median_nvox"]
        s9_arr = cdmd[f"group__{grp_name}__median_S9"]
        rat_arr = cdmd[f"group__{grp_name}__S49_4250_over_S19_interp4250"]
        for ri, rname in enumerate(roi_names):
            for ei in erode_keep:
                med_nv = float(med_nv_arr[ri, ei])
                if med_nv < MIN_NVOX:
                    continue
                s9 = s9_arr[ri, ei].astype(np.float64)
                if not np.all(np.isfinite(s9)):
                    continue
                cases.append(dict(
                    kind="cohort_median",
                    group=grp_name,
                    subject="COHORT_MEDIAN",
                    hist_rank=int(roi_ranks[ri]),
                    roi_group=roi_groups[ri],
                    roi_name=rname,
                    erode=int(erode_levels[ei]),
                    n_vox=med_nv,
                    n_subs=int(n_subs_arr[ri, ei]),
                    ri=ri,
                    ei=ei,
                    model_free_S49_over_S19_b4250=float(rat_arr[ri, ei]),
                ))
                Y_list.append(s9)

    Y = np.asarray(Y_list, dtype=np.float64)
    n_cases = len(Y)
    print(f"  Evaluating {n_cases} signals across {len(BETA_GRID)} beta values [-1.0..6.0]...", flush=True)

    # Exact within-CDMD Voronoi_MADI joint (A8) vs separate (D19, D49) chi2
    chi2_A8 = min_chi2_subset(Y, np.column_stack((short, long)))
    chi2_D19 = min_chi2_subset(Y[:, :5], short)
    chi2_D49 = min_chi2_subset(Y[:, 5:], long)
    dchi2_A8_sep = chi2_A8 - (chi2_D19 + chi2_D49)

    # Beta sweep using exact Delaunay barycentric interpolation from beta_full.py
    n_beta = len(BETA_GRID)
    chi2_prof = np.empty((n_cases, n_beta), dtype=np.float64)
    best_r_prof = np.empty((n_cases, n_beta), dtype=np.int64)
    valid_nodes_arr = np.empty(n_beta, dtype=np.int64)

    Ys = Y / SIGMA_M
    yy = (Ys * Ys).sum(axis=1)
    log_ratio = np.log(BETA_RATIO)

    for bi, beta in enumerate(BETA_GRID):
        valididx = []
        longparts = []
        shift = float(beta) * log_ratio
        for idx, tri in groups:
            q = pts[idx].copy()
            q[:, 1] += shift
            simplex = tri.find_simplex(q)
            valid = simplex >= 0
            if not np.any(valid):
                continue
            ii = idx[valid]
            si = simplex[valid]
            transform = tri.transform[si]
            diff = q[valid] - transform[:, 2, :]
            bc = np.einsum("nij,nj->ni", transform[:, :2, :], diff)
            bc = np.c_[bc, 1.0 - bc.sum(axis=1)]
            vertices = idx[tri.simplices[si]]
            inter = np.einsum("ni,nij->nj", bc, long[vertices])
            valididx.append(ii)
            longparts.append(inter)

        inds = np.concatenate(valididx)
        valid_nodes_arr[bi] = len(inds)
        Xs = np.ascontiguousarray(np.column_stack((short[inds], np.concatenate(longparts))), dtype=np.float64) / SIGMA_M
        sq = (Xs * Xs).sum(axis=1)

        # Chunk over cases to keep peak memory small
        for c0 in range(0, n_cases, 150):
            c1 = min(n_cases, c0 + 150)
            C = yy[c0:c1, None] + sq[None, :] - 2.0 * (Ys[c0:c1] @ Xs.T)
            ii = C.argmin(axis=1)
            chi2_prof[c0:c1, bi] = np.maximum(C[np.arange(c1 - c0), ii], 0.0)
            best_r_prof[c0:c1, bi] = inds[ii]

    idx_beta0 = int(np.flatnonzero(np.isclose(BETA_GRID, 0.0))[0])
    # Verify exact match between beta=0.0 Delaunay and direct A8
    max_b0_diff = float(np.max(np.abs(chi2_prof[:, idx_beta0] - chi2_A8)))
    assert max_b0_diff < 1e-10, f"beta=0 vs chi2_A8 mismatch: {max_b0_diff}"
    print(f"  Self-check PASS: max |chi2(beta=0) - chi2_A8| = {max_b0_diff:.3e}", flush=True)

    # Extract per-case summaries
    subj_rows = []
    med_lookup = {}
    for ci, meta in enumerate(cases):
        cvec = chi2_prof[ci]
        b_idx = int(np.argmin(cvec))
        chi2_min = float(cvec[b_idx])
        chi2_b0 = float(cvec[idx_beta0])
        beta_hat = float(BETA_GRID[b_idx])
        dchi2_b0 = chi2_b0 - chi2_min
        dchi2_vec = cvec - chi2_min
        in_ci = BETA_GRID[dchi2_vec <= 1.0 + 1e-12]
        ci_lo = float(in_ci.min())
        ci_hi = float(in_ci.max())
        ci_w = ci_hi - ci_lo
        r_best = int(best_r_prof[ci, b_idx])
        v19_pL = float(vs[r_best])
        v49_pL = float(v19_pL * (BETA_RATIO ** beta_hat))

        rec = {
            "group": meta["group"],
            "subject": meta["subject"],
            "hist_rank": meta["hist_rank"],
            "roi_group": meta["roi_group"],
            "roi_name": meta["roi_name"],
            "erode": meta["erode"],
            "n_vox": meta["n_vox"],
            "beta_hat": beta_hat,
            "chi2_min": chi2_min,
            "chi2_beta0": chi2_b0,
            "dchi2_beta0": dchi2_b0,
            "beta_dchi2_1_lo": ci_lo,
            "beta_dchi2_1_hi": ci_hi,
            "width_dchi2_1": ci_w,
            "V19_pL_at_betahat": v19_pL,
            "V49_pL_at_betahat": v49_pL,
            "vi_at_betahat": float(vi[r_best]),
            "kio_at_betahat": float(ki[r_best]),
            "library_row_at_betahat": int(ids[r_best]),
            "valid_nodes_at_betahat": int(valid_nodes_arr[b_idx]),
            "chi2_A8": float(chi2_A8[ci]),
            "chi2_D19": float(chi2_D19[ci]),
            "chi2_D49": float(chi2_D49[ci]),
            "dchi2_A8_minus_sep": float(dchi2_A8_sep[ci]),
            "model_free_S49_over_S19_b4250": meta["model_free_S49_over_S19_b4250"],
        }
        if meta["kind"] == "subject":
            subj_rows.append(rec)
        else:
            rec["n_subs"] = meta["n_subs"]
            med_lookup[(meta["group"], meta["roi_name"], meta["erode"])] = rec

    subj_df = pd.DataFrame(subj_rows)
    subj_csv = TABLES_DIR / "cdmd_within_beta_subjects.csv"
    subj_df.to_csv(subj_csv, index=False)

    # Compute cohort summary + test-retest on sub-001..007
    trt_subs = {f"sub-{i:03d}" for i in range(1, 8)}
    trt_stats = {}
    s1_trt = subj_df[(subj_df["group"] == "real_ses01") & (subj_df["subject"].isin(trt_subs))]
    s2_trt = subj_df[(subj_df["group"] == "real_ses02") & (subj_df["subject"].isin(trt_subs))]
    merged_trt = pd.merge(
        s1_trt, s2_trt,
        on=["subject", "hist_rank", "roi_group", "roi_name", "erode"],
        suffixes=("_ses01", "_ses02"),
    )
    for (rname, ero), g in merged_trt.groupby(["roi_name", "erode"]):
        trt_stats[(rname, int(ero))] = test_retest_stats(
            g["beta_hat_ses01"].to_numpy(), g["beta_hat_ses02"].to_numpy()
        )

    summary_rows = []
    for grp_name in ("real_ses01", "real_ses02", "mag_raw_ses01", "mag_rice_ses01"):
        for ri, rname in enumerate(roi_names):
            for ei in erode_keep:
                ero = int(erode_levels[ei])
                key = (grp_name, rname, ero)
                if key not in med_lookup:
                    continue
                mrec = med_lookup[key]
                row = {
                    "group": grp_name,
                    "hist_rank": int(roi_ranks[ri]),
                    "roi_group": roi_groups[ri],
                    "roi_name": rname,
                    "erode": ero,
                    "n_subs": mrec["n_subs"],
                    "median_nvox": mrec["n_vox"],
                    "cohort_med_beta_hat": mrec["beta_hat"],
                    "cohort_med_chi2_min": mrec["chi2_min"],
                    "cohort_med_chi2_beta0": mrec["chi2_beta0"],
                    "cohort_med_dchi2_beta0": mrec["dchi2_beta0"],
                    "cohort_med_width_dchi2_1": mrec["width_dchi2_1"],
                    "cohort_med_chi2_A8": mrec["chi2_A8"],
                    "cohort_med_chi2_D19": mrec["chi2_D19"],
                    "cohort_med_chi2_D49": mrec["chi2_D49"],
                    "cohort_med_dchi2_A8_minus_sep": mrec["dchi2_A8_minus_sep"],
                    "cohort_med_S49_over_S19_b4250": mrec["model_free_S49_over_S19_b4250"],
                }
                if grp_name in ("real_ses01", "real_ses02"):
                    sub_g = subj_df[
                        (subj_df["group"] == grp_name)
                        & (subj_df["roi_name"] == rname)
                        & (subj_df["erode"] == ero)
                    ]
                    bvals = sub_g["beta_hat"].to_numpy()
                    q25, q50, q75 = np.percentile(bvals, [25.0, 50.0, 75.0])
                    dc_vals = sub_g["dchi2_beta0"].to_numpy()
                    a8_vals = sub_g["dchi2_A8_minus_sep"].to_numpy()
                    row.update({
                        "n_subs_ge20": int(len(sub_g)),
                        "subj_beta_median": float(q50),
                        "subj_beta_q25": float(q25),
                        "subj_beta_q75": float(q75),
                        "subj_beta_iqr": float(q75 - q25),
                        "subj_beta_min": float(bvals.min()),
                        "subj_beta_max": float(bvals.max()),
                        "subj_dchi2_beta0_median": float(np.median(dc_vals)),
                        "subj_dchi2_beta0_iqr": float(np.percentile(dc_vals, 75) - np.percentile(dc_vals, 25)),
                        "subj_width_dchi2_1_median": float(sub_g["width_dchi2_1"].median()),
                        "subj_dchi2_A8_minus_sep_median": float(np.median(a8_vals)),
                        "subj_dchi2_A8_minus_sep_iqr": float(np.percentile(a8_vals, 75) - np.percentile(a8_vals, 25)),
                        "subj_S49_over_S19_b4250_median": float(sub_g["model_free_S49_over_S19_b4250"].median()),
                    })
                else:
                    row.update({
                        "n_subs_ge20": np.nan,
                        "subj_beta_median": np.nan,
                        "subj_beta_q25": np.nan,
                        "subj_beta_q75": np.nan,
                        "subj_beta_iqr": np.nan,
                        "subj_beta_min": np.nan,
                        "subj_beta_max": np.nan,
                        "subj_dchi2_beta0_median": np.nan,
                        "subj_dchi2_beta0_iqr": np.nan,
                        "subj_width_dchi2_1_median": np.nan,
                        "subj_dchi2_A8_minus_sep_median": np.nan,
                        "subj_dchi2_A8_minus_sep_iqr": np.nan,
                        "subj_S49_over_S19_b4250_median": np.nan,
                    })

                if grp_name == "real_ses01" and (rname, ero) in trt_stats:
                    ts = trt_stats[(rname, ero)]
                    row.update({
                        "trt_n_pairs": ts["n_pairs"],
                        "trt_beta_wSD": ts["wSD"],
                        "trt_beta_wCV": ts["wCV"],
                        "trt_beta_ICC31": ts["ICC31"],
                        "trt_beta_mean_diff_ses02_minus_ses01": ts["mean_diff"],
                        "trt_beta_spearman_r": ts["spearman_r"],
                    })
                else:
                    row.update({
                        "trt_n_pairs": np.nan,
                        "trt_beta_wSD": np.nan,
                        "trt_beta_wCV": np.nan,
                        "trt_beta_ICC31": np.nan,
                        "trt_beta_mean_diff_ses02_minus_ses01": np.nan,
                        "trt_beta_spearman_r": np.nan,
                    })
                summary_rows.append(row)

    sum_df = pd.DataFrame(summary_rows)
    sum_csv = TABLES_DIR / "cdmd_within_beta_summary.csv"
    sum_df.to_csv(sum_csv, index=False)
    print(f"[Part 1] Saved {subj_csv.name} ({len(subj_df)} rows) and {sum_csv.name} ({len(sum_df)} rows) in {time.time() - t0:.2f}s", flush=True)


# --------------------------------------------------------------------------- Part 2: Vectorized Bank Fitters
def fit_bank_9_batch(
    Y: np.ndarray,
    X: np.ndarray,
    mode: str,
    blocks_b2=None,
    log_prior: np.ndarray | None = None,
    chunk: int = 25,
) -> dict:
    """Exact batch version of run_joint18_transfer.py::fit_bank_9 for (B, 9) signals."""
    Y = np.atleast_2d(np.asarray(Y, dtype=np.float64))
    X = np.asarray(X, dtype=np.float64)
    n_obs, _ = Y.shape
    n_bank = X.shape[0]

    best_idx = np.empty(n_obs, dtype=np.int64)
    chi2_best = np.empty(n_obs, dtype=np.float64)
    a_best = np.empty(n_obs, dtype=np.float64)
    W_all = np.empty((n_obs, n_bank), dtype=np.float64)

    if mode == "a_fixed":
        Ys = X / SIGMA_M
        yy = (Ys * Ys).sum(axis=1)
        for c0 in range(0, n_obs, chunk):
            c1 = min(n_obs, c0 + chunk)
            Xs = Y[c0:c1] / SIGMA_M
            xx = (Xs * Xs).sum(axis=1)
            chi2 = np.maximum(xx[:, None] + yy[None, :] - 2.0 * (Xs @ Ys.T), 0.0)
            idx = np.argmin(chi2, axis=1)
            rr = np.arange(c1 - c0)
            best_idx[c0:c1] = idx
            chi2_best[c0:c1] = chi2[rr, idx]
            a_best[c0:c1] = 1.0
            lw = -0.5 * chi2
            if log_prior is not None:
                lw = lw + log_prior[None, :]
            mx = lw.max(axis=1, keepdims=True)
            w = np.exp(lw - mx)
            W_all[c0:c1] = w / w.sum(axis=1, keepdims=True)

    elif mode == "B2_shared":
        assert blocks_b2 is not None and len(blocks_b2) == 1
        sh, w0 = blocks_b2[0]
        sh_arr = np.asarray(sh, dtype=int)
        w_vec = np.concatenate([N_DIR_9[sh_arr % 9], [w0]])
        sqw = np.sqrt(w_vec)
        dof = len(sh_arr) + 1 - 1  # 9
        Sb = np.concatenate([X[:, sh_arr], np.ones((n_bank, 1), dtype=np.float64)], axis=1) * sqw[None, :]
        ss = (Sb * Sb).sum(axis=1)
        slr = np.log(ss)

        for c0 in range(0, n_obs, chunk):
            c1 = min(n_obs, c0 + chunk)
            nc = c1 - c0
            Mb = np.concatenate([Y[c0:c1, sh_arr], np.ones((nc, 1), dtype=np.float64)], axis=1) * sqw[None, :]
            mm = (Mb * Mb).sum(axis=1)
            ms = Mb @ Sb.T
            ok = ms > 0.0
            proj = (ms * ms) / ss[None, :]
            Q = np.maximum(mm[:, None] - proj, 1e-12 * mm[:, None])
            logL = np.where(ok, -0.5 * slr[None, :] - 0.5 * dof * np.log(Q), -np.inf)

            idx = np.argmax(logL, axis=1)
            rr = np.arange(nc)
            best_idx[c0:c1] = idx
            s0_b = ms[rr, idx] / ss[idx]
            a_best[c0:c1] = s0_b
            pred = s0_b[:, None] * X[idx]
            chi2_best[c0:c1] = np.sum(((Y[c0:c1] - pred) / SIGMA_M) ** 2, axis=1)

            lw = logL if log_prior is None else (logL + log_prior[None, :])
            mx = lw.max(axis=1, keepdims=True)
            w = np.exp(lw - mx)
            W_all[c0:c1] = w / w.sum(axis=1, keepdims=True)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return dict(idx=best_idx, chi2=chi2_best, a=a_best, W=W_all)


def corr_pair(x: np.ndarray, y: np.ndarray) -> dict:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0.0 or np.std(y[ok]) == 0.0:
        return dict(pearson_r=np.nan, pearson_p=np.nan, spearman_r=np.nan, spearman_p=np.nan)
    pr, pp = pearsonr(x[ok], y[ok])
    sr, sp = spearmanr(x[ok], y[ok])
    return dict(pearson_r=float(pr), pearson_p=float(pp), spearman_r=float(sr), spearman_p=float(sp))


# --------------------------------------------------------------------------- Part 2: Synthetic Fixed-phi_soma Null
def run_synthetic_null(lib_cdmd: pas.Lib, lib_c2: pas.Lib) -> None:
    t0 = time.time()
    print("[Part 2] Running synthetic fixed-phi_soma noise null check (M=200 draws)...", flush=True)

    # Exact noiseless cortical_GM signal from Neuropil_5D GP surrogates
    sur_cdmd = C_NWP.Surrogate.load(SUR_CDMD_PATH)
    sur_c2 = C_NWP.Surrogate.load(SUR_C2_PATH)
    s_cdmd_0 = sur_cdmd.predict(ARCHETYPE_THETA[None, :])[0, SUR_CDMD_COLS].astype(np.float64)
    s_c2_0 = sur_c2.predict(ARCHETYPE_THETA[None, :])[0, SUR_C2_COLS].astype(np.float64)
    s18_0 = np.concatenate([s_cdmd_0, s_c2_0])
    print(f"  Archetype '{ARCHETYPE_NAME}' theta = {ARCHETYPE_THETA.tolist()}", flush=True)
    print(f"  Noiseless 18-shell signal (CDMD): {np.round(s_cdmd_0, 5).tolist()}", flush=True)
    print(f"  Noiseless 18-shell signal (C2)  : {np.round(s_c2_0, 5).tolist()}", flush=True)

    # Load Voronoi MADI libraries
    X_madi_c = lib_cdmd.signals(SH_CDMD).astype(np.float64)
    X_madi_2 = lib_c2.signals(SH_C2).astype(np.float64)
    log_q_madi = np.log(lib_cdmd.q)

    # Load Neuropil_5D paired 2^19 bank
    bank = np.load(BANK_18_PATH)
    TH_neu = bank["theta"].astype(np.float64)
    phi_neu = TH_neu[:, 1]
    S_neu_c = bank["S_cdmd"].astype(np.float64)
    S_neu_2 = bank["S_c2"].astype(np.float64)
    print(f"  Loaded MADI ({lib_cdmd.N}) and Neuropil_5D ({len(TH_neu)}) banks.", flush=True)

    rng = np.random.default_rng(SYN_SEED)
    draw_rows = []
    sum_rows = []

    for noise_name, sigma_val in NOISE_LEVELS:
        eps = rng.normal(0.0, sigma_val, size=(N_DRAWS, 18))
        Y18 = s18_0[None, :] + eps
        Y_c = Y18[:, :9]
        Y_2 = Y18[:, 9:]

        for mode_name, blk_c, blk_2 in (("a_fixed", None, None), ("B2_shared", CDMD_B2_BLOCKS, C2_B2_BLOCKS)):
            tm = time.time()
            # Fit Neuropil_5D
            nc = fit_bank_9_batch(Y_c, S_neu_c, mode_name, blk_c, None, chunk=25)
            n2 = fit_bank_9_batch(Y_2, S_neu_2, mode_name, blk_2, None, chunk=25)
            post_phi_c = nc["W"] @ phi_neu
            post_phi_2 = n2["W"] @ phi_neu
            post_phi_c_sd = np.sqrt(np.maximum(nc["W"] @ (phi_neu ** 2) - post_phi_c ** 2, 0.0))
            post_phi_2_sd = np.sqrt(np.maximum(n2["W"] @ (phi_neu ** 2) - post_phi_2 ** 2, 0.0))
            map_phi_c = phi_neu[nc["idx"]]
            map_phi_2 = phi_neu[n2["idx"]]

            # Fit Voronoi_MADI
            mc = fit_bank_9_batch(Y_c, X_madi_c, mode_name, blk_c, log_q_madi, chunk=50)
            m2 = fit_bank_9_batch(Y_2, X_madi_2, mode_name, blk_2, log_q_madi, chunk=50)

            V_c = lib_cdmd.V[mc["idx"]]
            V_2 = lib_c2.V[m2["idx"]]
            V_ratio = V_2 / V_c
            pV_c = mc["W"] @ lib_cdmd.V
            pV_2 = m2["W"] @ lib_c2.V
            post_V_ratio = pV_2 / pV_c

            # Frozen transfer excess CDMD -> C2
            pred_tr_c2 = mc["a"][:, None] * X_madi_2[mc["idx"]]
            chi2_tr_c2 = np.sum(((Y_2 - pred_tr_c2) / SIGMA_M) ** 2, axis=1)
            dchi2_tr = chi2_tr_c2 - m2["chi2"]

            for d_idx in range(N_DRAWS):
                draw_rows.append({
                    "noise_level": noise_name,
                    "sigma_noise": sigma_val,
                    "mode": mode_name,
                    "draw": d_idx,
                    "archetype": ARCHETYPE_NAME,
                    "true_v_i": float(ARCHETYPE_THETA[0]),
                    "true_phi_soma": float(ARCHETYPE_THETA[1]),
                    "true_R_s": float(ARCHETYPE_THETA[2]),
                    "true_kappa_m": float(ARCHETYPE_THETA[3]),
                    "true_D_i": float(ARCHETYPE_THETA[4]),
                    "phi_soma_CDMD": float(post_phi_c[d_idx]),
                    "phi_soma_CDMD_sd": float(post_phi_c_sd[d_idx]),
                    "phi_soma_CDMD_map": float(map_phi_c[d_idx]),
                    "phi_soma_C2": float(post_phi_2[d_idx]),
                    "phi_soma_C2_sd": float(post_phi_2_sd[d_idx]),
                    "phi_soma_C2_map": float(map_phi_2[d_idx]),
                    "V_CDMD": float(V_c[d_idx]),
                    "V_C2": float(V_2[d_idx]),
                    "V_ratio": float(V_ratio[d_idx]),
                    "post_V_CDMD": float(pV_c[d_idx]),
                    "post_V_C2": float(pV_2[d_idx]),
                    "post_V_ratio": float(post_V_ratio[d_idx]),
                    "chi2_sep_CDMD": float(m2["chi2"][d_idx] * 0.0 + mc["chi2"][d_idx]),
                    "chi2_sep_C2": float(m2["chi2"][d_idx]),
                    "chi2_tr_CDMDtoC2": float(chi2_tr_c2[d_idx]),
                    "dchi2_tr": float(dchi2_tr[d_idx]),
                })

            # Correlations: same_draw (m vs m) vs indep_draw (m vs (m+1) % M)
            shift = np.roll(np.arange(N_DRAWS), -1)  # (m+1) % M
            metric_pairs = [
                ("phi_soma_CDMD_vs_post_V_ratio", post_phi_c, post_V_ratio),
                ("phi_soma_CDMD_vs_V_ratio", post_phi_c, V_ratio),
                ("phi_soma_CDMD_vs_dchi2_tr", post_phi_c, dchi2_tr),
                ("phi_soma_CDMD_vs_post_V_CDMD", post_phi_c, pV_c),
                ("phi_soma_C2_vs_post_V_ratio", post_phi_2, post_V_ratio),
                ("phi_soma_CDMD_map_vs_post_V_ratio", map_phi_c, post_V_ratio),
            ]
            for pname, x_arr, y_arr in metric_pairs:
                for pairing, y_use in (("same_draw", y_arr), ("indep_draw", y_arr[shift])):
                    st = corr_pair(x_arr, y_use)
                    sum_rows.append({
                        "noise_level": noise_name,
                        "sigma_noise": sigma_val,
                        "mode": mode_name,
                        "pairing": pairing,
                        "metric_pair": pname,
                        "n_draws": N_DRAWS,
                        "pearson_r": st["pearson_r"],
                        "pearson_p": st["pearson_p"],
                        "spearman_r": st["spearman_r"],
                        "spearman_p": st["spearman_p"],
                        "phi_soma_CDMD_median": float(np.median(post_phi_c)),
                        "phi_soma_CDMD_iqr": float(np.percentile(post_phi_c, 75) - np.percentile(post_phi_c, 25)),
                        "phi_soma_C2_median": float(np.median(post_phi_2)),
                        "post_V_ratio_median": float(np.median(post_V_ratio)),
                        "post_V_ratio_iqr": float(np.percentile(post_V_ratio, 75) - np.percentile(post_V_ratio, 25)),
                        "V_ratio_median": float(np.median(V_ratio)),
                        "dchi2_tr_median": float(np.median(dchi2_tr)),
                    })

            print(f"  {noise_name:11s} | {mode_name:9s} finished in {time.time() - tm:.2f}s", flush=True)

    draw_df = pd.DataFrame(draw_rows)
    sum_df = pd.DataFrame(sum_rows)
    draw_csv = TABLES_DIR / "synthetic_noise_null.csv"
    sum_csv = TABLES_DIR / "synthetic_noise_null_summary.csv"
    draw_df.to_csv(draw_csv, index=False)
    sum_df.to_csv(sum_csv, index=False)
    print(f"[Part 2] Saved {draw_csv.name} ({len(draw_df)} rows) and {sum_csv.name} ({len(sum_df)} rows) in {time.time() - t0:.2f}s", flush=True)


def main():
    t_all = time.time()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Voronoi MADI libraries...", flush=True)
    lib_cdmd = pas.Lib(LIB_CDMD_PATH, vi_min=VI_MIN, vi_max=VI_MAX)
    lib_c2 = pas.Lib(LIB_C2_PATH, vi_min=VI_MIN, vi_max=VI_MAX)
    assert lib_cdmd.N == lib_c2.N == 74613

    run_within_cdmd_beta(lib_cdmd)
    run_synthetic_null(lib_cdmd, lib_c2)
    print(f"\nAll Phase 4 tasks completed in {time.time() - t_all:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
