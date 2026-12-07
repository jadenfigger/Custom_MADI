"""Extract locked 12-ROI signals (erode 0, 1, 2), distance-transform transects, and SNR/Rician controls across CDMD.

Preregistered Phase 2a script for:
  analysis/phisoma_transect_validation/DESIGN_AND_PREREGISTRATION.md

Sessions processed:
  - real_ses01 : sub-001..sub-014, ses-01, part-real (n = 14)
  - real_ses02 : sub-001..sub-007, ses-02, part-real (n = 7)
  - mag_ses01  : sub-001..sub-014, ses-01, magnitude (n = 14), extracted as BOTH:
      * mag_raw_ses01  (raw shell averages)
      * mag_rice_ses01 (exact inverse-M1 Rice-mean debiased shell averages)

Rician debiasing documentation:
  - `madi-prep` shell averages are raw (unnormalized) arithmetic means across directions.
  - `desc-mppcasigma_dwi.nii.gz` exists on disk ONLY for `sub-001` `ses-01` (and underestimates
    effective noise ~0.45% of S0 due to spatial interpolation correlations, as documented in
    `analysis/cdmd_cohort/nexi_mezzano/fit_allb.py`), whereas `desc-b0sd_dwi.nii.gz` exists
    for all 14 `ses-01` subjects (`sub-001..014`).
  - Following `fit_allb.py` (and empirically verified across all 14 paired subjects against
    `part-real` at b=6000 and b=9850), the effective per-DWI Rician noise floor is
        sigma_eff = K_NOISE * b0sd,   with K_NOISE = 0.544.
  - For each shell-averaged magnitude <M> and per-voxel sigma = sigma_eff > 0, we invert the
    exact Rice first moment:
        M1(nu; sigma) = sigma * sqrt(pi/2) * L_{1/2}(-nu^2 / (2*sigma^2))
                      = sigma * sqrt(pi/2) * [(1 + 2z)*i0e(z) + 2z*i1e(z)],  z = (nu/sigma)^2 / 4,
    solving M1(S_debias; sigma) = <M> via dense lookup table + safeguarded Newton-Raphson,
    setting S_debias = 0 when <M> <= sigma * sqrt(pi/2). Both b0 and each shell average are
    debiased with sigma_eff, then normalized by S_debias(b0).
  - A sensitivity variant using unscaled `1.0 * b0sd` (`mag_rice_b0sd1x_ses01`) is also stored
    in the .npz alongside `sub-001` `mppcasigma` diagnostics.

Outputs:
  - analysis/phisoma_transect_validation/work/cdmd_roi_signals.npz
  - analysis/phisoma_transect_validation/tables/cdmd_roi_qc.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
from scipy.special import i0e, i1e

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "analysis/cdmd_cohort/scripts"))
import common as C  # noqa: E402

STUDY_ROOT = REPO / "analysis/phisoma_transect_validation"
WORK_DIR = STUDY_ROOT / "work"
TABLES_DIR = STUDY_ROOT / "tables"

PREP_ALLB = C.DERIV / "madi-prep-allb"

# Effective per-DWI thermal noise calibration from fit_allb.py (reproduces magnitude floor from part-real)
K_NOISE = 0.544

# Locked 12 ROIs ordered by preregistered histological rank (1..12)
LOCKED_ROIS = [
    ("Brainstem",         1,  "A_WM", [16]),
    ("Cerebellar_WM",     2,  "A_WM", [7, 46]),
    ("Cerebral_WM",       3,  "A_WM", [2, 41]),
    ("Thalamus",          4,  "B_GM", [10, 49]),
    ("Putamen",           5,  "B_GM", [12, 51]),
    ("Hippocampus",       6,  "B_GM", [17, 53]),
    ("Caudate",           7,  "B_GM", [11, 50]),
    ("Precentral_M1",     8,  "B_GM", [1024, 2024]),
    ("Cortical_GM_Mean",  9,  "B_GM", list(range(1000, 1036)) + list(range(2000, 2036))),
    ("Postcentral_S1",    10, "B_GM", [1022, 2022]),
    ("Pericalcarine_V1",  11, "B_GM", [1021, 2021]),
    ("Cerebellar_Cortex", 12, "B_GM", [8, 47]),
]
ROI_NAMES = [r[0] for r in LOCKED_ROIS]
ROI_HIST_RANK = np.array([r[1] for r in LOCKED_ROIS], dtype=np.int32)
ROI_GROUP = [r[2] for r in LOCKED_ROIS]
ERODE_LEVELS = np.array([0, 1, 2], dtype=np.int32)

B19 = np.array([1500.0, 2400.0, 3450.0, 4750.0, 6000.0], dtype=np.float64)
B49 = np.array([2300.0, 4250.0, 6750.0, 9850.0], dtype=np.float64)
SHELLS_B = np.concatenate([B19, B49])
SHELLS_DELTA = np.array([19.0] * 5 + [49.0] * 4, dtype=np.float64)

CONN6 = generate_binary_structure(3, 1)

# Precompute dense lookup table for Rice first moment g(r) = M1(r*sigma; sigma) / sigma
_R_STEP = 0.001
_R_MAX = 80.0
_R_GRID = np.arange(0.0, _R_MAX + _R_STEP * 0.5, _R_STEP, dtype=np.float64)
_Z_GRID = 0.25 * _R_GRID * _R_GRID
_SQRT_PI_2 = np.sqrt(0.5 * np.pi)
_G_TAB = _SQRT_PI_2 * ((1.0 + 2.0 * _Z_GRID) * i0e(_Z_GRID) + 2.0 * _Z_GRID * i1e(_Z_GRID))


def inv_m1_rician(m_obs: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Exact inverse Rice first moment S_debias = M1^{-1}(<M>; sigma).

    Sets S_debias = 0 when <M> <= sigma * sqrt(pi/2).
    Uses lookup-table interpolation on [0, 80] + asymptotic seed above 80, followed
    by 3 safeguarded Newton-Raphson iterations with the exact analytic derivative
    g'(r) = 0.5 * sqrt(pi/2) * r * (i0e(r^2/4) + i1e(r^2/4)).
    """
    m = np.asarray(m_obs, dtype=np.float64)
    s = np.asarray(sigma, dtype=np.float64)
    out = np.zeros_like(m, dtype=np.float64)

    valid_sig = np.isfinite(s) & (s > 0.0) & np.isfinite(m)
    # If sigma <= 0, pass positive signal through unadjusted
    no_noise = np.isfinite(s) & (s <= 0.0) & np.isfinite(m)
    out[no_noise] = np.maximum(m[no_noise], 0.0)

    y = np.zeros_like(m, dtype=np.float64)
    y[valid_sig] = m[valid_sig] / s[valid_sig]

    mid = valid_sig & (y > _SQRT_PI_2) & (y < _G_TAB[-1])
    hi = valid_sig & (y >= _G_TAB[-1])
    act = mid | hi
    if not np.any(act):
        return out

    r = np.zeros_like(m, dtype=np.float64)
    r[mid] = np.interp(y[mid], _G_TAB, _R_GRID)
    r[hi] = 0.5 * (y[hi] + np.sqrt(np.maximum(y[hi] * y[hi] - 2.0, 0.0)))

    ra = r[act]
    ya = y[act]
    for _ in range(3):
        za = 0.25 * ra * ra
        ga = _SQRT_PI_2 * ((1.0 + 2.0 * za) * i0e(za) + 2.0 * za * i1e(za))
        gpa = 0.5 * _SQRT_PI_2 * ra * (i0e(za) + i1e(za))
        step = np.where(gpa > 1e-12, (ga - ya) / gpa, 0.0)
        ra = np.maximum(ra - step, 0.0)

    out[act] = ra * s[act]
    return out


def log_pchip_ratio_4250(s9: np.ndarray) -> float:
    """Compute S(D49, b=4250) / S_interp(D19, b=4250) via log-PCHIP on D19 shells."""
    if s9 is None or not np.all(np.isfinite(s9)):
        return np.nan
    s19 = s9[:5]
    s49_4250 = s9[6]
    if np.any(s19 <= 0.0) or s49_4250 <= 0.0:
        return np.nan
    interp = PchipInterpolator(B19, np.log(s19))
    s19_4250 = float(np.exp(interp(4250.0)))
    if not np.isfinite(s19_4250) or s19_4250 <= 0.0:
        return np.nan
    return float(s49_4250 / s19_4250)


def load_session_volumes(sub: str, ses: str, part: str, debias_mode: str = "none"):
    """Load RAS-oriented 9-shell raw volumes, b0, ADC, QC mask, seg, brain mask, and optional noise map.

    debias_mode:
      - 'none': use raw/part-real volumes as stored in madi-prep
      - 'rice_k': inverse-M1 Rice debiasing using sigma = K_NOISE * b0sd (requires part='mag', ses='ses-01')
      - 'rice_1x': inverse-M1 Rice debiasing using sigma = 1.0 * b0sd
    """
    mf, sf = C.seg_files(sub, ses, part)
    mask = C.load_ras(mf)[0] > 0
    seg = np.rint(C.load_ras(sf)[0]).astype(np.int32)

    f19 = C.prep_file(sub, ses, part, 19)
    f49 = C.prep_file(sub, ses, part, 49)
    bv19 = np.loadtxt(C.prep_file(sub, ses, part, 19, "bval")).ravel()
    bv49 = np.loadtxt(C.prep_file(sub, ses, part, 49, "bval")).ravel()
    assert np.allclose(bv19, [0, 1500, 2400, 3450, 4750, 6000]), f"Unexpected D19 bvals in {f19}: {bv19}"
    assert np.allclose(bv49, [0, 2300, 4250, 6750, 9850]), f"Unexpected D49 bvals in {f49}: {bv49}"

    d19 = C.load_ras(f19, None, np.float64)[0]
    d49 = C.load_ras(f49, None, np.float64)[0]

    pre = "part-real_" if part == "real" else ""
    b0sd_path = PREP_ALLB / sub / ses / "dwi" / f"{sub}_{ses}_{pre}desc-b0sd_dwi.nii.gz"
    b0sd = C.load_ras(b0sd_path, None, np.float64)[0] if b0sd_path.is_file() else None

    if debias_mode != "none":
        assert b0sd is not None, f"Missing b0sd for Rician debiasing: {b0sd_path}"
        scale = K_NOISE if debias_mode == "rice_k" else 1.0
        sig_eff = scale * b0sd
        b0 = inv_m1_rician(d19[..., 0], sig_eff)
        shells_raw = np.concatenate(
            [
                np.stack([inv_m1_rician(d19[..., j], sig_eff) for j in range(1, 6)], axis=-1),
                np.stack([inv_m1_rician(d49[..., j], sig_eff) for j in range(1, 5)], axis=-1),
            ],
            axis=-1,
        )
    else:
        b0 = d19[..., 0]
        shells_raw = np.concatenate([d19[..., 1:6], d49[..., 1:5]], axis=-1)

    s1500 = shells_raw[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        adc = np.log(b0 / s1500) / 1500.0
        s9_norm = shells_raw / b0[..., None]

    adc_ok = (b0 > 0.0) & (s1500 > 0.0) & np.isfinite(adc) & (adc <= C.ADC_MAX)
    keep = mask & adc_ok

    if b0sd is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            b0_snr = np.where(b0sd > 0, b0 / b0sd, np.nan)
            b0sd_norm = np.where(b0 > 0, b0sd / b0, np.nan)
            sigma_norm = K_NOISE * b0sd_norm
    else:
        b0_snr = None
        b0sd_norm = None
        sigma_norm = None

    return dict(
        mask=mask,
        seg=seg,
        keep=keep,
        b0=b0,
        adc=adc,
        s9_norm=s9_norm,
        b0_snr=b0_snr,
        b0sd_norm=b0sd_norm,
        sigma_norm=sigma_norm,
    )


def summarize_mask(vol: dict, sel: np.ndarray):
    """Compute summary statistics over boolean voxel selection sel."""
    n_vox = int(sel.sum())
    if n_vox == 0:
        return dict(
            n_vox=0,
            median_S9=np.full(9, np.nan, dtype=np.float64),
            mean_S9=np.full(9, np.nan, dtype=np.float64),
            iqr_S9=np.full(9, np.nan, dtype=np.float64),
            median_ADC=np.nan,
            median_b0_snr=np.nan,
            median_sigma_norm=np.nan,
            median_b0sd_norm=np.nan,
            ratio_4250=np.nan,
        )
    s9 = vol["s9_norm"][sel]  # (n_vox, 9)
    med_s9 = np.nanmedian(s9, axis=0)
    mean_s9 = np.nanmean(s9, axis=0)
    q75, q25 = np.nanpercentile(s9, [75.0, 25.0], axis=0)
    iqr_s9 = q75 - q25
    med_adc = float(np.nanmedian(vol["adc"][sel]))
    med_snr = float(np.nanmedian(vol["b0_snr"][sel])) if vol["b0_snr"] is not None else np.nan
    med_sig = float(np.nanmedian(vol["sigma_norm"][sel])) if vol["sigma_norm"] is not None else np.nan
    med_b0sd = float(np.nanmedian(vol["b0sd_norm"][sel])) if vol["b0sd_norm"] is not None else np.nan
    ratio = log_pchip_ratio_4250(med_s9)
    return dict(
        n_vox=n_vox,
        median_S9=med_s9,
        mean_S9=mean_s9,
        iqr_S9=iqr_s9,
        median_ADC=med_adc,
        median_b0_snr=med_snr,
        median_sigma_norm=med_sig,
        median_b0sd_norm=med_b0sd,
        ratio_4250=ratio,
    )


def extract_session_set(subs: list[str], ses: str, part: str, debias_mode: str, compute_transects: bool = False):
    """Extract 12 ROIs x 3 erosions (and optionally boundary transects) for a list of subjects."""
    n_sub = len(subs)
    n_roi = len(LOCKED_ROIS)
    n_ero = len(ERODE_LEVELS)

    out = {
        "subs": np.array(subs),
        "n_vox": np.zeros((n_sub, n_roi, n_ero), dtype=np.int32),
        "median_S9": np.full((n_sub, n_roi, n_ero, 9), np.nan, dtype=np.float64),
        "mean_S9": np.full((n_sub, n_roi, n_ero, 9), np.nan, dtype=np.float64),
        "iqr_S9": np.full((n_sub, n_roi, n_ero, 9), np.nan, dtype=np.float64),
        "median_ADC": np.full((n_sub, n_roi, n_ero), np.nan, dtype=np.float64),
        "median_b0_snr": np.full((n_sub, n_roi, n_ero), np.nan, dtype=np.float64),
        "median_sigma_norm": np.full((n_sub, n_roi, n_ero), np.nan, dtype=np.float64),
        "median_b0sd_norm": np.full((n_sub, n_roi, n_ero), np.nan, dtype=np.float64),
        "S49_4250_over_S19_interp4250": np.full((n_sub, n_roi, n_ero), np.nan, dtype=np.float64),
    }

    transects = None
    if compute_transects:
        transects = {
            "cerebral_wm_gm": {
                "bins": np.array([-3, -2, -1, 0, 1, 2], dtype=np.int32),
                "n_vox": np.zeros((n_sub, 6), dtype=np.int32),
                "median_S9": np.full((n_sub, 6, 9), np.nan, dtype=np.float64),
                "median_ADC": np.full((n_sub, 6), np.nan, dtype=np.float64),
            },
            "cerebral_gm_csf": {
                "bins": np.array([0, 1, 2], dtype=np.int32),
                "n_vox": np.zeros((n_sub, 3), dtype=np.int32),
                "median_S9": np.full((n_sub, 3, 9), np.nan, dtype=np.float64),
                "median_ADC": np.full((n_sub, 3), np.nan, dtype=np.float64),
            },
            "cerebellar_wm_gm": {
                "bins": np.array([-2, -1, 0, 1, 2], dtype=np.int32),
                "n_vox": np.zeros((n_sub, 5), dtype=np.int32),
                "median_S9": np.full((n_sub, 5, 9), np.nan, dtype=np.float64),
                "median_ADC": np.full((n_sub, 5), np.nan, dtype=np.float64),
            },
            "cerebellar_gm_csf": {
                "bins": np.array([0, 1, 2], dtype=np.int32),
                "n_vox": np.zeros((n_sub, 3), dtype=np.int32),
                "median_S9": np.full((n_sub, 3, 9), np.nan, dtype=np.float64),
                "median_ADC": np.full((n_sub, 3), np.nan, dtype=np.float64),
            },
        }

    for si, sub in enumerate(subs):
        vol = load_session_volumes(sub, ses, part, debias_mode=debias_mode)
        mask, seg, keep = vol["mask"], vol["seg"], vol["keep"]

        # 12 locked ROIs x 3 erosions (erode anatomical label mask before intersecting with ADC QC)
        for ri, (_name, _rank, _grp, labs) in enumerate(LOCKED_ROIS):
            anat = mask & np.isin(seg, labs)
            for ei, ero in enumerate(ERODE_LEVELS):
                if ero == 0:
                    eroded = anat
                else:
                    eroded = binary_erosion(anat, structure=CONN6, iterations=int(ero))
                sel = eroded & keep
                st = summarize_mask(vol, sel)
                out["n_vox"][si, ri, ei] = st["n_vox"]
                out["median_S9"][si, ri, ei] = st["median_S9"]
                out["mean_S9"][si, ri, ei] = st["mean_S9"]
                out["iqr_S9"][si, ri, ei] = st["iqr_S9"]
                out["median_ADC"][si, ri, ei] = st["median_ADC"]
                out["median_b0_snr"][si, ri, ei] = st["median_b0_snr"]
                out["median_sigma_norm"][si, ri, ei] = st["median_sigma_norm"]
                out["median_b0sd_norm"][si, ri, ei] = st["median_b0sd_norm"]
                out["S49_4250_over_S19_interp4250"][si, ri, ei] = st["ratio_4250"]

        # Distance-transform transects
        if compute_transects:
            cer_wm = mask & np.isin(seg, [7, 46])
            cer_gm = mask & np.isin(seg, [8, 47])
            wm = mask & np.isin(seg, [2, 41])
            gm = mask & np.isin(seg, C.REGIONS["cortical_GM"])
            csf_anat = (~mask) | (seg == 0) | np.isin(seg, C.CSF_LABELS)

            d_to_gm = distance_transform_edt(~gm)
            d_to_wm = distance_transform_edt(~wm)
            d_to_csf = distance_transform_edt(~csf_anat)

            # cerebral_wm_gm: -3, -2, -1 inside WM; 0, +1, +2 inside GM
            cb_specs = [
                (wm, d_to_gm, 2.5, 3.5),
                (wm, d_to_gm, 1.5, 2.5),
                (wm, d_to_gm, 0.5, 1.5),
                (gm, d_to_wm, 0.5, 1.5),
                (gm, d_to_wm, 1.5, 2.5),
                (gm, d_to_wm, 2.5, 3.5),
            ]
            for bi, (base_m, dmap, lo, hi) in enumerate(cb_specs):
                sel = base_m & keep & (dmap >= lo) & (dmap < hi)
                st = summarize_mask(vol, sel)
                transects["cerebral_wm_gm"]["n_vox"][si, bi] = st["n_vox"]
                transects["cerebral_wm_gm"]["median_S9"][si, bi] = st["median_S9"]
                transects["cerebral_wm_gm"]["median_ADC"][si, bi] = st["median_ADC"]

            # cerebral_gm_csf: 0, 1, 2 vox from non-brain/CSF inside cortical GM
            for bi, (lo, hi) in enumerate([(0.5, 1.5), (1.5, 2.5), (2.5, 3.5)]):
                sel = gm & keep & (d_to_csf >= lo) & (d_to_csf < hi)
                st = summarize_mask(vol, sel)
                transects["cerebral_gm_csf"]["n_vox"][si, bi] = st["n_vox"]
                transects["cerebral_gm_csf"]["median_S9"][si, bi] = st["median_S9"]
                transects["cerebral_gm_csf"]["median_ADC"][si, bi] = st["median_ADC"]

            # cerebellar_wm_gm: -2, -1 inside CerWM; 0, +1, +2 inside CerCtx
            d_to_cgm = distance_transform_edt(~cer_gm)
            d_to_cwm = distance_transform_edt(~cer_wm)
            cer_specs = [
                (cer_wm, d_to_cgm, 1.5, 2.5),
                (cer_wm, d_to_cgm, 0.5, 1.5),
                (cer_gm, d_to_cwm, 0.5, 1.5),
                (cer_gm, d_to_cwm, 1.5, 2.5),
                (cer_gm, d_to_cwm, 2.5, 3.5),
            ]
            for bi, (base_m, dmap, lo, hi) in enumerate(cer_specs):
                sel = base_m & keep & (dmap >= lo) & (dmap < hi)
                st = summarize_mask(vol, sel)
                transects["cerebellar_wm_gm"]["n_vox"][si, bi] = st["n_vox"]
                transects["cerebellar_wm_gm"]["median_S9"][si, bi] = st["median_S9"]
                transects["cerebellar_wm_gm"]["median_ADC"][si, bi] = st["median_ADC"]

            # cerebellar_gm_csf: 0, 1, 2 vox from non-brain/CSF inside cerebellar cortex
            for bi, (lo, hi) in enumerate([(0.5, 1.5), (1.5, 2.5), (2.5, 3.5)]):
                sel = cer_gm & keep & (d_to_csf >= lo) & (d_to_csf < hi)
                st = summarize_mask(vol, sel)
                transects["cerebellar_gm_csf"]["n_vox"][si, bi] = st["n_vox"]
                transects["cerebellar_gm_csf"]["median_S9"][si, bi] = st["median_S9"]
                transects["cerebellar_gm_csf"]["median_ADC"][si, bi] = st["median_ADC"]

    return out, transects


def aggregate_group(data: dict, sub_idx: np.ndarray) -> dict:
    """Compute cohort-level summaries across selected subject indices."""
    nv = data["n_vox"][sub_idx]  # (n_s, 12, 3)
    s9 = data["median_S9"][sub_idx]  # (n_s, 12, 3, 9)
    adc = data["median_ADC"][sub_idx]
    snr = data["median_b0_snr"][sub_idx]
    sig = data["median_sigma_norm"][sub_idx]
    b0sd_n = data["median_b0sd_norm"][sub_idx]
    rat = data["S49_4250_over_S19_interp4250"][sub_idx]

    n_roi, n_ero = nv.shape[1], nv.shape[2]
    n_subs = np.sum(nv > 0, axis=0).astype(np.int32)
    med_nv = np.zeros((n_roi, n_ero), dtype=np.float64)
    min_nv = np.zeros((n_roi, n_ero), dtype=np.int32)
    max_nv = np.zeros((n_roi, n_ero), dtype=np.int32)
    med_s9 = np.full((n_roi, n_ero, 9), np.nan, dtype=np.float64)
    mean_s9 = np.full((n_roi, n_ero, 9), np.nan, dtype=np.float64)
    iqr_s9 = np.full((n_roi, n_ero, 9), np.nan, dtype=np.float64)
    med_adc = np.full((n_roi, n_ero), np.nan, dtype=np.float64)
    med_snr = np.full((n_roi, n_ero), np.nan, dtype=np.float64)
    med_sig = np.full((n_roi, n_ero), np.nan, dtype=np.float64)
    med_b0sd = np.full((n_roi, n_ero), np.nan, dtype=np.float64)
    rat_on_med = np.full((n_roi, n_ero), np.nan, dtype=np.float64)
    subj_med_rat = np.full((n_roi, n_ero), np.nan, dtype=np.float64)

    for ri in range(n_roi):
        for ei in range(n_ero):
            valid = nv[:, ri, ei] > 0
            nv_v = nv[valid, ri, ei]
            if nv_v.size == 0:
                continue
            med_nv[ri, ei] = float(np.median(nv_v))
            min_nv[ri, ei] = int(np.min(nv_v))
            max_nv[ri, ei] = int(np.max(nv_v))

            s9_v = s9[valid, ri, ei, :]
            med_s9[ri, ei] = np.nanmedian(s9_v, axis=0)
            mean_s9[ri, ei] = np.nanmean(s9_v, axis=0)
            q75, q25 = np.nanpercentile(s9_v, [75.0, 25.0], axis=0)
            iqr_s9[ri, ei] = q75 - q25

            adc_v = adc[valid, ri, ei]
            if np.any(np.isfinite(adc_v)):
                med_adc[ri, ei] = float(np.nanmedian(adc_v))
            snr_v = snr[valid, ri, ei]
            if np.any(np.isfinite(snr_v)):
                med_snr[ri, ei] = float(np.nanmedian(snr_v))
            sig_v = sig[valid, ri, ei]
            if np.any(np.isfinite(sig_v)):
                med_sig[ri, ei] = float(np.nanmedian(sig_v))
            b0sd_v = b0sd_n[valid, ri, ei]
            if np.any(np.isfinite(b0sd_v)):
                med_b0sd[ri, ei] = float(np.nanmedian(b0sd_v))
            rat_v = rat[valid, ri, ei]
            if np.any(np.isfinite(rat_v)):
                subj_med_rat[ri, ei] = float(np.nanmedian(rat_v))
            rat_on_med[ri, ei] = log_pchip_ratio_4250(med_s9[ri, ei])

    return dict(
        subs=data["subs"][sub_idx],
        n_subs=n_subs,
        median_nvox=med_nv,
        min_nvox=min_nv,
        max_nvox=max_nv,
        median_S9=med_s9,
        mean_S9=mean_s9,
        iqr_S9=iqr_s9,
        median_ADC=med_adc,
        median_b0_snr=med_snr,
        median_sigma_norm=med_sig,
        median_b0sd_norm=med_b0sd,
        S49_4250_over_S19_interp4250=rat_on_med,
        subj_median_S49_over_S19_4250=subj_med_rat,
    )


def aggregate_transect(tdict: dict) -> dict:
    """Compute cohort medians for each distance-transform transect."""
    out = {}
    for tname, td in tdict.items():
        nv = td["n_vox"]
        s9 = td["median_S9"]
        adc = td["median_ADC"]
        nb = len(td["bins"])
        c_nv = np.zeros(nb, dtype=np.float64)
        c_s9 = np.full((nb, 9), np.nan, dtype=np.float64)
        c_iqr = np.full((nb, 9), np.nan, dtype=np.float64)
        c_adc = np.full(nb, np.nan, dtype=np.float64)
        c_rat = np.full(nb, np.nan, dtype=np.float64)
        for bi in range(nb):
            valid = nv[:, bi] > 0
            if not np.any(valid):
                continue
            c_nv[bi] = float(np.median(nv[valid, bi]))
            s9_v = s9[valid, bi, :]
            c_s9[bi] = np.nanmedian(s9_v, axis=0)
            q75, q25 = np.nanpercentile(s9_v, [75.0, 25.0], axis=0)
            c_iqr[bi] = q75 - q25
            c_adc[bi] = float(np.nanmedian(adc[valid, bi]))
            c_rat[bi] = log_pchip_ratio_4250(c_s9[bi])
        out[tname] = {
            **td,
            "cohort_median_nvox": c_nv,
            "cohort_median_S9": c_s9,
            "cohort_iqr_S9": c_iqr,
            "cohort_median_ADC": c_adc,
            "cohort_S49_4250_over_S19_interp4250": c_rat,
        }
    return out


def main():
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    subs_14 = [f"sub-{i:03d}" for i in range(1, 15)]
    subs_7 = [f"sub-{i:03d}" for i in range(1, 8)]

    print("[02] Extracting real_ses01 (n=14) + distance-transform transects...", flush=True)
    real_ses01, transects_raw = extract_session_set(subs_14, "ses-01", "real", "none", compute_transects=True)
    transects = aggregate_transect(transects_raw)

    print("[02] Extracting real_ses02 (n=7)...", flush=True)
    real_ses02, _ = extract_session_set(subs_7, "ses-02", "real", "none", compute_transects=False)

    print("[02] Extracting mag_raw_ses01 (n=14)...", flush=True)
    mag_raw_ses01, _ = extract_session_set(subs_14, "ses-01", "mag", "none", compute_transects=False)

    print("[02] Extracting mag_rice_ses01 (n=14, exact inv-M1 with sigma = 0.544 * b0sd)...", flush=True)
    mag_rice_ses01, _ = extract_session_set(subs_14, "ses-01", "mag", "rice_k", compute_transects=False)

    print("[02] Extracting mag_rice_b0sd1x_ses01 (n=14, sensitivity sigma = 1.0 * b0sd)...", flush=True)
    mag_rice_1x_ses01, _ = extract_session_set(subs_14, "ses-01", "mag", "rice_1x", compute_transects=False)

    groups = {
        "real_ses01": aggregate_group(real_ses01, np.arange(14)),
        "real_ses02": aggregate_group(real_ses02, np.arange(7)),
        "real_ses01_sub1to7": aggregate_group(real_ses01, np.arange(0, 7)),
        "real_ses01_sub8to14": aggregate_group(real_ses01, np.arange(7, 14)),
        "mag_raw_ses01": aggregate_group(mag_raw_ses01, np.arange(14)),
        "mag_rice_ses01": aggregate_group(mag_rice_ses01, np.arange(14)),
        "mag_rice_b0sd1x_ses01": aggregate_group(mag_rice_1x_ses01, np.arange(14)),
    }

    # Assemble flat NPZ payload
    payload = {
        "roi_names": np.array(ROI_NAMES),
        "roi_hist_rank": ROI_HIST_RANK,
        "roi_group": np.array(ROI_GROUP),
        "erode_levels": ERODE_LEVELS,
        "shells_b": SHELLS_B,
        "shells_delta": SHELLS_DELTA,
        "k_noise": np.array(K_NOISE, dtype=np.float64),
        "adc_max": np.array(C.ADC_MAX, dtype=np.float64),
        "rician_debias_formula": np.array(
            "Inverse M1 Rice-mean: M1(nu; sig) = sig*sqrt(pi/2)*[(1+2z)*i0e(z) + 2z*i1e(z)], z=(nu/sig)^2/4; "
            "S_debias = 0 if <M> <= sig*sqrt(pi/2); sig = 0.544 * desc-b0sd_dwi.nii.gz (desc-mppcasigma_dwi "
            "only exists for sub-001 and underestimates interpolated DWI noise)."
        ),
    }

    for sname, sdict in [
        ("real_ses01", real_ses01),
        ("real_ses02", real_ses02),
        ("mag_raw_ses01", mag_raw_ses01),
        ("mag_rice_ses01", mag_rice_ses01),
        ("mag_rice_b0sd1x_ses01", mag_rice_1x_ses01),
    ]:
        for k, v in sdict.items():
            payload[f"{sname}__{k}"] = v

    for gname, gdict in groups.items():
        for k, v in gdict.items():
            payload[f"group__{gname}__{k}"] = v

    for tname, td in transects.items():
        for k, v in td.items():
            payload[f"transect__{tname}__{k}"] = v

    npz_path = WORK_DIR / "cdmd_roi_signals.npz"
    np.savez_compressed(npz_path, **payload)
    print(f"[02] Saved {npz_path}", flush=True)

    # Cohort-level QC CSV (6 primary groups + sensitivity)
    rows = []
    shell_cols = [
        "S19_1500", "S19_2400", "S19_3450", "S19_4750", "S19_6000",
        "S49_2300", "S49_4250", "S49_6750", "S49_9850",
    ]
    for gname in [
        "real_ses01", "real_ses02", "real_ses01_sub1to7", "real_ses01_sub8to14",
        "mag_raw_ses01", "mag_rice_ses01", "mag_rice_b0sd1x_ses01",
    ]:
        g = groups[gname]
        for ri, (rname, hrank, rgrp, _labs) in enumerate(LOCKED_ROIS):
            for ei, ero in enumerate(ERODE_LEVELS):
                row = {
                    "group": gname,
                    "hist_rank": hrank,
                    "roi_group": rgrp,
                    "roi_name": rname,
                    "erode": int(ero),
                    "n_subs": int(g["n_subs"][ri, ei]),
                    "median_nvox": g["median_nvox"][ri, ei],
                    "min_nvox": int(g["min_nvox"][ri, ei]),
                    "max_nvox": int(g["max_nvox"][ri, ei]),
                    "median_ADC": g["median_ADC"][ri, ei],
                    "median_b0_snr": g["median_b0_snr"][ri, ei],
                    "median_sigma_norm": g["median_sigma_norm"][ri, ei],
                    "median_b0sd_norm": g["median_b0sd_norm"][ri, ei],
                    "S49_4250_over_S19_interp4250": g["S49_4250_over_S19_interp4250"][ri, ei],
                    "subj_median_S49_over_S19_4250": g["subj_median_S49_over_S19_4250"][ri, ei],
                }
                for si, scol in enumerate(shell_cols):
                    row[scol] = g["median_S9"][ri, ei, si]
                rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = TABLES_DIR / "cdmd_roi_qc.csv"
    df.to_csv(csv_path, index=False, float_format="%.6g")
    print(f"[02] Saved {csv_path} ({len(df)} rows) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
