"""Harmonized Connectome 2.0 (ds006181 sub-01) prep, non-circular T1w cortical GM mask,
and verification fit against CDMD real cortical GM.

Fixes two P0.2 issues while keeping archived Nov 20 provenance untouched:
1. Primary C2 signal uses `mag none` (direct shell mean on upstream-preprocessed
   `sub-01_preprocessed_dwi.nii.gz`, which MGH already denoised/Rician-corrected via
   `rician_correct_mppca.sh`; zero `b=50` 2nd-moment subtraction).
   For optional raw-magnitude sensitivity checks, thermal sigma is estimated strictly
   from repeated `b=0` volumes with tissue-mask-restricted normalized convolution and
   inverted via exact Rice-mean M1 LUT inversion (no zero-clamping).
2. Cortical GM mask is derived strictly from `sub-01_T1w.nii.gz` registered (rigid +
   affine mutual information) to the mean AP `b=0` volume -- using ZERO `b > 0` DWI
   shells in registration or segmentation.

Usage:
  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/c2_sub01_prep_harmonized.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from dipy.align.imaffine import (
    AffineMap,
    AffineRegistration,
    MutualInformationMetric,
    transform_centers_of_mass,
)
from dipy.align.transforms import AffineTransform3D, RigidTransform3D
from scipy import ndimage
from scipy.special import i0e, i1e
from sklearn.mixture import GaussianMixture

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas  # noqa: E402

DS = pas.REPO / "data/subjects/connectome2_ds006181"
T1_PATH = DS / "sub-01/anat/sub-01_T1w.nii.gz"
C2PRE_MAPS = pas.WORK / "c2pre_sub-01_maps.npz"
C2RAW_MAPS = pas.WORK / "c2raw_sub-01_maps.npz"
CDMD_CSV = pas.REPO / "analysis/post_abstract_strategy/cortical_decay_figures/shell_signals_and_residuals.csv"
LIB_C2 = pas.WORK / "lib_d6_D13-30_allb_rhoV2x.npz"
LIB_CDMD = pas.WORK / "lib_d8_D19-49_allb_rhoV2x.npz"
OUT_DIR = pas.WORK / "c2_sub01_harmonized"

# Canonical 9-shell subsets matching cortical_decay_figures
C2_9SHELLS = [
    (13.0, 1500.0), (13.0, 2400.0), (13.0, 3450.0), (13.0, 4750.0), (13.0, 6000.0),
    (30.0, 2300.0), (30.0, 4250.0), (30.0, 6750.0), (30.0, 9850.0),
]
CDMD_9SHELLS = [
    (19.0, 1500.0), (19.0, 2400.0), (19.0, 3450.0), (19.0, 4750.0), (19.0, 6000.0),
    (49.0, 2300.0), (49.0, 4250.0), (49.0, 6750.0), (49.0, 9850.0),
]


# ---------------------------------------------------------------------------
# Tissue-mask-restricted b=0 noise estimation & exact M1 Rice-mean LUT inversion
# ---------------------------------------------------------------------------

def estimate_b0_sigma_masked(
    b0sd_rel: np.ndarray,
    parenchyma_mask: np.ndarray,
    smooth_sigma: float = 1.5,
) -> np.ndarray:
    """Estimate normalized thermal sigma strictly from repeated b=0 volumes
    using normalized convolution restricted to `parenchyma_mask` so ventricular
    and sulcal CSF pulsatility never bleeds into cortex.
    """
    mask_f = parenchyma_mask.astype(np.float64)
    var = np.where(parenchyma_mask, np.asarray(b0sd_rel, dtype=np.float64) ** 2, 0.0)
    num = ndimage.gaussian_filter(var, sigma=smooth_sigma)
    den = ndimage.gaussian_filter(mask_f, sigma=smooth_sigma)
    # Fallback inside mask if den is tiny
    med_var = float(np.median(var[parenchyma_mask])) if np.any(parenchyma_mask) else 0.0
    var_smooth = np.where(den > 1e-6, num / np.maximum(den, 1e-6), med_var)
    return np.sqrt(np.maximum(var_smooth, 0.0))


def _rice_mean_over_sigma(snr: np.ndarray) -> np.ndarray:
    """E[M]/sigma for Rice(nu, sigma) with snr = nu / sigma (overflow-free)."""
    x = 0.25 * (snr ** 2)
    # sqrt(pi/2) * exp(-x) * ((1 + 2x) I0(x) + 2x I1(x))
    # Since i0e(x) = exp(-x) I0(x) and i1e(x) = exp(-x) I1(x), this is overflow-free!
    return np.sqrt(np.pi / 2.0) * ((1.0 + 2.0 * x) * i0e(x) + 2.0 * x * i1e(x))


def rician_m1_invert(M_obs: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Invert the Rice first moment E[M] = M1(nu, sigma) via a monotonic LUT.

    Avoids naive `sqrt(max(M^2 - 2*sigma^2, 0))` zero-clamping; values below
    the zero-signal Rice floor `sigma * sqrt(pi/2)` map smoothly to 0.
    """
    snr_grid = np.concatenate([
        np.linspace(0.0, 5.0, 2001),
        np.linspace(5.0, 30.0, 1001)[1:],
        np.linspace(30.0, 200.0, 501)[1:],
    ])
    m1_grid = _rice_mean_over_sigma(snr_grid)
    sig_safe = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-12)
    ratio = np.asarray(M_obs, dtype=np.float64) / sig_safe
    snr_hat = np.interp(ratio, m1_grid, snr_grid, left=0.0, right=np.nan)
    # For high SNR > 200, asymptotic E[M]/sigma ~ snr + 1/(2*snr)
    high = ~np.isfinite(snr_hat)
    if np.any(high):
        r_hi = ratio[high]
        snr_hat[high] = 0.5 * (r_hi + np.sqrt(np.maximum(r_hi * r_hi - 2.0, 0.0)))
    return np.where(sigma > 1e-12, snr_hat * sig_safe, M_obs)


# ---------------------------------------------------------------------------
# Non-circular T1w -> b=0 registration & 3-class tissue segmentation
# ---------------------------------------------------------------------------

def build_b0_brain_mask(b0: np.ndarray) -> np.ndarray:
    """Brain mask derived strictly from b=0 intensity (zero b>0 shells)."""
    pos = b0[b0 > 0]
    thr = 0.25 * float(np.percentile(pos, 98))
    raw_mask = b0 > thr
    labels, n_cc = ndimage.label(raw_mask)
    if n_cc > 0:
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        brain = labels == int(np.argmax(counts))
    else:
        brain = raw_mask
    brain = ndimage.binary_fill_holes(brain)
    return brain


def register_t1_to_b0(
    t1_data: np.ndarray,
    t1_affine: np.ndarray,
    b0_data: np.ndarray,
    b0_affine: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rigid + affine mutual-information registration of T1w to mean AP b=0.
    Strictly uses ONLY T1w and b=0 (zero b>0 DWI shells).
    """
    t0 = time.time()
    static = np.asarray(b0_data, dtype=np.float64)
    moving = np.asarray(t1_data, dtype=np.float64)

    # Center-of-mass initialization
    c_of_mass = transform_centers_of_mass(static, b0_affine, moving, t1_affine)

    metric = MutualInformationMetric(nbins=32, sampling_proportion=None)
    affreg = AffineRegistration(
        metric=metric,
        level_iters=[200, 100, 50],
        sigmas=[3.0, 1.0, 0.0],
        factors=[4, 2, 1],
    )

    rigid = affreg.optimize(
        static, moving, RigidTransform3D(), None,
        static_grid2world=b0_affine, moving_grid2world=t1_affine,
        starting_affine=c_of_mass.affine,
    )
    affine_map = affreg.optimize(
        static, moving, AffineTransform3D(), None,
        static_grid2world=b0_affine, moving_grid2world=t1_affine,
        starting_affine=rigid.affine,
    )
    t1_in_b0 = affine_map.transform(moving)

    # Registration diagnostics
    aff = affine_map.affine
    trans_mm = float(np.linalg.norm(aff[:3, 3]))
    # Compute MI inside b0 brain mask
    brain = build_b0_brain_mask(b0_data)
    h2d, _, _ = np.histogram2d(
        t1_in_b0[brain], static[brain], bins=32,
    )
    pxy = h2d / np.maximum(h2d.sum(), 1.0)
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0
    mi_nats = float(np.sum(pxy[nz] * np.log(pxy[nz] / (px * py)[nz])))

    info = dict(
        method="dipy_MI_rigid_then_affine_T1w_to_b0_only",
        elapsed_s=round(time.time() - t0, 2),
        translation_norm_mm=round(trans_mm, 3),
        mi_nats_in_brain=round(mi_nats, 4),
        affine_matrix=aff.tolist(),
    )
    return t1_in_b0.astype(np.float32), aff, info


def segment_t1_b0_tissues(
    t1_in_b0: np.ndarray,
    b0: np.ndarray,
    brain_mask: np.ndarray,
    voxel_sizes_mm: tuple[float, float, float],
    bias_sigma_vox: float = 8.0,
) -> tuple[np.ndarray, dict]:
    """3-class (CSF / GM / WM) 2D GMM segmentation on bias-free (log(T1w/b0), b0_bc)
    inside brain_mask, followed by morphological cortical-ribbon vs deep-GM separation.

    Physics motivation:
    - log(T1w / b0) cancels the shared 72-channel receive coil sensitivity B1- directly
      while amplifying tissue contrast monotonically (CSF << GM << WM, since T1w is
      CSF < GM < WM and T2-weighted b0 is WM < GM < CSF).
    - b0_bc = b0 / smooth_in_brain(b0) removes low-frequency coil shading while
      preserving ventricular/sulcal hyperintense CSF contrast.
    - Strictly uses ONLY T1w and b=0 (zero b > 0 DWI shells).

    Labels returned in `seg`:
      0 = background
      1 = CSF
      2 = cortical ribbon GM (outer hull distance 2..10 mm, P(GM) >= 0.5)
      3 = subcortical / deep GM (inner core > 10 mm or outer-1-voxel rim)
      4 = WM (non-deep)
      5 = deep WM (P(WM) >= 0.8 and hull distance >= 6 mm)
    """
    idx = np.flatnonzero(brain_mask)
    t1_v = t1_in_b0.ravel()[idx].astype(np.float64)
    b0_v = b0.ravel()[idx].astype(np.float64)

    # Normalized-convolution bias-field removal inside brain_mask
    mask_f = brain_mask.astype(np.float64)
    den = np.maximum(ndimage.gaussian_filter(mask_f, sigma=bias_sigma_vox), 1e-6)
    b0_smooth = ndimage.gaussian_filter(np.where(brain_mask, b0, 0.0), sigma=bias_sigma_vox) / den
    b0_bc_v = np.clip(b0_v / np.maximum(b0_smooth.ravel()[idx], 1e-6), 0.05, 3.0)
    log_ratio_v = np.log(np.maximum(t1_v, 1.0) / np.maximum(b0_v, 1.0))

    # Robust z-scaling for 2D GMM on (log(T1w/b0), b0_bc)
    X = np.column_stack([log_ratio_v, b0_bc_v])
    med = np.median(X, axis=0)
    iqr = np.maximum(np.percentile(X, 75, axis=0) - np.percentile(X, 25, axis=0), 1e-6)
    Xs = (X - med) / iqr

    gmm = GaussianMixture(n_components=3, covariance_type="full", random_state=0, n_init=5)
    gmm.fit(Xs)
    probs = gmm.predict_proba(Xs)

    # Order classes strictly by posterior-weighted mean log(T1w/b0): CSF < GM < WM
    mean_lr = np.array([np.average(log_ratio_v, weights=probs[:, k]) for k in range(3)])
    order = np.argsort(mean_lr)
    csf_k, gm_k, wm_k = int(order[0]), int(order[1]), int(order[2])

    p_csf = probs[:, csf_k]
    p_gm = probs[:, gm_k]
    p_wm = probs[:, wm_k]

    lbl = np.argmax(probs, axis=1)
    hard_csf = lbl == csf_k
    hard_gm = lbl == gm_k
    hard_wm = lbl == wm_k

    # Distance from brain hull in mm to separate cortical ribbon from deep GM
    dist_mm = ndimage.distance_transform_edt(brain_mask, sampling=voxel_sizes_mm)
    dist_v = dist_mm.ravel()[idx]

    cortical_gm_v = hard_gm & (p_gm >= 0.50) & (dist_v >= 2.0) & (dist_v <= 10.0)
    subcort_gm_v = hard_gm & (~cortical_gm_v)
    deep_wm_v = hard_wm & (p_wm >= 0.80) & (dist_v >= 6.0)
    other_wm_v = hard_wm & (~deep_wm_v)

    seg = np.zeros(brain_mask.shape, dtype=np.uint8)
    seg_flat = seg.ravel()
    seg_flat[idx[hard_csf]] = 1
    seg_flat[idx[cortical_gm_v]] = 2
    seg_flat[idx[subcort_gm_v]] = 3
    seg_flat[idx[other_wm_v]] = 4
    seg_flat[idx[deep_wm_v]] = 5

    n_brain = int(brain_mask.sum())
    stats = dict(
        method="2D_GMM_on_log_T1w_over_b0_and_b0_bc",
        bias_sigma_vox=bias_sigma_vox,
        brain_voxels=n_brain,
        csf_voxels=int((seg == 1).sum()),
        csf_fraction=round(float((seg == 1).sum()) / max(n_brain, 1), 4),
        cortical_gm_voxels=int((seg == 2).sum()),
        subcortical_gm_voxels=int((seg == 3).sum()),
        wm_voxels=int(((seg == 4) | (seg == 5)).sum()),
        deep_wm_voxels=int((seg == 5).sum()),
        class_t1_medians=dict(
            csf=round(float(np.median(t1_v[hard_csf])), 2),
            cortical_gm=round(float(np.median(t1_v[cortical_gm_v])), 2),
            wm=round(float(np.median(t1_v[hard_wm])), 2),
        ),
        class_b0_medians=dict(
            csf=round(float(np.median(b0_v[hard_csf])), 2),
            cortical_gm=round(float(np.median(b0_v[cortical_gm_v])), 2),
            wm=round(float(np.median(b0_v[hard_wm])), 2),
        ),
    )
    return seg, stats


# ---------------------------------------------------------------------------
# Old circular heuristic mask (for overlap QC comparison ONLY)
# ---------------------------------------------------------------------------

def old_circular_c2_mask(d_c2: np.lib.npyio.NpzFile) -> np.ndarray:
    """Reproduce the old circular S(b=4750, Delta=13) in [0.04, 0.085) mask
    solely for quantitative overlap reporting against the new T1w cortical mask.
    """
    b0 = d_c2["b0"]
    thr = 0.3 * float(np.percentile(b0[b0 > 0], 98))
    bm = ndimage.binary_erosion(ndimage.binary_fill_holes(b0 > thr), iterations=2)
    shells = [tuple(row) for row in d_c2["shells"].tolist()]
    i50 = shells.index((13.0, 50.0))
    i4750 = shells.index((13.0, 4750.0))
    hd50 = d_c2["halfdiff"][i50].astype(np.float64)
    n50 = int(d_c2["n_dirs"][i50])
    sig = np.sqrt(np.maximum(ndimage.uniform_filter(hd50 ** 2, size=5), 0.0) * n50) / 2.0
    s4750_corr = np.sqrt(np.maximum(d_c2["msq"][i4750].astype(np.float64) - 2.0 * sig ** 2, 0.0))
    return bm & (s4750_corr >= 0.04) & (s4750_corr < 0.085)


# ---------------------------------------------------------------------------
# Verification fit: C2 harmonized cortical GM vs CDMD real cortical GM
# ---------------------------------------------------------------------------

def _fit_roi_median(
    label: str,
    y_med: np.ndarray,
    lib: pas.Lib,
    shells: list[tuple[float, float]],
    sigma_m: float = pas.SIGMA_M,
) -> list[dict]:
    """Run fixed-amp (a=1) and free-amp (a in [0.5, 1.5]) MAP & Bayes fits on a 9-shell ROI median."""
    L = lib.signals(shells, alpha=1.0)
    P = lib.true_params(alpha=1.0)
    y = y_med[None, :]
    rows = []
    for mode, amp in (("fixed_a1", None), ("free_a_0.5_1.5", (0.5, 1.5))):
        chi2, idx, a_hat = pas.profile_chi2(y, L, sigma_m, amp=amp)
        mom = pas.posterior_moments(y, lib, shells, sigma_m, alphas=(1.0,), amp=amp)
        i = int(idx[0])
        rows.append(dict(
            dataset=label,
            fit_mode=mode,
            n_shells=len(shells),
            kio_map=round(float(P["kio"][i]), 3),
            rho_map_1e6=round(float(P["rho"][i]), 4),
            V_map_pL=round(float(P["V"][i]), 3),
            vi_map=round(float(P["vi"][i]), 4),
            amp_map=round(float(a_hat[0]), 4),
            chi2_map=round(float(chi2[0]), 3),
            kio_bayes=round(float(mom["kio_mean"][0]), 3),
            kio_sd=round(float(mom["kio_sd"][0]), 3),
            rho_bayes_1e6=round(float(mom["rho_mean"][0]), 4),
            V_bayes_pL=round(float(mom["V_mean"][0]), 3),
        ))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Harmonized C2 sub-01 prep & non-circular T1w cortical mask.")
    ap.add_argument("--raw-sensitivity", action="store_true",
                    help="Also compute b=0-masked M1 Rice-mean sensitivity check on raw AP runs.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print("1. Loading C2 sub-01 preprocessed maps (mag none) and T1w ...")
    d_c2 = np.load(C2PRE_MAPS)
    b0 = d_c2["b0"].astype(np.float64)
    b0_affine = d_c2["affine"].astype(np.float64)
    b0_zooms = tuple(float(np.linalg.norm(b0_affine[:3, j])) for j in range(3))

    t1_img = nib.load(str(T1_PATH))
    t1_data = t1_img.get_fdata(dtype=np.float32)

    print("2. Registering T1w -> mean AP b=0 (rigid + affine MI, ZERO b>0 shells) ...")
    t1_in_b0, reg_aff, reg_info = register_t1_to_b0(t1_data, t1_img.affine, b0, b0_affine)
    print(f"   done in {reg_info['elapsed_s']}s; MI={reg_info['mi_nats_in_brain']} nats")

    print("3. Segmenting (T1w, b=0) into CSF / cortical GM / subcortical GM / WM ...")
    brain_mask = build_b0_brain_mask(b0)
    seg, seg_stats = segment_t1_b0_tissues(t1_in_b0, b0, brain_mask, b0_zooms)
    cort_gm = seg == 2
    deep_wm = seg == 5
    parenchyma = (seg == 2) | (seg == 3) | (seg == 4) | (seg == 5)
    print(f"   cortical GM: {seg_stats['cortical_gm_voxels']} voxels; "
          f"deep WM: {seg_stats['deep_wm_voxels']} voxels; CSF: {seg_stats['csf_voxels']} voxels")

    # Save NIfTI outputs
    t1_out = OUT_DIR / "sub-01_T1w_in_dwi.nii.gz"
    seg_out = OUT_DIR / "sub-01_tissue_seg.nii.gz"
    nib.save(nib.Nifti1Image(t1_in_b0, b0_affine), str(t1_out))
    nib.save(nib.Nifti1Image(seg, b0_affine), str(seg_out))

    # b=0 temporal SNR inside parenchyma (using repeated b=0 b0sd_rel)
    sigma_b0_masked = estimate_b0_sigma_masked(d_c2["b0sd_rel"], parenchyma, smooth_sigma=1.5)
    snr_cort_gm = float(np.median(1.0 / np.maximum(sigma_b0_masked[cort_gm], 1e-9)))
    snr_deep_wm = float(np.median(1.0 / np.maximum(sigma_b0_masked[deep_wm], 1e-9)))

    # Overlap with old circular S(b=4750) heuristic
    old_mask = old_circular_c2_mask(d_c2)
    inter = int((cort_gm & old_mask).sum())
    union = int((cort_gm | old_mask).sum())
    dice = 2.0 * inter / max(int(cort_gm.sum()) + int(old_mask.sum()), 1)
    jaccard = inter / max(union, 1)

    # Extract harmonized `mag none` shell medians on cortical GM & deep WM
    shells_all = [tuple(row) for row in d_c2["shells"].tolist()]
    shell_medians_cort_gm = {}
    shell_medians_deep_wm = {}
    for idx_s, (D, b) in enumerate(shells_all):
        vol = d_c2["mean"][idx_s]
        key = f"D{int(D)}_b{int(b)}"
        shell_medians_cort_gm[key] = round(float(np.median(vol[cort_gm])), 6)
        shell_medians_deep_wm[key] = round(float(np.median(vol[deep_wm])), 6)

    # Optional raw-magnitude sensitivity check with b=0 masked sigma + M1 LUT inversion
    raw_sens = None
    if args.raw_sensitivity and C2RAW_MAPS.exists():
        d_raw = np.load(C2RAW_MAPS)
        sig_raw = estimate_b0_sigma_masked(d_raw["b0sd_rel"], parenchyma, smooth_sigma=1.5)
        raw_shells = [tuple(row) for row in d_raw["shells"].tolist()]
        raw_sens = {}
        for idx_s, (D, b) in enumerate(raw_shells):
            m_corr = rician_m1_invert(d_raw["mean"][idx_s], sig_raw)
            raw_sens[f"D{int(D)}_b{int(b)}"] = round(float(np.median(m_corr[cort_gm])), 6)

    # Post-hoc ADC_1500 QC readout (strictly diagnostic; never used in segmentation)
    s1500 = d_c2["mean"][shells_all.index((13.0, 1500.0))].astype(np.float64)
    adc1500 = -np.log(np.clip(s1500, 1e-6, 1.0)) / 1.5
    csf_mask = seg == 1
    adc1500_qc = dict(
        CSF_median_um2_per_ms=round(float(np.median(adc1500[csf_mask])), 4),
        cortical_GM_median_um2_per_ms=round(float(np.median(adc1500[cort_gm])), 4),
        deep_WM_median_um2_per_ms=round(float(np.median(adc1500[deep_wm])), 4),
    )

    qc = dict(
        signal_treatment="mag_none_upstream_mppca_rician_corrected_zero_b50_subtraction",
        registration=reg_info,
        segmentation=seg_stats,
        b0_snr_median=dict(cortical_GM=round(snr_cort_gm, 2), deep_WM=round(snr_deep_wm, 2)),
        posthoc_adc1500_qc=adc1500_qc,
        overlap_vs_old_circular_b4750_heuristic=dict(
            old_heuristic_voxels=int(old_mask.sum()),
            t1w_cortical_gm_voxels=int(cort_gm.sum()),
            intersection_voxels=inter,
            dice=round(dice, 4),
            jaccard=round(jaccard, 4),
            frac_old_in_t1w_cortical_gm=round(inter / max(int(old_mask.sum()), 1), 4),
            frac_t1w_cortical_gm_in_old=round(inter / max(int(cort_gm.sum()), 1), 4),
        ),
        shell_medians_cortical_GM_mag_none=shell_medians_cort_gm,
        shell_medians_deep_WM_mag_none=shell_medians_deep_wm,
        raw_b0_masked_M1_sensitivity=raw_sens,
        elapsed_total_s=round(time.time() - t_start, 2),
    )
    qc_path = OUT_DIR / "qc_summary.json"
    qc_path.write_text(json.dumps(qc, indent=2), encoding="utf-8")
    print(f"4. Wrote {t1_out.name}, {seg_out.name}, {qc_path.name}")
    print(f"   Overlap vs old circular mask: Dice={dice:.3f}, Jaccard={jaccard:.3f} "
          f"({inter}/{int(old_mask.sum())} old voxels inside T1w cortical GM)")

    # 5. Verification fit: C2 harmonized cortical GM vs CDMD real cortical GM
    print("5. Running verification fit: C2 harmonized cortical GM vs CDMD real cortical GM ...")
    y_c2_harm = np.array([
        float(np.median(d_c2["mean"][shells_all.index((D, b))][cort_gm]))
        for D, b in C2_9SHELLS
    ])
    # Also compute C2 old circular mask + mag none for direct ablation comparison
    y_c2_old_magnone = np.array([
        float(np.median(d_c2["mean"][shells_all.index((D, b))][old_mask]))
        for D, b in C2_9SHELLS
    ])
    # Load CDMD real cortical GM 9-shell medians from archived CSV
    cdmd_rows = []
    with open(CDMD_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["dataset"] == "CDMD sub-002":
                cdmd_rows.append(row)
    y_cdmd_real = np.array([float(r["observed"]) for r in cdmd_rows])
    assert len(y_cdmd_real) == 9

    lib_c2 = pas.Lib(LIB_C2)
    lib_cdmd = pas.Lib(LIB_CDMD)

    fit_rows = []
    fit_rows += _fit_roi_median("C2_sub01_harmonized_T1w_cortGM_magnone", y_c2_harm, lib_c2, C2_9SHELLS)
    fit_rows += _fit_roi_median("C2_sub01_old_heuristic_magnone", y_c2_old_magnone, lib_c2, C2_9SHELLS)
    fit_rows += _fit_roi_median("CDMD_sub002_real_cortGM", y_cdmd_real, lib_cdmd, CDMD_9SHELLS)

    csv_path = OUT_DIR / "harmonized_cortical_fit_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fit_rows[0].keys()))
        w.writeheader()
        w.writerows(fit_rows)

    print(f"   Wrote {csv_path.name}:")
    for r in fit_rows:
        print(f"   {r['dataset']:40s} [{r['fit_mode']:14s}] "
              f"kio={r['kio_map']:5.1f} (Bayes {r['kio_bayes']:5.1f}+/-{r['kio_sd']:4.1f}) "
              f"rho={r['rho_map_1e6']:.3f}M  V={r['V_map_pL']:.2f}pL  amp={r['amp_map']:.3f}  chi2={r['chi2_map']:.2f}")


if __name__ == "__main__":
    main()
