"""Strictly T1w-only multi-atlas FreeSurfer aparc+aseg fusion onto Connectome 2.0
sub-01 and extraction of all 12 locked ROIs and boundary-transect signals.

Zero b > 0 DWI leakage in registration or segmentation:
1. Target C2 sub-01 1.0 mm T1w (already skull-stripped) is bias-corrected inside
   its T1w > 0 mask via degree-3 3D log-polynomial fitting (tissue quantiles
   p15..p99.5) to remove 72-channel receive coil shading.
2. Five CDMD 1.0 mm bias-corrected T1w atlases (sub-001..sub-005 ses-01) are
   masked by their anatomical brain masks, reoriented to canonical RAS, and
   registered to C2 sub-01 T1w via dipy Affine (COM -> Translation -> Rigid ->
   Affine, MutualInformationMetric) + SymmetricDiffeomorphicRegistration
   (CCMetric(3)).
3. Warped 1.0 mm aparc+aseg volumes (nearest-neighbor) are fused by voxelwise
   majority vote with correlation-weighted tie-breaking.
4. The fused 1.0 mm aparc+aseg is warped to C2 sub-01 2.0 mm DWI space using the
   exact T1w -> b=0 affine matrix from `c2_sub01_harmonized/qc_summary.json`
   (verified bit-exact against `sub-01_T1w_in_dwi.nii.gz`, zero b > 0 shells).
5. Registration Dice QC, visual 3-plane QA figure, 12 locked ROIs at erode=0/1/2,
   and continuous signed Euclidean distance-transform boundary transects are
   extracted from `c2pre_sub-01_maps.npz` (mag none).

Usage:
  python analysis/phisoma_transect_validation/scripts/01_c2_atlas_fusion_and_extract.py
"""
from __future__ import annotations

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
from scipy import ndimage
from dipy.align.imaffine import (
    AffineMap,
    AffineRegistration,
    MutualInformationMetric,
    transform_centers_of_mass,
)
from dipy.align.imwarp import SymmetricDiffeomorphicRegistration
from dipy.align.metrics import CCMetric
from dipy.align.transforms import (
    AffineTransform3D,
    RigidTransform3D,
    TranslationTransform3D,
)

REPO = Path(__file__).resolve().parents[3]
VAL_ROOT = REPO / "analysis/phisoma_transect_validation"
WORK_DIR = VAL_ROOT / "work"
TABLE_DIR = VAL_ROOT / "tables"
FIG_DIR = VAL_ROOT / "figures"

C2_T1_PATH = REPO / "data/subjects/connectome2_ds006181/sub-01/anat/sub-01_T1w.nii.gz"
C2_PRE_MAPS = REPO / "analysis/post_abstract_strategy/work/c2pre_sub-01_maps.npz"
C2_HARM_DIR = REPO / "analysis/post_abstract_strategy/work/c2_sub01_harmonized"
C2_T1_IN_DWI_PATH = C2_HARM_DIR / "sub-01_T1w_in_dwi.nii.gz"
C2_TISSUE_SEG_PATH = C2_HARM_DIR / "sub-01_tissue_seg.nii.gz"
C2_HARM_QC_PATH = C2_HARM_DIR / "qc_summary.json"

CDMD_DERIV = REPO / "data/subjects/cdmd/derivatives/cdmd"
ATLAS_SUBS = ["sub-001", "sub-002", "sub-003", "sub-004", "sub-005"]

# Exact 9 A8 shells on C2 (Delta in ms, b in s/mm^2)
C2_A8_SHELLS = [
    (13.0, 1500.0),
    (13.0, 2400.0),
    (13.0, 3450.0),
    (13.0, 4750.0),
    (13.0, 6000.0),
    (30.0, 2300.0),
    (30.0, 4250.0),
    (30.0, 6750.0),
    (30.0, 9850.0),
]

CORTICAL_LABELS = list(range(1000, 1036)) + list(range(2000, 2036))
SUBCORTICAL_LABELS = [10, 11, 12, 13, 17, 18, 26, 49, 50, 51, 52, 53, 54, 58]
WM_ALL_LABELS = [2, 41, 7, 46]
CSF_LABELS = [4, 43, 14, 15, 24]

# Preregistered 12-ROI Cytoarchitectonic Ladder (Ranks 1..12)
# rule: 'wm' -> seg in (4,5); 'cgm' -> seg == 2; 'non_csf' -> seg != 1 & t1_in_dwi > 0
LOCKED_ROIS = [
    ("Brainstem", 1, "Group_A_WM", [16], "non_csf"),
    ("Cerebellar_WM", 2, "Group_A_WM", [7, 46], "non_csf"),
    ("Cerebral_WM", 3, "Group_A_WM", [2, 41], "wm"),
    ("Thalamus", 4, "Group_B_GM", [10, 49], "non_csf"),
    ("Putamen", 5, "Group_B_GM", [12, 51], "non_csf"),
    ("Hippocampus", 6, "Group_B_GM", [17, 53], "non_csf"),
    ("Caudate", 7, "Group_B_GM", [11, 50], "non_csf"),
    ("Precentral_M1", 8, "Group_B_GM", [1024, 2024], "cgm"),
    ("Cortical_GM_Mean", 9, "Group_B_GM", CORTICAL_LABELS, "cgm"),
    ("Postcentral_S1", 10, "Group_B_GM", [1022, 2022], "cgm"),
    ("Pericalcarine_V1", 11, "Group_B_GM", [1021, 2021], "cgm"),
    ("Cerebellar_Cortex", 12, "Group_B_GM", [8, 47], "non_csf"),
]


def poly3_bias_correct(t1_data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Remove smooth 72-ch receive coil shading inside brain mask via degree-3
    3D polynomial fit in log-intensity space over p15..p99.5 tissue voxels.
    """
    p15, p995 = np.percentile(t1_data[mask], [15.0, 99.5])
    fit_m = mask & (t1_data > p15) & (t1_data < p995)
    coords = np.argwhere(fit_m)
    mid = np.array(t1_data.shape, dtype=np.float64) / 2.0
    x, y, z = ((coords - mid) / mid).T
    A = np.column_stack(
        [(x ** i) * (y ** j) * (z ** k) for i in range(4) for j in range(4 - i) for k in range(4 - i - j)]
    )
    coef, *_ = np.linalg.lstsq(A, np.log(t1_data[fit_m]), rcond=None)

    all_c = np.argwhere(mask)
    xa, ya, za = ((all_c - mid) / mid).T
    Aa = np.column_stack(
        [(xa ** i) * (ya ** j) * (za ** k) for i in range(4) for j in range(4 - i) for k in range(4 - i - j)]
    )
    out = np.zeros_like(t1_data, dtype=np.float64)
    out[mask] = np.exp(np.log(np.clip(t1_data[mask], 1.0, p995)) - Aa @ coef)
    out *= 75.0 / np.median(out[mask])
    return out


def crop_to_mask(
    vol: np.ndarray, affine: np.ndarray, mask: np.ndarray, pad: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    nz = np.argwhere(mask)
    lo = np.maximum(nz.min(axis=0) - pad, 0)
    hi = np.minimum(nz.max(axis=0) + pad + 1, vol.shape)
    cropped = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].copy()
    new_aff = affine.copy()
    new_aff[:3, 3] = affine[:3, :3] @ lo + affine[:3, 3]
    return cropped, new_aff


def register_single_atlas(args: tuple) -> dict:
    """Worker: register one CDMD atlas T1w -> C2 bias-corrected T1w (Affine + SyN)."""
    sub, c2_crop, crop_aff, full_shape, full_aff = args
    t0 = time.time()

    anat_dir = CDMD_DERIV / sub / "ses-01/anat"
    t1_img = nib.load(str(anat_dir / f"{sub}_ses-01_desc-biascorr_T1w.nii.gz"))
    bm_img = nib.load(str(anat_dir / f"{sub}_ses-01_desc-brain_mask.nii.gz"))
    seg_img = nib.load(str(anat_dir / f"{sub}_ses-01_desc-aparcaseg_dseg.nii.gz"))

    atl_bm = bm_img.get_fdata() > 0
    atl_t1_masked = t1_img.get_fdata(dtype=np.float64) * atl_bm

    # Reorient CDMD atlas (LAS) to canonical RAS to match C2 sub-01 (RAS)
    atl_t1_ras = nib.as_closest_canonical(nib.Nifti1Image(atl_t1_masked, t1_img.affine))
    atl_seg_ras = nib.as_closest_canonical(nib.Nifti1Image(seg_img.get_fdata(dtype=np.float64), seg_img.affine))

    atl_d = atl_t1_ras.get_fdata(dtype=np.float64)
    atl_s = atl_seg_ras.get_fdata(dtype=np.float64)
    atl_a = atl_t1_ras.affine

    atl_crop, atl_crop_aff = crop_to_mask(atl_d, atl_a, atl_d > 0, pad=10)

    com = transform_centers_of_mass(c2_crop, crop_aff, atl_crop, atl_crop_aff)
    metric_mi = MutualInformationMetric(nbins=32, sampling_proportion=0.1)
    affreg = AffineRegistration(
        metric=metric_mi,
        level_iters=[80, 40, 20],
        sigmas=[3.0, 1.0, 0.0],
        factors=[4, 2, 1],
        verbosity=0,
    )
    tr = affreg.optimize(
        c2_crop, atl_crop, TranslationTransform3D(), None,
        static_grid2world=crop_aff, moving_grid2world=atl_crop_aff,
        starting_affine=com.affine,
    )
    rg = affreg.optimize(
        c2_crop, atl_crop, RigidTransform3D(), None,
        static_grid2world=crop_aff, moving_grid2world=atl_crop_aff,
        starting_affine=tr.affine,
    )
    af = affreg.optimize(
        c2_crop, atl_crop, AffineTransform3D(), None,
        static_grid2world=crop_aff, moving_grid2world=atl_crop_aff,
        starting_affine=rg.affine,
    )
    t_aff = time.time() - t0

    t1 = time.time()
    sdr = SymmetricDiffeomorphicRegistration(CCMetric(3), level_iters=[20, 15, 10])
    mapping = sdr.optimize(
        c2_crop, atl_crop,
        static_grid2world=crop_aff, moving_grid2world=atl_crop_aff,
        prealign=af.affine,
    )
    t_syn = time.time() - t1

    w_crop = mapping.transform(atl_crop)
    m_ov = (c2_crop > 0) & (w_crop > 0)
    corr = float(np.corrcoef(c2_crop[m_ov], w_crop[m_ov])[0, 1])
    mask_dice = float(2.0 * m_ov.sum() / max(int((c2_crop > 0).sum() + (w_crop > 0).sum()), 1))

    w_seg_full = np.rint(
        mapping.transform(
            atl_s,
            interpolation="nearest",
            image_world2grid=np.linalg.inv(atl_a),
            out_shape=full_shape,
            out_grid2world=full_aff,
        )
    ).astype(np.int32)

    return dict(
        sub=sub,
        corr=corr,
        mask_dice=mask_dice,
        affine_s=round(t_aff, 2),
        syn_s=round(t_syn, 2),
        total_s=round(time.time() - t0, 2),
        warped_seg=w_seg_full,
    )


def majority_vote_fusion(
    warped_segs: list[np.ndarray],
    corrs: list[float],
    target_mask: np.ndarray,
) -> np.ndarray:
    """Voxelwise majority vote across N warped label maps, breaking ties by
    total atlas correlation weight (and single best atlas correlation).
    """
    n_atl = len(warped_segs)
    order = np.argsort(corrs)[::-1]  # best atlas first
    sorted_segs = [warped_segs[i] for i in order]
    sorted_w = np.array([corrs[i] for i in order], dtype=np.float64)

    active = target_mask.copy()
    for s in sorted_segs:
        active |= s > 0
    idx = np.flatnonzero(active)
    M = np.stack([s.ravel()[idx] for s in sorted_segs], axis=1)  # (N_act, 5)

    # Compute vote scores: count * 100 + sum_of_corr_weights (strictly breaks any count tie)
    # Vectorized over the 5 columns
    best_lbl = np.zeros(len(idx), dtype=np.int32)
    best_score = np.full(len(idx), -1.0, dtype=np.float64)

    # First check fast path where all 5 agree
    all_eq = np.all(M == M[:, [0]], axis=1)
    best_lbl[all_eq] = M[all_eq, 0]

    rem = np.flatnonzero(~all_eq)
    Mr = M[rem]
    scores = np.zeros((len(rem), n_atl), dtype=np.float64)
    for j in range(n_atl):
        cand = Mr[:, [j]]
        eq = Mr == cand
        # Prefer non-zero only via genuine vote; count + correlation tie-breaker
        counts = eq.sum(axis=1)
        w_sum = eq @ sorted_w
        # Tiny tie-breaker 1e-6 * (n_atl - j) if exact float sum tied
        scores[:, j] = counts * 100.0 + w_sum + 1e-6 * (n_atl - j)
    win_col = np.argmax(scores, axis=1)
    best_lbl[rem] = Mr[np.arange(len(rem)), win_col]

    fused = np.zeros(target_mask.shape, dtype=np.int32)
    fused.ravel()[idx] = best_lbl
    return fused


def dice_score(a: np.ndarray, b: np.ndarray) -> float:
    denom = int(a.sum()) + int(b.sum())
    return float(2.0 * np.sum(a & b) / denom) if denom > 0 else 0.0


def estimate_b0_sigma_masked(
    b0sd_rel: np.ndarray,
    parenchyma_mask: np.ndarray,
    smooth_sigma: float = 1.5,
) -> np.ndarray:
    mask_f = parenchyma_mask.astype(np.float64)
    var = np.where(parenchyma_mask, np.asarray(b0sd_rel, dtype=np.float64) ** 2, 0.0)
    num = ndimage.gaussian_filter(var, sigma=smooth_sigma)
    den = ndimage.gaussian_filter(mask_f, sigma=smooth_sigma)
    med_var = float(np.median(var[parenchyma_mask])) if np.any(parenchyma_mask) else 0.0
    var_smooth = np.where(den > 1e-6, num / np.maximum(den, 1e-6), med_var)
    return np.sqrt(np.maximum(var_smooth, 0.0))


def summarize_mask(
    mask: np.ndarray,
    dwi_a8: np.ndarray,
    dwi_all16: np.ndarray,
    adc: np.ndarray,
    sigma_b0: np.ndarray,
) -> dict:
    n = int(mask.sum())
    if n == 0:
        return dict(
            n_vox=0,
            medians_a8=np.full(dwi_a8.shape[0], np.nan),
            means_a8=np.full(dwi_a8.shape[0], np.nan),
            iqrs_a8=np.full(dwi_a8.shape[0], np.nan),
            q25_a8=np.full(dwi_a8.shape[0], np.nan),
            q75_a8=np.full(dwi_a8.shape[0], np.nan),
            medians_all16=np.full(dwi_all16.shape[0], np.nan),
            means_all16=np.full(dwi_all16.shape[0], np.nan),
            iqrs_all16=np.full(dwi_all16.shape[0], np.nan),
            adc_mean=np.nan,
            adc_median=np.nan,
            adc_iqr=np.nan,
            sigma_b0_median=np.nan,
            snr_b0_median=np.nan,
            snr_b0_mean=np.nan,
        )
    X8 = dwi_a8[:, mask].T.astype(np.float64)      # (n, 9)
    X16 = dwi_all16[:, mask].T.astype(np.float64)  # (n, 16)
    a_v = adc[mask].astype(np.float64)
    s_v = sigma_b0[mask].astype(np.float64)
    snr_v = 1.0 / np.maximum(s_v, 1e-9)

    q25_8 = np.percentile(X8, 25, axis=0)
    q75_8 = np.percentile(X8, 75, axis=0)
    q25_16 = np.percentile(X16, 25, axis=0)
    q75_16 = np.percentile(X16, 75, axis=0)
    return dict(
        n_vox=n,
        medians_a8=np.median(X8, axis=0),
        means_a8=np.mean(X8, axis=0),
        iqrs_a8=q75_8 - q25_8,
        q25_a8=q25_8,
        q75_a8=q75_8,
        medians_all16=np.median(X16, axis=0),
        means_all16=np.mean(X16, axis=0),
        iqrs_all16=q75_16 - q25_16,
        adc_mean=float(np.mean(a_v)),
        adc_median=float(np.median(a_v)),
        adc_iqr=float(np.percentile(a_v, 75) - np.percentile(a_v, 25)),
        sigma_b0_median=float(np.median(s_v)),
        snr_b0_median=float(np.median(snr_v)),
        snr_b0_mean=float(np.mean(snr_v)),
    )


def compute_boundary_transect(
    neg_mask: np.ndarray,
    pos_mask: np.ndarray,
    bins: list[int],
    dwi_a8: np.ndarray,
    dwi_all16: np.ndarray,
    adc: np.ndarray,
    sigma_b0: np.ndarray,
) -> dict:
    """Signed Euclidean distance in voxels across interface between neg_mask and pos_mask:
    neg_mask voxels get negative distance (-1 = adjacent to pos_mask, -2, -3, ...),
    pos_mask voxels get non-negative distance (0 = adjacent to neg_mask, +1, +2, ...).
    """
    d_pos_to_neg = ndimage.distance_transform_edt(~neg_mask) - 1.0
    d_neg_to_pos = -ndimage.distance_transform_edt(~pos_mask)
    signed_d = np.where(pos_mask, d_pos_to_neg, np.where(neg_mask, d_neg_to_pos, np.nan))
    valid = neg_mask | pos_mask
    d_bin = np.rint(signed_d).astype(np.int32)

    out_nvox = []
    out_med8, out_mean8, out_iqr8 = [], [], []
    out_med16 = []
    out_adc_med, out_snr_med, out_frac_pos = [], [], []
    for b in bins:
        m = valid & (d_bin == b)
        st = summarize_mask(m, dwi_a8, dwi_all16, adc, sigma_b0)
        out_nvox.append(st["n_vox"])
        out_med8.append(st["medians_a8"])
        out_mean8.append(st["means_a8"])
        out_iqr8.append(st["iqrs_a8"])
        out_med16.append(st["medians_all16"])
        out_adc_med.append(st["adc_median"])
        out_snr_med.append(st["snr_b0_median"])
        out_frac_pos.append(float(np.mean(pos_mask[m])) if st["n_vox"] > 0 else np.nan)

    return dict(
        bins=np.array(bins, dtype=np.int32),
        nvox=np.array(out_nvox, dtype=np.int32),
        medians_a8=np.stack(out_med8, axis=0),
        means_a8=np.stack(out_mean8, axis=0),
        iqrs_a8=np.stack(out_iqr8, axis=0),
        medians_all16=np.stack(out_med16, axis=0),
        adc_median=np.array(out_adc_med, dtype=np.float64),
        snr_b0_median=np.array(out_snr_med, dtype=np.float64),
        frac_pos=np.array(out_frac_pos, dtype=np.float64),
    )


def build_qa_figure(
    t1_in_dwi_bc: np.ndarray,
    roi_masks_e0: dict[str, np.ndarray],
    dice_dict: dict,
    out_path: Path,
) -> None:
    """Create 3-plane multi-slice QA figure showing T1w_in_dwi overlaid with the 12 locked ROIs."""
    # Map each ROI to integer 1..12 (paint larger background ROIs first, specific ones on top)
    paint_order = [
        "Cerebral_WM",
        "Cortical_GM_Mean",
        "Cerebellar_Cortex",
        "Cerebellar_WM",
        "Brainstem",
        "Thalamus",
        "Putamen",
        "Hippocampus",
        "Caudate",
        "Precentral_M1",
        "Postcentral_S1",
        "Pericalcarine_V1",
    ]
    name_to_id = {name: rank for name, rank, _, _, _ in LOCKED_ROIS}
    label_vol = np.zeros(t1_in_dwi_bc.shape, dtype=np.int32)
    for nm in paint_order:
        label_vol[roi_masks_e0[nm]] = name_to_id[nm]

    colors = [
        "#00000000",  # 0 transparent
        "#e41a1c",    # 1 Brainstem
        "#ff7f00",    # 2 Cerebellar_WM
        "#a6cee3",    # 3 Cerebral_WM
        "#984ea3",    # 4 Thalamus
        "#f781bf",    # 5 Putamen
        "#ffff33",    # 6 Hippocampus
        "#4daf4a",    # 7 Caudate
        "#1f78b4",    # 8 Precentral_M1
        "#b2df8a",    # 9 Cortical_GM_Mean
        "#00ced1",    # 10 Postcentral_S1
        "#ff1493",    # 11 Pericalcarine_V1
        "#377eb8",    # 12 Cerebellar_Cortex
    ]
    cmap = ListedColormap(colors)

    # Pick informative slices in (110, 110, 66) DWI grid:
    # Axial slices covering brainstem/cerebellum, subcortical/V1, and M1/S1
    ax_slices = [18, 30, 44]
    cor_slices = [34, 50, 64]
    sag_slices = [44, 54, 64]

    fig, axes = plt.subplots(3, 3, figsize=(13.5, 12.0), facecolor="black")
    vmax_bg = float(np.percentile(t1_in_dwi_bc[t1_in_dwi_bc > 0], 98.5))

    rows = [
        ("Axial", ax_slices, lambda v, s: np.rot90(v[:, :, s])),
        ("Coronal", cor_slices, lambda v, s: np.rot90(v[:, s, :])),
        ("Sagittal", sag_slices, lambda v, s: np.rot90(v[s, :, :])),
    ]
    for r_idx, (plane, sls, slicer) in enumerate(rows):
        for c_idx, sl in enumerate(sls):
            ax = axes[r_idx, c_idx]
            bg = slicer(t1_in_dwi_bc, sl)
            ov = slicer(label_vol, sl)
            ax.imshow(bg, cmap="gray", vmin=0, vmax=vmax_bg, interpolation="nearest")
            ov_masked = np.ma.masked_where(ov == 0, ov)
            ax.imshow(ov_masked, cmap=cmap, vmin=0, vmax=12, alpha=0.62, interpolation="nearest")
            ax.set_title(f"{plane} idx={sl}", color="white", fontsize=10, pad=3)
            ax.axis("off")

    legend_handles = [
        Patch(facecolor=colors[rank], edgecolor="white", linewidth=0.5, label=f"{rank}. {name}")
        for name, rank, _, _, _ in LOCKED_ROIS
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#1a1a1a",
        edgecolor="#555555",
        labelcolor="white",
        fontsize=9,
        bbox_to_anchor=(0.5, 0.01),
    )

    subtitle = (
        f"C2 sub-01 T1w-Only Multi-Atlas Fusion (5 CDMD SyN -> DWI 2mm) | "
        f"Dice vs tissue_seg (>0 mask): cGM={dice_dict['dice_cgm_in_tseg']:.3f}, "
        f"WM={dice_dict['dice_wm_in_tseg']:.3f}, Brain={dice_dict['dice_brain']:.3f}"
    )
    fig.suptitle(subtitle, color="white", fontsize=11.5, fontweight="bold", y=0.98)
    plt.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.11, wspace=0.05, hspace=0.12)
    fig.savefig(str(out_path), dpi=180, facecolor="black")
    plt.close(fig)


def main() -> None:
    t_start = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading C2 sub-01 1.0 mm T1w and applying degree-3 log-poly bias correction ...")
    c2_t1_img = nib.load(str(C2_T1_PATH))
    c2_t1_raw = c2_t1_img.get_fdata(dtype=np.float64)
    c2_t1_aff = c2_t1_img.affine
    c2_t1_mask = c2_t1_raw > 0
    c2_t1_bc = poly3_bias_correct(c2_t1_raw, c2_t1_mask)
    c2_crop, crop_aff = crop_to_mask(c2_t1_bc, c2_t1_aff, c2_t1_mask, pad=10)
    print(f"   C2 T1w shape={c2_t1_raw.shape}, cropped={c2_crop.shape}, mask_vox={int(c2_t1_mask.sum())}")

    print("2. Registering 5 CDMD 1.0 mm atlases (Affine + SyN CCMetric) in parallel ...")
    tasks = [(sub, c2_crop, crop_aff, c2_t1_raw.shape, c2_t1_aff) for sub in ATLAS_SUBS]
    with ProcessPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(register_single_atlas, tasks))

    for r in results:
        print(
            f"   {r['sub']}: aff={r['affine_s']}s, syn={r['syn_s']}s, "
            f"corr={r['corr']:.4f}, mask_dice={r['mask_dice']:.4f}"
        )

    print("3. Majority-vote fusing 5 warped 1.0 mm aparc+aseg volumes ...")
    warped_segs = [r["warped_seg"] for r in results]
    corrs = [r["corr"] for r in results]
    fused_t1w = majority_vote_fusion(warped_segs, corrs, c2_t1_mask)
    fused_t1w_path = WORK_DIR / "c2_sub01_aparcaseg_in_t1w.nii.gz"
    nib.save(nib.Nifti1Image(fused_t1w.astype(np.int32), c2_t1_aff), str(fused_t1w_path))
    print(f"   Saved {fused_t1w_path.relative_to(REPO)} (unique labels={len(np.unique(fused_t1w))})")

    print("4. Mapping fused 1.0 mm aparc+aseg to C2 sub-01 2.0 mm DWI space ...")
    d_c2 = np.load(C2_PRE_MAPS)
    b0 = d_c2["b0"].astype(np.float64)
    b0_aff = d_c2["affine"].astype(np.float64)
    qc_harm = json.loads(C2_HARM_QC_PATH.read_text(encoding="utf-8"))
    t1_to_dwi_aff = np.array(qc_harm["registration"]["affine_matrix"], dtype=np.float64)

    amap_dwi = AffineMap(
        t1_to_dwi_aff,
        domain_grid_shape=b0.shape,
        domain_grid2world=b0_aff,
        codomain_grid_shape=c2_t1_raw.shape,
        codomain_grid2world=c2_t1_aff,
    )
    # Bit-exact check against saved sub-01_T1w_in_dwi.nii.gz
    t1_in_dwi_saved = nib.load(str(C2_T1_IN_DWI_PATH)).get_fdata(dtype=np.float32)
    t1_in_dwi_recons = amap_dwi.transform(c2_t1_raw).astype(np.float32)
    max_recons_diff = float(np.max(np.abs(t1_in_dwi_recons - t1_in_dwi_saved)))
    assert max_recons_diff < 1e-4, f"T1w->b0 transform mismatch: {max_recons_diff}"
    t1_in_dwi_bc = amap_dwi.transform(c2_t1_bc).astype(np.float32)

    fused_dwi = np.rint(amap_dwi.transform(fused_t1w.astype(np.float64), interpolation="nearest")).astype(np.int32)
    fused_dwi_path = WORK_DIR / "c2_sub01_aparcaseg_in_dwi.nii.gz"
    nib.save(nib.Nifti1Image(fused_dwi, b0_aff), str(fused_dwi_path))
    print(f"   Saved {fused_dwi_path.relative_to(REPO)} (T1w->b0 recons max_diff={max_recons_diff:.2e})")

    print("5. Computing registration Dice QC vs sub-01_tissue_seg.nii.gz ...")
    tseg = nib.load(str(C2_TISSUE_SEG_PATH)).get_fdata().astype(np.int32)
    in_tseg = tseg > 0
    cgm_ap = np.isin(fused_dwi, CORTICAL_LABELS)
    sgm_ap = np.isin(fused_dwi, SUBCORTICAL_LABELS)
    wm_ap = np.isin(fused_dwi, WM_ALL_LABELS)
    csf_ap = np.isin(fused_dwi, CSF_LABELS)
    paren_ap = (fused_dwi > 0) & (~csf_ap)

    dice_dict = dict(
        dice_cgm_overall=round(dice_score(cgm_ap, tseg == 2), 4),
        dice_cgm_in_tseg=round(dice_score(cgm_ap & in_tseg, tseg == 2), 4),
        dice_sgm_overall=round(dice_score(sgm_ap, tseg == 3), 4),
        dice_sgm_in_tseg=round(dice_score(sgm_ap & in_tseg, tseg == 3), 4),
        dice_wm_overall=round(dice_score(wm_ap, np.isin(tseg, [4, 5])), 4),
        dice_wm_in_tseg=round(dice_score(wm_ap & in_tseg, np.isin(tseg, [4, 5])), 4),
        dice_all_gm_in_tseg=round(
            dice_score((cgm_ap | sgm_ap | np.isin(fused_dwi, [8, 47])) & in_tseg, np.isin(tseg, [2, 3])), 4
        ),
        dice_csf_overall=round(dice_score(csf_ap, tseg == 1), 4),
        dice_parenchyma_overall=round(dice_score(paren_ap, np.isin(tseg, [2, 3, 4, 5])), 4),
        dice_brain=round(dice_score(fused_dwi > 0, in_tseg), 4),
        t1_in_dwi_mask_voxels=int((t1_in_dwi_saved > 0).sum()),
        tseg_nonzero_voxels=int(in_tseg.sum()),
    )
    print("   Dice QC:", json.dumps(dice_dict, indent=2))

    print("6. Extracting 12 locked ROIs (erode=0, 1, 2) and boundary transects ...")
    shells_all = [tuple(map(float, row)) for row in d_c2["shells"].tolist()]
    a8_idx = [shells_all.index(sh) for sh in C2_A8_SHELLS]
    dwi_all16 = d_c2["mean"].astype(np.float64)
    dwi_a8 = dwi_all16[a8_idx]

    i1500 = shells_all.index((13.0, 1500.0))
    s1500 = dwi_all16[i1500]
    i50 = shells_all.index((13.0, 50.0))
    assert 0.5 < float(np.median(dwi_all16[i50][tseg == 2])) < 1.1, "Unexpected b0 normalization"

    adc = -np.log(np.clip(s1500, 1e-12, None)) / 1500.0  # mm^2/s
    base_ok = (b0 > 0) & (s1500 > 0) & (adc <= 1.5e-3) & (t1_in_dwi_saved > 0) & (tseg != 1)
    sigma_b0 = estimate_b0_sigma_masked(d_c2["b0sd_rel"], base_ok, smooth_sigma=1.5)

    struct6 = ndimage.generate_binary_structure(3, 1)

    roi_names = [r[0] for r in LOCKED_ROIS]
    hist_ranks = np.array([r[1] for r in LOCKED_ROIS], dtype=np.int32)
    roi_groups = [r[2] for r in LOCKED_ROIS]

    roi_masks_e0: dict[str, np.ndarray] = {}
    qc_rows: list[dict] = []
    npz_payload: dict[str, np.ndarray] = {
        "shells_a8": np.array(C2_A8_SHELLS, dtype=np.float64),
        "shells_all": np.array(shells_all, dtype=np.float64),
        "a8_shell_indices": np.array(a8_idx, dtype=np.int32),
        "roi_names": np.array(roi_names),
        "hist_ranks": hist_ranks,
        "roi_groups": np.array(roi_groups),
    }

    per_erode_stats = {0: [], 1: [], 2: []}
    for name, rank, grp, labels, rule in LOCKED_ROIS:
        raw_m = np.isin(fused_dwi, labels)
        if rule == "cgm":
            m0 = raw_m & base_ok & (tseg == 2)
        elif rule == "wm":
            m0 = raw_m & base_ok & np.isin(tseg, [4, 5])
        else:
            m0 = raw_m & base_ok

        roi_masks_e0[name] = m0
        m1 = ndimage.binary_erosion(m0, structure=struct6, iterations=1)
        m2 = ndimage.binary_erosion(m0, structure=struct6, iterations=2)

        # Save compact voxelwise array at erode=0 plus erode_level tag (0, 1, or 2)
        erode_lvl = np.zeros(m0.shape, dtype=np.uint8)
        erode_lvl[m1] = 1
        erode_lvl[m2] = 2
        npz_payload[f"vox_a8__{name}"] = dwi_a8[:, m0].T.astype(np.float32)
        npz_payload[f"vox_all16__{name}"] = dwi_all16[:, m0].T.astype(np.float32)
        npz_payload[f"vox_adc__{name}"] = adc[m0].astype(np.float32)
        npz_payload[f"vox_sigma_b0__{name}"] = sigma_b0[m0].astype(np.float32)
        npz_payload[f"vox_erode_level__{name}"] = erode_lvl[m0]

        for k, mk in ((0, m0), (1, m1), (2, m2)):
            st = summarize_mask(mk, dwi_a8, dwi_all16, adc, sigma_b0)
            per_erode_stats[k].append(st)
            row = dict(
                roi=name,
                hist_rank=rank,
                group=grp,
                consistency_rule=rule,
                erode=k,
                raw_atlas_vox=int(raw_m.sum()),
                n_vox=st["n_vox"],
                adc_mean_1e3=round(st["adc_mean"] * 1e3, 4) if np.isfinite(st["adc_mean"]) else np.nan,
                adc_median_1e3=round(st["adc_median"] * 1e3, 4) if np.isfinite(st["adc_median"]) else np.nan,
                adc_iqr_1e3=round(st["adc_iqr"] * 1e3, 4) if np.isfinite(st["adc_iqr"]) else np.nan,
                sigma_b0_median=round(st["sigma_b0_median"], 5) if np.isfinite(st["sigma_b0_median"]) else np.nan,
                snr_b0_median=round(st["snr_b0_median"], 2) if np.isfinite(st["snr_b0_median"]) else np.nan,
                snr_b0_mean=round(st["snr_b0_mean"], 2) if np.isfinite(st["snr_b0_mean"]) else np.nan,
            )
            for s_i, (D, b) in enumerate(C2_A8_SHELLS):
                val = st["medians_a8"][s_i]
                row[f"med_D{int(D)}_b{int(b)}"] = round(float(val), 6) if np.isfinite(val) else np.nan
            qc_rows.append(row)

    for k in (0, 1, 2):
        sts = per_erode_stats[k]
        npz_payload[f"n_vox_e{k}"] = np.array([s["n_vox"] for s in sts], dtype=np.int32)
        npz_payload[f"medians_a8_e{k}"] = np.stack([s["medians_a8"] for s in sts], axis=0)
        npz_payload[f"means_a8_e{k}"] = np.stack([s["means_a8"] for s in sts], axis=0)
        npz_payload[f"iqrs_a8_e{k}"] = np.stack([s["iqrs_a8"] for s in sts], axis=0)
        npz_payload[f"q25_a8_e{k}"] = np.stack([s["q25_a8"] for s in sts], axis=0)
        npz_payload[f"q75_a8_e{k}"] = np.stack([s["q75_a8"] for s in sts], axis=0)
        npz_payload[f"medians_all16_e{k}"] = np.stack([s["medians_all16"] for s in sts], axis=0)
        npz_payload[f"means_all16_e{k}"] = np.stack([s["means_all16"] for s in sts], axis=0)
        npz_payload[f"iqrs_all16_e{k}"] = np.stack([s["iqrs_all16"] for s in sts], axis=0)
        npz_payload[f"adc_mean_e{k}"] = np.array([s["adc_mean"] for s in sts], dtype=np.float64)
        npz_payload[f"adc_median_e{k}"] = np.array([s["adc_median"] for s in sts], dtype=np.float64)
        npz_payload[f"adc_iqr_e{k}"] = np.array([s["adc_iqr"] for s in sts], dtype=np.float64)
        npz_payload[f"sigma_b0_median_e{k}"] = np.array([s["sigma_b0_median"] for s in sts], dtype=np.float64)
        npz_payload[f"snr_b0_median_e{k}"] = np.array([s["snr_b0_median"] for s in sts], dtype=np.float64)
        npz_payload[f"snr_b0_mean_e{k}"] = np.array([s["snr_b0_mean"] for s in sts], dtype=np.float64)

    # Distance-transform boundary transects
    print("7. Computing signed Euclidean distance-transform boundary transects ...")
    cerebral_wm_tr = np.isin(fused_dwi, [2, 41]) & base_ok
    cerebral_gm_tr = np.isin(fused_dwi, CORTICAL_LABELS) & base_ok
    csf_tr = ((tseg == 1) | np.isin(fused_dwi, CSF_LABELS)) & (b0 > 0) & (s1500 > 0) & (t1_in_dwi_saved > 0)
    cerebellar_wm_tr = np.isin(fused_dwi, [7, 46]) & base_ok
    cerebellar_gm_tr = np.isin(fused_dwi, [8, 47]) & base_ok

    transects = {
        "cerebral_wm_gm": compute_boundary_transect(
            cerebral_wm_tr, cerebral_gm_tr, [-3, -2, -1, 0, 1, 2], dwi_a8, dwi_all16, adc, sigma_b0
        ),
        "cerebral_gm_csf": compute_boundary_transect(
            csf_tr, cerebral_gm_tr, [-2, -1, 0, 1, 2, 3], dwi_a8, dwi_all16, adc, sigma_b0
        ),
        "cerebellar_wm_gm": compute_boundary_transect(
            cerebellar_wm_tr, cerebellar_gm_tr, [-3, -2, -1, 0, 1, 2], dwi_a8, dwi_all16, adc, sigma_b0
        ),
        "cerebellar_gm_csf": compute_boundary_transect(
            csf_tr, cerebellar_gm_tr, [-2, -1, 0, 1, 2, 3], dwi_a8, dwi_all16, adc, sigma_b0
        ),
    }
    tr_rows = []
    for tname, tdict in transects.items():
        for k_nm, arr in tdict.items():
            npz_payload[f"transect_{tname}__{k_nm}"] = arr
        for idx_b, b_val in enumerate(tdict["bins"].tolist()):
            tr_row = dict(
                transect=tname,
                dist_vox=b_val,
                n_vox=int(tdict["nvox"][idx_b]),
                frac_pos=round(float(tdict["frac_pos"][idx_b]), 4) if np.isfinite(tdict["frac_pos"][idx_b]) else np.nan,
                adc_median_1e3=round(float(tdict["adc_median"][idx_b]) * 1e3, 4) if np.isfinite(tdict["adc_median"][idx_b]) else np.nan,
                snr_b0_median=round(float(tdict["snr_b0_median"][idx_b]), 2) if np.isfinite(tdict["snr_b0_median"][idx_b]) else np.nan,
            )
            for s_i, (D, b) in enumerate(C2_A8_SHELLS):
                v = tdict["medians_a8"][idx_b, s_i]
                tr_row[f"med_D{int(D)}_b{int(b)}"] = round(float(v), 6) if np.isfinite(v) else np.nan
            tr_rows.append(tr_row)

    npz_path = WORK_DIR / "c2_sub01_roi_signals.npz"
    np.savez_compressed(str(npz_path), **npz_payload)

    qc_csv_path = TABLE_DIR / "c2_roi_qc.csv"
    with open(qc_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(qc_rows[0].keys()))
        w.writeheader()
        w.writerows(qc_rows)

    tr_csv_path = TABLE_DIR / "c2_transects_qc.csv"
    with open(tr_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tr_rows[0].keys()))
        w.writeheader()
        w.writerows(tr_rows)

    fig_path = FIG_DIR / "fig0_c2_atlas_fusion_qa.png"
    build_qa_figure(t1_in_dwi_bc, roi_masks_e0, dice_dict, fig_path)

    atlas_qc = [
        {k: v for k, v in r.items() if k != "warped_seg"} for r in results
    ]
    full_qc = dict(
        atlas_registrations=atlas_qc,
        t1w_to_dwi_recons_max_abs_diff=max_recons_diff,
        dice_vs_sub01_tissue_seg=dice_dict,
        notes=(
            "sub-01_tissue_seg.nii.gz used un-bias-corrected b0 > 0.25*p98 as its brain mask, "
            "creating a coil-shading dropout in deep subcortical nuclei, brainstem, and inferior cerebellum. "
            "Therefore cortical ROIs are intersected with seg==2 and cerebral WM with seg in (4,5), "
            "while deep/infratentorial ROIs use (seg!=1) & (T1w_in_dwi>0) & (b0>0) & (S1500>0) & (ADC<=1.5e-3)."
        ),
        elapsed_total_s=round(time.time() - t_start, 2),
    )
    qc_json_path = WORK_DIR / "c2_sub01_atlas_fusion_qc.json"
    qc_json_path.write_text(json.dumps(full_qc, indent=2), encoding="utf-8")

    print(f"8. Completed in {full_qc['elapsed_total_s']}s.")
    print(f"   Outputs: {npz_path.relative_to(REPO)}, {qc_csv_path.relative_to(REPO)}, {fig_path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
