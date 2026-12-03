# Axial MADI map comparison

The figure is a **new fit of one axial slice per subject**, not a whole-brain refit or reuse of the older saved Bayesian NIfTIs. It compares CDMD sub-002 ses-01 with author-preprocessed Connectome 2.0 ds006181 sub-01. These are different people. This is a descriptive comparison conditional on the cell dictionary; the maps alone do not isolate a diffusion-time effect or validate cellular interpretation in white matter or CSF.

## Exact inputs

Paths below are relative to `analysis/post_abstract_strategy/work/`.

| Input | SHA-256 |
|---|---|
| `cdmdreal_sub-002_maps.npz` | `a18d9ca7b05102c43852e3cc10e98219147b407c9e5856dd62360136341fc451` |
| `c2pre_sub-01_maps.npz` | `460a57b1bdf18759ba57a44528102e1d3bf2360f1740eef97274e3718487377b` |
| `lib_d8_D19-49_allb_rhoV2x.npz` | `c40585c570265047a927afa02459f11d8085bddb08e61d21d7137135b79e0d19` |
| `lib_d6_D13-30_allb_rhoV2x.npz` | `09ea807e932b630e78fa79766b160fe0ddf5de892055ec99312d5abad4f9eb47` |

- CDMD source acquisition: `data/subjects/cdmd/sub-002/ses-01/dwi/sub-002_ses-01_part-real_dwi.nii.gz`. `probes/cdmd_maps_prep.py` produces shell direction means normalized by the mean of the run's 50 b0 volumes. Phase-corrected real signal is used directly; no magnitude floor correction is applied. Published data identity is tracked in `analysis/cdmd_cohort/data_prep/status/sub-002_ses-01.json` (Figshare article 16624726, source `sub_002.zip`, verified MD5).
- C2 source acquisition: `data/subjects/connectome2_ds006181/derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed_dwi.nii.gz`. This is the supplied 896-volume author derivative, not the raw sub-01 runs or sub-02/sub-03. `probes/c2_sub01_prep.py` verifies b-value sequence, diffusion time and phase-encoding blocks, excludes the first 10 reverse-encoded b0 volumes from shell averaging, and normalizes each of four AP run blocks by its own mean b0. No further registration is applied. The author pipeline source is retained in `data/subjects/connectome2_ds006181/_survey/pipeline/`; the derivative's complete processing history cannot be reconstructed from its header alone.
- C2 fitting signal is `sqrt(max(mean(direction signal²)/S0² − 2 sigma_volume², 0))`. The local `sigma_volume` is `sqrt(uniform_filter(halfdiff_b50², size=5) * n_b50) / 2`, using short-time b=50 odd/even shell halves. It uses the preprocessed derivative's own noise estimate. This exactly follows the correction in `cortical_decay_figures/make_figures.py` and `probes/window_test_matched.py`; no raw-sigma sensitivity variant is substituted.

## Dictionary and estimator

Both libraries derive from the remediated universal simulation dictionary with 2x interpolation along density and volume, matched to their own pulse widths and diffusion times: CDMD delta=8 ms, Delta=19/49 ms; C2 delta=6 ms, Delta=13/30 ms. Intrinsic diffusivity is fixed at 3.0 um²/ms. Both have 74,613 eligible entries after excluding free water and applying `0.40 <= vis <= 0.99` using the library's realized `vis` field. Signal predictions use the existing `pas.Lib` PCHIP interpolation of log signal along b, at the observed protocol timings.

The nine b-values are 1500, 2400, 3450, 4750, 6000 s/mm² at the short diffusion time and 2300, 4250, 6750, 9850 s/mm² at the long diffusion time, matching the cortical decay comparison. The normalized amplitude is fixed at one. A homoscedastic Gaussian likelihood uses sigma_m=0.010934 for every shell. The physical prior is the stored `weights` quadrature normalized over eligible entries (density × volume × dlogrho × dlogV × dkio); it is not uniform over dictionary entries. Posterior means are computed voxel by voxel from the **nominal** parameter label arrays. Density is multiplied by 1e-6 for display in million cells/uL. This is distinct from fitting an ROI median, selecting a minimum-chi² dictionary entry, or averaging the realized parameter fields.

## Mask, slices and display

Both masks start with the established b0 rule: threshold at 0.3 times the whole-volume 98th percentile, fill holes in 3D, then erode by two voxels in 3D. The selected native slice is taken from this mask, and its internal holes are filled in 2D before fitting. Every added voxel is independently fitted; no parameter value is interpolated or inpainted. This avoids displaying large internal low-b0 regions as missing brain. It is a broad signal-derived mask including white matter and CSF, not an anatomical cortical or grey-matter mask. Thus these maps and their slice medians use different voxel selections from the cortical ROI figures. Cache signature version 2 identifies this filled-slice mask; version 1 used the unfilled mask.

| Property | CDMD | C2 |
|---|---:|---:|
| Native zero-based slice | 75 | 43 |
| Native world z (mm) | 26.9334 | 15.7464 |
| In-plane voxel size (mm) | 2.000 × 2.037 | 2.000 × 2.000 |
| Fitted slice voxels | 3,703 | 3,543 |

Slices were visually selected through the lateral ventricles using cached b0 images. They are anatomically comparable native axial planes, not registered or matched MNI coordinates. Each affine is asserted to be axis-aligned LAS. Transposing native x,y for `imshow(origin='lower')` gives R on the left, L on the right, A at the top and P at the bottom. No spatial interpolation or anatomical registration is performed. All panels show a common 160 × 180 mm display field centered on the mask bounding box. The landscape figure has three parameter blocks, each with the two subjects side by side and a shared horizontal colorbar.

Color limits are common between subjects: nominal kio 0–130 s^-1, nominal uppercase V 0–2 pL, nominal rho 0–3 million cells/uL. Extended colorbars flag clipping: V clips 246/3703 CDMD voxels and 107/3543 C2 voxels; rho clips 5 and 75 voxels, respectively. Full values remain in the cache and validation CSV. High V in partial-volume/CSF voxels is not silently discarded.

## Reproduction and checks

Run `python analysis/post_abstract_strategy/lab_meeting_2026-11-20/make_maps.py` from the repository root. `--refit` recomputes the slice fits. The SHA-256 signature guards cache reuse against changed inputs. `map_cache.npz` contains exact normalized fitting signals, slice masks, b0 references, affine matrices, shells and posterior map values. No source data or existing fitting products are modified.

`map_validation.csv` records six parameter/subject summaries, clipping counts, posterior normalization and numerical checks. At five evenly spaced voxels per subject, independently evaluated explicit squared-residual likelihoods reproduce posterior means to below 7e-13 in display units. Posterior probability mass differs from one by at most 6.7e-16. Each Matplotlib image array is checked against the cached source array, including the mask and transpose; maximum difference is zero. The 4800 × 2700 PNG was visually inspected for labels, units, layout and anatomy. The PDF is exported from the same figure with embedded TrueType fonts.
