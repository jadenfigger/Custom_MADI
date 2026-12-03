# FastSurfer cortical surfaces for sub-002 (ISMRM 2027 abstract, Figs. 3 and 5)

The earlier surface figures (`figures_v3/fig3_surface_means*.png`, `fig5_surface_width*.png`) draw DWI-space voxels on
a marching-cubes shell around the DWI-space aparc+aseg (`pi_update/cortex_surface.py`). That shell does not follow the
sulci. This folder rebuilds the left-hemisphere maps of the representative subject (sub-002, ses-01, part-real) on
its own FastSurfer surfaces, following Mezzano et al. (MRM 2026), who used FastSurfer on the same dataset. Only
sub-002 is done here; there are no group or fsaverage maps.

## Status

**Done and checked**
- FastSurfer subject: `data/subjects/cdmd/derivatives/fastsurfer/sub-002/`.
- bbregister: cost 0.072, cortex Dice 0.95.
- 63 projected maps in `dwi_proj/surf_maps/`: original-fit means and width ratios, plus rhoV2x means (`*_mean2x`) and SD/mean (`*_relsd2x`).
- 30 surface-smoothed rhoV2x means in `dwi_proj/surf_smooth/`.
- Eight figures in `figures_v3/`:
  - `fig3_fs_means_zero.png`, `fig3_fs_means_log.png`, `fig5_fs_width_linear.png`
  - `fig3_fs_means_zero_rhoV2x.png`, `fig3_fs_means_log_rhoV2x.png`, `fig5_fs_relsd_rhoV2x.png`
  - `fig3_fs_kio_all9_smoothing_rhoV2x.png`, `fig3_fs_means_smoothed_rhoV2x.png`

**Cohort labels: done (2026-10-26).** The five rhoV2x figures were re-rendered after the refit wrote `pi_update/sd_region_medians_allrois_rhoV2x.csv` (14 subjects). Tile labels are the cohort median of `cortical_GM`, and no footer says "cohort medians pending". To redraw:

```bash
PYTHONUTF8=1 python analysis/cdmd_cohort/abstract/freesurfer/make_fs_surface_maps.py figures_rhoV2x figures_smoothed
```

## Surface smoothing (rhoV2x posterior means)

`make_fs_surface_maps.py smooth figures_smoothed` takes about 10 min.

**Method:** normalized convolution on `lh.white`. Smoothing is along the surface, not in the volume.
- Mask m = cortex label ∩ ctxkeep ∩ (value ≥ 0).
- value·m and m are each smoothed with `mri_surf2surf --s sub-002 --hemi lh --sval … --tval … --fwhm-trg F --cortex` (FreeSurfer 7.4.1).
- The smoothed value is num/den where the smoothed mask den is ≥ 0.5. Elsewhere it is NaN and drawn light grey, so empty vertices do not pull values towards zero.
- Every map uses the same rule.
- FWHM levels: 0 mm (the unsmoothed map), 3 mm, and 6 mm. The old marching-cubes Fig. 3 used a 3-D Gaussian with σ 2.5 mm (FWHM ≈ 5.9 mm), so 6 mm is the closest match.

**Light-grey share of lh cortex vertices** (identical for all 15 maps, which share one mask):

| FWHM | Light grey |
|---|---|
| 0 mm | 7.7 % |
| 3 mm | 1.6 % |
| 6 mm | 0.6 % (869 of 139,743) |

**Results**
- No dark rim appears at grey borders, so no zeros leaked in. The low k_io next to the medial wall is already in the unsmoothed map.
- Medians over coloured vertices at 6 mm:

| Protocol | k_io (s⁻¹) | ρ (10⁶ cells/µL) | V (pL) |
|---|---|---|---|
| Δ19 (5) | 54.5 | 1.30 | 1.10 |
| Δ49 (4) | 62.0 | 2.70 | 1.02 |
| Mixed A (3) | 72.3 | 1.43 | 0.665 |
| Mixed B (3) | 64.9 | 1.15 | 0.89 |
| All 9 | 75.1 | 1.26 | 0.744 |

- The labels under each protocol are voxel medians of the unsmoothed rhoV2x means, as the footer states.


## Outputs

| file | content |
|---|---|
| `../figures_v3/fig3_fs_means_zero.png` | posterior means, linear scales from 0 (k_io 0–100 s⁻¹, ρ 0–3.5 ×10⁶ cells/µL, V 0–1.6 pL) |
| `../figures_v3/fig3_fs_means_log.png` | posterior means, log scales (k_io 10–130, ρ 0.3–6, V 0.2–3) |
| `../figures_v3/fig5_fs_width_linear.png` | posterior-to-prior 90 % interval-width ratio, linear 0–1 |
| `registration_check.png`, `registration_check.txt` | bbregister check (see below) |
| `data/subjects/cdmd/derivatives/fastsurfer/sub-002/` | FastSurfer subject directory (symlinks dereferenced) |
| `.../sub-002/dwi_proj/maps/*.nii.gz` | the volumes that were projected (native DWI grid) |
| `.../sub-002/dwi_proj/reg/` | `b0_to_T1.lta`, `bbregister.log`, `b0_in_T1.mgz`, `ribbon_in_dwi.nii.gz` |
| `.../sub-002/dwi_proj/surf_maps/lh.*.mgz` | per-vertex values on `lh.white` (mid-thickness samples) |

Layout and labels match `fig3_surface_means_zero_unsmoothed.png` and `fig5_surface_width_linear.png`: five protocols
(Δ19 (5), Δ49 (4), Mixed A (3), Mixed B (3), All 9), lateral and medial views, the `CORTEX_CMAP` colour map, and the
unchanged cohort labels (the 14-subject median of `cortical_GM` in `pi_update/sd_region_medians_allrois.csv` and
`pi_update/posterior_width.csv`).

## Method

1. **FastSurfer 2.5.2** (`run_fastsurfer.sh`): input is the raw T1w (`sub-002_ses-01_T1w.nii.gz`, 1 mm isotropic).
   FastSurferCNN, CerebNet and the corpus-callosum module run on the GPU (RTX 2060 Max-Q, 6 GB; view aggregation on
   the CPU). recon-surf uses FreeSurfer 7.4.1 binaries, 8 threads, both hemispheres in parallel, and the 3T Talairach
   atlas.
2. **Volumes** (`make_fs_surface_maps.py prep`): every map is written on the native DWI grid (70×108×108, 2.0×2.04×2.04
   mm, LAS). The fit maps are already on that grid. ρ is divided by 10⁶. The width ratios in
   `cache/width_sub-002.npz` are indexed by `ras_idx` into the closest-canonical (RAS) volume of
   `scripts/common.py`. They are rebuilt there and reoriented to the native grid. The round trip
   (native → `load_ras` → native) of a fit map reproduces the file exactly, and the script asserts this. It also
   asserts that `ras_idx` equals the cortical-GM voxels of the inclusion mask.
3. **Registration** (`make_fs_surface_maps.py project`): `bbregister --dti --init-coreg --6` of the mean b0 (volume 0
   of the Δ19 part-real shell average) to the FastSurfer T1.
4. **Projection**: `mri_vol2surf --hemi lh --surf white --projfrac 0.5 --interp nearest --surf-fwhm 0`. Each vertex
   takes the one DWI voxel at half the cortical thickness, by **nearest-neighbour** sampling with **no smoothing**
   (neither in the volume nor on the surface). The two masks are projected the same way, so a vertex knows whether
   its voxel is inside them.
5. **Rendering** (`make_fs_surface_maps.py figures`): `lh.inflated`, with Lambert shading and FreeSurfer `lh.sulc`
   darkening. A face takes the mean of its vertex values. The drawing is an orthographic 2D polygon painter in
   matplotlib with back faces culled.
   - **Coloured**: the sampled voxel is cortical GM of the inclusion mask (`ctxkeep`: DWI-space aparc+aseg labels
     1000–1035 ∩ brain mask ∩ b0 > 0 ∩ ADC ≤ 1.5 µm²/ms). These are the voxels the width ratios exist for and that the
     cohort `cortical_GM` statistics use, so all three figures share one mask.
   - **Dark grey**: medial wall (outside `label/lh.cortex.label`).
   - **Light grey**: cortex without a usable voxel: the mid-thickness voxel is not labelled cortical GM in the
     DWI-space aparc+aseg, or falls outside the inclusion mask (CSF partial volume), or lies outside the DWI field of
     view. For sub-002 the field of view does not clip the left hemisphere (see Results), so the light grey
     is the mask effect only.

## Commands

All commands run from the repo root. The FreeSurfer steps run in WSL2 Ubuntu 24.04.

```bash
# one-off environment (WSL)
git clone --depth 1 --branch v2.5.2 https://github.com/Deep-MI/FastSurfer.git ~/FastSurfer
dpkg-deb -x ~/freesurfer_ubuntu22-7.4.1_amd64.deb ~/fs741        # FreeSurfer 7.4.1 without sudo
~/miniconda3/bin/conda create -y -p ~/fastsurfer_env -c conda-forge --override-channels python=3.12 pip
~/fastsurfer_env/bin/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
grep -v -E '^(torch|torchvision)==' ~/FastSurfer/requirements.txt > /tmp/fs_req.txt
~/fastsurfer_env/bin/python -m pip install -r /tmp/fs_req.txt
cp /mnt/c/Users/jaden/Downloads/license.txt ~/fs_license.txt     # FreeSurfer license (user-supplied)

# FastSurfer (WSL)
bash analysis/cdmd_cohort/abstract/freesurfer/run_fastsurfer.sh
```

```bash
# volumes, registration + projection, checks, figures (Windows Python; FreeSurfer calls go through `wsl`)
PYTHONUTF8=1 python analysis/cdmd_cohort/abstract/freesurfer/make_fs_surface_maps.py prep project check figures figures_rhoV2x
```

`project` skips bbregister when `reg/b0_to_T1.lta` exists and skips every `surf_maps/lh.<name>.mgz` that exists, so new
maps are added without redoing the rest (delete a file to force its re-projection). bbregister writes its final cost
to `reg/b0_to_T1.dat.mincost`.

The FreeSurfer commands issued by `project` (with `SUBJECTS_DIR=data/subjects/cdmd/derivatives/fastsurfer`):

```bash
bbregister --s sub-002 --mov maps/b0.nii.gz --reg reg/b0_to_T1.lta --dti --init-coreg --6 --o reg/b0_in_T1.mgz
mri_vol2vol --mov maps/b0.nii.gz --targ sub-002/mri/ribbon.mgz --lta reg/b0_to_T1.lta --inv --nearest --o reg/ribbon_in_dwi.nii.gz
mri_vol2surf --mov maps/<name>.nii.gz --reg reg/b0_to_T1.lta --hemi lh --surf white --projfrac 0.5 \
    --interp nearest --surf-fwhm 0 --o surf_maps/lh.<name>.mgz      # for each of the 63 maps (33 + 30 rhoV2x)
```

## Versions

FastSurfer 2.5.2 (git tag v2.5.2), FreeSurfer 7.4.1 (ubuntu22 build, run on Ubuntu 24.04 under WSL2; only
MATLAB-runtime libraries are missing, and they are not used), PyTorch 2.7.1+cu126, Python 3.12 (conda-forge). On
Windows, nibabel and matplotlib from the project Python 3.11.

## Results

**FastSurfer run time** (RTX 2060 Max-Q, 8 CPU threads, WSL2): about 2 h 26 min wall time in total (10:51 to 13:17).
The segmentation stage (CNN inference on three views, about 1 min per view on the GPU, plus start-up and model
loading) took about 15 min; recon-surf (surfaces, ribbon, parcellation, stats) took 2.17 h.

**Registration** (`registration_check.txt`, `registration_check.png`):

| quantity | value |
|---|---|
| bbregister final cost (`reg/b0_to_T1.dat.mincost`, first number; `--dti`, 6 dof) | 0.072 |
| Dice, FastSurfer ribbon (mapped to DWI space) vs DWI aparc+aseg cortex, lh / rh | 0.952 / 0.949 |
| Dice, cerebral WM, lh / rh | 0.919 / 0.918 |
| lh cortex vertices sampling an inclusion-mask voxel (`mask_keep`) | 99.8 % |
| lh cortex vertices sampling a cortical-GM voxel of the inclusion mask (`ctxkeep`, coloured) | 92.3 % (128,917 of 139,743) |
| lh cortex vertices inside the DWI field of view (b0 > 0) | 100 % |

The overlay of the FastSurfer white (yellow) and pial (red) surfaces on the registered b0 follows the GM/WM boundary
and the brain edge in the sagittal, axial and coronal slices, so the 6-dof `--dti` registration was kept (no `--t2` or
12-dof comparison was needed). The low cost and the high Dice values agree with this. The Dice value is partly circular, because the FastSurfer
ribbon and the DWI aparc+aseg both derive from the same anatomy, but it is evidence of alignment.

**Per-protocol medians over the coloured vertices** (sub-002, lh) and the cohort labels printed under each tile (14
subjects, `pi_update` tables):

| | Δ19 (5) | Δ49 (4) | Mixed A (3) | Mixed B (3) | All 9 |
|---|---|---|---|---|---|
| k_io mean (s⁻¹), vertices / cohort | 57 / 61 | 63 / 61 | 73 / 69 | 66 / 62 | 77 / 71 |
| ρ mean (10⁶ cells/µL), vertices / cohort | 1.08 / 1.15 | 2.67 / 2.62 | 1.38 / 1.28 | 1.15 / 1.08 | 1.25 / 1.16 |
| V mean (pL), vertices / cohort | 1.09 / 1.02 | 1.00 / 0.99 | 0.66 / 0.68 | 0.84 / 0.85 | 0.73 / 0.76 |
| k_io width ratio, vertices / cohort | 0.96 / 0.94 | 0.81 / 0.76 | 0.63 / 0.63 | 0.65 / 0.66 | 0.42 / 0.42 |
| ρ width ratio, vertices / cohort | 0.32 / 0.32 | 0.61 / 0.60 | 0.16 / 0.16 | 0.19 / 0.19 | 0.07 / 0.07 |
| V width ratio, vertices / cohort | 0.30 / 0.31 | 0.60 / 0.60 | 0.18 / 0.15 | 0.18 / 0.17 | 0.07 / 0.07 |

The vertex medians of the representative subject are close to the cohort medians, and the patterns agree with the
earlier shell figures: ρ and V width ratios are low for Mixed A, Mixed B and All 9, and the k_io width ratio is highest
for Δ19 (5) and lowest for All 9. The same 128,917 vertices are coloured in every panel.

**Caveats.**
- About 7.7 % of the lh cortex vertices are light grey. For sub-002 the DWI field of view does not clip the left
  hemisphere (every cortex vertex has b0 > 0 and 99.8 % sample an inclusion-mask voxel), so the earlier expectation of
  lateral clipping did not materialise. The light grey is where the mid-thickness voxel is not cortical GM of the
  inclusion mask (partial volume with CSF, sulcal fundi, the ADC filter).
- With 2 mm DWI voxels and 2 to 3 mm cortical thickness, many neighbouring vertices sample the same voxel
  (nearest neighbour, no smoothing), which gives the blocky texture along gyri; it is the data resolution, not noise
  smoothed away.
- Registration is rigid (6 dof) on the b0; the EPI geometric distortion of the DWI is not corrected, so local
  misalignment of the order of a voxel remains possible, mainly at frontal and temporal poles.
- sub-002 only, left hemisphere only.

## rhoV2x (refined-grid fits)

Three further figures use the refined-grid fits `analysis/cdmd_cohort/finegrid/fits/sub-002_ses-01_<arm>.npz` (the
`rhoV2x` fits, not the `rhoV2x_k2x` files). Only `region == 0` (cortical GM, the same 60,786 voxels as `ctxkeep`) is used.
`prep` writes `<arm>_<p>_mean2x` (rho divided by 10⁶) and `<arm>_<p>_relsd2x` (posterior SD / posterior mean where the
mean is positive) with -1 as the no-value marker; the existing masks apply unchanged. Run
`make_fs_surface_maps.py prep project figures_rhoV2x`.

| file | content |
|---|---|
| `../figures_v3/fig3_fs_means_zero_rhoV2x.png` | posterior means, linear scales as in Fig. 3 |
| `../figures_v3/fig3_fs_means_log_rhoV2x.png` | posterior means, log scales as in Fig. 3 |
| `../figures_v3/fig5_fs_relsd_rhoV2x.png` | posterior SD / posterior mean, linear 0 to 150 % |

Tile labels use the cohort median of `cortical_GM` from `pi_update/sd_region_medians_allrois_rhoV2x.csv` (columns
`mean_X`, `relsd_X`); without that file the script falls back to sub-002's own cortical median from the npz and the
footer says "cohort medians pending". The current figures carry the cohort labels. Median over coloured vertices
(sub-002):

| | Δ19 (5) | Δ49 (4) | Mixed A (3) | Mixed B (3) | All 9 |
|---|---|---|---|---|---|
| k_io mean (s⁻¹) | 56.8 | 62.0 | 73.3 | 66.1 | 76.8 |
| ρ mean (10⁶ cells/µL) | 1.09 | 2.67 | 1.38 | 1.14 | 1.24 |
| V mean (pL) | 1.09 | 1.01 | 0.66 | 0.84 | 0.73 |
| k_io SD / mean | 69 % | 43 % | 33 % | 37 % | 23 % |
| ρ SD / mean | 74 % | 92 % | 44 % | 48 % | 18 % |
| V SD / mean | 48 % | 128 % | 29 % | 33 % | 16 % |
