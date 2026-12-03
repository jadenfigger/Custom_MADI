# P6: anatomical grey-matter mask for connectome2 sub-01 (exploratory)

Script: `analysis/post_abstract_strategy/probes/c2_sub01_anat_gm.py` (one run, 77 s, log `work/c2_sub01_anat_gm.log`).
Outputs: `work/c2pre_sub-01_anat_gm.npz`, `work/c2_sub01_anat_gm_qc.png`.

## Method actually used

1. **Diffusion mask** (2 mm grid, 110x110x66): `b0 > 0.3*p98(b0)` (thr 169.88), filled, `brain` = 130,700 voxels. `mask` = `brain` eroded 2 voxels = 89,792 voxels.
2. **Registration** (T1 moving, b0 static; centre-of-mass start, Translation3D then Rigid3D, dipy MI nbins 32, sampling 0.3, level_iters [400,100,20], sigmas [3,1,0], factors [4,2,1]). Three static images were tried, because the first could be wrong:
   - A: static = b0. Rigid: 1.06 mm, 1.59 deg. MI(T1_res, b0; mask) = 0.1248. corr(T1_res, S1500) = 0.457.
   - B: static = b0 * S800. Rigid: 1.13 mm, 2.05 deg. MI = 0.1255. corr = 0.502.
   - C: static = brain-masked S1500 (T1-like contrast was the intent). Rigid: 1.18 mm, 1.92 deg. MI = 0.1283. corr = 0.554.
   - Selection rule (fixed in advance in the script): highest MI with the common reference b0. C was chosen. Its MI margin over A is small (0.0035 nats). Note that corr(T1_res, S1500) is not an independent check for C, because C's static image is built from S1500. Also no T1 cropping was used.
   - Rigid transform saved as `rigid` (dipy AffineMap.affine for C).
3. **Resampling**: T1 onto the 2 mm diffusion grid by dipy `AffineMap.transform` (linear interpolation; point sampling, not averaging).
4. **Segmentation** (2 mm grid, intensity only, inside the filled brain mask):
   - Bias correction: **not applied**. A sigma-15-voxel Gaussian of the T1 is dominated by tissue contrast, so dividing by it would remove the signal the classes need. No other bias model was tried.
   - HMRF attempt 1 (dipy `TissueClassifierHMRF`, nclasses 3, beta 0.1, outside-brain = 0): **failed**. The background became its own class (lowest class: 93 brain voxels, mean 0.0, and 0% of that class inside brain).
   - HMRF attempt 2 (outside-brain filled with the nearest in-brain T1 value): accepted (every class >= 5% of brain voxels). This is the segmentation used. Its raw class means were 88 / 161 / 236.
   - The GMM fallback was not needed. Its code path was fixed during the run (a reshape bug) but never executed for the outputs.
   - Classes were ordered by mean T1 inside the brain: CSF 144.8, GM 236.5, WM 355.4 (hard labels; voxels inside brain: CSF 29,546, GM 38,863, WM 62,291).
5. **Definitions** (all within `mask`): `gm` = P(GM) >= 0.7 (19,435); `gm_strict` = `gm` eroded with a 6-neighbour cross, where neighbours must be GM or P(GM) >= 0.5 (2,188, **below the 3000 threshold; kept anyway**); `cortex` = gm with distance <= 3 voxels (6 mm) from the un-eroded brain boundary (5,622); `deep` = gm with distance > 6 voxels (12 mm) (3,828); `wm` = P(WM) >= 0.7 (49,382); `csf` = P(CSF) >= 0.7 (7,917).

## Alignment and segmentation QC

- MI(T1_res, b0) in mask: 0.1283 nats (chosen registration C).
- corr(T1_res, S1500) in mask: 0.554 (see caveat above about C).
- T1 15th percentile inside brain: 165.5. T1-dark brain voxels: 19,605 (all with valid diffusion values).
- Fraction of T1-dark voxels that are CSF-like (-ln(S800/S350)/0.45 > 2.0): **0.279** (5,472 / 19,605). So most T1-dark voxels are not CSF by diffusion. This is a weak check of the intensity-based CSF class.

## Cross-check table (step 6), counts within mask

| set | voxels |
|---|---|
| gm | 19,435 |
| gm_strict | 2,188 |
| cortex | 5,622 |
| deep | 3,828 |
| wm | 49,382 |
| csf | 7,917 |
| rule | 34,026 |

- `rule` voxels: gm 0.319, wm 0.482, csf 0.064, unassigned 0.135.
- Fraction of gm voxels passing `rule`: 0.558 (10,838 / 19,435). rule & gm = 10,838 of 34,026 rule voxels. Jaccard(rule, gm) = 10,838 / 42,623 = 0.254.
- Median S1500 / S4750: gm 0.3214 / 0.0912; gm_strict 0.3549 / 0.1185; wm 0.3489 / 0.1305.

Reading: the signal rule and the anatomical GM class agree only partially. About half of gm voxels fail the rule (their S4750 is too high or S1500 is outside the window). WM voxels are at least as likely to pass the rule as GM ones, so the rule does not select GM well by these labels. Given the segmentation weaknesses below, this should not be read as the rule being wrong.

## Visual assessment (QC PNG, 4 rows x 6 columns)

The figure has 4 rows (axial mid z=33, coronal y=55, sagittal x=55, and an axial level z=36 chosen at 55% of the brain z-extent to approximate the basal ganglia; not checked against landmarks).

- **Alignment: approximately aligned, not verified to sub-voxel accuracy.** The filled diffusion brain contour follows the outline of the T1 brain well in axial and coronal views, and the ventricles lie inside it. The b0 is low-contrast and blurred, so ventricle co-location cannot be judged precisely. The sagittal b0 is truncated inferiorly (limited diffusion FOV), so the lower brain is cut off by the mask as expected.
- **Segmentation: doubtful.** The WM label covers much of the peripheral cortical ribbon in the axial and coronal views, where cortex should be GM. The GM label appears in patches along the cortex, but much of it is mixed with WM. Deep grey matter (putamen, caudate, thalamus) is mostly labelled WM or unassigned in the axial level near the basal ganglia. The likely cause is the uncorrected intensity bias of the T1, which the intensity-only classifier cannot separate from tissue contrast. I did not fix this within the two-attempt budget.
- The `gm` overlay (red) shows scattered cortical patches and very little deep GM. The `rule` overlay (cyan) is more widespread across the cortex and parts of the white matter.

## Limitations

- 2 mm partial volume: GM and WM boundaries are on the order of one voxel. `gm_strict` is small (2,188 voxels) and is below the 3,000 threshold.
- Intensity-only segmentation with no bias correction and no atlas or prior. The HMRF's 3-class solution is unstable with a background-sensitive setup (attempt 1 failed; attempt 2 accepted).
- The T1 is not skull-stripped. The segmentation is restricted to the diffusion brain mask, not a brain extraction, so skull and scalp are excluded only by that mask.
- The registration was not checked against an independent landmark (b0 contrast is poor). The rigid transform is small (about 1 mm, 2 deg), but correctness rests on the visual check.
- The CSF-like check passes only 28% of T1-dark voxels, so the CSF class is weakly validated.
- The rule cross-check is computed on the uncorrected maps, as specified.

## Verdict

Registration: approximately aligned (approximate, visual). Segmentation: doubtful, in particular WM at the cortical periphery and poor deep GM. `gm` (about 19k voxels) is a plausible-looking but unreliable cortical mask, and `gm_strict` is too small to rely on. **I do not consider this mask usable as an anatomical grey-matter selection** without a bias-corrected or atlas-based segmentation and an independent alignment check.
