# C2 analysis plan: matched-b diffusion-time dependence of human cortex (ds008771)

Frozen before any voxel array (diffusion image, segmentation, noise map or T1w) was opened by this study.
Evidence class: Class 2, exploratory. `config.json` holds the machine-readable values; if they disagree, this
file wins and the disagreement is logged. The lock is `PLAN_LOCK.json` (SHA-256 of both files, UTC time).

## 0. What was known before the lock

- **Published, same cohort (Uhl et al. 2026, doi 10.1162/IMAG.a.1380):** NEXI exchange time and neurite fraction
  elevated in sensorimotor cortex; no clear elevation of exchange time in visual cortex (Results 3.1), described
  as "moderate" in Discussion 4.3; high neurite fraction in temporal cortex; subset bias and repeatability
  tables. This study is blind only to our own unobserved outcomes, not to these.
- **Project history:** AGENTS.md describes a CDMD cortical ranking inversion between acquisitions. No C1, C3 or other
  campaign output, and no ds008771 outcome analysis, was opened.
- **Metadata read here:** sidecars, bval/bvec/delta, NIfTI headers and affines, transform text (first 60 bytes).

Metadata facts that shape the design:
1. In all 14 visits the timing series ran in the same order: 45, 27, 20, 15, 12 ms (SeriesNumber). **Diffusion
   time is perfectly confounded with acquisition order.** Drift, heating or subject settling cannot be separated
   from a global timing effect, and repeat visits do not help. Regional *differences* are less exposed, not immune.
2. The 27 and 45 ms shells use **different direction sets** (nearest-axis mismatch up to 19 degrees), identical in
   both visits. Direction-sampling error could therefore be a *repeatable*, orientation-dependent false signal.
3. Raw b tables: 1000, 2500 and 5000 exactly equal at 27 and 45 ms; 7500 and 10000 agree within 0.05% on shell mean.
   20 ms has 7350, never treated as 7500.
4. b0 images are at positions first/middle/last of the 12, 27 and 45 ms series; in sub-02, 06, 07 the 15 and 20 ms
   series have one b0, at the end.
5. Both visits were back-to-back; shim and reference amplitude are constant within a visit.

## 1. Hypotheses and competing explanations

- **H1 (organization):** the regional pattern of T(b) is shared across participants and repeats across visits.
- **H2 (S1 affiliation):** S1 lies closer in T to V1 than to M1, or the reverse (two-sided).

T > 0 (less attenuation at longer time) is the sign expected from restriction or structural disorder; T < 0 is
the sign expected from exchange between compartments. Both can act together, so sign and size are signal
descriptions, **not** exchange rates or permeabilities.

| Competing explanation | Expected signature | Control |
|---|---|---|
| Acquisition-order drift, baseline error | same offset in log-signal at every b | T(b) − T(1000); pooled b0; first-b0 removal |
| Direction sampling | follows local fibre orientation, not anatomy | SH l=0 estimate; half-direction splits; numerical quadrature error |
| Noise floor | T pulled to 0 at high b in low-signal parcels | ventricular floor; subtraction; worst-case Rician |
| CSF partial volume | cancels in T for b >= 2500 where CSF signal is gone; affects T(1000) | CSF fraction, ADC screen |
| White-matter partial volume | T tracks WM fraction, thin cortex | WM fraction, thickness proxy, purity mask |
| Registration | T changes with small label shifts | 1 mm shifts, separately derived labels |
| Static microstructure | T is predictable from single-time signal | static-adjusted analysis |

## 2. Data

- Primary cohort: sub-01 to sub-07, ses-01 and ses-02 (14 visits). `desc-preproc_dwi` with its bval, bvec, delta, and
  `space-dwi_desc-dktaparcaseg_dseg`.
- sub-08 (1.6 mm, one visit): descriptive only.
- Excluded: `sub-03/ses-02/dwi/tmpg69h6s3h`. Noise maps are used only for sub-03, where they exist.
- The 12 missing derivatives come from the public OpenNeuro bucket into `data/external/ds008771_missing_derivatives/`
  (originals untouched). Validation: byte size against the listing, MD5 against the S3 ETag, NIfTI grid and affine
  against the matching DWI (tolerance 1e-3 mm), label inventory, and overlap with brain signal.
- A visit is dropped only if a file is unreadable, or alignment is grossly wrong (DKT cortex Dice < 0.5 between the
  provided dwi-space labels and the T1w labels carried through the provided transform, confirmed visually).
  No visit is dropped for its T values.

## 3. Anatomy

- 31 DKT cortical labels per hemisphere (FreeSurfer 10xx left, 20xx right). Areas are gyral proxies.
- **V1 = pericalcarine; S1 = postcentral; M1 = precentral.** Precentral includes premotor cortex and postcentral
  includes areas 3a/3b/1/2; neither is a cytoarchitectonic area.
- The main analysis unit is the bilateral parcel: the mean of left and right hemisphere parcel values.
- Territories, for description only: visual (pericalcarine, cuneus, lingual, lateraloccipital), somatomotor
  (precentral, postcentral, paracentral), auditory (transversetemporal), association (all others).
- Susceptibility- or SNR-vulnerable parcels, flagged and removed in a sensitivity analysis: entorhinal, fusiform,
  inferiortemporal, lateralorbitofrontal, medialorbitofrontal, parahippocampal, rostralanteriorcingulate.

## 4. Signal and metric

For voxel v, time D, shell b:
- S(v,b,D) = arithmetic mean over directions. S0(v,D) = arithmetic mean of the b0 images **of the same D series**.
- E(v,b,D) = S(v,b,D) / S0(v,D).
- **T(v,b) = ln E(v,b,45) − ln E(v,b,27).** Parcel value = **median over included voxels** of T(v,b).
- Primary b: 2500 and 5000. Secondary: 1000, 7500, 10000.
- Participant value = mean of the two visits.

**Voxel inclusion (primary):** in the parcel label; finite; S0 > 0 for all five D; S > 0 for the 27 and 45 ms shells at
b = 1000, 2500, 5000. Voxels non-positive only at b >= 7500 are dropped at that b only and counted. No signal threshold or
tissue screen is used in the primary analysis, because CSF cancels from T at b >= 2500 and screening on signal could bias T.
**Parcel inclusion:** >= 30 included voxels in each hemisphere in every one of the 14 visits (complete-case). Excluded
parcels are listed.

**Noise-floor treatment:** the data are the real part of phase-corrected, denoised images, so the primary analysis
applies no floor correction. Checked by (a) the fraction of non-positive values, (b) mean signal at b >= 5000 in
eroded lateral ventricle (free water should be zero), by shell and D. Sensitivity: subtract the visit's ventricular
floor from each shell; and a worst-case Rician bias calculation from the ventricular level.
A b-value is marked **floor-limited** in a parcel if subtraction changes T by more than 0.02.

## 5. Primary analyses

**P1, organization (b = 2500 and 5000 separately; alpha 0.025 each).** Statistic: mean over participants of the Fisher-z
Pearson correlation between a participant's parcel map and the mean map of the other six. Null: 10,000 Moran
spectral randomizations (singleton) applied independently to each participant's map, using inverse distances
between parcel centroids; this keeps each map's own spatial smoothness. One-sided p.
Also reported: participant-bootstrap 95% CI, each participant's r, and
**repeat-visit agreement** (within-participant map correlation between visits; correlation of ses-01 and ses-02
group maps; map correlation between participants for comparison).
*Reproducible organization* at a given b requires p < 0.025 **and** visit-to-visit group-map r >= 0.7 **and**
survival in the control set (section 7).

**P2, S1 affiliation (b = 2500 and 5000 separately; alpha 0.025 each).** Plain absolute distance is inflated by noise, so
the cross-visit squared distance is used: d2(A,B) = [T1(A) − T1(B)] × [T2(A) − T2(B)], subscripts = visits.
Q = d2(S1,V1) − d2(S1,M1). Q > 0: S1 nearer M1. Q < 0: S1 nearer V1. Exact two-sided sign-flip test over seven
participants (smallest possible p = 0.0156) and t-based 97.5% CI.
Prerequisite: V1 and M1 must themselves differ (97.5% CI of T(V1) − T(M1) excludes 0); otherwise the
affiliation question is **not answerable** at that b, whatever Q is.
Signed contrasts S1−V1, S1−M1, V1−M1 are reported with t CIs and exact p, Holm-adjusted over six tests.

**Interpretation of contrasts (frozen margin 0.02 in T, i.e. a 2% signal ratio):**
- *Different*: 97.5% CI excludes 0.
- *Practically equivalent (observed absence)*: 90% CI lies within ±0.02.
- *Insufficient sensitivity*: neither. The minimum detectable difference (80% power, two-sided 0.025) is always given.

## 6. Secondary analyses (descriptive or FDR-controlled at 0.05; never promoted to primary)

1. T at 1000, 7500, 10000: P1 and P2 repeated.
2. Early versus late, per ms of Δ: late = [L(45) − L(27)]/18, early = [L(27) − L(D0)]/(27 − D0), L = ln E. D0 = 12 ms at
   b 1000 and 2500, 15 ms at 5000, 20 ms at 7350. For 7350, L(27) and L(45) are linearly interpolated in b between
   5000 and 7500 at the same D (interpolation is on measured signals; the shift from 7500 is reported).
   Curvature K = late − early. "Saturation" is only claimed if early differs from 0 and |late| < |early| with K's CI
   excluding 0. The 15 and 20 ms baselines have one or two b0 images, so these rows are lower grade.
3. b-dependence: T(b) per region; slope of T over 1000 to 5000; region × b pattern after removing each map's mean.
4. Directional signal: real SH fits (lmax 4 for >= 30 directions, lmax 2 for 20). l=2 power per voxel, noise-debiased,
   normalized by the l=0 term: R2(b,D). Directional timing A(b) = ln median R2(45) − ln median R2(27) per parcel. Compared
   with the T map.
5. **Added information beyond static signal.** Static predictors: ln E at 27 ms for b = 1000, 2500, 5000, 10000, taken from
   the **other visit**, to avoid shared noise. Within each participant T is regressed on them across parcels; report R2
   (adjusted), and P1's statistic and repeat-visit r for the residual. Repeated with 45 ms predictors and with
   anatomy added (thickness proxy, WM fraction, CSF fraction). Timing "adds reproducible information" if the
   residual P1 test has p < 0.025.
6. Reliability per parcel: within-participant SD, repeatability coefficient, ICC(3,1).

## 7. Controls

The primary P1 statistic and the three signed contrasts are recomputed under each:
C1 T(b) − T(1000) (removes any b-independent offset) · C2 all b0 pooled across D · C3 first b0 of each series removed ·
C4 SH l=0 in place of the arithmetic mean · C5 ventricular floor subtracted · C6 pure voxels (T1w-derived GM fraction
>= 0.7 and WM fraction <= 0.1) · C7 ADC screen: mean of 27 and 45 ms ADC(1000) < 1.2 um2/ms (symmetric in D) · C8 vulnerable
parcels removed · C9 labels shifted 1 mm along ±x, ±y, ±z · C10 parcel mean-signal ratio in place of the voxel median ·
C11 regression on thickness proxy, WM and CSF fraction across parcels.
**Survival** = same sign of the group effect and P1 p < 0.05 for C1, C4, C5, C6 and C8. The others are reported.
Also: half-direction split T; calculated quadrature error of each direction set for an axially symmetric Gaussian
signal at all orientations; b0 drift by region across series; T(b) at matched b in WM and deep gray matter as context.

- **Thickness proxy** = parcel volume / GM–WM interface area from the 0.9 mm T1w labels (no cortical surfaces are
  released). It ranks thickness; it is not a surface-based measurement.
- **Tissue fractions:** T1w labels carried to 2 mm by the released transform. If WM labels are absent or the transform convention cannot be validated
  (cortex Dice >= 0.5 with the provided dwi labels), C6, C9 and C11 are reported as not done.
- **Resolution:** sub-08 has no 27/45 pair at b >= 2500. Compare, descriptively, T(1000) and W(2500) = L(45) − L(12) with
  the seven participants on the same contrasts, at 1.6 mm and after smoothing to about 2 mm.

## 8. Verification and reporting

A separately written verifier, sharing no code with the pipeline, recomputes parcel medians from the images for a
sample of visits and every primary statistic from the parcel table. Report participant-level values, contrary
evidence and failed controls with equal prominence. Post-lock changes go in `DEVIATIONS.md`; scientific changes made
after seeing outcomes are labelled exploratory amendments and the originals are kept.
No MADI, NEXI, SMEX or other exchange fitting, no acquisition optimization, no exchange-rate rankings.
