# W1 frozen analysis plan · visual gamma frequency and high-b diffusion (WAND)

Class 2, exploratory (RDR 2026-12-22, item 6). Frozen before any MEG measure was joined to, or viewed beside, any MRI, demographic or spectroscopy value.
SHA-256 of this file and of the scripts: `PLAN_FREEZE.json`. This file is not edited afterwards; changes go in `REPORT.md` under "Amendments".

## Known at freezing
- W0 tables, including that `H` tracks the noise level. Predictor-side collinearity was checked without any outcome: 78% of the variance of `H` is explained by the M3 covariates, so only about 22% is unique (`H_rc` 60%, `H_b0w` 35%).
- MEG pilots used to build the pipeline: sub-00395, 01187, 04843, 06180 (peaks 55–62 Hz). Pipeline settings were not changed on seeing the peaks, except that the minimum trial count was set to 30.
- **WAND gamma has been analysed before.** Imaging Neuroscience 2026 (doi 10.1162/imag.a.1136; 166 WAND people): gamma frequency falls with age (r = −0.49) and is unrelated to visual discomfort. The age effect here is therefore a positive control, not a finding. No published WAND analysis of gamma against diffusion, myelin or spectroscopy was found (searched 2026-12-23).
- Literature: van Pelt 2018 (n = 158; same four occipital regions): higher frequency with thicker cortex, in women and in younger people; lower with larger pericalcarine area. Schwarzkopf 2012 and Gregory 2016 report the *opposite* sign for V1 area. Robson 2015: no relation to GABA+, V1 area or thickness; age dominates. Muthukumaraswamy 2009 (n = 12): positive GABA relation; Cousijn 2014 (n = 50): not replicated. Kujala 2015: positive relation to GABA-A receptor density. No study relating visual gamma to diffusion or myelin was found.

## Paradigm (from the trigger channel, checked)
100 trials. Code 1 = grating onset (contracting, 1.5 cycles/degree, 0.67 degree/s), 2 = speed doubles after 0.75–3 s, 3 = offset 0.5 s later. Speed raises gamma frequency, so data after code 2 are not used.

## MEG
1. CTF 275, 3rd-order gradients, 300 Hz. Trial rejection: |robust z| of 105–140 Hz power in the 30 noisiest channels > 4 (muscle); sensor jump z > 5; EOG 1–15 Hz range > max(3 × median, 150 µV); head coil > 5 mm from the session median; incomplete triggers. Channels with log-variance z > 6 dropped. 50/100 Hz removed by least squares per epoch.
2. Source model: official MEG–MRI co-registration; single-shell conductor from the brain surface. W0 labels moved to that frame by affine registration. Co-registration QC: correlation ≥ 0.75, ≥ 95% of labels inside the brain, stretch within 5%; failures are excluded.
3. Scalar LCMV beamformer, 30–90 Hz, covariance = mean of baseline (−1.3 to −0.2 s) and stimulus (0.3 s to code 2), 5% loading, on a ~5 mm grid restricted to the anatomical visual ROI (pericalcarine, cuneus, lingual, lateral occipital, both sides). Virtual sensor = grid point with the largest 30–90 Hz increase. It is chosen on amplitude, never on frequency.
4. Spectrum: 0.5 s Hann segments, 50% overlap, all segments inside 0.3 s to code 2 (trials with ≥ 0.8 s) against −1.3 to −0.2 s; amplitude, % change. Window fixed by the paradigm, not by the data.
5. **Peak (PGF, primary outcome):** median over 1000 trial bootstraps of the frequency of maximum increase, 30–90 Hz (after Magazzini 2016).
6. **Classes, applied in this order:** `insufficient_trials` < 30 usable; `absent` detection p ≥ 0.01 (2000 random stimulus/baseline swaps, maximum over 30–90 Hz) or lower 95% bound of height ≤ 0; `edge` < 32 or > 88 Hz; `multiple` ≥ 20% of bootstraps > 8 Hz from the mode, or a second maximum ≥ 10 Hz away with ≥ 70% of the height and a dip ≥ 25%; `ambiguous` < 50% of bootstraps within ±2 Hz of the mode; otherwise `clear`. **Only `clear` enters the primary analysis.** No peak is imputed.
7. **Reliability:** odd/even and first/second halves of accepted trials, each with its own beamformer, voxel and peak. Within-session only; it cannot show stability across days.
8. **Gate:** ≥ 60 clear peaks in the main cohort and odd/even Spearman–Brown ≥ 0.70. If it fails, associations are reported but the hypothesis cannot be called supported.

## People
W0 list `eligible`, qMT passed, co-registration passed, peak `clear`, all covariates present. One fixed set for all nested models. Reduced-correction people (33) are never pooled; they get a separate small check.

## Models (ordinary least squares; bilateral mean over the four visual parcels, W0 GM threshold 0.7)
- **M1** age, sex, `sigma_rel`, distance from isocentre, diffusion motion, MEG head movement, usable trials
- **M2** + MD, FA, MK, thickness, volume, CSF fraction
- **M3** + BPF, R1 (myelin-sensitive)
- **M4** + **H**

**Primary test (one):** partial correlation of `H` with PGF in M4; Freedman–Lane permutation (10,000), two-sided, alpha 0.05. Also the slope in Hz per SD (HC3 interval), a participant bootstrap interval and the change in cross-validated R² of M4 over M3 (10-fold, 200 repeats, identical folds, participant bootstrap interval).

**"Supported" requires all of:** p < 0.05; cross-validated gain > 0; `H_rc` (noise floor removed) same sign and p < 0.05; `H_b0w` same sign; sign unchanged when any one person is left out; the MEG gate. W0 asked the PI which version of `H` is primary; no ruling exists, so `H` stays primary as written in the PI's brief.
**"Regionally specific" requires** the visual partial correlation to differ from every control region (precentral, postcentral, temporal, frontal, parietal, all non-visual) with a bootstrap interval excluding 0. Each control region uses its own covariates.

Simulated power at n = 100 (`tables/power_simulation.json`): 88% for partial r = 0.3, 51% for 0.2; false positives 6% (150 runs). A null cannot exclude small effects.

## Sensitivity
`H_rc`, `H_b0w`, `H_rc_b0w`, `H_pvc`; fewer covariates (with and without age, `sigma_rel`); other outcome definitions (bootstrap-free maximum, centre of gravity 30–80 Hz as published, the published 0.3–1.4 s window); including multiple/ambiguous peaks; diffusion-flagged people out; manual co-registrations out; halves within 4 Hz; V1 proxy and extrastriate separately; Huber regression; people with |DFBETA| > 2/√n out; leave-one-out.

## Secondary (uncorrected, descriptive)
- Log gamma amplitude (mean % increase 30–80 Hz).
- Other diffusion features: high-b curvature, S(2400), S(6000). **No qualified timing estimate exists for WAND** (AxCaliber changes b with diffusion time), so none is tested.
- Occipital MEGA-PRESS (3 T): GABA+ and Glx from the difference spectrum by Gaussian fits, relative to creatine and to unsuppressed water. Used only if ≥ 60 people pass (fit error ≤ 15%, creatine width ≤ 15 Hz) and split-half reliability across transients is ≥ 0.5. Then: association with PGF given M1, and change in the `H` coefficient when GABA+ is added to M4 on the same people. 7 T sLASER is not analysed (no validated basis set available here).

## Interpretation limits
Association, prediction and mechanism are reported separately. `H` is a signal ratio; PGF is a macroscopic field measure. Nothing here measures inhibition, cell density or membrane properties.
