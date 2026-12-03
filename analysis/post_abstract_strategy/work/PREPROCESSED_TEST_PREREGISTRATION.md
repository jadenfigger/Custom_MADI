# Preprocessed-data test of the Connectome 2.0 volume shift: decision rule

Written 2026-11-12 18:57 USMST (system clock `date` at 18:56:44), by the lead model. At this moment only the
metadata of OpenNeuro `ds006181` have been read (README, bval/bvec, sidecars, pipeline code; report
`agent_reports/P1_ds006181_survey.md`). No image of `ds006181` has been downloaded, opened or fitted. The image download
was started in parallel with writing this file.

## What is being tested

Earlier today (memo section 12.2) the cell library returned a class-median volume of 0.37-0.40 pL for Connectome 2.0
`ds007739` sub-02/sub-03 (delta 6 ms, Delta 13/30 ms) against 0.754 pL (amplitude fixed) / 0.882 pL (amplitude free) for
CDMD sub-002 (delta 8 ms, Delta 19/49 ms): ratio 0.42-0.58. The largest objection was that the Connectome 2.0 images
were raw. `ds006181` is one Connectome 2.0 subject (sub-01, same protocol, same b-values) shipped both raw and after
the group's preprocessing pipeline (code path: optional MP-PCA, Gibbs removal, topup, eddy, gradient-nonlinearity
unwarping with Jacobian intensity scaling; which optional steps were applied to the shipped file is not stated).

## Pipeline (fixed in advance)

Same as `probes/window_test_matched.py` and `probes/multi_run_prep.py`, unchanged in every analysis choice:
whole-brain mask (b0 > 0.3 x 98th percentile, holes filled, eroded 2 voxels); per-volume noise sigma from the odd/even
split of the short-Delta b = 50 shell (5-voxel uniform filter); class rule on the second-moment-corrected signals
(0.55 <= -ln S(b1500 short)/1.5 <= 0.95 and 0.04 < S(b4750 short) < 0.115); nine shells (short Delta b 1500, 2400,
3450, 4750, 6000; long Delta b 2300, 4250, 6750, 9850); library `lib_d6_D13-30_allb_rhoV2x.npz`; sigma_m = 0.010934;
class-median fit with amplitude fixed (a = 1) and free (0.8-1.25). Each run (or run block of the merged preprocessed
file) is normalised by its own mean b0. The reverse-phase-encoded b0 volumes are not used.

Two inputs for the same person:
- **RAW**: the four AP runs of sub-01, treated exactly as sub-02/sub-03 were (rigid b0 registration between runs only).
- **PRE**: the shipped preprocessed 4D file, split into the same four run blocks; no further registration.

Denominators are fixed: CDMD sub-002 whole-brain class median from `work/window_test_matched_fits.csv`,
V = 0.754 pL (a = 1) and 0.882 pL (a free) (magnitude, second-moment correction).

## Noise-floor handling for PRE (decided here, before seeing the images)

Interpolation (and denoising, if applied) lowers the scatter of the preprocessed images but not the Rician floor in
their mean, so the floor in PRE is set by the raw noise level, not by the scatter measured in PRE. Diagnostics, computed
before any fit and without looking at fitted parameters:
- R_sigma = median over the brain mask of sigma(PRE) / sigma(RAW), both from the b = 50 odd/even split.
- F = floor ratio: mean signal in eroded-ventricle CSF over the long-Delta shells with b >= 6750, PRE divided by RAW
  (true signal there is zero, so this is the floor itself).

Primary variants for PRE (all six count), amplitude fixed and free for each:
1. **P-own**: second-moment correction with PRE's own sigma (the literal earlier pipeline).
2. **P-rawsig**: inversion of the Rician mean, with sigma set to the raw level (PRE's sigma map divided by R_sigma;
   if R_sigma < 0.5 the PRE sigma map is too noisy to rescale, and the RAW sigma map rigidly registered to PRE is used
   instead). This is the variant I expect to be closest to correct for interpolated magnitude data.
3. **P-none**: no floor correction (upper bound on the floor's effect).

If F < 0.5 (the pipeline has already removed the floor): P-none becomes the reference variant and P-own / P-rawsig are
reported as over-corrections; the rule below is then applied to P-none and P-own only. If 0.5 <= F < 0.8, all three are
reported and treated as a bracket. For RAW, the three corrections of the earlier pipeline (second-moment, Rician-mean,
none) are reported; second-moment is the reference, as before.

## Primary statistic and thresholds

Ratio = class-median fitted V of sub-01 (PRE) / CDMD value (0.754 for a = 1; 0.882 for a free).

- **Survives preprocessing**: ratio <= 0.65 in all primary variants (i.e. V <= 0.490 pL for a = 1 and <= 0.573 pL for
  a free; library grid steps near there are 0.372, 0.402, 0.435, 0.470 ...).
- **Raw-data artefact**: ratio >= 0.85 in all primary variants (V >= 0.641 / 0.750 pL).
- **Ambiguous**: anything else (any variant between the thresholds, or variants on both sides).

Predictions written down now: if the earlier result was real, RAW sub-01 gives V 0.37-0.44 pL and PRE gives the same
within about one grid step (PRE/RAW ratio 0.85-1.18). If it was an artefact of missing corrections, PRE moves up
towards 0.75 pL while RAW stays near 0.4.

## Controls that must be reported with the verdict

- **Within-subject preprocessing effect**: V(PRE) / V(RAW), k_io(PRE) / k_io(RAW), and the nine class-median signals
  PRE versus RAW, shell by shell (ratio per shell). This isolates preprocessing.
- **Subject variation**: RAW sub-01 against RAW sub-02 / sub-03 (V, k_io, class-voxel count, nine signals).
- **b-scale**: apparent diffusivity of eroded-ventricle CSF from the low-b shells, both Deltas, RAW and PRE. Expected
  3.0-3.3 um^2/ms (earlier: 3.18 and 3.12 in sub-03).
- Class voxel counts and mask sizes for RAW and PRE; run registration shifts for RAW.

## Secondary statistics (reported, no pass/fail threshold except where stated)

- **k_io ratio** sub-01 / CDMD (CDMD: 75 s^-1 a = 1, 60 s^-1 a free). Earlier range 0.9-1.8 and judged "not
  established". No threshold; I do not expect preprocessing to settle it.
- **Out-of-sample chi2** (sigma_m units, a = 1) of the CDMD-fitted cell (class-median entry of CDMD magnitude,
  second-moment) evaluated at the Connectome 2.0 timings against sub-01's nine class-median signals. Earlier: 49-50 for
  sub-02/03, against 0.8-0.9 for their own fit. Pre-stated reading: >= 25 means the cross-protocol failure persists;
  <= 10 means it was largely a raw-data effect.
- **Three-way model race** as `probes/matched_models.py` (cell library; cell library + non-exchanging stick; SMEX):
  separate, joint (18 shells) and out-of-sample chi2 in both directions, for CDMD + sub-01 RAW and CDMD + sub-01 PRE
  (reference correction for each). Pre-stated reading: the earlier conclusion holds if SMEX out-of-sample chi2 is at
  most one third of the cell library's in the CDMD -> C2 direction for PRE.

## Uninterpretable if

- The eroded-ventricle CSF diffusivity in PRE is outside 2.8-3.5 um^2/ms (b-scale or normalisation broken), or the PRE
  class contains fewer than 10,000 voxels.
- The mapping of preprocessed volumes to runs/shells cannot be verified from bval/bvec and image correlation.
- F lies between 0.5 and 0.8 AND the P-none and P-rawsig ratios fall on opposite sides of a threshold (the floor state
  of the shipped file then decides the answer and is unknown).
- The preprocessed images are not magnitude-like in a way that breaks the noise model (for example a large fraction of
  negative voxels inside the brain at high b), unless the P-none variant alone gives a clear answer on shells whose
  signal is well above the floor; in that case the verdict is given on P-none and labelled as such.

## What this test cannot settle

Sub-01 versus CDMD still differs in subject, scanner, TE (53 versus 77 ms) and b-value calibration; gradient
nonlinearity changes the true b-value across the brain and no gradient-deviation map is shipped; whether sub-01 is a
different person from sub-02/sub-03 is not stated in either dataset. Only the same-subject two-protocol data of Chan
et al. 2025 would remove the subject and scanner differences. One CDMD subject on the denominator side (14-subject
spread from a different voxel mix: 0.754 +/- 0.033 pL).

## Exploratory extras (not part of the rule)

Anatomical grey-matter selection from the T1w image if it can be registered and segmented cheaply; test whether
sub-01 is the same brain as sub-02 or sub-03; cortex-like and striatum-like sub-classes as before.
