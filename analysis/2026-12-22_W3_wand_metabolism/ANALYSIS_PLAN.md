# W3 analysis plan: cortical microstructure and visual-stimulation oxygen consumption

Class 2, exploratory. Written before any regional CMRO2 or OEF value, or any visual-minus-rest value, was computed here. The SHA-256 of this file and of the scripts is in `PLAN_FREEZE.json`.

## What was already known (exposure)

- **Driver et al. 2024** (n = 33, the same maps): published group means were read. In a visual region chosen from the CBF activation itself, stimulation raised CBF by 16%, CMRO2 by 12% and lowered OEF by 3%. Rest and visual runs correlate at 0.84 for grey-matter CMRO2.
- **Chiarelli et al. 2025**: resting-state calibration agrees with breath-hold calibration across people (grey-matter CMRO2 r = 0.94, about 10% lower). Only the abstract could be read; its cohort was not verified.
- **Carriero et al. 2026 (preprint)**: WAND, n = 29. *Resting* CMRO2 is related to SANDI soma surface-area density across regions (r = 0.29) and across people (r = 0.53). Not addressed there: spatial autocorrelation, myelin, thickness, CBF or OEF as alternatives.
- Seen in this session: W0 predictor distributions for the 27 people below, the registration quality of CBF maps, file geometry. The predictor distribution shows one extreme `H` (-0.86; mean -1.10, SD 0.07).

**Already answered, not claimed as new:** whether stimulation raises visual CMRO2; whether resting CMRO2 covaries with diffusion microstructure across regions and people.
**Incremental question:** does visual-cortex microstructure predict how much a person's CMRO2 *rises* with stimulation, given their baseline? Resting analyses here are a robustness extension in an overlapping cohort, **not an independent replication**.

## Data

- Outcome: published native-space maps, unsmoothed. Rest = breath-hold calibration on grey background (raw `task-breathhold`). Visual = a second, separately calibrated breath-hold run with continuous checkerboard (`task-breathholdchecker`). The resting-state acquisition (`task-rest`) has no published calibrated maps and is not used.
- Units: CBF ml/100 g/min, CMRO2 umol/100 g/min, OEF fraction.
- Predictor: W0 release, official diffusion correction, GM >= 0.7.
- **Linkage** is by exact ID and must be confirmed on the images: each published map must correlate best with that person's own raw perfusion run, and best with the raw run of its stated condition. Anyone failing the person test is excluded. A condition ambiguity is reported, and excluded in a sensitivity analysis.
- **Main sample**: published map and W0 status `eligible` (27 before outcome QC). The four people with reduced diffusion correction are used in one sensitivity analysis only, never pooled in the primary.
- **Outcome exclusions, fixed now**: field of view covers < 70% of the visual region, or < 70% of its occupancy has a valid fit, in either condition; registration R2 < 0.10 in either condition.
- Voxel validity: only hard failures or hard limits of the published code are removed.

- **Run order is confounded with condition**: the visual run came second in all 33 people, about 44 min after the rest run (sidecar times). Any drift between runs is part of the raw "response". The control-cortex change is therefore reported beside every response, and the model with the control response added is a named companion of the primary test.
- Linkage result (before freeze, CBF only): 33/33 people and 66/66 conditions confirmed (own-run r 0.66-0.92, best other person 0.40).

- **Registration** (before freeze, CBF only): the published matrices target the ses-03 T1w (R2 0.14-0.54 against 0.00-0.11 for ses-02), which is then aligned rigidly to ses-02. `sub-42565` has no public ses-03 T1w and no available T1w fits its matrix (R2 0.02), so its resting CBF map was registered directly (R2 0.50) and the published rest-to-visual step kept. Its removal is part of the leave-one-out analysis.

## Regions (anatomy only)

- **Visual**: DKT pericalcarine, cuneus, lingual, lateral occipital, both hemispheres. The published activation ROI is **not** used, because it was selected on the CBF response. V1 proxy (pericalcarine) is a sensitivity region.
- **Control**: frontal, sensorimotor, supramarginal and superior temporal parcels, excluding visual association cortex.
- Regional value = mean weighted by fractional parcel occupancy. Sensitivity: voxels with GM >= 0.5; regression to pure grey matter.

## Primary analysis (one test)

`CMRO2_visual = a + b * CMRO2_rest + g * H + e`, across people, visual region. `H` = unweighted mean of the eight parcel values.
Reported: `g` in umol/100 g/min per SD of `H`, partial r, 95% bootstrap interval (10,000 resamples of people), two-sided Freedman-Lane permutation p (20,000). Threshold 0.05. No other analysis can replace this test.

**Rule for interpretation, fixed now.** W0 showed that `H` contains scanner noise. A tissue interpretation is allowed only if the effect keeps its sign and p < 0.05 in all of: (a) `H_rc`, (b) `H` with `sigma_rel` added, (c) leaving out any one person. `H_b0w` is always reported beside it. If only `H` is significant, the verdict is "not distinguishable from measurement noise".

## Absolute, fractional and baseline-coupled versions

Absolute change and percent change on `H`, unadjusted, are descriptive: change is mechanically coupled to baseline when both contain the same error. Measurement error is estimated from control cortex, where the second run is close to a repeat: random sets of control parcels matched to the visual region's volume give the run-to-run variance. Then: reliability of baseline and of the response; the primary slope re-estimated with the baseline corrected for that unreliability.

## Secondary analyses (Benjamini-Hochberg within each family)

1. **Across regions**, rest: for each person, correlation over parcels (coverage and validity >= 70%) between CMRO2 and `H`, `H_rc`, MD, FA, MK; Fisher z tested across people. Also the group-mean map, tested with 5,000 spatial rotations of parcel centroids. Then with partial volume, thickness, BPF, `sigma_rel` and isocentre distance as covariates.
2. **Across people within each region**, rest: partial correlation per bilateral region with metabolic GM fraction as covariate.
3. **Incremental information**: primary model plus one of BPF, thickness, MD, FA, MK, CSF fraction, isocentre distance, age or sex, one at a time; `H` coefficient and leave-one-out prediction error against the baseline-only model. No feature selection.
4. **CBF and OEF** in the primary model form.
5. **Anatomical specificity**: visual `H` on control-cortex response; control-cortex `H` on visual response; primary model with the control response added; all pairs.
6. **Vascular and calibration explanations**: baseline CBF, CBF and BOLD reactivity to breath-hold, M, transit time, time shift and arterial oxygen content (recovered from the maps), each added singly, and as outcomes of `H`.

## Influence and limits

Leave-one-out over people, Cook's distance, Spearman partial correlation, Huber regression, exclusion of the extreme `H`, W0 flags and `sigma_default`, V1 region, the two partial-volume variants, and maps shifted vertically to each person's best CBF-to-anatomy fit (CBF maps sit 1.2-2.5 mm too low, against 7.8 mm slices; the published transform stays primary). Detectable effect: partial r at 80% power for the final n, and that value after correction for the reliabilities. A null result is reported as the interval of effects still compatible with the data, not as evidence of no relation.

## Stopping

If linkage fails, stop with a feasibility verdict; no perfusion-only substitute. Changes made after outcomes are seen go to `AMENDMENTS.md` and are labelled as such.
