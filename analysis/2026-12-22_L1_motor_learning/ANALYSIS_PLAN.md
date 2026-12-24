# L1 frozen analysis plan (Class 2, exploratory campaign)

Frozen before any parameter map or raw diffusion image was opened, and before any imaging-behaviour relationship was computed.
Hashes and time: `FREEZE.json`. Later changes go in `AMENDMENTS.md`; this file is not edited.

## Prior exposure at the time of freezing
- Read: full paper, S1 Text, original scripts.
- Seen: all behavioural distributions; group mean changes in the authors' MD-defined clusters (their CSV tables), i.e.
  MD/FSOMA/FNEURITE/FEXTRA change in left M1, left PPC, right precuneus, left hippocampus, SMA.
- Known published behavioural results: FNEURITE~MOG association; FNEURITE~overnight gain null (values not reported).
- Not seen: any individual-level imaging-behaviour pairing; any atlas-region imaging value.
The network below contains territory where the authors reported group changes; those clusters were defined by session, not by behaviour.

## Session mapping (verified from log timestamps)
MRI ses-01 = pre-training, ses-02 = ~30 min post, ses-03 = ~24 h post, before the retest.
Behaviour ses-01 = 15 training blocks (day 1); behaviour ses-02 = 8 retest blocks (day 2, after MRI ses-03).
Left (nondominant) hand: contralateral = RIGHT hemisphere.

## Cohort
29 enrolled. Primary N = 27: excluded sub-015 (public retest log is a duplicate of sub-014's; diffusion not released) and
sub-036 (no correct sequence in training blocks 11-15, end-training speed undefined). This equals the authors' behavioural table.
No exclusion on imaging values. Sensitivity: also drop anyone with <50% correct sequences in either window.

## Primary outcome
y = ln(mean intertap interval of correct sequences, retest blocks 1-3), adjusted for ln(same, training blocks 13-15).
Three blocks each side is the authors' published offline-gain window; it averages up to 36 sequences and stays early enough that
retest relearning is limited. ln makes effects proportional. Conditioning on (not subtracting) end-training level limits
regression to the mean. Accuracy: end-training fraction of correct sequences (of 36) is a covariate in both models.

## Primary predictor
d30 = FNEURITE(MRI ses-02) - FNEURITE(MRI ses-01), released MNI maps (already 4 mm smoothed).
Per region and hemisphere: MEDIAN over voxels in the authors' gray matter mask and the Schaefer-400/17-network parcel set
(finite and >0 in all available sessions). Contrast = mean of motor region d30 - mean of control region d30, regions and hemispheres equally weighted.
Motor network (4 regions x 2 hemispheres):
  SMC  = SomMotA (dorsal M1/S1; excludes the face territory SomMotB)
  PMd  = DorsAttnB_FEF
  SMA  = SalVentAttnA_FrMed
  SPL  = DorsAttnA_SPL + DorsAttnB_PostC
Control network (3 x 2):
  OCC  = VisCent_* + VisPeri_*
  STS  = TempPar
  DMPFC = DefaultB_PFCd
Control rationale (not based on observed change): isocortex like the motor set, spread over posterior, lateral and superior-medial
positions, away from strong susceptibility loss (orbitofrontal, temporal pole excluded), outside the sequence-learning network.
Not eligible as control: precuneus, hippocampus/parahippocampus (published responders), dorsolateral prefrontal, insula, inferior parietal.

## Primary test
M0: y ~ ln ITI_end + acc_end.   M1: M0 + z(contrast). OLS.
Metric: leave-one-participant-out dR2 = 1 - PRESS(M1)/PRESS(M0) (z-scoring inside folds).
Inference: Freedman-Lane permutation (10,000; seed 20261222) of the contrast residualised on M0, statistic = dR2, one p-value.
Also: beta, partial r, participant bootstrap 95% CI (10,000), repeated 5-fold CV, minimum detectable partial r at 80% power.
Hypothesis direction: larger motor-specific increase -> faster retest (negative beta). Test is two-sided.
Support requires dR2 > 0 AND permutation p < 0.05. Anything else is reported as "not supported"; the CI says what is excluded.

## Secondary (all labelled secondary; Holm within family)
S1 same model with contrast from FSOMA and MD. S2 24 h contrast (acquired immediately before retest; concurrent, not prospective).
S3 motor and control d30 entered separately (specificity vs global). S4 contralateral-only, ipsilateral-only.
S5 outcome variants: correct sequences/s; authors' % offline gain; all 8 retest blocks. S6 exclusion sensitivity.
S7 published clusters (reproduction or explicitly secondary). S8 predictor adjusted for baseline contrast (regression to the mean).
S9 nuisance: imaging QC measures from raw data.

## Temporal and mechanistic analyses
- Region x session changes for MD, FSOMA, FNEURITE, all atlas regions; global vs motor-specific; laterality; recovery fraction by 24 h.
- 24 h vs baseline and 30 min vs 24 h share sessions; report correlation induced by the shared scan.
- Raw data: powder-averaged S(b)/S(0) per region and session; b0 drift within scan. Shells were acquired in ascending b blocks,
  so within-scan signal drift is confounded with b. Test whether session differences in drift explain fitted changes.
- Model trade-offs: which signal change the fitted fraction changes correspond to; whether a non-compartment change
  (scaling/drift/CSF-like fraction) reproduces them.
- Functional: compare group task-activation map with the diffusion change map spatially (spin/regional permutation), if valid.

## Interpretation limits
No no-learning control group: session effects cannot be attributed to learning. Signal fractions are not cell swelling, neurite growth
or synaptogenesis. Not a washout or savings experiment.
