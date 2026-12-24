# W2 analysis plan: microstructure and resting cerebral perfusion (WAND ses-03)

Class 2, exploratory. Frozen in `PLAN_FREEZE.json` (hashes of this file and the analysis code) **before any perfusion value was paired with any diffusion, myelin or architecture value**.
Seen before freezing: W0 documentation and table formats; perfusion images, gray-matter means and alignment scores of 4 pilot people (`sub-05117`, `sub-09540`, `sub-11220`, `sub-13953`), who belong to W0's reduced-correction set and are never in the main cohort. General literature on regional perfusion is known to the analyst.

## 1. Data and calibration (established from files, sidecars, protocol PDF and data paper)

The files named `acq-PCASL_cbf` are **raw tag/control series, not CBF maps**. No CBF derivative is public. 64 x 64 x 22, 3.4 x 3.4 x 5 mm (6 mm spacing), 110 volumes (55 pairs), TR 4.6 s, TE 11 ms, label 1.8 s, single post-label delay (PLD) 2.0 s, ascending 2D slices adding 0-0.73 s, presaturation and two background-suppression inversions. M0: 3 volumes AP and 3 PA, TR 6 s, same readout and scaling. Tag is acquired first. "VEPCASL On" in the protocol is a sequence setting; vessel encoding is tested per person (tag effect must have the same sign in every image quadrant).

Quantification: Alsop et al. 2015 single-compartment model, slice-specific PLD, blood T1 1.65 s, efficiency 0.85 x 0.95^2, partition coefficient 0.90 (0.98 for pure gray matter), M0 corrected for TR 6 s. Units ml/100 g/min. Absolute scale depends on assumed constants; associations use ln CBF, for which any constant factor drops out. No ATT was measured.

Processing: `scripts/s01_perfusion.py` (docstring). FSL is not used, as in W0 (licence). Every step is the published algorithm, implemented in Python/ANTs.

## 2. Outcome

Per person x DKT parcel (31 per hemisphere). **Primary: ln `cbf_pvc`** (in-plane 5 x 5 linear-regression partial-volume correction, Asllani 2008; ratio of parcel sums).
Partial-volume and calibration sensitivity: `raw50`, `raw30`, `raw70` (uncorrected, GM fraction thresholds), `gtm` (joint regression over all parcels), `m0glob` (one M0 per person), `raw50_header` (no perfusion-driven alignment).

## 3. Cohort

W0 list `W2_eligibility.csv`, status `eligible` (128). Never pooled: reduced-correction people (replication-style sensitivity set, n ~29) and people without demographics.
**Perfusion QC, blind to diffusion.** All of: expected series and 110 volumes; tag effect positive in >= 90% of pairs and in >= 80% in every quadrant; mean FD <= 0.5 mm; >= 40 pairs kept; perfusion-GM correlation >= 0.40; half-scan alignment disagreement <= 2 mm; ses-03/ses-02 T1w correlation >= 0.80; cortical coverage >= 0.90; GM CBF (raw50) 20-100; GM/WM ratio >= 1.5.
**Parcel-person value** used if occupancy coverage >= 0.80, >= 5 effective voxels, CBF > 0 and W0 `parcel_qc` = pass. **Parcel** used if valid in >= 90% of people. Missing cells stay missing (pairwise in B; group means in A).

## 4. Predictors (W0, GM >= 0.7)

- **Primary: `H`** = ln S6000 - ln S2400. More negative = faster high-b decay.
- W0 warns that `H` contains the noise floor. **Always reported beside it: `H_b0w` and `H_rc`, and `sigma_rel` as covariate.** Because `H` is a ratio of two diffusion-weighted signals, the b = 0 image (and its blood signal) cancels.
- Conventional diffusion: MD, FA, MK. Secondary diffusion, evaluated separately: `high_b_curvature`, `S_2400`, `S_6000`.
- Myelin-sensitive: BPF (qMT; people passing qMT QC), R1.
- Tissue: ASL-grid GM and CSF fraction, W0 CSF fraction, thickness, curvature. Nuisance: `sigma_rel`, `iso_dist_mm`, ASL motion.
- Architecture maps (C3, `parcels_DKT.csv`): T1w/T2w, layer IV fraction, histological staining, principal functional gradient, thickness.

`MK` and other heavy-tailed variables: values beyond 4 robust SD within a parcel are clipped to that limit.

## 5. Analyses

Notation: y = ln CBF. For each variable x_ij (person i, parcel j): regional part = parcel mean over people of (x_ij - person mean); person part = person mean over parcels (parcel means removed first); **idiosyncratic part = x_ij - person mean - parcel mean + grand mean**. Removing the person mean of ln CBF removes global CBF exactly.

**A. Regional.** Spearman correlation of the group map of y with that of `H`. Nulls: C3 engine, 5,000 parcel spins and 5,000 Moran randomisations; **support requires both p < 0.01** (C3 showed 0.05 is anticonservative). People bootstrap (2,000) for uncertainty from sampling people. Repeated with partial adjustment for (i) thickness + curvature, (ii) + ASL GM fraction, (iii) + MD, FA, MK + BPF. All secondary predictors and architecture maps: max-|r| family-wise p over the set. Shared regional variance: leave-one-lobe-out prediction.

**B. Individual.** (B1) *Person-wide*: person mean y on person mean `H`, adjusted for age, sex, `sigma_rel`, ASL motion; partial r with permutation p (Freedman-Lane, 10,000). (B2, **primary for B**) *Idiosyncratic*: pooled partial correlation of idiosyncratic y and `H`, adjusted for idiosyncratic `sigma_rel`, thickness, ASL GM and CSF fraction, `iso_dist_mm`. Null: whole-person maps of the residual predictor reassigned between people (5,000), preserving each map's spatial structure. Every parcel is scaled to unit SD so that no parcel dominates. CI: people bootstrap. (B3) Per-parcel between-person partial correlations (age, sex, `sigma_rel`, thickness, ASL GM fraction), with and without global CBF; max-|r| and FDR over parcels.
*Scale comparison*: for every predictor, regional r against idiosyncratic and person-wide r, with bootstrap CI for the difference.

**C. Incremental.** Target: y_ij minus the parcel mean of training people. People-grouped 10-fold cross-validation, 20 repeats, ridge with inner 5-fold choice of penalty, each predictor entered as person part and idiosyncratic part. Complete cases with qMT.
 M0: age, sex. M1: M0 + MD, FA, MK + ASL GM and CSF fractions, W0 CSF fraction, thickness + BPF + nuisance (`sigma_rel`, `iso_dist_mm`, ASL motion). **M2: M1 + `H`.** Primary quantity: out-of-sample dR2 = R2(M2) - R2(M1), reported in total and split into person-wide and idiosyncratic error. CI: people bootstrap of paired losses. p: 1,000 reassignments of the `H` part not explained by M1 between people. A gain below 0.01 is called negligible whatever its p. Secondary diffusion features replace `H` one at a time (Holm).

**Controls** (primary results repeated): global CBF (built in; also raw y); stricter motion half; ASL alignment shift; ASL standard error as weight and covariate; ATT proxies (regional spatial coefficient of variation, share of negative-CBF voxels, slice PLD); all perfusion versions of section 2; hct-based individual blood T1; blood pressure, BMI, hour of day, venous oxygenation (`Yv`, from TRUST; never combined into an oxygen-consumption value); W0 strict subset; unstable-`H` parcels removed; left-right averaged DKT, Schaefer-200 (functional, independent of gyri); reduced-correction people as a separate sample.
**Reliability ceiling**: split-half correlation (first/second half of pairs) of idiosyncratic y; left-right homologue agreement. Same scan, so an upper bound.

**Exceptions**: parcels whose residual from the regional fit exceeds 2 robust SD and keeps its sign in >= 95% of people bootstraps and in the raw50 and gtm versions.

## 6. Reading rules

- A tissue interpretation of an `H` result requires the same sign and p < 0.05 for `H_b0w` **and** `H_rc`, and survival of `sigma_rel` adjustment. Otherwise it is reported as a noise-sensitive signal association.
- A regional association without an idiosyncratic one is evidence of shared cortical organisation, not that microstructure sets perfusion in a person. The reverse holds too.
- Null results are reported with CI and with the effect detectable at 80% power (synthetic outcomes on the real predictor structure, `tables/synthetic_test.json`: B2 false-positive rate 5.3%, 80% power at pooled r of about 0.05; C false-positive rate 5.0% and 6.7% for the idiosyncratic and person-wide parts; person-wide tests at n ~ 120 detect |r| of about 0.25).
- Perfusion is not oxygen consumption, metabolic rate or ATP use.

**Overall answer rule for `H`.** "Regional": A supported (both nulls p < 0.01), also after geometry + GM adjustment, same sign in `H_b0w` and `H_rc`. "Individual": B2 p < 0.05 with the same conditions. "Incremental": C total dR2 >= 0.01 with p < 0.05. Each is answered separately; none substitutes for another.

## 7. Order

Code tested on synthetic outcomes -> freeze -> perfusion QC table -> merge -> A, B, C once -> controls -> independent recomputation. Later changes go to `AMENDMENTS.md` and are labelled exploratory.
