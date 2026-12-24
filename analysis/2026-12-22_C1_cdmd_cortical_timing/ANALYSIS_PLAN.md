# C1 frozen analysis plan · cortical organization of diffusion-time dependence (CDMD)

Frozen before any regional diffusion signal was extracted or viewed. All results are Class 2 (RDR 2026-12-22).
The SHA-256 and freeze time are in `PLAN_FREEZE.json`. Later changes go in `REPORT.md` under "Amendments"; this file is not edited.

**What was known at freezing.** Acquisition tables, label volumes, voxel counts and label-derived thickness/curvature for one session;
a synthetic interpolation benchmark; general literature. The proxies V1 (1.7 mm) and S1 (1.8 mm) are both thin and M1 (2.5 mm) is
thick, so **partial volume alone could make S1 resemble V1**. Earlier repo studies extracted CDMD signals or MADI fits in these three
regions; I saw their file and ROI names and whole-cortex fit medians in a QC table, not their regional outcomes. The data set itself is therefore not unexposed.

## Data
- Primary: part-real, sub-001..014 ses-01 (n = 14). Repeats: part-real ses-02, sub-001..007 (n = 7, same day).
- Secondary: matched magnitude for the same 21 sessions. Magnitude-only participants (015–026) are not used.
- Shells (s/mm2): 19 ms {50, 350, 800, 1500, 2400, 3450, 4750, 6000}; 49 ms {200, 950, 2300, 4250, 6750, 9850, 13500, 17800}; delta 8 ms, 50 b0,
  32 directions below b = 2400 and 64 from 2400 up (sub-002 ses-02 has 60 at 19 ms b6000; it is kept).
- The release is sorted by shell, so acquisition order is unknown. A gain difference between timings shifts T everywhere: **absolute T is not
  protected; regional differences within a map are.**

## Anatomy
- Released FreeSurfer aparc+aseg (Desikan–Killiany, 34 parcels x 2 hemispheres). V1 = pericalcarine (1021/2021), S1 = postcentral (1022/2022), M1 = precentral (1024/2024).
- T1->DWI rigid transform recovered from the two released label volumes; tissue fractions per DWI voxel by 5x5x5 supersampling of 1 mm labels.
- **Primary parcel mask:** released DWI label = dominant parcel, own-parcel fraction >= 0.5, inside the brain mask, >= 2 voxels from the lateral slab edge.
- **Eligible parcel:** >= 50 mask voxels in every part-real session and <= 10% of its label voxels in the slab-edge zone in every session. If one side fails, the homologue is kept but left out of bilateral analyses.

## Signal and order of operations
1. Mean of raw signed voxel values over the parcel (no clipping, no exclusion of negatives). 2. Arithmetic mean over directions.
3. Divide by the parcel mean of all b0 volumes (ratio of means). 4. Interpolate each timing separately. 5. Logarithm last.
A log is taken only of a positive parcel mean; a non-positive mean is reported as undefined, never replaced. T(b) = ln S49(b) - ln S19(b), b = 2500 and 5000.
- **Primary interpolation:** cubic spline of ln S on ln(1+b), b in ms/um2, anchored at S(0)=1, shells <= 9850. Chosen on synthetic curves only
  (T error RMS <= 0.0015; `tables/interp_synthetic_benchmark.csv`). Alternatives: spline and PCHIP of ln S on b, linear ln S, linear S. Extrapolation raises an error.
- **Uncertainty per value:** direction bootstrap within shell (and b0), 200 draws; interpolation spread = range over the three curved log-methods.
- **Independent halves:** directions of each shell split into two balanced halves (angular order <= 4), b0 odd/even.

## Primary outcome (one test)
Within participant and hemisphere, profile P_r = [T_r(2500)/s1, T_r(5000)/s2]. **Fixed scale:** s_k = mean over the 14 baseline scans of the between-parcel SD of T(b_k); the same two numbers are used everywhere.
Squared distances are **cross-validated** between independent halves, d2(r,q) = sum_k (P_r-P_q)_A,k (P_r-P_q)_B,k, so noise does not inflate them (they may be negative).
**D = d2(M1,S1) - d2(V1,S1)**, averaged over hemispheres; D > 0 means S1 is nearer V1. Test: exact two-sided sign-flip over 14 participants, alpha 0.05; 95% BCa bootstrap CI over participants.

**Reading rule.** "S1 resembles V1 (or M1)" requires the primary p < 0.05 **and** the same sign in: rescans (cross-session distances, n = 7), all log interpolators, partial-volume-corrected T, and anatomically adjusted T.
It is called *not explained by the measured anatomy* only if p < 0.05 also holds in **both** the PV-corrected and adjusted versions. Otherwise it is reported as a signal observation with anatomy as a surviving explanation.

## Secondary analyses
- **Reliability.** Per b: between-parcel variance (cross-session covariance over parcels) against scan–rescan variance after removing each scan's mean; scan–rescan map correlation; leave-one-participant-out (LOPO) map correlation. Participant bootstrap; label-permutation null.
- **Group organization vs individuals.** Variance split into parcel, participant, participant x parcel and scan-rescan residual (7 pairs). Individual differences reported separately with per-parcel ICC.
- **Whole cortex.** Group maps, cross-validated similarity matrix, left–right map correlation and homologue distances, tested by spins of parcel centroids (5000).
- **Beyond ADC and single-time attenuation.** Per participant, regress T from half B across parcels on predictors from half A: ADC(19 ms, b <= 800), ln S19(2500), ln S19(5000). Is the residual map reproducible across participants (LOPO) and rescans?
  Also LOPO parcel identification with [ADC, ln S19(2500), ln S19(5000)] versus adding (a) the two 49 ms values or (b), as a dimension-matched control, two more 19 ms values.
- **PV correction.** Per parcel and shell, least squares of raw signed voxel signal on GM/WM/CSF fractions (voxels whose dominant parcel is that parcel); pure-GM coefficients replace step 1.
- **Anatomical adjustment.** Per participant and half, T regressed over parcels on thickness, curvature, WM and CSF fractions; residuals enter the distance.
- **Other sensitivity.** Stricter mask (own fraction >= 0.8); voxelwise normalization (nonpositive-b0 voxels counted and reported); powder average by spherical-harmonic l=0; a b-scale error common to both timings
  (gradient nonlinearity: not measurable here, so the error needed to cancel the result is reported); motion proxy from b-vector rotation; slab edge; SNR; magnitude data.
- **Negative controls.** (i) Pseudo-T between halves of the 19 ms data; (ii) interpolation-only pseudo-T from dropping one 19 ms shell; (iii) mean signal of ventricle and air at high b (floor should be ~0 in real data); (iv) V1/S1/M1 label permutation.

## Inference
Participants are the unit for participant-level claims. Parcels are never treated as independent people; map associations use spin nulls. Secondary p-values are uncorrected and descriptive.
Not measurable here: age and sex per participant, acquisition order, receive-coil bias, true cytoarchitecture.
