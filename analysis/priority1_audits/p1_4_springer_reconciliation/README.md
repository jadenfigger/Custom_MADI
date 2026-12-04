# P1.4 Springer reconciliation

## Data and fitting

The cohort fit covers 14 part-real CDMD `ses-01` datasets and six FreeSurfer ROI labels. It samples up to 2,000 voxels per subject and ROI. For the four-shell `L2s` arm, `b=200` and `950` at `delta=49 ms` were recomputed from 32 raw directions; the `b=2300` and `4250` measurements came from the prepared direction-averaged protocol. The `b0` normalization is the common mean of 50 raw `b0` images. Low-b raw extraction was validated against the prepared sub-001 low-b image, with maximum normalized absolute differences of `5.89e-8` and `3.89e-8` at `b=200` and `950`.

`L2s`, `A2`, `L8`, and `A8` use the stated canonical low-b library, fixed `sigma_m=0.010934`, and identical library support. `cohort_subject_median_summary.csv` reports one regional statistic per subject before cohort aggregation. `cohort_2000.csv` has the subject-by-arm-by-method-by-region estimates; `cohort_2000_cortex_V.csv` retains the sampled cortical voxel values.

## Histogram mode and tail

The pooled cortical sample has 28,000 voxels per arm/method. For L2s MAP, 13,997 voxels (49.99%) have `V>=3 pL`, 10,215 (36.48%) have `V>=5 pL`, and 451 (1.61%) have `V>=10 pL`. L2s Bayes has 4,246/552/223 voxels in those tails. A8 MAP has 12/1/0 and A8 Bayes 41/11/0. The 0.25-pL binned MAP histogram has a low-volume concentration and a broad high-volume branch for L2s; the branch's Scott KDE mode is 5.89 pL under density per pL and 5.95 pL under density per log pL. A8 has no secondary high-volume peak under the same binned analysis. The exact subject-level ordering `k_io(GM)<k_io(WM)` holds in 14/14 L2s MAP subjects and 0/14 for the other arms/methods. Treat these as descriptive sample results, not a latent mixture-model test. See `histogram_mode_tail_summary.json`, `rare_tail_pooled_counts.csv`, and `kio_GM_lt_WM_counts.csv`.

## Fifteen-point weighting sensitivity

`cohort_weight15_paired_2000.csv` compares four measured `b` shells with three 15-point alternatives for the same up-to-2,000-voxel-per-ROI draw across all 14 subjects: linear extrapolation from the four shells, linear interpolation with measured `b=6750` as the high-b anchor, and a flat extension above `b=4250`. The four-shell baseline repeats the original `L2s` fit exactly: all 168 subject/method/ROI rows match with zero numeric difference. In cortical MAP, the four-shell median subject `V` and `V>=3` fraction are 2.872 pL and 49.5%; linear extrapolation gives 2.096 pL and 43.6%, the `b=6750` anchor gives 2.096 pL and 42.4%, and flat extension gives 2.096 pL and 43.9%. Interpolated observations are correlated but deliberately counted as independent terms for this weighting sensitivity; it is exploratory, not a primary likelihood. The `b=6750` anchor and flat extension produce similar results, while adding 15 pseudo-observations changes the four-shell fit substantially. `cohort_weight15_exploratory.csv` retains the earlier 100-voxel P1.1 sample check.

`peak_sensitivity_linear_log_kde.json` compares linear and logarithmic histogram modes, linear-measure and log-measure KDE modes, and a KDE of the `V>=3 pL` branch. The retained library has 206 distinct `V` nodes after 0.001-pL rounding, spanning 0.041-91.605 pL; adjacent rounded gaps range from 0.001 to 13.23 pL. This nonlinear spacing creates multiple local peaks in the raw linear-bin histogram; KDE reports a broad upper branch around 5.9 pL for L2s MAP. Mode prominence depends on whether density is measured per pL or per log pL, so the histogram does not establish a separate tissue population.

## Springer figures and provenance

Paper I Fig. 4a and Paper II Fig. 2a were digitized from the paper pages in this folder. Exact parameter interpolation is applied where supported by the universal library; Paper II `delta=1 ms` is a finite-pulse proxy, not a true narrow-pulse limit. Differences from digitized points include figure-pixel uncertainty and model mismatch. The P1.4 scripts, curves, and error summaries are linked in `metrics.json`.

`provenance_reconciliation.json` records the source for each number mismatch in TODO item 2 and separates final `_rhoV2x` values from canonical and pre-refit audit values. The manuscript-ready nine-shell wCV values are rho 4.6% and `k_io` 5.1% on `_rhoV2x`; canonical values are 4.5% and 5.2%. It separately flags the 14-subject amplitude estimate and pre-refit prior-free sets as unverified.

## Reproduction

Run from repository root with `PYTHONDONTWRITEBYTECODE=1`. Main cohort fitting: `python analysis/priority1_audits/p1_4_springer_reconciliation/cohort_2000.py`. Fifteen-point sensitivity: `python analysis/priority1_audits/p1_4_springer_reconciliation/cohort_weight15.py`. Descriptive summaries: `python analysis/priority1_audits/p1_4_springer_reconciliation/summarize_cohort.py`. Outputs and plotting caches stay in this folder.
