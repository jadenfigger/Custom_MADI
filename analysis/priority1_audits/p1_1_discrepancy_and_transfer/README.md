# P1.1 final CPU-only discrepancy and transfer audit

This README, `metrics.json`, `subject_tiers_*.csv`, and the `c2_full_*` outputs are the final P1.1 results. They supersede the earlier exploratory README and artifacts named `tiers_canonical.csv`, `tiers_rhoV2x.csv`, `tiers_sub002_*.csv`, `canonical_sampled_map.csv`, `canonical_loso_residual_diagnostic.csv`, `c2_sampled_*.csv`, `c2_*_sample.npz`, and `c2_profiled_transfer.csv`. Those older files remain for provenance only and should not be cited as the final analysis.

## CDMD LOSO tiers

The analysis covers 14 ses-01 subjects and six FreeSurfer regions, using 100 fixed-S0 A8 voxels per subject and region. It runs both `data/libraries/madi_cdmd_d8_D19-49.npz` and `data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz`. The 14-fold outputs are `subject_tiers_canonical.csv` and `subject_tiers_rhoV2x.csv`; `subject_tier_summary.csv` reports region-level medians and marginal 90% interval-width ratios against T0.

- T0 uses homoscedastic `sigma_m = 0.010934`.
- T1 uses a subject- and region-specific diagonal thermal proxy. Repeated b=0 temporal SD is propagated through shell direction averaging, with a shared b=0 normalization term retained in the covariance.
- T2 adds the PSD projection of the train-only residual second moment from the other 13 subjects. The held-out subject's proxy thermal covariance is used for its posterior.

The per-subject inputs are `sub-001_noise.npz` through `sub-014_noise.npz`; the propagated 14×6×9×9 covariances are in `subject_noise_covariances.npz`, and shell SDs are in `thermal_proxy_by_subject_region.csv`. Median propagated marginal SD is 0.00721 normalized signal units. These are b0-propagated estimates, not a scanner thermal calibration. The model residual covariance is a plug-in estimate from fitted training residuals; fitting shrinks those residuals, so T2 is not an unbiased physical `Sigma_disc`. LOSO withholds subjects for covariance estimation but the reported posterior means and widths are not empirical truth-coverage measurements.

Posterior means and marginal intervals use the candidate quadrature-volume weights returned by `prepare_bayes_candidates`. They are not MAPs. The C2 comparator described below uses minimum SSE for its MAP-style point estimate; it does not apply quadrature weights to that argmin.

## Harmonized C2 fits and transfer

The harmonized scan maps are `analysis/post_abstract_strategy/work/c2pre_sub-01_maps.npz`; the anatomical segmentation is `analysis/post_abstract_strategy/work/c2_sub01_harmonized/sub-01_tissue_seg.nii.gz`, with label 2 for cortical GM (42,655 voxels) and label 5 for deep WM (22,302 voxels). The full-mask independent C2 fits are saved in `c2_cortical_GM_{fixed,free}_full.npz` and `c2_deep_WM_{fixed,free}_full.npz`. Here `fixed` freezes amplitude at 1; `free` profiles amplitude with bounds `[0.5, 1.5]`. Both use the nine high-b fit shells, `sigma_m = 0.010934`, and the C2 library's q-weighted fixed-sigma profile likelihood for posterior means. The minimum-SSE candidate is reported separately as the MAP-style estimate. This matches the repository's `madi.fitters` `fixed_sigma` convention; amplitude is profiled, not marginalized. `fit_s0_check.json` records the synthetic bounded-amplitude numerical check.

`c2_full_fit_summary.csv` reports physical parameter medians, IQRs, and 500-replicate spatial block-bootstrap 95% CIs from 5-voxel cubes. `c2_full_block_bootstrap.csv` contains the same replicate summaries by parameter. `c2_full_subset_reproduction.json` independently recomputes 64 deterministic random voxels in each region and amplitude mode against the saved arrays. The MAP/Bayes parameters and amplitudes match within floating-point precision; the maximum chi-square difference is below 3.7e-4.

`c2_full_transfer_residuals.csv` and `c2_full_transfer_block_bootstrap.csv` compare the frozen CDMD posterior prediction with independent C2 refits. They report signed residual medians and spatial block-bootstrap CIs in both `sigma_m` units and a per-voxel b0-propagated thermal proxy (`b0sd_rel / sqrt(direction_count)`). The frozen prediction gives each of the 14 CDMD subjects equal weight. The nine fitted C2 shell pairs are exactly `(13 ms, b=1500, 2400, 3450, 4750, 6000)` and `(30 ms, b=2300, 4250, 6750, 9850)`. The C2 low-b pairs `(13 ms, b=50, 350, 800)` and `(30 ms, b=200, 950)` are held out from fitting; b=50 is therefore a genuine transfer check. The same exact `(Delta,b)` tuples are taken from the C2 map shell metadata.

The C2 universal library supports `Delta={13,30} ms` and `b=[0,12000] s/mm²`. Measured `(30 ms, b=13500)` and `(30 ms, b=17800)` are excluded rather than extrapolated. The held-out residuals are conditioned on a single scan and do not include posterior-parameter uncertainty; the spatial bootstrap quantifies voxel sampling dependence for this scan, not population uncertainty. Thermal units are proxy units, not a separately calibrated true thermal-noise measurement.

## Reproduction

Run from the repository root with `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUTF8=1`, and `OPENBLAS_NUM_THREADS=3`, `OMP_NUM_THREADS=3`, `MKL_NUM_THREADS=3`. Main scripts are `tiers_subject_noise.py`, `c2_deep_WM_full_fit.py`, `verify_c2_full_subset.py`, `c2_transfer_eval_full.py`, `c2_block_bootstrap.py`, `c2_transfer_block_bootstrap.py`, `summarize_tiers.py`, `summarize_c2_fits.py`, and `finalize_metrics.py`. All outputs and caches stay in this folder.
