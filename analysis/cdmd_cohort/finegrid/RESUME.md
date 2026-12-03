# Switching the abstract to the refined (2× ρ/V) library: COMPLETED 2026-10-26

Resumed and finished the same day. All 147 jobs ran; then `aggregate.py`, `abstract_numbers.py` (→
`abstract_numbers_rhoV2x.json`), `table1_relsd_rhoV2x.png`, `fig3_surface_means_rhoV2x.png` and
`fig5_surface_relsd_rhoV2x.png`. The notes below are the pause-time record.

## Paused 2026-10-26 (historical)

The goal is to recompute every number and figure of the ISMRM abstract from fits with
`data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz`. Jaden chose this library, not the k_io-refined `_rhoV2x_k2x`. Nothing is
committed.

## State
- **Cohort refit:** `fit_gm_cohort.py`, 5 GM regions, 21 sessions × 7 protocols = 147 jobs. **87 done**, all checked
  intact, in `fits/`. It stopped cleanly; finished jobs are skipped on restart.
- **Aggregation and numbers:** `aggregate.py` and `abstract_numbers.py` are written and verified. Fed the original fits,
  `test_aggregate.py` reproduces the existing tables to 5e-6, and `abstract_numbers.py --original` reproduces every
  current abstract number. They have not been run on the refined fits yet.
- **Figure options already in place** (data must exist first):
  - `make_table1.py --relsd --fine`
  - `make_width_surface.py --relsd --fine`
  - `make_abstract_v3_figures.py fig3_fine_cohort`
  - Fig. 2 is done: `abstract/figures_v3/fig2_posteriors_rhoV2x.png`.
- **The abstract now reports posterior SD/mean** instead of the width ratio (Scott's request).
- **FastSurfer maps for sub-002:** in `abstract/freesurfer/`; see its README for status. Two smoothed figures were in
  progress when paused.

## Resume (from the repo root)
1. Finish the refit. About 60 jobs left, at ~6 min per job per worker with 4 workers, so about 1.5 h:
   ```
   for w in 0 1 2 3; do OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUTF8=1 \
     python -u analysis/cdmd_cohort/finegrid/fit_gm_cohort.py --worker $w --nworkers 4 \
     > analysis/cdmd_cohort/finegrid/logs/worker_$w.log 2>&1 & done; wait
   ```
2. `PYTHONUTF8=1 python analysis/cdmd_cohort/finegrid/aggregate.py`
   → `pi_update/sd_region_medians_allrois_rhoV2x.csv` and `abstract/table1_retest_medians_rhoV2x.csv`.
3. `PYTHONUTF8=1 python analysis/cdmd_cohort/finegrid/abstract_numbers.py`
   → the new Results numbers. Compare them with `abstract_numbers_original.json`.
4. Figures:
   - `make_table1.py --relsd --fine`
   - `make_width_surface.py --relsd --fine` (Fig. 4, SD/mean)
   - `make_abstract_v3_figures.py fig3_fine_cohort` (Fig. 3)
   - FastSurfer (sub-002): the two smoothed figures (`fig3_fs_kio_all9_smoothing_rhoV2x.png`,
     `fig3_fs_means_smoothed_rhoV2x.png`) are coded but never finished a run (about 10 min). Run
     `PYTHONUTF8=1 python analysis/cdmd_cohort/abstract/freesurfer/make_fs_surface_maps.py smooth figures_smoothed`.
     After step 2 has written the cohort CSV, re-run with `figures_rhoV2x figures_smoothed` to get cohort labels
     (README "Status / resume").
5. Update the abstract text with the new values. The latest draft is `ISMRM Abstract 10-21-2026 (4).docx` in Downloads,
   with the SD/mean wording.
