# CDMD cohort: multi-Delta MADI fits (33 sessions)

Generalizes the sub-001 pipeline in `analysis/cdmd_delta_comparison/` to the whole MGH CDMD cohort
(sub-001..026 ses-01; sub-001..007 ses-02, same-day rescans) with a resumable driver, `run_cohort.py`.
Per session it handles two parts: `real` (part-real data, sub-001..014 only) and `mag` (magnitude).

## Layout

- `run_cohort.py` - the driver (imports `run_arms.py` and `sigma_check.py` from `analysis/cdmd_delta_comparison/`).
- `data_prep/status/sub-NNN_ses-SS.json` - written by the download agent; a session is ready when it has
  `"verified": true` (sub-001 ses-01 is always ready). Re-read before every session iteration.
- `outputs/sigma/sub-NNN_ses-SS_<part>.json` - per-session sigma check (same fields as `sigma_m_decision.json`,
  plus `session`, `map_fit`); `outputs/sigma/sigma_summary.csv` - one row per session x part, regenerated each run.
- `outputs/prep_timing/` - wall time of each prep call. `logs/run_cohort.log` - one timestamped line per event.
  `logs/staging/` - scratch for prep (outputs are moved into madi-prep only after the call succeeds).
- Data: `data/subjects/cdmd/derivatives/madi-prep/sub-NNN/ses-SS/dwi/` (shell averages, `arms/` subsets) and
  `.../madi-fits/sub-NNN/ses-SS/<folder>/` (each with `command.txt`, `driver_stdout_stderr.log`, `timing.json`).

## Steps per session x part (in this order)

1. **prep** - `scripts/prepare_cdmd_inputs.py --dwi <raw> --out-dir <madi-prep dwi> --derivative-root <madi-prep>`
   (defaults b 1000-12000; BIDS cdmd brain mask for the noise estimate): one mean-b0 volume plus one direction-averaged
   volume per shell per Delta, per-shell noise in the JSON. Existing shellavg files are never regenerated.
   Every session's (b, n_directions) per shell must equal sub-001's, and the JSON provenance (source file, b range,
   direction scheme, noise present) is checked; a mismatch fails that session loudly and blocks its fits.
2. **map** - MAP fit of A8_all.  3. **sigma** - sigma_m check on that MAP `residual_map` (rule below).
4. **bayes** - Bayes fits A8_all, A3_mixA, A4_mixB, A1_D19, A2_D49.

Library `data/libraries/madi_cdmd_d8_D19-49.npz`. Arms (b in s/mm^2): A1_D19 = D19 {2400, 4750, 6000};
A2_D49 = D49 {2300, 4250, 6750}; A3_mixA = D19 {2400, 6000} + D49 {4250}; A4_mixB = D19 {4750} + D49 {2300, 6750};
A8_all = D19 {1500, 2400, 3450, 4750, 6000} + D49 {2300, 4250, 6750, 9850}.
Every fit is `scripts/fit_data.py --fit --device cpu --direction-scheme prescanner_averaged`, fixed S0, linear residual,
default v_i limits, no free water, no Rician, `--method map` or `--method bayes --sigma-m <value>`.

## Folder naming (under `madi-fits/sub-NNN/ses-SS/`)

| part | MAP | Bayes (global sigma_m) | Bayes (per-session sigma_m) |
|---|---|---|---|
| real | `A8_all_map` | `<arm>_bayes_sigopt` | `<arm>_bayes_sigopt_sigsess` |
| mag | `mag_A8_all_map` | `mag_<arm>_bayes_sigopt` | `mag_<arm>_bayes_sigopt_sigsess` |

Arm subset NIfTIs: `madi-prep/.../dwi/arms/<sub>_<ses>_[part-real_]arm-<arm>_acq-delta<D>_dwi.{nii.gz,bval}`
(no part entity for magnitude). Input mask/segmentation: the `part-real` ones for real, the plain ones for mag.

## Running (repo root, `export PYTHONUTF8=1`)

```
python analysis/cdmd_cohort/run_cohort.py --status                       # table + ETA, no side effects
python analysis/cdmd_cohort/run_cohort.py --phase prep map sigma --dry-run
python analysis/cdmd_cohort/run_cohort.py --phase prep map sigma         # prep + MAP + sigma check, all ready sessions
python analysis/cdmd_cohort/run_cohort.py --phase bayes --sigma-mode global --sigma-m 0.010934
python analysis/cdmd_cohort/run_cohort.py --phase bayes --sigma-mode session
python analysis/cdmd_cohort/run_cohort.py --phase all --sigma-mode global      # everything, per-session order
```

Options: `--sessions sub-001_ses-01 ...`, `--parts real mag`, `--bayes-arms A8_all ...`, `--retry-failed`,
`--max-failures N` (default 3), `--phase` accepts several of `prep map sigma bayes all`.
Order: sub-001..007 (ses-01, ses-02) first, then sub-008.. by number; within a session real before mag.
Fits run strictly sequentially (one fit_data.py at a time, about 1.1-1.7 GB peak RSS); only one driver may run
(`logs/run_cohort.lock`). The driver exits when nothing is pending, so rerun it later to pick up new sessions.

Resume rules: a fit whose `timing.json` has returncode 0 is skipped; a finished folder is never overwritten; a folder
without `timing.json` (interrupted) is moved to `<folder>.interrupted-<timestamp>` and rerun; a fit that finished
with a nonzero return code is shown as FAIL and only rerun with `--retry-failed` (moved to `<folder>.failed-<timestamp>`).
Ctrl-C / SIGTERM / SIGBREAK kill the running fit tree, release the lock and exit with code 130.

## sigma_m rule (`sigma_check.py`)

sigma_noise = RMS over the 9 A8 shells of the implied shell-mean noise (from the prep JSON, by n_directions);
tissue residual = median over GM u WM voxels (brain mask, b0 > 0) of sqrt(MAP residual_map / 6). If the tissue residual
> 1.5 * sigma_noise then sigma_m = tissue residual, else sigma_m = sigma_noise. Bayes in `session` mode uses the
session's value rounded to 5 significant digits; `global` mode uses `--sigma-m` (0.010934 = sub-001 part-real).

## sigma_m decision

**Decision: one global σ_m = 0.010934 for every session and both parts (real, mag).** This is the sub-001 part-real median tissue MAP residual per degree of freedom, from `analysis/cdmd_delta_comparison/outputs/sigma_m_decision.json`.

The per-session rule is computed for all 54 session-parts in `outputs/sigma/sigma_summary.csv` but not used, for three reasons:
- The rule switches branch at the 1.5 × σ_noise threshold. It gives σ_m = σ_noise in 13 of 54 session-parts and the residual in the rest, so per-session σ_m varies from 0.0070 to 0.0133.
- The median tissue residuals behind it vary much less (median 1.61× noise, range 1.11–1.85×).
- A fixed likelihood width keeps the arm and session comparisons, test-retest included, on an equal footing.

Fits that ran with `--sigma-mode session` would go in folders with the `_sigsess` suffix; none were run.

**Primary data set.** Cohort absolute values and between-subject statistics use part-real data only (n = 14). Magnitude data bias GM and deep-GM k_io low by 21–35% (see `report.md`), so `mag_all` (n = 26) is a separate secondary set. The pooled `main` set is kept in the CSVs only and is not recommended.

`*.interrupted-*` fit folders (3) are left over from driver restarts. They are superseded by complete refits and ignored by the analysis; they can be deleted.

## Analysis

Cohort analysis of the finished fits (`scripts/`, entry point `run_analysis.py`; reads fits only, never fits or writes under `data/`).
Re-runnable at any time on whatever fits exist (steps skip with a note when there are too few subjects / pairs):

```
export PYTHONUTF8=1
python analysis/cdmd_cohort/scripts/run_analysis.py [--skip voxelwise qc figures ...] [--force] [--subs sub-001 ...]
python analysis/cdmd_cohort/scripts/selftest.py <scratch_dir>   # unit checks + synthetic 26-subject cohort (writes only to scratch_dir)
```

| script | what it does | main outputs (`outputs/`, `figures/`) |
|---|---|---|
| `common.py` | paths, regions, inclusion mask (mask & b0>0 & ADC<=1.5e-3), loaders, wCV / ICC(3,1) / bootstrap | - |
| `s01_region_medians.py` | regional medians, rel. posterior SD, residuals, exclusion counts of every fit with timing.json rc 0 (incremental) | `region_medians.csv`, `session_region_arm_table.csv` |
| `s00_validate.py` | checks sub-001 ses-01 part-real against `cdmd_delta_comparison/outputs/slide_table_v2.csv` | `validation_slide_table_v2.txt` |
| `s02_regional_stats.py` | inter-subject (main / mag_all / real_only), real vs magnitude, regional test-retest (wCV, ICC, bootstrap CI), multi-Delta comparison, Delta-consistency | `intersubject.csv`, `real_vs_mag.csv`, `test_retest_regional.csv`, `multidelta_cells.csv`, `multidelta_summary.{csv,md}`, `delta_consistency.csv` |
| `s07_voxelwise.py` | rigid (MI) registration ses-02 -> ses-01, voxelwise r / wCV / ICC per region | `test_retest_voxelwise.csv`, `registration_qc.csv`, `registration/`, `figures/qc_registration_sub-NNN.png` |
| `s08_qc.py` | FOV clipping, lateral-edge k_io patch metric and montage | `qc_fov.csv`, `figures/qc_edge_artifact_montage.png` |
| `s09_figures.py` | box/strip, test-retest scatter and Bland-Altman, multi-Delta reproducibility, representative map grid | `figures/*.png`, `representative_subject.json` |
| `s10_report.py` | assembles `report.md` (header lists fits/sessions included and a timestamp) | `report.md` |
