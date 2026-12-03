# Run log — alternative-substrate comparison (2026-11-18)

Environment: Python 3.11.9, numpy 2.1.0, scipy 1.14.1, pandas 2.2.2, numba 0.63.1, matplotlib 3.9.2; Windows 11.
Repository HEAD at run time: 1b79968 (uncommitted working tree; this folder is new and untracked).

Inputs (read only; SHA-256 prefix):
- `analysis/post_abstract_strategy/work/lib_d8_D19-49_allb_rhoV2x.npz` c40585c570265047
- `analysis/post_abstract_strategy/work/lib_d6_D13-30_allb_rhoV2x.npz` 09ea807e932b630e
- `analysis/post_abstract_strategy/work/window_test_signals.csv` f106916e2b816886
- `analysis/cdmd_cohort/nexi_comparison/nexi_model.py` and `analysis/post_abstract_strategy/probes/pas.py` (imported, unmodified)
- noise inputs quoted in `config.json` (`analysis/cdmd_delta_comparison/outputs/sigma_m_decision.json`,
  `analysis/post_abstract_strategy/work/c2_sub01_noise_diag.json`)

| Order | Script | Author | Runtime | Outputs | Log |
|---|---|---|---|---|---|
| 0 | `config.json` | main model | — | declared grid, thresholds, seeds, noise levels (written before any fit) | — |
| 1 | `run_primary.py` (uses `asc.py`) | main model | ~10 s | `tables/synthetic_signals.csv`, `primary_fits.csv`, `primary_pairs.csv`, `transfer_residuals.csv`, `zero_exchange_check.csv`, `library_checks.json`, `human_reference.csv`, `human_transfer_residuals.csv`, `human_resemblance.csv` | `logs/run_primary.log` |
| 2 | `validate.py` | Haiku worker 1, reviewed | ~2 min (scipy ODE reference at 64 orientations) | `tables/validation_*.csv`, `tables/positive_controls.csv` | `logs/validate.log` |
| 3 | `run_noise.py` | Haiku worker 2, reviewed | ~40 s | `tables/noise_realizations.csv`, `noise_summary.csv`, `noise_seeds.csv` | `logs/run_noise.log` |
| 4 | `summarize.py` | main model | ~3 s | `tables/summary_*.csv` (independent recomputation and cross-checks) | `logs/summarize.log` |
| 5 | `make_figures.py` | Haiku worker 3, reviewed | see log | `figures/fig1..3.{png,pdf}`, `figures/figure_values.csv` | `logs/make_figures.log` |

Notes:
- `run_primary.py` was re-run once after adding the human own-fit residual rows to `human_transfer_residuals.csv`;
  `primary_pairs.csv` was byte-for-byte identical before and after (checked with `DataFrame.equals`).
- Seeds: noise seed = 20261118 + 100000·level + 1000·tissue_index + 10·protocol_index; all 24 recorded in
  `tables/noise_seeds.csv`. The primary experiment is noise-free and deterministic.
- `.numba_cache/` in this folder is a compiled-function cache created by numba; it can be deleted.

## Echo-time / T2 follow-up (same day, after the main report)

| Order | Script | Author | Runtime | Outputs | Log |
|---|---|---|---|---|---|
| 6 | `config.json` → `te_arm` | main model | — | TE 77/53 ms, five declared settings and predictions (written before the run); `exploratory_post_hoc_T2_pairs` added after the declared results were seen | — |
| 7 | `run_te_arm.py` | main model | ~8 s | `tables/te_arm_pairs.csv`, `te_arm_signals.csv`, `te_arm_summary.csv`, `te_arm_exploratory_post_hoc.csv` | `logs/run_te_arm.log` |
| 8 | `validate_te_arm.py` | Haiku worker 4, reviewed | see log | `tables/validation_te_arm.csv` | `logs/validate_te_arm.log` |
| 9 | `make_fig4.py` | main model | ~3 s | `figures/fig4_te_t2_arm.{png,pdf}` | stdout |

Notes: writing the `te_arm` block with `json.dump` reformatted `config.json` (indentation only). `run_primary.py` was re-run
afterwards and `primary_pairs.csv` was identical. The equal-T2 control in `run_te_arm.py` asserts agreement with
`primary_pairs.csv` on all 144 rows. An early version of `run_te_arm.py` opened its log at import time; importing it once
for a quick check truncated the log. The log handling was fixed and the script re-run, so the current log is complete.
