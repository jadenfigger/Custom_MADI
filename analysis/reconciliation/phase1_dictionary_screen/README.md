# Phase 1: exchange identifiability and acquisition dictionary screen

Self-contained development screen requested by the [reconciliation decision record](../research_decision_record.md).
It asks whether, at 192 diffusion-weighted volumes, six shells at 32 directions separate a 60→70 s⁻¹ change of the
MADI outward-rate label from equal-label geometry changes better than strong three-shell designs at 64 directions, and whether
the production estimator recovers what the measurements contain. Everything outside this directory was treated as
read-only. No new random walks, PDE solutions, human fits or external data were used.

Start with [reports/final.md](reports/final.md) and [reports/decision.json](reports/decision.json).
Plan: [prereg.md](prereg.md) and [config/phase1_config.json](config/phase1_config.json). Progress: [status.md](status.md).

## Layout

| Path | Content |
|---|---|
| `src/common.py` | dictionary loader, protocol definitions, production posterior, covariance scenarios, source-library memory map |
| `src/s00_data_contract.py` | data contract, Monte Carlo SE and b-interpolation checks from the source library, input manifest |
| `src/s01_reproduce_controls.py` | reproduction of the prior record's 369-geometry step and 8-geometry common-weight controls |
| `src/s02_panel.py` | challenge panel: rows, adjacent edges, both orders, weights, CAL/SEL/EVAL families, held-out row |
| `src/s03_expA.py` | Experiment A: exhaustive rival searches (ADJ, BROAD, ANYRATE, OPP, OPP_ANY), matching-bound ceilings |
| `src/s04_expB.py` | Experiment B, noiseless: estimator variants, contrast C, matched timing, freezing control |
| `src/s05_noisy.py` | Experiment B, noisy: posterior fits of 200 noise draws, calls, calibration, triplet selection |
| `src/s06_numerics.py` | Monte Carlo injection, MC separation of rivals, refined-grid rivals, alternative b-interpolation |
| `src/s07_report.py` | tables, figures and decision.json from the saved results |
| `tests/test_phase1.py` | 15 mandatory verification tests |
| `results/` | machine-readable outputs (CSV, pickled case tables, NPZ) and run logs |
| `figures/` | figures used by the report |

## Reproduce

From `src/` with Python 3.11, NumPy, SciPy, pandas, matplotlib and pytest available (single CPU workstation, ≤ 2 GB RAM per process):

```powershell
python -B s00_data_contract.py
python -B s01_reproduce_controls.py
python -B s02_panel.py
python -B s03_expA.py --stage all
python -B s04_expB.py
python -B s05_noisy.py fit --protocols all
python -B s05_noisy.py score
python -B s05_noisy.py select
python -B s06_numerics.py
python -B s07_report.py
python -m pytest -q ..\tests
```

Additional noisy runs used by the report are listed in `results/logs/run_commands.txt`. Seeds: noise 20261212,
Monte Carlo injection 777, CRN proxy sampling 20261212. Runtime and resource figures are in `reports/final.md` §12.


## Amendment A1 (post-freeze, exploratory): Δ19/b1500

- `src/s08_amendment.py` — equal-budget b1500 designs (`common.amended_protocols`), Experiment A scan, noiseless and noisy estimator, ADC-screen diagnostic, shell contributions, SEL-only challenger selection. Outputs in `results/amendment/`.
- `src/s09_amend_numerics.py` — MC injection and refined rivals for the strongest amended designs.
- `src/s07_report.py` — summary tables (`results/report/`), branch evaluation and all figures (`figures/`).

Original and amended results are kept apart (the `set` column in `results/report/*.csv`, separate directories). See the `prereg.md` deviation log for the amendment's dating and disclosures.
