# Phase 1 dictionary screen — audit manifest

Written 2026-12-13 (Stage 0 setup for the blind Phase 1 audit). Every count and hash below was
measured on disk at commit time; nothing here states or summarises a Phase 1 outcome.
Paths are relative to `analysis/reconciliation/phase1_dictionary_screen/` unless they start with `data/`.

"Local-only" = present on disk but gitignored (`*.pkl`, `*.npz`, `*.npy`, `results/logs/`, etc.).
A fresh clone or a separate `git worktree` will NOT contain local-only files.

## Class 1 — Preregistered Primary (Drives Phase 1 Outcome)

| Path | Files on disk | Tracked | Local-only |
|---|---:|---:|---:|
| `results/expA/` | 37 | 5 | 32 |
| `results/expB/` | 92 | 5 | 87 |
| `results/noisy/` | 76 | 4 | 72 |
| `results/numerics/` | 4 | 4 | 0 |
| `reports/decision.json` → key `branches_EVAL` (and `key_numbers_EVAL_primary`) | 1 file | 1 | 0 |

Supporting primary inputs (tracked, top level of `results/`): `data_contract.json`,
`controls_reproduction.json`, `panel_summary.json`, `panel_primary.csv`, `panel_secondary.csv`,
`panel_broad.csv`, `panel_adverse_row.csv`, `input_manifest.json`.
Local-only top-level `results/` files: `source_aux_19.npz`, `source_aux_49.npz`.

## Class 2 — Exploratory Post-Freeze Amendment (Not an Independent Evaluation)

| Path | Files on disk | Tracked | Local-only |
|---|---:|---:|---:|
| `results/amendment/` (Amendment A1, Δ19 / b1500) | 117 | 17 | 100 |

Subfolders/files: `adc/`, `contrib/`, `expA/`, `expB/`, `noisy/`, `numerics/`,
`local_sensitivity.csv`, `selection_amendment.json`. Also `reports/decision.json` key
`amendment_A1_exploratory`. Keep strictly separate from Class 1; see `prereg.md` deviation log.

## Class 3 — Derived Summaries (Mixed Scope — Treat as Claims to Verify)

| Path | Files on disk | Tracked | Local-only |
|---|---:|---:|---:|
| `results/report/` (mixes primary and amendment via its `set` column) | 12 | 12 | 0 |
| `reports/final.md` | 1 | 1 | 0 |
| `status.md` | 1 | 1 | 0 |
| `README.md` | 1 | 1 | 0 |

Also derived (not classified above): `figures/` — 18 files (9 figures × png/pdf), tracked.

## Code, configuration, logs

| Path | Files on disk | Tracked | Local-only |
|---|---:|---:|---:|
| `prereg.md` | 1 | 1 | 0 |
| `config/` (`phase1_config.json`) | 1 | 1 | 0 |
| `src/` (`common.py`, `s00`–`s09`) | 11 | 11 | 0 |
| `tests/` (`test_phase1.py`) | 1 | 1 | 0 |
| `results/logs/` | 18 | 0 | 18 |
| `run_commands_snapshot.txt` (verbatim copy of `results/logs/run_commands.txt`) | 1 | 1 | 0 |

## SHA-256 (measured 2026-12-13)

| File | SHA-256 |
|---|---|
| `prereg.md` | `5632f0c570c4e4384607b6ece187ce282999c5765cd6ebb3159d871415c6592e` |
| `results/input_manifest.json` | `4bcd9333923c9dfd032555e69ac805a9aecda5ba3f75c1b736e036252f04b115` |
| `run_commands_snapshot.txt` (= `results/logs/run_commands.txt`) | `f59273ab2aafead9e6fb9d8f4adce3abf1a268f68638e07c9a0d3ef814514d59` |
| `reports/decision.json` | `1c4dab0aea5ec5ca6a65997d73ee5dd32669904bf01d5beb02d45c09f0df5088` |

## External library inputs (presence and size only; not re-hashed in Stage 0)

From `results/input_manifest.json`. All four exist on disk and are gitignored (`data/libraries/`).

| File | Manifest bytes | On-disk bytes | Manifest SHA-256 |
|---|---:|---:|---|
| `data/libraries/madi_cdmd_d8_D19-49.npz` | 4570051 | 4570051 | `d85199f15122eab3e153b24e5e8f6a214f67dd3446c20e14ec1c2d9e0833f4bc` |
| `data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz` | 11003955 | 11003955 | `f51d845f12aee8f0396378ac61b003f80230cfbc64a5cfa217a993640ef89d0f` |
| `data/libraries/madi_cdmd_d8_D19-49.json` | 56925 | 56925 | `2554f372562cd14a425220398ec008ef89f8e0350c7156ee0e8452d21e94e378` |
| `data/libraries/madi_dense_universal_remediated.npz` | 15242165309 | 15242165309 | **none recorded** (manifest: "not hashed (15 GB)") |

The 15 GB source library has no reference hash:
Stage 1 can confirm its size and record a hash, but cannot verify it against a prior value.

## Clean-tree test command

```
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider analysis/reconciliation/phase1_dictionary_screen/tests
```

## Allowed read-only external dependencies for Stage 1

- `data/libraries/*.npz` (and `data/libraries/madi_cdmd_d8_D19-49.json`, listed in the input manifest)
- `analysis/astra_campaign/reports/check_decision.py` (only this file from that folder)
- read-only `git` state (`git log`, `git show`, `git status`, `git ls-files`, `git check-ignore`)
