# P4: matched three-way models on preprocessing-variant C2 datasets

## Commands run

- `PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/matched_models_preproc.py` (repository root), stdout to scratchpad `p4_stdout.txt`, exit 0, no Traceback. Runtime about 15 minutes.
- Read-only inspection: `grep` on `work/matched_models.log` (old sub-02 and sub-03 summary tables), column and set listing of `work/preproc_test_signals.csv` and `work/preproc_test_fits.csv`.
- Written: `probes/matched_models_preproc.py` (new), `work/matched_models_preproc.csv` (336 rows), `work/matched_models_preproc.log`, this report.
- Not modified: `matched_models.py`, `work/matched_models.log`, anything in `analysis/cdmd_cohort/`.

## Script changes relative to matched_models.py

Signals read from `work/preproc_test_signals.csv`. Five C2 datasets from an explicit table (short name, signal column, fits-CSV set, data tag, has_tails). Check 1 uses `work/preproc_test_fits.csv` for C2 and `work/window_test_matched_fits.csv` for CDMD. Tail fits-CSV sets are found by prefix, suffix and data tag. Datasets with has_tails False are skipped in the tail voxel sets. Everything else is unchanged.

Tail set resolution: for sub-01pre-rawsig the tail set is `C2 sub-01pre rawsig [cortex-like tail]` and `[striatum-like tail]`, resolved uniquely by data tag `mag rice-mean rawsig`. No NOTE (skipped comparison) was printed.

## Check 1 (M1 separate fits vs fits CSVs, class median)

All 42 rows (3 voxel sets x 7 datasets incl. CDMD x 2 amplitude modes) report MATCH on k_io, rho, V and chi2 (4 decimals). No MISMATCH. Check 2 gives max difference 0 for all datasets. Check 2b and Check 3 are unchanged from the original (2b 3.33e-16; Check 3 max errors 1.67e-16, 3.33e-16, 4.77e-08).

## Sanity comparison: sub-02, all class voxels, old log vs new log (2 decimals)

| model | amp | quantity | old | new | result |
|---|---|---|---|---|---|
| M1 | fixed | separate | 1.23 | 1.23 | MATCH |
| M1 | fixed | joint | 16.45 | 16.45 | MATCH |
| M1 | fixed | OOS CDMD->C2 | 50.36 | 50.36 | MATCH |
| M1 | fixed | OOS C2->CDMD | 24.00 | 24.00 | MATCH |
| M2 | fixed | separate / joint / OOS x2 | 0.57 / 8.70 / 50.36 / 13.68 | 0.57 / 8.70 / 50.36 / 13.68 | MATCH |
| M3 | fixed | separate / joint / OOS x2 | 1.17 / 3.26 / 5.61 / 4.28 | 1.17 / 3.26 / 5.61 / 4.28 | MATCH |
| M1 | free | separate / joint / OOS x2 | 0.55 / 10.07 / 40.27 / 17.77 | same | MATCH |
| M2 | free | separate / joint / OOS x2 | 0.28 / 7.28 / 40.27 / 9.29 | same | MATCH |
| M3 | free | separate / joint / OOS x2 | 0.10 / 2.18 / 5.90 / 3.48 | same | MATCH |

Overall: MATCH. The values quoted in the brief (16.41, approximately 24) differ slightly from the logged values (16.45, 24.00); the logged values were used.

## Summary tables (verbatim from work/matched_models_preproc.log)

### all class voxels

| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 1.23 | 16.45 | 50.36 | 24.00 | 0.55 | 10.07 | 40.27 | 17.77 |
| M2 | 8 / 4 | 0.57 | 8.70 | 50.36 | 13.68 | 0.28 | 7.28 | 40.27 | 9.29 |
| M3 | 8 / 4 | 1.17 | 3.26 | 5.61 | 4.28 | 0.10 | 2.18 | 5.90 | 3.48 |

(CDMD + C2 sub-02; same table as the old log.)

| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 0.58 | 12.61 | 40.59 | 18.11 | 0.34 | 9.18 | 37.97 | 17.60 |
| M2 | 8 / 4 | 0.58 | 7.15 | 40.59 | 18.11 | 0.34 | 6.84 | 37.97 | 17.60 |
| M3 | 8 / 4 | 1.16 | 3.22 | 4.37 | 5.00 | 0.22 | 1.50 | 3.31 | 2.10 |

(CDMD + C2 sub-01raw.)

| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 1.09 | 11.76 | 39.24 | 17.71 | 0.41 | 8.80 | 37.47 | 16.46 |
| M2 | 8 / 4 | 0.95 | 7.58 | 39.24 | 9.93 | 0.41 | 7.19 | 37.47 | 16.46 |
| M3 | 8 / 4 | 1.09 | 3.51 | 4.60 | 5.38 | 0.18 | 1.39 | 2.77 | 1.78 |

(CDMD + C2 sub-01pre.)

| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 0.88 | 11.47 | 37.83 | 17.71 | 0.41 | 8.82 | 37.11 | 16.46 |
| M2 | 8 / 4 | 0.88 | 7.59 | 37.83 | 17.71 | 0.41 | 7.16 | 37.11 | 16.46 |
| M3 | 8 / 4 | 1.07 | 3.73 | 4.93 | 6.01 | 0.17 | 1.37 | 2.70 | 1.77 |

(CDMD + C2 sub-01pre-rawsig.)

| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 0.91 | 15.22 | 45.70 | 21.68 | 0.67 | 10.66 | 41.93 | 21.37 |
| M2 | 8 / 4 | 0.77 | 7.71 | 45.70 | 8.93 | 0.42 | 7.38 | 41.93 | 16.02 |
| M3 | 8 / 4 | 1.19 | 3.44 | 5.35 | 4.97 | 0.42 | 2.30 | 5.30 | 3.26 |

(CDMD + C2 sub-01pre-none.)

### cortex-like tail (rows; header as above)

| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 2.61 | 8.47 | 25.15 | 19.99 | 1.26 | 7.55 | 18.27 | 13.22 |
| M2 | 8 / 4 | 2.61 | 8.31 | 25.15 | 19.99 | 1.26 | 7.54 | 18.27 | 13.22 |
| M3 | 8 / 4 | 0.69 | 5.40 | 10.46 | 9.95 | 0.16 | 1.46 | 3.51 | 2.44 |

(CDMD + C2 sub-01raw.)

| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 3.17 | 9.07 | 25.01 | 16.16 | 1.50 | 7.78 | 18.73 | 8.36 |
| M2 | 8 / 4 | 3.17 | 9.07 | 25.01 | 16.16 | 1.50 | 7.78 | 18.73 | 8.36 |
| M3 | 8 / 4 | 0.39 | 5.23 | 10.51 | 10.97 | 0.21 | 0.85 | 2.76 | 1.30 |

(CDMD + C2 sub-01pre.)

| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 3.18 | 9.16 | 25.22 | 16.16 | 1.48 | 7.84 | 18.96 | 8.36 |
| M2 | 8 / 4 | 3.18 | 9.16 | 25.22 | 16.16 | 1.48 | 7.84 | 18.96 | 8.36 |
| M3 | 8 / 4 | 0.35 | 5.24 | 10.55 | 11.05 | 0.20 | 0.86 | 2.90 | 1.37 |

(CDMD + C2 sub-01pre-rawsig.)

### striatum-like tail (rows)

| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 1.77 | 21.23 | 52.46 | 35.72 | 1.00 | 16.87 | 44.91 | 28.57 |
| M2 | 8 / 4 | 1.14 | 7.60 | 27.76 | 28.60 | 0.31 | 6.39 | 24.05 | 20.58 |
| M3 | 8 / 4 | 0.41 | 5.46 | 8.52 | 15.17 | 0.26 | 1.45 | 1.80 | 3.79 |

(CDMD + C2 sub-01raw.)

| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 2.00 | 21.19 | 54.01 | 43.08 | 0.77 | 16.73 | 46.00 | 32.10 |
| M2 | 8 / 4 | 0.96 | 8.07 | 29.45 | 24.38 | 0.23 | 7.36 | 25.45 | 21.52 |
| M3 | 8 / 4 | 0.33 | 6.01 | 8.97 | 16.79 | 0.18 | 2.08 | 2.67 | 5.50 |

(CDMD + C2 sub-01pre.)

| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 1.77 | 21.28 | 52.20 | 37.46 | 0.73 | 16.94 | 45.50 | 32.10 |
| M2 | 8 / 4 | 0.98 | 8.64 | 28.30 | 24.38 | 0.25 | 7.52 | 25.35 | 24.54 |
| M3 | 8 / 4 | 0.32 | 6.74 | 10.38 | 18.85 | 0.18 | 2.22 | 2.84 | 6.03 |

(CDMD + C2 sub-01pre-rawsig.)

## Joint and separate parameters, all class voxels (verbatim from log)

### Separate fits, M1 (amplitude fixed)

| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | a | k_io bound |
|---|---|---|---|---|---|---|---|---|
| CDMD | fixed | 0.384 | 75.0 | 1.2455 | 0.7539 | 0.9390 | 1.0000 | - |
| C2 sub-02 | fixed | 0.846 | 70.0 | 1.9311 | 0.4020 | 0.7763 | 1.0000 | - |
| C2 sub-01raw | fixed | 0.193 | 80.0 | 2.0396 | 0.4021 | 0.8201 | 1.0000 | - |
| C2 sub-01pre | fixed | 0.710 | 95.0 | 2.2762 | 0.3717 | 0.8460 | 1.0000 | - |
| C2 sub-01pre-rawsig | fixed | 0.492 | 95.0 | 2.2762 | 0.3717 | 0.8460 | 1.0000 | - |
| C2 sub-01pre-none | fixed | 0.522 | 80.0 | 2.1547 | 0.3717 | 0.8008 | 1.0000 | - |

### Separate fits, M1 (amplitude free)

| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | a | k_io bound |
|---|---|---|---|---|---|---|---|---|
| CDMD | free | 0.178 | 60.0 | 1.0003 | 0.8822 | 0.8825 | 1.0963 | - |
| C2 sub-02 | free | 0.369 | 80.0 | 2.2762 | 0.3717 | 0.8460 | 0.9209 | - |
| C2 sub-01raw | free | 0.164 | 80.0 | 2.0396 | 0.4021 | 0.8201 | 0.9960 | - |
| C2 sub-01pre | free | 0.229 | 90.0 | 2.2762 | 0.3717 | 0.8460 | 0.9746 | - |
| C2 sub-01pre-rawsig | free | 0.236 | 90.0 | 2.2762 | 0.3717 | 0.8460 | 0.9707 | - |
| C2 sub-01pre-none | free | 0.489 | 80.0 | 2.1547 | 0.3717 | 0.8008 | 0.9958 | - |

### Separate fits, M2 (amplitude fixed)

| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | f | a | k_io bound |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | fixed | 0.384 | 75.0 | 1.2455 | 0.7539 | 0.9390 | 0.000 | 1.0000 | - |
| C2 sub-02 | fixed | 0.189 | 100.0 | 2.0399 | 0.4349 | 0.8871 | 0.075 | 1.0000 | - |
| C2 sub-01raw | fixed | 0.193 | 80.0 | 2.0396 | 0.4021 | 0.8201 | 0.000 | 1.0000 | - |
| C2 sub-01pre | fixed | 0.564 | 115.0 | 2.4042 | 0.3717 | 0.8937 | 0.050 | 1.0000 | - |
| C2 sub-01pre-rawsig | fixed | 0.492 | 95.0 | 2.2762 | 0.3717 | 0.8460 | 0.000 | 1.0000 | - |
| C2 sub-01pre-none | fixed | 0.382 | 125.0 | 2.2758 | 0.4021 | 0.9152 | 0.100 | 1.0000 | - |

### Separate fits, M2 (amplitude free)

| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | f | a | k_io bound |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | free | 0.178 | 60.0 | 1.0003 | 0.8822 | 0.8825 | 0.000 | 1.0963 | - |
| C2 sub-02 | free | 0.106 | 110.0 | 2.2758 | 0.4021 | 0.9152 | 0.075 | 0.9566 | - |
| C2 sub-01raw | free | 0.164 | 80.0 | 2.0396 | 0.4021 | 0.8201 | 0.000 | 0.9960 | - |
| C2 sub-01pre | free | 0.229 | 90.0 | 2.2762 | 0.3717 | 0.8460 | 0.000 | 0.9746 | - |
| C2 sub-01pre-rawsig | free | 0.236 | 90.0 | 2.2762 | 0.3717 | 0.8460 | 0.000 | 0.9707 | - |
| C2 sub-01pre-none | free | 0.244 | 90.0 | 2.0396 | 0.4021 | 0.8201 | 0.050 | 1.0269 | - |

### Separate fits, M3 (amplitude fixed)

| dataset | amp | chi2 (sigma_m) | t_ex (ms) | f | D_i | D_e | a | at bound | D_e > D_i |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | fixed | 0.655 | 34.204 | 0.3228 | 3.5000 | 0.7708 | 1.0000 | D_i@hi | no |
| C2 sub-02 | fixed | 0.520 | 17.842 | 0.4473 | 3.5000 | 0.8281 | 1.0000 | D_i@hi | no |
| C2 sub-01raw | fixed | 0.505 | 12.284 | 0.4565 | 3.5000 | 0.8317 | 1.0000 | D_i@hi | no |
| C2 sub-01pre | fixed | 0.435 | 6.526 | 0.5131 | 3.5000 | 0.8253 | 1.0000 | D_i@hi | no |
| C2 sub-01pre-rawsig | fixed | 0.418 | 6.483 | 0.5130 | 3.5000 | 0.8294 | 1.0000 | D_i@hi | no |
| C2 sub-01pre-none | fixed | 0.539 | 15.792 | 0.4498 | 3.5000 | 0.8412 | 1.0000 | D_i@hi | no |

### Separate fits, M3 (amplitude free)

| dataset | amp | chi2 (sigma_m) | t_ex (ms) | f | D_i | D_e | a | at bound | D_e > D_i |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | free | 0.044 | 38.381 | 0.3021 | 3.5000 | 0.6814 | 0.8997 | D_i@hi | no |
| C2 sub-02 | free | 0.058 | 26.696 | 0.2402 | 0.7177 | 0.8086 | 0.8014 | none at bound | yes |
| C2 sub-01raw | free | 0.177 | 13.514 | 0.4411 | 3.5000 | 0.7324 | 0.9164 | D_i@hi | no |
| C2 sub-01pre | free | 0.132 | 9.468 | 0.4549 | 3.5000 | 0.7127 | 0.9120 | D_i@hi | no |
| C2 sub-01pre-rawsig | free | 0.126 | 9.360 | 0.4555 | 3.5000 | 0.7175 | 0.9132 | D_i@hi | no |
| C2 sub-01pre-none | free | 0.379 | 16.515 | 0.4458 | 3.5000 | 0.7714 | 0.9408 | D_i@hi | no |

### Joint fits, amplitude fixed (a = 1)

| pair | model | joint parameters | joint chi2 (CDMD part, C2 part) | sum of separate fits |
|---|---|---|---|---|
| CDMD + C2 sub-02 | M1 | k_io 110.0 (-), rho 2.1547, V 0.4350, v_i 0.9373 | 16.447 (9.928, 6.519) | 1.230 |
| CDMD + C2 sub-01raw | M1 | k_io 95.0 (-), rho 1.9307, V 0.4705, v_i 0.9085 | 12.613 (8.257, 4.356) | 0.576 |
| CDMD + C2 sub-01pre | M1 | k_io 95.0 (-), rho 1.9307, V 0.4705, v_i 0.9085 | 11.761 (8.257, 3.504) | 1.094 |
| CDMD + C2 sub-01pre-rawsig | M1 | k_io 95.0 (-), rho 1.9307, V 0.4705, v_i 0.9085 | 11.466 (8.257, 3.209) | 0.876 |
| CDMD + C2 sub-01pre-none | M1 | k_io 95.0 (-), rho 1.9307, V 0.4705, v_i 0.9085 | 15.224 (8.257, 6.968) | 0.905 |
| CDMD + C2 sub-02 | M2 | k_io 130.0 (at max), rho 2.1547, V 0.4350, v_i 0.9373, f 0.100 | 8.702 (7.357, 1.345) | 0.573 |
| CDMD + C2 sub-01raw | M2 | k_io 125.0 (-), rho 2.1547, V 0.4350, v_i 0.9373, f 0.075 | 7.147 (6.564, 0.583) | 0.576 |
| CDMD + C2 sub-01pre | M2 | k_io 120.0 (-), rho 2.1547, V 0.4350, v_i 0.9373, f 0.050 | 7.585 (6.560, 1.025) | 0.947 |
| CDMD + C2 sub-01pre-rawsig | M2 | k_io 120.0 (-), rho 2.1547, V 0.4350, v_i 0.9373, f 0.050 | 7.593 (6.560, 1.032) | 0.876 |
| CDMD + C2 sub-01pre-none | M2 | k_io 125.0 (-), rho 2.1547, V 0.4350, v_i 0.9373, f 0.075 | 7.714 (6.564, 1.149) | 0.766 |
| CDMD + C2 sub-02 | M3 | t_ex 21.842 ms, f 0.3981, D_i 3.5000 (at hi), D_e 0.7968, D_e > D_i no | 3.259 (1.869, 1.390) | 1.174 |
| CDMD + C2 sub-01raw | M3 | t_ex 21.875 ms, f 0.3814, D_i 3.5000 (at hi), D_e 0.7962, D_e > D_i no | 3.219 (1.597, 1.622) | 1.159 |
| CDMD + C2 sub-01pre | M3 | t_ex 3.151 ms, f 0.5763, D_i 3.5000 (at hi), D_e 0.7930, D_e > D_i no | 3.511 (2.213, 1.299) | 1.090 |
| CDMD + C2 sub-01pre-rawsig | M3 | t_ex 3.043 ms, f 0.5792, D_i 3.5000 (at hi), D_e 0.7957, D_e > D_i no | 3.735 (2.315, 1.419) | 1.073 |
| CDMD + C2 sub-01pre-none | M3 | t_ex 22.538 ms, f 0.3898, D_i 3.5000 (at hi), D_e 0.8014, D_e > D_i no | 3.435 (1.830, 1.605) | 1.194 |

### Joint fits, amplitude free

| pair | model | joint parameters | joint chi2 (CDMD part, C2 part) | joint amplitudes | sum of separate fits |
|---|---|---|---|---|---|
| CDMD + C2 sub-02 | M1 | k_io 100.0 (-), rho 2.1547, V 0.4350, v_i 0.9373 | 10.073 (6.667, 3.406) | CDMD 0.8916, C2 0.9437 | 0.547 |
| CDMD + C2 sub-01raw | M1 | k_io 115.0 (-), rho 2.5398, V 0.3717, v_i 0.9441 | 9.181 (7.852, 1.329) | not shown in log; see CSV | 0.342 |
| CDMD + C2 sub-01pre | M1 | k_io 115.0 (-), rho 2.5398, V 0.3717, v_i 0.9441 | 8.801 (7.852, 0.949) | not shown in log; see CSV | 0.407 |
| CDMD + C2 sub-01pre-rawsig | M1 | k_io 115.0 (-), rho 2.5398, V 0.3717, v_i 0.9441 | 8.820 (7.852, 0.968) | not shown in log; see CSV | 0.414 |
| CDMD + C2 sub-01pre-none | M1 | k_io 115.0 (-), rho 2.5398, V 0.3717, v_i 0.9441 | 10.659 (7.852, 2.806) | not shown in log; see CSV | 0.667 |
| CDMD + C2 sub-02 | M2 | k_io 130.0 (at max), rho 2.0401, V 0.4704, v_i 0.9597, f 0.075 | 7.277 (6.012, 1.265) | CDMD 0.9362, C2 0.9855 | 0.285 |
| CDMD + C2 sub-01raw | M2 | k_io 130.0 (at max), rho 2.1547, V 0.4350, v_i 0.9373, f 0.075 | 6.843 (6.151, 0.692) | not shown in log; see CSV | 0.342 |
| CDMD + C2 sub-01pre | M2 | k_io 120.0 (-), rho 2.1547, V 0.4350, v_i 0.9373, f 0.050 | 7.185 (6.161, 1.025) | not shown in log; see CSV | 0.407 |
| CDMD + C2 sub-01pre-rawsig | M2 | k_io 120.0 (-), rho 2.1547, V 0.4350, v_i 0.9373, f 0.050 | 7.163 (6.161, 1.002) | not shown in log; see CSV | 0.414 |
| CDMD + C2 sub-01pre-none | M2 | k_io 125.0 (-), rho 2.1547, V 0.4350, v_i 0.9373, f 0.075 | 7.376 (6.377, 0.998) | not shown in log; see CSV | 0.423 |
| CDMD + C2 sub-02 | M3 | t_ex 28.341 ms, f 0.2335, D_i 0.8690, D_e 0.7905, D_e > D_i no | 2.185 (1.339, 0.845) | CDMD 0.8231, C2 0.8223 | 0.103 |
| CDMD + C2 sub-01raw | M3 | t_ex 20.396 ms, f 0.3651, D_i 2.8992, D_e 0.7218, D_e > D_i no | 1.499 (0.793, 0.706) | not shown in log; see CSV | 0.221 |
| CDMD + C2 sub-01pre | M3 | t_ex 17.706 ms, f 0.3746, D_i 3.3154, D_e 0.6926, D_e > D_i no | 1.387 (0.753, 0.634) | not shown in log; see CSV | 0.176 |
| CDMD + C2 sub-01pre-rawsig | M3 | t_ex 17.731 ms, f 0.3743, D_i 3.3370, D_e 0.6932, D_e > D_i no | 1.371 (0.740, 0.631) | not shown in log; see CSV | 0.170 |
| CDMD + C2 sub-01pre-none | M3 | t_ex 27.206 ms, f 0.2424, D_i 0.9535, D_e 0.8052, D_e > D_i no | 2.304 (1.158, 1.146) | not shown in log; see CSV | 0.424 |

Joint amplitudes for the rows marked "not shown in log; see CSV" are in the printed log blocks and in the CSV `amplitudes` column (the grep used for this report filtered them out); they were not re-extracted for this report.

Joint M1 and M2 entry values (rho, V, v_i) for the four C2 datasets other than sub-02 are identical to each other in several rows. Recorded as observed; not interpreted.

## Unexpected items

- Sanity check: MATCH on every number at 2 decimals.
- Check 1: 42 of 42 MATCH; no skipped tail comparisons.
- Separate M3 with amplitude fixed: D_i sits at the upper bound 3.5 for CDMD and all five C2 datasets (D_i@hi). Joint M3 fixed amplitude also has D_i = 3.5000 at the bound in all five pairs.
- M3 separate with amplitude free, C2 sub-02: the fit is at a different solution (D_i 0.7177 < D_e 0.8086, D_e > D_i yes, no parameter at bound), unlike the other four C2 datasets (D_i at 3.5).
- M2 joint, amplitude fixed, pair with sub-02: k_io 130.0 at the library maximum (flag "k_io at max (130)"). Amplitude free, pairs with sub-02 and sub-01raw: k_io at max 130.0 as well.
- M1 separate C2 sub-01pre and C2 sub-01pre-rawsig share the same entry: amplitude fixed (k 95, rho 2.2762, V 0.3717), amplitude free (k 90, rho 2.2762, V 0.3717). Not an error per se; reported as observed.
- Joint M3 at amplitude fixed for sub-01pre and sub-01pre-rawsig gives t_ex about 3 ms, far below the separate fits (about 6.5 ms for these C2 datasets) and far below sub-02 (about 22 ms). Reported as observed.
- No optimizer failures printed; the script did not emit NOTE or MISMATCH lines.
