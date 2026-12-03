# X6: three-way model comparison on the matched class-median signals (12 Nov 2026)

## Scope and method
- Data: `analysis/post_abstract_strategy/work/window_test_matched_signals.csv` (class-median signals, nine shells). Columns used: `CDMD mag mag 2nd-moment`, `C2 sub-02 mag 2nd-moment`, `C2 sub-03 mag 2nd-moment`, and the `[cortex-like tail]` and `[striatum-like tail]` versions; `CDMD real real` as a reference only.
- Voxel sets: all class voxels, cortex-like tail, striatum-like tail. Pairings: CDMD with C2 sub-02, and CDMD with C2 sub-03.
- M1 cell library: one permeable-cell entry (k_io, rho, V; v_i derived). Library `lib_d8_D19-49_allb_rhoV2x.npz` (CDMD) and `lib_d6_D13-30_allb_rhoV2x.npz` (C2); 74,613 entries each, entry ordering verified identical.
- M2 cell library + non-exchanging stick: S = (1 - f) S_entry + f S_stick(b), S_stick(b) = sqrt(pi / (4 b D_a)) erf(sqrt(b D_a)), b in ms/um^2, D_a = 2.0 um^2/ms fixed, f on 0, 0.025, ..., 0.40.
- M3 SMEX: repository `smex_signal` from `analysis/cdmd_cohort/nexi_comparison/nexi_model.py` (imported, not modified). Fitting re-implemented in `matched_models.py` with the bounds and start grid of `nexi_window_test.py` (t_ex 1-150 ms, f 0.1-0.9, D_i and D_e 0.1-3.5, amplitude 0.8-1.25, 30 starts). Not imported directly because `nexi_window_test.py` loads `window_test_signals.csv` at module level.
- Amplitude "a=1": fixed. Amplitude "free": one amplitude per dataset in [0.8, 1.25], fitted per dataset.
- Out-of-sample (OOS): source parameters are fitted to one dataset and applied to the other with no refit. With a=1 the target amplitude is 1. With free amplitudes the target amplitude is fitted in [0.8, 1.25]; the source fit used is the separate fit in the same amplitude mode.
- chi2 in sigma_m units (sigma_m = 0.010934), sum over shells of (data - model)^2 / sigma_m^2. Residuals are printed as (data - model)/sigma_m.
- Free-parameter counts (amplitude fixed): separate M1 6, M2 8, M3 8 (3, 4, 4 per dataset); joint M1 3, M2 4, M3 4. Free amplitude adds one per dataset.
- Script: `analysis/post_abstract_strategy/probes/matched_models.py`. Outputs: `work/matched_models.csv` (all fits), `work/matched_models.log` (console; reproduced verbatim below).

## Notes on the output
- M2 and M1 give identical OOS values where the CDMD or C2 separate M2 fit returns f = 0 (e.g. CDMD all voxels, all cases, and the cortex-like tail in free mode). This is a consequence of f = 0 at the separate optimum, not a coding error (Check 2).
- M3 separate and joint fits frequently land with D_i at the 3.5 upper bound (fixed-amplitude fits) and, in free-amplitude fits, at D_i of about 0.7-1.0 with amplitudes near 0.82. Several M3 fits therefore have a different, lower-chi2 minimum depending on amplitude mode. Treat as multi-modal. Reported as computed; no further exploration was requested.
- Class-median signals are fitted (one spectrum per class), not voxelwise.

## Full console output (verbatim, from work/matched_models.log)

X6 matched three-way model comparison (12 Nov 2026)
Inputs: work/window_test_matched_signals.csv; sigma_m = 0.010934; libraries share entry ordering: True
Library entries: 74613 (after vi filter); k_io range 0.0 to 130.0
Pairings: CDMD (delta 8; Delta 19/49) with C2 sub-02 and sub-03 (delta 6; Delta 13/30). Shells: b1500 short, b2400 short, b3450 short, b4750 short, b6000 short, b2300 long, b4250 long, b6750 long, b9850 long
Residuals printed as (data - model)/sigma_m. Chi2 in sigma_m units. Amplitude 'free' = one amplitude per dataset in [0.8, 1.25].
Free-parameter counts (amplitude fixed): separate M1 6, M2 8, M3 8 (per dataset 3, 4, 4); joint M1 3, M2 4, M3 4.
Amplitude free adds one parameter per dataset.

## Check 1: M1 separate fits vs work/window_test_matched_fits.csv (class median)
| voxel set | dataset | amp | k_io (mine) | k_io (csv) | rho (mine) | rho (csv) | V (mine) | V (csv) | chi2 (mine) | chi2 (csv) | chi2 (pas.profile_chi2) | result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all class voxels | CDMD | fixed | 75.0 | 75.0 | 1.2455 | 1.2455 | 0.7539 | 0.7539 | 0.3836 | 0.3836 | 0.3836 | MATCH |
| all class voxels | CDMD | free | 60.0 | 60.0 | 1.0003 | 1.0003 | 0.8822 | 0.8822 | 0.1783 | 0.1783 | 0.1783 | MATCH |
| all class voxels | C2 sub-02 | fixed | 70.0 | 70.0 | 1.9311 | 1.9311 | 0.4020 | 0.4020 | 0.8464 | 0.8464 | 0.8464 | MATCH |
| all class voxels | C2 sub-02 | free | 80.0 | 80.0 | 2.2762 | 2.2762 | 0.3717 | 0.3717 | 0.3687 | 0.3687 | 0.3687 | MATCH |
| all class voxels | C2 sub-03 | fixed | 90.0 | 90.0 | 2.2762 | 2.2762 | 0.3717 | 0.3717 | 0.8531 | 0.8531 | 0.8531 | MATCH |
| all class voxels | C2 sub-03 | free | 85.0 | 85.0 | 2.1545 | 2.1545 | 0.4021 | 0.4021 | 0.3345 | 0.3345 | 0.3345 | MATCH |
| cortex-like tail | CDMD | fixed | 90.0 | 90.0 | 1.1793 | 1.1793 | 0.8153 | 0.8153 | 2.1229 | 2.1229 | 2.1229 | MATCH |
| cortex-like tail | CDMD | free | 100.0 | 100.0 | 1.1793 | 1.1793 | 0.8153 | 0.8153 | 1.0106 | 1.0106 | 1.0106 | MATCH |
| cortex-like tail | C2 sub-02 | fixed | 80.0 | 80.0 | 1.7300 | 1.7300 | 0.4706 | 0.4706 | 0.9312 | 0.9312 | 0.9312 | MATCH |
| cortex-like tail | C2 sub-02 | free | 125.0 | 125.0 | 2.5398 | 2.5398 | 0.3717 | 0.3717 | 0.0931 | 0.0931 | 0.0931 | MATCH |
| cortex-like tail | C2 sub-03 | fixed | 105.0 | 105.0 | 2.0399 | 2.0399 | 0.4349 | 0.4349 | 0.5178 | 0.5178 | 0.5178 | MATCH |
| cortex-like tail | C2 sub-03 | free | 110.0 | 110.0 | 2.2758 | 2.2758 | 0.4021 | 0.4021 | 0.0456 | 0.0456 | 0.0456 | MATCH |
| striatum-like tail | CDMD | fixed | 45.0 | 45.0 | 1.1163 | 1.1163 | 0.7537 | 0.7537 | 1.0259 | 1.0259 | 1.0259 | MATCH |
| striatum-like tail | CDMD | free | 40.0 | 40.0 | 1.0004 | 1.0004 | 0.7538 | 0.7538 | 0.5976 | 0.5976 | 0.5976 | MATCH |
| striatum-like tail | C2 sub-02 | fixed | 65.0 | 65.0 | 2.0398 | 2.0398 | 0.3716 | 0.3716 | 1.0768 | 1.0768 | 1.0768 | MATCH |
| striatum-like tail | C2 sub-02 | free | 70.0 | 70.0 | 2.1547 | 2.1547 | 0.3717 | 0.3717 | 0.8027 | 0.8027 | 0.8027 | MATCH |
| striatum-like tail | C2 sub-03 | fixed | 70.0 | 70.0 | 2.0396 | 2.0396 | 0.4021 | 0.4021 | 0.7701 | 0.7701 | 0.7701 | MATCH |
| striatum-like tail | C2 sub-03 | free | 70.0 | 70.0 | 2.0396 | 2.0396 | 0.4021 | 0.4021 | 0.6717 | 0.6717 | 0.6717 | MATCH |

## Check 2: M2 with f = 0 equals M1 (all entries, chi2 per entry)
| voxel set | dataset | amp | max |chi2(M2,f=0) - chi2(M1)| over entries | M1 min chi2 | M2 (f=0 only) min chi2 |
|---|---|---|---|---|---|
| all class voxels | CDMD | fixed | 0.00e+00 | 0.3836 | 0.3836 |
| all class voxels | CDMD | free | 0.00e+00 | 0.1783 | 0.1783 |
| all class voxels | C2 sub-02 | fixed | 0.00e+00 | 0.8464 | 0.8464 |
| all class voxels | C2 sub-02 | free | 0.00e+00 | 0.3687 | 0.3687 |
| all class voxels | C2 sub-03 | fixed | 0.00e+00 | 0.8531 | 0.8531 |
| all class voxels | C2 sub-03 | free | 0.00e+00 | 0.3345 | 0.3345 |
| cortex-like tail | CDMD | fixed | 0.00e+00 | 2.1229 | 2.1229 |
| cortex-like tail | CDMD | free | 0.00e+00 | 1.0106 | 1.0106 |
| cortex-like tail | C2 sub-02 | fixed | 0.00e+00 | 0.9312 | 0.9312 |
| cortex-like tail | C2 sub-02 | free | 0.00e+00 | 0.0931 | 0.0931 |
| cortex-like tail | C2 sub-03 | fixed | 0.00e+00 | 0.5178 | 0.5178 |
| cortex-like tail | C2 sub-03 | free | 0.00e+00 | 0.0456 | 0.0456 |
| striatum-like tail | CDMD | fixed | 0.00e+00 | 1.0259 | 1.0259 |
| striatum-like tail | CDMD | free | 0.00e+00 | 0.5976 | 0.5976 |
| striatum-like tail | C2 sub-02 | fixed | 0.00e+00 | 1.0768 | 1.0768 |
| striatum-like tail | C2 sub-02 | free | 0.00e+00 | 0.8027 | 0.8027 |
| striatum-like tail | C2 sub-03 | fixed | 0.00e+00 | 0.7701 | 0.7701 |
| striatum-like tail | C2 sub-03 | free | 0.00e+00 | 0.6717 | 0.6717 |
Check 2b: stick term at f = 1 (SMEX, tex = 1e6 ms, D_i = 2.0, delta 8) vs closed form used for M2:
   max abs diff = 3.33e-16

## Check 3: SMEX function limits (repository smex_signal; b in ms/um^2)
   f = 0 vs exp(-b D_e) (D_e = 1): max abs err 1.67e-16
   f = 1 vs sqrt(pi/(4 b D_i)) erf(sqrt(b D_i)) (D_i = 2): max abs err 3.33e-16
   interior point vs nexi_model.smex_reference (ODE): max abs diff 4.77e-08

## Reference: CDMD real real (all voxels), separate fits
### reference M1
| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | a | k_io bound |
|---|---|---|---|---|---|---|---|---|
| CDMD real real | fixed | 1.076 | 75.0 | 1.2455 | 0.7539 | 0.9390 | 1.0000 | - |
| CDMD real real | free | 0.335 | 50.0 | 0.8964 | 0.8822 | 0.7908 | 1.1564 | - |
### reference M2
| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | f | a | k_io bound |
|---|---|---|---|---|---|---|---|---|---|
| CDMD real real | fixed | 0.592 | 65.0 | 1.1166 | 0.8152 | 0.9103 | 0.025 | 1.0000 | - |
| CDMD real real | free | 0.253 | 75.0 | 1.0571 | 0.8819 | 0.9322 | 0.050 | 1.0681 | - |
### reference M3
| dataset | amp | chi2 (sigma_m) | t_ex (ms) | f | D_i | D_e | a | at bound | D_e > D_i |
|---|---|---|---|---|---|---|---|---|---|
| CDMD real real | fixed | 0.455 | 45.878 | 0.3259 | 3.5000 | 0.7887 | 1.0000 | D_i@hi | no |
| CDMD real real | free | 0.092 | 50.787 | 0.3160 | 3.5000 | 0.7165 | 0.9204 | D_i@hi | no |


################################ VOXEL SET: all class voxels ################################

### all class voxels | M1 separate fits | amplitude fixed
| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | a | k_io bound |
|---|---|---|---|---|---|---|---|---|
| CDMD | fixed | 0.384 | 75.0 | 1.2455 | 0.7539 | 0.9390 | 1.0000 | - |
| C2 sub-02 | fixed | 0.846 | 70.0 | 1.9311 | 0.4020 | 0.7763 | 1.0000 | - |
| C2 sub-03 | fixed | 0.853 | 90.0 | 2.2762 | 0.3717 | 0.8460 | 1.0000 | - |

#### all class voxels | M1 joint, pair CDMD + C2 sub-02 | amplitude fixed
joint parameters: entry: k_io = 110.0 (-), rho = 2.1547 (1e6/uL), V = 0.4350 pL, v_i = 0.9373
joint amplitudes: fixed at 1
joint chi2 = 16.447 (CDMD part 9.928, C2 part 6.519); sum of separate fits = 1.230
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | -1.227 | -0.541 |
| b2400 short | -0.930 | +0.557 |
| b3450 short | -0.984 | +0.810 |
| b4750 short | -1.174 | +1.019 |
| b6000 short | -1.263 | +1.225 |
| b2300 long | +0.353 | -0.166 |
| b4250 long | +1.108 | +0.689 |
| b6750 long | +1.138 | +0.943 |
| b9850 long | +0.985 | +1.153 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 50.357, a = 1.0000; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 23.998, a = 1.0000

#### all class voxels | M1 joint, pair CDMD + C2 sub-03 | amplitude fixed
joint parameters: entry: k_io = 110.0 (-), rho = 2.1547 (1e6/uL), V = 0.4350 pL, v_i = 0.9373
joint amplitudes: fixed at 1
joint chi2 = 14.397 (CDMD part 9.928, C2 part 4.469); sum of separate fits = 1.237
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | -1.227 | -0.219 |
| b2400 short | -0.930 | +0.648 |
| b3450 short | -0.984 | +0.741 |
| b4750 short | -1.174 | +0.831 |
| b6000 short | -1.263 | +1.009 |
| b2300 long | +0.353 | -0.153 |
| b4250 long | +1.108 | +0.509 |
| b6750 long | +1.138 | +0.747 |
| b9850 long | +0.985 | +0.950 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 49.157, a = 1.0000; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 17.886, a = 1.0000

### all class voxels | M1 separate fits | amplitude free
| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | a | k_io bound |
|---|---|---|---|---|---|---|---|---|
| CDMD | free | 0.178 | 60.0 | 1.0003 | 0.8822 | 0.8825 | 1.0963 | - |
| C2 sub-02 | free | 0.369 | 80.0 | 2.2762 | 0.3717 | 0.8460 | 0.9209 | - |
| C2 sub-03 | free | 0.335 | 85.0 | 2.1545 | 0.4021 | 0.8663 | 0.9657 | - |

#### all class voxels | M1 joint, pair CDMD + C2 sub-02 | amplitude free
joint parameters: entry: k_io = 100.0 (-), rho = 2.1547 (1e6/uL), V = 0.4350 pL, v_i = 0.9373
joint amplitudes: CDMD 0.8916, C2 0.9437
joint chi2 = 10.073 (CDMD part 6.667, C2 part 3.406); sum of separate fits = 0.547
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.514 | -0.352 |
| b2400 short | -0.345 | +0.272 |
| b3450 short | -0.872 | +0.434 |
| b4750 short | -1.221 | +0.693 |
| b6000 short | -1.327 | +0.966 |
| b2300 long | +0.670 | -0.775 |
| b4250 long | +0.765 | +0.021 |
| b6750 long | +0.825 | +0.493 |
| b9850 long | +0.747 | +0.873 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 40.267, a = 1.2352; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 17.772, a = 0.8884

#### all class voxels | M1 joint, pair CDMD + C2 sub-03 | amplitude free
joint parameters: entry: k_io = 100.0 (-), rho = 2.1547 (1e6/uL), V = 0.4350 pL, v_i = 0.9373
joint amplitudes: CDMD 0.8916, C2 0.9462
joint chi2 = 8.882 (CDMD part 6.667, C2 part 2.215); sum of separate fits = 0.513
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.514 | -0.109 |
| b2400 short | -0.345 | +0.315 |
| b3450 short | -0.872 | +0.334 |
| b4750 short | -1.221 | +0.484 |
| b6000 short | -1.327 | +0.735 |
| b2300 long | +0.670 | -0.814 |
| b4250 long | +0.765 | -0.182 |
| b6750 long | +0.825 | +0.285 |
| b9850 long | +0.747 | +0.664 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 37.441, a = 1.2390; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 13.797, a = 0.9228

### all class voxels | M2 separate fits | amplitude fixed
| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | f | a | k_io bound |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | fixed | 0.384 | 75.0 | 1.2455 | 0.7539 | 0.9390 | 0.000 | 1.0000 | - |
| C2 sub-02 | fixed | 0.189 | 100.0 | 2.0399 | 0.4349 | 0.8871 | 0.075 | 1.0000 | - |
| C2 sub-03 | fixed | 0.223 | 120.0 | 2.1547 | 0.4350 | 0.9373 | 0.075 | 1.0000 | - |

#### all class voxels | M2 joint, pair CDMD + C2 sub-02 | amplitude fixed
joint parameters: entry: k_io = 130.0 (k_io at max (130)), rho = 2.1547 (1e6/uL), V = 0.4350 pL, v_i = 0.9373, f = 0.100
joint amplitudes: fixed at 1
joint chi2 = 8.702 (CDMD part 7.357, C2 part 1.345); sum of separate fits = 0.573
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.073 | +0.223 |
| b2400 short | -0.222 | +0.716 |
| b3450 short | -0.837 | +0.438 |
| b4750 short | -1.453 | +0.253 |
| b6000 short | -1.769 | +0.250 |
| b2300 long | +1.035 | +0.555 |
| b4250 long | +0.444 | +0.332 |
| b6750 long | -0.079 | +0.106 |
| b9850 long | -0.296 | +0.187 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 50.357, a = 1.0000; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 13.681, a = 1.0000

#### all class voxels | M2 joint, pair CDMD + C2 sub-03 | amplitude fixed
joint parameters: entry: k_io = 125.0 (-), rho = 2.1547 (1e6/uL), V = 0.4350 pL, v_i = 0.9373, f = 0.075
joint amplitudes: fixed at 1
joint chi2 = 8.366 (CDMD part 6.564, C2 part 1.802); sum of separate fits = 0.606
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | -0.151 | +0.432 |
| b2400 short | -0.305 | +0.838 |
| b3450 short | -0.796 | +0.516 |
| b4750 short | -1.324 | +0.295 |
| b6000 short | -1.599 | +0.308 |
| b2300 long | +0.984 | +0.508 |
| b4250 long | +0.678 | +0.334 |
| b6750 long | +0.267 | +0.177 |
| b9850 long | +0.052 | +0.252 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 49.157, a = 1.0000; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 9.948, a = 1.0000

### all class voxels | M2 separate fits | amplitude free
| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | f | a | k_io bound |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | free | 0.178 | 60.0 | 1.0003 | 0.8822 | 0.8825 | 0.000 | 1.0963 | - |
| C2 sub-02 | free | 0.106 | 110.0 | 2.2758 | 0.4021 | 0.9152 | 0.075 | 0.9566 | - |
| C2 sub-03 | free | 0.136 | 115.0 | 2.2758 | 0.4021 | 0.9152 | 0.075 | 0.9882 | - |

#### all class voxels | M2 joint, pair CDMD + C2 sub-02 | amplitude free
joint parameters: entry: k_io = 130.0 (k_io at max (130)), rho = 2.0401 (1e6/uL), V = 0.4704 pL, v_i = 0.9597, f = 0.075
joint amplitudes: CDMD 0.9362, C2 0.9855
joint chi2 = 7.277 (CDMD part 6.012, C2 part 1.265); sum of separate fits = 0.285
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.568 | -0.290 |
| b2400 short | -0.156 | +0.413 |
| b3450 short | -0.810 | +0.405 |
| b4750 short | -1.330 | +0.433 |
| b6000 short | -1.552 | +0.542 |
| b2300 long | +0.825 | -0.513 |
| b4250 long | +0.381 | -0.179 |
| b6750 long | +0.071 | +0.000 |
| b9850 long | -0.052 | +0.266 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 40.267, a = 1.2352; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 9.292, a = 0.9254

#### all class voxels | M2 joint, pair CDMD + C2 sub-03 | amplitude free
joint parameters: entry: k_io = 120.0 (-), rho = 1.7308 (1e6/uL), V = 0.5505 pL, v_i = 0.9528, f = 0.075
joint amplitudes: CDMD 1.0204, C2 1.0828
joint chi2 = 6.705 (CDMD part 4.391, C2 part 2.314); sum of separate fits = 0.314
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.121 | -0.493 |
| b2400 short | -0.004 | +0.686 |
| b3450 short | -0.533 | +0.685 |
| b4750 short | -1.070 | +0.586 |
| b6000 short | -1.330 | +0.616 |
| b2300 long | +0.937 | -0.549 |
| b4250 long | +0.525 | -0.253 |
| b6750 long | +0.060 | -0.202 |
| b9850 long | -0.139 | +0.045 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 37.441, a = 1.2390; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 8.431, a = 0.9563

### all class voxels | M3 separate fits | amplitude fixed
| dataset | amp | chi2 (sigma_m) | t_ex (ms) | f | D_i | D_e | a | at bound | D_e > D_i |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | fixed | 0.655 | 34.204 | 0.3228 | 3.5000 | 0.7708 | 1.0000 | D_i@hi | no |
| C2 sub-02 | fixed | 0.520 | 17.842 | 0.4473 | 3.5000 | 0.8281 | 1.0000 | D_i@hi | no |
| C2 sub-03 | fixed | 0.423 | 16.975 | 0.4332 | 3.5000 | 0.8092 | 1.0000 | D_i@hi | no |

#### all class voxels | M3 joint, pair CDMD + C2 sub-02 | amplitude fixed
joint parameters: t_ex = 21.842 ms, f = 0.3981, D_i = 3.5000, D_e = 0.7968, D_e > D_i: no
joint amplitudes: fixed at 1
joint chi2 = 3.259 (CDMD part 1.869, C2 part 1.390); sum of separate fits = 1.174
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.054 | -0.952 |
| b2400 short | +0.066 | +0.144 |
| b3450 short | -0.147 | +0.409 |
| b4750 short | -0.598 | +0.356 |
| b6000 short | -0.980 | +0.199 |
| b2300 long | +0.683 | +0.167 |
| b4250 long | +0.071 | +0.188 |
| b6750 long | -0.165 | +0.112 |
| b9850 long | -0.155 | +0.233 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 5.612, a = 1.0000; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 4.277, a = 1.0000

#### all class voxels | M3 joint, pair CDMD + C2 sub-03 | amplitude fixed
joint parameters: t_ex = 21.980 ms, f = 0.3873, D_i = 3.5000, D_e = 0.7883, D_e > D_i: no
joint amplitudes: fixed at 1
joint chi2 = 2.346 (CDMD part 1.409, C2 part 0.937); sum of separate fits = 1.078
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | -0.093 | -0.774 |
| b2400 short | +0.031 | +0.206 |
| b3450 short | -0.093 | +0.401 |
| b4750 short | -0.491 | +0.283 |
| b6000 short | -0.857 | +0.115 |
| b2300 long | +0.621 | +0.126 |
| b4250 long | +0.132 | +0.086 |
| b6750 long | -0.076 | +0.024 |
| b9850 long | -0.076 | +0.130 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 3.605, a = 1.0000; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 2.809, a = 1.0000

### all class voxels | M3 separate fits | amplitude free
| dataset | amp | chi2 (sigma_m) | t_ex (ms) | f | D_i | D_e | a | at bound | D_e > D_i |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | free | 0.044 | 38.381 | 0.3021 | 3.5000 | 0.6814 | 0.8997 | D_i@hi | no |
| C2 sub-02 | free | 0.058 | 26.696 | 0.2402 | 0.7177 | 0.8086 | 0.8014 | none at bound | yes |
| C2 sub-03 | free | 0.084 | 24.938 | 0.2312 | 0.7189 | 0.8060 | 0.8169 | none at bound | yes |

#### all class voxels | M3 joint, pair CDMD + C2 sub-02 | amplitude free
joint parameters: t_ex = 28.341 ms, f = 0.2335, D_i = 0.8690, D_e = 0.7905, D_e > D_i: no
joint amplitudes: CDMD 0.8231, C2 0.8223
joint chi2 = 2.185 (CDMD part 1.339, C2 part 0.845); sum of separate fits = 0.103
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.406 | -0.424 |
| b2400 short | -0.097 | +0.110 |
| b3450 short | -0.242 | +0.389 |
| b4750 short | -0.559 | +0.431 |
| b6000 short | -0.880 | +0.319 |
| b2300 long | +0.129 | -0.151 |
| b4250 long | -0.021 | +0.142 |
| b6750 long | -0.036 | +0.226 |
| b9850 long | -0.029 | +0.347 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 5.903, a = 0.9025; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 3.481, a = 0.8044

#### all class voxels | M3 joint, pair CDMD + C2 sub-03 | amplitude free
joint parameters: t_ex = 27.855 ms, f = 0.2402, D_i = 0.9911, D_e = 0.7811, D_e > D_i: no
joint amplitudes: CDMD 0.8273, C2 0.8293
joint chi2 = 1.437 (CDMD part 0.883, C2 part 0.554); sum of separate fits = 0.128
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.303 | -0.298 |
| b2400 short | -0.090 | +0.157 |
| b3450 short | -0.160 | +0.376 |
| b4750 short | -0.436 | +0.355 |
| b6000 short | -0.745 | +0.232 |
| b2300 long | +0.086 | -0.221 |
| b4250 long | +0.034 | +0.023 |
| b6750 long | +0.042 | +0.126 |
| b9850 long | +0.041 | +0.234 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 3.779, a = 0.9051; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 2.121, a = 0.8184


################################ VOXEL SET: cortex-like tail ################################

### cortex-like tail | M1 separate fits | amplitude fixed
| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | a | k_io bound |
|---|---|---|---|---|---|---|---|---|
| CDMD | fixed | 2.123 | 90.0 | 1.1793 | 0.8153 | 0.9615 | 1.0000 | - |
| C2 sub-02 | fixed | 0.931 | 80.0 | 1.7300 | 0.4706 | 0.8141 | 1.0000 | - |
| C2 sub-03 | fixed | 0.518 | 105.0 | 2.0399 | 0.4349 | 0.8871 | 1.0000 | - |

#### cortex-like tail | M1 joint, pair CDMD + C2 sub-02 | amplitude fixed
joint parameters: entry: k_io = 115.0 (-), rho = 1.7308 (1e6/uL), V = 0.5505 pL, v_i = 0.9528
joint amplitudes: fixed at 1
joint chi2 = 8.554 (CDMD part 4.098, C2 part 4.456); sum of separate fits = 3.054
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.022 | -0.384 |
| b2400 short | -0.127 | +0.931 |
| b3450 short | -0.583 | +1.057 |
| b4750 short | -1.040 | +1.008 |
| b6000 short | -1.258 | +1.037 |
| b2300 long | +0.789 | -0.454 |
| b4250 long | +0.626 | +0.113 |
| b6750 long | +0.153 | -0.049 |
| b9850 long | -0.195 | +0.102 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 25.485, a = 1.0000; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 16.695, a = 1.0000

#### cortex-like tail | M1 joint, pair CDMD + C2 sub-03 | amplitude fixed
joint parameters: entry: k_io = 125.0 (-), rho = 2.1547 (1e6/uL), V = 0.4350 pL, v_i = 0.9373
joint amplitudes: fixed at 1
joint chi2 = 7.952 (CDMD part 6.597, C2 part 1.355); sum of separate fits = 2.641
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | -0.126 | -0.895 |
| b2400 short | -0.170 | +0.196 |
| b3450 short | -0.603 | +0.331 |
| b4750 short | -1.119 | +0.289 |
| b6000 short | -1.414 | +0.327 |
| b2300 long | +1.225 | -0.049 |
| b4250 long | +1.072 | +0.357 |
| b6750 long | +0.530 | +0.227 |
| b9850 long | +0.077 | +0.185 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 26.447, a = 1.0000; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 9.962, a = 1.0000

### cortex-like tail | M1 separate fits | amplitude free
| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | a | k_io bound |
|---|---|---|---|---|---|---|---|---|
| CDMD | free | 1.011 | 100.0 | 1.1793 | 0.8153 | 0.9615 | 1.1017 | - |
| C2 sub-02 | free | 0.093 | 125.0 | 2.5398 | 0.3717 | 0.9441 | 0.8561 | - |
| C2 sub-03 | free | 0.046 | 110.0 | 2.2758 | 0.4021 | 0.9152 | 0.9152 | - |

#### cortex-like tail | M1 joint, pair CDMD + C2 sub-02 | amplitude free
joint parameters: entry: k_io = 130.0 (k_io at max (130)), rho = 2.0401 (1e6/uL), V = 0.4704 pL, v_i = 0.9597
joint amplitudes: CDMD 0.9366, C2 0.9408
joint chi2 = 7.402 (CDMD part 5.769, C2 part 1.633); sum of separate fits = 1.104
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.403 | -0.429 |
| b2400 short | -0.207 | +0.484 |
| b3450 short | -0.781 | +0.544 |
| b4750 short | -1.264 | +0.530 |
| b6000 short | -1.485 | +0.616 |
| b2300 long | +0.851 | -0.491 |
| b4250 long | +0.605 | +0.073 |
| b6750 long | +0.204 | -0.004 |
| b9850 long | -0.130 | +0.109 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 18.020, a = 1.1610; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 8.686, a = 0.8698

#### cortex-like tail | M1 joint, pair CDMD + C2 sub-03 | amplitude free
joint parameters: entry: k_io = 130.0 (k_io at max (130)), rho = 2.0401 (1e6/uL), V = 0.4704 pL, v_i = 0.9597
joint amplitudes: CDMD 0.9366, C2 0.9469
joint chi2 = 7.033 (CDMD part 5.769, C2 part 1.264); sum of separate fits = 1.056
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.403 | -0.284 |
| b2400 short | -0.207 | +0.443 |
| b3450 short | -0.781 | +0.503 |
| b4750 short | -1.264 | +0.460 |
| b6000 short | -1.485 | +0.500 |
| b2300 long | +0.851 | -0.493 |
| b4250 long | +0.605 | -0.152 |
| b6750 long | +0.204 | -0.071 |
| b9850 long | -0.130 | +0.039 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 17.085, a = 1.1688; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 9.426, a = 0.9240

### cortex-like tail | M2 separate fits | amplitude fixed
| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | f | a | k_io bound |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | fixed | 2.123 | 90.0 | 1.1793 | 0.8153 | 0.9615 | 0.000 | 1.0000 | - |
| C2 sub-02 | fixed | 0.736 | 110.0 | 2.0399 | 0.4349 | 0.8871 | 0.025 | 1.0000 | - |
| C2 sub-03 | fixed | 0.489 | 110.0 | 2.0399 | 0.4349 | 0.8871 | 0.025 | 1.0000 | - |

#### cortex-like tail | M2 joint, pair CDMD + C2 sub-02 | amplitude fixed
joint parameters: entry: k_io = 130.0 (k_io at max (130)), rho = 2.1547 (1e6/uL), V = 0.4350 pL, v_i = 0.9373, f = 0.025
joint amplitudes: fixed at 1
joint chi2 = 8.274 (CDMD part 6.923, C2 part 1.352); sum of separate fits = 2.859
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.154 | -1.051 |
| b2400 short | -0.038 | +0.145 |
| b3450 short | -0.605 | +0.192 |
| b4750 short | -1.218 | +0.111 |
| b6000 short | -1.559 | +0.157 |
| b2300 long | +1.325 | -0.049 |
| b4250 long | +0.866 | +0.386 |
| b6750 long | +0.198 | +0.024 |
| b9850 long | -0.264 | -0.014 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 25.485, a = 1.0000; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 11.071, a = 1.0000

#### cortex-like tail | M2 joint, pair CDMD + C2 sub-03 | amplitude fixed
joint parameters: entry: k_io = 130.0 (k_io at max (130)), rho = 2.1547 (1e6/uL), V = 0.4350 pL, v_i = 0.9373, f = 0.025
joint amplitudes: fixed at 1
joint chi2 = 7.613 (CDMD part 6.923, C2 part 0.690); sum of separate fits = 2.612
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.154 | -0.734 |
| b2400 short | -0.038 | +0.207 |
| b3450 short | -0.605 | +0.215 |
| b4750 short | -1.218 | +0.081 |
| b6000 short | -1.559 | +0.069 |
| b2300 long | +1.325 | +0.058 |
| b4250 long | +0.866 | +0.205 |
| b6750 long | +0.198 | -0.022 |
| b9850 long | -0.264 | -0.071 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 26.447, a = 1.0000; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 11.071, a = 1.0000

### cortex-like tail | M2 separate fits | amplitude free
| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | f | a | k_io bound |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | free | 1.011 | 100.0 | 1.1793 | 0.8153 | 0.9615 | 0.000 | 1.1017 | - |
| C2 sub-02 | free | 0.093 | 125.0 | 2.5398 | 0.3717 | 0.9441 | 0.000 | 0.8561 | - |
| C2 sub-03 | free | 0.046 | 110.0 | 2.2758 | 0.4021 | 0.9152 | 0.000 | 0.9152 | - |

#### cortex-like tail | M2 joint, pair CDMD + C2 sub-02 | amplitude free
joint parameters: entry: k_io = 130.0 (k_io at max (130)), rho = 2.0401 (1e6/uL), V = 0.4704 pL, v_i = 0.9597, f = 0.000
joint amplitudes: CDMD 0.9366, C2 0.9408
joint chi2 = 7.402 (CDMD part 5.769, C2 part 1.633); sum of separate fits = 1.104
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.403 | -0.429 |
| b2400 short | -0.207 | +0.484 |
| b3450 short | -0.781 | +0.544 |
| b4750 short | -1.264 | +0.530 |
| b6000 short | -1.485 | +0.616 |
| b2300 long | +0.851 | -0.491 |
| b4250 long | +0.605 | +0.073 |
| b6750 long | +0.204 | -0.004 |
| b9850 long | -0.130 | +0.109 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 18.020, a = 1.1610; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 8.686, a = 0.8698

#### cortex-like tail | M2 joint, pair CDMD + C2 sub-03 | amplitude free
joint parameters: entry: k_io = 130.0 (k_io at max (130)), rho = 2.0401 (1e6/uL), V = 0.4704 pL, v_i = 0.9597, f = 0.000
joint amplitudes: CDMD 0.9366, C2 0.9469
joint chi2 = 7.033 (CDMD part 5.769, C2 part 1.264); sum of separate fits = 1.056
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.403 | -0.284 |
| b2400 short | -0.207 | +0.443 |
| b3450 short | -0.781 | +0.503 |
| b4750 short | -1.264 | +0.460 |
| b6000 short | -1.485 | +0.500 |
| b2300 long | +0.851 | -0.493 |
| b4250 long | +0.605 | -0.152 |
| b6750 long | +0.204 | -0.071 |
| b9850 long | -0.130 | +0.039 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 17.085, a = 1.1688; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 9.426, a = 0.9240

### cortex-like tail | M3 separate fits | amplitude fixed
| dataset | amp | chi2 (sigma_m) | t_ex (ms) | f | D_i | D_e | a | at bound | D_e > D_i |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | fixed | 0.127 | 2.604 | 0.4927 | 3.4764 | 0.7759 | 1.0000 | none at bound | no |
| C2 sub-02 | fixed | 0.622 | 1.681 | 0.6711 | 3.5000 | 1.0707 | 1.0000 | D_i@hi | no |
| C2 sub-03 | fixed | 0.617 | 2.051 | 0.6314 | 3.5000 | 0.9928 | 1.0000 | D_i@hi | no |

#### cortex-like tail | M3 joint, pair CDMD + C2 sub-02 | amplitude fixed
joint parameters: t_ex = 1.590 ms, f = 0.6331, D_i = 3.1802, D_e = 1.0025, D_e > D_i: no
joint amplitudes: fixed at 1
joint chi2 = 5.171 (CDMD part 2.379, C2 part 2.793); sum of separate fits = 0.749
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +1.288 | -1.164 |
| b2400 short | +0.436 | -0.382 |
| b3450 short | -0.057 | -0.183 |
| b4750 short | -0.278 | +0.047 |
| b6000 short | -0.323 | +0.289 |
| b2300 long | +0.466 | -0.448 |
| b4250 long | -0.323 | -0.044 |
| b6750 long | -0.049 | +0.431 |
| b9850 long | +0.143 | +0.886 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 10.230, a = 1.0000; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 8.689, a = 1.0000

#### cortex-like tail | M3 joint, pair CDMD + C2 sub-03 | amplitude fixed
joint parameters: t_ex = 1.686 ms, f = 0.6198, D_i = 3.1448, D_e = 0.9844, D_e > D_i: no
joint amplitudes: fixed at 1
joint chi2 = 4.190 (CDMD part 1.859, C2 part 2.331); sum of separate fits = 0.744
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +1.127 | -1.018 |
| b2400 short | +0.396 | -0.372 |
| b3450 short | -0.036 | -0.150 |
| b4750 short | -0.240 | +0.046 |
| b6000 short | -0.288 | +0.228 |
| b2300 long | +0.438 | -0.378 |
| b4250 long | -0.268 | -0.178 |
| b6750 long | -0.003 | +0.426 |
| b9850 long | +0.167 | +0.851 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 8.098, a = 1.0000; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 6.892, a = 1.0000

### cortex-like tail | M3 separate fits | amplitude free
| dataset | amp | chi2 (sigma_m) | t_ex (ms) | f | D_i | D_e | a | at bound | D_e > D_i |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | free | 0.070 | 18.539 | 0.2473 | 3.0448 | 0.6816 | 0.8541 | none at bound | no |
| C2 sub-02 | free | 0.018 | 11.741 | 0.3853 | 2.9298 | 0.7171 | 0.8000 | a[C2 sub-02]@lo | no |
| C2 sub-03 | free | 0.038 | 11.586 | 0.3642 | 2.4624 | 0.7447 | 0.8000 | a[C2 sub-03]@lo | no |

#### cortex-like tail | M3 joint, pair CDMD + C2 sub-02 | amplitude free
joint parameters: t_ex = 11.914 ms, f = 0.3276, D_i = 2.1809, D_e = 0.7560, D_e > D_i: no
joint amplitudes: CDMD 0.8478, C2 0.8000
joint chi2 = 1.827 (CDMD part 1.049, C2 part 0.778); sum of separate fits = 0.088
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.323 | -0.460 |
| b2400 short | -0.165 | +0.079 |
| b3450 short | -0.271 | +0.317 |
| b4750 short | -0.492 | +0.343 |
| b6000 short | -0.737 | +0.279 |
| b2300 long | +0.186 | -0.010 |
| b4250 long | -0.001 | +0.322 |
| b6750 long | -0.032 | +0.253 |
| b9850 long | -0.152 | +0.310 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 4.485, a = 0.8094; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 3.555, a = 0.8498

#### cortex-like tail | M3 joint, pair CDMD + C2 sub-03 | amplitude free
joint parameters: t_ex = 12.192 ms, f = 0.3126, D_i = 2.0169, D_e = 0.7585, D_e > D_i: no
joint amplitudes: CDMD 0.8420, C2 0.8000
joint chi2 = 1.382 (CDMD part 0.830, C2 part 0.552); sum of separate fits = 0.108
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.280 | -0.353 |
| b2400 short | -0.158 | +0.048 |
| b3450 short | -0.222 | +0.326 |
| b4750 short | -0.428 | +0.336 |
| b6000 short | -0.675 | +0.222 |
| b2300 long | +0.149 | -0.032 |
| b4250 long | +0.047 | +0.148 |
| b6750 long | +0.020 | +0.239 |
| b9850 long | -0.118 | +0.277 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 3.521, a = 0.8148; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 2.414, a = 0.8439


################################ VOXEL SET: striatum-like tail ################################

### striatum-like tail | M1 separate fits | amplitude fixed
| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | a | k_io bound |
|---|---|---|---|---|---|---|---|---|
| CDMD | fixed | 1.026 | 45.0 | 1.1163 | 0.7537 | 0.8414 | 1.0000 | - |
| C2 sub-02 | fixed | 1.077 | 65.0 | 2.0398 | 0.3716 | 0.7581 | 1.0000 | - |
| C2 sub-03 | fixed | 0.770 | 70.0 | 2.0396 | 0.4021 | 0.8201 | 1.0000 | - |

#### striatum-like tail | M1 joint, pair CDMD + C2 sub-02 | amplitude fixed
joint parameters: entry: k_io = 60.0 (-), rho = 1.6379 (1e6/uL), V = 0.5089 pL, v_i = 0.8335
joint amplitudes: fixed at 1
joint chi2 = 19.579 (CDMD part 12.235, C2 part 7.344); sum of separate fits = 2.103
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | -0.586 | +0.076 |
| b2400 short | -1.097 | +0.467 |
| b3450 short | -1.358 | +0.661 |
| b4750 short | -1.265 | +1.104 |
| b6000 short | -0.994 | +1.546 |
| b2300 long | +0.875 | -1.274 |
| b4250 long | +1.248 | -1.045 |
| b6750 long | +1.386 | -0.366 |
| b9850 long | +1.418 | +0.474 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 49.342, a = 1.0000; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 35.724, a = 1.0000

#### striatum-like tail | M1 joint, pair CDMD + C2 sub-03 | amplitude fixed
joint parameters: entry: k_io = 60.0 (-), rho = 1.6379 (1e6/uL), V = 0.5089 pL, v_i = 0.8335
joint amplitudes: fixed at 1
joint chi2 = 19.506 (CDMD part 12.235, C2 part 7.271); sum of separate fits = 1.796
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | -0.586 | +0.579 |
| b2400 short | -1.097 | +0.714 |
| b3450 short | -1.358 | +0.730 |
| b4750 short | -1.265 | +1.025 |
| b6000 short | -0.994 | +1.433 |
| b2300 long | +0.875 | -1.103 |
| b4250 long | +1.248 | -1.104 |
| b6750 long | +1.386 | -0.485 |
| b9850 long | +1.418 | +0.342 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 52.210, a = 1.0000; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 23.803, a = 1.0000

### striatum-like tail | M1 separate fits | amplitude free
| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | a | k_io bound |
|---|---|---|---|---|---|---|---|---|
| CDMD | free | 0.598 | 40.0 | 1.0004 | 0.7538 | 0.7541 | 1.0974 | - |
| C2 sub-02 | free | 0.803 | 70.0 | 2.1547 | 0.3717 | 0.8008 | 0.9772 | - |
| C2 sub-03 | free | 0.672 | 70.0 | 2.0396 | 0.4021 | 0.8201 | 0.9933 | - |

#### striatum-like tail | M1 joint, pair CDMD + C2 sub-02 | amplitude free
joint parameters: entry: k_io = 80.0 (-), rho = 2.1547 (1e6/uL), V = 0.4350 pL, v_i = 0.9373
joint amplitudes: CDMD 0.8405, C2 0.8545
joint chi2 = 15.451 (CDMD part 9.626, C2 part 5.825); sum of separate fits = 1.400
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.697 | +0.667 |
| b2400 short | -0.557 | +0.295 |
| b3450 short | -0.950 | +0.259 |
| b4750 short | -0.954 | +0.601 |
| b6000 short | -0.819 | +1.017 |
| b2300 long | +0.063 | -1.570 |
| b4250 long | +0.821 | -0.928 |
| b6750 long | +1.558 | +0.001 |
| b9850 long | +1.800 | +0.711 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 40.769, a = 1.1661; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 28.568, a = 0.9996

#### striatum-like tail | M1 joint, pair CDMD + C2 sub-03 | amplitude free
joint parameters: entry: k_io = 80.0 (-), rho = 2.1547 (1e6/uL), V = 0.4350 pL, v_i = 0.9373
joint amplitudes: CDMD 0.8405, C2 0.8629
joint chi2 = 15.556 (CDMD part 9.626, C2 part 5.930); sum of separate fits = 1.269
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.697 | +0.875 |
| b2400 short | -0.557 | +0.352 |
| b3450 short | -0.950 | +0.201 |
| b4750 short | -0.954 | +0.437 |
| b6000 short | -0.819 | +0.842 |
| b2300 long | +0.063 | -1.610 |
| b4250 long | +0.821 | -1.087 |
| b6750 long | +1.558 | -0.173 |
| b9850 long | +1.800 | +0.545 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 40.744, a = 1.1780; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 23.766, a = 0.9960

### striatum-like tail | M2 separate fits | amplitude fixed
| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | f | a | k_io bound |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | fixed | 0.838 | 80.0 | 1.1793 | 0.8153 | 0.9615 | 0.100 | 1.0000 | - |
| C2 sub-02 | fixed | 0.171 | 120.0 | 2.1547 | 0.4350 | 0.9373 | 0.125 | 1.0000 | - |
| C2 sub-03 | fixed | 0.263 | 110.0 | 2.2758 | 0.4021 | 0.9152 | 0.100 | 1.0000 | - |

#### striatum-like tail | M2 joint, pair CDMD + C2 sub-02 | amplitude fixed
joint parameters: entry: k_io = 110.0 (-), rho = 1.7308 (1e6/uL), V = 0.5505 pL, v_i = 0.9528, f = 0.150
joint amplitudes: fixed at 1
joint chi2 = 6.320 (CDMD part 3.634, C2 part 2.686); sum of separate fits = 1.008
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | -0.004 | +0.040 |
| b2400 short | -0.308 | +0.345 |
| b3450 short | -0.727 | +0.145 |
| b4750 short | -1.033 | +0.080 |
| b6000 short | -1.152 | +0.168 |
| b2300 long | +0.415 | -0.966 |
| b4250 long | +0.448 | -0.968 |
| b6750 long | +0.368 | -0.738 |
| b9850 long | +0.328 | -0.307 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 24.719, a = 1.0000; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 7.606, a = 1.0000

#### striatum-like tail | M2 joint, pair CDMD + C2 sub-03 | amplitude fixed
joint parameters: entry: k_io = 130.0 (k_io at max (130)), rho = 2.0401 (1e6/uL), V = 0.4704 pL, v_i = 0.9597, f = 0.125
joint amplitudes: fixed at 1
joint chi2 = 6.096 (CDMD part 5.250, C2 part 0.846); sum of separate fits = 1.100
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | -0.216 | +0.090 |
| b2400 short | -0.295 | +0.330 |
| b3450 short | -0.570 | +0.098 |
| b4750 short | -0.816 | -0.016 |
| b6000 short | -0.928 | +0.099 |
| b2300 long | +0.724 | -0.595 |
| b4250 long | +1.046 | -0.512 |
| b6750 long | +0.964 | -0.305 |
| b9850 long | +0.847 | +0.006 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 27.403, a = 1.0000; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 10.648, a = 1.0000

### striatum-like tail | M2 separate fits | amplitude free
| dataset | amp | chi2 (sigma_m) | k_io | rho (1e6/uL) | V (pL) | v_i | f | a | k_io bound |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | free | 0.132 | 60.0 | 1.0003 | 0.8822 | 0.8825 | 0.100 | 1.0897 | - |
| C2 sub-02 | free | 0.142 | 105.0 | 2.0399 | 0.4349 | 0.8871 | 0.125 | 1.0240 | - |
| C2 sub-03 | free | 0.124 | 100.0 | 2.0399 | 0.4349 | 0.8871 | 0.100 | 1.0331 | - |

#### striatum-like tail | M2 joint, pair CDMD + C2 sub-02 | amplitude free
joint parameters: entry: k_io = 120.0 (-), rho = 1.7308 (1e6/uL), V = 0.5505 pL, v_i = 0.9528, f = 0.150
joint amplitudes: CDMD 1.0478, C2 1.0392
joint chi2 = 4.889 (CDMD part 3.630, C2 part 1.258); sum of separate fits = 0.274
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | -0.113 | +0.018 |
| b2400 short | -0.074 | +0.538 |
| b3450 short | -0.455 | +0.326 |
| b4750 short | -0.822 | +0.193 |
| b6000 short | -1.008 | +0.230 |
| b2300 long | +0.839 | -0.458 |
| b4250 long | +0.790 | -0.539 |
| b6750 long | +0.507 | -0.490 |
| b9850 long | +0.357 | -0.180 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 20.072, a = 1.1398; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 9.131, a = 1.0537

#### striatum-like tail | M2 joint, pair CDMD + C2 sub-03 | amplitude free
joint parameters: entry: k_io = 125.0 (-), rho = 1.7308 (1e6/uL), V = 0.5505 pL, v_i = 0.9528, f = 0.150
joint amplitudes: CDMD 1.0763, C2 1.0747
joint chi2 = 5.310 (CDMD part 3.985, C2 part 1.325); sum of separate fits = 0.256
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | -0.297 | +0.058 |
| b2400 short | -0.041 | +0.597 |
| b3450 short | -0.382 | +0.286 |
| b4750 short | -0.772 | +0.021 |
| b6000 short | -0.984 | +0.024 |
| b2300 long | +0.962 | -0.340 |
| b4250 long | +0.907 | -0.541 |
| b6750 long | +0.547 | -0.595 |
| b9850 long | +0.368 | -0.346 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 20.417, a = 1.1511; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 10.772, a = 1.0469

### striatum-like tail | M3 separate fits | amplitude fixed
| dataset | amp | chi2 (sigma_m) | t_ex (ms) | f | D_i | D_e | a | at bound | D_e > D_i |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | fixed | 0.128 | 70.114 | 0.3972 | 3.5000 | 0.7357 | 1.0000 | D_i@hi | no |
| C2 sub-02 | fixed | 0.240 | 24.494 | 0.4564 | 3.5000 | 0.7944 | 1.0000 | D_i@hi | no |
| C2 sub-03 | fixed | 0.171 | 23.760 | 0.4448 | 3.5000 | 0.7715 | 1.0000 | D_i@hi | no |

#### striatum-like tail | M3 joint, pair CDMD + C2 sub-02 | amplitude fixed
joint parameters: t_ex = 66.929 ms, f = 0.3993, D_i = 3.5000, D_e = 0.7615, D_e > D_i: no
joint amplitudes: fixed at 1
joint chi2 = 4.085 (CDMD part 1.555, C2 part 2.530); sum of separate fits = 0.368
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.527 | -1.135 |
| b2400 short | +0.601 | -0.228 |
| b3450 short | +0.534 | +0.100 |
| b4750 short | +0.221 | +0.126 |
| b6000 short | -0.153 | +0.016 |
| b2300 long | +0.659 | -0.639 |
| b4250 long | +0.335 | -0.532 |
| b6750 long | +0.111 | -0.543 |
| b9850 long | +0.029 | -0.420 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 6.745, a = 1.0000; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 10.917, a = 1.0000

#### striatum-like tail | M3 joint, pair CDMD + C2 sub-03 | amplitude fixed
joint parameters: t_ex = 65.587 ms, f = 0.3935, D_i = 3.5000, D_e = 0.7519, D_e > D_i: no
joint amplitudes: fixed at 1
joint chi2 = 3.111 (CDMD part 1.102, C2 part 2.009); sum of separate fits = 0.298
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.313 | -0.848 |
| b2400 short | +0.477 | -0.106 |
| b3450 short | +0.501 | +0.134 |
| b4750 short | +0.256 | +0.081 |
| b6000 short | -0.086 | -0.031 |
| b2300 long | +0.531 | -0.600 |
| b4250 long | +0.351 | -0.576 |
| b6750 long | +0.188 | -0.586 |
| b9850 long | +0.113 | -0.468 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 4.857, a = 1.0000; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 8.975, a = 1.0000

### striatum-like tail | M3 separate fits | amplitude free
| dataset | amp | chi2 (sigma_m) | t_ex (ms) | f | D_i | D_e | a | at bound | D_e > D_i |
|---|---|---|---|---|---|---|---|---|---|
| CDMD | free | 0.047 | 75.668 | 0.3945 | 3.5000 | 0.7013 | 0.9645 | D_i@hi | no |
| C2 sub-02 | free | 0.062 | 35.193 | 0.2509 | 0.7413 | 0.8147 | 0.8298 | none at bound | yes |
| C2 sub-03 | free | 0.088 | 25.070 | 0.4393 | 3.4174 | 0.7309 | 0.9570 | none at bound | no |

#### striatum-like tail | M3 joint, pair CDMD + C2 sub-02 | amplitude free
joint parameters: t_ex = 50.433 ms, f = 0.4164, D_i = 3.5000, D_e = 0.7087, D_e > D_i: no
joint amplitudes: CDMD 0.9733, C2 0.9225
joint chi2 = 0.595 (CDMD part 0.191, C2 part 0.404); sum of separate fits = 0.110
| shell | CDMD (data-model)/sigma_m | C2 sub-02 (data-model)/sigma_m |
|---|---|---|
| b1500 short | +0.017 | -0.011 |
| b2400 short | -0.089 | +0.113 |
| b3450 short | -0.016 | +0.221 |
| b4750 short | -0.091 | +0.269 |
| b6000 short | -0.299 | +0.222 |
| b2300 long | +0.103 | -0.180 |
| b4250 long | +0.062 | -0.349 |
| b6750 long | +0.162 | -0.245 |
| b9850 long | +0.211 | -0.079 |
OOS CDMD -> C2 sub-02 (C2 9 shells): chi2 = 0.779, a = 0.9179; OOS C2 sub-02 -> CDMD (CDMD 9 shells): chi2 = 2.181, a = 0.8811

#### striatum-like tail | M3 joint, pair CDMD + C2 sub-03 | amplitude free
joint parameters: t_ex = 52.668 ms, f = 0.4064, D_i = 3.5000, D_e = 0.7036, D_e > D_i: no
joint amplitudes: CDMD 0.9720, C2 0.9310
joint chi2 = 0.736 (CDMD part 0.194, C2 part 0.542); sum of separate fits = 0.135
| shell | CDMD (data-model)/sigma_m | C2 sub-03 (data-model)/sigma_m |
|---|---|---|
| b1500 short | -0.062 | +0.102 |
| b2400 short | -0.095 | +0.157 |
| b3450 short | +0.042 | +0.218 |
| b4750 short | +0.006 | +0.199 |
| b6000 short | -0.189 | +0.149 |
| b2300 long | +0.060 | -0.244 |
| b4250 long | +0.111 | -0.441 |
| b6750 long | +0.233 | -0.335 |
| b9850 long | +0.271 | -0.176 |
OOS CDMD -> C2 sub-03 (C2 9 shells): chi2 = 0.874, a = 0.9270; OOS C2 sub-03 -> CDMD (CDMD 9 shells): chi2 = 2.219, a = 1.0081


################################ SUMMARY TABLES ################################
chi2 in sigma_m units. Separate and joint: sum over both datasets (18 shells in joint). OOS: target dataset's 9 shells only.
n_par: separate (both datasets) / joint, amplitude fixed.

### all class voxels | CDMD + C2 sub-02
| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 1.23 | 16.45 | 50.36 | 24.00 | 0.55 | 10.07 | 40.27 | 17.77 |
| M2 | 8 / 4 | 0.57 | 8.70 | 50.36 | 13.68 | 0.28 | 7.28 | 40.27 | 9.29 |
| M3 | 8 / 4 | 1.17 | 3.26 | 5.61 | 4.28 | 0.10 | 2.18 | 5.90 | 3.48 |

### all class voxels | CDMD + C2 sub-03
| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 1.24 | 14.40 | 49.16 | 17.89 | 0.51 | 8.88 | 37.44 | 13.80 |
| M2 | 8 / 4 | 0.61 | 8.37 | 49.16 | 9.95 | 0.31 | 6.71 | 37.44 | 8.43 |
| M3 | 8 / 4 | 1.08 | 2.35 | 3.60 | 2.81 | 0.13 | 1.44 | 3.78 | 2.12 |

### cortex-like tail | CDMD + C2 sub-02
| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 3.05 | 8.55 | 25.49 | 16.69 | 1.10 | 7.40 | 18.02 | 8.69 |
| M2 | 8 / 4 | 2.86 | 8.27 | 25.49 | 11.07 | 1.10 | 7.40 | 18.02 | 8.69 |
| M3 | 8 / 4 | 0.75 | 5.17 | 10.23 | 8.69 | 0.09 | 1.83 | 4.48 | 3.56 |

### cortex-like tail | CDMD + C2 sub-03
| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 2.64 | 7.95 | 26.45 | 9.96 | 1.06 | 7.03 | 17.08 | 9.43 |
| M2 | 8 / 4 | 2.61 | 7.61 | 26.45 | 11.07 | 1.06 | 7.03 | 17.08 | 9.43 |
| M3 | 8 / 4 | 0.74 | 4.19 | 8.10 | 6.89 | 0.11 | 1.38 | 3.52 | 2.41 |

### striatum-like tail | CDMD + C2 sub-02
| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 2.10 | 19.58 | 49.34 | 35.72 | 1.40 | 15.45 | 40.77 | 28.57 |
| M2 | 8 / 4 | 1.01 | 6.32 | 24.72 | 7.61 | 0.27 | 4.89 | 20.07 | 9.13 |
| M3 | 8 / 4 | 0.37 | 4.09 | 6.75 | 10.92 | 0.11 | 0.60 | 0.78 | 2.18 |

### striatum-like tail | CDMD + C2 sub-03
| model | n_par sep / joint | chi2 separate (a=1) | chi2 joint (a=1) | chi2 OOS CDMD->C2 (a=1) | chi2 OOS C2->CDMD (a=1) | chi2 separate (a free) | chi2 joint (a free) | chi2 OOS CDMD->C2 (a free) | chi2 OOS C2->CDMD (a free) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 6 / 3 | 1.80 | 19.51 | 52.21 | 23.80 | 1.27 | 15.56 | 40.74 | 23.77 |
| M2 | 8 / 4 | 1.10 | 6.10 | 27.40 | 10.65 | 0.26 | 5.31 | 20.42 | 10.77 |
| M3 | 8 / 4 | 0.30 | 3.11 | 4.86 | 8.97 | 0.14 | 0.74 | 0.87 | 2.22 |

wrote C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\analysis\post_abstract_strategy\work\matched_models.csv (168 rows)

## Summary paragraph
On the matched all-voxel class medians, the one-entry cell library (M1) fits the two datasets jointly poorly with amplitude fixed (joint chi2 16.4 for sub-02 and 14.4 for sub-03, against 1.23 and 1.24 for separate fits). Adding a non-exchanging stick (M2) lowers the joint chi2 to 8.7 and 8.4, with f = 0.075-0.100 and k_io at or near the library ceiling. The SMEX model (M3) gives joint chi2 3.3 and 2.3 with amplitude fixed, but its fitted D_i sits at the 3.5 bound in those fits, and with free amplitudes the joint fit moves to D_i of about 0.87-0.99. Out-of-sample transfer for M1 and M2 is poor with amplitude fixed (chi2 about 50 for CDMD to C2), and better for M3 (chi2 3.6 and 5.6). On the all-voxel set, free amplitudes reduce every chi2 value, with fitted amplitudes between 0.82 and 1.08. The results describe these class-median fits only.
