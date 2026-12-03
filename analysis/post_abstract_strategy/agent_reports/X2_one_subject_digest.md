# X2 digest: CDMD sub-002, one-subject run (real-valued data, 600 grey-matter voxels)

Source: `analysis/post_abstract_strategy/work/one_subject/run_sub-002.log` (written by `analysis/post_abstract_strategy/probes/cdmd_one_subject.py`; run total 818 s). Supporting: `D_tiers_arms_sub-002.csv` (36,000 rows = 2 likelihoods x 10 arms x 3 tiers x 600 voxels) and `E_alpha_profile_sub-002.csv`.

**Verification.** All 240 Section D values in the log (2 likelihoods x 4 metrics x 10 arms x 3 tiers) equal the CSV per-voxel medians rounded to 3 dp: 0 mismatches. The log has 0 NaN lines; the CSVs have no NaN. Ratios below use the unrounded CSV medians, so the second decimal can differ from ratios computed from the printed 3-dp values.

**Terms.** `alpha` = diffusivity scale; `amp` = signal amplitude. In Section D, `_cv` = posterior coefficient of variation per voxel, then median over voxels. In Section E, `kio`, `rho`, `V`, `vi` are the library node at the best alpha (not posterior means). Arms list shell indices into the 9-shell list (A8) in the code.

---

## Part A. Sections A, B, C (CSF, thermal noise, discrepancy)

### A. CSF check (verbatim)
```
=== A. CSF (eroded lateral ventricles): ADC from low-b shells (expect ~3.0-3.2 um^2/ms at 37 C if b is right) ===
  Delta 19: median S [0.8917, 0.3444, 0.082] at b [50.0, 350.0, 800.0]; ADC(fit) 3.18; ADC(first-last) 3.18; -ln(S)/b per shell [2.29, 3.05, 3.13]  (n=186)
  Delta 49: median S [0.5545, 0.0503] at b [200.0, 950.0]; ADC(fit) 3.20; ADC(first-last) 3.20; -ln(S)/b per shell [2.95, 3.15]  (n=186)
```
ADC(fit) is 3.18 (Delta 19) and 3.20 (Delta 49), inside the 3.0-3.2 expectation stated in the log. The -ln(S)/b values at the lowest b are lower than at the next shell (Delta 19: 2.29 at b=50 vs 3.05 at b=350; Delta 49: 2.95 at b=200 vs 3.15 at b=950). Reported as observed; no cause assigned.

### B. Thermal noise per shell (verbatim)
```
=== B. thermal noise of the full shell average (GM voxels), per shell ===
   {'D19 b50': 0.0058, 'D19 b350': 0.0062, 'D19 b800': 0.0068, 'D19 b1500': 0.0062, 'D19 b2400': 0.0044, 'D19 b3450': 0.004, 'D19 b4750': 0.0039, 'D19 b6000': 0.0043, 'D49 b200': 0.006, 'D49 b950': 0.0061, 'D49 b2300': 0.0059, 'D49 b4250': 0.004, 'D49 b6750': 0.0042, 'D49 b9850': 0.0038, 'D49 b13500': 0.004, 'D49 b17800': 0.0035}
```

### C. Nine-shell fit and discrepancy (verbatim)
```
=== C. nine-shell fit: median chi2 at thermal noise, and replicable (model) residual per shell ===
   median chi2 30.8; by region: {np.str_('cortical_GM'): 20.0, np.str_('caudate'): 41.1, np.str_('putamen'): 43.7, np.str_('hippocampus'): 35.6, np.str_('cerebellar_cortex'): 19.8}
   shell             ['D19b1500', 'D19b2400', 'D19b3450', 'D19b4750', 'D19b6000', 'D49b2300', 'D49b4250', 'D49b6750', 'D49b9850']
   sigma_thermal     [0.0062, 0.0044, 0.004, 0.0039, 0.0043, 0.0059, 0.004, 0.0042, 0.0038]
   discrepancy SD    [0.0138, 0.0054, 0.0052, 0.0043, 0.0058, 0.0074, 0.0078, 0.0031, 0.0113]
   mean residual     [0.0087, -0.0004, -0.0041, -0.0019, 0.0025, 0.002, -0.0066, 0.0002, 0.0094]
```

Derived (from the log values above). sigma_eff is the sigma the thermal+disc likelihood uses, `np.sqrt(sig9**2 + np.abs(disc2))` in the code:

| shell | sigma_thermal (B, C) | discrepancy SD (C) | disc SD / sigma_thermal | mean residual (C) | sigma_eff = sqrt(th^2 + disc^2) | sigma_eff / 0.010934 |
|---|---:|---:|---:|---:|---:|---:|
| D19 b1500 | 0.0062 | 0.0138 | 2.23 | +0.0087 | 0.01513 | 1.38 |
| D19 b2400 | 0.0044 | 0.0054 | 1.23 | -0.0004 | 0.00697 | 0.64 |
| D19 b3450 | 0.0040 | 0.0052 | 1.30 | -0.0041 | 0.00656 | 0.60 |
| D19 b4750 | 0.0039 | 0.0043 | 1.10 | -0.0019 | 0.00581 | 0.53 |
| D19 b6000 | 0.0043 | 0.0058 | 1.35 | +0.0025 | 0.00722 | 0.66 |
| D49 b2300 | 0.0059 | 0.0074 | 1.25 | +0.0020 | 0.00946 | 0.87 |
| D49 b4250 | 0.0040 | 0.0078 | 1.95 | -0.0066 | 0.00877 | 0.80 |
| D49 b6750 | 0.0042 | 0.0031 | 0.74 | +0.0002 | 0.00522 | 0.48 |
| D49 b9850 | 0.0038 | 0.0113 | 2.97 | +0.0094 | 0.01192 | 1.09 |

Discrepancy SD / sigma_thermal ranges from 0.74 (D49 b6750) to 2.97 (D49 b9850). 7 of 9 shells have sigma_eff below sigma_m = 0.010934; the two above are D19 b1500 and D49 b9850.

---

## Part B. Section D: posterior width by arm, tier and likelihood (median over 600 GM voxels)

Tables are the log values (3 dp).

### Likelihood sigma_m

| arm | rho_cv T0 | rho_cv T1 | rho_cv T2 | V_cv T0 | V_cv T1 | V_cv T2 | kio_cv T0 | kio_cv T1 | kio_cv T2 | sd_lnrv T0 | sd_lnrv T1 | sd_lnrv T2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D19 x3 | 0.804 | 0.806 | 0.892 | 0.628 | 0.632 | 0.788 | 0.502 | 0.502 | 0.472 | 1.443 | 1.444 | 1.665 |
| D49 x3 | 0.961 | 0.963 | 1.164 | 1.104 | 1.112 | 1.235 | 0.437 | 0.441 | 0.440 | 2.217 | 2.233 | 2.418 |
| mixA x3 | 0.371 | 0.507 | 0.697 | 0.266 | 0.297 | 0.458 | 0.363 | 0.377 | 0.382 | 0.547 | 0.666 | 0.973 |
| mixB x3 | 0.372 | 0.415 | 0.626 | 0.236 | 0.241 | 0.391 | 0.365 | 0.369 | 0.373 | 0.539 | 0.578 | 0.844 |
| D19 x5 | 0.721 | 0.725 | 0.844 | 0.630 | 0.637 | 0.786 | 0.444 | 0.451 | 0.445 | 1.367 | 1.381 | 1.608 |
| D49 x4 | 0.845 | 0.849 | 1.023 | 1.048 | 1.057 | 1.171 | 0.309 | 0.308 | 0.313 | 1.903 | 1.909 | 2.115 |
| mix x4 | 0.194 | 0.245 | 0.344 | 0.222 | 0.236 | 0.339 | 0.300 | 0.309 | 0.300 | 0.385 | 0.432 | 0.609 |
| mix x5a | 0.193 | 0.242 | 0.338 | 0.190 | 0.192 | 0.334 | 0.256 | 0.290 | 0.295 | 0.363 | 0.396 | 0.597 |
| mix x5b | 0.171 | 0.221 | 0.284 | 0.151 | 0.166 | 0.313 | 0.268 | 0.279 | 0.268 | 0.302 | 0.362 | 0.566 |
| all 9 | 0.126 | 0.182 | 0.238 | 0.122 | 0.131 | 0.304 | 0.198 | 0.233 | 0.226 | 0.237 | 0.291 | 0.508 |

### Likelihood thermal+disc

| arm | rho_cv T0 | rho_cv T1 | rho_cv T2 | V_cv T0 | V_cv T1 | V_cv T2 | kio_cv T0 | kio_cv T1 | kio_cv T2 | sd_lnrv T0 | sd_lnrv T1 | sd_lnrv T2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D19 x3 | 0.698 | 0.698 | 0.825 | 0.571 | 0.577 | 0.731 | 0.488 | 0.487 | 0.456 | 1.313 | 1.311 | 1.571 |
| D49 x3 | 0.919 | 0.923 | 1.112 | 0.958 | 0.963 | 1.067 | 0.339 | 0.339 | 0.345 | 2.033 | 2.038 | 2.227 |
| mixA x3 | 0.211 | 0.321 | 0.474 | 0.185 | 0.211 | 0.366 | 0.303 | 0.333 | 0.330 | 0.354 | 0.465 | 0.744 |
| mixB x3 | 0.124 | 0.167 | 0.221 | 0.111 | 0.121 | 0.283 | 0.184 | 0.210 | 0.204 | 0.220 | 0.272 | 0.475 |
| D19 x5 | 0.631 | 0.633 | 0.776 | 0.561 | 0.563 | 0.723 | 0.405 | 0.410 | 0.406 | 1.195 | 1.208 | 1.485 |
| D49 x4 | 0.838 | 0.840 | 1.009 | 0.964 | 0.970 | 1.070 | 0.269 | 0.269 | 0.278 | 1.865 | 1.866 | 2.066 |
| mix x4 | 0.149 | 0.209 | 0.291 | 0.163 | 0.174 | 0.302 | 0.265 | 0.287 | 0.276 | 0.284 | 0.338 | 0.542 |
| mix x5a | 0.154 | 0.207 | 0.298 | 0.145 | 0.149 | 0.313 | 0.260 | 0.288 | 0.290 | 0.279 | 0.320 | 0.541 |
| mix x5b | 0.097 | 0.155 | 0.204 | 0.099 | 0.113 | 0.276 | 0.150 | 0.175 | 0.168 | 0.185 | 0.252 | 0.452 |
| all 9 | 0.081 | 0.135 | 0.182 | 0.081 | 0.089 | 0.279 | 0.131 | 0.153 | 0.150 | 0.151 | 0.205 | 0.431 |

### Ratios (computed from CSV medians)

| likelihood | metric | tier | (i) single-D 3sh / mixed 3sh | (ii) D19 x5 / mean(mix x5a, mix x5b) | (iii) D49 x4 / mix x4 | (iv) best single-D arm / all 9 | best single-D arm |
|---|---|---|---:|---:|---:|---:|---|
| sigma_m | rho_cv | T0 a=1,alpha=1 | 2.38 | 3.96 | 4.37 | 5.70 | D19 x5 |
| sigma_m | rho_cv | T1 amp free | 1.92 | 3.13 | 3.46 | 3.97 | D19 x5 |
| sigma_m | rho_cv | T2 amp+alpha free | 1.55 | 2.71 | 2.97 | 3.55 | D19 x5 |
| sigma_m | V_cv | T0 a=1,alpha=1 | 3.44 | 3.69 | 4.72 | 5.17 | D19 x5 |
| sigma_m | V_cv | T1 amp free | 3.24 | 3.56 | 4.48 | 4.88 | D19 x5 |
| sigma_m | V_cv | T2 amp+alpha free | 2.38 | 2.43 | 3.45 | 2.59 | D19 x5 |
| thermal+disc | rho_cv | T0 a=1,alpha=1 | 4.82 | 5.02 | 5.61 | 7.78 | D19 x5 |
| thermal+disc | rho_cv | T1 amp free | 3.32 | 3.49 | 4.02 | 4.70 | D19 x5 |
| thermal+disc | rho_cv | T2 amp+alpha free | 2.79 | 3.09 | 3.47 | 4.26 | D19 x5 |
| thermal+disc | V_cv | T0 a=1,alpha=1 | 5.17 | 4.60 | 5.93 | 6.92 | D19 x5 |
| thermal+disc | V_cv | T1 amp free | 4.63 | 4.30 | 5.57 | 6.34 | D19 x5 |
| thermal+disc | V_cv | T2 amp+alpha free | 2.77 | 2.45 | 3.54 | 2.59 | D19 x5 |

Definitions: (i) single-Delta 3-shell = mean(D19 x3, D49 x3) and mixed 3-shell = mean(mixA x3, mixB x3); (ii) D19 x5 / mean(mix x5a, mix x5b); (iii) D49 x4 / mix x4; (iv) min(D19 x5, D49 x4) / all 9. A ratio above 1 means the single-Delta arm is wider, so the two-Delta arm is narrower. Smallest ratio in the table: 1.55.

**Does the two-Delta advantage survive?** Ratio values are from the table above.

- **sigma_m, rho:** yes at 3 shells (2.38 / 1.92 / 1.55 for T0 / T1 / T2), at 4-5 shells ((ii) 3.96 / 3.13 / 2.71; (iii) 4.37 / 3.46 / 2.97) and at 9 shells ((iv) 5.70 / 3.98 / 3.55).
- **sigma_m, V:** yes at 3 shells (3.45 / 3.24 / 2.38), at 4-5 shells ((ii) 3.70 / 3.56 / 2.43; (iii) 4.72 / 4.48 / 3.45) and at 9 shells ((iv) 5.17 / 4.88 / 2.59).
- **thermal+disc, rho:** yes at 3 shells (4.82 / 3.32 / 2.79), at 4-5 shells ((ii) 5.02 / 3.49 / 3.09; (iii) 5.61 / 4.02 / 3.47) and at 9 shells ((iv) 7.78 / 4.70 / 4.26).
- **thermal+disc, V:** yes at 3 shells (5.17 / 4.63 / 2.77), at 4-5 shells ((ii) 4.60 / 4.30 / 2.45; (iii) 5.93 / 5.57 / 3.54) and at 9 shells ((iv) 6.92 / 6.34 / 2.59).

Every ratio is above 1.5 in both likelihoods and all tiers. T2 (amplitude and alpha free) reduces each ratio the most. Ratio (iv) compares the best single-Delta 4-5 shell arm with all nine shells, so it measures the gap to the full protocol rather than a matched shell count.

Other observations from the table (descriptive only):
- Under sigma_m, two extra D19 shells barely change V_cv (D19 x3 0.628 vs D19 x5 0.630, T0), while rho_cv falls from 0.804 to 0.721.
- Under thermal+disc, mixB x3 rho_cv (T0 0.124) is about 0.6x mixA x3 (0.211); under sigma_m both are about 0.37. The per-shell sigma_eff in Part A differs between the shell sets of the two arms.
- Thermal+disc is narrower than sigma_m in 119 of 120 arm x metric x tier cells, and wider in 1 (mix x5a kio_cv T0 a=1,alpha=1). This matches sigma_eff being below sigma_m on 7 of 9 shells.
- Freeing the amplitude (T1) widens mixed arms (mixA x3 rho_cv 0.371 to 0.507) much more than single-Delta arms (D19 x3 0.804 to 0.806).

---

## Part C. Nine-shell posterior means by tier and region (all 9 arm)

Copied from the log:
```
--- nine-shell posterior means by tier and region ---
                                                     kio    rho      V     vi  alpha  alpha_sd
like         tier              region                                                         
sigma_m      T0 a=1,alpha=1    caudate            62.914  1.274  0.697  0.890  1.000     0.000
                               cerebellar_cortex  33.993  1.331  0.570  0.762  1.000     0.000
                               cortical_GM        74.957  1.182  0.766  0.899  1.000     0.000
                               hippocampus        41.512  0.936  0.771  0.703  1.000     0.000
                               putamen            44.587  1.138  0.700  0.817  1.000     0.000
             T1 amp free       caudate            57.621  1.140  0.759  0.842  1.000     0.000
                               cerebellar_cortex  34.679  1.367  0.562  0.758  1.000     0.000
                               cortical_GM        68.911  1.055  0.838  0.857  1.000     0.000
                               hippocampus        41.508  0.923  0.782  0.674  1.000     0.000
                               putamen            43.667  1.102  0.719  0.788  1.000     0.000
             T2 amp+alpha free caudate            50.882  1.282  0.571  0.666  0.756     0.190
                               cerebellar_cortex  33.321  1.625  0.416  0.612  0.761     0.192
                               cortical_GM        66.072  1.241  0.610  0.700  0.752     0.179
                               hippocampus        40.251  1.016  0.628  0.571  0.823     0.173
                               putamen            39.733  1.239  0.554  0.634  0.767     0.193
thermal+disc T0 a=1,alpha=1    caudate            60.118  1.175  0.722  0.884  1.000     0.000
                               cerebellar_cortex  34.234  1.329  0.565  0.748  1.000     0.000
                               cortical_GM        70.041  1.098  0.809  0.894  1.000     0.000
                               hippocampus        38.093  0.901  0.769  0.668  1.000     0.000
                               putamen            41.389  1.094  0.716  0.798  1.000     0.000
             T1 amp free       caudate            53.533  1.077  0.780  0.842  1.000     0.000
                               cerebellar_cortex  35.020  1.383  0.555  0.763  1.000     0.000
                               cortical_GM        66.953  1.015  0.859  0.859  1.000     0.000
                               hippocampus        38.057  0.893  0.775  0.650  1.000     0.000
                               putamen            41.133  1.071  0.722  0.781  1.000     0.000
             T2 amp+alpha free caudate            48.877  1.195  0.586  0.659  0.759     0.187
                               cerebellar_cortex  33.168  1.648  0.401  0.596  0.740     0.184
                               cortical_GM        59.559  1.159  0.623  0.692  0.758     0.175
                               hippocampus        37.313  0.977  0.614  0.541  0.816     0.165
                               putamen            38.625  1.205  0.563  0.625  0.764     0.191
```

Changes from T0 to T1 to T2 (medians over voxels, from the CSV; the same values as the log table):

| likelihood | region | k_io (T0 -> T1 -> T2) | rho | V | v_i | alpha |
|---|---|---|---|---|---|---|
| sigma_m | cortical_GM | 74.957 -> 68.911 -> 66.072 | 1.182 -> 1.055 -> 1.241 | 0.766 -> 0.838 -> 0.610 | 0.899 -> 0.857 -> 0.700 | 1.000 -> 1.000 -> 0.752 |
| sigma_m | caudate | 62.914 -> 57.621 -> 50.882 | 1.274 -> 1.140 -> 1.282 | 0.697 -> 0.759 -> 0.571 | 0.890 -> 0.842 -> 0.666 | 1.000 -> 1.000 -> 0.756 |
| sigma_m | putamen | 44.587 -> 43.667 -> 39.733 | 1.138 -> 1.102 -> 1.239 | 0.700 -> 0.719 -> 0.554 | 0.817 -> 0.788 -> 0.634 | 1.000 -> 1.000 -> 0.767 |
| sigma_m | hippocampus | 41.512 -> 41.508 -> 40.251 | 0.936 -> 0.923 -> 1.016 | 0.771 -> 0.782 -> 0.628 | 0.703 -> 0.674 -> 0.571 | 1.000 -> 1.000 -> 0.823 |
| sigma_m | cerebellar_cortex | 33.993 -> 34.679 -> 33.321 | 1.331 -> 1.367 -> 1.625 | 0.570 -> 0.562 -> 0.416 | 0.762 -> 0.758 -> 0.612 | 1.000 -> 1.000 -> 0.761 |
| thermal+disc | cortical_GM | 70.041 -> 66.953 -> 59.559 | 1.098 -> 1.015 -> 1.159 | 0.809 -> 0.859 -> 0.623 | 0.894 -> 0.859 -> 0.692 | 1.000 -> 1.000 -> 0.758 |
| thermal+disc | caudate | 60.118 -> 53.533 -> 48.877 | 1.175 -> 1.077 -> 1.195 | 0.722 -> 0.780 -> 0.586 | 0.884 -> 0.842 -> 0.659 | 1.000 -> 1.000 -> 0.759 |
| thermal+disc | putamen | 41.389 -> 41.133 -> 38.625 | 1.094 -> 1.071 -> 1.205 | 0.716 -> 0.722 -> 0.563 | 0.798 -> 0.781 -> 0.625 | 1.000 -> 1.000 -> 0.764 |
| thermal+disc | hippocampus | 38.093 -> 38.057 -> 37.313 | 0.901 -> 0.893 -> 0.977 | 0.769 -> 0.775 -> 0.614 | 0.668 -> 0.650 -> 0.541 | 1.000 -> 1.000 -> 0.816 |
| thermal+disc | cerebellar_cortex | 34.234 -> 35.020 -> 33.168 | 1.329 -> 1.383 -> 1.648 | 0.565 -> 0.555 -> 0.401 | 0.748 -> 0.763 -> 0.596 | 1.000 -> 1.000 -> 0.740 |

Reading the changes (sigma_m; thermal+disc follows the same pattern):
- **T0 to T1 (amplitude freed):** k_io falls in cortex (75.0 to 68.9), caudate (62.9 to 57.6) and putamen (44.6 to 43.7); it is essentially unchanged in cerebellar cortex (34.0 to 34.7) and hippocampus (41.5 to 41.5). rho falls in cortex, caudate, hippocampus and putamen and rises in cerebellar cortex (1.33 to 1.37). V rises in cortex, caudate, hippocampus and putamen and falls in cerebellar cortex. v_i falls in cortex, caudate, hippocampus and putamen. alpha stays at 1.
- **T1 to T2 (alpha freed):** k_io, v_i and V fall in all five regions; rho rises in all five. alpha drops to 0.75-0.82 (alpha_sd 0.17-0.19).

---

## Part D. Section E: stratified alpha profile

### Best alpha (verbatim; top table a=1, bottom table a free)
```
--- best alpha, a=1 ---
region               cortical_GM  caudate  putamen  hippocampus  cerebellar_cortex  cerebral_WM  thalamus
subset                                                                                                   
nine (b>=1500)              0.55     0.50     0.50         0.65               0.60         0.55      0.60
nine + low b (12)           0.75     0.50     0.50         0.65               1.10         0.55      0.60
low/mid b<=3450 (7)         0.75     0.50     0.60         1.30               1.25         0.60      0.70
high b>=3450 (6)            1.20     1.15     1.10         1.15               0.50         0.75      1.10
Delta19 only (7)            1.25     0.95     0.65         1.05               1.15         0.55      1.05
Delta49 only (5)            1.15     0.55     0.50         0.70               1.00         0.70      0.65

--- best alpha, a free ---
region               cortical_GM  caudate  putamen  hippocampus  cerebellar_cortex  cerebral_WM  thalamus
subset                                                                                                   
nine (b>=1500)              1.15     0.55     0.55         0.65               0.45         0.50      0.55
nine + low b (12)           0.50     0.50     0.50         0.60               0.55         0.55      0.60
low/mid b<=3450 (7)         0.50     0.60     0.55         0.85               1.05         0.60      0.60
high b>=3450 (6)            1.20     1.05     1.15         1.20               0.50         0.50      1.05
Delta19 only (7)            1.05     1.05     1.00         1.10               0.90         1.30      1.05
Delta49 only (5)            1.20     0.60     0.60         0.70               0.50         0.80      0.70
```

### Alpha range within +1 chi2 (verbatim)
```
--- alpha range within +1 chi2 (sigma_m units), a=1 ---
region              cortical_GM    caudate   putamen hippocampus cerebellar_cortex cerebral_WM  thalamus
subset                                                                                                  
nine (b>=1500)          0.5-1.2   0.5-0.65   0.5-1.2    0.6-0.85           0.5-0.9   0.55-0.65   0.6-0.7
nine + low b (12)     0.55-0.95   0.5-0.55   0.5-0.6    0.65-1.0           0.8-1.2    0.55-0.6  0.6-0.65
low/mid b<=3450 (7)   0.55-1.15  0.45-1.05   0.5-1.1    0.65-1.3          0.85-1.3   0.55-0.85  0.6-1.25
high b>=3450 (6)       0.45-1.2    0.5-1.2  0.55-1.2    0.75-1.2          0.45-1.2     0.5-1.2   0.7-1.2
Delta19 only (7)        0.5-1.3   0.45-1.2   0.5-1.3    0.65-1.3          0.65-1.3    0.55-1.3   0.6-1.3
Delta49 only (5)        0.5-1.2    0.5-1.2   0.5-1.2    0.65-1.2          0.55-1.2    0.55-1.2   0.6-1.0

--- alpha range within +1 chi2 (sigma_m units), a free ---
region              cortical_GM    caudate    putamen hippocampus cerebellar_cortex cerebral_WM   thalamus
subset                                                                                                    
nine (b>=1500)          0.4-1.2   0.45-1.2  0.45-1.15     0.5-0.9           0.4-1.2     0.4-0.7  0.45-0.75
nine + low b (12)      0.5-1.05   0.5-0.95   0.5-0.65    0.6-0.75          0.45-1.0   0.55-0.65  0.55-0.65
low/mid b<=3450 (7)    0.5-1.15  0.45-1.25   0.45-1.3    0.55-1.3           0.5-1.3   0.55-1.25   0.55-1.3
high b>=3450 (6)        0.4-1.2   0.45-1.2   0.45-1.2     0.6-1.2           0.4-1.2     0.4-1.2   0.55-1.2
Delta19 only (7)       0.45-1.3   0.45-1.3   0.45-1.3    0.55-1.3          0.45-1.3    0.55-1.3   0.55-1.3
Delta49 only (5)       0.45-1.2    0.5-1.2    0.5-1.2    0.55-1.2           0.4-1.2    0.45-1.2   0.55-1.2
```

### Per-region reading

- **Low/mid b (<=3450) vs high b (>=3450):** best alpha differs in all seven regions, in both amplitude modes. a=1: cortical 0.75 vs 1.20, caudate 0.50 vs 1.15, putamen 0.60 vs 1.10, hippocampus 1.30 vs 1.15, cerebellar 1.25 vs 0.50, WM 0.60 vs 0.75, thalamus 0.70 vs 1.10. a free: cortical 0.50 vs 1.20, caudate 0.60 vs 1.05, putamen 0.55 vs 1.15, hippocampus 0.85 vs 1.20, cerebellar 1.05 vs 0.50, WM 0.60 vs 0.50, thalamus 0.60 vs 1.05. Cerebellar cortex reverses between the two subsets.
- **Delta19 only vs Delta49 only:** a=1: caudate 0.95 vs 0.55, putamen 0.65 vs 0.50, hippocampus 1.05 vs 0.70, cerebellar 1.15 vs 1.00, WM 0.55 vs 0.70, thalamus 1.05 vs 0.65; cortical 1.25 vs 1.15 (both high). a free: Delta19 is higher in six of seven regions (caudate 1.05 vs 0.60, putamen 1.00 vs 0.60, hippocampus 1.10 vs 0.70, cerebellar 0.90 vs 0.50, WM 1.30 vs 0.80, thalamus 1.05 vs 0.70); cortical is the exception (1.05 vs 1.20).
- **White matter (control):** best alpha = 0.55 (nine shells, a=1), 0.55 (12 shells, a=1), 0.60 (low/mid), 0.75 (high), 0.55 (Delta19), 0.70 (Delta49). With a free: 0.50, 0.55, 0.60, 0.50, 1.30 (Delta19, at grid edge), 0.80. In the nine-shell set the WM value equals the cortical value (0.55, a=1), so WM does not stand apart from GM there.

### Detail, 12 shells (verbatim)
```
--- detail: nine + low b (12 shells) ---
           subset   mode            region  alpha_best  alpha_lo  alpha_hi  chi2_best  chi2_alpha1   amp  kio   rho     V    vi  kio_a1  V_a1  vi_a1
nine + low b (12)    a=1       cortical_GM        0.75      0.55      0.95      0.779        2.290 1.000 50.0 1.108 0.620 0.687    50.0 0.815  0.816
nine + low b (12)    a=1           caudate        0.50      0.50      0.55      2.874        8.184 1.000 40.0 1.311 0.338 0.443    70.0 0.697  0.917
nine + low b (12)    a=1           putamen        0.50      0.50      0.60      2.977        5.951 1.000 35.0 1.386 0.312 0.433    45.0 0.754  0.841
nine + low b (12)    a=1       hippocampus        0.65      0.65      1.00      3.801        4.509 1.000 30.0 0.886 0.462 0.409    40.0 0.816  0.692
nine + low b (12)    a=1 cerebellar_cortex        1.10      0.80      1.20      2.677        2.729 1.000 30.0 1.140 0.635 0.724    30.0 0.595  0.702
nine + low b (12)    a=1       cerebral_WM        0.55      0.55      0.60      0.876        9.919 1.000 19.0 1.670 0.243 0.406    26.0 0.550  0.686
nine + low b (12)    a=1          thalamus        0.60      0.60      0.65      3.489       10.630 1.000 24.0 1.243 0.324 0.403    28.0 0.697  0.660
nine + low b (12) a free       cortical_GM        0.50      0.50      1.05      0.686        1.917 0.984 40.0 1.114 0.365 0.406    60.0 0.754  0.841
nine + low b (12) a free           caudate        0.50      0.50      0.95      2.032        3.990 1.028 40.0 1.313 0.312 0.409    45.0 0.815  0.816
nine + low b (12) a free           putamen        0.50      0.50      0.65      2.510        3.977 1.007 30.0 1.242 0.337 0.419    40.0 0.754  0.797
nine + low b (12) a free       hippocampus        0.60      0.60      0.75      3.010        4.466 0.973 35.0 0.999 0.410 0.409    40.0 0.816  0.692
nine + low b (12) a free cerebellar_cortex        0.55      0.45      1.00      0.736        1.697 0.937 30.0 1.864 0.263 0.489    35.0 0.551  0.765
nine + low b (12) a free       cerebral_WM        0.55      0.55      0.65      0.526        6.011 0.995 19.0 1.670 0.243 0.406    23.0 0.550  0.614
nine + low b (12) a free          thalamus        0.60      0.55      0.65      3.243        7.980 1.005 24.0 1.243 0.324 0.403    30.0 0.644  0.644
```

### Detail, nine shells (verbatim)
```
--- detail: nine (b>=1500) ---
        subset   mode            region  alpha_best  alpha_lo  alpha_hi  chi2_best  chi2_alpha1   amp  kio   rho     V    vi  kio_a1  V_a1  vi_a1
nine (b>=1500)    a=1       cortical_GM        0.55      0.50      1.20      0.540        1.320 1.000 45.0 1.137 0.422 0.479    50.0 0.882  0.835
nine (b>=1500)    a=1           caudate        0.50      0.50      0.65      1.964        2.964 1.000 40.0 1.311 0.338 0.443    50.0 0.754  0.841
nine (b>=1500)    a=1           putamen        0.50      0.50      1.20      2.214        3.517 1.000 30.0 1.242 0.337 0.419    40.0 0.697  0.778
nine (b>=1500)    a=1       hippocampus        0.65      0.60      0.85      2.322        4.123 1.000 35.0 0.988 0.428 0.422    40.0 0.816  0.692
nine (b>=1500)    a=1 cerebellar_cortex        0.60      0.50      0.90      0.427        1.675 1.000 29.0 1.636 0.299 0.489    30.0 0.595  0.702
nine (b>=1500)    a=1       cerebral_WM        0.55      0.55      0.65      0.619        3.473 1.000 19.0 1.670 0.243 0.406    21.0 0.509  0.600
nine (b>=1500)    a=1          thalamus        0.60      0.60      0.70      2.601        5.631 1.000 24.0 1.243 0.324 0.403    27.0 0.595  0.595
nine (b>=1500) a free       cortical_GM        1.15      0.40      1.20      0.376        0.412 1.136 55.0 0.857 1.006 0.862    50.0 0.882  0.791
nine (b>=1500) a free           caudate        0.55      0.45      1.20      1.568        1.805 1.104 40.0 1.137 0.390 0.443    45.0 0.815  0.772
nine (b>=1500) a free           putamen        0.55      0.45      1.15      2.049        3.099 1.093 30.0 1.138 0.360 0.409    35.0 0.754  0.676
nine (b>=1500) a free       hippocampus        0.65      0.50      0.90      2.267        3.544 1.006 35.0 0.988 0.428 0.422    35.0 0.754  0.513
nine (b>=1500) a free cerebellar_cortex        0.45      0.40      1.20      0.094        1.019 0.901 28.0 2.136 0.194 0.415    35.0 0.550  0.808
nine (b>=1500) a free       cerebral_WM        0.50      0.40      0.70      0.281        3.138 0.924 19.0 1.927 0.210 0.406    22.0 0.509  0.634
nine (b>=1500) a free          thalamus        0.55      0.45      0.75      2.492        5.039 0.930 24.0 1.417 0.284 0.403    27.0 0.595  0.533
```

---

## Part E. Section F: model-free statistics (verbatim)

```
=== F. model-free statistics (region-mean signals) ===
           region  eq_b4250  matched_q_1500_4250  matched_q_3450_9850  Dlow_D19_350to800  Dlow_D19_0to800  Dlow_D49_0to950
      cortical_GM     0.862                0.242                0.271              0.821            0.863            0.838
          caudate     0.852                0.257                0.341              0.776            0.783            0.770
          putamen     0.890                0.299                0.399              0.741            0.769            0.741
      hippocampus     0.836                0.268                0.423              0.897            0.984            0.933
cerebellar_cortex     0.900                0.373                0.367              0.701            0.809            0.773
      cerebral_WM     0.979                0.447                0.512              0.739            0.784            0.744
         thalamus     0.908                0.353                0.493              0.817            0.874            0.820
   library prediction at the cortical nine-shell geometry (nearest node), k_io = 0 / 30 / 60 / 90:
     k_io 0: S49(4250)/S19(1500) = 0.963; S49(9850)/S19(3450) = 0.956
     k_io 30: S49(4250)/S19(1500) = 0.423; S49(9850)/S19(3450) = 0.371
     k_io 60: S49(4250)/S19(1500) = 0.240; S49(9850)/S19(3450) = 0.194
     k_io 90: S49(4250)/S19(1500) = 0.151; S49(9850)/S19(3450) = 0.130
```

Library prediction at the cortical nine-shell geometry (log values):
- S49(4250)/S19(1500) at k_io 0 / 30 / 60 / 90: 0.963 / 0.423 / 0.240 / 0.151
- S49(9850)/S19(3450) at k_io 0 / 30 / 60 / 90: 0.956 / 0.371 / 0.194 / 0.130

Data for cortical GM: matched_q_1500_4250 = 0.242, close to the library value at k_io ~60 (0.240). matched_q_3450_9850 = 0.271, between the k_io 30 and 60 values (roughly k_io 45-50 by linear interpolation; my interpolation, not in the log).

---

## Part F. Anomalies and checks

**NaN and missing values.** None in the log or in either CSV.

**Boundary values.**
- k_io at 0 or 130: none. Section D posterior means span 33.2-75.0; Section E node values span 19-70.
- Amplitude at 0.8 or 1.25: none. Section E amplitudes span 0.901-1.136.
- T2 alpha grid (0.5-1.1): posterior means are 0.740-0.823, not at a bound. alpha_sd is 0.165-0.193, close to the SD of a flat prior on the seven grid points (0.20). So T2 alpha is close to prior-like. This assumes a flat prior; I did not read `pas.posterior_moments` to confirm it.
- Section E grid edge 1.30 as best alpha: low/mid (7 shells), hippocampus, a=1.
- Section E +1 chi2 upper limit at 1.30: Delta19 only with a=1 in six of seven regions (not caudate, which reaches 1.20); Delta19 only with a free in all seven regions; low/mid with a free in putamen (1.30), hippocampus (1.30), cerebellar (1.30) and thalamus (1.30).
- Section E +1 chi2 lower limit at 0.40 (grid edge): nine shells with a free, cortical (0.40-1.20), cerebellar (0.40-1.20), WM (0.40-0.70); high b with a free, cortical, cerebellar and WM (0.40-1.20).
- Alpha 1.20 as a computational cap (not stated in the log): the code sets chi2 to NaN when max(b) x alpha > 12000 s/mm^2 (`if max(b for _, b in sh) * al > 12000`). For subsets containing b=9850, alpha 1.25 and 1.30 are never computed, so 1.20 is the last value. This affects "best alpha 1.20" in cortical high-b (a=1 and a free) and the upper limit 1.20 in the nine-shell and Delta49-only subsets.
- Flat profile: nine-shell cortical with a free has best alpha 1.15 (chi2 0.376), +1 chi2 range 0.40-1.20, and chi2 at alpha=1 of 0.412 (difference 0.036). This best alpha is not identified. Nine-shell cerebellar with a free has alpha=1 inside its +1 chi2 range (chi2 1.019 vs best 0.094).

**Cross-table consistency.**
- Section E best-alpha tables agree with the detail tables for every subset and mode I checked.
- Section E vs Section D use different estimators (node fit to region-mean signals vs voxel posterior means). Nine-shell cortical (b>=1500, a=1) gives V 0.422, v_i 0.479, k_io 45, whereas Section D T0 gives V 0.766, v_i 0.899, k_io 74.96. The log does not reconcile these.
- Section F: the data equal-b ratio for cortical GM (eq_b4250 = 0.862) is not the same quantity as the library k_io=0 ratio (0.963), which uses different shells.

**Claims in the project summary (BRIEF2) that this log does not reproduce.**
- "The data show 0.90" at b=4250 (Delta49/Delta19): this log gives 0.862 for cortical GM. The value 0.900 is cerebellar cortex.
- "The library predicts S(Delta49)/S(Delta19) = 2.0 at b=4250 at k_io = 0": no 2.0 appears in this log. The closest value is 0.963 for a different shell pair.
- "Chi2 18-37 on 9 shells": this log gives region medians from 19.8 (cerebellar) to 43.7 (putamen), with overall median 30.8. Cortical GM median is 20.0. The log does not print a free-amplitude chi2, so the 23.6 to 13.8 cortical claim is not checked here.

**Other observations.**
- Section A: lowest-b -ln(S)/b is below the next shell (see Part A).
- Thermal+disc is narrower than sigma_m in most cells, because sigma_eff is below sigma_m on 7 of 9 shells (see Part C table).
- mixA x3 and mixB x3 agree under sigma_m but differ under thermal+disc (rho_cv T0 0.211 vs 0.124). Their shell sets differ, and so do their sigma_eff values.
