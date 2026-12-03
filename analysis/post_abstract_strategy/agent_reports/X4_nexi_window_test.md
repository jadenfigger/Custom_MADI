# X4: NEXI / SMEX stability across diffusion-time windows (class-median signals)

Script: analysis/post_abstract_strategy/probes/nexi_window_test.py
Log: analysis/post_abstract_strategy/work/nexi_window_test.log
All fits: analysis/post_abstract_strategy/work/nexi_window_test.csv (248 rows)

## Method and deviations

- Forward model imported from analysis/cdmd_cohort/nexi_comparison/nexi_model.py (smex_signal, numba; not modified).
  Two models run for every fit:
  - smex: finite-pulse PGSE, each protocol's delta and Delta (primary).
  - narrow: narrow-pulse NEXI, t = Delta - delta/3. Implemented with smex_signal by letting the pulse go to 1e-3 ms
    (the repository has nexi_narrow_signal too; it was used only as a cross-check).
- Bounds as in regional_fits.py: t_ex 1-150 ms, Di and De 0.1-3.5 um^2/ms, f 0.1-0.9. Amplitude 0.8-1.25 when free.
  De <= Di is reported (column "De>Di") but not enforced, as in regional_fits.py.
- Fitting: bounded least squares on log t_ex, f, Di, De (+ amplitudes), 30 starts per full fit, 24 per profile point.
  Residuals in sigma_m = 0.010934 units; chi2 = sum(residual^2)/sigma_m^2.
- Units: b in ms/um^2 (s/mm^2 divided by 1000). Efflux rate = 1000*(1-f)/t_ex in s^-1.
- Datasets: CDMD (delta 8, Delta 19/49 ms), C2 sub-02 and sub-03 (delta 6, Delta 13/30 ms). Nine shells each.
- Deviation from the brief: none in the model or bounds. The 30 starts exceed the required 24.

## Checks (verbatim in the log, section 0)

- f = 0 gives exp(-b De): max abs error 1.7e-16 (smex), 1.1e-16 (narrow).
- f = 1, t_ex = 1e6 ms gives sqrt(pi/(4 b Di)) erf(sqrt(b Di)): max abs error 3.3e-16 (both).
- smex vs the repository's scipy ODE reference (nexi_model.smex_reference): max abs diff 4.8e-8.
- narrow vs nexi_model.nexi_narrow_signal (closed form): max abs diff 4.4e-12.

## Headline numbers

- Separate fits, smex, amplitude fixed: CDMD t_ex 68.8 ms, f 0.370, chi2 0.33; C2 sub-02 t_ex 17.8 ms, f 0.447, chi2 0.52; C2 sub-03 t_ex 17.0 ms, f 0.433, chi2 0.42. Di sits at its 3.5 bound in every fixed-amplitude fit except the two CDMD striatum-like fits (2.80 and 3.14).
- Window ratio C2/CDMD of t_ex (smex, amplitude fixed, main): 0.259 (sub-02), 0.247 (sub-03). Reference predictions are 0.64 (tracking) and 1 (tissue property). The efflux ratio is 3.39 and 3.65.
- Amplitude free moves C2 fits to a different minimum (sub-02: t_ex 26.7 ms, f 0.240, Di 0.718, De 0.809, De > Di, a 0.801, chi2 0.06). The t_ex ratio becomes 0.375 and 0.350 (smex).
- Joint, one (t_ex, f, Di, De), amplitude fixed: with sub-02 t_ex 48.6 ms, chi2 2.70 vs 0.85 for the sum of separate fits; with sub-03 t_ex 50.3 ms, chi2 2.94 vs 0.75.
- Joint, one amplitude per dataset: with sub-02 t_ex 45.2 ms, chi2 1.45 vs 0.36; with sub-03 t_ex 47.8 ms, chi2 1.83 vs 0.38.
- Out-of-sample, smex, a = 1: CDMD -> C2 sub-02 chi2 3.00; CDMD -> C2 sub-03 chi2 3.41; C2 sub-02 -> CDMD chi2 6.73; C2 sub-03 -> CDMD chi2 7.72; C2 sub-02 <-> sub-03 chi2 0.72 and 0.82.
- Profile, smex, amplitude fixed: CDMD chi2 is within 1 of its minimum (0.35 at 60-80 ms) from about 30 to 150 ms. C2 sub-02 minimum is 0.54 at 20 ms, within 1 over about 7-30 ms.

## Interpretation (one paragraph)

The stick-plus-exchange model fits each dataset well on its own, but its exchange time is not the same across the two diffusion-time windows. C2 gives about 17-19 ms and CDMD about 69-71 ms, a ratio of 0.25-0.27 at fixed amplitude and 0.27-0.38 with free amplitude. That is neither the 0.64 "tracking" value nor the 1 "tissue property" value. One shared parameter set fits both only at chi2 2.7-2.9, against 0.8 for separate fits, with t_ex near 49 ms. The CDMD-fitted set predicts C2 with chi2 3.0-3.4, but the reverse prediction is worse (6.7-7.7). The CDMD t_ex is weakly identified across 30-150 ms, and Di sits at its upper bound in almost all fits. Free amplitude also lets C2 fits jump to a Di < De branch with f near 0.2. The t_ex disagreement therefore cannot be read as a clean tissue property or a clean window effect from these data alone.

## Comparison with the permeable-cell library (values quoted in the brief, not re-run here)

Library: separate chi2 1.7 (CDMD), 0.8-0.9 (C2); joint 19-20 (amplitude fixed) or 14 (free); CDMD -> C2 out-of-sample 47. Here (smex, amplitude fixed): separate 0.33 (CDMD), 0.52 and 0.42 (C2); joint 2.70 and 2.94; CDMD -> C2 3.00 and 3.41. These are chi2 on the same sigma_m scale, but the models, fitting routines and residual definitions differ, so the comparison is indicative only.

## Verbatim output

The text below is the full stdout of the script (nexi_window_test.log), copied unchanged.

X4 NEXI / SMEX window-stability test. Signals: window_test_signals.csv | sigma_m = 0.010934
Models: smex = finite-pulse SMEX (delta, Delta per protocol); narrow = narrow-pulse NEXI (t = Delta - delta/3)
Efflux (s^-1) = 1000*(1-f)/t_ex with t_ex in ms. Starts: 30 (full fits), 24 (profile).

## 0. Forward-model checks (repository smex_signal; b in ms/um^2)
[smex] f=0 signal: [0.606531 0.367879 0.135335 0.018316] | exp(-b De): [0.606531 0.367879 0.135335 0.018316]
[smex] f=1 signal: [0.746824 0.598144 0.441041 0.313309] | closed form: [0.746824 0.598144 0.441041 0.313309]
[narrow] f=0 signal: [0.606531 0.367879 0.135335 0.018316] | exp(-b De): [0.606531 0.367879 0.135335 0.018316]
[narrow] f=1 signal: [0.746824 0.598144 0.441041 0.313309] | closed form: [0.746824 0.598144 0.441041 0.313309]
| model | limit 1 | max abs err | limit 2 | max abs err |
|---|---|---|---|---|
| smex | f=0 vs exp(-b De), De=1 | 1.67e-16 | f=1, t_ex=1e6 ms vs sqrt(pi/(4bDi)) erf(sqrt(bDi)), Di=2 | 3.33e-16 |
| narrow | f=0 vs exp(-b De), De=1 | 1.11e-16 | f=1, t_ex=1e6 ms vs sqrt(pi/(4bDi)) erf(sqrt(bDi)), Di=2 | 3.33e-16 |
[smex] vs nexi_model.smex_reference (scipy ODE, tex 40, Di 2.5, De 1, f 0.5): max abs diff 4.77e-08
[narrow] vs nexi_model.nexi_narrow_signal (closed form, t = Delta - delta/3): max abs diff 4.41e-12

## 1. Separate fits per dataset (nine shells each)
### model=smex, amplitude=fixed
| dataset | t_ex (ms) | f | D_i | D_e | a | (1-f)/t_ex (s^-1) | RMS | chi2 (sigma_m) | at bound | De>Di |
|---|---|---|---|---|---|---|---|---|---|---|
| CDMD real | 70.59 | 0.347 | 3.500 | 0.804 | 1.0000 | 9.24 | 0.00264 | 0.52 | Di@hi | no |
| CDMD mag 2nd-moment | 68.83 | 0.370 | 3.500 | 0.803 | 1.0000 | 9.15 | 0.00208 | 0.33 | Di@hi | no |
| C2 sub-02 mag 2nd-moment | 17.84 | 0.447 | 3.500 | 0.828 | 1.0000 | 30.98 | 0.00263 | 0.52 | Di@hi | no |
| C2 sub-03 mag 2nd-moment | 16.97 | 0.433 | 3.500 | 0.809 | 1.0000 | 33.39 | 0.00237 | 0.42 | Di@hi | no |
| CDMD mag 2nd-moment [cortex-like tail] | 42.84 | 0.318 | 3.500 | 0.842 | 1.0000 | 15.91 | 0.00221 | 0.37 | Di@hi | no |
| CDMD mag 2nd-moment [striatum-like tail] | 84.11 | 0.381 | 2.795 | 0.823 | 1.0000 | 7.36 | 0.00284 | 0.61 | - | no |
| CDMD real [cortex-like tail] | 53.50 | 0.312 | 3.500 | 0.845 | 1.0000 | 12.85 | 0.00285 | 0.61 | Di@hi | no |
| CDMD real [striatum-like tail] | 86.72 | 0.359 | 3.135 | 0.788 | 1.0000 | 7.39 | 0.00248 | 0.46 | - | no |
| C2 sub-02 mag 2nd-moment [cortex-like tail] | 1.68 | 0.671 | 3.500 | 1.071 | 1.0000 | 195.68 | 0.00287 | 0.62 | Di@hi | no |
| C2 sub-02 mag 2nd-moment [striatum-like tail] | 24.49 | 0.456 | 3.500 | 0.794 | 1.0000 | 22.19 | 0.00179 | 0.24 | Di@hi | no |
| C2 sub-03 mag 2nd-moment [cortex-like tail] | 2.05 | 0.631 | 3.500 | 0.993 | 1.0000 | 179.71 | 0.00286 | 0.62 | Di@hi | no |
| C2 sub-03 mag 2nd-moment [striatum-like tail] | 23.76 | 0.445 | 3.500 | 0.772 | 1.0000 | 23.37 | 0.00151 | 0.17 | Di@hi | no |

### model=smex, amplitude=free
| dataset | t_ex (ms) | f | D_i | D_e | a | (1-f)/t_ex (s^-1) | RMS | chi2 (sigma_m) | at bound | De>Di |
|---|---|---|---|---|---|---|---|---|---|---|
| CDMD real | 71.35 | 0.347 | 3.500 | 0.797 | 0.9925 | 9.15 | 0.00263 | 0.52 | Di@hi | no |
| CDMD mag 2nd-moment | 71.25 | 0.370 | 3.500 | 0.780 | 0.9756 | 8.84 | 0.00198 | 0.30 | Di@hi | no |
| C2 sub-02 mag 2nd-moment | 26.70 | 0.240 | 0.718 | 0.809 | 0.8014 | 28.46 | 0.00088 | 0.06 | - | yes |
| C2 sub-03 mag 2nd-moment | 24.94 | 0.231 | 0.719 | 0.806 | 0.8169 | 30.83 | 0.00106 | 0.08 | - | yes |
| CDMD mag 2nd-moment [cortex-like tail] | 44.91 | 0.315 | 3.500 | 0.777 | 0.9300 | 15.25 | 0.00133 | 0.13 | Di@hi | no |
| CDMD mag 2nd-moment [striatum-like tail] | 102.15 | 0.226 | 0.816 | 0.872 | 0.9307 | 7.58 | 0.00278 | 0.58 | - | yes |
| CDMD real [cortex-like tail] | 56.65 | 0.311 | 3.500 | 0.793 | 0.9431 | 12.17 | 0.00247 | 0.46 | Di@hi | no |
| CDMD real [striatum-like tail] | 85.48 | 0.371 | 3.500 | 0.788 | 1.0226 | 7.36 | 0.00245 | 0.45 | Di@hi | no |
| C2 sub-02 mag 2nd-moment [cortex-like tail] | 11.74 | 0.385 | 2.930 | 0.717 | 0.8000 | 52.35 | 0.00048 | 0.02 | a1@lo | no |
| C2 sub-02 mag 2nd-moment [striatum-like tail] | 35.19 | 0.251 | 0.741 | 0.815 | 0.8298 | 21.29 | 0.00091 | 0.06 | - | yes |
| C2 sub-03 mag 2nd-moment [cortex-like tail] | 11.59 | 0.364 | 2.462 | 0.745 | 0.8000 | 54.88 | 0.00071 | 0.04 | a1@lo | no |
| C2 sub-03 mag 2nd-moment [striatum-like tail] | 25.07 | 0.439 | 3.417 | 0.731 | 0.9570 | 22.37 | 0.00108 | 0.09 | - | no |

### model=narrow, amplitude=fixed
| dataset | t_ex (ms) | f | D_i | D_e | a | (1-f)/t_ex (s^-1) | RMS | chi2 (sigma_m) | at bound | De>Di |
|---|---|---|---|---|---|---|---|---|---|---|
| CDMD real | 72.22 | 0.345 | 3.500 | 0.804 | 1.0000 | 9.07 | 0.00262 | 0.52 | Di@hi | no |
| CDMD mag 2nd-moment | 70.69 | 0.367 | 3.500 | 0.803 | 1.0000 | 8.95 | 0.00208 | 0.33 | Di@hi | no |
| C2 sub-02 mag 2nd-moment | 19.25 | 0.436 | 3.500 | 0.827 | 1.0000 | 29.31 | 0.00280 | 0.59 | Di@hi | no |
| C2 sub-03 mag 2nd-moment | 18.28 | 0.422 | 3.500 | 0.809 | 1.0000 | 31.63 | 0.00253 | 0.48 | Di@hi | no |
| CDMD mag 2nd-moment [cortex-like tail] | 44.54 | 0.313 | 3.500 | 0.842 | 1.0000 | 15.41 | 0.00227 | 0.39 | Di@hi | no |
| CDMD mag 2nd-moment [striatum-like tail] | 85.86 | 0.381 | 2.835 | 0.820 | 1.0000 | 7.21 | 0.00281 | 0.59 | - | no |
| CDMD real [cortex-like tail] | 55.23 | 0.309 | 3.500 | 0.844 | 1.0000 | 12.52 | 0.00286 | 0.62 | Di@hi | no |
| CDMD real [striatum-like tail] | 88.56 | 0.358 | 3.174 | 0.785 | 1.0000 | 7.24 | 0.00245 | 0.45 | - | no |
| C2 sub-02 mag 2nd-moment [cortex-like tail] | 1.32 | 0.687 | 3.500 | 1.094 | 1.0000 | 237.53 | 0.00314 | 0.74 | Di@hi | no |
| C2 sub-02 mag 2nd-moment [striatum-like tail] | 25.85 | 0.449 | 3.500 | 0.794 | 1.0000 | 21.32 | 0.00188 | 0.27 | Di@hi | no |
| C2 sub-03 mag 2nd-moment [cortex-like tail] | 1.63 | 0.646 | 3.500 | 1.008 | 1.0000 | 216.83 | 0.00313 | 0.74 | Di@hi | no |
| C2 sub-03 mag 2nd-moment [striatum-like tail] | 24.98 | 0.438 | 3.500 | 0.772 | 1.0000 | 22.51 | 0.00158 | 0.19 | Di@hi | no |

### model=narrow, amplitude=free
| dataset | t_ex (ms) | f | D_i | D_e | a | (1-f)/t_ex (s^-1) | RMS | chi2 (sigma_m) | at bound | De>Di |
|---|---|---|---|---|---|---|---|---|---|---|
| CDMD real | 73.11 | 0.345 | 3.500 | 0.795 | 0.9904 | 8.96 | 0.00261 | 0.51 | Di@hi | no |
| CDMD mag 2nd-moment | 73.09 | 0.368 | 3.500 | 0.778 | 0.9734 | 8.65 | 0.00196 | 0.29 | Di@hi | no |
| C2 sub-02 mag 2nd-moment | 27.60 | 0.235 | 0.721 | 0.802 | 0.8000 | 27.70 | 0.00087 | 0.06 | a1@lo | yes |
| C2 sub-03 mag 2nd-moment | 19.59 | 0.401 | 3.016 | 0.728 | 0.8927 | 30.58 | 0.00104 | 0.08 | - | no |
| CDMD mag 2nd-moment [cortex-like tail] | 46.29 | 0.311 | 3.500 | 0.775 | 0.9271 | 14.88 | 0.00131 | 0.13 | Di@hi | no |
| CDMD mag 2nd-moment [striatum-like tail] | 104.33 | 0.225 | 0.816 | 0.868 | 0.9293 | 7.43 | 0.00276 | 0.57 | - | yes |
| CDMD real [cortex-like tail] | 58.09 | 0.308 | 3.500 | 0.791 | 0.9408 | 11.92 | 0.00244 | 0.45 | Di@hi | no |
| CDMD real [striatum-like tail] | 87.41 | 0.369 | 3.500 | 0.787 | 1.0207 | 7.22 | 0.00242 | 0.44 | Di@hi | no |
| C2 sub-02 mag 2nd-moment [cortex-like tail] | 12.64 | 0.375 | 3.084 | 0.706 | 0.8000 | 49.43 | 0.00047 | 0.02 | a1@lo | no |
| C2 sub-02 mag 2nd-moment [striatum-like tail] | 36.35 | 0.247 | 0.741 | 0.807 | 0.8273 | 20.72 | 0.00090 | 0.06 | - | yes |
| C2 sub-03 mag 2nd-moment [cortex-like tail] | 12.32 | 0.355 | 2.617 | 0.729 | 0.8000 | 52.35 | 0.00067 | 0.03 | a1@lo | no |
| C2 sub-03 mag 2nd-moment [striatum-like tail] | 26.24 | 0.435 | 3.471 | 0.725 | 0.9548 | 21.55 | 0.00102 | 0.08 | - | no |

## 2. Window statistic: C2 / CDMD (CDMD mag 2nd-moment as reference; reference time-window ratio 0.64)
| model | amplitude | C2 subject | tail | t_ex CDMD (ms) | t_ex C2 (ms) | ratio t_ex | efflux CDMD (s^-1) | efflux C2 (s^-1) | ratio efflux |
|---|---|---|---|---|---|---|---|---|---|
| smex | fixed | C2 sub-02 | main | 68.83 | 17.84 | 0.259 | 9.15 | 30.98 | 3.387 |
| smex | fixed | C2 sub-02 | cortex | 42.84 | 1.68 | 0.039 | 15.91 | 195.68 | 12.301 |
| smex | fixed | C2 sub-02 | striatum | 84.11 | 24.49 | 0.291 | 7.36 | 22.19 | 3.017 |
| smex | fixed | C2 sub-03 | main | 68.83 | 16.97 | 0.247 | 9.15 | 33.39 | 3.650 |
| smex | fixed | C2 sub-03 | cortex | 42.84 | 2.05 | 0.048 | 15.91 | 179.71 | 11.297 |
| smex | fixed | C2 sub-03 | striatum | 84.11 | 23.76 | 0.282 | 7.36 | 23.37 | 3.177 |
| smex | free | C2 sub-02 | main | 71.25 | 26.70 | 0.375 | 8.84 | 28.46 | 3.221 |
| smex | free | C2 sub-02 | cortex | 44.91 | 11.74 | 0.261 | 15.25 | 52.35 | 3.434 |
| smex | free | C2 sub-02 | striatum | 102.15 | 35.19 | 0.345 | 7.58 | 21.29 | 2.810 |
| smex | free | C2 sub-03 | main | 71.25 | 24.94 | 0.350 | 8.84 | 30.83 | 3.489 |
| smex | free | C2 sub-03 | cortex | 44.91 | 11.59 | 0.258 | 15.25 | 54.88 | 3.599 |
| smex | free | C2 sub-03 | striatum | 102.15 | 25.07 | 0.245 | 7.58 | 22.37 | 2.952 |
| narrow | fixed | C2 sub-02 | main | 70.69 | 19.25 | 0.272 | 8.95 | 29.31 | 3.275 |
| narrow | fixed | C2 sub-02 | cortex | 44.54 | 1.32 | 0.030 | 15.41 | 237.53 | 15.412 |
| narrow | fixed | C2 sub-02 | striatum | 85.86 | 25.85 | 0.301 | 7.21 | 21.32 | 2.957 |
| narrow | fixed | C2 sub-03 | main | 70.69 | 18.28 | 0.259 | 8.95 | 31.63 | 3.534 |
| narrow | fixed | C2 sub-03 | cortex | 44.54 | 1.63 | 0.037 | 15.41 | 216.83 | 14.069 |
| narrow | fixed | C2 sub-03 | striatum | 85.86 | 24.98 | 0.291 | 7.21 | 22.51 | 3.122 |
| narrow | free | C2 sub-02 | main | 73.09 | 27.60 | 0.378 | 8.65 | 27.70 | 3.203 |
| narrow | free | C2 sub-02 | cortex | 46.29 | 12.64 | 0.273 | 14.88 | 49.43 | 3.322 |
| narrow | free | C2 sub-02 | striatum | 104.33 | 36.35 | 0.348 | 7.43 | 20.72 | 2.788 |
| narrow | free | C2 sub-03 | main | 73.09 | 19.59 | 0.268 | 8.65 | 30.58 | 3.536 |
| narrow | free | C2 sub-03 | cortex | 46.29 | 12.32 | 0.266 | 14.88 | 52.35 | 3.519 |
| narrow | free | C2 sub-03 | striatum | 104.33 | 26.24 | 0.252 | 7.43 | 21.55 | 2.899 |

## 3. Joint fits: one parameter set (t_ex, f, D_i, D_e) for CDMD mag 2nd-moment + one C2 subject (18 shells)
### model=smex, amplitude=fixed, joint with C2 sub-02
| quantity | value |
|---|---|
| t_ex (ms) | 48.570 |
| f | 0.3825 |
| D_i | 3.5000 |
| D_e | 0.8114 |
| amplitudes (CDMD; C2) | fixed at 1 |
| efflux (s^-1) | 12.71 |
| chi2 joint (sigma_m) | 2.704 |
| chi2 sum of two separate fits (sigma_m) | 0.847 |
| chi2 CDMD part / C2 part (joint) | 0.786 / 1.918 |
| RMS | 0.00424 |
| at bound | Di@hi |
| De>Di | no |

| shell | CDMD residual (sigma_m) | C2 sub-02 residual (sigma_m) |
|---|---|---|
| short b1500 | -0.092 | +0.841 |
| short b2400 | -0.286 | -0.194 |
| short b3450 | -0.345 | -0.342 |
| short b4750 | -0.018 | -0.157 |
| short b6000 | +0.163 | +0.088 |
| long b2300 | -0.397 | +0.158 |
| long b4250 | -0.041 | +0.410 |
| long b6750 | -0.158 | +0.680 |
| long b9850 | -0.605 | +0.607 |

### model=smex, amplitude=fixed, joint with C2 sub-03
| quantity | value |
|---|---|
| t_ex (ms) | 50.288 |
| f | 0.3716 |
| D_i | 3.5000 |
| D_e | 0.8030 |
| amplitudes (CDMD; C2) | fixed at 1 |
| efflux (s^-1) | 12.50 |
| chi2 joint (sigma_m) | 2.939 |
| chi2 sum of two separate fits (sigma_m) | 0.750 |
| chi2 CDMD part / C2 part (joint) | 0.876 / 2.063 |
| RMS | 0.00442 |
| at bound | Di@hi |
| De>Di | no |

| shell | CDMD residual (sigma_m) | C2 sub-03 residual (sigma_m) |
|---|---|---|
| short b1500 | +0.055 | +0.661 |
| short b2400 | -0.254 | -0.260 |
| short b3450 | -0.402 | -0.340 |
| short b4750 | -0.127 | -0.088 |
| short b6000 | +0.040 | +0.170 |
| long b2300 | -0.324 | +0.202 |
| long b4250 | -0.096 | +0.512 |
| long b6750 | -0.241 | +0.770 |
| long b9850 | -0.676 | +0.715 |

### model=smex, amplitude=free, joint with C2 sub-02
| quantity | value |
|---|---|
| t_ex (ms) | 45.156 |
| f | 0.3910 |
| D_i | 3.5000 |
| D_e | 0.7402 |
| amplitudes (CDMD; C2) | 0.9412;0.9173 |
| efflux (s^-1) | 13.49 |
| chi2 joint (sigma_m) | 1.445 |
| chi2 sum of two separate fits (sigma_m) | 0.355 |
| chi2 CDMD part / C2 part (joint) | 0.658 / 0.786 |
| RMS | 0.00310 |
| at bound | Di@hi |
| De>Di | no |

| shell | CDMD residual (sigma_m) | C2 sub-02 residual (sigma_m) |
|---|---|---|
| short b1500 | -0.069 | +0.108 |
| short b2400 | +0.125 | -0.259 |
| short b3450 | -0.020 | -0.333 |
| short b4750 | +0.088 | -0.273 |
| short b6000 | +0.125 | -0.128 |
| long b2300 | +0.014 | +0.075 |
| long b4250 | +0.194 | +0.387 |
| long b6750 | -0.198 | +0.473 |
| long b9850 | -0.733 | +0.355 |

### model=smex, amplitude=free, joint with C2 sub-03
| quantity | value |
|---|---|
| t_ex (ms) | 47.763 |
| f | 0.3779 |
| D_i | 3.5000 |
| D_e | 0.7340 |
| amplitudes (CDMD; C2) | 0.9402;0.9193 |
| efflux (s^-1) | 13.03 |
| chi2 joint (sigma_m) | 1.834 |
| chi2 sum of two separate fits (sigma_m) | 0.381 |
| chi2 CDMD part / C2 part (joint) | 0.769 / 1.065 |
| RMS | 0.00349 |
| at bound | Di@hi |
| De>Di | no |

| shell | CDMD residual (sigma_m) | C2 sub-03 residual (sigma_m) |
|---|---|---|
| short b1500 | +0.031 | -0.029 |
| short b2400 | +0.126 | -0.301 |
| short b3450 | -0.100 | -0.316 |
| short b4750 | -0.037 | -0.194 |
| short b6000 | -0.012 | -0.039 |
| long b2300 | +0.063 | +0.150 |
| long b4250 | +0.131 | +0.507 |
| long b6750 | -0.281 | +0.575 |
| long b9850 | -0.800 | +0.474 |

### model=narrow, amplitude=fixed, joint with C2 sub-02
| quantity | value |
|---|---|
| t_ex (ms) | 49.869 |
| f | 0.3789 |
| D_i | 3.5000 |
| D_e | 0.8114 |
| amplitudes (CDMD; C2) | fixed at 1 |
| efflux (s^-1) | 12.45 |
| chi2 joint (sigma_m) | 2.692 |
| chi2 sum of two separate fits (sigma_m) | 0.915 |
| chi2 CDMD part / C2 part (joint) | 0.772 / 1.919 |
| RMS | 0.00423 |
| at bound | Di@hi |
| De>Di | no |

| shell | CDMD residual (sigma_m) | C2 sub-02 residual (sigma_m) |
|---|---|---|
| short b1500 | -0.075 | +0.850 |
| short b2400 | -0.282 | -0.199 |
| short b3450 | -0.342 | -0.350 |
| short b4750 | -0.009 | -0.160 |
| short b6000 | +0.182 | +0.094 |
| long b2300 | -0.403 | +0.144 |
| long b4250 | -0.050 | +0.391 |
| long b6750 | -0.155 | +0.673 |
| long b9850 | -0.590 | +0.612 |

### model=narrow, amplitude=fixed, joint with C2 sub-03
| quantity | value |
|---|---|
| t_ex (ms) | 51.477 |
| f | 0.3683 |
| D_i | 3.5000 |
| D_e | 0.8030 |
| amplitudes (CDMD; C2) | fixed at 1 |
| efflux (s^-1) | 12.27 |
| chi2 joint (sigma_m) | 2.916 |
| chi2 sum of two separate fits (sigma_m) | 0.810 |
| chi2 CDMD part / C2 part (joint) | 0.861 / 2.055 |
| RMS | 0.00440 |
| at bound | Di@hi |
| De>Di | no |

| shell | CDMD residual (sigma_m) | C2 sub-03 residual (sigma_m) |
|---|---|---|
| short b1500 | +0.070 | +0.669 |
| short b2400 | -0.249 | -0.265 |
| short b3450 | -0.399 | -0.347 |
| short b4750 | -0.118 | -0.090 |
| short b6000 | +0.058 | +0.176 |
| long b2300 | -0.331 | +0.188 |
| long b4250 | -0.106 | +0.494 |
| long b6750 | -0.239 | +0.763 |
| long b9850 | -0.663 | +0.719 |

### model=narrow, amplitude=free, joint with C2 sub-02
| quantity | value |
|---|---|
| t_ex (ms) | 46.404 |
| f | 0.3876 |
| D_i | 3.5000 |
| D_e | 0.7381 |
| amplitudes (CDMD; C2) | 0.9384;0.9151 |
| efflux (s^-1) | 13.20 |
| chi2 joint (sigma_m) | 1.415 |
| chi2 sum of two separate fits (sigma_m) | 0.346 |
| chi2 CDMD part / C2 part (joint) | 0.650 / 0.764 |
| RMS | 0.00307 |
| at bound | Di@hi |
| De>Di | no |

| shell | CDMD residual (sigma_m) | C2 sub-02 residual (sigma_m) |
|---|---|---|
| short b1500 | -0.075 | +0.111 |
| short b2400 | +0.131 | -0.253 |
| short b3450 | -0.015 | -0.333 |
| short b4750 | +0.094 | -0.275 |
| short b6000 | +0.136 | -0.127 |
| long b2300 | +0.009 | +0.073 |
| long b4250 | +0.188 | +0.375 |
| long b6750 | -0.199 | +0.463 |
| long b9850 | -0.725 | +0.354 |

### model=narrow, amplitude=free, joint with C2 sub-03
| quantity | value |
|---|---|
| t_ex (ms) | 48.870 |
| f | 0.3748 |
| D_i | 3.5000 |
| D_e | 0.7323 |
| amplitudes (CDMD; C2) | 0.9379;0.9175 |
| efflux (s^-1) | 12.79 |
| chi2 joint (sigma_m) | 1.792 |
| chi2 sum of two separate fits (sigma_m) | 0.371 |
| chi2 CDMD part / C2 part (joint) | 0.758 / 1.034 |
| RMS | 0.00345 |
| at bound | Di@hi |
| De>Di | no |

| shell | CDMD residual (sigma_m) | C2 sub-03 residual (sigma_m) |
|---|---|---|
| short b1500 | +0.027 | -0.026 |
| short b2400 | +0.131 | -0.295 |
| short b3450 | -0.094 | -0.314 |
| short b4750 | -0.031 | -0.194 |
| short b6000 | -0.001 | -0.037 |
| long b2300 | +0.057 | +0.147 |
| long b4250 | +0.123 | +0.495 |
| long b6750 | -0.284 | +0.565 |
| long b9850 | -0.795 | +0.473 |

## 4. Out-of-sample: parameters fitted to one dataset (amplitude fixed, a = 1), predicting another
Secondary column: the source's own fitted amplitude applied to the target.
### model=smex: CDMD mag 2nd-moment -> C2 sub-02 mag 2nd-moment, per-shell residuals (sigma_m), a=1
| shell | residual (sigma_m) |
|---|---|
| short b1500 | +1.048 |
| short b2400 | -0.090 |
| short b3450 | -0.317 |
| short b4750 | -0.171 |
| short b6000 | +0.068 |
| long b2300 | +0.402 |
| long b4250 | +0.563 |
| long b6750 | +0.830 |
| long b9850 | +0.770 |

### model=smex: CDMD mag 2nd-moment -> C2 sub-03 mag 2nd-moment, per-shell residuals (sigma_m), a=1
| shell | residual (sigma_m) |
|---|---|
| short b1500 | +0.726 |
| short b2400 | -0.181 |
| short b3450 | -0.248 |
| short b4750 | +0.017 |
| short b6000 | +0.284 |
| long b2300 | +0.389 |
| long b4250 | +0.743 |
| long b6750 | +1.027 |
| long b9850 | +0.972 |

### model=smex: C2 sub-02 mag 2nd-moment -> CDMD mag 2nd-moment, per-shell residuals (sigma_m), a=1
| shell | residual (sigma_m) |
|---|---|
| short b1500 | -0.644 |
| short b2400 | -0.501 |
| short b3450 | -0.390 |
| short b4750 | -0.061 |
| short b6000 | +0.051 |
| long b2300 | -1.241 |
| long b4250 | -0.792 |
| long b6750 | -1.074 |
| long b9850 | -1.609 |

### model=smex: C2 sub-02 mag 2nd-moment -> C2 sub-03 mag 2nd-moment, per-shell residuals (sigma_m), a=1
| shell | residual (sigma_m) |
|---|---|
| short b1500 | +0.144 |
| short b2400 | -0.279 |
| short b3450 | -0.067 |
| short b4750 | +0.262 |
| short b6000 | +0.477 |
| long b2300 | -0.408 |
| long b4250 | +0.187 |
| long b6750 | +0.323 |
| long b9850 | +0.142 |

### model=smex: C2 sub-03 mag 2nd-moment -> CDMD mag 2nd-moment, per-shell residuals (sigma_m), a=1
| shell | residual (sigma_m) |
|---|---|
| short b1500 | -0.381 |
| short b2400 | -0.427 |
| short b3450 | -0.474 |
| short b4750 | -0.247 |
| short b6000 | -0.174 |
| long b2300 | -1.150 |
| long b4250 | -0.927 |
| long b6750 | -1.277 |
| long b9850 | -1.805 |

### model=smex: C2 sub-03 mag 2nd-moment -> C2 sub-02 mag 2nd-moment, per-shell residuals (sigma_m), a=1
| shell | residual (sigma_m) |
|---|---|
| short b1500 | +0.737 |
| short b2400 | -0.107 |
| short b3450 | -0.216 |
| short b4750 | -0.110 |
| short b6000 | +0.037 |
| long b2300 | -0.308 |
| long b4250 | -0.147 |
| long b6750 | -0.102 |
| long b9850 | -0.283 |

### model=smex summary
| source -> target | t_ex (ms) | f | D_i | D_e | chi2 (a=1) | source a | chi2 (source a) |
|---|---|---|---|---|---|---|---|
| CDMD mag 2nd-moment -> C2 sub-02 mag 2nd-moment | 68.83 | 0.370 | 3.500 | 0.803 | 3.00 | 0.9756 | 1.96 |
| CDMD mag 2nd-moment -> C2 sub-03 mag 2nd-moment | 68.83 | 0.370 | 3.500 | 0.803 | 3.41 | 0.9756 | 2.57 |
| C2 sub-02 mag 2nd-moment -> CDMD mag 2nd-moment | 17.84 | 0.447 | 3.500 | 0.828 | 6.73 | 0.8014 | 104.60 |
| C2 sub-02 mag 2nd-moment -> C2 sub-03 mag 2nd-moment | 17.84 | 0.447 | 3.500 | 0.828 | 0.72 | 0.8014 | 76.01 |
| C2 sub-03 mag 2nd-moment -> CDMD mag 2nd-moment | 16.97 | 0.433 | 3.500 | 0.809 | 7.72 | 0.8169 | 91.27 |
| C2 sub-03 mag 2nd-moment -> C2 sub-02 mag 2nd-moment | 16.97 | 0.433 | 3.500 | 0.809 | 0.82 | 0.8169 | 61.93 |

### model=narrow: CDMD mag 2nd-moment -> C2 sub-02 mag 2nd-moment, per-shell residuals (sigma_m), a=1
| shell | residual (sigma_m) |
|---|---|
| short b1500 | +1.052 |
| short b2400 | -0.099 |
| short b3450 | -0.329 |
| short b4750 | -0.180 |
| short b6000 | +0.065 |
| long b2300 | +0.388 |
| long b4250 | +0.543 |
| long b6750 | +0.820 |
| long b9850 | +0.770 |

### model=narrow: CDMD mag 2nd-moment -> C2 sub-03 mag 2nd-moment, per-shell residuals (sigma_m), a=1
| shell | residual (sigma_m) |
|---|---|
| short b1500 | +0.730 |
| short b2400 | -0.190 |
| short b3450 | -0.260 |
| short b4750 | +0.008 |
| short b6000 | +0.281 |
| long b2300 | +0.375 |
| long b4250 | +0.724 |
| long b6750 | +1.017 |
| long b9850 | +0.972 |

### model=narrow: C2 sub-02 mag 2nd-moment -> CDMD mag 2nd-moment, per-shell residuals (sigma_m), a=1
| shell | residual (sigma_m) |
|---|---|
| short b1500 | -0.585 |
| short b2400 | -0.485 |
| short b3450 | -0.383 |
| short b4750 | -0.035 |
| short b6000 | +0.103 |
| long b2300 | -1.246 |
| long b4250 | -0.807 |
| long b6750 | -1.049 |
| long b9850 | -1.555 |

### model=narrow: C2 sub-02 mag 2nd-moment -> C2 sub-03 mag 2nd-moment, per-shell residuals (sigma_m), a=1
| shell | residual (sigma_m) |
|---|---|
| short b1500 | +0.182 |
| short b2400 | -0.288 |
| short b3450 | -0.090 |
| short b4750 | +0.256 |
| short b6000 | +0.495 |
| long b2300 | -0.424 |
| long b4250 | +0.159 |
| long b6750 | +0.334 |
| long b9850 | +0.185 |

### model=narrow: C2 sub-03 mag 2nd-moment -> CDMD mag 2nd-moment, per-shell residuals (sigma_m), a=1
| shell | residual (sigma_m) |
|---|---|
| short b1500 | -0.323 |
| short b2400 | -0.410 |
| short b3450 | -0.467 |
| short b4750 | -0.221 |
| short b6000 | -0.122 |
| long b2300 | -1.159 |
| long b4250 | -0.946 |
| long b6750 | -1.257 |
| long b9850 | -1.756 |

### model=narrow: C2 sub-03 mag 2nd-moment -> C2 sub-02 mag 2nd-moment, per-shell residuals (sigma_m), a=1
| shell | residual (sigma_m) |
|---|---|
| short b1500 | +0.775 |
| short b2400 | -0.115 |
| short b3450 | -0.237 |
| short b4750 | -0.115 |
| short b6000 | +0.058 |
| long b2300 | -0.325 |
| long b4250 | -0.177 |
| long b6750 | -0.093 |
| long b9850 | -0.241 |

### model=narrow summary
| source -> target | t_ex (ms) | f | D_i | D_e | chi2 (a=1) | source a | chi2 (source a) |
|---|---|---|---|---|---|---|---|
| CDMD mag 2nd-moment -> C2 sub-02 mag 2nd-moment | 70.69 | 0.367 | 3.500 | 0.803 | 2.97 | 0.9734 | 1.99 |
| CDMD mag 2nd-moment -> C2 sub-03 mag 2nd-moment | 70.69 | 0.367 | 3.500 | 0.803 | 3.36 | 0.9734 | 2.60 |
| C2 sub-02 mag 2nd-moment -> CDMD mag 2nd-moment | 19.25 | 0.436 | 3.500 | 0.827 | 6.46 | 0.8000 | 104.69 |
| C2 sub-02 mag 2nd-moment -> C2 sub-03 mag 2nd-moment | 19.25 | 0.436 | 3.500 | 0.827 | 0.79 | 0.8000 | 76.95 |
| C2 sub-03 mag 2nd-moment -> CDMD mag 2nd-moment | 18.28 | 0.422 | 3.500 | 0.809 | 7.46 | 0.8927 | 41.29 |
| C2 sub-03 mag 2nd-moment -> C2 sub-02 mag 2nd-moment | 18.28 | 0.422 | 3.500 | 0.809 | 0.89 | 0.8927 | 21.01 |

## 5. Profile chi2 versus t_ex (other parameters re-optimised; chi2 in sigma_m units)
### model=smex, amplitude=fixed
| t_ex (ms) | chi2 CDMD | f CDMD | D_i CDMD | D_e CDMD | chi2 C2 sub-02 | f C2 sub-02 | D_i C2 sub-02 | D_e C2 sub-02 | chi2 C2 sub-03 | f C2 sub-03 | D_i C2 sub-03 | D_e C2 sub-03 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.80 | 0.806 | 2.960 | 1.394 | 2.94 | 0.795 | 3.019 | 1.381 | 2.77 | 0.784 | 2.845 | 1.379 |
| 2 | 7.28 | 0.701 | 3.442 | 0.896 | 2.43 | 0.691 | 3.494 | 0.918 | 2.29 | 0.675 | 3.323 | 0.920 |
| 3 | 6.87 | 0.663 | 3.500 | 0.844 | 2.09 | 0.649 | 3.500 | 0.880 | 1.91 | 0.626 | 3.500 | 0.837 |
| 5 | 6.43 | 0.616 | 3.500 | 0.824 | 1.72 | 0.592 | 3.500 | 0.854 | 1.51 | 0.571 | 3.500 | 0.822 |
| 7 | 6.01 | 0.582 | 3.500 | 0.818 | 1.38 | 0.552 | 3.500 | 0.844 | 1.18 | 0.531 | 3.500 | 0.817 |
| 10 | 5.21 | 0.543 | 3.500 | 0.814 | 0.93 | 0.510 | 3.500 | 0.836 | 0.76 | 0.490 | 3.500 | 0.813 |
| 15 | 3.77 | 0.498 | 3.500 | 0.811 | 0.56 | 0.465 | 3.500 | 0.830 | 0.44 | 0.445 | 3.500 | 0.810 |
| 20 | 2.63 | 0.467 | 3.500 | 0.810 | 0.54 | 0.437 | 3.500 | 0.827 | 0.46 | 0.418 | 3.500 | 0.808 |
| 30 | 1.29 | 0.428 | 3.500 | 0.808 | 0.87 | 0.404 | 3.500 | 0.823 | 0.84 | 0.386 | 3.500 | 0.805 |
| 40 | 0.69 | 0.404 | 3.500 | 0.806 | 1.28 | 0.386 | 3.500 | 0.820 | 1.27 | 0.368 | 3.500 | 0.804 |
| 60 | 0.35 | 0.378 | 3.500 | 0.804 | 1.95 | 0.366 | 3.500 | 0.817 | 1.95 | 0.349 | 3.500 | 0.801 |
| 80 | 0.35 | 0.363 | 3.500 | 0.803 | 2.41 | 0.355 | 3.500 | 0.815 | 2.41 | 0.339 | 3.500 | 0.800 |
| 100 | 0.43 | 0.354 | 3.500 | 0.801 | 2.73 | 0.349 | 3.500 | 0.814 | 2.73 | 0.332 | 3.500 | 0.799 |
| 150 | 0.65 | 0.341 | 3.500 | 0.800 | 3.22 | 0.340 | 3.500 | 0.813 | 3.21 | 0.324 | 3.500 | 0.798 |
grid minimum: CDMD at t_ex=80 ms (chi2 0.35); C2 sub-02 at t_ex=20 ms (chi2 0.54); C2 sub-03 at t_ex=15 ms (chi2 0.44)

### model=smex, amplitude=free
| t_ex (ms) | chi2 CDMD | f CDMD | D_i CDMD | D_e CDMD | chi2 C2 sub-02 | f C2 sub-02 | D_i C2 sub-02 | D_e C2 sub-02 | chi2 C2 sub-03 | f C2 sub-03 | D_i C2 sub-03 | D_e C2 sub-03 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.62 | 0.813 | 3.500 | 1.461 | 2.86 | 0.798 | 3.500 | 1.407 | 2.66 | 0.787 | 3.500 | 1.401 |
| 2 | 7.22 | 0.716 | 3.500 | 0.978 | 2.41 | 0.697 | 3.500 | 0.957 | 2.24 | 0.682 | 3.500 | 0.954 |
| 3 | 6.87 | 0.662 | 3.500 | 0.842 | 2.06 | 0.642 | 3.500 | 0.832 | 1.91 | 0.624 | 3.500 | 0.829 |
| 5 | 6.34 | 0.605 | 3.500 | 0.763 | 1.53 | 0.581 | 3.500 | 0.761 | 1.41 | 0.561 | 3.500 | 0.758 |
| 7 | 5.84 | 0.572 | 3.500 | 0.746 | 1.09 | 0.543 | 3.500 | 0.743 | 1.00 | 0.523 | 3.500 | 0.740 |
| 10 | 5.01 | 0.537 | 3.500 | 0.746 | 0.60 | 0.504 | 3.500 | 0.736 | 0.52 | 0.483 | 3.500 | 0.732 |
| 15 | 3.64 | 0.495 | 3.500 | 0.758 | 0.18 | 0.451 | 3.040 | 0.743 | 0.15 | 0.435 | 3.187 | 0.735 |
| 20 | 2.55 | 0.466 | 3.500 | 0.771 | 0.08 | 0.386 | 2.061 | 0.770 | 0.10 | 0.354 | 1.829 | 0.776 |
| 30 | 1.26 | 0.428 | 3.500 | 0.785 | 0.07 | 0.190 | 0.460 | 0.790 | 0.13 | 0.178 | 0.455 | 0.783 |
| 40 | 0.67 | 0.405 | 3.500 | 0.788 | 0.28 | 0.176 | 0.454 | 0.774 | 0.39 | 0.165 | 0.448 | 0.763 |
| 60 | 0.32 | 0.379 | 3.500 | 0.784 | 0.79 | 0.168 | 0.491 | 0.761 | 0.91 | 0.155 | 0.472 | 0.742 |
| 80 | 0.31 | 0.365 | 3.500 | 0.777 | 1.16 | 0.165 | 0.516 | 0.755 | 1.28 | 0.153 | 0.500 | 0.736 |
| 100 | 0.32 | 0.111 | 0.196 | 0.765 | 1.39 | 0.356 | 3.500 | 0.669 | 1.51 | 0.336 | 3.500 | 0.668 |
| 150 | 0.49 | 0.148 | 0.481 | 0.797 | 1.67 | 0.348 | 3.500 | 0.662 | 1.80 | 0.327 | 3.500 | 0.661 |
grid minimum: CDMD at t_ex=80 ms (chi2 0.31); C2 sub-02 at t_ex=30 ms (chi2 0.07); C2 sub-03 at t_ex=20 ms (chi2 0.10)

### model=narrow, amplitude=fixed
| t_ex (ms) | chi2 CDMD | f CDMD | D_i CDMD | D_e CDMD | chi2 C2 sub-02 | f C2 sub-02 | D_i C2 sub-02 | D_e C2 sub-02 | chi2 C2 sub-03 | f C2 sub-03 | D_i C2 sub-03 | D_e C2 sub-03 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.99 | 0.778 | 3.133 | 1.178 | 3.12 | 0.768 | 3.207 | 1.177 | 2.95 | 0.756 | 3.028 | 1.182 |
| 2 | 7.44 | 0.688 | 3.500 | 0.862 | 2.60 | 0.681 | 3.500 | 0.903 | 2.42 | 0.656 | 3.500 | 0.852 |
| 3 | 7.15 | 0.655 | 3.500 | 0.837 | 2.40 | 0.640 | 3.500 | 0.872 | 2.16 | 0.617 | 3.500 | 0.833 |
| 5 | 6.90 | 0.609 | 3.500 | 0.820 | 2.14 | 0.584 | 3.500 | 0.851 | 1.87 | 0.563 | 3.500 | 0.820 |
| 7 | 6.55 | 0.575 | 3.500 | 0.815 | 1.75 | 0.545 | 3.500 | 0.842 | 1.50 | 0.524 | 3.500 | 0.816 |
| 10 | 5.72 | 0.537 | 3.500 | 0.813 | 1.19 | 0.503 | 3.500 | 0.836 | 0.99 | 0.483 | 3.500 | 0.813 |
| 15 | 4.15 | 0.493 | 3.500 | 0.811 | 0.69 | 0.459 | 3.500 | 0.830 | 0.54 | 0.440 | 3.500 | 0.810 |
| 20 | 2.88 | 0.462 | 3.500 | 0.810 | 0.59 | 0.432 | 3.500 | 0.827 | 0.50 | 0.414 | 3.500 | 0.808 |
| 30 | 1.40 | 0.424 | 3.500 | 0.808 | 0.87 | 0.401 | 3.500 | 0.823 | 0.82 | 0.383 | 3.500 | 0.806 |
| 40 | 0.75 | 0.402 | 3.500 | 0.806 | 1.26 | 0.383 | 3.500 | 0.820 | 1.24 | 0.366 | 3.500 | 0.804 |
| 60 | 0.35 | 0.376 | 3.500 | 0.804 | 1.92 | 0.364 | 3.500 | 0.817 | 1.92 | 0.347 | 3.500 | 0.801 |
| 80 | 0.34 | 0.362 | 3.500 | 0.803 | 2.38 | 0.354 | 3.500 | 0.815 | 2.38 | 0.337 | 3.500 | 0.800 |
| 100 | 0.41 | 0.353 | 3.500 | 0.802 | 2.71 | 0.348 | 3.500 | 0.814 | 2.70 | 0.331 | 3.500 | 0.799 |
| 150 | 0.63 | 0.340 | 3.500 | 0.800 | 3.20 | 0.339 | 3.500 | 0.813 | 3.19 | 0.323 | 3.500 | 0.798 |
grid minimum: CDMD at t_ex=80 ms (chi2 0.34); C2 sub-02 at t_ex=20 ms (chi2 0.59); C2 sub-03 at t_ex=20 ms (chi2 0.50)

### model=narrow, amplitude=free
| t_ex (ms) | chi2 CDMD | f CDMD | D_i CDMD | D_e CDMD | chi2 C2 sub-02 | f C2 sub-02 | D_i C2 sub-02 | D_e C2 sub-02 | chi2 C2 sub-03 | f C2 sub-03 | D_i C2 sub-03 | D_e C2 sub-03 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.85 | 0.787 | 3.500 | 1.249 | 3.06 | 0.772 | 3.500 | 1.207 | 2.86 | 0.760 | 3.500 | 1.208 |
| 2 | 7.43 | 0.693 | 3.500 | 0.889 | 2.59 | 0.676 | 3.500 | 0.871 | 2.41 | 0.660 | 3.500 | 0.871 |
| 3 | 7.11 | 0.645 | 3.500 | 0.788 | 2.26 | 0.626 | 3.500 | 0.781 | 2.10 | 0.608 | 3.500 | 0.779 |
| 5 | 6.68 | 0.594 | 3.500 | 0.733 | 1.75 | 0.570 | 3.500 | 0.733 | 1.63 | 0.550 | 3.500 | 0.731 |
| 7 | 6.23 | 0.563 | 3.500 | 0.724 | 1.29 | 0.534 | 3.500 | 0.724 | 1.18 | 0.514 | 3.500 | 0.722 |
| 10 | 5.38 | 0.529 | 3.500 | 0.729 | 0.72 | 0.498 | 3.500 | 0.723 | 0.64 | 0.477 | 3.500 | 0.721 |
| 15 | 3.92 | 0.490 | 3.500 | 0.746 | 0.21 | 0.448 | 3.085 | 0.733 | 0.18 | 0.430 | 3.213 | 0.727 |
| 20 | 2.75 | 0.462 | 3.500 | 0.761 | 0.07 | 0.401 | 2.489 | 0.747 | 0.08 | 0.399 | 3.008 | 0.728 |
| 30 | 1.36 | 0.425 | 3.500 | 0.779 | 0.06 | 0.197 | 0.514 | 0.791 | 0.11 | 0.178 | 0.469 | 0.780 |
| 40 | 0.72 | 0.403 | 3.500 | 0.784 | 0.25 | 0.175 | 0.459 | 0.773 | 0.35 | 0.163 | 0.450 | 0.761 |
| 60 | 0.33 | 0.378 | 3.500 | 0.782 | 0.75 | 0.167 | 0.491 | 0.760 | 0.87 | 0.154 | 0.472 | 0.741 |
| 80 | 0.30 | 0.364 | 3.500 | 0.776 | 1.13 | 0.164 | 0.516 | 0.754 | 1.24 | 0.152 | 0.499 | 0.735 |
| 100 | 0.31 | 0.109 | 0.188 | 0.762 | 1.36 | 0.355 | 3.500 | 0.669 | 1.47 | 0.335 | 3.500 | 0.668 |
| 150 | 0.48 | 0.148 | 0.481 | 0.796 | 1.65 | 0.347 | 3.500 | 0.662 | 1.77 | 0.327 | 3.500 | 0.661 |
grid minimum: CDMD at t_ex=80 ms (chi2 0.30); C2 sub-02 at t_ex=30 ms (chi2 0.06); C2 sub-03 at t_ex=20 ms (chi2 0.08)

wrote C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\analysis\post_abstract_strategy\work\nexi_window_test.csv  (248 rows)
