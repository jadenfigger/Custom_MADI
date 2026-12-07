# Stage 2 independent audit (Role 4)

Scripts and JSON outputs: `stage2/audit/` (`common.py`, `locality_audit.py`, `lattice_conv.py`, `fit_audit.py`, `adversarial.py`, `compare.py`; `*_audit.json`, `compare_available.json`).
Independence: step 1 was computed from the verified merge (`ccv_v1_merged.npz`), `units.py`, `schema.py` and the CDMD bank only. I did not read `fitlib.py`, `run_fits.py`, `endpoints.py`, `pas.py`. `stage2/out/` was opened only after the numbers below were computed.

## 1. What I recomputed

**a) Locality (24 runs).** P_enc per pair from `enc_count`/`n_walkers`; Clopper-Pearson one-sided 95% UCB (1-0.05^(1/n) when zero); batch mean and SE (ddof=1, /4) of `dS_powder`. Bound-violation rule |dS| - 2 UCB > 3 SE over all 8 pairs x 32 b: **0 violations in all 24 runs**; `identity_violations` total = 0. `dS_powder` equals `S_powder_A - S_powder_B` to 3.4e-16. Power at d_enc = 1: max |dS|/SE over the nine shells is 351 / 465 (CDMD / C2, extent D3), 1048 / 654 (connectivity D3); across all four protocols the maximum is 1055 (connectivity D3), 711 (connectivity D2), 538 (extent D2), 465 (extent D3).
Smallest d_enc (um) at which max |dS| over the nine shells < sigma_m/5 = 2.187e-3 (the same d is also the smallest d beyond which all larger d pass):

| variant | D | CDMD | C2 | X d8_D13-30 | X d6_D19-49 |
|---|---|---|---|---|---|
| extent | 3 | 30 | 30 | 30 | 30 |
| extent | 2 | 30 | 15 | 15 | 30 |
| connectivity | 3 | 30 | 30 | 30 | 30 |
| connectivity | 2 | 30 | 30 | 30 | 30 |

Max |dS| at d=15 (extent D3): CDMD 0.0364, C2 0.0045; at d=30: 1.19e-3 (CDMD), 3.4e-4 (C2); at d=60: < 5e-6 everywhere. Because the grid stops at 30, "30" means "first grid point passing", not a measured threshold; the true threshold lies in (15, 30]. At d=1, max |dS| is 0.17 (extent) and 0.38 (connectivity, CDMD, D3), i.e. the flagged-region change is large.

**b) Lattice.** k_phys = cross_out_accepted / (steps_inside x 0.001 ms) x 1000, batch mean +- SE:

| run | k_true | k_phys +- SE (s^-1) | k_phys/k_true | k_Eq5 label | k_Eq5/k_phys |
|---|---|---|---|---|---|
| lat_k0 | 0 | 0 (no crossings) | n/a | 0 | n/a |
| lat_k10 | 10 | 10.006 +- 0.018 | 1.0006 | 7.237 | 0.7232 |
| lat_k30 | 30 | 29.987 +- 0.031 | 0.9996 | 21.710 | 0.7240 |
| lat_k60 | 60 | 60.017 +- 0.049 | 1.0003 | 43.420 | 0.7235 |

Detailed balance holds (in-rate per outside walker 8.272 vs k_out vi/(1-vi) = 8.263 at k=10). Measured k_phys/k_Eq5 = 1.381-1.383, which agrees with the previously quoted 1.382, so the Eq. 5 label underestimates the physical rate by about 28% (measured here, no factor assumed). Double-cross accepted = 0 in all runs.

**c) G9 step convergence (ts 1, 0.5, 0.25 us).** threshold 2.187e-3.

| cell | max abs S(1)-S(0.25), CDMD / C2 | max abs S(0.5)-S(0.25), CDMD / C2 | max SE of diff |
|---|---|---|---|
| thick l40 | 4.30e-3 / 3.55e-3 | 1.57e-3 / 1.40e-3 | 7.2e-4 |
| thin | 7.19e-3 / 6.57e-3 | 2.96e-3 / 2.88e-3 | 6.5e-4 |

S(1 us) is higher than S(0.25 us) at all nine shells (all differences positive), so the bias is systematic, not noise. The 3-point fit S0 + c ts^p is ill-conditioned at this SE (per-shell p ranges 0.06-2.9 for thick CDMD and -0.7 to 1.0 for thin); median p is 1.4 (CDMD thick), 2.3 (C2 thick), 0.4 (CDMD thin), 0.3 (C2 thin), and some shells have no monotone solution. With p fixed instead, extrapolating S(0)-S(1) by Richardson gives -0.0057 (p=1) to -0.0086 (p=0.5) for thick CDMD at the worst shell and -0.0096 to -0.0144 for thin: the extrapolated bias is larger than the S(1)-S(0.25) difference and larger than the threshold, so the converged signal is not bounded by this data set. Soma->process transfers per walker per ms:

| cell | ts 1 us | ts 0.5 us | ts 0.25 us | ratio 0.5/1, 0.25/0.5 |
|---|---|---|---|---|
| thick l40 | 0.3372 | 0.4820 | 0.6883 | 1.429, 1.428 |
| thin | 0.1623 | 0.2349 | 0.3370 | 1.447, 1.435 |

The count scales as ts^(-1/2) (sqrt 2 = 1.414 per halving). A count of Brownian region crossings is not step-convergent in principle: a Brownian path crosses any interface infinitely often, so the number of discrete-step crossings per unit time diverges as ts -> 0. The G9 criterion "soma->process transfer rate within 5%" cannot be met by any ts, and the counter is not a physical rate. Only a flux-calibrated or net-flux quantity is convergent (cf. the lattice p-calibration, which does converge). Also p2s equals s2p to 5 digits, consistent with equilibrium detailed balance.
Effect on the endpoint: with my fitter on the conv runs, the posterior-mean ln V changes by only 0.0034 (thick, 1 -> 0.25 us: 6.3232 -> 6.3198) and 0.0025 (thin: 6.3107 -> 6.3082); posterior median is unchanged (same bank node). So the G9 signal failure moves V_app by about 0.003 in ln V, far below the 0.045 budget.

**d) Fit endpoint (my own fitter).** Bank: 74,613 members after filters; PCHIP on ln S along b; voxel S = 0.8 S_cell + 0.2 exp(-3 b/1000), normalised by the b=0 value (exactly 1). ln V in um^3 (bank V pL x 1000). Truth from `info.geometry.V_um3`. CDMD, D=3.

| run | V_true um^3 | lnV_med | lnV_mean | r_med | chi2_min | k q2.5/50/97.5 | dchi2_k0 | jk SE (lnV_mean) |
|---|---|---|---|---|---|---|---|---|
| rad_thick_l40 | 1672.1 | 6.3105 | 6.3232 | -1.111 | 1.230 | 4 / 6 / 7 | 41.13 | 0.0017 |
| cap_thick_l40 | 1672.1 | 6.2321 | 6.2627 | -1.190 | 1.378 | 2 / 3 / 3 | 16.48 | 0.0013 |
| rad_thin | 1672.1 | 6.3105 | 6.3107 | -1.111 | 1.159 | 3 / 4 / 6 | 32.92 | 0.0019 |
| cap_thin | 1672.1 | 6.2321 | 6.2660 | -1.190 | 1.545 | 2 / 3 / 4 | 19.77 | 0.0012 |
| sph_match | 1672.1 | 7.3333 | 7.3244 | -0.089 | 26.55 | 0 / 0 / 1 | 0 | 0.0003 |
| sph_R6 | 904.8 | 6.5466 | 6.5319 | -0.261 | 8.77 | 0 / 0 / 0 | 0 | 0.0010 |

E3 = ln V(connected) - ln V(capped), SE by quadrature of jackknife SEs: thick l40: 0.078 (median) or 0.060 (mean), SE 0.0022; thin: 0.078 (median) or 0.045 (mean), SE 0.0023. Both are inside +-0.223 whichever estimator is used, but the MC SE (0.002) is far smaller than the difference between estimator definitions (0.03) and than the bank's ln V node spacing (0.0784); see finding M2.

**e) Adversarial checks.**
- Equilibrium soma fraction: all 36 cell runs within the binomial 4 SE (worst z = 2.71, `vox_branched_D3`, 14 snapshots x 38 runs, so this is expected tail behaviour). Max absolute deviation 1.3e-3.
- Closed-form radial volume (soma sphere + 6 capsules r=1 from axial d0=1.7679 to tip with hemispherical end cap, minus overlap with soma, by 1-D numerical integration): matches meta `V_um3` and `V_process_um3` to 6 digits for l10, 20, 40, 80, 160 (1106.63, 1295.13, 1672.12, 2426.10, 3934.06).
- S(b=0) = 1 exactly (max deviation 0.0) in every vox/conv/lat run; S_dir_cos at b=0 is exactly 1.
- 64-direction arithmetic mean vs exact powder at the nine shells (CDMD+C2): max 7.5e-4 (`vox_small_soma_D3`), below sigma_m/5 = 2.19e-3. (The lead's note of 0.0078 for the 32-direction subset I did not test.)
- Powder signals never fall below exp(-bD) beyond 1e-3 for any D=3 run. D, ts and b units are consistent (ts_ms = 0.001, D in um^2/ms, b in s/mm^2 for the columns, converted /1000 for the ECS term).

## 2. Comparison with the lead (step 2)

- `gates_production.json`: all gates agree with my numbers. G10 bound: 0 violations (same). G10 power z (lead 465.2, 538.1, 711.1, 1055.2) equals my per-protocol maxima once all four protocols' nine shells are included (465.22, 538.13, 711.08, 1055.25). G9 max abs diff (lead 0.004385, 0.007208, 0.002802, 0.004477) equals my maximum over all four protocols (0.004385, 0.007208, 0.002802, 0.004477); restricted to CDMD+C2 it is lower (0.0043, 0.0072, 0.0027, 0.0045). Lattice k_phys (10.0059, 29.9867, 60.0169) vs mine (10.00594, 29.98695, 60.01712): differences 2e-5 to 2e-4, below SE. G6 and G8 pass in my checks too. The lead's `all_pass` is false only because of G9, as I find.
- Fits: `stage2/out/fits/` had no `__CDMD__CDMD__primary.npz` for the six requested runs at my one check (the run was at item 189/760, order vox_sph_R4_D3). I therefore compared my fitter with the 12 CDMD primary files that existed (4 conv runs, rad_thick_l10, l160, small_soma, sph_R4; D2 and D3). For all D3 files, chi2_min, k quantiles, dchi2_k0 and jackknife SE agree with the lead to printed precision (e.g. conv_rad_thick_ts0p25: chi2 0.64299 vs 0.64299, dchi2_k0 41.247 vs 41.247, jk SE 0.0019 vs 0.0019). The lead's lnV is ln(V in pL): lnV_med and lnV_mean differ from mine by exactly 6.9078 = ln 1000 in every D3 file (e.g. 6.31037 vs -0.59739). This is a unit convention, not an error, but see M1. The D2 files differ (chi2, k, lnV) because the lead uses the alpha-scaled bank and I used the unscaled D3 bank; that is expected, not a discrepancy. `endpoints.json` does not exist. Lead's rows for the six requested runs were not available, so the E3 values, r values and jackknife SEs in section 1d are untested against the lead's output (only the fitter itself is validated, on other runs).

## 3. Findings

**Major**
- M1 (unit trap). The lead's fit files store ln V in pL (offset ln 1000 = 6.9078 from ln V in um^3). Any r = ln(V_app / V_true) computed against `V_um3` without this offset would be wrong by 6.9. `endpoints.py` and `endpoints.json` did not exist, so I could not verify; the lead should assert in the endpoint code that V_true is converted to pL, and check that E1 for the spheres is of order -0.1 to -0.6 and not of order 6.
- M2 (quantised median). Posterior-median ln V is a bank node: thick and thin radial cells share 6.3105 exactly, both capped twins 6.2321, in my fit and in the lead's conv files (-0.59739 for both thick conv runs). The V nodes are spaced 0.078 apart in ln V. Median-based E3 is therefore 0.078 (one node) in both thick and thin, whereas the mean gives 0.060 and 0.045. The jackknife SE of the median is zero-ish by construction. Report both, and use the mean (or interpolated quantile) when the endpoint SE is compared with 0.045. The E3 conclusion (blind, |E3| < 0.223) does not depend on this choice.
- M3 (G9 fails, as the lead has it). Signal differences of 4.3e-3 (thick) and 7.2e-3 (thin) exceed 2.19e-3 and are systematic; two-step extrapolation is not robust (p undetermined). The soma->process transfer criterion cannot be satisfied in principle (rate scales as ts^(-1/2)). Since the endpoint changes by only 0.003 in ln V between 1 and 0.25 us, G9 failure should be reported as a *signal-level* step bias with negligible endpoint impact, and the transfer-count criterion should be amended (it was preregistered; label the amendment as post-data).

**Minor**
- m1. Connected radial cells are underestimated by r = -1.11 (V_app about 0.33 V_cell) by my fitter, and the capped twins by -1.19. Spheres: R6 -0.26 (mean -0.28), match -0.09; R4 (from the lead's file and my fitter, 4.986 vs 5.591 true) about -0.60. Sphere r for R4 and R6 is outside +-0.223, so the E6 precondition (spheres accurate) likely fails for the small spheres and E1-E5 should be labelled conditional on fitter bias. This is a result, not an error; the model-discrepancy chi2 for sph_match is 26.5 > 16.9.
- m2. Locality threshold is only localised to (15, 30] um by the grid; the statement "locality distance 30 um" should be "between 15 and 30 um".
- m3. Locality at 30 um still shows a nonzero P_enc (CDMD pair 0: 0.0085, pair 1: 0.070) while |dS| is small; the encounter bound is valid but weak at large d (|dS| / 2 P_enc is far below 1), so it demonstrates absence of long-range coupling only through the actual dS values.
- m4. D=2 fits: lead uses the alpha-scaled bank; I did not reproduce them.

**Note**
- N1. Measured k_phys/k_Eq5 = 1.381-1.383, consistent with the previously quoted 1.382, though no factor was assumed.
- N2. Geometry (closed-form volumes), soma occupancy, b=0 normalisation, arithmetic-vs-powder angular check, lattice calibration and detailed balance all pass independent recomputation.
- N3. S(b=0) in the 8x32 table is exactly 1 for all runs; nothing wrong with `S_powder` normalisation.

## 4. What I could not check

- Lead's fits for the six requested runs (absent at the single check), so no direct comparison of r, E3 values or jackknife SE; only my fitter vs the lead's on twelve other CDMD primary files.
- `endpoints.json`, noise draws (rows 17+), non-primary variants (vi, De, amp, flat, density), C2 and crossed banks (the universal bank), D2 alpha-scaled fits.
- CPU/GPU parity, free-diffusion G2 and M2 sphere G3 against theory (not in my scope; I read the lead's results only).
- Whether the bank's V definition (Voronoi ownership volume, rhoV2x refit) matches the truth definition I used; I only checked units (pL vs um^3) and that the six jackknife SEs are small, not the bank's physical meaning.
- Walker-level sampling (RNG streams) and the interior of the simulator code.

## 5. Step 2 comparison (after lead completion)

Script: `stage2/audit/step2.py`, output `stage2/audit/step2_audit.json`. All 40 CDMD primary files were present. Lead lnV is ln(pL); I add ln 1000 before comparing.

**5.1 Six runs, CDMD D3, point fit and jackknife.** lnV_med, lnV_mean, chi2_min, k q2.5/50/97.5, dchi2_k0 and jackknife SE of lnV_mean agree with the lead for all six runs (differences 0.0 to printed precision, |diff| < 1e-5 on every field; chi2 differences < 1e-10). Lead jackknife row i equals my delete-batch-i posterior-mean ln V to 2.4e-14 (row ordering confirmed for CDMD).

**5.2 E3.** Lead mean est 0.060487 (thick), 0.044757 (thin); median/prereg est 0.078436 (both). Mine 0.060487, 0.044757, 0.078436. Agree. The lead's SE (0.0081 mean; 0.0078 prereg) is larger than my MC-only SE (0.0022) because it adds the G9 bias term (and grid term for the median); all calls "connectivity-blind" in both.

**5.3 E2 slope** (posterior-mean ln V_app on ln V_cell, l10..l160, delete-one-batch jackknife of the slope): mine -0.360661 +- 0.001541; lead -0.360661, se_mc 0.001541. Median-based beta: mine -0.333920, lead -0.333920. Agree to 1e-14. The slope is negative (V_app falls as ln V_cell rises): the lead's "outside all preregistered categories" call is a correct reading.

**5.4 Mechanism test (exploratory).**

| quantity | rad_thick_l40 mine / lead | small_soma mine / lead |
|---|---|---|
| f_p | 0.458902 / 0.458902 | 0.839675 / 0.839675 |
| mix lnV (pL) | -0.643555 / -0.643555 | -1.344403 / -1.344403 |
| cell lnV (pL) | -0.584543 / -0.584543 | -1.213888 / -1.213888 |
| cell - mix | 0.059011 / 0.059011 | 0.130515 / 0.130515 |
| mix chi2 | 1.388 / 1.388 | 6.041 / 6.041 |
| mix dchi2_k0 | 16.23 / 16.23 | 83.14 / 83.14 |
| mix k median | 3 / 3 | 6 / 6 |
| SE of cell - mix | 0.00184 (paired jackknife) / 0.00191 | 0.00367 / 0.00383 |

Point values agree exactly. SE differs by 4% (mine deletes batch i from all three runs together; the lead's is slightly larger, probably quadrature of independent jackknives). Immaterial, since the SEs are 0.002-0.004.

**5.5 Adversarial reading of `endpoints.py`.**
- Capped-twin truth: V_cmp = mean(`cell_volumes_um3`) is implemented as designed (count-mean over compartments: 7 for thick = 238.9 um^3, 13 for thin = 128.6 um^3; truth_ln_Vcell_over_Vcmp 1.946 and 2.565 match). Not an error, but a caution (minor): the capped-twin voxel signal samples walkers uniformly in space, so it is the volume-weighted mixture (sum V^2 / sum V = 548.3 um^3 thick, 518.9 thin). The fitted V_app of the capped twins (exp of mean ln V: 525 and 526 um^3; medians 508) sits close to the volume-weighted value, not the count-mean; so r_cap against the count-mean (+0.78) is large mostly because of the choice of comparator. Report r_cap against both, with the volume-weighted one flagged as the natural expectation. The design preregistered count-mean for mixtures, so keep it as the primary but state this.
- E8 paired jackknife: `jk_se(a[est][1:17] - b[est][1:17])` pairs row i of the CDMD file with row i of the C2 file. I verified that CDMD row i is exactly delete-batch-i. I did not refit C2 (not allowed to read fitlib; I did not load the C2 bank), so C2 row ordering is unverified, though the same code path writes both. Pairing is correct in principle. E8's `se` adds the G9 bias for junction cells and 2 x GRID_SD^2 for the median, a conservative choice.
- No wrong numbers found in 5.1-5.4. No blocker or major finding in step 2. M1 (unit trap) is not triggered in the sampled paths: E3, E2 and the mechanism values are differences, and the truth passes through `math.log(tv)` with `tv` in pL (V_cmp_pL, V_cell_pL are divided by 1000 at lines 151-157).
