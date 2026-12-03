# X1: WAND multi-Delta run (executor report, 12 Nov 2026)

## Commands run (repository root)
1. `gzip -t` on all 8 NIfTI files; re-downloads via curl (see Fixes).
2. `PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/multi_run_prep.py wand sub-01187 > analysis/post_abstract_strategy/work/prep_wand_sub-01187.log 2>&1` (exit 0, 18 s)
3. `PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/multi_run_prep.py wand sub-00395 > analysis/post_abstract_strategy/work/prep_wand_sub-00395.log 2>&1` (exit 0, 16 s)
4. `PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/wand_test.py sub-00395 sub-01187 > analysis/post_abstract_strategy/work/wand_test.log 2>&1` (exit 0). Only RuntimeWarnings (divide by zero in log, from zero-valued class medians) were printed; they are filtered out below.

## Fixes made
None. multi_run_prep.py and wand_test.py ran unmodified. Shell keys matched: stored shells are (18.0, 2200.0) etc., and the bval-derived nominal b values (2200/4400, 4000/8000, 5800/11600, 7750/15500) and JSON t_bdel (strings "18","30","42","55") parsed correctly.

## File integrity
All 8 NIfTI files pass `gzip -t`. Sizes: sub-00395 AxCaliber1..4 = 42476444, 40155488, 39019341, 38413033 (match expected). sub-01187 AxCaliber1..4 = 41269920, 39514118, 38636776, 38154223 (no expected sizes given). All .bval/.bvec/.json present and non-empty.
Re-downloaded (truncated first): sub-00395 AxCaliber3 (ok on attempt 2), sub-00395 AxCaliber2 (ok on attempt 3), sub-01187 AxCaliber1-4 (all ok within 1-3 attempts, final files verified). A background curl job started before this run was also writing sub-01187 files concurrently; I stopped my own download loop before the second writer finished, and the final gzip tests pass on all files.

## Shells and volumes
Both subjects: 8 shells as expected (Delta 18: 2200, 4400; 30: 4000, 8000; 42: 5800, 11600; 55: 7750, 15500), 30 directions per shell, 6 b0 per series.

## Verbatim output (wand_test.log; RuntimeWarning lines removed, otherwise unchanged)


=== sub-00395: shells [(np.float64(18.0), np.float64(2200.0)), (np.float64(18.0), np.float64(4400.0)), (np.float64(30.0), np.float64(4000.0)), (np.float64(30.0), np.float64(8000.0)), (np.float64(42.0), np.float64(5800.0)), (np.float64(42.0), np.float64(11600.0)), (np.float64(55.0), np.float64(7750.0)), (np.float64(55.0), np.float64(15500.0))]; shifts (mm) [0.0, 2.93, 7.55, 9.97]; 137650 mask voxels ===
   per-volume sigma: half-split of D18 b2200, median in mask 0.0527; CSF floor estimate (relative to CSF b0) 0.0194 from 3903 voxels

=== sub-01187: shells [(np.float64(18.0), np.float64(2200.0)), (np.float64(18.0), np.float64(4400.0)), (np.float64(30.0), np.float64(4000.0)), (np.float64(30.0), np.float64(8000.0)), (np.float64(42.0), np.float64(5800.0)), (np.float64(42.0), np.float64(11600.0)), (np.float64(55.0), np.float64(7750.0)), (np.float64(55.0), np.float64(15500.0))]; shifts (mm) [0.0, 0.55, 0.43, 0.61]; 103226 mask voxels ===
   per-volume sigma: half-split of D18 b2200, median in mask 0.0459; CSF floor estimate (relative to CSF b0) 0.0109 from 8273 voxels

=== class-median signals and power-law exponents nu (S ~ t^-nu at fixed b) ===
      sub                            sigma correction  n_vox  D18b2200  D18b4400  D30b4000  D30b8000  D42b5800  D42b11600  D55b7750  D55b15500  nu_18to30_b4000  nu_30to42_b5800  nu_30to55_b7750  nu_42to55_b7750
sub-00395               sigma as estimated 2nd-moment  48164    0.2204    0.0816    0.0874    0.0000    0.0328     0.0000    0.0000     0.0000           0.1970             -inf              NaN              NaN
sub-00395               sigma as estimated  rice-mean  48164    0.2203    0.0835    0.0883    0.0000    0.0327     0.0000    0.0000     0.0000           0.2117             -inf              NaN              NaN
sub-00395               sigma as estimated       none  48164    0.2263    0.1010    0.1043    0.0572    0.0678     0.0499    0.0564     0.0465           0.2022           0.4474           0.0815           0.2857
sub-00395 sigma x0.8 (anisotropy-deflated) 2nd-moment  52062    0.2166    0.0834    0.0889    0.0261    0.0445     0.0117    0.0246     0.0000           0.1915           0.3933           0.2131           0.5123
sub-00395 sigma x0.8 (anisotropy-deflated)  rice-mean  52062    0.2154    0.0833    0.0880    0.0243    0.0432     0.0052    0.0226     0.0000           0.2081           0.3666           0.2370          -0.2118
sub-00395 sigma x0.8 (anisotropy-deflated)       none  52062    0.2195    0.0948    0.0987    0.0536    0.0637     0.0475    0.0527     0.0444           0.1988           0.4507           0.0842           0.3212
sub-01187               sigma as estimated 2nd-moment  29216    0.2230    0.0841    0.0917    0.0000    0.0379     0.0000    0.0000     0.0000           0.1584             -inf              NaN              NaN
sub-01187               sigma as estimated  rice-mean  29216    0.2234    0.0864    0.0933    0.0000    0.0391     0.0000    0.0000     0.0000           0.1698             -inf              NaN              NaN
sub-01187               sigma as estimated       none  29216    0.2280    0.0998    0.1052    0.0527    0.0658     0.0435    0.0517     0.0404           0.1718           0.4407           0.0969           0.3580
sub-01187 sigma x0.8 (anisotropy-deflated) 2nd-moment  30665    0.2182    0.0846    0.0913    0.0246    0.0447     0.0000    0.0236     0.0000           0.1695           0.3428           0.1913             -inf
sub-01187 sigma x0.8 (anisotropy-deflated)  rice-mean  30665    0.2175    0.0850    0.0911    0.0238    0.0443     0.0000    0.0221     0.0000           0.1774           0.3267           0.2493             -inf
sub-01187 sigma x0.8 (anisotropy-deflated)       none  30665    0.2207    0.0937    0.0991    0.0489    0.0607     0.0407    0.0480     0.0382           0.1741           0.4793           0.0977           0.3538

=== library fits by subset of diffusion times (class median; sigma as estimated) ===

--- correction 2nd-moment, a=1 ---
      sub                          fit  t_geo   kio   rho     V    vi  amp   chi2
sub-00395             all 7 (b<=11600) 28.725 130.0 2.834 0.318 0.900  1.0  9.274
sub-00395              Delta 18+30 (4) 20.819 130.0 2.682 0.344 0.922  1.0  7.276
sub-00395           Delta 30+42+55 (5) 38.172 130.0 8.483 0.083 0.708  1.0  7.258
sub-00395              Delta 18+42 (4) 24.929 130.0 2.682 0.344 0.922  1.0  1.522
sub-00395              Delta 30+55 (3) 38.172 130.0 6.106 0.124 0.755  1.0  6.623
sub-00395 no b>8000: 18+30+42lo+55 (6) 28.725 130.0 2.682 0.344 0.922  1.0  8.496
sub-01187             all 7 (b<=11600) 28.725 130.0 2.682 0.344 0.922  1.0 10.242
sub-01187              Delta 18+30 (4) 20.819 130.0 2.682 0.344 0.922  1.0  7.859
sub-01187           Delta 30+42+55 (5) 38.172 130.0 8.031 0.090 0.725  1.0  8.291
sub-01187              Delta 18+42 (4) 24.929 130.0 2.682 0.344 0.922  1.0  1.800
sub-01187              Delta 30+55 (3) 38.172 130.0 8.031 0.090 0.725  1.0  7.308
sub-01187 no b>8000: 18+30+42lo+55 (6) 28.725 130.0 2.682 0.344 0.922  1.0  9.408

--- correction 2nd-moment, a free ---
      sub                          fit  t_geo   kio    rho     V    vi   amp   chi2
sub-00395             all 7 (b<=11600) 28.725 130.0  2.540 0.344 0.873 1.174  8.877
sub-00395              Delta 18+30 (4) 20.819 125.0  1.828 0.509 0.930 1.233  6.873
sub-00395           Delta 30+42+55 (5) 38.172 130.0 10.000 0.071 0.713 0.897  7.115
sub-00395              Delta 18+42 (4) 24.929 130.0  1.731 0.550 0.953 1.215  1.170
sub-00395              Delta 30+55 (3) 38.172  85.0  0.106 9.340 0.985 1.250  3.848
sub-00395 no b>8000: 18+30+42lo+55 (6) 28.725 130.0  2.276 0.402 0.915 1.146  8.027
sub-01187             all 7 (b<=11600) 28.725 130.0  2.994 0.294 0.879 1.061 10.018
sub-01187              Delta 18+30 (4) 20.819 130.0  1.731 0.550 0.953 1.234  7.531
sub-01187           Delta 30+42+55 (5) 38.172 130.0  8.961 0.083 0.748 0.882  8.176
sub-01187              Delta 18+42 (4) 24.929 130.0  1.731 0.550 0.953 1.236  1.374
sub-01187              Delta 30+55 (3) 38.172  85.0  0.106 9.340 0.985 1.250  5.534
sub-01187 no b>8000: 18+30+42lo+55 (6) 28.725 130.0  2.155 0.435 0.937 1.131  9.208

--- correction rice-mean, a=1 ---
      sub                          fit  t_geo   kio    rho     V    vi  amp   chi2
sub-00395             all 7 (b<=11600) 28.725 130.0  4.394 0.183 0.805  1.0  9.189
sub-00395              Delta 18+30 (4) 20.819 130.0  2.682 0.344 0.922  1.0  7.154
sub-00395           Delta 30+42+55 (5) 38.172 130.0  8.031 0.090 0.725  1.0  7.349
sub-00395              Delta 18+42 (4) 24.929 130.0  2.682 0.344 0.922  1.0  1.288
sub-00395              Delta 30+55 (3) 38.172 130.0  6.106 0.124 0.755  1.0  6.772
sub-00395 no b>8000: 18+30+42lo+55 (6) 28.725 130.0  2.682 0.344 0.922  1.0  8.373
sub-01187             all 7 (b<=11600) 28.725 130.0  2.682 0.344 0.922  1.0 10.554
sub-01187              Delta 18+30 (4) 20.819 130.0  2.682 0.344 0.922  1.0  8.020
sub-01187           Delta 30+42+55 (5) 38.172 130.0 10.000 0.071 0.713  1.0  8.604
sub-01187              Delta 18+42 (4) 24.929 125.0  2.682 0.344 0.922  1.0  1.751
sub-01187              Delta 30+55 (3) 38.172 130.0  8.031 0.090 0.725  1.0  7.556
sub-01187 no b>8000: 18+30+42lo+55 (6) 28.725 130.0  2.682 0.344 0.922  1.0  9.720

--- correction rice-mean, a free ---
      sub                          fit  t_geo   kio    rho     V    vi   amp   chi2
sub-00395             all 7 (b<=11600) 28.725 130.0  2.994 0.294 0.879 1.044  8.796
sub-00395              Delta 18+30 (4) 20.819 130.0  2.276 0.402 0.915 1.151  6.959
sub-00395           Delta 30+42+55 (5) 38.172 130.0 10.000 0.071 0.713 0.905  7.242
sub-00395              Delta 18+42 (4) 24.929 130.0  2.155 0.435 0.937 1.115  1.090
sub-00395              Delta 30+55 (3) 38.172  85.0  0.106 9.340 0.985 1.250  4.187
sub-00395 no b>8000: 18+30+42lo+55 (6) 28.725 130.0  2.276 0.402 0.915 1.150  8.058
sub-01187             all 7 (b<=11600) 28.725 130.0  2.994 0.294 0.879 1.068 10.261
sub-01187              Delta 18+30 (4) 20.819 130.0  2.155 0.435 0.937 1.137  7.717
sub-01187           Delta 30+42+55 (5) 38.172 130.0  8.961 0.083 0.748 0.899  8.525
sub-01187              Delta 18+42 (4) 24.929 125.0  2.155 0.435 0.937 1.092  1.475
sub-01187              Delta 30+55 (3) 38.172  85.0  0.106 9.340 0.985 1.250  6.192
sub-01187 no b>8000: 18+30+42lo+55 (6) 28.725 130.0  2.682 0.344 0.922 1.025  9.397

--- fitted V (pL) by subset; tracking predicts V(18+30)/V(30+42+55) ~ (20.8/38.2)^1.5 = 0.40 ---
fit                                         all 7 (b<=11600)  Delta 18+30 (4)  Delta 30+42+55 (5)  Delta 18+42 (4)  Delta 30+55 (3)  no b>8000: 18+30+42lo+55 (6)
sub       sigma                                                                                                                                                  
sub-00395 sigma as estimated                           0.318            0.344               0.083            0.344            0.124                         0.344
          sigma x0.8 (anisotropy-deflated)             0.470            0.470               1.209            0.550            1.209                         0.697
sub-01187 sigma as estimated                           0.344            0.344               0.090            0.344            0.090                         0.344
          sigma x0.8 (anisotropy-deflated)             0.470            0.470               0.083            0.470            1.209                         0.550

## Other numbers requested
Class voxels (2nd-moment, sigma as estimated): sub-00395 48164; sub-01187 29216. Mask voxels: sub-00395 137650; sub-01187 103226.
Registration shifts (mm, runs AxCaliber1..4): sub-00395 [0.00, 2.93, 7.55, 9.97]; sub-01187 [0.00, 0.55, 0.43, 0.61].

## Sanity checks
- Monotonic decrease with b within each Delta, "none" row: yes for both subjects (sub-00395: 0.2263 > 0.1010; 0.1043 > 0.0572; 0.0678 > 0.0499; 0.0564 > 0.0465. sub-01187: 0.2280 > 0.0998; 0.1052 > 0.0527; 0.0658 > 0.0435; 0.0517 > 0.0404). Not monotonic in the 2nd-moment and rice-mean rows: their Delta 30 b8000, Delta 42 b11600, Delta 55 b7750 and b15500 values are exactly 0.0000 for sub-01187 and for sub-00395 in several rows; the 2nd-moment noise correction sqrt(<M^2> - 2 sigma^2) clips to zero where the signal is below the sigma-based floor.
- Highest b (Delta 55, b 15500), "none" row vs sigma x1.25: sub-00395 0.0465 vs 1.25 x 0.0527 = 0.0659 (below); sub-01187 0.0404 vs 1.25 x 0.0459 = 0.0574 (below). So the highest-b signal is at or below the noise floor, as the brief anticipated.
- Noise estimates disagree: per-volume sigma from the odd/even half-split is 0.0527 (sub-00395) and 0.0459 (sub-01187), but the CSF floor estimate is 0.0194 and 0.0109. The script's own docstring says the half-split is inflated by anisotropy; the gap is about 2.5-4x. This drives the zeros above.
- Registration shifts for sub-00395 grow to 7.55 and 9.97 mm for runs 3 and 4 (sub-01187: under 0.7 mm). Not checked whether this is real subject motion or a registration failure; the data are raw (no motion correction beyond this rigid step).
- Library fits: every a=1 fit (2nd-moment and rice-mean, all six subsets, both subjects) returns k_io = 130 (the upper edge of the library k_io grid, 0-130 s^-1), except sub-01187 rice-mean "Delta 18+42" (k_io 125.0), so k_io is bounded, not located. Some a-free fits sit at extreme rho/V values (for example the Delta 30+55 fit with rho 0.106, V 9.34 pL; the Delta 30+42+55 fit with rho 10.0, V 0.071 pL); these are not checked against the library grid limits. Fitted V in the "sigma x0.8" block also jumps between 0.083 and 1.209 pL across subsets.
- Nothing is NaN in the printed fit or signal tables. NaN and -inf appear only in the exponent columns where a class median is zero (nu_30to42, nu_30to55, nu_42to55 for the 2nd-moment row, and the "x0.8" rice-mean nu_42to55 = -0.2118, a negative exponent).
- Voxel counts (48164 and 29216 class voxels) are non-zero; no absurd values in b0 or the mask.
