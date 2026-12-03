# cdmd sub-001: multi-Delta MADI arm comparison

## What was run

16 fits (8 arms x {MAP, Bayes}) of `scripts/fit_data.py --fit` on the shell-averaged,
real-valued DWI of sub-001/ses-01 (two acquisitions, Delta = 19 and 49 ms, delta = 8 ms),
against `data/libraries/madi_cdmd_d8_D19-49.npz` (18,820 entries, 2 (delta, Delta) pairs,
b = 0, 1500, 2300, 2400, 3450, 4250, 4750, 6000, 6750, 9850). `fit_data.py` has no option to
restrict the fitted (delta, Delta, b) triples, so `run_arms.py` writes one subset NIfTI per arm
and Delta (volume 0 = the shared b0 mean, plus the selected shells) to
`data/subjects/cdmd/derivatives/madi-prep/sub-001/ses-01/dwi/arms/`. Fits are in
`data/subjects/cdmd/derivatives/madi-fits/sub-001/ses-01/<arm>_<method>/` together with the exact
`command.txt`, `driver_stdout_stderr.log` and `timing.json`.

| Arm | Delta=19 ms shells (b) | Delta=49 ms shells (b) | n |
|---|---|---|---|
| A1_D19 | 2400, 4750, 6000 | - | 3 |
| A2_D49 | - | 2300, 4250, 6750 | 3 |
| A3_mixA | 2400, 6000 | 4250 | 3 |
| A4_mixB | 4750 | 2300, 6750 | 3 |
| A5_both_matched | 2400, 4750, 6000 | 2300, 4250, 6750 | 6 |
| A6_D19_all | 1500, 2400, 3450, 4750, 6000 | - | 5 |
| A7_D49_all | - | 2300, 4250, 6750, 9850 | 4 |
| A8_all | 1500, 2400, 3450, 4750, 6000 | 2300, 4250, 6750, 9850 | 9 |

## Fixed settings (identical in every fit)

- Real-valued data, brain mask (187,195 voxels), fixed S0 = the b0 volume (no `--fit-s0`), no `--avg-s0`.
- `--direction-scheme prescanner_averaged`, no b-vectors; `--device cpu`; `--voxel-chunk` default (2000).
- Linear residual (no `--log_space`), vi limits 0.40-0.99 (defaults), no `--include-free-water`, no Rician correction.
- Bayes: `--method bayes --sigma-m 0.007` (fixed; no `--target-n-eff`). MAP: `--method map`.
- Regions: FreeSurfer aparc+aseg in DWI space, restricted to the brain mask
  (cortical GM 1000-1035 and 2000-2035; cerebral WM 2, 41; thalamus 10, 49; caudate 11, 50; putamen 12, 51; hippocampus 17, 53).
- Quick-look slice: axial z = 69 (most thalamus voxels).
- Edge fractions use the candidate library (v_i 0.40-0.99, no free water): lower/upper edge values
  k_io (0.0, 130.0), rho (9950.664543978408, 9999558.125000007), V (0.04115639359814209, 91.60494969671221), v_i (0.400244875, 0.98665475). A voxel counts as "at an edge" if its estimate equals the edge value (rtol 1e-6).
  Bayes posterior means are off-grid, so this fraction is near 0 by construction for Bayes.

## Key numbers: cortical_GM (medians over voxels; relSD = median posterior SD / posterior mean, Bayes)

N voxels = 49162. Units: k_io 1/s, rho cells/uL, V pL.

| arm | MAP kio | MAP rho | MAP V | MAP vi | Bayes kio | Bayes rho | Bayes V | Bayes vi | relSD kio | relSD rho | relSD V |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1_D19 | 23 | 7.2e+05 | 0.955 | 0.775 | 59.3 | 1.19e+06 | 0.898 | 0.809 | 0.62 | 0.663 | 0.5 |
| A2_D49 | 50 | 1.39e+06 | 0.596 | 0.752 | 57.9 | 2.47e+06 | 1.02 | 0.773 | 0.41 | 0.977 | 1.14 |
| A3_mixA | 60 | 1.12e+06 | 0.697 | 0.868 | 65.6 | 1.18e+06 | 0.689 | 0.831 | 0.262 | 0.183 | 0.181 |
| A4_mixB | 55 | 1e+06 | 0.815 | 0.855 | 58.6 | 1.04e+06 | 0.823 | 0.844 | 0.273 | 0.209 | 0.169 |
| A5_both_matched | 60 | 1e+06 | 0.815 | 0.868 | 64 | 1.09e+06 | 0.765 | 0.866 | 0.198 | 0.121 | 0.1 |
| A6_D19_all | 27 | 7.2e+05 | 1.12 | 0.778 | 57.4 | 1.04e+06 | 0.927 | 0.826 | 0.586 | 0.548 | 0.449 |
| A7_D49_all | 60 | 1.73e+06 | 0.435 | 0.718 | 57.4 | 2.59e+06 | 0.791 | 0.749 | 0.329 | 0.89 | 1.02 |
| A8_all | 55 | 1e+06 | 0.815 | 0.855 | 57.7 | 1.06e+06 | 0.771 | 0.858 | 0.134 | 0.089 | 0.084 |

## Key numbers: cerebral_WM (medians over voxels; relSD = median posterior SD / posterior mean, Bayes)

N voxels = 43654. Units: k_io 1/s, rho cells/uL, V pL.

| arm | MAP kio | MAP rho | MAP V | MAP vi | Bayes kio | Bayes rho | Bayes V | Bayes vi | relSD kio | relSD rho | relSD V |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1_D19 | 70 | 3.34e+06 | 0.198 | 0.643 | 60.8 | 3.76e+06 | 0.256 | 0.656 | 0.411 | 0.634 | 0.578 |
| A2_D49 | 35 | 2.99e+06 | 0.232 | 0.631 | 31.4 | 3.22e+06 | 0.374 | 0.631 | 0.261 | 0.776 | 0.823 |
| A3_mixA | 24 | 1.25e+06 | 0.435 | 0.541 | 24.5 | 1.27e+06 | 0.453 | 0.56 | 0.121 | 0.0869 | 0.127 |
| A4_mixB | 24 | 1.12e+06 | 0.595 | 0.634 | 24.5 | 1.14e+06 | 0.565 | 0.647 | 0.136 | 0.0968 | 0.089 |
| A5_both_matched | 24 | 1.12e+06 | 0.509 | 0.634 | 24.4 | 1.16e+06 | 0.53 | 0.623 | 0.0929 | 0.0577 | 0.0736 |
| A6_D19_all | 70 | 3.34e+06 | 0.198 | 0.659 | 65.3 | 4.06e+06 | 0.229 | 0.671 | 0.266 | 0.54 | 0.536 |
| A7_D49_all | 35 | 3.73e+06 | 0.169 | 0.62 | 33.3 | 3.94e+06 | 0.237 | 0.62 | 0.156 | 0.612 | 0.663 |
| A8_all | 24 | 1.12e+06 | 0.509 | 0.634 | 23.8 | 1.13e+06 | 0.541 | 0.624 | 0.0481 | 0.049 | 0.0606 |

## Key numbers: thalamus (medians over voxels; relSD = median posterior SD / posterior mean, Bayes)

N voxels = 1456. Units: k_io 1/s, rho cells/uL, V pL.

| arm | MAP kio | MAP rho | MAP V | MAP vi | Bayes kio | Bayes rho | Bayes V | Bayes vi | relSD kio | relSD rho | relSD V |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1_D19 | 90 | 3.34e+06 | 0.198 | 0.641 | 74.9 | 3.36e+06 | 0.309 | 0.67 | 0.406 | 0.681 | 0.619 |
| A2_D49 | 45 | 2.68e+06 | 0.232 | 0.602 | 38.1 | 2.84e+06 | 0.497 | 0.619 | 0.283 | 0.869 | 0.91 |
| A3_mixA | 29 | 1.12e+06 | 0.509 | 0.568 | 31.2 | 1.12e+06 | 0.541 | 0.582 | 0.162 | 0.105 | 0.151 |
| A4_mixB | 29 | 1e+06 | 0.697 | 0.634 | 31.1 | 1.01e+06 | 0.656 | 0.646 | 0.163 | 0.126 | 0.105 |
| A5_both_matched | 30 | 1e+06 | 0.595 | 0.624 | 31 | 1.03e+06 | 0.633 | 0.633 | 0.101 | 0.0688 | 0.0805 |
| A6_D19_all | 80 | 2.4e+06 | 0.232 | 0.641 | 76.4 | 3.35e+06 | 0.291 | 0.655 | 0.295 | 0.607 | 0.585 |
| A7_D49_all | 45 | 4.64e+06 | 0.124 | 0.583 | 41.2 | 3.84e+06 | 0.258 | 0.598 | 0.15 | 0.646 | 0.747 |
| A8_all | 28 | 1e+06 | 0.646 | 0.595 | 29.1 | 9.89e+05 | 0.647 | 0.612 | 0.0683 | 0.0548 | 0.0709 |

## Files

- `region_summary.csv`, `delta_consistency.csv`: full tables (all regions / pairs / parameters, both methods).
- `region_summary_s0pos.csv`, `delta_consistency_s0pos.csv`: same, restricted to voxels with b0 > 0 (see caveats).
- `quicklook_map.png`, `quicklook_bayes.png`: axial slice, one row per arm, shared color limits per parameter
  (2nd-98th percentile of A8_all within the mask, per method).
- `runtime_memory.csv`: wall time and peak process-tree RSS per fit.

## Caveats

- Shell noise is not identical: b = 1500 and b = 2300 average 32 directions, all other shells 64. A single
  `--sigma-m 0.007` is applied to every column and every arm.
- b = 2300 and b = 2400 are interpolated library columns just below the validated window of the library.
- Fraction of voxels whose shared b0 is <= 0 (real-valued data): cortical_GM 0.0%, cerebral_WM 0.0%, thalamus 0.0%, caudate 0.0%, putamen 0.0%, hippocampus 0.0%, all_mask 3.5%. Such voxels get S0 clamped to 1e-10 by the
  fitter, so S/S0 is meaningless there (MAP residuals up to ~1e23) and their estimates are not informative. These
  voxels are identical across arms, so they do not bias the arm comparison, but they are included in the main
  CSVs (per the plan); the `_s0pos` CSVs exclude them.
- `fit_data.py` does not write a posterior SD map for v_i (the CPU fitter returns `vi_std` but it is not saved), so
  v_i SD and relative SD are NaN in the CSVs. Bayes `vi_map` is the posterior mean of rho*V*1e-6.
- Bayes k_io relative SD is only defined where the posterior mean k_io > 0.
- MAP `residual_map` is the fixed-S0 squared residual of the selected entry; Bayes `residual` is the posterior-weighted mean residual.
