# OLD library (madi_dense_universal.npz) vs remediated library, CDMD sub-001 ses-01

Old fits: `<arm>_bayes_sigopt_oldlib` / `A8_all_map_oldlib` against `data/libraries/madi_cdmd_d8_D19-49_oldlib.npz` (same pairs, b-targets, log-PCHIP, accept-b-min 2500; Bayes weights = d_rho*dV*dk_io, uniform in physical rho, V, k_io). New fits: `<arm>_bayes_sigopt` / `A8_all_map` against `data/libraries/madi_cdmd_d8_D19-49.npz` (remediated). All other fit settings identical (sigma_m 0.010934, fixed S0, linear residual, default v_i limits 0.40-0.99, no free water, cpu, prescanner_averaged). Old grid: rho 1e5-3e6, V 0.19-9 pL, k_io 1-100 /s, v_i 0.40-0.95 (library limit).

Voxels: brain mask, b0 > 0, ADC <= 1.5e-3, FreeSurfer label in region (identical exclusion to `slide_table_v2.md`). Medians over voxels.

## 1. Estimates, old vs new (cells: old / new (old/new))

### A8_all (Bayes, sigma_m 0.010934): cells are old / new (old/new ratio)

| Region | N | k_io (1/s) | rho (10^6/uL) | V (pL) | v_i |
|---|---|---|---|---|---|
| Cortical GM | 48516 | 46 / 62 (0.74) | 1.07 / 1.10 (0.98) | 0.76 / 0.76 (1.00) | 0.84 / 0.86 (0.98) |
| Cerebral WM | 43419 | 21 / 24 (0.86) | 1.18 / 1.15 (1.03) | 0.51 / 0.55 (0.93) | 0.59 / 0.62 (0.95) |
| Thalamus | 1428 | 26 / 30 (0.87) | 1.03 / 1.00 (1.03) | 0.60 / 0.64 (0.94) | 0.59 / 0.62 (0.96) |
| Caudate | 776 | 37 / 41 (0.89) | 1.04 / 1.02 (1.02) | 0.70 / 0.71 (0.98) | 0.72 / 0.74 (0.97) |
| Putamen | 865 | 35 / 39 (0.90) | 1.10 / 1.08 (1.02) | 0.65 / 0.69 (0.95) | 0.74 / 0.76 (0.98) |
| Hippocampus | 880 | 37 / 41 (0.89) | 0.92 / 0.91 (1.01) | 0.75 / 0.77 (0.97) | 0.67 / 0.70 (0.96) |
| Cerebellar cortex | 12037 | 29 / 32 (0.89) | 1.23 / 1.20 (1.03) | 0.55 / 0.58 (0.94) | 0.67 / 0.70 (0.96) |
| Cerebellar WM | 2787 | 17 / 20 (0.85) | 1.43 / 1.38 (1.04) | 0.41 / 0.44 (0.91) | 0.57 / 0.60 (0.96) |
| Brainstem | 2452 | 16 / 19 (0.85) | 1.31 / 1.25 (1.05) | 0.43 / 0.47 (0.92) | 0.54 / 0.56 (0.96) |

### A1_D19 (Bayes, sigma_m 0.010934): cells are old / new (old/new ratio)

| Region | N | k_io (1/s) | rho (10^6/uL) | V (pL) | v_i |
|---|---|---|---|---|---|
| Cortical GM | 48516 | 43 / 62 (0.69) | 1.04 / 1.47 (0.70) | 0.92 / 0.85 (1.08) | 0.76 / 0.79 (0.97) |
| Cerebral WM | 43419 | 35 / 61 (0.57) | 1.81 / 3.72 (0.49) | 0.38 / 0.27 (1.41) | 0.61 / 0.66 (0.93) |

### A2_D49 (Bayes, sigma_m 0.010934): cells are old / new (old/new ratio)

| Region | N | k_io (1/s) | rho (10^6/uL) | V (pL) | v_i |
|---|---|---|---|---|---|
| Cortical GM | 48516 | 43 / 60 (0.72) | 1.14 / 2.49 (0.46) | 1.34 / 1.05 (1.28) | 0.78 / 0.77 (1.02) |
| Cerebral WM | 43419 | 21 / 30 (0.72) | 1.35 / 2.97 (0.45) | 0.62 / 0.45 (1.37) | 0.61 / 0.63 (0.97) |

## 2. Residual comparison, A8 MAP (3a)

RMS per degree of freedom = sqrt(residual_map / 6) (residual_map = SSE over the 9 data columns; 6 dof = 9 - 3 parameters). 'fraction old SSE < new SSE' is over voxels in the region (strictly lower SSE with the old library).

| Region | N | median RMS/dof, old lib | median RMS/dof, new lib | ratio old/new | fraction old SSE < new SSE | fraction tied |
|---|---|---|---|---|---|---|
| Cortical GM | 48516 | 0.01083 | 0.01084 | 0.999 | 0.582 | 0.000 |
| Cerebral WM | 43419 | 0.01005 | 0.01096 | 0.917 | 0.865 | 0.000 |
| Thalamus | 1428 | 0.01049 | 0.01125 | 0.933 | 0.886 | 0.000 |
| Caudate | 776 | 0.01021 | 0.01090 | 0.936 | 0.744 | 0.000 |
| Putamen | 865 | 0.01155 | 0.01251 | 0.923 | 0.916 | 0.000 |
| Hippocampus | 880 | 0.01049 | 0.01100 | 0.954 | 0.732 | 0.000 |

## 3. Clamped-region exposure, A8 (3b): fraction of voxels with v_i > 0.78

MAP = v_i of the selected library entry; Bayes = posterior mean v_i (`vi_map`).

| Region | N | MAP v_i > 0.78, old lib | Bayes mean v_i > 0.78, old lib | MAP v_i > 0.78, new lib | Bayes mean v_i > 0.78, new lib |
|---|---|---|---|---|---|
| Cortical GM | 48516 | 0.551 | 0.665 | 0.625 | 0.686 |
| Cerebral WM | 43419 | 0.106 | 0.158 | 0.139 | 0.164 |

## 4. Edge railing of the old library (3c)

Bayes posterior means within 5% of the old grid min / max (cells: low edge / high edge). Definition A, as a fraction of the grid range (rho: <= 1.1450e5 / >= 2.9550e6; V: <= 0.6405 / >= 8.5495; k_io: <= 5.95 / >= 95.05):

| Region | Arm | k_io low / high | rho low / high | V low / high |
|---|---|---|---|---|
| Cortical GM | A1_D19 | 1.1% / 0.0% | 0.0% / 0.1% | 26.0% / 0.0% |
| Cortical GM | A2_D49 | 0.3% / 0.0% | 0.0% / 0.0% | 2.0% / 0.0% |
| Cortical GM | A3_mixA | 0.1% / 0.0% | 0.1% / 0.1% | 45.2% / 0.0% |
| Cortical GM | A4_mixB | 0.1% / 0.0% | 0.0% / 0.1% | 18.1% / 0.0% |
| Cortical GM | A8_all | 0.1% / 0.0% | 0.0% / 0.3% | 22.7% / 0.0% |
| Cerebral WM | A1_D19 | 0.2% / 0.0% | 0.0% / 0.0% | 86.9% / 0.0% |
| Cerebral WM | A2_D49 | 0.0% / 0.0% | 0.0% / 0.0% | 51.7% / 0.0% |
| Cerebral WM | A3_mixA | 0.0% / 0.0% | 0.0% / 0.0% | 87.5% / 0.0% |
| Cerebral WM | A4_mixB | 0.0% / 0.0% | 0.0% / 0.0% | 74.5% / 0.0% |
| Cerebral WM | A8_all | 0.0% / 0.0% | 0.0% / 0.0% | 79.4% / 0.0% |

Definition B, relative to the edge value (rho: <= 1.05e5 / >= 2.85e6; V: <= 0.1995 / >= 8.55; k_io: <= 1.05 / >= 95):

| Region | Arm | k_io low / high | rho low / high | V low / high |
|---|---|---|---|---|
| Cortical GM | A1_D19 | 0.1% / 0.0% | 0.0% / 0.1% | 0.3% / 0.0% |
| Cortical GM | A2_D49 | 0.1% / 0.0% | 0.0% / 0.0% | 0.1% / 0.0% |
| Cortical GM | A3_mixA | 0.0% / 0.0% | 0.0% / 0.1% | 0.2% / 0.0% |
| Cortical GM | A4_mixB | 0.1% / 0.0% | 0.0% / 0.1% | 0.1% / 0.0% |
| Cortical GM | A8_all | 0.1% / 0.0% | 0.0% / 0.3% | 0.1% / 0.0% |
| Cerebral WM | A1_D19 | 0.0% / 0.0% | 0.0% / 0.0% | 0.1% / 0.0% |
| Cerebral WM | A2_D49 | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| Cerebral WM | A3_mixA | 0.0% / 0.0% | 0.0% / 0.0% | 0.1% / 0.0% |
| Cerebral WM | A4_mixB | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| Cerebral WM | A8_all | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |

A8 MAP picks exactly at an old-grid edge (old-library fit):

| Region | N | k_io = 1 / = 100 | rho = 1e5 / = 3e6 | V = 0.19 / = 9 |
|---|---|---|---|---|
| Cortical GM | 48516 | 0.1% / 0.5% | 0.0% / 0.8% | 0.0% / 0.0% |
| Cerebral WM | 43419 | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |

Context: new-library posterior-mean rho above the old rho max (3e6):

| Region | Arm | fraction new-library posterior-mean rho > 3e6 |
|---|---|---|
| Cortical GM | A1_D19 | 17.0% |
| Cortical GM | A2_D49 | 20.3% |
| Cortical GM | A3_mixA | 5.0% |
| Cortical GM | A4_mixB | 0.4% |
| Cortical GM | A8_all | 2.1% |
| Cerebral WM | A1_D19 | 82.7% |
| Cerebral WM | A2_D49 | 46.5% |
| Cerebral WM | A3_mixA | 1.2% |
| Cerebral WM | A4_mixB | 0.0% |
| Cerebral WM | A8_all | 0.1% |

## 5. Sensitivity in the clean region, A8 Bayes (3d)

Medians of posterior means. The two `vi078` rows restrict both libraries to v_i <= 0.78 (the new-library row also rho <= 3e6); the unrestricted rows repeat the earlier fits for reference.

| Region | N | Fit | k_io | rho (10^6/uL) | V (pL) | v_i | rel SD k_io / rho / V |
|---|---|---|---|---|---|---|---|
| Cortical GM | 48516 | old lib, vi 0.40-0.95 (unrestricted) | 45.9 | 1.071 | 0.759 | 0.842 | 16% / 14% / 15% |
| Cortical GM | 48516 | old lib, --vi-max 0.78 | 40.5 | 1.043 | 0.708 | 0.747 | 13% / 12% / 12% |
| Cortical GM | 48516 | new lib, --vi-max 0.78 --rho-max 3e6 | 41.6 | 1.030 | 0.720 | 0.753 | 12% / 11% / 11% |
| Cortical GM | 48516 | new lib, unrestricted (vi <= 0.99) | 61.7 | 1.098 | 0.762 | 0.860 | 22% / 15% / 14% |
| Cerebral WM | 43419 | old lib, vi 0.40-0.95 (unrestricted) | 20.6 | 1.183 | 0.509 | 0.595 | 10% / 8% / 10% |
| Cerebral WM | 43419 | old lib, --vi-max 0.78 | 20.6 | 1.179 | 0.506 | 0.595 | 10% / 8% / 10% |
| Cerebral WM | 43419 | new lib, --vi-max 0.78 --rho-max 3e6 | 23.8 | 1.127 | 0.546 | 0.623 | 9% / 7% / 9% |
| Cerebral WM | 43419 | new lib, unrestricted (vi <= 0.99) | 24.0 | 1.147 | 0.546 | 0.623 | 10% / 8% / 9% |
| Thalamus | 1428 | old lib, vi 0.40-0.95 (unrestricted) | 25.9 | 1.028 | 0.604 | 0.591 | 12% / 9% / 12% |
| Thalamus | 1428 | old lib, --vi-max 0.78 | 25.9 | 1.025 | 0.599 | 0.591 | 12% / 9% / 11% |
| Thalamus | 1428 | new lib, --vi-max 0.78 --rho-max 3e6 | 29.5 | 0.996 | 0.645 | 0.618 | 11% / 8% / 10% |
| Thalamus | 1428 | new lib, unrestricted (vi <= 0.99) | 29.7 | 0.996 | 0.643 | 0.618 | 11% / 9% / 11% |
