# sub-001 ses-01: CDMD Bayes fits at optimal sigma_m, regional summary (v2), OLD library (madi_dense_universal.npz; sub-library madi_cdmd_d8_D19-49_oldlib.npz)

Fits: `<arm>_bayes_sigopt_oldlib`, `--sigma-m 0.010934` for every arm (see `sigma_m_decision.json`); all other settings as in the earlier Bayes runs.

Voxels: brain mask, b0 > 0, FreeSurfer aparcaseg label in region, and ADC <= 1.5e-3 mm^2/s (ADC = ln(S0/S1500)/1500 from the delta=19 ms shell average; voxels with S1500 <= 0 are also excluded). Medians over voxels.

Units: k_io in 1/s, rho in 10^6 cells/uL, V in pL, v_i dimensionless (posterior mean of rho*V*1e-6).

## Table 1: estimates, cells are k_io / rho / V / v_i

| Region | N | A1_D19_bayes_sigopt_oldlib | A2_D49_bayes_sigopt_oldlib | A3_mixA_bayes_sigopt_oldlib | A4_mixB_bayes_sigopt_oldlib | A8_all_bayes_sigopt_oldlib |
|---|---|---|---|---|---|---|
| Cortical GM | 48516 | 43 / 1.04 / 0.92 / 0.76 | 43 / 1.14 / 1.34 / 0.78 | 51 / 1.23 / 0.65 / 0.77 | 44 / 1.04 / 0.83 / 0.81 | 46 / 1.07 / 0.76 / 0.84 |
| Cerebral WM | 43419 | 35 / 1.81 / 0.38 / 0.61 | 21 / 1.35 / 0.62 / 0.61 | 23 / 1.34 / 0.45 / 0.57 | 22 / 1.19 / 0.53 / 0.62 | 21 / 1.18 / 0.51 / 0.59 |
| Thalamus | 1428 | 47 / 1.68 / 0.46 / 0.65 | 27 / 1.18 / 0.80 / 0.61 | 31 / 1.20 / 0.54 / 0.62 | 30 / 1.08 / 0.62 / 0.64 | 26 / 1.03 / 0.60 / 0.59 |
| Caudate | 776 | 49 / 1.41 / 0.62 / 0.72 | 37 / 1.12 / 1.08 / 0.72 | 45 / 1.19 / 0.63 / 0.73 | 41 / 1.08 / 0.71 / 0.75 | 37 / 1.04 / 0.70 / 0.72 |
| Putamen | 865 | 47 / 1.57 / 0.56 / 0.75 | 34 / 1.20 / 1.01 / 0.76 | 42 / 1.34 / 0.56 / 0.75 | 38 / 1.18 / 0.68 / 0.79 | 35 / 1.10 / 0.65 / 0.74 |
| Hippocampus | 880 | 53 / 1.40 / 0.60 / 0.67 | 38 / 1.09 / 1.13 / 0.68 | 46 / 1.12 / 0.65 / 0.68 | 44 / 1.02 / 0.74 / 0.71 | 37 / 0.92 / 0.75 / 0.67 |
| Cerebellar cortex | 12037 | 42 / 1.75 / 0.44 / 0.69 | 27 / 1.12 / 0.89 / 0.69 | 32 / 1.37 / 0.51 / 0.68 | 34 / 1.36 / 0.54 / 0.72 | 29 / 1.23 / 0.55 / 0.67 |
| Cerebellar WM | 2787 | 25 / 1.95 / 0.31 / 0.55 | 17 / 1.38 / 0.54 / 0.58 | 17 / 1.58 / 0.35 / 0.53 | 19 / 1.48 / 0.42 / 0.61 | 17 / 1.43 / 0.41 / 0.57 |
| Brainstem | 2452 | 27 / 1.95 / 0.31 / 0.54 | 18 / 1.39 / 0.53 / 0.56 | 17 / 1.47 / 0.36 / 0.51 | 19 / 1.35 / 0.44 / 0.58 | 16 / 1.31 / 0.43 / 0.54 |

## Table 2: relative posterior SD (median of SD / mean), cells are k_io / rho / V

| Region | N | A1_D19_bayes_sigopt_oldlib | A2_D49_bayes_sigopt_oldlib | A3_mixA_bayes_sigopt_oldlib | A4_mixB_bayes_sigopt_oldlib | A8_all_bayes_sigopt_oldlib |
|---|---|---|---|---|---|---|
| Cortical GM | 48516 | 61% / 50% / 43% | 49% / 67% / 94% | 26% / 27% / 27% | 29% / 33% / 29% | 16% / 14% / 15% |
| Cerebral WM | 43419 | 49% / 34% / 33% | 36% / 53% / 58% | 21% / 14% / 21% | 22% / 16% / 15% | 10% / 8% / 10% |
| Thalamus | 1428 | 49% / 39% / 40% | 38% / 61% / 68% | 28% / 19% / 26% | 28% / 21% / 18% | 12% / 9% / 12% |
| Caudate | 776 | 51% / 46% / 44% | 43% / 65% / 83% | 28% / 25% / 26% | 28% / 28% / 23% | 14% / 11% / 13% |
| Putamen | 865 | 51% / 42% / 40% | 43% / 60% / 74% | 27% / 21% / 24% | 25% / 23% / 20% | 13% / 10% / 12% |
| Hippocampus | 880 | 48% / 46% / 48% | 43% / 67% / 87% | 31% / 28% / 30% | 32% / 33% / 27% | 16% / 13% / 15% |
| Cerebellar cortex | 12037 | 49% / 36% / 35% | 40% / 61% / 62% | 26% / 16% / 22% | 25% / 20% / 18% | 12% / 9% / 11% |
| Cerebellar WM | 2787 | 49% / 29% / 28% | 38% / 50% / 50% | 19% / 13% / 19% | 19% / 13% / 14% | 9% / 7% / 10% |
| Brainstem | 2452 | 46% / 30% / 29% | 34% / 50% / 51% | 19% / 14% / 20% | 20% / 14% / 14% | 9% / 8% / 10% |

Regions omitted for fewer than 300 voxels after exclusion: none.

Ventricles/CSF row dropped: 6332 of 6560 in-mask ventricle/CSF voxels (96.5%) are excluded by the b0/ADC criterion; the remaining 228 are not tabulated.

## Exclusion fractions

| Region | voxels in mask | excluded total (b0<=0 / ADC>1.5e-3) | fraction excluded |
|---|---|---|---|
| Cortical GM | 49162 | 646 (18 / 628) | 1.3% |
| Cerebral WM | 43654 | 235 (0 / 235) | 0.5% |
| Ventricles/CSF | 6560 | 6332 (0 / 6332) | 96.5% |
| Thalamus | 1456 | 28 (0 / 28) | 1.9% |
| Caudate | 799 | 23 (0 / 23) | 2.9% |
| Putamen | 865 | 0 (0 / 0) | 0.0% |
| Hippocampus | 924 | 44 (0 / 44) | 4.8% |
| Cerebellar cortex | 12556 | 519 (16 / 503) | 4.1% |
| Cerebellar WM | 2811 | 24 (0 / 24) | 0.9% |
| Brainstem | 2544 | 92 (0 / 92) | 3.6% |

## Sensitivity: A8_all_bayes_sigopt GM and WM medians without the ADC exclusion (mask and b0 > 0 only)

| Region | N (no ADC excl.) | k_io / rho / V / v_i, no ADC exclusion | same, with ADC exclusion |
|---|---|---|---|
| Cortical GM | 49144 | 46 / 1.07 / 0.76 / 0.84 | 46 / 1.07 / 0.76 / 0.84 |
| Cerebral WM | 43654 | 21 / 1.18 / 0.51 / 0.59 | 21 / 1.18 / 0.51 / 0.59 |
