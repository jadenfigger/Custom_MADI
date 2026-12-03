# sub-001 ses-01: CDMD Bayes fits at optimal sigma_m, regional summary (v2)

Fits: `<arm>_bayes_sigopt`, `--sigma-m 0.010934` for every arm (see `sigma_m_decision.json`); all other settings as in the earlier Bayes runs.

Voxels: brain mask, b0 > 0, FreeSurfer aparcaseg label in region, and ADC <= 1.5e-3 mm^2/s (ADC = ln(S0/S1500)/1500 from the delta=19 ms shell average; voxels with S1500 <= 0 are also excluded). Medians over voxels.

Units: k_io in 1/s, rho in 10^6 cells/uL, V in pL, v_i dimensionless (posterior mean of rho*V*1e-6).

## Table 1: estimates, cells are k_io / rho / V / v_i

| Region | N | A1_D19_bayes_sigopt | A2_D49_bayes_sigopt | A3_mixA_bayes_sigopt | A4_mixB_bayes_sigopt | A8_all_bayes_sigopt |
|---|---|---|---|---|---|---|
| Cortical GM | 48516 | 62 / 1.47 / 0.85 / 0.79 | 60 / 2.49 / 1.05 / 0.77 | 67 / 1.27 / 0.66 / 0.80 | 59 / 1.11 / 0.82 / 0.83 | 62 / 1.10 / 0.76 / 0.86 |
| Cerebral WM | 43419 | 61 / 3.72 / 0.27 / 0.66 | 30 / 2.97 / 0.45 / 0.63 | 26 / 1.30 / 0.47 / 0.58 | 25 / 1.16 / 0.56 / 0.65 | 24 / 1.15 / 0.55 / 0.62 |
| Thalamus | 1428 | 73 / 3.32 / 0.33 / 0.68 | 37 / 2.64 / 0.61 / 0.63 | 36 / 1.18 / 0.56 / 0.63 | 33 / 1.05 / 0.65 / 0.66 | 30 / 1.00 / 0.64 / 0.62 |
| Caudate | 776 | 73 / 2.39 / 0.51 / 0.73 | 49 / 2.48 / 0.86 / 0.71 | 55 / 1.21 / 0.64 / 0.75 | 51 / 1.11 / 0.73 / 0.76 | 41 / 1.02 / 0.71 / 0.74 |
| Putamen | 865 | 72 / 2.93 / 0.44 / 0.76 | 44 / 2.63 / 0.79 / 0.74 | 51 / 1.35 / 0.57 / 0.77 | 45 / 1.19 / 0.69 / 0.79 | 39 / 1.08 / 0.69 / 0.76 |
| Hippocampus | 880 | 77 / 2.38 / 0.48 / 0.68 | 50 / 2.38 / 0.93 / 0.67 | 56 / 1.13 / 0.67 / 0.70 | 53 / 1.03 / 0.76 / 0.72 | 41 / 0.91 / 0.77 / 0.70 |
| Cerebellar cortex | 12037 | 69 / 3.48 / 0.32 / 0.71 | 36 / 2.55 / 0.68 / 0.69 | 38 / 1.35 / 0.52 / 0.69 | 37 / 1.33 / 0.57 / 0.73 | 32 / 1.20 / 0.58 / 0.70 |
| Cerebellar WM | 2787 | 49 / 4.01 / 0.22 / 0.63 | 24 / 3.00 / 0.41 / 0.61 | 20 / 1.53 / 0.37 / 0.54 | 22 / 1.43 / 0.46 / 0.64 | 20 / 1.38 / 0.44 / 0.60 |
| Brainstem | 2452 | 51 / 4.02 / 0.22 / 0.60 | 25 / 3.07 / 0.39 / 0.59 | 20 / 1.42 / 0.39 / 0.52 | 22 / 1.30 / 0.48 / 0.61 | 19 / 1.25 / 0.47 / 0.56 |

## Table 2: relative posterior SD (median of SD / mean), cells are k_io / rho / V

| Region | N | A1_D19_bayes_sigopt | A2_D49_bayes_sigopt | A3_mixA_bayes_sigopt | A4_mixB_bayes_sigopt | A8_all_bayes_sigopt |
|---|---|---|---|---|---|---|
| Cortical GM | 48516 | 61% / 82% / 60% | 47% / 99% / 125% | 33% / 41% / 29% | 36% / 45% / 31% | 22% / 15% / 14% |
| Cerebral WM | 43419 | 44% / 65% / 61% | 35% / 85% / 88% | 23% / 14% / 20% | 22% / 16% / 14% | 10% / 8% / 9% |
| Thalamus | 1428 | 44% / 71% / 66% | 37% / 95% / 96% | 33% / 19% / 24% | 28% / 22% / 17% | 11% / 9% / 11% |
| Caudate | 776 | 50% / 81% / 64% | 42% / 99% / 108% | 35% / 35% / 27% | 35% / 38% / 24% | 17% / 12% / 12% |
| Putamen | 865 | 49% / 77% / 64% | 41% / 95% / 101% | 35% / 28% / 23% | 34% / 29% / 20% | 15% / 10% / 10% |
| Hippocampus | 880 | 45% / 80% / 68% | 42% / 102% / 114% | 37% / 41% / 31% | 38% / 44% / 28% | 18% / 14% / 13% |
| Cerebellar cortex | 12037 | 46% / 69% / 63% | 40% / 98% / 91% | 36% / 19% / 22% | 27% / 22% / 16% | 12% / 9% / 9% |
| Cerebellar WM | 2787 | 44% / 60% / 56% | 36% / 84% / 80% | 18% / 12% / 18% | 18% / 13% / 13% | 8% / 7% / 9% |
| Brainstem | 2452 | 42% / 60% / 57% | 32% / 82% / 81% | 18% / 13% / 19% | 19% / 13% / 13% | 9% / 7% / 9% |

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
| Cortical GM | 49144 | 62 / 1.09 / 0.76 / 0.86 | 62 / 1.10 / 0.76 / 0.86 |
| Cerebral WM | 43654 | 24 / 1.15 / 0.55 / 0.62 | 24 / 1.15 / 0.55 / 0.62 |
