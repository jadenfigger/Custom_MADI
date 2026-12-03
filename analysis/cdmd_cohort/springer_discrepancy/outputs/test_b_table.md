# Test B: sub-001 ses-01 part-real regional medians vs Springer MADI II

Medians over inclusion-mask voxels (brain & b0>0 & ADC<=1.5e-3). k_io in 1/s, rho in 1e6 cells/uL, V in pL. Blank = fit missing / not available. Springer caudate rho printed as 0.11 (probably 1.1).

## A8_all

| region | base k_io | base rho | base V | fits0 k_io | fits0 rho | fits0 V | fw k_io | fw rho | fw V | fits0fw k_io | fits0fw rho | fits0fw V | springer k_io | springer rho | springer V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cortical_GM | 61.7 | 1.1 | 0.762 | 80.9 | 0.0556 | 32.8 | 61.7 | 1.1 | 0.762 | 80.9 | 0.0556 | 32.8 | 6.6 | 0.11 | 6 |
| cerebral_WM | 24 | 1.15 | 0.546 | 92.5 | 0.0316 | 39.4 | 24 | 1.15 | 0.546 | 92.5 | 0.0316 | 39.4 | 22 | 0.69 | 0.91 |
| thalamus | 29.7 | 0.996 | 0.643 | 89.5 | 0.0322 | 37.7 | 29.7 | 0.996 | 0.643 | 89.5 | 0.0322 | 37.7 | 22 | 0.62 | 1.2 |
| caudate | 41 | 1.02 | 0.713 | 84.8 | 0.0405 | 35.2 | 41 | 1.02 | 0.713 | 84.8 | 0.0405 | 35.2 | 40 | 0.11 | 0.72 |
| putamen | 39 | 1.08 | 0.685 | 86.7 | 0.0345 | 36.3 | 39 | 1.08 | 0.685 | 86.7 | 0.0345 | 36.3 | 17 | 0.29 | 2.6 |
| hippocampus | 41.3 | 0.911 | 0.768 | 84.3 | 0.0405 | 34.7 | 41.3 | 0.911 | 0.768 | 84.3 | 0.0405 | 34.7 |  |  |  |

Secondary diagnostics (resid_norm = Bayes residual on S/S0 scale; resid_map = baseline MAP residual, same for all variants):

| region | base resid_norm | base resid_map | base s0_ratio | base fw_mass | base n_eff | fits0 resid_norm | fits0 resid_map | fits0 s0_ratio | fits0 fw_mass | fits0 n_eff | fw resid_norm | fw resid_map | fw s0_ratio | fw fw_mass | fw n_eff | fits0fw resid_norm | fits0fw resid_map | fits0fw s0_ratio | fits0fw fw_mass | fits0fw n_eff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cortical_GM | 0.000957 | 0.000705 |  |  | 7.62 | 0.0573 | 0.000705 | 13.2 |  | 2.57e+03 | 0.000957 | 0.000705 |  | 0 | 7.62 | 0.0573 | 0.000705 | 13.2 | 1.86e-08 | 2.57e+03 |
| cerebral_WM | 0.000963 | 0.000721 |  |  | 6.73 | 0.154 | 0.000721 | 17.8 |  | 1.4e+03 | 0.000963 | 0.000721 |  | 0 | 6.73 | 0.154 | 0.000721 | 17.8 | 4.67e-08 | 1.4e+03 |
| thalamus | 0.00103 | 0.00076 |  |  | 8.38 | 0.0956 | 0.00076 | 15.1 |  | 1.66e+03 | 0.00103 | 0.00076 |  | 0 | 8.38 | 0.0956 | 0.00076 | 15.1 | 3.42e-08 | 1.66e+03 |
| caudate | 0.000968 | 0.000713 |  |  | 7.46 | 0.0701 | 0.000713 | 14 |  | 2.1e+03 | 0.000968 | 0.000713 |  | 0 | 7.46 | 0.0701 | 0.000713 | 14 | 2.41e-08 | 2.1e+03 |
| putamen | 0.00116 | 0.000939 |  |  | 5.75 | 0.101 | 0.000939 | 16 |  | 1.91e+03 | 0.00116 | 0.000939 |  | 0 | 5.75 | 0.101 | 0.000939 | 16 | 2.77e-08 | 1.91e+03 |
| hippocampus | 0.00101 | 0.000726 |  |  | 9.99 | 0.0511 | 0.000726 | 12.3 |  | 2.18e+03 | 0.00101 | 0.000726 |  | 0 | 9.99 | 0.0511 | 0.000726 | 12.3 | 2.25e-08 | 2.18e+03 |

## A2_D49

| region | base k_io | base rho | base V | fits0 k_io | fits0 rho | fits0 V | fw k_io | fw rho | fw V | fits0fw k_io | fits0fw rho | fits0fw V | springer k_io | springer rho | springer V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cortical_GM | 59.7 | 2.49 | 1.05 | 73.8 | 0.625 | 15.3 | 59.7 | 2.49 | 1.05 | 73.8 | 0.625 | 15.3 | 6.6 | 0.11 | 6 |
| cerebral_WM | 29.9 | 2.97 | 0.454 | 75.8 | 0.362 | 21.1 | 29.9 | 2.97 | 0.454 | 75.8 | 0.362 | 21.1 | 22 | 0.69 | 0.91 |
| thalamus | 36.5 | 2.64 | 0.608 | 74.5 | 0.424 | 19.4 | 36.5 | 2.64 | 0.608 | 74.5 | 0.424 | 19.4 | 22 | 0.62 | 1.2 |
| caudate | 49 | 2.48 | 0.861 | 73.4 | 0.529 | 16.6 | 49 | 2.48 | 0.861 | 73.4 | 0.529 | 16.6 | 40 | 0.11 | 0.72 |
| putamen | 44.4 | 2.63 | 0.793 | 73.3 | 0.53 | 17 | 44.4 | 2.63 | 0.793 | 73.3 | 0.53 | 17 | 17 | 0.29 | 2.6 |
| hippocampus | 49.7 | 2.38 | 0.927 | 73.8 | 0.533 | 16.7 | 49.7 | 2.38 | 0.927 | 73.8 | 0.533 | 16.7 |  |  |  |

Secondary diagnostics (resid_norm = Bayes residual on S/S0 scale; resid_map = baseline MAP residual, same for all variants):

| region | base resid_norm | base resid_map | base s0_ratio | base fw_mass | base n_eff | fits0 resid_norm | fits0 resid_map | fits0 s0_ratio | fits0 fw_mass | fits0 n_eff | fw resid_norm | fw resid_map | fw s0_ratio | fw fw_mass | fw n_eff | fits0fw resid_norm | fits0fw resid_map | fits0fw s0_ratio | fits0fw fw_mass | fits0fw n_eff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cortical_GM | 0.000263 | 1.76e-05 |  |  | 178 | 0.00376 | 1.76e-05 | 19.3 |  | 7.49e+03 | 0.000263 | 1.76e-05 |  | 0 | 178 | 0.00376 | 1.76e-05 | 19.3 | 3.07e-09 | 7.49e+03 |
| cerebral_WM | 0.000287 | 2.14e-05 |  |  | 91.6 | 0.0222 | 2.14e-05 | 33.4 |  | 5e+03 | 0.000287 | 2.14e-05 |  | 0 | 91.6 | 0.0222 | 2.14e-05 | 33.4 | 4.71e-09 | 5e+03 |
| thalamus | 0.000294 | 2.29e-05 |  |  | 123 | 0.0107 | 2.29e-05 | 25.5 |  | 5.69e+03 | 0.000294 | 2.29e-05 |  | 0 | 123 | 0.0107 | 2.29e-05 | 25.5 | 4.24e-09 | 5.69e+03 |
| caudate | 0.000288 | 2.12e-05 |  |  | 158 | 0.00569 | 2.12e-05 | 21.1 |  | 6.97e+03 | 0.000288 | 2.12e-05 |  | 0 | 158 | 0.00569 | 2.12e-05 | 21.1 | 3.45e-09 | 6.97e+03 |
| putamen | 0.000293 | 3.22e-05 |  |  | 113 | 0.0084 | 3.22e-05 | 24.7 |  | 6.79e+03 | 0.000293 | 3.22e-05 |  | 0 | 113 | 0.0084 | 3.22e-05 | 24.7 | 3.57e-09 | 6.79e+03 |
| hippocampus | 0.000287 | 2.35e-05 |  |  | 203 | 0.00409 | 2.35e-05 | 18.2 |  | 6.9e+03 | 0.000287 | 2.35e-05 |  | 0 | 203 | 0.00409 | 2.35e-05 | 18.2 | 3.49e-09 | 6.9e+03 |
