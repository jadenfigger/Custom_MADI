# CDMD cohort: multi-Δ MADI analysis report

_Generated 2026-10-17 09:10 by `analysis/cdmd_cohort/scripts/run_analysis.py` (regenerated on every run)._

**Included:** 324 finished fits (270 Bayes, 54 MAP) in 54 session x part combinations (21 part-real, 33 magnitude) from 26 subjects; 7 subjects with both sessions; maximum test-retest pairs per cell: 7. Cohort target: 26 subjects (ses-01), 7 rescans, 14 with part-real data.

Interim results while fits are incomplete should not be interpreted; N is shown in every table.

## Methods summary

- **Data (sessions):** 33 sessions verified (26 subjects, ses-01, plus 7 same-day rescans, sub-001..007 ses-02). Part-real data exist for sub-001..014 ses-01 and all 7 ses-02 (21 session-parts); magnitude data for all 33 sessions. Demographics are available only as a group summary (26 healthy adults, 22-72 y, 17 F / 9 M; Tian et al. 2022, Sci Data 9:7); per-subject age and sex are not public, so no age or sex correlations were computed.
- **Data:** MGH Connectome Diffusion Microstructure Dataset (26 healthy adults, 3T Connectome, δ = 8 ms, Δ = 19 and 49 ms, 9 b-shells 1500-9850 s/mm²). sub-001..026 ses-01; sub-001..007 ses-02 (same-day rescan after repositioning). Part-real (phase-corrected real-valued) data for sub-001..014, magnitude for all. `main` = part-real where available else magnitude (labelled).
- **Fits:** `scripts/fit_data.py --fit`, library `madi_cdmd_d8_D19-49.npz`, shell-averaged data (prescanner-averaged directions), fixed S0, linear residual, no free water, no Rician. Arms with matched 3 shells: A1 Δ19 {2400, 4750, 6000}; A2 Δ49 {2300, 4250, 6750}; A3 mixed (Δ19 {2400, 6000} + Δ49 {4250}); A4 mixed (Δ19 {4750} + Δ49 {2300, 6750}); A8 all 9 shells. Bayes with global σ_m = 0.010934 (decision recorded by the coordinator); MAP of A8 provided for residuals. Only fits with `timing.json` returncode 0 are used.
- **Voxels:** brain mask, b0 > 0, ADC ≤ 1.5e-3 mm²/s (ADC = ln(S0/S1500)/1500 from the part's Δ19 shell average; S1500 ≤ 0 excluded), and FreeSurfer aparc+aseg region (cortical GM 1000-1035/2000-2035; cerebral WM 2/41; thalamus 10/49; caudate 11/50; putamen 12/51; hippocampus 17/53; cerebellar cortex 8/47; cerebellar WM 7/46; brainstem 16). Voxel-level summary statistic: median per region and session (Bayes posterior means; v_i = posterior mean of ρV·1e-6). Units: k_io s⁻¹, ρ 10⁶ cells/µL, V pL, v_i unitless.
- **Statistics:** between-subject mean, SD and CV of regional medians (ses-01, one value per subject). Test-retest (ses-01 vs ses-02): within-subject CV wCV = sqrt(mean(s²/m²)) with s² = (x1−x2)²/2, m = pair mean; ICC(3,1) (two-way mixed, consistency, single measure; own implementation, cross-checked against pingouin ICC3 on every cell); 95% bootstrap CIs over subjects (2000 resamples, fixed seed, only for ≥ 4 pairs). Real vs magnitude: paired relative difference (mag − real)/real, ses-01 only, plus Bland-Altman bias and 95% limits of agreement. Voxelwise: rigid registration (dipy, mutual information) of ses-02 to ses-01, Pearson r, wCV and ICC(3,1) across voxels per region.
- **σ_m:** ALL Bayes fits (every session, both parts) use the single global σ_m = 0.010934 (decision recorded by the coordinator; = sub-001 part-real tissue-residual σ). The per-session σ_m rule (`outputs/sigma/sigma_summary.csv`) is reported but **not used** for the fits. Over 54 session x part entries, the median tissue MAP residual / noise-implied σ ratio is 1.61 (range 1.11-1.85) and the per-session σ_m ranges 0.00695-0.01326 (global/session = 0.82-1.57). Per-session σ_m (residual/noise ratio): sub-001 ses-01 mag: 0.01105 (1.65); sub-001 ses-01 real: 0.01093 (1.67); sub-001 ses-02 mag: 0.00755 (1.50); sub-001 ses-02 real: 0.00739 (1.38); sub-002 ses-01 mag: 0.01073 (1.68); sub-002 ses-01 real: 0.00972 (1.56); sub-002 ses-02 mag: 0.01091 (1.60); sub-002 ses-02 real: 0.01030 (1.56); sub-003 ses-01 mag: 0.01136 (1.77); sub-003 ses-01 real: 0.01075 (1.71); sub-003 ses-02 mag: 0.01157 (1.62); sub-003 ses-02 real: 0.00695 (1.48); sub-004 ses-01 mag: 0.00749 (1.45); sub-004 ses-01 real: 0.00738 (1.31); sub-004 ses-02 mag: 0.00901 (1.26); sub-004 ses-02 real: 0.00887 (1.16); sub-005 ses-01 mag: 0.01214 (1.72); sub-005 ses-01 real: 0.01099 (1.60); sub-005 ses-02 mag: 0.01075 (1.69); sub-005 ses-02 real: 0.00968 (1.56); sub-006 ses-01 mag: 0.00837 (1.49); sub-006 ses-01 real: 0.00818 (1.36); sub-006 ses-02 mag: 0.01132 (1.66); sub-006 ses-02 real: 0.01066 (1.60); sub-007 ses-01 mag: 0.01089 (1.65); sub-007 ses-01 real: 0.00999 (1.56); sub-007 ses-02 mag: 0.01101 (1.60); sub-007 ses-02 real: 0.01021 (1.52); sub-008 ses-01 mag: 0.01326 (1.65); sub-008 ses-01 real: 0.00781 (1.37); sub-009 ses-01 mag: 0.01268 (1.64); sub-009 ses-01 real: 0.01142 (1.51); sub-010 ses-01 mag: 0.01098 (1.72); sub-010 ses-01 real: 0.00993 (1.60); sub-011 ses-01 mag: 0.01147 (1.85); sub-011 ses-01 real: 0.01072 (1.78); sub-012 ses-01 mag: 0.00882 (1.22); sub-012 ses-01 real: 0.00866 (1.11); sub-013 ses-01 mag: 0.01182 (1.68); sub-013 ses-01 real: 0.01124 (1.64); sub-014 ses-01 mag: 0.01121 (1.80); sub-014 ses-01 real: 0.01051 (1.72); sub-015 ses-01 mag: 0.01157 (1.73); sub-016 ses-01 mag: 0.01259 (1.59); sub-017 ses-01 mag: 0.01057 (1.21); sub-018 ses-01 mag: 0.01236 (1.61); sub-019 ses-01 mag: 0.01145 (1.68); sub-020 ses-01 mag: 0.01170 (1.73); sub-021 ses-01 mag: 0.01117 (1.69); sub-022 ses-01 mag: 0.01138 (1.64); sub-023 ses-01 mag: 0.01267 (1.68); sub-024 ses-01 mag: 0.01167 (1.61); sub-025 ses-01 mag: 0.01045 (1.52); sub-026 ses-01 mag: 0.01097 (1.68).
- **Validation:** validation vs slide_table_v2.csv: 180 arm x region x parameter cells, max relative error of medians 4.40e-06, max |N voxel difference| 0, max |relSD difference| 4.70e-06.

## Cohort summary (ses-01, Bayes)

Primary set for absolute values and between-subject statistics: **part-real subjects only (`real_only`, n = 14)**. Magnitude data are biased relative to part-real (k_io about 21-35% lower in GM / deep GM, see the real-vs-magnitude section), so the pooled `main` set (part-real for sub-001..014 + magnitude for sub-015..026) mixes a data-type bias into between-subject statistics: it is kept in the CSVs only (pooled, not recommended). `mag_all` (all 26 magnitude sessions) is the homogeneous secondary set.

### Part-real subjects (real_only, n = 14)

**k_io** (1/s), mean ± SD across subjects (N); CV = SD/mean in `intersubject.csv`

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM | 60.2 ± 2.23 (N=14) | 62.2 ± 2.65 (N=14) | 69.2 ± 2.7 (N=14) | 62.1 ± 1.46 (N=14) | 68.6 ± 5.23 (N=14) |
| Cerebral WM | 57 ± 1.92 (N=14) | 27.2 ± 1.31 (N=14) | 23.1 ± 1.83 (N=14) | 23.4 ± 1.03 (N=14) | 22.3 ± 1.32 (N=14) |
| Thalamus | 71.2 ± 1.91 (N=14) | 36.1 ± 1.42 (N=14) | 35.9 ± 3.36 (N=14) | 31.8 ± 1.99 (N=14) | 30 ± 1.84 (N=14) |
| Caudate | 67.7 ± 2.85 (N=14) | 55.8 ± 3.46 (N=14) | 66.9 ± 4.97 (N=14) | 57.4 ± 3.18 (N=14) | 59.3 ± 9.58 (N=14) |
| Putamen | 71.6 ± 0.789 (N=14) | 46.8 ± 3.47 (N=14) | 55.9 ± 5.06 (N=14) | 47.4 ± 5.71 (N=14) | 44.7 ± 5.67 (N=14) |
| Hippocampus | 76.1 ± 1.15 (N=14) | 50.5 ± 1.61 (N=14) | 59.8 ± 3.26 (N=14) | 52 ± 3.43 (N=14) | 44.2 ± 3.14 (N=14) |
| Cerebellar cortex | 69.2 ± 1.1 (N=14) | 36.1 ± 1.14 (N=14) | 44.8 ± 4.78 (N=14) | 39.4 ± 1.36 (N=14) | 34.5 ± 1.67 (N=14) |
| Cerebellar WM | 47.4 ± 1.36 (N=14) | 24 ± 0.761 (N=14) | 20.3 ± 1.32 (N=14) | 22.1 ± 0.632 (N=14) | 20.2 ± 0.883 (N=14) |
| Brainstem | 52 ± 1.85 (N=14) | 25.4 ± 0.822 (N=14) | 21 ± 1.2 (N=14) | 22.3 ± 1.05 (N=14) | 20.2 ± 0.966 (N=14) |

**rho** (1e6 cells/uL), mean ± SD across subjects (N); CV = SD/mean in `intersubject.csv`

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM | 1.28 ± 0.106 (N=14) | 2.54 ± 0.0651 (N=14) | 1.29 ± 0.0568 (N=14) | 1.09 ± 0.0323 (N=14) | 1.15 ± 0.0499 (N=14) |
| Cerebral WM | 3.78 ± 0.0443 (N=14) | 2.95 ± 0.0345 (N=14) | 1.33 ± 0.0353 (N=14) | 1.23 ± 0.0393 (N=14) | 1.2 ± 0.0351 (N=14) |
| Thalamus | 3.43 ± 0.119 (N=14) | 2.69 ± 0.0738 (N=14) | 1.26 ± 0.06 (N=14) | 1.09 ± 0.0445 (N=14) | 1.08 ± 0.0498 (N=14) |
| Caudate | 1.9 ± 0.227 (N=14) | 2.56 ± 0.0555 (N=14) | 1.45 ± 0.124 (N=14) | 1.16 ± 0.0462 (N=14) | 1.21 ± 0.0885 (N=14) |
| Putamen | 2.72 ± 0.247 (N=14) | 2.63 ± 0.065 (N=14) | 1.41 ± 0.0624 (N=14) | 1.18 ± 0.0617 (N=14) | 1.17 ± 0.0563 (N=14) |
| Hippocampus | 2.32 ± 0.137 (N=14) | 2.39 ± 0.0363 (N=14) | 1.23 ± 0.0736 (N=14) | 1.03 ± 0.0679 (N=14) | 0.963 ± 0.0518 (N=14) |
| Cerebellar cortex | 3.54 ± 0.0513 (N=14) | 2.65 ± 0.0618 (N=14) | 1.56 ± 0.144 (N=14) | 1.49 ± 0.0946 (N=14) | 1.38 ± 0.114 (N=14) |
| Cerebellar WM | 4.05 ± 0.0427 (N=14) | 3.08 ± 0.0938 (N=14) | 1.68 ± 0.0867 (N=14) | 1.56 ± 0.0697 (N=14) | 1.51 ± 0.0761 (N=14) |
| Brainstem | 4.03 ± 0.0664 (N=14) | 3.07 ± 0.096 (N=14) | 1.49 ± 0.0439 (N=14) | 1.35 ± 0.0496 (N=14) | 1.31 ± 0.0492 (N=14) |

**V** (pL), mean ± SD across subjects (N); CV = SD/mean in `intersubject.csv`

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM | 0.96 ± 0.0661 (N=14) | 1.1 ± 0.0228 (N=14) | 0.681 ± 0.0219 (N=14) | 0.854 ± 0.0292 (N=14) | 0.757 ± 0.0196 (N=14) |
| Cerebral WM | 0.254 ± 0.00789 (N=14) | 0.441 ± 0.0117 (N=14) | 0.441 ± 0.0146 (N=14) | 0.529 ± 0.0163 (N=14) | 0.519 ± 0.0142 (N=14) |
| Thalamus | 0.313 ± 0.0198 (N=14) | 0.585 ± 0.0423 (N=14) | 0.52 ± 0.0293 (N=14) | 0.624 ± 0.0296 (N=14) | 0.619 ± 0.0248 (N=14) |
| Caudate | 0.691 ± 0.0834 (N=14) | 0.945 ± 0.0457 (N=14) | 0.601 ± 0.031 (N=14) | 0.763 ± 0.0293 (N=14) | 0.701 ± 0.0179 (N=14) |
| Putamen | 0.477 ± 0.051 (N=14) | 0.831 ± 0.0785 (N=14) | 0.576 ± 0.0276 (N=14) | 0.711 ± 0.0293 (N=14) | 0.687 ± 0.0257 (N=14) |
| Hippocampus | 0.512 ± 0.0366 (N=14) | 0.947 ± 0.0464 (N=14) | 0.635 ± 0.0246 (N=14) | 0.761 ± 0.0301 (N=14) | 0.755 ± 0.026 (N=14) |
| Cerebellar cortex | 0.339 ± 0.0111 (N=14) | 0.7 ± 0.0206 (N=14) | 0.51 ± 0.0229 (N=14) | 0.547 ± 0.0222 (N=14) | 0.558 ± 0.0255 (N=14) |
| Cerebellar WM | 0.228 ± 0.00913 (N=14) | 0.42 ± 0.0172 (N=14) | 0.371 ± 0.0116 (N=14) | 0.448 ± 0.0143 (N=14) | 0.437 ± 0.0125 (N=14) |
| Brainstem | 0.219 ± 0.0107 (N=14) | 0.392 ± 0.0235 (N=14) | 0.385 ± 0.0162 (N=14) | 0.472 ± 0.0144 (N=14) | 0.46 ± 0.0137 (N=14) |

**v_i** (-), mean ± SD across subjects (N); CV = SD/mean in `intersubject.csv`

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM | 0.797 ± 0.00766 (N=14) | 0.778 ± 0.0119 (N=14) | 0.82 ± 0.00834 (N=14) | 0.844 ± 0.0109 (N=14) | 0.885 ± 0.0223 (N=14) |
| Cerebral WM | 0.652 ± 0.00929 (N=14) | 0.622 ± 0.0102 (N=14) | 0.57 ± 0.0134 (N=14) | 0.642 ± 0.0117 (N=14) | 0.621 ± 0.0147 (N=14) |
| Thalamus | 0.674 ± 0.0172 (N=14) | 0.629 ± 0.0155 (N=14) | 0.627 ± 0.0254 (N=14) | 0.657 ± 0.0198 (N=14) | 0.642 ± 0.0219 (N=14) |
| Caudate | 0.789 ± 0.0224 (N=14) | 0.772 ± 0.0278 (N=14) | 0.821 ± 0.027 (N=14) | 0.83 ± 0.0311 (N=14) | 0.858 ± 0.052 (N=14) |
| Putamen | 0.773 ± 0.0166 (N=14) | 0.754 ± 0.025 (N=14) | 0.796 ± 0.0273 (N=14) | 0.804 ± 0.0337 (N=14) | 0.804 ± 0.0387 (N=14) |
| Hippocampus | 0.701 ± 0.0185 (N=14) | 0.684 ± 0.0197 (N=14) | 0.718 ± 0.025 (N=14) | 0.727 ± 0.0239 (N=14) | 0.718 ± 0.0259 (N=14) |
| Cerebellar cortex | 0.773 ± 0.0299 (N=14) | 0.742 ± 0.0268 (N=14) | 0.78 ± 0.0446 (N=14) | 0.789 ± 0.0259 (N=14) | 0.77 ± 0.0331 (N=14) |
| Cerebellar WM | 0.67 ± 0.0258 (N=14) | 0.66 ± 0.0239 (N=14) | 0.599 ± 0.0328 (N=14) | 0.686 ± 0.0245 (N=14) | 0.65 ± 0.027 (N=14) |
| Brainstem | 0.616 ± 0.0187 (N=14) | 0.599 ± 0.0168 (N=14) | 0.54 ± 0.0206 (N=14) | 0.615 ± 0.0207 (N=14) | 0.581 ± 0.0145 (N=14) |

A8 **MAP** (part-real, ses-01):

| region | k_io | rho | V | v_i |
|---|---|---|---|---|
| Cortical GM | 62.9 ± 5.79 (N=14) | 1.08 ± 0.0577 (N=14) | 0.748 ± 0.0608 (N=14) | 0.891 ± 0.0301 (N=14) |
| Cerebral WM | 22.3 ± 1.44 (N=14) | 1.19 ± 0.0661 (N=14) | 0.509 ± 9.13e-05 (N=14) | 0.621 ± 0.0189 (N=14) |
| Thalamus | 28.9 ± 2.02 (N=14) | 1.06 ± 0.0603 (N=14) | 0.617 ± 0.0432 (N=14) | 0.634 ± 0.0263 (N=14) |
| Caudate | 53.2 ± 8.23 (N=14) | 1.17 ± 0.0937 (N=14) | 0.697 ± 3.01e-05 (N=14) | 0.848 ± 0.0602 (N=14) |
| Putamen | 41.8 ± 4.64 (N=14) | 1.15 ± 0.0767 (N=14) | 0.689 ± 0.0271 (N=14) | 0.789 ± 0.0403 (N=14) |
| Hippocampus | 41.4 ± 2.34 (N=14) | 0.934 ± 0.0642 (N=14) | 0.739 ± 0.0589 (N=14) | 0.701 ± 0.0297 (N=14) |
| Cerebellar cortex | 32.5 ± 2.59 (N=14) | 1.34 ± 0.123 (N=14) | 0.558 ± 0.0443 (N=14) | 0.759 ± 0.0332 (N=14) |
| Cerebellar WM | 20.2 ± 0.975 (N=14) | 1.5 ± 0.0753 (N=14) | 0.435 ± 9.55e-05 (N=14) | 0.651 ± 0.027 (N=14) |
| Brainstem | 20.1 ± 1.03 (N=14) | 1.31 ± 0.0742 (N=14) | 0.456 ± 0.0346 (N=14) | 0.58 ± 0.015 (N=14) |

### All magnitude sessions (mag_all, n = 26)

**k_io** (1/s), mean ± SD across subjects (N); CV = SD/mean in `intersubject.csv`

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM | 68.6 ± 1.92 (N=26) | 52.9 ± 2.18 (N=26) | 61.8 ± 2.61 (N=26) | 52.2 ± 2 (N=26) | 51.9 ± 4.83 (N=26) |
| Cerebral WM | 53.9 ± 2.13 (N=26) | 25.5 ± 1.07 (N=26) | 21.2 ± 1.45 (N=26) | 21.5 ± 0.845 (N=26) | 20.4 ± 0.999 (N=26) |
| Thalamus | 59.3 ± 3.54 (N=26) | 28.8 ± 1.89 (N=26) | 24.7 ± 2.17 (N=26) | 22.5 ± 1.69 (N=26) | 22 ± 1.84 (N=26) |
| Caudate | 76 ± 0.616 (N=26) | 42.5 ± 2.25 (N=26) | 49 ± 4.71 (N=26) | 36.5 ± 3.16 (N=26) | 36.7 ± 3.77 (N=26) |
| Putamen | 70.8 ± 2.88 (N=26) | 36 ± 2.38 (N=26) | 36.2 ± 4.99 (N=26) | 29.4 ± 2.57 (N=26) | 29.6 ± 2.92 (N=26) |
| Hippocampus | 77.9 ± 1.11 (N=26) | 39.9 ± 1.43 (N=26) | 40.7 ± 3.2 (N=26) | 33 ± 2.08 (N=26) | 31.3 ± 1.9 (N=26) |
| Cerebellar cortex | 66.8 ± 1.93 (N=26) | 34.5 ± 0.875 (N=26) | 40.8 ± 4.4 (N=26) | 35.5 ± 1.57 (N=26) | 31.4 ± 1.8 (N=26) |
| Cerebellar WM | 43.7 ± 2.27 (N=26) | 22.6 ± 0.973 (N=26) | 18.6 ± 1.33 (N=26) | 20.2 ± 0.902 (N=26) | 18.5 ± 1.02 (N=26) |
| Brainstem | 44.3 ± 2.3 (N=26) | 22.1 ± 1.07 (N=26) | 17.3 ± 1.04 (N=26) | 18.2 ± 1.12 (N=26) | 16.5 ± 1.07 (N=26) |

**rho** (1e6 cells/uL), mean ± SD across subjects (N); CV = SD/mean in `intersubject.csv`

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM | 1.86 ± 0.156 (N=26) | 2.51 ± 0.0311 (N=26) | 1.27 ± 0.0459 (N=26) | 1.02 ± 0.0285 (N=26) | 1.06 ± 0.0364 (N=26) |
| Cerebral WM | 3.91 ± 0.0578 (N=26) | 3.07 ± 0.0468 (N=26) | 1.39 ± 0.0471 (N=26) | 1.26 ± 0.042 (N=26) | 1.24 ± 0.0393 (N=26) |
| Thalamus | 4.01 ± 0.137 (N=26) | 3.23 ± 0.103 (N=26) | 1.35 ± 0.0636 (N=26) | 1.12 ± 0.0458 (N=26) | 1.14 ± 0.051 (N=26) |
| Caudate | 3.13 ± 0.212 (N=26) | 2.73 ± 0.0813 (N=26) | 1.37 ± 0.0806 (N=26) | 1.03 ± 0.0323 (N=26) | 1.09 ± 0.0437 (N=26) |
| Putamen | 3.57 ± 0.166 (N=26) | 2.93 ± 0.115 (N=26) | 1.37 ± 0.0466 (N=26) | 1.07 ± 0.0338 (N=26) | 1.12 ± 0.0361 (N=26) |
| Hippocampus | 3.42 ± 0.15 (N=26) | 2.77 ± 0.0903 (N=26) | 1.18 ± 0.0611 (N=26) | 0.937 ± 0.0352 (N=26) | 0.928 ± 0.0388 (N=26) |
| Cerebellar cortex | 3.65 ± 0.0622 (N=26) | 2.76 ± 0.0639 (N=26) | 1.58 ± 0.136 (N=26) | 1.47 ± 0.0964 (N=26) | 1.39 ± 0.102 (N=26) |
| Cerebellar WM | 4.19 ± 0.101 (N=26) | 3.27 ± 0.102 (N=26) | 1.77 ± 0.102 (N=26) | 1.61 ± 0.0766 (N=26) | 1.58 ± 0.0821 (N=26) |
| Brainstem | 4.42 ± 0.133 (N=26) | 3.46 ± 0.134 (N=26) | 1.66 ± 0.0948 (N=26) | 1.46 ± 0.0746 (N=26) | 1.45 ± 0.076 (N=26) |

**V** (pL), mean ± SD across subjects (N); CV = SD/mean in `intersubject.csv`

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM | 0.686 ± 0.057 (N=26) | 0.95 ± 0.04 (N=26) | 0.655 ± 0.0178 (N=26) | 0.821 ± 0.0254 (N=26) | 0.759 ± 0.0164 (N=26) |
| Cerebral WM | 0.235 ± 0.00931 (N=26) | 0.396 ± 0.0124 (N=26) | 0.408 ± 0.0175 (N=26) | 0.497 ± 0.0151 (N=26) | 0.487 ± 0.015 (N=26) |
| Thalamus | 0.216 ± 0.0168 (N=26) | 0.35 ± 0.0323 (N=26) | 0.399 ± 0.0272 (N=26) | 0.508 ± 0.0298 (N=26) | 0.491 ± 0.0301 (N=26) |
| Caudate | 0.38 ± 0.0421 (N=26) | 0.649 ± 0.0711 (N=26) | 0.545 ± 0.0292 (N=26) | 0.709 ± 0.0342 (N=26) | 0.673 ± 0.0256 (N=26) |
| Putamen | 0.305 ± 0.03 (N=26) | 0.527 ± 0.0621 (N=26) | 0.487 ± 0.0322 (N=26) | 0.638 ± 0.0374 (N=26) | 0.612 ± 0.0353 (N=26) |
| Hippocampus | 0.292 ± 0.0266 (N=26) | 0.519 ± 0.0581 (N=26) | 0.542 ± 0.0255 (N=26) | 0.656 ± 0.0284 (N=26) | 0.658 ± 0.0277 (N=26) |
| Cerebellar cortex | 0.316 ± 0.0158 (N=26) | 0.627 ± 0.0314 (N=26) | 0.486 ± 0.025 (N=26) | 0.533 ± 0.0241 (N=26) | 0.536 ± 0.0249 (N=26) |
| Cerebellar WM | 0.21 ± 0.0152 (N=26) | 0.368 ± 0.0231 (N=26) | 0.34 ± 0.0244 (N=26) | 0.419 ± 0.0216 (N=26) | 0.405 ± 0.0239 (N=26) |
| Brainstem | 0.173 ± 0.0135 (N=26) | 0.291 ± 0.0259 (N=26) | 0.313 ± 0.0221 (N=26) | 0.402 ± 0.0246 (N=26) | 0.383 ± 0.0232 (N=26) |

**v_i** (-), mean ± SD across subjects (N); CV = SD/mean in `intersubject.csv`

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM | 0.766 ± 0.0111 (N=26) | 0.735 ± 0.0153 (N=26) | 0.784 ± 0.0141 (N=26) | 0.786 ± 0.0183 (N=26) | 0.815 ± 0.0302 (N=26) |
| Cerebral WM | 0.636 ± 0.0144 (N=26) | 0.609 ± 0.00969 (N=26) | 0.549 ± 0.0166 (N=26) | 0.623 ± 0.0119 (N=26) | 0.602 ± 0.0137 (N=26) |
| Thalamus | 0.587 ± 0.0171 (N=26) | 0.556 ± 0.0176 (N=26) | 0.504 ± 0.018 (N=26) | 0.552 ± 0.0211 (N=26) | 0.545 ± 0.0217 (N=26) |
| Caudate | 0.717 ± 0.0279 (N=26) | 0.677 ± 0.0298 (N=26) | 0.706 ± 0.0436 (N=26) | 0.696 ± 0.0359 (N=26) | 0.72 ± 0.0455 (N=26) |
| Putamen | 0.69 ± 0.0257 (N=26) | 0.652 ± 0.0228 (N=26) | 0.64 ± 0.0459 (N=26) | 0.668 ± 0.0282 (N=26) | 0.67 ± 0.0325 (N=26) |
| Hippocampus | 0.611 ± 0.0261 (N=26) | 0.575 ± 0.0261 (N=26) | 0.576 ± 0.0319 (N=26) | 0.581 ± 0.0293 (N=26) | 0.579 ± 0.0336 (N=26) |
| Cerebellar cortex | 0.755 ± 0.034 (N=26) | 0.726 ± 0.0297 (N=26) | 0.749 ± 0.0508 (N=26) | 0.767 ± 0.0301 (N=26) | 0.744 ± 0.0365 (N=26) |
| Cerebellar WM | 0.653 ± 0.0309 (N=26) | 0.648 ± 0.0274 (N=26) | 0.581 ± 0.0367 (N=26) | 0.666 ± 0.0297 (N=26) | 0.633 ± 0.0318 (N=26) |
| Brainstem | 0.565 ± 0.0233 (N=26) | 0.56 ± 0.0236 (N=26) | 0.487 ± 0.0204 (N=26) | 0.558 ± 0.0279 (N=26) | 0.528 ± 0.0234 (N=26) |

A8 **MAP** (part-real, ses-01):

| region | k_io | rho | V | v_i |
|---|---|---|---|---|
| Cortical GM | 46.5 ± 3.94 (N=26) | 1.01 ± 0.0316 (N=26) | 0.774 ± 0.0574 (N=26) | 0.797 ± 0.0313 (N=26) |
| Cerebral WM | 20.4 ± 0.941 (N=26) | 1.24 ± 0.0463 (N=26) | 0.5 ± 0.024 (N=26) | 0.599 ± 0.0117 (N=26) |
| Thalamus | 21.7 ± 1.77 (N=26) | 1.13 ± 0.0543 (N=26) | 0.486 ± 0.0348 (N=26) | 0.541 ± 0.0217 (N=26) |
| Caudate | 35.2 ± 3.87 (N=26) | 1.07 ± 0.0576 (N=26) | 0.681 ± 0.0372 (N=26) | 0.709 ± 0.0492 (N=26) |
| Putamen | 28.7 ± 2.9 (N=26) | 1.1 ± 0.0427 (N=26) | 0.611 ± 0.0456 (N=26) | 0.665 ± 0.0313 (N=26) |
| Hippocampus | 29.9 ± 1.7 (N=26) | 0.905 ± 0.0485 (N=26) | 0.673 ± 0.0435 (N=26) | 0.565 ± 0.0326 (N=26) |
| Cerebellar cortex | 29.9 ± 1.62 (N=26) | 1.37 ± 0.108 (N=26) | 0.532 ± 0.039 (N=26) | 0.735 ± 0.0388 (N=26) |
| Cerebellar WM | 18.4 ± 0.987 (N=26) | 1.57 ± 0.0965 (N=26) | 0.41 ± 0.0314 (N=26) | 0.632 ± 0.0359 (N=26) |
| Brainstem | 16.4 ± 1.03 (N=26) | 1.44 ± 0.0906 (N=26) | 0.377 ± 0.0289 (N=26) | 0.526 ± 0.0234 (N=26) |

## Test-retest: wCV (ICC) per region, arm and parameter

**part-real (primary)**, wCV (ICC(3,1)); n pairs = 7. 95% CIs (bootstrap over subjects) are in `test_retest_regional.csv`.

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM [k_io] | 0.01 (0.89) | 0.02 (0.95) | 0.02 (0.97) | 0.02 (0.13) | 0.04 (0.82) |
| Cerebral WM [k_io] | 0.01 (0.89) | 0.02 (0.97) | 0.04 (0.85) | 0.02 (0.78) | 0.03 (0.70) |
| Thalamus [k_io] | 0.02 (0.67) | 0.02 (0.81) | 0.04 (0.70) | 0.04 (0.68) | 0.04 (0.63) |
| Caudate [k_io] | 0.02 (0.67) | 0.03 (0.62) | 0.04 (0.60) | 0.05 (0.22) | 0.09 (0.60) |
| Putamen [k_io] | 0.01 (0.01) | 0.03 (0.88) | 0.03 (0.91) | 0.03 (0.92) | 0.05 (0.78) |
| Hippocampus [k_io] | 0.01 (0.79) | 0.02 (0.63) | 0.04 (0.43) | 0.03 (0.85) | 0.06 (0.30) |
| Cerebellar cortex [k_io] | 0.01 (0.44) | 0.02 (0.64) | 0.07 (0.71) | 0.02 (0.56) | 0.04 (0.59) |
| Cerebellar WM [k_io] | 0.02 (0.67) | 0.02 (0.78) | 0.06 (0.54) | 0.02 (0.64) | 0.04 (0.65) |
| Brainstem [k_io] | 0.02 (0.73) | 0.01 (0.88) | 0.05 (0.60) | 0.03 (0.72) | 0.04 (0.56) |

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM [rho] | 0.02 (0.95) | 0.01 (0.71) | 0.03 (0.76) | 0.03 (0.68) | 0.03 (0.68) |
| Cerebral WM [rho] | 0.01 (-0.09) | 0.01 (0.37) | 0.02 (0.60) | 0.02 (0.59) | 0.02 (0.64) |
| Thalamus [rho] | 0.02 (0.57) | 0.01 (0.80) | 0.02 (0.77) | 0.04 (0.19) | 0.03 (0.67) |
| Caudate [rho] | 0.04 (0.88) | 0.01 (0.69) | 0.07 (0.29) | 0.05 (-0.10) | 0.06 (0.42) |
| Putamen [rho] | 0.02 (0.90) | 0.01 (0.84) | 0.03 (0.59) | 0.03 (0.79) | 0.03 (0.59) |
| Hippocampus [rho] | 0.03 (0.81) | 0.01 (0.54) | 0.05 (0.41) | 0.03 (0.85) | 0.05 (0.38) |
| Cerebellar cortex [rho] | 0.01 (0.76) | 0.01 (0.88) | 0.06 (0.67) | 0.03 (0.72) | 0.05 (0.76) |
| Cerebellar WM [rho] | 0.01 (0.58) | 0.01 (0.80) | 0.04 (0.60) | 0.03 (0.68) | 0.04 (0.68) |
| Brainstem [rho] | 0.01 (0.78) | 0.01 (0.78) | 0.02 (0.80) | 0.02 (0.85) | 0.03 (0.78) |

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM [V] | 0.02 (0.93) | 0.01 (0.79) | 0.02 (0.79) | 0.02 (0.81) | 0.02 (0.49) |
| Cerebral WM [V] | 0.03 (0.32) | 0.02 (0.59) | 0.03 (0.31) | 0.02 (0.61) | 0.02 (0.59) |
| Thalamus [V] | 0.04 (0.54) | 0.04 (0.77) | 0.02 (0.74) | 0.04 (0.32) | 0.02 (0.68) |
| Caudate [V] | 0.04 (0.82) | 0.03 (0.60) | 0.04 (0.24) | 0.03 (0.59) | 0.03 (0.25) |
| Putamen [V] | 0.03 (0.86) | 0.02 (0.96) | 0.02 (0.59) | 0.02 (0.65) | 0.02 (0.70) |
| Hippocampus [V] | 0.04 (0.74) | 0.04 (0.72) | 0.03 (0.17) | 0.02 (0.53) | 0.03 (-0.02) |
| Cerebellar cortex [V] | 0.02 (0.85) | 0.01 (0.77) | 0.03 (0.58) | 0.03 (0.26) | 0.03 (0.46) |
| Cerebellar WM [V] | 0.02 (0.78) | 0.02 (0.81) | 0.01 (0.86) | 0.02 (0.22) | 0.02 (0.46) |
| Brainstem [V] | 0.03 (0.63) | 0.04 (0.75) | 0.01 (0.85) | 0.02 (0.65) | 0.03 (0.55) |

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM [v_i] | 0.00 (0.79) | 0.01 (0.62) | 0.01 (0.47) | 0.01 (0.50) | 0.01 (0.83) |
| Cerebral WM [v_i] | 0.01 (0.19) | 0.01 (0.75) | 0.02 (0.29) | 0.01 (0.71) | 0.02 (0.29) |
| Thalamus [v_i] | 0.02 (0.21) | 0.02 (0.59) | 0.03 (0.43) | 0.02 (0.62) | 0.02 (0.58) |
| Caudate [v_i] | 0.01 (0.86) | 0.02 (0.53) | 0.01 (0.81) | 0.02 (0.57) | 0.02 (0.80) |
| Putamen [v_i] | 0.01 (0.82) | 0.02 (0.83) | 0.01 (0.94) | 0.01 (0.89) | 0.02 (0.84) |
| Hippocampus [v_i] | 0.01 (0.83) | 0.03 (0.54) | 0.02 (0.76) | 0.03 (0.63) | 0.04 (0.40) |
| Cerebellar cortex [v_i] | 0.02 (0.91) | 0.01 (0.91) | 0.03 (0.88) | 0.01 (0.92) | 0.02 (0.91) |
| Cerebellar WM [v_i] | 0.02 (0.75) | 0.02 (0.85) | 0.04 (0.73) | 0.02 (0.84) | 0.02 (0.81) |
| Brainstem [v_i] | 0.03 (0.34) | 0.02 (0.62) | 0.03 (0.44) | 0.02 (0.67) | 0.03 (0.40) |


**magnitude (secondary)**, wCV (ICC(3,1)); n pairs = 7. 95% CIs (bootstrap over subjects) are in `test_retest_regional.csv`.

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM [k_io] | 0.02 (0.50) | 0.02 (0.91) | 0.02 (0.87) | 0.03 (0.44) | 0.05 (0.81) |
| Cerebral WM [k_io] | 0.01 (0.89) | 0.02 (0.94) | 0.04 (0.78) | 0.02 (0.86) | 0.04 (0.64) |
| Thalamus [k_io] | 0.03 (0.76) | 0.02 (0.88) | 0.03 (0.81) | 0.03 (0.78) | 0.04 (0.59) |
| Caudate [k_io] | 0.01 (0.16) | 0.03 (0.51) | 0.05 (0.72) | 0.06 (0.25) | 0.06 (0.52) |
| Putamen [k_io] | 0.01 (0.90) | 0.03 (0.86) | 0.04 (0.89) | 0.03 (0.90) | 0.04 (0.79) |
| Hippocampus [k_io] | 0.00 (0.85) | 0.01 (0.85) | 0.04 (0.70) | 0.01 (0.97) | 0.04 (0.49) |
| Cerebellar cortex [k_io] | 0.01 (0.03) | 0.02 (0.49) | 0.08 (0.57) | 0.03 (0.50) | 0.03 (0.72) |
| Cerebellar WM [k_io] | 0.02 (0.72) | 0.03 (0.70) | 0.06 (0.41) | 0.03 (0.42) | 0.05 (0.53) |
| Brainstem [k_io] | 0.02 (0.84) | 0.02 (0.88) | 0.04 (0.71) | 0.03 (0.85) | 0.04 (0.67) |

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM [rho] | 0.02 (0.96) | 0.01 (0.36) | 0.03 (0.73) | 0.03 (0.71) | 0.03 (0.64) |
| Cerebral WM [rho] | 0.01 (0.54) | 0.01 (0.53) | 0.02 (0.75) | 0.02 (0.81) | 0.01 (0.80) |
| Thalamus [rho] | 0.01 (0.72) | 0.02 (0.81) | 0.02 (0.87) | 0.03 (0.66) | 0.03 (0.79) |
| Caudate [rho] | 0.01 (0.95) | 0.02 (0.60) | 0.05 (0.42) | 0.04 (0.23) | 0.03 (0.56) |
| Putamen [rho] | 0.01 (0.84) | 0.01 (0.93) | 0.02 (0.70) | 0.01 (0.87) | 0.02 (0.77) |
| Hippocampus [rho] | 0.02 (0.77) | 0.01 (0.92) | 0.03 (0.60) | 0.01 (0.84) | 0.03 (0.47) |
| Cerebellar cortex [rho] | 0.01 (0.53) | 0.01 (0.92) | 0.06 (0.63) | 0.03 (0.77) | 0.04 (0.77) |
| Cerebellar WM [rho] | 0.01 (0.67) | 0.01 (0.78) | 0.04 (0.62) | 0.02 (0.79) | 0.03 (0.73) |
| Brainstem [rho] | 0.01 (0.75) | 0.02 (0.74) | 0.02 (0.80) | 0.02 (0.86) | 0.02 (0.82) |

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM [V] | 0.02 (0.94) | 0.01 (0.88) | 0.02 (0.48) | 0.02 (0.83) | 0.02 (0.71) |
| Cerebral WM [V] | 0.03 (0.44) | 0.02 (0.71) | 0.02 (0.66) | 0.02 (0.79) | 0.01 (0.81) |
| Thalamus [V] | 0.04 (0.58) | 0.04 (0.83) | 0.03 (0.77) | 0.04 (0.58) | 0.03 (0.74) |
| Caudate [V] | 0.03 (0.87) | 0.07 (0.43) | 0.02 (0.66) | 0.01 (0.91) | 0.01 (0.93) |
| Putamen [V] | 0.03 (0.87) | 0.04 (0.90) | 0.02 (0.81) | 0.02 (0.84) | 0.02 (0.90) |
| Hippocampus [V] | 0.03 (0.82) | 0.04 (0.85) | 0.03 (0.51) | 0.02 (0.37) | 0.02 (0.59) |
| Cerebellar cortex [V] | 0.02 (0.73) | 0.02 (0.70) | 0.03 (0.46) | 0.02 (0.38) | 0.03 (0.50) |
| Cerebellar WM [V] | 0.03 (0.65) | 0.03 (0.74) | 0.02 (0.75) | 0.02 (0.60) | 0.02 (0.77) |
| Brainstem [V] | 0.04 (0.69) | 0.05 (0.77) | 0.02 (0.81) | 0.03 (0.68) | 0.03 (0.65) |

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM [v_i] | 0.01 (0.61) | 0.01 (0.59) | 0.01 (0.41) | 0.01 (0.46) | 0.02 (0.82) |
| Cerebral WM [v_i] | 0.02 (0.19) | 0.01 (0.71) | 0.02 (0.20) | 0.01 (0.75) | 0.02 (0.16) |
| Thalamus [v_i] | 0.02 (0.20) | 0.01 (0.78) | 0.02 (0.36) | 0.01 (0.87) | 0.03 (0.51) |
| Caudate [v_i] | 0.02 (0.81) | 0.03 (0.49) | 0.03 (0.78) | 0.04 (0.41) | 0.04 (0.68) |
| Putamen [v_i] | 0.01 (0.82) | 0.02 (0.64) | 0.02 (0.90) | 0.02 (0.73) | 0.02 (0.76) |
| Hippocampus [v_i] | 0.02 (0.85) | 0.02 (0.73) | 0.02 (0.84) | 0.02 (0.80) | 0.04 (0.59) |
| Cerebellar cortex [v_i] | 0.02 (0.87) | 0.02 (0.88) | 0.03 (0.82) | 0.02 (0.89) | 0.02 (0.88) |
| Cerebellar WM [v_i] | 0.03 (0.74) | 0.02 (0.84) | 0.04 (0.69) | 0.02 (0.83) | 0.02 (0.77) |
| Brainstem [v_i] | 0.03 (0.48) | 0.03 (0.60) | 0.03 (0.52) | 0.03 (0.67) | 0.03 (0.46) |

## Does multi-Δ improve reproducibility at a matched shell count?

Median across regions of each metric (rows) and arm (columns). `mixed < single` = number of region x parameter cells where the mean of the two mixed-Delta arms (A3, A4) is better than the mean of the two single-Delta arms (A1, A2) (lower wCV / CV / relSD, higher ICC). Cells share subjects and regions, so they are NOT independent: counts and the sign-test p are descriptive only.

| metric | param | A1 | A2 | A3 | A4 | A8 | mixed better (cells) | sign-test p |
|---|---|---|---|---|---|---|---|---|
| test-retest wCV, part-real (primary) | k_io | 0.0145 | 0.0219 | 0.0439 | 0.0263 | 0.0411 | 0/9 | 0.00391 |
| test-retest wCV, part-real (primary) | rho | 0.0193 | 0.011 | 0.0278 | 0.0287 | 0.0314 | 0/9 | 0.00391 |
| test-retest wCV, part-real (primary) | V | 0.0306 | 0.0215 | 0.0249 | 0.024 | 0.0245 | 6/9 | 0.508 |
| test-retest wCV, part-real (primary) | v_i | 0.014 | 0.0153 | 0.0238 | 0.0156 | 0.0198 | 1/9 | 0.0391 |
| test-retest wCV, part-real (primary) | ALL | 0.0186 | 0.0167 | 0.0272 | 0.0241 | 0.0303 | 7/36 | 0.000313 |
| test-retest ICC(3,1), part-real | k_io | 0.673 | 0.813 | 0.703 | 0.681 | 0.631 | 2/9 | 0.18 |
| test-retest ICC(3,1), part-real | rho | 0.776 | 0.785 | 0.601 | 0.685 | 0.674 | 2/9 | 0.18 |
| test-retest ICC(3,1), part-real | V | 0.781 | 0.767 | 0.588 | 0.588 | 0.486 | 2/9 | 0.18 |
| test-retest ICC(3,1), part-real | v_i | 0.79 | 0.617 | 0.731 | 0.672 | 0.804 | 5/9 | 1 |
| test-retest ICC(3,1), part-real | ALL | 0.768 | 0.77 | 0.635 | 0.654 | 0.616 | 11/36 | 0.0288 |
| test-retest wCV, magnitude | k_io | 0.0136 | 0.0202 | 0.0393 | 0.0276 | 0.042 | 0/9 | 0.00391 |
| test-retest wCV, magnitude | rho | 0.013 | 0.00884 | 0.0287 | 0.0241 | 0.0278 | 0/9 | 0.00391 |
| test-retest wCV, magnitude | V | 0.0297 | 0.0368 | 0.0243 | 0.0214 | 0.021 | 7/9 | 0.18 |
| test-retest wCV, magnitude | v_i | 0.0167 | 0.0167 | 0.0237 | 0.0191 | 0.0235 | 0/9 | 0.00391 |
| test-retest wCV, magnitude | ALL | 0.0174 | 0.0181 | 0.026 | 0.0236 | 0.0287 | 7/36 | 0.000313 |
| test-retest ICC(3,1), magnitude | k_io | 0.76 | 0.864 | 0.72 | 0.777 | 0.636 | 3/9 | 0.508 |
| test-retest ICC(3,1), magnitude | rho | 0.746 | 0.784 | 0.697 | 0.793 | 0.772 | 3/9 | 0.508 |
| test-retest ICC(3,1), magnitude | V | 0.727 | 0.769 | 0.664 | 0.682 | 0.738 | 3/9 | 0.508 |
| test-retest ICC(3,1), magnitude | v_i | 0.74 | 0.709 | 0.693 | 0.753 | 0.682 | 5/9 | 1 |
| test-retest ICC(3,1), magnitude | ALL | 0.743 | 0.774 | 0.708 | 0.774 | 0.715 | 14/36 | 0.243 |
| between-subject CV, all magnitude | k_io | 0.0394 | 0.0431 | 0.0786 | 0.0617 | 0.0648 | 0/9 | 0.00391 |
| between-subject CV, all magnitude | rho | 0.0342 | 0.0312 | 0.0518 | 0.0376 | 0.0419 | 3/9 | 0.508 |
| between-subject CV, all magnitude | V | 0.0779 | 0.0889 | 0.0535 | 0.0482 | 0.0466 | 8/9 | 0.0391 |
| between-subject CV, all magnitude | v_i | 0.039 | 0.0409 | 0.0553 | 0.0423 | 0.0485 | 0/9 | 0.00391 |
| between-subject CV, all magnitude | ALL | 0.042 | 0.0416 | 0.0584 | 0.0447 | 0.0497 | 11/36 | 0.0288 |
| between-subject CV, part-real only | k_io | 0.0286 | 0.0395 | 0.0742 | 0.047 | 0.0615 | 1/9 | 0.0391 |
| between-subject CV, part-real only | rho | 0.0347 | 0.0247 | 0.0475 | 0.0406 | 0.0482 | 3/9 | 0.508 |
| between-subject CV, part-real only | V | 0.0631 | 0.0484 | 0.042 | 0.0384 | 0.0298 | 7/9 | 0.18 |
| between-subject CV, part-real only | v_i | 0.0264 | 0.0288 | 0.0348 | 0.0329 | 0.036 | 1/9 | 0.0391 |
| between-subject CV, part-real only | ALL | 0.0332 | 0.0317 | 0.0462 | 0.038 | 0.0436 | 12/36 | 0.0652 |
| median relative posterior SD, part-real | k_io | 0.462 | 0.415 | 0.332 | 0.283 | 0.123 | 9/9 | 0.00391 |
| median relative posterior SD, part-real | rho | 0.694 | 0.951 | 0.202 | 0.211 | 0.085 | 9/9 | 0.00391 |
| median relative posterior SD, part-real | V | 0.607 | 0.949 | 0.23 | 0.164 | 0.1 | 9/9 | 0.00391 |
| median relative posterior SD, part-real | ALL | 0.602 | 0.838 | 0.239 | 0.211 | 0.107 | 27/27 | 1.49e-08 |

![multi-delta reproducibility](figures/multidelta_reproducibility.png)

### Beyond repeatability: prior shrinkage, agreement with A8 and tissue discriminability

Repeatability (wCV, ICC) measures how much an estimate changes when the same data are acquired again. It does not measure how much the data constrain the estimate: a posterior mean that sits close to the prior mean for any data (prior-dominated posterior, strong shrinkage) is highly repeatable and between-subject-homogeneous but carries little information. The following metrics therefore ask how informative each arm is.

**(A) Prior shrinkage.** Posterior-to-prior SD ratio (median over voxels of the posterior SD divided by the prior SD; 1 = the data did not narrow the prior at all, small = informative) and the distance of the posterior mean from the prior mean in prior SDs. v_i posterior SD is not saved by `fit_data.py`, so its SD ratio is not available. Prior used by `scripts/fit_data.py --method bayes` (read from the code, not edited): the 18819 cellular library entries of `data\libraries\madi_cdmd_d8_D19-49.npz` with v_i = rho*V*1e-6 in [0.4, 0.99] (defaults; no free-water atom, no rho cap), each weighted by the per-entry quadrature weight stored in the library (midpoint elements rho*V*dlogrho*dlogV*dk, i.e. a prior uniform in physical rho, V, k_io; prior n_eff = 11151); the posterior is weight x exp(-residual/(2 sigma_m^2)). Marginal prior mean (SD): k_io 65 (37.57); rho 1.443 (2.269); V 10.13 (16.56); v_i 0.6943 (0.1701). The rho and V priors are very heavy tailed (prior medians rho 0.334, V 2.1) so SD ratios for V are tiny for every arm and the robust variant (prior IQR/1.349) is in `prior_shrinkage_summary.csv`.

**k_io**: median over part-real sessions; cells = posterior/prior SD ratio / distance of posterior mean from prior mean in prior SDs

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM | 1.003 / 0.28 | 0.801 / 0.26 | 0.623 / 0.31 | 0.650 / 0.28 | 0.430 / 0.44 |
| Cerebral WM | 0.652 / 0.28 | 0.247 / 1.01 | 0.119 / 1.13 | 0.121 / 1.11 | 0.057 / 1.14 |
| Thalamus | 0.814 / 0.24 | 0.335 / 0.77 | 0.308 / 0.80 | 0.222 / 0.88 | 0.083 / 0.94 |
| Putamen | 0.994 / 0.24 | 0.511 / 0.49 | 0.539 / 0.33 | 0.449 / 0.48 | 0.231 / 0.54 |
| Caudate | 1.018 / 0.26 | 0.666 / 0.28 | 0.614 / 0.30 | 0.559 / 0.27 | 0.365 / 0.42 |
| median of 9 regions | 0.872 / 0.28 | 0.399 / 0.76 | 0.484 / 0.55 | 0.302 / 0.68 | 0.109 / 0.81 |

**rho**: median over part-real sessions; cells = posterior/prior SD ratio / distance of posterior mean from prior mean in prior SDs

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM | 0.496 / 0.26 | 1.096 / 0.49 | 0.214 / 0.12 | 0.200 / 0.17 | 0.076 / 0.14 |
| Cerebral WM | 1.071 / 1.03 | 1.107 / 0.66 | 0.077 / 0.07 | 0.077 / 0.10 | 0.037 / 0.11 |
| Thalamus | 1.056 / 0.88 | 1.104 / 0.55 | 0.099 / 0.10 | 0.092 / 0.16 | 0.039 / 0.16 |
| Putamen | 0.955 / 0.57 | 1.098 / 0.52 | 0.178 / 0.10 | 0.147 / 0.13 | 0.053 / 0.13 |
| Caudate | 0.740 / 0.24 | 1.092 / 0.49 | 0.258 / 0.14 | 0.196 / 0.15 | 0.070 / 0.12 |
| median of 9 regions | 1.056 / 0.88 | 1.098 / 0.53 | 0.133 / 0.12 | 0.138 / 0.13 | 0.047 / 0.12 |

**V**: median over part-real sessions; cells = posterior/prior SD ratio / distance of posterior mean from prior mean in prior SDs

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM | 0.029 / 0.55 | 0.087 / 0.54 | 0.011 / 0.57 | 0.016 / 0.56 | 0.007 / 0.57 |
| Cerebral WM | 0.009 / 0.60 | 0.022 / 0.59 | 0.005 / 0.59 | 0.004 / 0.58 | 0.003 / 0.58 |
| Thalamus | 0.012 / 0.59 | 0.033 / 0.58 | 0.007 / 0.58 | 0.006 / 0.57 | 0.004 / 0.57 |
| Putamen | 0.019 / 0.58 | 0.052 / 0.56 | 0.009 / 0.58 | 0.009 / 0.57 | 0.004 / 0.57 |
| Caudate | 0.025 / 0.57 | 0.070 / 0.55 | 0.010 / 0.58 | 0.012 / 0.56 | 0.005 / 0.57 |
| median of 9 regions | 0.013 / 0.59 | 0.038 / 0.57 | 0.007 / 0.58 | 0.006 / 0.57 | 0.004 / 0.57 |

**v_i**: median over part-real sessions; cells = posterior/prior SD ratio (n/a: v_i posterior SD is not saved) / distance of posterior mean from prior mean in prior SDs

| region | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| Cortical GM | n/a / 0.64 | n/a / 0.55 | n/a / 0.77 | n/a / 0.91 | n/a / 1.16 |
| Cerebral WM | n/a / 0.43 | n/a / 0.49 | n/a / 0.85 | n/a / 0.46 | n/a / 0.59 |
| Thalamus | n/a / 0.33 | n/a / 0.43 | n/a / 0.56 | n/a / 0.40 | n/a / 0.43 |
| Putamen | n/a / 0.51 | n/a / 0.44 | n/a / 0.71 | n/a / 0.70 | n/a / 0.69 |
| Caudate | n/a / 0.65 | n/a / 0.60 | n/a / 0.83 | n/a / 0.87 | n/a / 1.13 |
| median of 9 regions | n/a / 0.51 | n/a / 0.47 | n/a / 0.71 | n/a / 0.59 | n/a / 0.67 |

**(B) Agreement with the all-shell reference A8.** For each matched arm: ratio arm/A8 of the regional medians (mean ± SD over the real_only subjects, ses-01), Pearson r across subjects between the arm's and A8's regional medians, and, within each session on the same voxels (no registration), the voxelwise Pearson r and the median absolute relative difference |arm − A8|/A8 (median over sessions). Caveat: A8 contains all A1-A4 shells, so agreement is partly built in, but equally for the four arms (each uses 3 of A8's 9 shells). A8 is our best estimate, not ground truth.

**k_io**: arm/A8 ratio of regional medians, mean ± SD over subjects (real_only, ses-01); r = Pearson r across subjects; vox r = within-session voxelwise Pearson r (median over sessions); mad = median absolute relative difference (arm−A8)/A8 per voxel (median over sessions)

| region | A1 | A2 | A3 | A4 |
|---|---|---|---|---|
| Cortical GM | 0.88±0.11; r -0.92; vox r -0.53; mad 0.39 | 0.91±0.04; r 0.93; vox r 0.81; mad 0.15 | 1.01±0.05; r 0.87; vox r 0.77; mad 0.13 | 0.91±0.06; r 0.67; vox r 0.64; mad 0.18 |
| Cerebral WM | 2.56±0.12; r 0.61; vox r 0.42; mad 1.52 | 1.22±0.03; r 0.90; vox r 0.89; mad 0.20 | 1.04±0.03; r 0.93; vox r 0.90; mad 0.09 | 1.05±0.02; r 0.97; vox r 0.88; mad 0.10 |
| Thalamus | 2.38±0.12; r 0.47; vox r 0.42; mad 1.33 | 1.20±0.04; r 0.83; vox r 0.79; mad 0.18 | 1.19±0.05; r 0.91; vox r 0.83; mad 0.20 | 1.06±0.04; r 0.85; vox r 0.72; mad 0.13 |
| Putamen | 1.63±0.22; r -0.03; vox r -0.42; mad 0.62 | 1.05±0.07; r 0.96; vox r 0.84; mad 0.13 | 1.26±0.07; r 0.93; vox r 0.81; mad 0.18 | 1.06±0.05; r 0.94; vox r 0.75; mad 0.14 |
| Caudate | 1.18±0.28; r -0.86; vox r -0.63; mad 0.38 | 0.96±0.12; r 0.97; vox r 0.76; mad 0.16 | 1.15±0.13; r 0.89; vox r 0.80; mad 0.15 | 0.99±0.14; r 0.85; vox r 0.59; mad 0.19 |

**rho**: arm/A8 ratio of regional medians, mean ± SD over subjects (real_only, ses-01); r = Pearson r across subjects; vox r = within-session voxelwise Pearson r (median over sessions); mad = median absolute relative difference (arm−A8)/A8 per voxel (median over sessions)

| region | A1 | A2 | A3 | A4 |
|---|---|---|---|---|
| Cortical GM | 1.12±0.13; r -0.49; vox r 0.20; mad 0.41 | 2.21±0.06; r 0.86; vox r 0.68; mad 1.28 | 1.12±0.02; r 0.89; vox r 0.82; mad 0.15 | 0.95±0.04; r 0.33; vox r 0.64; mad 0.17 |
| Cerebral WM | 3.15±0.08; r 0.42; vox r 0.25; mad 2.13 | 2.46±0.07; r 0.29; vox r 0.37; mad 1.47 | 1.11±0.01; r 0.94; vox r 0.83; mad 0.11 | 1.02±0.01; r 0.97; vox r 0.76; mad 0.06 |
| Thalamus | 3.20±0.12; r 0.54; vox r 0.42; mad 2.18 | 2.51±0.11; r 0.35; vox r 0.38; mad 1.58 | 1.18±0.03; r 0.90; vox r 0.74; mad 0.18 | 1.02±0.02; r 0.89; vox r 0.60; mad 0.10 |
| Putamen | 2.34±0.25; r -0.05; vox r -0.24; mad 1.34 | 2.26±0.12; r 0.01; vox r 0.35; mad 1.24 | 1.21±0.03; r 0.83; vox r 0.73; mad 0.21 | 1.01±0.04; r 0.72; vox r 0.54; mad 0.12 |
| Caudate | 1.59±0.31; r -0.67; vox r -0.08; mad 0.72 | 2.13±0.13; r 0.87; vox r 0.67; mad 1.19 | 1.20±0.05; r 0.87; vox r 0.83; mad 0.25 | 0.96±0.06; r 0.62; vox r 0.53; mad 0.17 |

**V**: arm/A8 ratio of regional medians, mean ± SD over subjects (real_only, ses-01); r = Pearson r across subjects; vox r = within-session voxelwise Pearson r (median over sessions); mad = median absolute relative difference (arm−A8)/A8 per voxel (median over sessions)

| region | A1 | A2 | A3 | A4 |
|---|---|---|---|---|
| Cortical GM | 1.27±0.10; r -0.18; vox r 0.50; mad 0.36 | 1.45±0.04; r 0.15; vox r 0.58; mad 0.42 | 0.90±0.01; r 0.87; vox r 0.75; mad 0.13 | 1.13±0.04; r 0.34; vox r 0.73; mad 0.17 |
| Cerebral WM | 0.49±0.01; r 0.83; vox r 0.72; mad 0.50 | 0.85±0.02; r 0.71; vox r 0.72; mad 0.18 | 0.85±0.02; r 0.85; vox r 0.83; mad 0.15 | 1.02±0.01; r 0.94; vox r 0.89; mad 0.05 |
| Thalamus | 0.51±0.02; r 0.81; vox r 0.63; mad 0.48 | 0.94±0.05; r 0.73; vox r 0.58; mad 0.18 | 0.84±0.03; r 0.86; vox r 0.74; mad 0.17 | 1.01±0.02; r 0.92; vox r 0.76; mad 0.07 |
| Putamen | 0.69±0.06; r 0.78; vox r 0.31; mad 0.35 | 1.21±0.09; r 0.65; vox r 0.41; mad 0.22 | 0.84±0.02; r 0.93; vox r 0.65; mad 0.16 | 1.03±0.02; r 0.91; vox r 0.67; mad 0.08 |
| Caudate | 0.99±0.12; r 0.01; vox r 0.44; mad 0.30 | 1.35±0.07; r 0.10; vox r 0.56; mad 0.34 | 0.86±0.03; r 0.79; vox r 0.79; mad 0.18 | 1.09±0.04; r 0.48; vox r 0.73; mad 0.12 |

**v_i**: arm/A8 ratio of regional medians, mean ± SD over subjects (real_only, ses-01); r = Pearson r across subjects; vox r = within-session voxelwise Pearson r (median over sessions); mad = median absolute relative difference (arm−A8)/A8 per voxel (median over sessions)

| region | A1 | A2 | A3 | A4 |
|---|---|---|---|---|
| Cortical GM | 0.90±0.02; r 0.83; vox r 0.76; mad 0.10 | 0.88±0.01; r 0.98; vox r 0.85; mad 0.12 | 0.93±0.02; r 0.86; vox r 0.76; mad 0.08 | 0.95±0.01; r 0.96; vox r 0.84; mad 0.05 |
| Cerebral WM | 1.05±0.02; r 0.54; vox r 0.88; mad 0.06 | 1.00±0.01; r 0.87; vox r 0.89; mad 0.05 | 0.92±0.02; r 0.74; vox r 0.88; mad 0.08 | 1.03±0.01; r 0.86; vox r 0.90; mad 0.05 |
| Thalamus | 1.05±0.03; r 0.71; vox r 0.75; mad 0.08 | 0.98±0.02; r 0.86; vox r 0.83; mad 0.06 | 0.98±0.04; r 0.52; vox r 0.66; mad 0.09 | 1.02±0.02; r 0.79; vox r 0.78; mad 0.07 |
| Putamen | 0.96±0.03; r 0.79; vox r 0.81; mad 0.07 | 0.94±0.02; r 0.93; vox r 0.86; mad 0.08 | 0.99±0.03; r 0.87; vox r 0.78; mad 0.06 | 1.00±0.02; r 0.91; vox r 0.86; mad 0.04 |
| Caudate | 0.92±0.04; r 0.83; vox r 0.90; mad 0.09 | 0.90±0.03; r 0.95; vox r 0.92; mad 0.11 | 0.96±0.04; r 0.86; vox r 0.86; mad 0.07 | 0.97±0.03; r 0.94; vox r 0.91; mad 0.05 |

**(C) Tissue discriminability.** For region pairs (GM-WM, thalamus-WM, putamen-WM, GM-thalamus), d = median(R1) − median(R2) per subject (real_only, ses-01): contrast-to-retest-noise = mean d divided by the within-subject test-retest SD of d (SD_w = sqrt(mean((d1−d2)^2/2)) over the pairs), contrast-to-between-subject SD = mean d / SD of d across subjects, and d relative to A8's d (1 = the arm reproduces the A8 contrast, sign flips and values far from 1 mean it does not).

Cells: contrast-to-retest-noise (mean d / within-subject SD of d) | contrast-to-between-subject SD | d relative to A8's d. d = median(R1) − median(R2), real_only, ses-01 (N subjects), retest SD from the test-retest pairs.

| contrast | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| kio: Cortical GM − Cerebral WM | 2.5 / 1.2 / 0.07 | 46.6 / 12.8 / 0.76 | 48.7 / 16.4 / 0.99 | 32.6 / 22.0 / 0.84 | 20.3 / 8.8 / 1.00 |
| kio: Thalamus − Cerebral WM | 15.9 / 9.2 / 1.85 | 10.8 / 6.5 / 1.16 | 9.5 / 4.4 / 1.66 | 10.1 / 5.2 / 1.10 | 11.3 / 5.4 / 1.00 |
| kio: Putamen − Cerebral WM | 13.5 / 7.7 / 0.65 | 21.5 / 5.2 / 0.87 | 30.1 / 5.7 / 1.46 | 17.5 / 4.1 / 1.07 | 13.1 / 3.9 / 1.00 |
| kio: Cortical GM − Thalamus | -6.5 / -4.8 / -0.29 | 27.7 / 8.9 / 0.68 | 18.4 / 8.2 / 0.86 | 29.2 / 12.4 / 0.78 | 18.8 / 7.7 / 1.00 |

| contrast | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| rho: Cortical GM − Cerebral WM | -48.8 / -23.3 / 48.67 | -11.9 / -6.7 / 7.99 | -2.2 / -1.0 / 0.90 | -3.7 / -3.7 / 2.66 | -2.0 / -1.2 / 1.00 |
| rho: Thalamus − Cerebral WM | -7.0 / -3.4 / 2.78 | -5.6 / -3.6 / 2.04 | -2.6 / -1.1 / 0.54 | -5.4 / -3.7 / 1.06 | -4.7 / -3.0 / 1.00 |
| rho: Putamen − Cerebral WM | -15.4 / -4.1 / 33.50 | -12.5 / -5.4 / 9.93 | 3.1 / 1.3 / -2.53 | -1.6 / -0.7 / 1.50 | -1.4 / -0.7 / 1.00 |
| rho: Cortical GM − Thalamus | -28.9 / -12.3 / -29.86 | -3.1 / -1.9 / -2.19 | 0.5 / 0.3 / 0.29 | -0.1 / -0.1 / -0.08 | 1.7 / 1.6 / 1.00 |

| contrast | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| V: Cortical GM − Cerebral WM | 35.3 / 10.5 / 2.97 | 32.5 / 24.9 / 2.76 | 15.1 / 9.5 / 1.01 | 14.9 / 10.6 / 1.36 | 11.6 / 10.8 / 1.00 |
| V: Thalamus − Cerebral WM | 7.7 / 3.9 / 0.60 | 7.2 / 3.7 / 1.44 | 9.5 / 3.4 / 0.79 | 4.8 / 3.9 / 0.95 | 7.6 / 4.7 / 1.00 |
| V: Putamen − Cerebral WM | 17.1 / 4.2 / 1.33 | 27.8 / 4.9 / 2.32 | 12.3 / 4.4 / 0.80 | 15.9 / 5.9 / 1.08 | 14.6 / 6.1 / 1.00 |
| V: Cortical GM − Thalamus | 27.6 / 9.0 / 4.68 | 14.5 / 9.6 / 3.72 | 9.4 / 4.5 / 1.16 | 6.1 / 5.0 / 1.66 | 4.9 / 4.2 / 1.00 |

| contrast | A1 | A2 | A3 | A4 | A8 |
|---|---|---|---|---|---|
| vi: Cortical GM − Cerebral WM | 20.3 / 11.6 / 0.55 | 40.8 / 13.9 / 0.59 | 18.7 / 15.6 / 0.94 | 32.7 / 15.9 / 0.76 | 27.6 / 12.8 / 1.00 |
| vi: Thalamus − Cerebral WM | 2.7 / 1.3 / 1.03 | 1.1 / 0.4 / 0.34 | 4.4 / 2.5 / 2.71 | 2.0 / 0.6 / 0.68 | 2.2 / 1.0 / 1.00 |
| vi: Putamen − Cerebral WM | 13.9 / 5.6 / 0.66 | 21.8 / 4.5 / 0.72 | 16.7 / 6.3 / 1.24 | 21.2 / 4.1 / 0.89 | 18.5 / 4.5 / 1.00 |
| vi: Cortical GM − Thalamus | 10.4 / 7.6 / 0.51 | 19.8 / 10.7 / 0.61 | 11.0 / 7.2 / 0.79 | 18.2 / 9.9 / 0.77 | 19.7 / 13.4 / 1.00 |

![information beyond repeatability](figures/multidelta_information.png)

## Real versus magnitude data

**A8_all BAYES**: mean ± SD of (mag − real)/real across sessions (N sessions)

| region | k_io | rho | V | v_i |
|---|---|---|---|---|
| Cortical GM | -21% ± 2% (N=14) | -7% ± 1% (N=14) | +1% ± 1% (N=14) | -7% ± 1% (N=14) |
| Cerebral WM | -7% ± 1% (N=14) | +2% ± 1% (N=14) | -5% ± 1% (N=14) | -3% ± 1% (N=14) |
| Thalamus | -22% ± 1% (N=14) | +4% ± 2% (N=14) | -18% ± 2% (N=14) | -13% ± 1% (N=14) |
| Caudate | -35% ± 5% (N=14) | -9% ± 3% (N=14) | -3% ± 4% (N=14) | -15% ± 2% (N=14) |
| Putamen | -31% ± 2% (N=14) | -5% ± 3% (N=14) | -9% ± 4% (N=14) | -15% ± 1% (N=14) |
| Hippocampus | -27% ± 2% (N=14) | -4% ± 2% (N=14) | -11% ± 3% (N=14) | -18% ± 2% (N=14) |
| Cerebellar cortex | -7% ± 2% (N=14) | -1% ± 1% (N=14) | -2% ± 1% (N=14) | -3% ± 1% (N=14) |
| Cerebellar WM | -8% ± 2% (N=14) | +2% ± 1% (N=14) | -5% ± 1% (N=14) | -3% ± 1% (N=14) |
| Brainstem | -16% ± 2% (N=14) | +8% ± 2% (N=14) | -14% ± 2% (N=14) | -8% ± 1% (N=14) |

**A8_all MAP**: mean ± SD of (mag − real)/real across sessions (N sessions)

| region | k_io | rho | V | v_i |
|---|---|---|---|---|
| Cortical GM | -23% ± 3% (N=14) | -5% ± 5% (N=14) | +4% ± 9% (N=14) | -9% ± 2% (N=14) |
| Cerebral WM | -7% ± 2% (N=14) | +3% ± 5% (N=14) | -0% ± 0% (N=14) | -4% ± 2% (N=14) |
| Thalamus | -21% ± 3% (N=14) | +5% ± 6% (N=14) | -17% ± 5% (N=14) | -13% ± 2% (N=14) |
| Caudate | -31% ± 5% (N=14) | -10% ± 5% (N=14) | -2% ± 5% (N=14) | -15% ± 2% (N=14) |
| Putamen | -29% ± 5% (N=14) | -6% ± 5% (N=14) | -9% ± 7% (N=14) | -14% ± 1% (N=14) |
| Hippocampus | -27% ± 3% (N=14) | -4% ± 5% (N=14) | -6% ± 9% (N=14) | -18% ± 2% (N=14) |
| Cerebellar cortex | -7% ± 7% (N=14) | +0% ± 0% (N=14) | -1% ± 4% (N=14) | -2% ± 2% (N=14) |
| Cerebellar WM | -8% ± 2% (N=14) | +2% ± 5% (N=14) | -4% ± 7% (N=14) | -3% ± 2% (N=14) |
| Brainstem | -16% ± 2% (N=14) | +7% ± 6% (N=14) | -14% ± 5% (N=14) | -8% ± 2% (N=14) |

**A3_mixA BAYES**: mean ± SD of (mag − real)/real across sessions (N sessions)

| region | k_io | rho | V | v_i |
|---|---|---|---|---|
| Cortical GM | -9% ± 2% (N=14) | -1% ± 1% (N=14) | -4% ± 1% (N=14) | -4% ± 1% (N=14) |
| Cerebral WM | -7% ± 2% (N=14) | +3% ± 2% (N=14) | -7% ± 1% (N=14) | -4% ± 1% (N=14) |
| Thalamus | -27% ± 3% (N=14) | +6% ± 3% (N=14) | -21% ± 2% (N=14) | -18% ± 2% (N=14) |
| Caudate | -24% ± 4% (N=14) | -5% ± 3% (N=14) | -8% ± 3% (N=14) | -13% ± 3% (N=14) |
| Putamen | -32% ± 4% (N=14) | -3% ± 2% (N=14) | -14% ± 4% (N=14) | -18% ± 4% (N=14) |
| Hippocampus | -30% ± 3% (N=14) | -4% ± 2% (N=14) | -13% ± 3% (N=14) | -18% ± 3% (N=14) |
| Cerebellar cortex | -7% ± 2% (N=14) | -0% ± 1% (N=14) | -2% ± 1% (N=14) | -3% ± 1% (N=14) |
| Cerebellar WM | -8% ± 2% (N=14) | +3% ± 1% (N=14) | -7% ± 2% (N=14) | -3% ± 1% (N=14) |
| Brainstem | -15% ± 2% (N=14) | +9% ± 2% (N=14) | -16% ± 2% (N=14) | -9% ± 1% (N=14) |

## Δ-consistency (A2/A1 single-Δ pair, A4/A3 mixed pair)

Set `main` (ses-01): ratio of regional medians, mean ± SD across subjects

| region | A2/A1 k_io | A2/A1 rho | A2/A1 V | A2/A1 v_i | A4/A3 k_io | A4/A3 rho | A4/A3 V | A4/A3 v_i |
|---|---|---|---|---|---|---|---|---|
| Cortical GM | 0.90 ± 0.16 | 1.68 ± 0.38 | 1.27 ± 0.14 | 0.97 ± 0.01 | 0.87 ± 0.04 | 0.83 ± 0.04 | 1.25 ± 0.04 | 1.01 ± 0.02 |
| Cerebral WM | 0.47 ± 0.01 | 0.78 ± 0.01 | 1.71 ± 0.06 | 0.96 ± 0.02 | 1.02 ± 0.04 | 0.92 ± 0.01 | 1.21 ± 0.03 | 1.13 ± 0.03 |
| Thalamus | 0.50 ± 0.02 | 0.80 ± 0.02 | 1.74 ± 0.17 | 0.94 ± 0.02 | 0.90 ± 0.04 | 0.85 ± 0.03 | 1.23 ± 0.06 | 1.07 ± 0.04 |
| Caudate | 0.70 ± 0.15 | 1.13 ± 0.29 | 1.54 ± 0.21 | 0.96 ± 0.02 | 0.82 ± 0.07 | 0.79 ± 0.05 | 1.28 ± 0.06 | 1.01 ± 0.02 |
| Putamen | 0.58 ± 0.09 | 0.90 ± 0.09 | 1.73 ± 0.06 | 0.96 ± 0.02 | 0.84 ± 0.04 | 0.82 ± 0.03 | 1.26 ± 0.05 | 1.03 ± 0.04 |
| Hippocampus | 0.59 ± 0.08 | 0.93 ± 0.12 | 1.80 ± 0.11 | 0.96 ± 0.03 | 0.85 ± 0.04 | 0.82 ± 0.04 | 1.20 ± 0.04 | 1.01 ± 0.02 |
| Cerebellar cortex | 0.52 ± 0.02 | 0.75 ± 0.01 | 2.03 ± 0.08 | 0.96 ± 0.02 | 0.88 ± 0.07 | 0.95 ± 0.03 | 1.09 ± 0.03 | 1.02 ± 0.04 |
| Cerebellar WM | 0.52 ± 0.02 | 0.77 ± 0.03 | 1.79 ± 0.10 | 0.99 ± 0.03 | 1.09 ± 0.05 | 0.92 ± 0.02 | 1.22 ± 0.05 | 1.15 ± 0.04 |
| Brainstem | 0.49 ± 0.02 | 0.77 ± 0.02 | 1.73 ± 0.08 | 0.98 ± 0.02 | 1.06 ± 0.03 | 0.89 ± 0.02 | 1.25 ± 0.05 | 1.14 ± 0.03 |

Set `mag_all` (ses-01): ratio of regional medians, mean ± SD across subjects

| region | A2/A1 k_io | A2/A1 rho | A2/A1 V | A2/A1 v_i | A4/A3 k_io | A4/A3 rho | A4/A3 V | A4/A3 v_i |
|---|---|---|---|---|---|---|---|---|
| Cortical GM | 0.77 ± 0.05 | 1.36 ± 0.12 | 1.39 ± 0.06 | 0.96 ± 0.01 | 0.85 ± 0.03 | 0.80 ± 0.03 | 1.25 ± 0.04 | 1.00 ± 0.01 |
| Cerebral WM | 0.47 ± 0.01 | 0.79 ± 0.01 | 1.69 ± 0.04 | 0.96 ± 0.02 | 1.02 ± 0.04 | 0.91 ± 0.01 | 1.22 ± 0.03 | 1.13 ± 0.03 |
| Thalamus | 0.49 ± 0.01 | 0.81 ± 0.02 | 1.62 ± 0.08 | 0.95 ± 0.02 | 0.91 ± 0.02 | 0.83 ± 0.02 | 1.28 ± 0.05 | 1.09 ± 0.03 |
| Caudate | 0.56 ± 0.03 | 0.88 ± 0.04 | 1.71 ± 0.07 | 0.94 ± 0.02 | 0.75 ± 0.05 | 0.75 ± 0.04 | 1.30 ± 0.05 | 0.99 ± 0.03 |
| Putamen | 0.51 ± 0.02 | 0.82 ± 0.02 | 1.73 ± 0.07 | 0.95 ± 0.02 | 0.82 ± 0.05 | 0.78 ± 0.02 | 1.31 ± 0.04 | 1.04 ± 0.04 |
| Hippocampus | 0.51 ± 0.02 | 0.81 ± 0.02 | 1.78 ± 0.10 | 0.94 ± 0.03 | 0.81 ± 0.02 | 0.80 ± 0.02 | 1.21 ± 0.03 | 1.01 ± 0.03 |
| Cerebellar cortex | 0.52 ± 0.01 | 0.76 ± 0.01 | 1.99 ± 0.06 | 0.96 ± 0.02 | 0.88 ± 0.07 | 0.93 ± 0.03 | 1.10 ± 0.02 | 1.03 ± 0.04 |
| Cerebellar WM | 0.52 ± 0.02 | 0.78 ± 0.02 | 1.75 ± 0.08 | 0.99 ± 0.02 | 1.09 ± 0.04 | 0.91 ± 0.02 | 1.23 ± 0.05 | 1.15 ± 0.03 |
| Brainstem | 0.50 ± 0.02 | 0.78 ± 0.01 | 1.68 ± 0.05 | 0.99 ± 0.02 | 1.05 ± 0.03 | 0.88 ± 0.02 | 1.28 ± 0.04 | 1.15 ± 0.03 |

Set `real_only` (ses-01): ratio of regional medians, mean ± SD across subjects

| region | A2/A1 k_io | A2/A1 rho | A2/A1 V | A2/A1 v_i | A4/A3 k_io | A4/A3 rho | A4/A3 V | A4/A3 v_i |
|---|---|---|---|---|---|---|---|---|
| Cortical GM | 1.04 ± 0.08 | 1.99 ± 0.20 | 1.15 ± 0.06 | 0.98 ± 0.01 | 0.90 ± 0.03 | 0.85 ± 0.04 | 1.25 ± 0.05 | 1.03 ± 0.01 |
| Cerebral WM | 0.48 ± 0.01 | 0.78 ± 0.01 | 1.74 ± 0.04 | 0.95 ± 0.02 | 1.02 ± 0.04 | 0.92 ± 0.01 | 1.20 ± 0.02 | 1.13 ± 0.02 |
| Thalamus | 0.51 ± 0.01 | 0.78 ± 0.02 | 1.87 ± 0.10 | 0.93 ± 0.02 | 0.89 ± 0.05 | 0.87 ± 0.03 | 1.20 ± 0.05 | 1.05 ± 0.04 |
| Caudate | 0.83 ± 0.08 | 1.37 ± 0.18 | 1.38 ± 0.13 | 0.98 ± 0.01 | 0.86 ± 0.04 | 0.81 ± 0.06 | 1.27 ± 0.08 | 1.01 ± 0.01 |
| Putamen | 0.65 ± 0.05 | 0.97 ± 0.07 | 1.75 ± 0.07 | 0.98 ± 0.02 | 0.85 ± 0.04 | 0.83 ± 0.03 | 1.23 ± 0.04 | 1.01 ± 0.01 |
| Hippocampus | 0.66 ± 0.03 | 1.03 ± 0.05 | 1.85 ± 0.08 | 0.98 ± 0.02 | 0.87 ± 0.04 | 0.84 ± 0.04 | 1.20 ± 0.04 | 1.01 ± 0.01 |
| Cerebellar cortex | 0.52 ± 0.02 | 0.75 ± 0.01 | 2.06 ± 0.07 | 0.96 ± 0.02 | 0.89 ± 0.08 | 0.96 ± 0.03 | 1.07 ± 0.02 | 1.01 ± 0.03 |
| Cerebellar WM | 0.51 ± 0.02 | 0.76 ± 0.02 | 1.85 ± 0.07 | 0.99 ± 0.03 | 1.09 ± 0.05 | 0.93 ± 0.02 | 1.21 ± 0.04 | 1.15 ± 0.04 |
| Brainstem | 0.49 ± 0.02 | 0.76 ± 0.02 | 1.79 ± 0.05 | 0.97 ± 0.03 | 1.07 ± 0.03 | 0.91 ± 0.02 | 1.23 ± 0.04 | 1.14 ± 0.03 |

## Voxelwise test-retest
Mean over 7 pair(s); cortical GM and cerebral WM shown (all regions in `test_retest_voxelwise.csv`). Entries: Pearson r / voxelwise wCV / ICC(3,1) across voxels; in brackets r and wCV with ses-01 smoothed by sigma = 0.41 voxel (the equivalent of linear interpolation applied to ses-02).

| fit | region | k_io | rho | V | v_i |
|---|---|---|---|---|---|
| A1_D19 bayes | Cortical GM | 0.63 / 0.20 / 0.58 [0.65, 0.15] | 0.84 / 0.24 / 0.82 [0.86, 0.20] | 0.69 / 0.23 / 0.67 [0.72, 0.20] | 0.71 / 0.06 / 0.68 [0.73, 0.05] |
| A1_D19 bayes | Cerebral WM | 0.70 / 0.11 / 0.68 [0.75, 0.09] | 0.79 / 0.12 / 0.79 [0.84, 0.10] | 0.79 / 0.17 / 0.77 [0.83, 0.14] | 0.79 / 0.06 / 0.78 [0.82, 0.05] |
| A2_D49 bayes | Cortical GM | 0.72 / 0.14 / 0.70 [0.75, 0.12] | 0.59 / 0.13 / 0.56 [0.63, 0.11] | 0.67 / 0.15 / 0.66 [0.71, 0.13] | 0.63 / 0.06 / 0.61 [0.66, 0.06] |
| A2_D49 bayes | Cerebral WM | 0.83 / 0.11 / 0.82 [0.86, 0.09] | 0.42 / 0.10 / 0.41 [0.46, 0.09] | 0.75 / 0.17 / 0.74 [0.79, 0.15] | 0.74 / 0.06 / 0.73 [0.78, 0.05] |
| A3_mixA bayes | Cortical GM | 0.69 / 0.16 / 0.67 [0.72, 0.14] | 0.60 / 0.21 / 0.55 [0.63, 0.18] | 0.51 / 0.20 / 0.50 [0.55, 0.17] | 0.72 / 0.06 / 0.70 [0.75, 0.05] |
| A3_mixA bayes | Cerebral WM | 0.82 / 0.16 / 0.82 [0.86, 0.14] | 0.58 / 0.12 / 0.53 [0.61, 0.11] | 0.68 / 0.13 / 0.66 [0.72, 0.11] | 0.81 / 0.08 / 0.80 [0.84, 0.07] |
| A4_mixB bayes | Cortical GM | 0.62 / 0.18 / 0.60 [0.66, 0.16] | 0.58 / 0.23 / 0.54 [0.61, 0.21] | 0.62 / 0.23 / 0.60 [0.64, 0.21] | 0.69 / 0.06 / 0.67 [0.72, 0.06] |
| A4_mixB bayes | Cerebral WM | 0.78 / 0.16 / 0.78 [0.82, 0.14] | 0.55 / 0.12 / 0.52 [0.57, 0.11] | 0.73 / 0.11 / 0.71 [0.76, 0.10] | 0.76 / 0.07 / 0.75 [0.80, 0.06] |
| A8_all bayes | Cortical GM | 0.72 / 0.18 / 0.69 [0.75, 0.16] | 0.64 / 0.18 / 0.59 [0.67, 0.16] | 0.59 / 0.16 / 0.59 [0.62, 0.14] | 0.69 / 0.08 / 0.67 [0.72, 0.07] |
| A8_all bayes | Cerebral WM | 0.84 / 0.14 / 0.84 [0.88, 0.11] | 0.67 / 0.08 / 0.64 [0.71, 0.08] | 0.80 / 0.08 / 0.79 [0.83, 0.07] | 0.85 / 0.06 / 0.84 [0.88, 0.05] |
| A8_all map | Cortical GM | 0.64 / 0.23 / 0.60 [0.67, 0.20] | 0.60 / 0.19 / 0.55 [0.64, 0.17] | 0.54 / 0.17 / 0.53 [0.57, 0.14] | 0.67 / 0.10 / 0.64 [0.69, 0.09] |
| A8_all map | Cerebral WM | 0.78 / 0.15 / 0.78 [0.84, 0.12] | 0.64 / 0.09 / 0.61 [0.68, 0.08] | 0.77 / 0.09 / 0.76 [0.81, 0.08] | 0.82 / 0.07 / 0.81 [0.86, 0.06] |

## QC
- FOV: 54 session x part masks examined; in-plane (A-P, S-I) 220 mm, left-right (slice axis) 132, 140, 148, 156 mm. The brain mask touches a lateral (left-right) FOV face in 43/54 masks; median fraction of brain-mask voxels in the outermost 2 slices of the two lateral faces: 0.51% (max 1.22%). Anterior-posterior / superior-inferior faces touched in 1 masks (full per-face fractions in `outputs/qc_fov.csv`).
- Lateral-edge description (no automatic flag): for 54 session-parts (54 with A8 Bayes, 0 with the MAP fallback while Bayes is missing), median A8 v_i, rho and k_io of cortical GM within 10 mm of each lateral FOV face versus the interior (>= 10 mm from both faces), in `outputs/qc_fov.csv` (`med_{vi,rho,kio}_gm_{left10mm,right10mm,interior}`; the k_io fraction above the cohort P99 is kept as `frac_kio_gt_p99_*`). The montages are judged visually.

Median cortical-GM A8 values within 10 mm of the left (L) / right (R) FOV face versus interior (int.):

| sub | ses | part | A8 | v_i L | v_i R | v_i int. | rho L | rho R | rho int. |
|---|---|---|---|---|---|---|---|---|---|
| sub-001 | ses-01 | real | bayes | 0.891 | 0.899 | 0.859 | 1.07 | 0.97 | 1.1 |
| sub-001 | ses-01 | mag | bayes | 0.858 | 0.856 | 0.786 | 1.01 | 0.892 | 1.04 |
| sub-001 | ses-02 | real | bayes | 0.857 | 0.899 | 0.846 | 1.14 | 0.863 | 1.1 |
| sub-001 | ses-02 | mag | bayes | 0.8 | 0.854 | 0.776 | 1.01 | 0.846 | 1.03 |
| sub-002 | ses-01 | real | bayes | 0.914 | 0.913 | 0.894 | 1.17 | 1.12 | 1.16 |
| sub-002 | ses-01 | mag | bayes | 0.894 | 0.882 | 0.84 | 1.13 | 1.02 | 1.08 |
| sub-002 | ses-02 | real | bayes | 0.899 | 0.906 | 0.868 | 1.08 | 1.05 | 1.06 |
| sub-002 | ses-02 | mag | bayes | 0.848 | 0.893 | 0.797 | 1.01 | 1.01 | 1.01 |
| sub-003 | ses-01 | real | bayes | 0.917 | 0.901 | 0.897 | 1.22 | 1.11 | 1.15 |
| sub-003 | ses-01 | mag | bayes | 0.904 | 0.885 | 0.848 | 1.16 | 1.03 | 1.08 |
| sub-003 | ses-02 | real | bayes | 0.915 | 0.907 | 0.884 | 1.13 | 1.09 | 1.11 |
| sub-003 | ses-02 | mag | bayes | 0.9 | 0.887 | 0.82 | 1.11 | 1.05 | 1.04 |
| sub-004 | ses-01 | real | bayes | 0.917 | 0.916 | 0.885 | 1.12 | 1.06 | 1.11 |
| sub-004 | ses-01 | mag | bayes | 0.895 | 0.898 | 0.821 | 1.08 | 0.991 | 1.03 |
| sub-004 | ses-02 | real | bayes | 0.91 | 0.913 | 0.878 | 1.15 | 1.07 | 1.1 |
| sub-004 | ses-02 | mag | bayes | 0.883 | 0.896 | 0.809 | 1.08 | 1.02 | 1.03 |
| sub-005 | ses-01 | real | bayes | 0.904 | 0.938 | 0.903 | 1.13 | 1.21 | 1.22 |
| sub-005 | ses-01 | mag | bayes | 0.871 | 0.924 | 0.853 | 1.01 | 1.22 | 1.12 |
| sub-005 | ses-02 | real | bayes | 0.926 | 0.885 | 0.903 | 1.15 | 1.03 | 1.18 |
| sub-005 | ses-02 | mag | bayes | 0.907 | 0.856 | 0.849 | 1.06 | 1.03 | 1.09 |
| sub-006 | ses-01 | real | bayes | 0.897 | 0.894 | 0.886 | 1.21 | 1.03 | 1.21 |
| sub-006 | ses-01 | mag | bayes | 0.866 | 0.876 | 0.817 | 1.08 | 1 | 1.11 |
| sub-006 | ses-02 | real | bayes | 0.917 | 0.915 | 0.887 | 1.16 | 1.1 | 1.14 |
| sub-006 | ses-02 | mag | bayes | 0.902 | 0.892 | 0.81 | 1.11 | 1.04 | 1.06 |
| sub-007 | ses-01 | real | bayes | 0.898 | 0.901 | 0.884 | 1.17 | 1.13 | 1.19 |
| sub-007 | ses-01 | mag | bayes | 0.892 | 0.879 | 0.823 | 1.17 | 1.12 | 1.12 |
| sub-007 | ses-02 | real | bayes | 0.881 | 0.893 | 0.874 | 1.03 | 1.06 | 1.14 |
| sub-007 | ses-02 | mag | bayes | 0.85 | 0.869 | 0.804 | 0.977 | 1.09 | 1.07 |
| sub-008 | ses-01 | real | bayes | 0.923 | 0.91 | 0.9 | 1.22 | 1.17 | 1.13 |
| sub-008 | ses-01 | mag | bayes | 0.9 | 0.872 | 0.835 | 1.19 | 1.03 | 1.05 |
| sub-009 | ses-01 | real | bayes | 0.921 | 0.918 | 0.897 | 1.19 | 1.11 | 1.16 |
| sub-009 | ses-01 | mag | bayes | 0.893 | 0.898 | 0.838 | 1.14 | 1.06 | 1.08 |
| sub-010 | ses-01 | real | bayes | 0.914 | 0.915 | 0.897 | 1.19 | 1.14 | 1.19 |
| sub-010 | ses-01 | mag | bayes | 0.904 | 0.905 | 0.844 | 1.13 | 1.13 | 1.12 |
| sub-011 | ses-01 | real | bayes | 0.918 | 0.917 | 0.902 | 1.12 | 1.08 | 1.17 |
| sub-011 | ses-01 | mag | bayes | 0.9 | 0.911 | 0.856 | 1.04 | 1.03 | 1.09 |
| sub-012 | ses-01 | real | bayes | 0.871 | 0.885 | 0.825 | 1 | 1.02 | 1.03 |
| sub-012 | ses-01 | mag | bayes | 0.832 | 0.856 | 0.751 | 0.954 | 0.992 | 0.98 |
| sub-013 | ses-01 | real | bayes | 0.915 | 0.919 | 0.893 | 1.15 | 1.15 | 1.18 |
| sub-013 | ses-01 | mag | bayes | 0.878 | 0.897 | 0.83 | 1.07 | 1.08 | 1.09 |
| sub-014 | ses-01 | real | bayes | 0.884 | 0.896 | 0.856 | 1.09 | 1.11 | 1.1 |
| sub-014 | ses-01 | mag | bayes | 0.847 | 0.874 | 0.79 | 1.01 | 1.02 | 1.03 |
| sub-015 | ses-01 | mag | bayes | 0.9 | 0.906 | 0.844 | 0.993 | 1.06 | 1.09 |
| sub-016 | ses-01 | mag | bayes | 0.888 | 0.87 | 0.793 | 1.06 | 0.988 | 1.04 |
| sub-017 | ses-01 | mag | bayes | 0.852 |  | 0.778 | 0.992 |  | 1.06 |
| sub-018 | ses-01 | mag | bayes | 0.893 | 0.874 | 0.823 | 1.17 | 1.02 | 1.1 |
| sub-019 | ses-01 | mag | bayes | 0.863 | 0.872 | 0.801 | 1.06 | 1.07 | 1.04 |
| sub-020 | ses-01 | mag | bayes | 0.903 | 0.892 | 0.826 | 1.07 | 1.11 | 1.08 |
| sub-021 | ses-01 | mag | bayes | 0.846 | 0.901 | 0.813 | 0.943 | 1.03 | 1.04 |
| sub-022 | ses-01 | mag | bayes | 0.818 | 0.756 | 0.759 | 0.922 | 0.837 | 1 |
| sub-023 | ses-01 | mag | bayes | 0.83 | 0.859 | 0.766 | 1.08 | 1.02 | 1.04 |
| sub-024 | ses-01 | mag | bayes | 0.877 | 0.867 | 0.782 | 1.07 | 1.03 | 1.04 |
| sub-025 | ses-01 | mag | bayes | 0.869 | 0.89 | 0.817 | 1.04 | 0.993 | 1.07 |
| sub-026 | ses-01 | mag | bayes | 0.866 | 0.888 | 0.791 | 0.999 | 1.07 | 1.02 |

- Montages `figures/qc_edge_artifact_montage.png` (part-real sessions) and `figures/qc_edge_artifact_montage_mag.png` (magnitude-only sessions): per session the axial slice with most thalamus voxels, row 1 = A8 v_i, row 2 = A8 rho, identical display limits. In sub-001 the patch is in right middle/inferior temporal cortex about 6-24 mm from the right lateral FOV face (slice z about 69), most visible in v_i and rho.

**Registration QC (ses-02 -> ses-01, rigid, mutual information)**

| sub | NCC b0 before | NCC b0 after | NCC b2400 before | NCC b2400 after | |translation| mm | rotation deg |
|---|---|---|---|---|---|---|
| sub-001 | 0.370 | 0.979 | 0.443 | 0.977 | 9.517 | 5.164 |
| sub-002 | 0.357 | 0.965 | 0.348 | 0.970 | 15.271 | 3.599 |
| sub-003 | -0.115 | 0.927 | -0.034 | 0.865 | 23.652 | 6.582 |
| sub-004 | 0.615 | 0.948 | 0.670 | 0.948 | 4.148 | 1.223 |
| sub-005 | 0.586 | 0.978 | 0.691 | 0.979 | 4.310 | 1.590 |
| sub-006 | 0.224 | 0.962 | 0.377 | 0.936 | 8.427 | 7.981 |
| sub-007 | 0.101 | 0.943 | 0.325 | 0.962 | 14.772 | 5.962 |

![edge artifact montage](figures/qc_edge_artifact_montage.png)

## Representative subject for the map grid
Selected **sub-002** (ses-01 part-real; root-sum-square relative deviation of its A8 GM/WM medians from the cohort median 0.034; cohort of 14). See `figures/map_grid_representative.png`.

## Figures

`cohort_boxstrip_{kio,rho,V,vi}.png`, `test_retest_scatter.png`, `test_retest_bland_altman.png`, `multidelta_reproducibility.png`, `map_grid_representative.png`, `qc_edge_artifact_montage.png`, `qc_registration_sub-NNN.png` (those present in `figures/`).

## Caveats

1. **FOV clipping.** The DWI field of view is only 132-140 mm wide in the left-right direction (66-70 slices of 2 mm), so the lateral brain
   edges (temporal/lateral convexity cortex) are clipped in every session; see the QC section for the fraction of mask voxels in the outer slices.
   Lateral cortical estimates are therefore less reliable and the regional medians of cortical GM include these edge voxels.
2. **sub-001 right lateral temporal artifact.** In sub-001 a patch of high k_io, rho, V and v_i is seen in the right lateral temporal lobe near the
   FOV edge (A2-A8; `analysis/cdmd_delta_comparison/figures/fig_maps_bayes_grid.png`). Whether other subjects show it is addressed by the montage
   and `outputs/qc_fov.csv`; see the QC section. It is part of sub-001's regional medians and not removed.
3. **Direction averaging.** The b = 1500 and 2300 shells average 32 directions, all other shells 64 (the prep step records the true counts), so
   per-shell noise is not uniform while the fit uses a single sigma_m.  Deviations from sub-001's direction counts (`outputs/shell_deviations.csv`): sub-002 ses-02 real delta 19 b=6000: 60/64 directions; sub-002 ses-02 mag delta 19 b=6000: 60/64 directions.
4. **Library window.** The b = 2300 and 2400 columns are interpolated library columns just below the validated b window of the library; every arm
   contains at least one of them (A1, A3: b = 2400; A2, A4: b = 2300; A8: both).
5. **MAP residuals ~1.7x noise.** MAP residuals of the A8 fit are about 1.7x what the measured noise predicts (`outputs/sigma/sigma_summary.csv`: tissue MAP residual RMS / shell-noise sigma = 1.61 median, range 1.11-1.85 over 54 session x part entries; this is where the global sigma_m = 0.010934 comes from, about 1.7x the noise-implied sigma of sub-001). The Bayes posterior SDs
   are computed at the global sigma_m, which is chosen to match this residual level, so the relative posterior SD reflects model misfit as well as noise.
6. **Cortical GM versus literature.** Cortical GM estimates disagree with Springer's MADI II by about a factor of 10 (cause unresolved; see
   `literature_expected_values.md`), so absolute values should not be interpreted as cell densities without that being resolved.
7. **Test-retest power.** n = 7 same-day rescan pairs (sub-001..007; the rescan includes repositioning) gives wide confidence intervals for wCV
   and especially for ICC (the between-subject range of only 7 subjects is small for many regions; rescan subset age 22-72 y, see `demographics.md`). Same-day test-retest excludes biological and day-to-day variability; wCV is a lower bound for longitudinal reproducibility.
   Cells in the multi-Delta comparison share subjects and regions and are not independent.
8. **Magnitude noise floor.** Magnitude data (all 26 subjects; the only data for sub-015..026) are biased by the Rician noise floor at high b and
   are noisier in the fit; the real-vs-magnitude table quantifies the bias on the 14 subjects with both. The pooled `main` set (CSVs only, not recommended) mixes part-real
   (sub-001..014) and magnitude (sub-015..026) subjects: this is a confound for between-subject CV and for any group comparison, and `real_only` /
   `mag_all` sets are provided for sensitivity.
9. **Voxelwise registration.** ses-02 maps are rigidly resampled (linear, with mask-normalised interpolation) into ses-01 space; interpolation smooths
   ses-02 only, i.e. ses-02 noise is reduced relative to ses-01 (asymmetric noise), which biases voxelwise r and wCV relative to a retest without resampling and cannot be removed exactly. A sensitivity analysis smooths ses-01
   with the equivalent Gaussian (sigma = 0.41 voxel). Residual misregistration (sub-voxel, plus slice-wise distortion/eddy residuals that a rigid
   transform cannot model) lowers voxelwise agreement.
10. **Demographics.** Only group summaries are public (age 22-72 y, mean 36.8, 17 F / 9 M); per-subject age and sex are not available, so no age or sex
    analyses were done.
11. **Exclusions.** CSF is removed by ADC > 1.5e-3 mm^2/s (from the delta = 19 ms b = 1500 shell of the same part), b0 <= 0 and non-positive
    b = 1500 voxels are excluded; exclusion counts per region are in `region_medians.csv`.
12. **Global sigma_m.** All Bayes fits use the single global sigma_m = 0.010934 (sub-001 part-real); per-session sigma_m values differ (see
    `outputs/sigma/sigma_summary.csv`), so the posterior width does not track each session's own noise level.
13. **Lateral-edge elevation is not unique to sub-001.** Elevated v_i / k_io in cortical GM adjacent to the left-right FOV faces occurs in several sessions:
    sub-001 ses-01 shows a strong right-temporal patch, while sub-002 ses-01/02 and sub-004 ses-02 show milder lateral-edge elevation in the montage
    (visual impression, `figures/qc_edge_artifact_montage.png`). Edge versus interior medians across sessions: real (n = 21 sessions): median cortical-GM A8 v_i left edge / right edge / interior = 0.914 / 0.907 / 0.886, k_io = 79 / 78 / 68 s^-1, rho = 1.15 / 1.09 / 1.14; edge > interior in v_i for 21/21 (left) and 20/21 (right) sessions; mag (n = 33 sessions): median cortical-GM A8 v_i left edge / right edge / interior = 0.878 / 0.884 / 0.817, k_io = 68 / 69 / 51 s^-1, rho = 1.06 / 1.03 / 1.06; edge > interior in v_i for 33/33 (left) and 31/33 (right) sessions. sub-001 ses-01: v_i 0.891 / 0.899 / 0.859, k_io 79 / 68 / 61. (`outputs/qc_fov.csv`, columns `med_{vi,rho,kio}_gm_{left10mm,right10mm,interior}`; cortical GM within 10 mm of the left / right FOV face versus >= 10 mm from both faces.)
    Part of the edge-minus-interior difference is expected from anatomy (lateral convexity cortex versus medial/deep cortex), so the difference alone does not isolate an artifact. The cause is not established. One untested hypothesis is a residual spatial b-value error from gradient nonlinearity far from isocenter on the
    Connectom scanner; the CDMD zips contain no per-voxel gradient-deviation maps, so this cannot be tested or corrected here.
14. **Repeatability is not information.** Single-Delta arms (A1, A2) have the lowest test-retest wCV for k_io, rho and v_i and the lowest between-subject CV for k_io, but their posteriors are
    close to the library prior for rho (posterior/prior SD ratio about 1) and wide for k_io; low variability across repeated scans or subjects is
    expected for a prior-dominated posterior mean. See the prior-shrinkage, agreement-with-A8 and discriminability tables above.

## Comparison with literature

Cohort values: A8 (all 9 shells) Bayes, part-real data, ses-01, mean ± SD across subjects of the regional medians, n = 14 (sub-001..014). Literature sources, evidence tags and DOIs are in `literature_expected_values.md`. MADI II values come from one 54-year-old subject, one slice, as medians with FWHM ranges (Springer et al. 2023, NMR Biomed 36:e4782, Table 2, verified against the PDF). Units: k_io s⁻¹, ρ 10⁶ cells/µL, V pL.

| Region | CDMD A8 k_io | MADI II k_io | CDMD A8 ρ | MADI II ρ | histology ρ (all cells) | CDMD A8 V | MADI II V | CDMD A8 v_i | v_i reference |
|---|---|---|---|---|---|---|---|---|---|
| Cortical GM | 69 ± 5 | 6.6 (3–72) | 1.15 ± 0.05 | 0.11 | 0.04–0.10 (neurons 0.03–0.08) | 0.76 ± 0.02 | 6.0 (0.5–10) | 0.89 ± 0.02 | ≈ 0.8 (MADI II map; 1 − α_ECS ≈ 0.77–0.8) |
| Cerebral WM | 22 ± 1 | 22 (12–42) | 1.20 ± 0.04 | 0.69 | 0.02–0.2 (mostly glia; secondary sources) | 0.52 ± 0.01 | 0.91 (0.5–4) | 0.62 ± 0.02 | 0.63 (MADI II ρ·V) |
| Thalamus | 30 ± 2 | 22 (3–72) | 1.08 ± 0.05 | 0.62 | not verified (human) | 0.62 ± 0.03 | 1.2 (0.5–9) | 0.64 ± 0.02 | 0.74 (MADI II ρ·V) |
| Caudate | 59 ± 10 | 40 (3–96), right only | 1.21 ± 0.09 | printed 0.11, probably 1.1 | not verified (human) | 0.70 ± 0.02 | 0.72 (0.5–9) | 0.86 ± 0.05 | ≈ 0.8 |
| Putamen | 45 ± 6 | 17 (3–72) | 1.17 ± 0.06 | 0.29 | not verified (human) | 0.69 ± 0.03 | 2.6 (0.5–9) | 0.80 ± 0.04 | 0.75 (MADI II ρ·V) |
| Hippocampus | 44 ± 3 | no value | 0.96 ± 0.05 | no value | not verified (human) | 0.76 ± 0.03 | no value | 0.72 ± 0.03 | ≈ 0.8 |
| Cerebellar cortex | 35 ± 2 | no value | 1.38 ± 0.11 | no value | 0.55 (whole cerebellum incl. WM, mass-based) | 0.56 ± 0.03 | no value | 0.77 ± 0.03 | ≈ 0.8 |
| Cerebellar WM | 20 ± 1 | no value | 1.52 ± 0.08 | no value | — | 0.44 ± 0.01 | no value | 0.65 ± 0.03 | — |

**Agreement.**
- Cerebral WM k_io (22 s⁻¹) matches MADI II exactly.
- WM v_i matches the product of the MADI II medians (0.62 against 0.63).
- Caudate V matches (0.70 against 0.72).
- Caudate ρ matches if the printed 0.11 ×10⁶ is a typo for 1.1 ×10⁶, as the internal inconsistency of that row suggests. That is inferred, not confirmed.
- Deep-GM k_io is within the MADI II FWHM ranges, although 1.4–2.6× the medians.

**Disagreement.**
- *Cortical GM* is where the cohort and MADI II disagree, by about 10× in k_io (69 against 6.6 s⁻¹) and ρ (1.15 against 0.11 ×10⁶/µL), and about 8× in V (0.76 against 6.0 pL). The cohort GM ρ is also 11–29× the histological total-cell density. Note that MADI II's own precision test on its cortical GM entry returned k_io 11 (3–15) for an input of 6.6, so the published GM k_io is itself poorly constrained.
- *Tissue range is compressed in the cohort.* A8 ρ is 1.0–1.5 ×10⁶/µL and V 0.4–0.8 pL in every region. MADI II spans ρ 0.11–0.69 and V 0.7–6.0 pL. Histology gives GM < WM cellularity. The cohort gets the GM–WM ordering of ρ right (GM slightly lower) but not its size.
- *Cohort v_i* in GM (0.89) is above the ECS-based ≈ 0.77–0.8. In WM and thalamus (0.62–0.64) it is below.

**What the exchange literature can and cannot be compared with.**
- NEXI cortical t_ex ≈ 42 ms (Uhl et al. 2024; ≈ 15–24 s⁻¹ as a rate) measures neurite↔extra-neurite exchange.
- FEXI AXR, 0.3–1.8 s⁻¹ in WM, is an apparent exchange between ADC-defined pools.
- Relaxation-based whole-cell estimates, about 1–2 s⁻¹ (rat in vivo, cultured cells), measure slower whole-cell membrane exchange.
- None of these is the MADI k_io, so they bracket the plausible range rather than test it. The cohort's 20–70 s⁻¹ sits at the fast end of this collection, next to the NEXI-type neurite exchange.

**Rodent context** (Schlegel et al. 2026, rat, 11.75 T, labelled separately).
- Rat corpus callosum (ρ 1.73, V 0.53 pL, k_io 40 s⁻¹) and thalamus (1.35, 0.67, 44) are close to the cohort's WM and thalamus in ρ and V.
- Rat neocortex (0.40, 3.9 pL, 13 s⁻¹) and striatum (0.41, 3.1 pL, 23 s⁻¹) are not: they are large-cell, low-density, like MADI II's human GM.
- In rat MADI, ρ exceeded the histology of the same animals by about 1.7×.

**Magnitude data** (n = 26) are lower than part-real by 21–35% in GM and deep-GM k_io and 7–18% in v_i. So magnitude-only values must not be pooled with part-real values or compared directly with the literature.

**Possible causes of the cortical GM discrepancy** (unresolved, none tested here):
1. Sensitivity: the CDMD shells, Δ 19/49 ms and b up to 9850 s/mm², may be insensitive to large cells (≈ 6 pL, ≈ 22 µm diameter). Their restriction is weak at these Δ, which pushes the match toward small, dense, fast-exchanging library entries.
2. Model and library misfit: MAP residuals are about 1.6× the noise.
3. Partial volume with CSF and WM in thin cortex, at about 2 mm voxels.
4. Cohort differences: MADI II is one older subject at 3 T with a different protocol.
5. Prior: the wide, heavy-tailed V prior.

## Interpretation

Written by the coordinator from the final run (324 fits, 54 session-parts). Primary data: part-real. The test-retest results use 7 pairs and the between-subject results use n = 14.

**1. At a matched shell count, multi-Δ does not make regional medians more repeatable.**
- All arms repeat well at the regional level: test-retest wCV is about 1–5%.
- The single-Δ arms are slightly *more* repeatable than the mixed arms.
  - Median wCV over 9 regions × 4 parameters: A1 1.9%, A2 1.7%, A3 2.7%, A4 2.4%, A8 3.0%.
  - Median ICC(3,1): A1 0.77, A2 0.77, A3 0.64, A4 0.65, A8 0.62.
  - The magnitude data show the same ordering.
- Between-subject CV is also lowest for single Δ: A1 3.3%, A2 3.2%, A3 4.6%, A4 3.8%, A8 4.4% (part-real).
- Taken alone, this would argue against multi-Δ.

**2. The single-Δ repeatability comes from the prior, not from the data.**
- For ρ, the single-Δ posterior SD equals the prior SD: the posterior/prior SD ratio is 1.06 (A1) and 1.10 (A2). The mixed arms give 0.13–0.14 and A8 gives 0.05.
- For k_io the ratio is 0.87 (A1) and 0.40 (A2), against 0.48 (A3), 0.30 (A4) and 0.11 (A8).
- Median relative posterior SD over k_io, ρ and V is 60% (A1) and 84% (A2), against 24% (A3), 21% (A4) and 11% (A8).
- An estimate that the data barely move is repeatable and homogeneous across subjects by construction. Repeatability and between-subject CV therefore cannot by themselves judge a protocol whose posteriors are prior-dominated.

**3. The benefit of multi-Δ is identifiability and protocol consistency.** All values in this point are part-real, n = 14.
- *Single-Δ protocols disagree with each other.*
  - The two single-Δ arms differ by 2.0× in GM ρ (A2/A1 = 1.99 ± 0.20) and in WM k_io (A2/A1 = 0.48 ± 0.01).
  - The two mixed-Δ arms agree within 0.85–1.25 in every region and parameter.
- *Mixed-Δ arms agree with the all-shell fit; single-Δ arms do not.*
  - Mixed-Δ arm/A8 ratios of regional medians are 0.84–1.26.
  - A1 is 2.4–2.6× A8 for WM and thalamic k_io and 3.2× for ρ. A2 is 2.1–2.5× A8 for ρ.
  - Voxelwise r with A8, median over regions and parameters: A1 0.53, A2 0.70, A3 0.81, A4 0.76.
  - Caveat: A8 contains every arm's shells and is a reference, not ground truth. The overlap is the same for all four arms.
- *Tissue contrast.*
  - A1 cannot see the GM–WM k_io contrast: its contrast is 0.07× the A8 contrast.
  - A1 and A2 exaggerate the GM–WM ρ contrast 8–49×.
  - A3 reproduces the A8 GM–WM contrast within about 10% for all four parameters (0.90–1.01).
  - Single-Δ arms have high contrast-to-noise, but they measure the wrong contrast.

**4. Voxelwise test-retest after rigid registration** (7 pairs, NCC 0.93–0.98).
- A8 is the most repeatable arm voxelwise in WM: r 0.84 for k_io and 0.85 for v_i.
- In cortical GM the arms are similar, with r 0.6–0.7.
- Voxelwise wCV is 10–25%, against about 2% for regional medians, so regional summaries are what the current SNR supports.

**5. Proposed framing for the abstract.**
- Claim: with the same number of shells, combining two diffusion times makes ρ and V identifiable. Posterior/prior SD for ρ falls from about 1.1 to 0.13. The result also becomes nearly independent of which shells are chosen (mixed arms agree within ±25% with each other and with all 9 shells), and it reproduces the full-protocol tissue contrasts.
- Single-Δ estimates repeat well, but they are prior-driven and protocol-dependent.
- Test-retest repeatability is excellent for all designs (wCV 2–3%, 7 pairs). It is not a discriminating metric here, and should be reported as a property of the cohort, not as the benefit of multi-Δ.

**6. Absolute values.**
- Cerebral WM k_io (22 s⁻¹) and v_i agree with MADI II.
- Cortical GM disagrees about 10× in k_io and ρ and about 8× in V. The cause is unresolved.
- The cohort ρ is 1.0–1.5 ×10⁶/µL in every region, a much narrower tissue range than histology or MADI II. See `literature_comparison.md`.
- Magnitude data bias GM and deep-GM k_io low by 21–35%, so only part-real values should be quoted as absolute numbers.

**Uncertainty, stated plainly.**
- n = 7 test-retest pairs. ICC 95% CIs are very wide (for example, A8 GM k_io 0.82 [−0.01, 0.99]), so ICC differences between arms are not significant. Use wCV.
- The region × parameter cells share subjects, so the cell counts and sign tests are descriptive only.
- The information metrics depend on the library prior: uniform in physical ρ, V and k_io, with v_i 0.40–0.99. A different prior would change the single-Δ numbers most.
- The fits use one global σ_m. MAP residuals are about 1.6× (1.1–1.85×) the noise, so model or normalization misfit remains.
- All data come from one scanner and one site, with healthy adults aged 22–72. Per-subject demographics are not public.
- The cortex near the left-right FOV faces is systematically elevated in v_i and k_io. sub-001 ses-01 has a strong focal patch; the edge elevation is milder but general in the other sessions. The cause is not established.
- b = 2300 and 2400 are interpolated just below the validated library window. b = 1500 and 2300 average 32 directions, and sub-002 ses-02 has 60/64 directions at Δ19 b = 6000.
