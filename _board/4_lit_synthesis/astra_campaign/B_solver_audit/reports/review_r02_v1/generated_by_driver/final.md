# Final Report: `B_solver_audit` — Narrow-Pulse vs. Converged Finite-Pulse Exchange Inference

## 1. Frozen Verdict
- **Primary estimand (`G = E[ell_Fstar - ell_N]` at `SNR=50`)**: **`-0.0069`**, 95% truth-cluster bootstrap design-sensitivity CI **`[-0.0133, -0.0016]`**
- **Primary decision**: **`contradicted`** (`equivalence_within_pm_0.02`)
- **Mechanistic discretization test (simultaneous Bonferroni 98.33% CIs)**:
  - `E[ell_F2 - ell_N]` = `-0.0207`, 98.33% CI `[-0.0293, -0.0131]`
  - `E[ell_Fstar - ell_N]` = `-0.0069`, 98.33% CI `[-0.0149, -0.0005]`
  - `E[ell_F2 - ell_Fstar]` = `-0.0138`, 98.33% CI `[-0.0191, -0.0086]`
  - Forward continuum max error `F8` (`1.904e-04`) < `F2` (`2.895e-03`): **`True`**
  - Discretization creates apparent narrow-pulse advantage in this design: **`False`**

## 2. Provenance, Validity Gates & Negative Control
- **Run ID**: `raw/sol_prod` (`128/128` verified shards, `check_sha256 = 6f1d3429106a7da7...`)
- **Local GO record**: [gate/GO.json](../gate/GO.json) (`17/17` verification checks passed)
- **Validity gates**: all passed = **`True`** (arm failure rates `{'N': 0.0, 'F2': 0.0, 'F8': 0.0, 'Fstar': 0.0}`, production sentinels pass = `True`, 48-start reversal = `False`)
- **Duplicate-`F*` label-swap negative control (`T000`..`T015`, `SNR=50`)**: mean difference `-0.0377`, 95% exact sign-flip null limits `[-0.16624051730139874, 0.16624051730139874]`, `p = 0.6714`
- **Least-favorable truth case for `F*` vs `N`**: `T116` (`tau = 29.35 ms`, `d_i = +0.1016`)
- **Model-mismatch (`70:30` heterogeneous mixture) held-out RMSE (`SNR=50`)**: `{'N': 0.007170687316729, 'F2': 0.0071653083189161665, 'F8': 0.007169435365826895, 'Fstar': 0.0071704044364154906}`

## 3. Exhibits & Tables
- [figures/fig1_continuum_error_vs_cost.png](../figures/fig1_continuum_error_vs_cost.png)
- [figures/fig2_paired_loss_differences.png](../figures/fig2_paired_loss_differences.png)
- [figures/fig3_bound_occupancy.png](../figures/fig3_bound_occupancy.png)
- [figures/fig4_holdout_timing_prediction.png](../figures/fig4_holdout_timing_prediction.png)
- [figures/fig5_profile_and_alt_minima.png](../figures/fig5_profile_and_alt_minima.png)
- Tidy tables: [derived/per_truth_summary.csv](../derived/per_truth_summary.csv), [derived/arm_summary.csv](../derived/arm_summary.csv), [derived/sensitivity.csv](../derived/sensitivity.csv), [derived/outcomes.json](../derived/outcomes.json), [reports/verdict.json](verdict.json)

## 4. Scope Limits & Next Discriminating Action
- **What this test cannot establish**: It does not inspect or replicate undocumented third-party benchmark code, does not model unequal T2, Rician magnitude bias, S0 nuisance estimation, soma/cylinder finite radii, or membrane permeability in living gray matter.
- **Next discriminating action**: Audit the exact forward integrator and pulse-width regime in target benchmark software against the `DOP853` reference waveforms on these frozen 128 truth vectors, and extend timing support beyond two Delta separations when jointly estimating S0 and Rician noise.
