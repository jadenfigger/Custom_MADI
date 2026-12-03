# 2× ρ/V library by interpolation

`build_interp_library.py` refines the ρ and V axes of `data/libraries/madi_cdmd_d8_D19-49.npz` from 64 to 127 log-spaced
nodes each (k_io unchanged) by interpolating the simulated signals, with no new Monte Carlo runs. Output:
`data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz`, with 74,664 cellular entries (18,819 original + 55,845 interpolated) in
the same schema, so `scripts/fit_data.py --library` can use it directly.

- **Why.** Between neighbouring original ρ (V) nodes the nine-shell signal changes by a median Δχ² of 6.9 (2.9) at
  σ_m = 0.011, so well-constrained posteriors (mixed, nine shells) fell on a handful of nodes (n_eff 5–10 for All 9).
- **How.** For each k_io, log signal is interpolated in (log V, log(1 − v_i)) with a Clough–Tocher C1 cubic. A thin-plate
  RBF covers the v_i-band edges. Interpolating along ρ or V directly was 3–6× worse near v_i → 1 (see `validation.txt`).
  Prior weights are recomputed with `madi.library.LogGridDefinition`; this reproduces the original weights exactly.
- **Accuracy.** Leave-one-out at twice the refined spacing, in the grey-matter range: median error 0.07 σ_m, 95th
  percentile 0.55 σ_m, 2.9% of nodes above 1 σ_m. Expected to be about 4× smaller at the real spacing.

## Effect on sub-002 (`compare_widths.py` → `compare_widths_sub-002.csv`)

Same 400 voxels per region as `pi_update/posterior_width.py`.

| Quantity | Effect |
|---|---|
| n_eff | ×4 in every protocol (All 9: cortex 7.6 → 28, putamen 5.4 → 21) |
| Posterior means | unchanged within about 1–2% |
| ρ, V widths: single-Δ and mixed | unchanged or slightly wider (≤ 0.02) |
| ρ, V widths: All 9 | cortex ρ 0.070 → 0.088, V 0.075 → 0.082 |
| k_io widths | 0.01–0.13 wider for mixed and All 9 |

The coarse grid slightly understated the widths of well-constrained fits; the single- versus two-Δ contrast is
unchanged. Figures: `abstract/figures_v3/fig2_posteriors_rhoV2x.png`, `fig2_posteriors_voxel_rhoV2x.png`
(`make_abstract_v3_figures.py fig2_fine fig2_voxel_fine`). The cortical All-9 k_io double peak merges into one.

## Cost

| Run | Time |
|---|---|
| One full-brain Bayes fit | ~4× longer (about 12 min instead of 3) |
| Full refit, 7 protocols × 21 sessions | ~29 h serial |
| Re-running only the 400-voxel width analysis for 14 subjects | about an hour |
