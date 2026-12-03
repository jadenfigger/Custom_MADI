# Exchange and the number of signal features (FIG4)

Figures explaining the 2 Nov 2026 audit paragraph on exchange and signal features. Built 16 Nov 2026.

## The paragraph

> The joint fits also showed how exchange enters the ambiguity. With short-time data alone, fixing exchange at its
> nine-shell value sharply narrowed the geometry estimates. At the longer time, substantial ambiguity remained after
> fixing exchange because density and volume could still trade along the packing diagonal. The two times constrain
> those combinations differently. A separate analysis of the library curves found roughly two strong independent
> signal features at one time and four across the nine shells, at the project's comparison scale. That helps explain
> why adding more b-values at the same time gave modest gains here.

## Files

- `fig1_two_ridges.png` / `.pdf`: posterior mass in (ln V, k_io), marginal over rho. Panels: Delta19 only, Delta49 only,
  all nine shells, and an overlay of the 90% regions.
- `fig2_fixing_exchange.png` / `.pdf`: (a, b) rho marginal vs rho conditional on k_io fixed at the nine-shell value;
  (c) rho SD/mean bars, marginal vs conditional; (d) Delta49 conditional posterior in (ln rho, ln V) with constant-v_i lines.
- `fig3_information_count.png` / `.pdf`: singular values of the library signal matrix in the grey-matter box, per shell
  set, against sigma_m; inset counts components above sigma_m for nested shell sets.
- `compute.py` (posteriors, PCA, CSVs), `plots.py` (figures; imports compute.py). Run compute.py first.
- CSVs of plotted numbers: `fig1_fig2_posterior_summary.csv`, `fig1_ridge_orientation.csv`,
  `fig2_conditional_summary.csv`, `fig2_rho_marginal_vs_conditional.csv`, `fig2_D49_conditional_lnrho_lnV.csv`,
  `fig2_bar_values_a5.csv`, `fig3_library_pca_gm_box.csv`, `fig3_inset_nested_shells.csv`, `input_signal_used.csv`.

Colours: Delta19 dark blue, Delta49 light blue, nine shells dark grey.

## Sentence by sentence

1. "The joint fits also showed how exchange enters the ambiguity." Fig 1 (the (ln V, k_io) plane is where exchange
   and volume trade off) and Fig 2 (fixing k_io is the test).

2. "With short-time data alone, fixing exchange at its nine-shell value sharply narrowed the geometry estimates."
   Fig 2 (a) and (c), first and second bars. Read the hatched bar (k_io fixed) against the solid bar (k_io free). Delta19
   drops from the solid to the hatched bar in both pairs. Each Delta19 pair is shown at 3 and 5 shells.

3. "At the longer time, substantial ambiguity remained after fixing exchange because density and volume could still
   trade along the packing diagonal." Fig 2 (b), (c) bars for Delta49, and (d). In (d) the posterior sits along the
   constant-v_i lines (rho times V, shown in red), not in a compact blob. Fixing k_io does not remove that direction.

4. "The two times constrain those combinations differently." Fig 1 overlay: the Delta19 ridge (dark blue) and the
   Delta49 ridge (light blue) run at different slopes. The nine-shell region (dashed grey) is where they cross, near
   the dotted line at k_io = 89 s^-1.

5. "A separate analysis of the library curves found roughly two strong independent signal features at one time and
   four across the nine shells, at the project's comparison scale." Fig 3, main panel. Each curve is a set of singular
   values divided by sigma_m. Points above the dashed line are features above the comparison scale. Delta19 and Delta49
   each have 2; nine shells have 4. The third Delta19 and Delta49 components sit just below the line (0.57 and 0.73
   sigma_m), so "roughly two" is a fair reading.

6. "That helps explain why adding more b-values at the same time gave modest gains here." Fig 3 inset: the count of
   components above sigma_m stays at 2 as shells are added at one time (Delta19 2 to 5 shells, Delta49 2 to 4 shells).
   The extra shells add components below the line, not above it. This shows the pattern the sentence relies on. It does
   not measure the gain itself: the figures contain no fit-gain numbers, so "modest" is not tested here.

## Numbers behind the figures

Signal used for Figs 1 and 2 (computed here): CDMD mag-mag 2nd-moment, cortex-like tail column, class median, from
`work/window_test_matched_signals.csv`. Delta19 b 1500, 2400, 3450, 4750, 6000; Delta49 b 2300, 4250, 6750, 9850.
Likelihood at sigma_m = 0.010934, prior = library weights, fixed amplitude.

Posterior (computed here):

| Set | k_io mean (s^-1) | k_io SD | rho SD/mean | V SD/mean |
|---|---|---|---|---|
| Delta19 (5) | 43.3 | 34.5 | 0.71 | 0.40 |
| Delta49 (4) | 76.8 | 37.6 | 0.87 | 1.50 |
| All 9 | 89.2 | 18.5 | 0.22 | 0.19 |

Nine-shell k_io mean = 89.2 s^-1; the conditional slice uses the nearest library node, k_io = 90 s^-1.

Ridge geometry, 90% region (computed here, binned on the nominal refined V nodes: 100 V bins, 51 k_io nodes):
slope d(k_io)/d(ln V) = -88 (Delta19), -31 (Delta49), -156 (nine shells). The 90% region is the smallest set of cells
holding 90% of the mass: 291, 581 and 41 cells respectively.

Fixing k_io = 90 (computed here, cortex-like signal): rho SD/mean falls from 0.71 to 0.20 for Delta19 and from 0.87 to
0.57 for Delta49. Fig 2 (c) uses the existing a5 table instead (cortical GM voxels, real data), where the
numbers are: Delta19 (3) 84 to 18%, Delta19 (5) 72 to 14%, Delta49 (3) 98 to 63%, Delta49 (4) 94 to 61%.
Those a5 values use a per-voxel nine-shell k_io, not the single class-median value above.

Library singular values, GM box, unweighted (computed here, same definition as `s5_cumulants.py`; 34,017 entries):

| Set | sd1/sigma_m | sd2/sigma_m | sd3/sigma_m | sd4/sigma_m | n above sigma_m |
|---|---|---|---|---|---|
| Delta19 (5 shells) | 26.0 | 3.87 | 0.568 | 0.076 | 2 |
| Delta49 (4 shells) | 24.4 | 4.21 | 0.735 | 0.193 | 2 |
| All 9 shells | 35.1 | 6.28 | 5.40 | 1.25 | 4 |

Nine shells: the fourth component is 1.25 sigma_m, and the fifth is 0.73 sigma_m (not shown in the table).

## Caveats

- sigma_m = 0.010934 is the comparison scale from the abstract. It is a misfit tolerance, about 2.2 times the measured
  thermal noise (FINDINGS.md, Explanation 3), not a noise-calibrated uncertainty. Features "above sigma_m" are features
  above that tolerance.
- The posterior results are for one class-median signal, not for voxels. The a5 bars in Fig 2 (c) are voxel results from
  an existing table and use a different nine-shell k_io per voxel.
- The library grid is discrete: k_io takes steps of 1 s^-1 up to 30 and steps of 5 above that; rho has 127 log nodes and
  V has 100 nominal log nodes among the included entries. Entries are binned on their nominal (grid-node) V and rho,
  not the realised values, which scatter by up to about 1%. About 56,000 of the library's entries are interpolated. Ridge areas and the 90% regions are counts
  of bins, so they are coarse. The 90% region in the figures is drawn as a Gaussian-smoothed (1 bin) copy of the raw
  mask; the numbers in the CSVs use the raw mask.
- The k_io conditioning uses the nearest library node (90 s^-1) to the nine-shell mean of 89.2 s^-1.
- The Delta49 third singular value here is 0.735 sigma_m. The stored CSV (`outputs/b2_library_pca.csv`) gives 0.743. The
  difference is about 1% and most likely comes from how the library entries were selected (the stored run used the
  candidate set from the abstract fitting path). The Delta19 and nine-shell values match the stored CSV to about 0.1%.
- The "roughly two" and "four" counts depend on the threshold sigma_m; at sigma_m/3 the counts are higher (not plotted).
- Fig 3 describes the library's own signal geometry. It does not test the gains from adding b-values, so the last
  sentence of the paragraph is supported only in the sense that the feature counts are consistent with it.

## Connectome 2.0 counterpart of fig 3 (library PCA, GM box)

Added: `fig3c2_compute.py` (numbers; reproduces the CDMD CSVs exactly before running C2), `fig3c2_plots.py` (figures),
`fig3c2_library_pca_gm_box.csv`, `fig3c2_inset_nested_shells.csv`, `fig3c2_information_count.{png,pdf}` (C2 alone, same
style as fig 3, with inset), and `fig3both_information_count.{png,pdf}` (CDMD and C2 side by side, shared log y-axis).
Definitions are identical to fig 3: same GM-box entry subset (V 0.2 to 5.0, rho 0.1 to 5.0, k_io up to 130; 34017 entries
in both libraries), unweighted centring, singular values divided by sqrt(N-1), sigma_m = 0.010934.

Component SD / sigma_m, components 1 to 5 (count above 1 in brackets):

- CDMD Delta19 (5 shells): 26.0, 3.87, 0.568, 0.076, 0.021 (2)
- CDMD Delta49 (4 shells): 24.4, 4.21, 0.735, 0.193 (2)
- CDMD nine shells: 35.1, 6.28, 5.40, 1.25, 0.733, then 0.271, 0.168, 0.052, 0.0197 (4)
- C2 Delta13 (5 shells): 21.5, 3.05, 0.438, 0.054, 0.012 (2)
- C2 Delta30 (4 shells): 21.3, 3.49, 0.590, 0.090 (2)
- C2 nine shells: 30.0, 4.70, 3.89, 0.864, 0.564, then 0.165, 0.072, 0.033, 0.011 (3)

Comparison: the two protocols give the same count for each single diffusion time (2), and the nine-shell count is lower
for Connectome 2.0 (3 against 4), with its third component at 3.89 sigma_m against 5.40 for CDMD.

Caveats: these are library-only numbers (no measured data). sigma_m is a misfit tolerance, not a noise estimate, so the
counts depend on it. The GM-box entry subset is the same in both libraries, selected by library parameter values, not by
any protocol-specific criterion. The CDMD values reproduce `fig3_library_pca_gm_box.csv` to a relative difference of
about 3e-13 in this run.
