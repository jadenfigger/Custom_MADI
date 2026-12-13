# Custom MADI findings index

Repository snapshot, December 9, 2026. Entries checked against the saved sources and figure links reviewed.

Expand any finding to see the result, how it was tested, and links to the methods and evidence. Links point to the underlying CSV, JSON, NPZ, fit, or run archive where available. Some early studies have only a saved report, validation record or executable calculation. The Figures list links to relevant plots or visual checks where available. It uses one format per figure and labels related illustrations as context. Entries based on tabular or technical records may have evidence links alone.

**Reading conventions.** δ is pulse width and Δ is pulse separation. CDMD and C2 refer to the CDMD and Connectome 2.0 acquisitions or their simulated timing layouts. Efflux refers to the rate defined by the model in the entry. Scaled residual scores use each study’s stated normalization. Mixed shell sets, regions and repeated processing versions can share data. A shell groups measurements with the same nominal b-value and timing. S₀ is the baseline signal used for normalization. A likelihood profile records the best fit at each value of a parameter, and a posterior summarizes fitted candidates with weights from the data and prior. A narrower fitted interval, agreement across timing and recovery of the physical quantity are separate outcomes.

**Coverage.** This index follows the numerical and scientific record across the repository, including null results, failed checks and historical side studies. It groups repeated variants and includes links to their full tables. It excludes routine build messages, each individual voxel or candidate, and plans with no recorded output. The catalog summarizes saved evidence. Earlier reanalyses are identified where cited.

## Contents

- [Simulation library, geometry and computation](#simulation-library-geometry-and-computation)
- [Fisher information, geometry and protocol optimization](#fisher-information-geometry-and-protocol-optimization)
- [What changes with a second diffusion time](#what-changes-with-a-second-diffusion-time)
- [CDMD cohort, repeatability and published-MADI comparisons](#cdmd-cohort-repeatability-and-published-madi-comparisons)
- [Human timing, preprocessing and regional anatomy](#human-timing-preprocessing-and-regional-anatomy)
- [Biophysical counterexamples and independent checks](#biophysical-counterexamples-and-independent-checks)
- [Neuropil waveform pilot and human model comparisons](#neuropil-waveform-pilot-and-human-model-comparisons)
- [Connected-cell Sol experiment](#connected-cell-sol-experiment)
- [Glioma, edema and rodent FSE](#glioma-edema-and-rodent-fse)
- [Technical records and evidence boundaries](#technical-records-and-evidence-boundaries)

## Simulation library, geometry and computation

<details>
<summary>001. The production universal bank contains 18,820 entries and 31,125 acquisition columns</summary>

The production v5 bank has 369 accepted cellular geometries at 51 rates plus a free-water atom. It uses contracted Poisson–Voronoi geometry and rectangular finite-pulse phase accumulation. Each cellular entry combines 40 ensembles of 50,000 walkers. The three axis signals reuse those walks.

**How it was tested**

The builder sampled a density–volume grid and retained geometries that passed the packing and geometry checks. It combined Gaussian random-walk displacements into signals for each stored pulse width, separation and b-value at 51 nominal efflux rates per geometry.

Method references — [universal_library.md](../docs/universal_library.md)

**Evidence**

- [madi_dense_universal_remediated.npz](../data/libraries/madi_dense_universal_remediated.npz)
- [universal_library.md](../docs/universal_library.md)
- [p0_v5_pilot_validation.md](../docs/provenance/p0_v5_pilot_validation.md)

**Figures**

- [Library atlas](../docs/figures/fisher_01_library_atlas.png)
- [Acquisition atlas](../docs/figures/fisher_02_acquisition_atlas.png)

</details>

<details>
<summary>002. Full-facet geometry validation replaced an approximate classifier</summary>

The remediation checked physical membership against all relevant facets and separated finite-geometry selection, spatial uncertainty and ensemble reference calibration. Older approximate libraries are historical comparators.

**How it was tested**

The geometry audit compared the fast classification of walker positions with exact tests against the planar faces of contracted Voronoi cells. It kept cell-membership agreement separate from checks on the simulated intracellular fraction and from calibration of the geometry reference.

Method references — [p0a_full_facet_validation.md](../docs/provenance/p0a_full_facet_validation.md) · [finite_geometry_acceptance.md](../docs/provenance/finite_geometry_acceptance.md)

**Evidence**

- [p0a_full_facet_validation.md](../docs/provenance/p0a_full_facet_validation.md)
- [finite_geometry_acceptance.md](../docs/provenance/finite_geometry_acceptance.md)
- [physics_fidelity_audit.md](../docs/provenance/physics_fidelity_audit.md)

**Figures**

- [Original MADI geometry illustration](../docs/papers/figures_equations/I_f1.png)

</details>

<details>
<summary>003. Finite-pulse accumulation and SI reference calibration are traceable</summary>

The bank uses signed rectangular-pulse phase combinations, a cell-specific cleft cap and a 5-million-cell reference for the cell-mean surface-to-volume ratio. The nominal Eq. 5 efflux label and the crossing count per intracellular occupancy time use different definitions.

**How it was tested**

Phase was computed by integrating displacement during both gradient lobes, with opposite signs for the two lobes. The reference simulation estimated the average cell surface-to-volume ratio used to map a crossing probability to the nominal rate in Eq. 5.

Method references — [deviations_from_paper.md](../docs/deviations_from_paper.md) · [p0b_si_geometry_reference_validation.md](../docs/provenance/p0b_si_geometry_reference_validation.md)

**Evidence**

- [deviations_from_paper.md](../docs/deviations_from_paper.md)
- [p0b_si_geometry_reference_validation.md](../docs/provenance/p0b_si_geometry_reference_validation.md)
- [geometry_reference_si_kappa_0p9.npz](../data/geometry_reference_si_kappa_0p9.npz)

**Figures**

- [Original MADI supplement illustration](../docs/papers/figures_equations/I_s1.png)
- [Original MADI supplement diagram](../docs/papers/figures_equations/I_s2.png)
- [Stored acquisition grid](../docs/figures/fisher_02_acquisition_atlas.png)

</details>

<details>
<summary>004. The exact classifier cache accelerated the A100 runs</summary>

Archived full benchmarks report roughly 5.4–10.4× speedup with matching golden outputs. Earlier schemas and fixtures are documented separately from the December schema sync.

**How it was tested**

The benchmark ran exact membership tests with and without cached shortcuts on the same GPU workload at several densities. The golden comparison checked that signal outputs agreed before interpreting elapsed-time differences.

Method references — [v5_fast_classifier_launch_readiness.md](../docs/provenance/v5_fast_classifier_launch_readiness.md)

**Evidence**

- [v5_exact_cache_speed_center.json](../logs/sol_benchmarks/exact_cache_full_a100_61533979/v5_exact_cache_speed_center.json)
- [gpu_golden_diff.json](../logs/sol_benchmarks/exact_cache_gpu_golden_61531014/gpu_golden_diff.json)
- [golden_v1_schema_sync_2026-12-03.md](../docs/provenance/golden_v1_schema_sync_2026-12-03.md)
- [Low-density A100 comparison](../logs/sol_benchmarks/exact_cache_full_a100_61533979/v5_exact_cache_speed_low.json)
- [High-density A100 comparison](../logs/sol_benchmarks/exact_cache_full_a100_61533979/v5_exact_cache_speed_high.json)

</details>

<details>
<summary>005. Common random numbers help some finite differences far more than others</summary>

The 40-ensemble, 100,000-walker stencil probe found median adjacent-row correlations of 0.361 for density, 0.506 for volume and 0.961 for exchange. The probe supported its tested allocation. The subsequent production library uses 50,000 walkers per ensemble.

**How it was tested**

Adjacent library entries reused random seeds at the ensemble level. The probe measured correlations between their signals, by parameter and encoding column, because highly correlated endpoint errors cancel more effectively when taking finite differences.

Method references — [v5_stencil_probe.md](../docs/provenance/v5_stencil_probe.md)

**Evidence**

- [v5_stencil_probe_summary.json](../docs/provenance/figures/v5_stencil_probe/v5_stencil_probe_summary.json)
- [v5_crn_diagnostic_summary.json](../docs/provenance/figures/v5_crn_diagnostic/v5_crn_diagnostic_summary.json)
- [v5_runtime_regression_summary.json](../logs/sol_benchmarks/v5_runtime_regression_summary.json)

**Figures**

- [Endpoint correlations by parameter](../docs/provenance/figures/v5_stencil_probe/crn_correlation_histograms.png)
- [Derivative variance by stencil](../docs/provenance/figures/v5_stencil_probe/beta_vs_stencil_width.png)
- [Signal error by b and timing](../docs/provenance/figures/v5_stencil_probe/observed_se_by_b_and_timing.png)
- [Observed and nominal standard errors](../docs/provenance/figures/v5_crn_diagnostic/observed_vs_nominal_se_ratio.png)

</details>

<details>
<summary>006. Refinement adds fit candidates by interpolation</summary>

The production refinement produces a 127×127 density-volume grid before masking, with approximately 74,664 cellular entries and 74,613 in the standard admissible band. Fine-grid sensitivity and error tests should accompany claims about sharpness.

**How it was tested**

The refinement inserted intermediate density and volume candidates, interpolating log signals at each efflux rate in log volume and log extracellular fraction. It recomputed physical grid weights and compared fit summaries and posterior widths from the original and refined banks on the same sub-002 voxels.

Method references — [finegrid readme](../analysis/cdmd_cohort/finegrid/README.md)

**Evidence**

- [madi_cdmd_d8_D19-49_rhoV2x.npz](../data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz)
- [interp_error_comparison.csv](../analysis/cdmd_cohort/finegrid/interp_error_comparison.csv)
- [compare_widths_sub-002.csv](../analysis/cdmd_cohort/finegrid/compare_widths_sub-002.csv)

**Figures**

- [Interpolation errors by geometry](../analysis/cdmd_cohort/finegrid/interp_error_comparison.png)
- [Refined-grid cortical posteriors](../analysis/cdmd_cohort/abstract/figures_v3/fig2_posteriors_rhoV2x.png)

</details>

<details>
<summary>007. Protocol interpolation error depends on timing and shell</summary>

P1.3 evaluated leave-out interpolation in b and off-grid geometry interpolation against Monte Carlo points. The C2 b=50 shell was unavailable in the independent simulations used for that check. The error distributions include Monte Carlo noise.

**How it was tested**

The audit ran fresh Monte Carlo simulations between stored density, volume and rate nodes. It compared interpolated signals with those simulations at CDMD and C2 b-values, reporting errors in normalized signal units and relative to the working error and simulation noise scales.

Method references — [p1 3 gm mc and microphysics readme](../analysis/priority1_audits/p1_3_gm_mc_and_microphysics/README.md)

**Evidence**

- [interpolation_acquired_shells.csv](../analysis/priority1_audits/p1_3_gm_mc_and_microphysics/interpolation_acquired_shells.csv)
- [c2_acquired_shell_metrics.json](../analysis/priority1_audits/p1_3_gm_mc_and_microphysics/c2_acquired_shell_metrics.json)

**Figures**

- [Interpolation and microphysics checks](../analysis/priority1_audits/figures/fig5_p1_3_interp_and_db.png)
- [CDMD refinement comparison](../analysis/cdmd_cohort/finegrid/interp_error_comparison.png)

</details>

<details>
<summary>008. A narrow-cleft corner is step-size sensitive</summary>

For the tested geometry at vᵢ=0.96 and V=0.4 pL, the largest 1 versus 0.25 µs signal difference was 0.0408 of baseline. Fixed-amplitude regional and signal-class transfer fits assigned very little posterior weight to the tested high-packing, small-volume corner. Individual voxels and nearby geometries can behave differently.

**How it was tested**

The team reran selected tight-packing geometries at 1, 0.5 and 0.25 µs time steps. Separately, the transfer audit summed fitted posterior weight over the corner defined by high packing and small volumes to see how much those entries contributed.

Method references — [p1 3 gm mc and microphysics readme](../analysis/priority1_audits/p1_3_gm_mc_and_microphysics/README.md) · [audit.py](../analysis/independent_review_2026_12_06/audit.py)

**Evidence**

- [cleft_comparison.csv](../analysis/priority1_audits/p1_3_gm_mc_and_microphysics/cleft_comparison.csv)
- [transfer.csv](../analysis/independent_review_2026_12_06/transfer.csv)

**Figures**

- [Timestep bias in tight clefts](../analysis/priority1_audits/figures/fig3_p1_3_timestep_cleft.png)

</details>

<details>
<summary>009. Unequal diffusivity preserved balance in a prototype but worsened one fixed-geometry fit</summary>

The detailed-balance implementation preserved equilibrium in the tested geometry. In Test C the fixed-S₀ loss rose from 15.26 at (Dᵢ, Dₑ) = (3.0, 3.0) to 119.76 at (1.5, 2.2) µm²/ms while holding geometry fixed. A joint refit could give a different result.

**How it was tested**

The prototype adjusted opposite crossing probabilities to balance flux when intracellular and extracellular diffusivities differ. After checking occupancy and flux at equilibrium, it compared fixed-amplitude residuals for the cortical signal across diffusivity pairs at the same geometry.

Method references — [db_README.md](../analysis/priority1_audits/p1_3_gm_mc_and_microphysics/db_README.md)

**Evidence**

- [db_equilibrium_gate.csv](../analysis/priority1_audits/p1_3_gm_mc_and_microphysics/db_equilibrium_gate.csv)
- [db_testc_comparison.csv](../analysis/priority1_audits/p1_3_gm_mc_and_microphysics/db_testc_comparison.csv)

**Figures**

- [Detailed-balance and diffusivity tests](../analysis/priority1_audits/figures/fig5_p1_3_interp_and_db.png)

</details>

<details>
<summary>010. Likelihood and amplitude choices change uncertainty</summary>

The Bretthorst-style feasibility tests compare synthetic coverage, b₀ anchoring and free-baseline variants. The older plug-in free-S₀ Bayes weight let each candidate change the residual scale through its fitted amplitude. The tested B2 model counts the measured b₀ mean as a weighted observation and integrates over an unknown noise scale.

**How it was tested**

The feasibility study fit measured and simulated signals with several amplitude and noise treatments. It compared posterior widths, the number of candidates carrying substantial weight, and how often nominal intervals covered known parameters. The B2 variant includes the b₀ mean as an observation with a weight reflecting the number of volumes.

Method references — [option1_bretthorst_posterior_feasibility.md](../docs/method_reviews/option1_bretthorst_posterior_feasibility.md)

**Evidence**

- [results.json](../analysis/outputs/option1_bretthorst/results.json)
- [option1_bretthorst_posterior_feasibility.md](../docs/method_reviews/option1_bretthorst_posterior_feasibility.md)
- [fitting_methods.md](../docs/fitting_methods.md)

**Figures**

- [Amplitude and diffusivity sensitivity](../analysis/post_abstract_strategy/explainer_v3/v3_02_diffusivity_and_amplitude.png)
- [Earlier controlled baseline simulation](../data/outputs/_archive_pre_v5/controlled_s0_comparison_universal/02_synthetic_neff_and_coverage.png)

</details>

<details>
<summary>011. A low-rank or interpolating emulator approximates the bank better than the tested compact equation</summary>

The interpolation-to-equation probe recovered many tested decay features with PCA or RBF interpolation. The tested Kärger-style expression had larger error and fitted exchange did not strongly track the bank label. A 20-PC basis also generalized between two pulse widths on held-out library entries.

**How it was tested**

The probes compared PCA compression and interpolation with a compact exchange equation using held-out bank signals or fits across the stored decays. A separate audit trained a 20-component PCA basis at δ=8 ms and projected δ=6 ms signals, including a check that held out entire geometries.

Method references — [interpolation_to_equation_review.md](../docs/method_reviews/interpolation_to_equation_review.md) · [p1 3 gm mc and microphysics readme](../analysis/priority1_audits/p1_3_gm_mc_and_microphysics/README.md)

**Evidence**

- [probe_results.json](../analysis/outputs/interp_to_equation/probe_results.json)
- [pca_geometry_heldout.json](../analysis/priority1_audits/p1_3_gm_mc_and_microphysics/pca_geometry_heldout.json)

</details>

## Fisher information, geometry and protocol optimization

<details>
<summary>012. The Fisher substrate and derivative variance were corrected</summary>

The current Fisher substrate includes all 31,125 stored columns. A prior derivative-variance calculation missed division by ensemble count. Historical restricted-column outputs and higher-offset derivative fields are provenance.

**How it was tested**

The audit compared the timing and b-value columns in the derivative cache with the production bank. It traced variance through the average over ensembles and the finite differences, then regenerated the complete-domain derivative substrate using the corrected ensemble-count factor.

Method references — [fisher_phase01_framework.md](../docs/fisher_phases/fisher_phase01_framework.md) · [fisher_domain_audit.md](../docs/fisher_phases/fisher_domain_audit.md)

**Evidence**

- [fisher_phase01_framework.md](../docs/fisher_phases/fisher_phase01_framework.md)
- [fisher_domain_audit.md](../docs/fisher_phases/fisher_domain_audit.md)
- [fim_run_ledger.csv](../docs/provenance/bookkeeping_2026-09-26/fim_run_ledger.csv)

**Figures**

- [Full acquisition grid](../docs/figures/fisher_02_acquisition_atlas.png)
- [Monte Carlo debias illustration](../docs/figures/fisher_09_mc_debias.png)

</details>

<details>
<summary>013. Single-time minimax scores were nonfinite under the executed Phase 2 rules</summary>

Across 3,820 single-Δ arms, none reached a finite minimax score under the executed Phase 2 rules. Log-density was the binding parameter. Small changes in the Fisher diagonal after Monte Carlo debiasing moved many weakly informed nodes across the positive-definiteness threshold. Two-time designs improved coverage in the tested search.

**How it was tested**

Phase 2 constructed a Fisher matrix at each tested library node from signal derivatives and the assumed acquisition noise. The search compared single- and mixed-time subsets under the declared clinical and research gradient scenarios, using the worst relative parameter bound and tracking nodes with unreliable or noninvertible matrices.

Method references — [fisher_phase2.md](../docs/fisher_phases/fisher_phase2.md)

**Evidence**

- [fisher_phase2.md](../docs/fisher_phases/fisher_phase2.md)
- [fim_knobs.csv](../docs/provenance/bookkeeping_2026-09-26/fim_knobs.csv)

**Figures**

- [Acquisition design comparison](../docs/figures/fisher_08_acquisition_design.png)
- [Debiasing and information](../docs/figures/fisher_09_mc_debias.png)

</details>

<details>
<summary>014. Profiling exchange reveals a near constant-packing weak direction</summary>

After profiling exchange, the median angle from the constant-vᵢ direction is 2.95°, with about 79% within 10°. The full three-parameter weak direction has a larger exchange component. Marginalizing amplitude and changing the design can rotate the direction.

**How it was tested**

The analysis removed the local exchange direction from the Fisher matrix by profiling over it. In the two remaining log-geometry coordinates it measured the angle between the least-informed direction and constant intracellular fraction, then compared with results from the full matrix and with baseline amplitude treated as unknown.

Method references — [fisher_phase3.md](../docs/fisher_phases/fisher_phase3.md)

**Evidence**

- [table3_1_rho_V_medians_full_stored_domain.csv](../docs/provenance/figures/fisher_phase3/table3_1_rho_V_medians_full_stored_domain.csv)
- [fisher_phase3.md](../docs/fisher_phases/fisher_phase3.md)

**Figures**

- [Profiled and full angle distributions](../docs/provenance/figures/fisher_phase3/fig3_2_angle_distributions.png)
- [Weak directions across the grid](../docs/provenance/figures/fisher_phase3/fig3_3_sloppy_direction_field_full_stored_domain_kio10.png)
- [Out-of-plane exchange component](../docs/provenance/figures/fisher_phase3/fig3_4_out_of_plane_full_stored_domain.png)
- [Fisher eigenspectrum maps](../docs/provenance/figures/fisher_phase3/fig3_1_spectrum_maps_full_stored_domain.png)
- [Profiled versus full views](../docs/figures/fisher_07_profiled_vs_full.png)

</details>

<details>
<summary>015. Conditional and joint CRLB curves are distinct</summary>

The saved b-sweeps separate conditional single-parameter information from joint covariance. Compare using the saved run settings and node masks. A local bound assumes the chosen signal and noise model.

**How it was tested**

For each saved b-sweep, the conditional bound treats the other fitted parameters as known. The joint bound uses the inverse information matrix, so uncertainty from compensating changes in the other parameters carries through. Both depend on the selected node and acquisition noise assumptions.

Method references — [fisher_crlb_analysis_plan.md](../docs/fisher_phases/fisher_crlb_analysis_plan.md)

**Evidence**

- [conditional_crlb_values.csv](../analysis/outputs/conditional_crlb_vs_b_1/conditional_crlb_values.csv)
- [crlb_values.csv](../analysis/outputs/crlb_vs_b/crlb_values.csv)
- [crlb_values.csv](../analysis/outputs/log_crlb_vs_b/crlb_values.csv)

**Figures**

- [Conditional exchange bound](../analysis/outputs/conditional_crlb_vs_b_1/conditional_crlb_k_io.png)
- [Conditional density bound](../analysis/outputs/conditional_crlb_vs_b_1/conditional_crlb_log_rho.png)
- [Conditional volume bound](../analysis/outputs/conditional_crlb_vs_b_1/conditional_crlb_log_V.png)
- [Joint exchange bound](../analysis/outputs/log_crlb_vs_b/log_crlb_k_io.png)
- [Joint density bound](../analysis/outputs/log_crlb_vs_b/log_crlb_log_rho.png)
- [Joint volume bound](../analysis/outputs/log_crlb_vs_b/log_crlb_log_V.png)

</details>

<details>
<summary>016. Adaptive common-TE search improved best-found designs</summary>

At 699 objective nodes, SNR_ref 50, T₂ 40 ms and two counted b₀ volumes, best marginal scores were 1.624 for 16 volumes and 0.590 for 128. Single-timing baselines scored 11.66/4.48 and balanced two-timing baselines 2.25/0.794. The chosen TE was 66 ms. The design omitted a hardware ceiling.

**How it was tested**

The discrete search allocated repeats across available shells and timing pairs within each volume budget. Each proposed protocol used a shared TE set by its longest timing, with an assumed T₂ signal penalty. The objective minimized the worst of the median relative parameter bounds, including a coverage rule and an unknown baseline amplitude.

Method references — [COMPLETION_REPORT.md](../analysis/adaptive_protocol/COMPLETION_REPORT.md)

**Evidence**

- [top_protocols.csv](../analysis/adaptive_protocol/outputs/windows_run/top_protocols.csv)
- [acquisition_columns.csv](../analysis/adaptive_protocol/outputs/windows_run/acquisition_columns.csv)
- [node_metrics.csv](../analysis/adaptive_protocol/outputs/windows_run/node_metrics.csv)

**Figures**

- [16-volume coverage and score](../analysis/adaptive_protocol/outputs/windows_run/figures/comparison/N16_coverage_score.png)
- [128-volume coverage and score](../analysis/adaptive_protocol/outputs/windows_run/figures/comparison/N128_coverage_score.png)
- [16-volume shell allocation](../analysis/adaptive_protocol/outputs/windows_run/figures/optimization/N16_best_acquisition.png)
- [128-volume shell allocation](../analysis/adaptive_protocol/outputs/windows_run/figures/optimization/N128_best_acquisition.png)
- [16-volume uncertainty distributions](../analysis/adaptive_protocol/outputs/windows_run/figures/comparison/N16_distributions.png)
- [128-volume uncertainty distributions](../analysis/adaptive_protocol/outputs/windows_run/figures/comparison/N128_distributions.png)
- [16-volume exchange precision map](../analysis/adaptive_protocol/outputs/windows_run/figures/parameter_space/N16_marginal_S0_relative_crlb_sd_k_io.png)
- [128-volume exchange precision map](../analysis/adaptive_protocol/outputs/windows_run/figures/parameter_space/N128_marginal_S0_relative_crlb_sd_k_io.png)

</details>

<details>
<summary>017. Adaptive search and product tests passed for the declared design</summary>

The saved search includes fixed and marginalized baseline fits, timing and shell sweeps, reasons for invalid candidates and search history. The optimizer found the exact optimum in a reduced 84-allocation test. The other run directories use their own saved configurations.

**How it was tested**

The validation compared the search with exhaustive enumeration in a smaller problem and checked Fisher scaling under repeat allocation, rejection of singular cases, and the cost of removing or adding acquisitions. The full run preserves proposal history and distinct fixed- and unknown-amplitude scores.

Method references — [COMPLETION_REPORT.md](../analysis/adaptive_protocol/COMPLETION_REPORT.md)

**Evidence**

- [validation.json](../analysis/adaptive_protocol/outputs/windows_run/validation.json)
- [optimization_history.csv](../analysis/adaptive_protocol/outputs/windows_run/optimization_history.csv)
- [protocol_sweeps.csv](../analysis/adaptive_protocol/outputs/windows_run/protocol_sweeps.csv)
- [run_table.json](../analysis/adaptive_protocol/outputs/aopt_delta4/run_table.json)

**Figures**

- [16-volume search history](../analysis/adaptive_protocol/outputs/windows_run/figures/optimization/N16_history.png)
- [128-volume search history](../analysis/adaptive_protocol/outputs/windows_run/figures/optimization/N128_history.png)
- [16-volume timing sweep](../analysis/adaptive_protocol/outputs/windows_run/figures/protocol_space/N16_one_group_timing.png)
- [128-volume timing sweep](../analysis/adaptive_protocol/outputs/windows_run/figures/protocol_space/N128_one_group_timing.png)
- [16-volume shell and allocation sweep](../analysis/adaptive_protocol/outputs/windows_run/figures/protocol_space/N16_b_diversity_allocation.png)
- [128-volume shell and allocation sweep](../analysis/adaptive_protocol/outputs/windows_run/figures/protocol_space/N128_b_diversity_allocation.png)

</details>

## What changes with a second diffusion time

<details>
<summary>018. The second time narrows density and volume profiles</summary>

Across the reported CDMD GM regions, single-time, mixed three-shell and nine-shell density profile widths span 1.15–2.00, 0.26–0.59 and 0.12–0.23 decades, respectively. The corresponding volume widths are 1.11–2.22, 0.24–0.53 and 0.10–0.21 decades. These are likelihood-profile widths at the study’s chosen loss cutoff.

**How it was tested**

For 14 CDMD subjects and five gray-matter regions, the audit scored library candidates voxel by voxel under single-time, mixed and all-nine-shell arms. A profile keeps the lowest loss at each value of the parameter across all other candidates. Width is measured using the declared loss threshold and then summarized by region.

Method references — [two delta hypotheses findings](../analysis/two_delta_hypotheses/FINDINGS.md) · [two delta hypotheses readme](../analysis/two_delta_hypotheses/README.md)

**Evidence**

- [a2_profile_sets.csv](../analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv)

**Figures**

- [Joint profile example](../analysis/two_delta_hypotheses/figures/a1_joint_example.png)
- [Coordinate and conditional widths](../analysis/two_delta_hypotheses/figures/a1_a5_decomposition.png)
- [Cortical profiles and marginals](../analysis/post_abstract_strategy/prior_free_figures/fig1_cortex.png)
- [Deep gray matter profiles](../analysis/post_abstract_strategy/prior_free_figures/fig2_deepgrey.png)
- [Refined posterior version](../analysis/cdmd_cohort/abstract/figures_v3/fig2_posteriors_rhoV2x.png)

</details>

<details>
<summary>019. The gain splits size from count at similar packing</summary>

The weak direction approximately preserves intracellular fraction. Adding a time constrained the size–density split, with little improvement in the already constrained packing coordinate. Single-time fits also reduced spread relative to the full prior.

**How it was tested**

The study recomputed fit spread in both density–volume and packing–geometry coordinates. It compared how much the same data narrowed each coordinate under single-time and mixed acquisitions, and how far each fit contracted relative to the bank prior.

Method references — [two delta hypotheses findings](../analysis/two_delta_hypotheses/FINDINGS.md)

**Evidence**

- [a1_coordinates.csv](../analysis/two_delta_hypotheses/outputs/a1_coordinates.csv)
- [a2_profile_sets.csv](../analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv)

**Figures**

- [Packing and the size–density split](../analysis/two_delta_hypotheses/figures/a1_joint_example.png)
- [Rotated posterior coordinates](../analysis/post_abstract_strategy/degeneracy_figures/FIG3B_rotated_posterior.png)
- [Fisher directions and likelihood profiles](../analysis/post_abstract_strategy/degeneracy_figures/FIG3C_fisher_walk_and_chi2_profiles.png)
- [Single-time and mixed-time ridges](../analysis/post_abstract_strategy/exchange_ambiguity_figures/fig1_two_ridges.png)
- [Identifiability composite](../analysis/priority1_audits/figures/fig10_identifiability_composite.png)
- [Prior-free profile comparison](../analysis/post_abstract_strategy/degeneracy_figures/FIG3A_posterior_heatmap_prior_free.png)
- [Rotated geometry coordinates](../analysis/post_abstract_strategy/degeneracy_figures/FIG3A_rotated_heatmap.png)

</details>

<details>
<summary>020. The physical prior and waveform bookkeeping passed</summary>

The implementation uses physical-coordinate quadrature, realized intracellular fraction and separate δ=8 ms libraries at Δ=19 and 49 ms. Doubling the density and volume grid preserved integrated prior mass to about 0.02%.

**How it was tested**

The specification audit compared library axis labels with the DWI timing metadata and tested whether the fitter recovered the prior moments when the likelihood was flattened. It checked the physical quadrature weights and compared their total when the density and volume grid was refined.

Method references — [SPEC_FROZEN.md](../analysis/two_delta_hypotheses/SPEC_FROZEN.md)

**Evidence**

- [s0_spec.json](../analysis/two_delta_hypotheses/outputs/s0_spec.json)
- [validation.txt](../analysis/cdmd_cohort/finegrid/validation.txt)

**Figures**

- [Marginals of the constrained prior](../analysis/cdmd_cohort/pi_update/prior_explainer_marginals.png)
- [Waveform coverage](../docs/figures/fisher_02_acquisition_atlas.png)

</details>

<details>
<summary>021. Thermal noise and model discrepancy give different widths</summary>

The abstract’s normalized error scale of 0.010934 exceeded the measured thermal proxy. In the noise simulation, using measured shell weights gave density relative SDs of 62–94% for single-time arms, 10–12% for mixed arms and 5.7% for nine shells. The measured data showed structured residuals within both timing blocks.

**How it was tested**

Odd–even direction splits and repeated baselines provided shell noise estimates. The study used these to generate noisy library signals with known parameters for recovery tests, then compared measured-data residuals across b-ranges and timing blocks.

Method references — [two delta hypotheses findings](../analysis/two_delta_hypotheses/FINDINGS.md) · [two delta hypotheses readme](../analysis/two_delta_hypotheses/README.md)

**Evidence**

- [a3_noise_splits.csv](../analysis/two_delta_hypotheses/outputs/a3_noise_splits.csv)
- [a3_simulation.csv](../analysis/two_delta_hypotheses/outputs/a3_simulation.csv)
- [a4_residuals_by_brange.csv](../analysis/two_delta_hypotheses/outputs/a4_residuals_by_brange.csv)
- [a4_residual_block_test.csv](../analysis/two_delta_hypotheses/outputs/a4_residual_block_test.csv)

**Figures**

- [Residuals by shell](../analysis/two_delta_hypotheses/figures/a4_residuals_by_shell.png)
- [Residuals versus measured noise](../analysis/cdmd_cohort/pi_update/figure_residual_vs_noise.png)
- [Noise and residual summary](../analysis/post_abstract_strategy/explainer_v3/v3_01_noise_and_residuals.png)

</details>

<details>
<summary>022. The higher short-time efflux estimate can arise from estimation bias</summary>

When fixing geometry to the common nine-shell fit, the single-time efflux estimates agreed to within about 0.5–2%. An apparent short-time efflux excess also appeared when fitting simulated data generated from the same bank. This demonstrates an estimator effect on weakly constrained fits.

**How it was tested**

The audit took the geometry from the all-nine-shell fit and refit efflux separately in each timing block. It also generated noisy signals from known bank entries to test whether fitting a single timing with geometry free could create a short-time rate excess.

Method references — [two delta hypotheses findings](../analysis/two_delta_hypotheses/FINDINGS.md)

**Evidence**

- [a4_conditional_kio.csv](../analysis/two_delta_hypotheses/outputs/a4_conditional_kio.csv)
- [a4_geometry_compat.csv](../analysis/two_delta_hypotheses/outputs/a4_geometry_compat.csv)
- [a3_simulation.csv](../analysis/two_delta_hypotheses/outputs/a3_simulation.csv)

**Figures**

- [Effect of fixing exchange](../analysis/post_abstract_strategy/exchange_ambiguity_figures/fig2_fixing_exchange.png)
- [Conditional parameter uncertainty](../analysis/two_delta_hypotheses/figures/a1_a5_decomposition.png)
- [Empirical timing dependence and efflux](../analysis/priority1_audits/figures/fig8_powerlaw_empirical_and_kio_tradeoff.png)
- [Updated ridge illustration](../analysis/post_abstract_strategy/lab_meeting_2026-11-20/review/fig1_two_ridges.png)

</details>

<details>
<summary>023. Equal scan budget retains the mixed-time advantage in the tested scenarios</summary>

Balancing volume counts retained the narrowing. A modeled shorter-TE advantage for the single-time acquisition reduced but did not erase it. The TE gain and T₂ were assumed in this sensitivity analysis.

**How it was tested**

The simulation compared single- and mixed-time shell sets after accounting for the number of volumes. A further scenario gave the short-time protocol a shorter TE and improved SNR according to the stated T₂ assumption.

Method references — [s7_cost.py](../analysis/two_delta_hypotheses/s7_cost.py) · [two delta hypotheses findings](../analysis/two_delta_hypotheses/FINDINGS.md)

**Evidence**

- [c1_cost.csv](../analysis/two_delta_hypotheses/outputs/c1_cost.csv)
- [c1_cost_summary.csv](../analysis/two_delta_hypotheses/outputs/c1_cost_summary.csv)

</details>

<details>
<summary>024. Library signal dimension depends on timing and noise</summary>

PCA, near-collision counts and neighborhood spans quantify which library entries are distinguishable. Single-time curves have fewer modes above the working noise scale and broadly separated density values can give nearly identical signals.

**How it was tested**

The PCA analysis counted bank signal components that rose above the chosen noise scale. The collision analysis compared candidate pairs with nearly indistinguishable signals and measured how far apart their density, volume and efflux values could be.

Method references — [two delta hypotheses readme](../analysis/two_delta_hypotheses/README.md) · [s6_collisions.py](../analysis/two_delta_hypotheses/s6_collisions.py)

**Evidence**

- [b2_library_pca.csv](../analysis/two_delta_hypotheses/outputs/b2_library_pca.csv)
- [c2_collisions.csv](../analysis/two_delta_hypotheses/outputs/c2_collisions.csv)
- [c2_neighbourhood.csv](../analysis/two_delta_hypotheses/outputs/c2_neighbourhood.csv)

**Figures**

- [Information count across protocols](../analysis/post_abstract_strategy/exchange_ambiguity_figures/fig3both_information_count.png)
- [C2 information count](../analysis/post_abstract_strategy/exchange_ambiguity_figures/fig3c2_information_count.png)

</details>

<details>
<summary>025. Held-out timing errors depend on conditioning and fit summary</summary>

Holding out one diffusion time tests whether a fit transfers to acquired signals at the other time. Large errors from the source best fit can coexist with candidates that fit both windows. The plots show related within-CDMD residuals and the later shared-candidate analysis.

**How it was tested**

The source fit was evaluated on withheld timing shells using the corresponding waveform predictions. In the later audit, each candidate’s excess loss was calculated separately for the two timing blocks. The smallest possible worse-block excess measures how close a shared candidate can get to both separate best fits.

Method references — [s10_heldout_delta.py](../analysis/two_delta_hypotheses/s10_heldout_delta.py) · [audit.py](../analysis/independent_review_2026_12_06/audit.py)

**Evidence**

- [c3_heldout_delta.csv](../analysis/two_delta_hypotheses/outputs/c3_heldout_delta.csv)
- [c3_heldout_delta_shells.csv](../analysis/two_delta_hypotheses/outputs/c3_heldout_delta_shells.csv)
- [within.csv](../analysis/independent_review_2026_12_06/within.csv)
- [Two-time hypothesis findings](../analysis/two_delta_hypotheses/FINDINGS.md)

**Figures**

- [Within-CDMD residuals](../analysis/two_delta_hypotheses/figures/a4_residuals_by_shell.png)
- [Common-candidate test in panel B](../analysis/independent_review_2026_12_06/evidence.png)

</details>

<details>
<summary>026. An added nonexchanging stick changes some estimates much more than others</summary>

The simple mixture reduces some deep-GM and cerebellar residuals, with limited benefit for cortex in this probe. Single-time apparent volumes were more sensitive to this extension than nine-shell estimates.

**How it was tested**

The fit mixed each Voronoi signal with a fixed-form, nonexchanging stick signal and varied the stick fraction. It compared residuals and fitted parameters against the original bank using the same observed shells in the three-subject probe.

Method references — [s9_stick_probe.py](../analysis/two_delta_hypotheses/s9_stick_probe.py) · [two delta hypotheses findings](../analysis/two_delta_hypotheses/FINDINGS.md)

**Evidence**

- [b6_stick_probe_summary.csv](../analysis/two_delta_hypotheses/outputs/b6_stick_probe_summary.csv)
- [b6_stick_probe_voxels.csv](../analysis/two_delta_hypotheses/outputs/b6_stick_probe_voxels.csv)

**Figures**

- [Residuals with a nonexchanging stick compartment](../analysis/two_delta_hypotheses/figures/b6_residuals_stick.png)

</details>

<details>
<summary>027. Cumulant and dimensionless-coordinate probes characterize the signal manifold</summary>

Signal collapse, leave-one-out interpolation and finite-window diffusivity/kurtosis tests explored ways to summarize waveform dependence. Their fitted cumulants depend on b-range and fit model.

**How it was tested**

The scaling test rescaled b and timing for geometrically related library entries and tested how closely their signals overlay, including incorrect-scaling controls. Separately, fits of log signal across finite b-ranges gave effective diffusivity and higher cumulants.

Method references — [s8_scaling_collapse.py](../analysis/two_delta_hypotheses/s8_scaling_collapse.py) · [s5_cumulants.py](../analysis/two_delta_hypotheses/s5_cumulants.py)

**Evidence**

- [b1_collapse.csv](../analysis/two_delta_hypotheses/outputs/b1_collapse.csv)
- [b1_interp_loo.csv](../analysis/two_delta_hypotheses/outputs/b1_interp_loo.csv)
- [b2_cumulants.csv](../analysis/two_delta_hypotheses/outputs/b2_cumulants.csv)
- [b2_cumulant_fit_residuals.csv](../analysis/two_delta_hypotheses/outputs/b2_cumulant_fit_residuals.csv)

**Figures**

- [Signal collapse coordinates](../analysis/two_delta_hypotheses/figures/b1_collapse.png)
- [Cumulant sensitivity to b-range](../analysis/priority1_audits/p1_2_scaling_and_kurtosis/profiles_and_cumulant_window.png)

</details>

<details>
<summary>028. Different b-ranges give different information about exchange and geometry</summary>

Timing and b coverage differ across the single-time arms. The conditional-profile tests show which parameters tighten when geometry or exchange is held fixed. Shell residuals also depend on b. The comparison does not isolate pulse timing from shell selection.

**How it was tested**

The audit compared widths when all parameters were free with widths when selected parameters were fixed. It examined residuals by shell and b-range. Different timing arms also use different shells, so the comparisons reflect both timing and b coverage.

Method references — [two delta hypotheses findings](../analysis/two_delta_hypotheses/FINDINGS.md) · [s1b_summarize.py](../analysis/two_delta_hypotheses/s1b_summarize.py)

**Evidence**

- [a5_conditional.csv](../analysis/two_delta_hypotheses/outputs/a5_conditional.csv)
- [a4_residuals_by_shell.csv](../analysis/two_delta_hypotheses/outputs/a4_residuals_by_shell.csv)
- [tier1_example_posteriors.npz](../analysis/two_delta_hypotheses/outputs/tier1_example_posteriors.npz)

**Figures**

- [Shell-specific residuals](../analysis/two_delta_hypotheses/figures/a4_residuals_by_shell.png)
- [Volume and density with exchange fixed](../analysis/post_abstract_strategy/exchange_ambiguity_figures/fig2_fixing_exchange.png)
- [Exchange profiles across shell selections](../analysis/cdmd_cohort/abstract/figures_v3/figS_kio_bandwidth_rhoV2x.png)

</details>

## CDMD cohort, repeatability and published-MADI comparisons

<details>
<summary>029. The cohort separates real-valued and magnitude analyses</summary>

The source dataset includes 26 participants and seven repeat visits. The 14-part-real baseline cohort is primary for several comparisons. Magnitude reconstruction and real-valued reconstruction produce materially different results at high b.

**How it was tested**

The cohort pipeline averages directions into shells, uses FreeSurfer regions mapped into diffusion space and runs the acquisition arms on the available part-real and magnitude images. It retains separate summaries for the primary real-valued cohort and the broader magnitude sample.

Method references — [cdmd cohort report](../analysis/cdmd_cohort/report.md) · [RESULTS_DIRECTORY.md](../analysis/cdmd_cohort/RESULTS_DIRECTORY.md)

**Evidence**

- [report.md](../analysis/cdmd_cohort/report.md)
- [qc_fov.csv](../analysis/cdmd_cohort/outputs/qc_fov.csv)
- [real_vs_mag.csv](../analysis/cdmd_cohort/outputs/real_vs_mag.csv)

**Figures**

- [Part-real image QC](../analysis/cdmd_cohort/figures/qc_edge_artifact_montage.png)
- [Magnitude image QC](../analysis/cdmd_cohort/figures/qc_edge_artifact_montage_mag.png)
- [Real-versus-magnitude signal ratio](../analysis/cdmd_cohort/pi_update/figure_realmag_ratio.png)
- [Matched reconstruction map comparison](../analysis/cdmd_cohort/pi_update/maps_sub-001_realmag_all9.png)

</details>

<details>
<summary>030. The initial single-subject test compared eight acquisition arms and two fitters</summary>

Sub-001 arm fits used a historical fixed error scale and a common S₀. Old/new library tables and positive-baseline variants record sensitivity to library lineage and mask validity.

**How it was tested**

The same sub-001 part-real scan was divided into eight sets of diffusion shells. For each, the study ran a least-squares bank match and a weighted Bayesian fit with a fixed b₀ baseline. Variants compare earlier and refined libraries and exclusion of nonpositive baselines.

Method references — [outputs readme](../analysis/cdmd_delta_comparison/outputs/README.md)

**Evidence**

- [region_summary.csv](../analysis/cdmd_delta_comparison/outputs/region_summary.csv)
- [oldlib_vs_newlib.md](../analysis/cdmd_delta_comparison/outputs/oldlib_vs_newlib.md)
- [runtime_memory.csv](../analysis/cdmd_delta_comparison/outputs/runtime_memory.csv)

**Figures**

- [Single-subject arm map grid](../analysis/cdmd_delta_comparison/figures/fig_maps_bayes_grid.png)
- [Old-library comparison](../analysis/cdmd_delta_comparison/figures/fig_maps_bayes_grid_oldlib.png)
- [Fixed-noise display](../analysis/cdmd_delta_comparison/figures/fig_maps_bayes_grid_sigma0p007_v4pL.png)
- [Nine-shell maps](../analysis/cdmd_delta_comparison/figures/fig_A8_optimal_maps.png)

</details>

<details>
<summary>031. Repeatability, between-person spread and agreement with the nine-shell fit are separate outcomes</summary>

Seven rescan pairs support within-subject repeatability and voxelwise comparison, separately from agreement with A8. The refined nine-shell results give regional wCV of 4.6% for density and 5.1% for efflux. Some single-time fits show lower regional wCV alongside wider per-voxel posteriors.

**How it was tested**

The rescan analysis compares paired first and second visits with regional within-subject coefficients of variation and voxelwise agreement summaries. Between-person spread uses first visits. A separate comparison uses the all-nine-shell fit as the reference for how much of its tissue contrast each arm retains.

Method references — [RESULTS_DIRECTORY.md](../analysis/cdmd_cohort/RESULTS_DIRECTORY.md) · [cdmd cohort report](../analysis/cdmd_cohort/report.md)

**Evidence**

- [test_retest_regional.csv](../analysis/cdmd_cohort/outputs/test_retest_regional.csv)
- [test_retest_voxelwise.csv](../analysis/cdmd_cohort/outputs/test_retest_voxelwise.csv)
- [intersubject.csv](../analysis/cdmd_cohort/outputs/intersubject.csv)
- [agreement_with_A8.csv](../analysis/cdmd_cohort/outputs/agreement_with_A8.csv)
- [discriminability.csv](../analysis/cdmd_cohort/outputs/discriminability.csv)
- [Refined-grid scan–rescan audit](../analysis/priority1_audits/p1_4_springer_reconciliation/provenance_reconciliation.json)

**Figures**

- [Bland–Altman rescan comparison](../analysis/cdmd_cohort/figures/test_retest_bland_altman.png)
- [First-scan and rescan scatter](../analysis/cdmd_cohort/figures/test_retest_scatter.png)
- [Repeatability and reproducibility by arm](../analysis/cdmd_cohort/figures/multidelta_reproducibility.png)
- [Repeatability alongside information](../analysis/cdmd_cohort/abstract/figures_v3/fig4_repeatability_info.png)
- [Agreement and contrast](../analysis/cdmd_cohort/abstract/figures/fig3_agreement_contrast.png)

</details>

<details>
<summary>032. Cohort tables capture arm-by-arm regional shifts</summary>

The per-session data cover A1–A8 and map the changes in density, volume, efflux and packing when changing shells or diffusion timing. The abstract audit and grid-refined summaries record corrected numbers and their aggregation definitions.

**How it was tested**

The analysis fit each shell arm on each available session, summarized voxel estimates by region and aggregated those summaries across subjects. The abstract audit reconciled the displayed numbers with those aggregation rules, and the fine-grid analysis repeated the uncertainty estimates.

Method references — [AUDIT_REPORT.md](../analysis/cdmd_cohort/abstract/audit/AUDIT_REPORT.md) · [finegrid readme](../analysis/cdmd_cohort/finegrid/README.md)

**Evidence**

- [session_region_arm_table.csv](../analysis/cdmd_cohort/outputs/session_region_arm_table.csv)
- [multidelta_cells.csv](../analysis/cdmd_cohort/outputs/multidelta_cells.csv)
- [audit_values.csv](../analysis/cdmd_cohort/abstract/audit/audit_values.csv)
- [abstract_numbers_rhoV2x.json](../analysis/cdmd_cohort/finegrid/abstract_numbers_rhoV2x.json)

**Figures**

- [Volume by arm and region](../analysis/cdmd_cohort/figures/cohort_boxstrip_V.png)
- [Density by arm and region](../analysis/cdmd_cohort/figures/cohort_boxstrip_rho.png)
- [Efflux by arm and region](../analysis/cdmd_cohort/figures/cohort_boxstrip_kio.png)
- [Packing by arm and region](../analysis/cdmd_cohort/figures/cohort_boxstrip_vi.png)
- [Representative axial maps](../analysis/cdmd_cohort/figures/map_grid_representative.png)
- [Regional parameter grid](../analysis/cdmd_cohort/pi_update/figure_region_param_grid.png)

</details>

<details>
<summary>033. ADC and MADI were compared within a representative subject</summary>

Sub-002 supplies the representative ADC slice, MADI parameter slices and tissue distributions. The comparison illustrates how the fit separates signals with similar ADC in the example subject.

**How it was tested**

In sub-002, the test fit a single exponential to normalized signal within each single-time arm and compared ADC maps and uncertainty with MADI fits. The display slice was selected to contain the largest number of cortical GM voxels. Additional distributions use the cortical and putamen region-average signals and a cortical example voxel.

Method references — [compute.py](../analysis/cdmd_cohort/adc_vs_madi/compute.py)

**Evidence**

- [adc_pdfs.npz](../analysis/cdmd_cohort/adc_vs_madi/cache/adc_pdfs.npz)
- [slice_A8_all.npz](../analysis/cdmd_cohort/adc_vs_madi/cache/slice_A8_all.npz)
- [representative_subject.json](../analysis/cdmd_cohort/outputs/representative_subject.json)

**Figures**

- [ADC and MADI distributions](../analysis/cdmd_cohort/adc_vs_madi/figures/adc_pdfs_sub-002.png)
- [ADC slice](../analysis/cdmd_cohort/adc_vs_madi/figures/adc_slice_sub-002.png)
- [Volume slice](../analysis/cdmd_cohort/adc_vs_madi/figures/madi_slice_V_sub-002.png)
- [Density slice](../analysis/cdmd_cohort/adc_vs_madi/figures/madi_slice_rho_sub-002.png)
- [Efflux slice](../analysis/cdmd_cohort/adc_vs_madi/figures/madi_slice_kio_sub-002.png)

</details>

<details>
<summary>034. MADI II cortical parameters did not match the nine-shell cortical fit</summary>

The local low-b and restricted parameter-box probes compare published parameter values against saved decays and local fit optima. The magnitude of the discrepancy differs by tissue, with closer reported agreement in WM.

**How it was tested**

The test scored the measured CDMD region-average decays against bank predictions near published MADI II parameters, separately for cortex and white matter. It also reran fits with lower-b shells and varied the amplitude treatment and allowable parameter ranges.

Method references — [springer discrepancy readme](../analysis/cdmd_cohort/springer_discrepancy/README.md)

**Evidence**

- [test_a_summary.csv](../analysis/cdmd_cohort/springer_discrepancy/outputs/test_a_summary.csv)
- [lowb_region_medians.csv](../analysis/cdmd_cohort/springer_discrepancy/outputs/lowb_region_medians.csv)
- [signal_comparison_A8_all.csv](../analysis/cdmd_cohort/springer_discrepancy/outputs/signal_comparison_A8_all.csv)

**Figures**

- [Published and fitted signal comparison](../analysis/priority1_audits/figures/fig11_springer_forward_and_signal_gap.png)
- [Nearest-bank forward curves](../analysis/priority1_audits/p1_4_springer_reconciliation/forward_nearest_curves.png)
- [Published MADI II curve comparison](../analysis/priority1_audits/p1_4_springer_reconciliation/paper_II_digitized_comparison.png)

</details>

<details>
<summary>035. The Springer-like protocol simulation did not generally reproduce its reported cortical numbers</summary>

The early simulation varied narrow-pulse modeling, matching, noise and partial volume. Twenty to thirty percent CSF at high modeled SNR could reproduce some published-like values. This is a sensitivity result under the local simulator.

**How it was tested**

The study generated synthetic decays at Springer-like b-values and timing, using reference parameters from the published results and the current CDMD fits. It varied SNR, magnitude bias, pulse modeling and CSF mixing, then asked when local library fits returned the published cortical range.

Method references — [springer protocol sim readme](../analysis/cdmd_cohort/springer_protocol_sim/README.md)

**Evidence**

- [sim_summary.csv](../analysis/cdmd_cohort/springer_protocol_sim/outputs/sim_summary.csv)
- [csf_pv_summary.csv](../analysis/cdmd_cohort/springer_protocol_sim/outputs/csf_pv_summary.csv)
- [degeneracy.csv](../analysis/cdmd_cohort/springer_protocol_sim/outputs/degeneracy.csv)

</details>

<details>
<summary>036. A protocol and estimator combination recreated a large cortical volume mode</summary>

The L2s_D49 unweighted point fit placed 13,997 of 28,000 sampled cortical voxels at V≥3 pL. A kernel-density estimate of that branch peaks near 6 pL. The nine-shell point fit put 12 of 28,000 in that range. The result reproduces one published-like pattern under a different protocol and processing pipeline.

**How it was tested**

The audit applied an unweighted minimum-loss library match to the low- and mid-b long-time arm and compared its cortical volume distribution with A8 on the same sampled voxels. It counted the volume tail and checked the high-volume peak under several histogram and density-smoothing conventions.

Method references — [p1 4 springer reconciliation readme](../analysis/priority1_audits/p1_4_springer_reconciliation/README.md)

**Evidence**

- [histogram_mode_tail_summary.csv](../analysis/priority1_audits/p1_4_springer_reconciliation/histogram_mode_tail_summary.csv)
- [kio_GM_lt_WM_counts.csv](../analysis/priority1_audits/p1_4_springer_reconciliation/kio_GM_lt_WM_counts.csv)
- [provenance_reconciliation.json](../analysis/priority1_audits/p1_4_springer_reconciliation/provenance_reconciliation.json)

**Figures**

- [Single- versus two-time volume distributions](../analysis/priority1_audits/figures/fig6_p1_4_springer_reconciliation.png)
- [Cohort volume histograms](../analysis/priority1_audits/p1_4_springer_reconciliation/cohort_V_histograms.png)

</details>

<details>
<summary>037. Model-dependent exchange rates differ in the same tissue</summary>

The cohort compares NEXI and finite-pulse SMEX with Voronoi MADI, with reciprocal fits to simulated signals and a noise null. In a two-pool model, the reciprocal exchange time 1/tₑₓ equals the sum of outward and inward rates. Model-specific one-way rates and the nominal Voronoi kᵢₒ have distinct interpretations.

**How it was tested**

The team fit NEXI and finite-pulse SMEX to regional or voxelwise CDMD shells and converted the fitted exchange time and fraction to model-defined rates. It also generated decays from each model and fit them with the other model, including simulated noise controls.

Method references — [nexi comparison readme](../analysis/cdmd_cohort/nexi_comparison/README.md) · [crossmodel.md](../analysis/cdmd_cohort/nexi_comparison/outputs/crossmodel.md)

**Evidence**

- [regional_fits.csv](../analysis/cdmd_cohort/nexi_comparison/outputs/regional_fits.csv)
- [crossmodel_madi_to_nexi.csv](../analysis/cdmd_cohort/nexi_comparison/outputs/crossmodel_madi_to_nexi.csv)
- [crossmodel_nexi_to_madi.csv](../analysis/cdmd_cohort/nexi_comparison/outputs/crossmodel_nexi_to_madi.csv)
- [noise_null.csv](../analysis/cdmd_cohort/nexi_comparison/outputs/noise_null.csv)

**Figures**

- [Regional model rates](../analysis/cdmd_cohort/nexi_comparison/figures/fig1_regional.png)
- [Reciprocal simulated fits](../analysis/cdmd_cohort/nexi_comparison/figures/fig2_crossmodel.png)
- [Example model maps](../analysis/cdmd_cohort/nexi_comparison/figures/fig3_maps_sub001.png)
- [Voxelwise rate comparison](../analysis/cdmd_cohort/pi_update/kio_nexi_A_scatter.png)

</details>

<details>
<summary>038. All-b NEXI and SMEX comparisons tested reconstruction effects</summary>

The Mezzano replication outputs include separate magnitude and real-valued aggregate maps. A comparison of parameter maps should retain shell set, estimator and noise-floor conventions.

**How it was tested**

The comparison fit all 16 nonzero shells in the first-session cortical ribbon using NEXI and finite-pulse SMEX. It initialized nonlinear least squares with a grid search and used a calibrated magnitude-noise model for magnitude data and Gaussian least squares for real-valued data.

Method references — [fit_allb.py](../analysis/cdmd_cohort/nexi_mezzano/fit_allb.py)

**Evidence**

- [group_vertex_values_mag_nexi.npz](../analysis/cdmd_cohort/nexi_mezzano/group_vertex_values_mag_nexi.npz)
- [group_vertex_values_real_nexi.npz](../analysis/cdmd_cohort/nexi_mezzano/group_vertex_values_real_nexi.npz)
- [group_vertex_values_real_smex.npz](../analysis/cdmd_cohort/nexi_mezzano/group_vertex_values_real_smex.npz)

**Figures**

- [Magnitude replication](../analysis/cdmd_cohort/nexi_mezzano/fig6_replication_mag.png)
- [Real-valued replication](../analysis/cdmd_cohort/nexi_mezzano/fig6_replication_real.png)

</details>

<details>
<summary>039. SANDIX exchange often hit its lower bound in the local fit</summary>

The sphere-plus-exchange and SANDIX fits agreed on faster apparent exchange in cortex than in cerebral white matter and differed in absolute rates. Local SANDIX fits frequently reached the allowed 1 ms lower bound. The published comparison discussed in the reconciliation used a 15 ms lower bound.

**How it was tested**

The comparison fit the same regional shell signals with sphere-plus-exchange and a SANDIX soma–neurite model. It inspected profiles over exchange time, minimizing over the other parameters at each time. The local and published fit ranges are documented separately.

Method references — [sphere exchange comparison readme](../analysis/cdmd_cohort/sphere_exchange_comparison/README.md) · [MADI_reconciled_assessment_2026-12-06.md](../docs/MADI_reconciled_assessment_2026-12-06.md)

**Evidence**

- [regional_fits.csv](../analysis/cdmd_cohort/sphere_exchange_comparison/outputs/regional_fits.csv)
- [regional_fits_mc.csv](../analysis/cdmd_cohort/sphere_exchange_comparison/outputs/regional_fits_mc.csv)
- [profiles.csv](../analysis/cdmd_cohort/sphere_exchange_comparison/outputs/profiles.csv)
- [Reconciled comparison of fitting bounds](../docs/MADI_reconciled_assessment_2026-12-06.md)

**Figures**

- [Paired model-specific rates](../analysis/cdmd_cohort/sphere_exchange_comparison/figures/kio_models_paired.png)
- [Exchange fit profiles](../analysis/cdmd_cohort/sphere_exchange_comparison/figures/profiles.png)

</details>

<details>
<summary>040. Mixed timing largely restored A8-like GM/WM efflux contrast</summary>

The A1 short-only arm reproduced 7% of the A8 cortical–WM efflux contrast. A3 reached 99% in the real first-session cohort. Different tissue pairs and parameters show different winners.

**How it was tested**

The analysis subtracted each subject’s cerebral white-matter median efflux from their cortical median for each arm. It expressed those contrasts relative to A8 and compared them across timing selections in the real-valued first-session cohort.

Method references — [discriminability.md](../analysis/cdmd_cohort/outputs/discriminability.md)

**Evidence**

- [discriminability.csv](../analysis/cdmd_cohort/outputs/discriminability.csv)
- [agreement_voxelwise_by_session.csv](../analysis/cdmd_cohort/outputs/agreement_voxelwise_by_session.csv)

**Figures**

- [Arm agreement and regional contrast](../analysis/cdmd_cohort/abstract/figures/fig3_agreement_contrast.png)

</details>

<details>
<summary>041. Fine-grid refitting barely shifted centers while exposing coarse-grid sharpness</summary>

For sub-002, refinement increased effective candidate count about fourfold. Typical centers moved 1–2%. The nine-shell cortical density relative SD rose from 0.070 to 0.088. The single-versus-mixed contrast persisted.

**How it was tested**

The original and refined banks were fit to the same selected sub-002 voxels with the same data, amplitude and error scale. The comparison tracked posterior centers, widths and effective candidate count as grid spacing changed.

Method references — [finegrid readme](../analysis/cdmd_cohort/finegrid/README.md)

**Evidence**

- [compare_widths_sub-002.csv](../analysis/cdmd_cohort/finegrid/compare_widths_sub-002.csv)
- [abstract_numbers_original.json](../analysis/cdmd_cohort/finegrid/abstract_numbers_original.json)

**Figures**

- [Grid interpolation errors](../analysis/cdmd_cohort/finegrid/interp_error_comparison.png)
- [Coarse-grid posteriors](../analysis/cdmd_cohort/abstract/figures_v3/fig2_posteriors.png)
- [Refined posterior curves](../analysis/cdmd_cohort/abstract/figures_v3/fig2_posteriors_rhoV2x.png)
- [Refined voxel posterior examples](../analysis/cdmd_cohort/abstract/figures_v3/fig2_posteriors_voxel_rhoV2x.png)

</details>

<details>
<summary>042. Matched SMEX rates changed markedly with aggregation</summary>

In cortical GM, the ROI-mean signal fit gave tₑₓ 67.3 ms and one-way efflux 10.2 s⁻¹. The voxel posterior summary gave one-way efflux 51.2 s⁻¹. MADI’s cortical median was 70.6 s⁻¹. Most WM ROI-mean SMEX fits reached 150 ms.

**How it was tested**

The regional method fits SMEX once to the mean shell signal in each region. The voxel method fits individual voxel decays, computes posterior summaries and then takes regional summaries of those fits. Both convert fitted exchange time and fraction into one-way efflux.

Method references — [comparison.md](../analysis/cdmd_cohort/nexi_comparison/outputs/comparison.md)

**Evidence**

- [regional_fits.csv](../analysis/cdmd_cohort/nexi_comparison/outputs/regional_fits.csv)
- [regional_voxelwise.csv](../analysis/cdmd_cohort/nexi_comparison/outputs/regional_voxelwise.csv)

**Figures**

- [Regional and voxelwise rate summaries](../analysis/cdmd_cohort/nexi_comparison/figures/fig1_regional.png)
- [Paired regional rate comparison](../analysis/cdmd_cohort/pi_update/kio_nexi_B_paired.png)
- [Voxel exchange profiles](../analysis/cdmd_cohort/pi_update/kio_nexi_C_profile.png)

</details>

<details>
<summary>043. Weighted and digitized Springer comparisons test provenance</summary>

Forward curves at published-like settings were compared to digitized signals and nearest or interpolated bank entries. Alternative weighting, histogram smoothing and rare-tail calculations are saved separately from the main P1.4 mode replication.

**How it was tested**

The audit digitized selected published signal curves, then compared them with the nearest or interpolated bank predictions at the documented timings. Separate fits varied weighting and peak-estimation settings to check how interpretations depend on those choices.

Method references — [p1 4 springer reconciliation readme](../analysis/priority1_audits/p1_4_springer_reconciliation/README.md)

**Evidence**

- [forward_nearest_curves.csv](../analysis/priority1_audits/p1_4_springer_reconciliation/forward_nearest_curves.csv)
- [paper_II_exact_param_interpolation.csv](../analysis/priority1_audits/p1_4_springer_reconciliation/paper_II_exact_param_interpolation.csv)
- [weight15_subject_summary.csv](../analysis/priority1_audits/p1_4_springer_reconciliation/weight15_subject_summary.csv)
- [peak_sensitivity_linear_log_kde.csv](../analysis/priority1_audits/p1_4_springer_reconciliation/peak_sensitivity_linear_log_kde.csv)

**Figures**

- [Digitized MADI I decays](../analysis/priority1_audits/p1_4_springer_reconciliation/paper_I_digitized_comparison.png)
- [Digitized MADI II decays](../analysis/priority1_audits/p1_4_springer_reconciliation/paper_II_digitized_comparison.png)
- [Nearest-bank forward curves](../analysis/priority1_audits/p1_4_springer_reconciliation/forward_nearest_curves.png)
- [Forward and human comparison](../analysis/priority1_audits/figures/fig11_springer_forward_and_signal_gap.png)

</details>

## Human timing, preprocessing and regional anatomy

<details>
<summary>044. CDMD and Connectome 2.0 share the nine analysis b-values</summary>

CDMD uses δ=8 ms and Δ=19/49 ms at TE 77 ms. C2 uses δ=6 ms and Δ=13/30 ms at TE 53 ms. Cohort, scanner and reconstruction also differ.

**How it was tested**

The matched analysis intersected the shells available in each dataset and grouped them by short or long diffusion time. This yields the same nine b-values on both sides, with separate protocol-specific pulse widths, separations and echo times from the dataset records.

Method references — [WINDOW_TEST_PREREGISTRATION.md](../analysis/post_abstract_strategy/work/WINDOW_TEST_PREREGISTRATION.md) · [DATASET_RANKING_REPORT.md](../analysis/neuropil_waveform_pilot/dataset_scout/DATASET_RANKING_REPORT.md)

**Evidence**

- [window_test_signals.csv](../analysis/post_abstract_strategy/work/window_test_signals.csv)
- [candidate_datasets.json](../analysis/neuropil_waveform_pilot/dataset_scout/candidate_datasets.json)
- [Protocol encoding manifest](../analysis/neuropil_waveform_pilot/sim/encodings_c2real/encodings.json)

**Figures**

- [Matched shells and protocol timings](../analysis/post_abstract_strategy/cortical_decay_figures_v2/01_matched_decay_v2.png)
- [CDMD acquisition layout](../analysis/cdmd_cohort/abstract/figures_v3/fig1_protocols_modelfree.png)

</details>

<details>
<summary>045. The cortical contrast repeats across CDMD sessions</summary>

The three-shell convexity contrast was negative in 14/14 real first scans and 7/7 rescans, with medians −0.00421 and −0.00336. It challenges a common convex decay under matched measurement assumptions. It leaves the underlying transport mechanism open.

**How it was tested**

For each real-valued cortical mean, the test compared long-time signal at b=4250 with the line extrapolated from short-time b=4750 and 6000. Under a common convex signal-versus-b curve and comparable sampling, the long-time measurement should be at or above that line. The calculation was repeated in the seven available rescans.

Method references — [MADI_reconciled_assessment_2026-12-06.md](../docs/MADI_reconciled_assessment_2026-12-06.md)

**Evidence**

- [within.csv](../analysis/independent_review_2026_12_06/within.csv)

**Figures**

- [First-scan and rescan contrast in panel A](../analysis/independent_review_2026_12_06/evidence.png)

</details>

<details>
<summary>046. The contrast shells have similar but unequal directions</summary>

An antipodal direction-matching audit found median differences below 1° and maxima up to 7.32°. One rescan had 60 directions at b=6000. Signal-level angular sensitivity remains to be quantified.

**How it was tested**

For each session, the audit assigned directions one-to-one between the relevant shells to minimize summed angular mismatch, treating opposite gradient directions as equivalent. It reported matched angle differences using the supplied vectors and counted the four unmatched directions in sub-002’s rescan.

Method references — [MADI_reconciled_assessment_2026-12-06.md](../docs/MADI_reconciled_assessment_2026-12-06.md)

**Evidence**

- [MADI_reconciled_assessment_2026-12-06.md](../docs/MADI_reconciled_assessment_2026-12-06.md)

</details>

<details>
<summary>047. Within CDMD a shared near-best cortical fit exists</summary>

The fixed-amplitude candidate search found median common-loss tolerance 0.86 and maximum 2.46 across 14 cortical means. Median source posterior mass within four score units of the target minimum was 14.4% forward and 8.3% reverse. A voxel noise covariance proxy raised median tolerance to 2.61.

**How it was tested**

Each candidate was scored independently on the short- and long-time shells. The audit subtracted each block’s minimum loss and found the candidate with the smallest larger excess across the two blocks. It also evaluated how much probability from a fit to one block landed near the other block’s best fit.

Method references — [MADI_reconciled_assessment_2026-12-06.md](../docs/MADI_reconciled_assessment_2026-12-06.md) · [audit.py](../analysis/independent_review_2026_12_06/audit.py)

**Evidence**

- [within.csv](../analysis/independent_review_2026_12_06/within.csv)

**Figures**

- [Shared near-best fit in panel B](../analysis/independent_review_2026_12_06/evidence.png)
- [Cortical profile examples](../analysis/post_abstract_strategy/prior_free_figures/fig1_cortex.png)
- [Timing-specific ridges](../analysis/priority1_audits/figures/fig9_two_ridges_cdmd_and_c2.png)

</details>

<details>
<summary>048. Within-scanner apparent volume scaling differs between GM and WM</summary>

In P1.2 the cortical median timing exponent was +0.1, with −0.4 in cerebral WM. The cortical range also occurred in synthetic controls. These profiles use a discrepancy yardstick whose confidence levels are uncalibrated.

**How it was tested**

The audit fit cortical and white-matter mean decays from the same CDMD sessions, using a common nominal rate and packing while allowing the volume at long Δ to scale with effective diffusion time by a power β. It profiled loss over β, then repeated the calculation with sampled ROIs, another grid and synthetic controls.

Method references — [p1 2 scaling and kurtosis readme](../analysis/priority1_audits/p1_2_scaling_and_kurtosis/README.md)

**Evidence**

- [beta_full_profiles.csv](../analysis/priority1_audits/p1_2_scaling_and_kurtosis/beta_full_profiles.csv)
- [replicated_best.csv](../analysis/priority1_audits/p1_2_scaling_and_kurtosis/replicated_best.csv)

**Figures**

- [Cortical and WM scaling profiles](../analysis/priority1_audits/figures/fig2_p1_2_volume_scaling.png)
- [Synthetic control overlap](../analysis/priority1_audits/p1_2_scaling_and_kurtosis/replicate_overlap.png)
- [Profiles and cumulant windows](../analysis/priority1_audits/p1_2_scaling_and_kurtosis/profiles_and_cumulant_window.png)

</details>

<details>
<summary>049. Apparent Voronoi volume falls between CDMD and C2</summary>

In the anatomical comparison, cortical apparent volume was about 0.77 pL in CDMD and 0.38–0.40 pL in C2. White-matter volume was also lower in C2. The separate fixed-amplitude, 14-shell forward transfer calculation gave excess scores of 99.11 in GM and 414.85 in WM. Cohort, TE, reconstruction and shell support differ.

**How it was tested**

Cortical and deep-WM voxels came from anatomical masks. CDMD and C2 were separately fit on the selected nine shells with timing-specific banks. The transfer analysis then froze the source fit and scored its predictions on the target’s 14 supported shells relative to a target-only fit.

Method references — [p1 1 discrepancy and transfer readme](../analysis/priority1_audits/p1_1_discrepancy_and_transfer/README.md)

**Evidence**

- [c2_full_fit_summary.csv](../analysis/priority1_audits/p1_1_discrepancy_and_transfer/c2_full_fit_summary.csv)
- [c2_full_transfer_residuals.csv](../analysis/priority1_audits/p1_1_discrepancy_and_transfer/c2_full_transfer_residuals.csv)

**Figures**

- [Anatomical fitting and transfer](../analysis/priority1_audits/figures/fig4_p1_1_c2_transfer.png)
- [Held-out decay and residuals](../analysis/priority1_audits/figures/fig12_c2_transfer_decay_and_residuals.png)
- [Earlier C2 cortical ROI QC](../analysis/post_abstract_strategy/work/c2_sub01_anat_gm_qc.png)

</details>

<details>
<summary>050. The early signal-selected window test found higher apparent rate and density</summary>

Across correction and fit variants, C2/CDMD volume was roughly 0.46–0.58 and efflux 1.46–2.25 in the original class test. Later anatomical and ROI analyses give different rate changes. The same-source comparator pairs are dependent.

**How it was tested**

The earlier comparison applied the same signal-based voxel rule to select a gray-matter-like class in each dataset, using short-time b=1500 and 4750. It fit the selected class-median signals separately with each timing-specific bank and calculated C2/CDMD parameter ratios under alternative signal and amplitude treatments.

Method references — [WINDOW_TEST_PREREGISTRATION.md](../analysis/post_abstract_strategy/work/WINDOW_TEST_PREREGISTRATION.md) · [window_test.py](../analysis/post_abstract_strategy/probes/window_test.py)

**Evidence**

- [window_test_ratios.csv](../analysis/post_abstract_strategy/work/window_test_ratios.csv)
- [window_test_matched_ratios.csv](../analysis/post_abstract_strategy/work/window_test_matched_ratios.csv)
- [cdmd_between_subject_spread.csv](../analysis/post_abstract_strategy/work/cdmd_between_subject_spread.csv)

**Figures**

- [Volume-ratio comparisons](../analysis/post_abstract_strategy/lab_meeting_2026-11-20/figure02_volume_ratio.pdf)
- [Efflux-ratio comparisons](../analysis/post_abstract_strategy/lab_meeting_2026-11-20/figure03_exchange_ratio.pdf)
- [Volume profiles for selected subjects](../analysis/post_abstract_strategy/cortical_decay_figures_v2/06_cell_volume_profile.png)

</details>

<details>
<summary>051. Magnitude correction and preprocessed C2 comparisons retain substantial volume shift</summary>

The window tests compare real-valued signal, raw magnitude and two magnitude corrections, with separate preprocessed C2 results. Taking the square root after subtracting the noise floor from the directional second moment estimates directional RMS. That statistic can differ from the arithmetic powder mean.

**How it was tested**

The analysis estimated magnitude noise from split directions at low b and compared unchanged magnitude signal, a Rician mean correction and a second-moment correction. It recomputed nine-shell fits on raw and preprocessed C2 variants and compared them with CDMD under matching signal conventions where available.

Method references — [PREPROCESSED_TEST_PREREGISTRATION.md](../analysis/post_abstract_strategy/work/PREPROCESSED_TEST_PREREGISTRATION.md) · [window_test.py](../analysis/post_abstract_strategy/probes/window_test.py)

**Evidence**

- [preproc_test_fits.csv](../analysis/post_abstract_strategy/work/preproc_test_fits.csv)
- [window_test_matched_fits.csv](../analysis/post_abstract_strategy/work/window_test_matched_fits.csv)
- [harmonized_cortical_fit_summary.csv](../analysis/post_abstract_strategy/work/c2_sub01_harmonized/harmonized_cortical_fit_summary.csv)

**Figures**

- [Window comparison sensitivity](../analysis/post_abstract_strategy/explainer_v3/v3_05_window_robustness.png)
- [Magnitude-matched maps](../analysis/post_abstract_strategy/lab_meeting_2026-11-20/review/madi_map_comparison_magnitude.png)
- [Magnitude-matched profiles](../analysis/post_abstract_strategy/lab_meeting_2026-11-20/review/fig1_cortex_magnitude.png)
- [Real-versus-magnitude map comparison within CDMD](../analysis/cdmd_cohort/pi_update/maps_sub-001_realmag_all9.png)

</details>

<details>
<summary>052. Registration did not establish a shared C2 participant</summary>

Cross-release alignment produced an inconclusive identity check. C2 subject comparisons should be treated as unpaired unless independently identified.

**How it was tested**

The registration probe aligned b₀ volumes across C2 releases using rigid and affine registration in both directions. It compared image correlations, CSF mask overlap and estimated scaling against a stated same-person rule. Poor or asymmetric alignment limited what could be inferred about identity.

Method references — [P5_same_person.md](../analysis/post_abstract_strategy/agent_reports/P5_same_person.md)

**Evidence**

- [P5_same_person.md](../analysis/post_abstract_strategy/agent_reports/P5_same_person.md)
- [qc_summary.json](../analysis/post_abstract_strategy/work/c2_sub01_harmonized/qc_summary.json)

**Figures**

- [Cross-release registration check](../analysis/post_abstract_strategy/work/c2_same_person.png)

</details>

<details>
<summary>053. The same-b signal varies less than the frozen library predicts</summary>

The early signal-class test found limited cross-window changes at matched b, with a larger predicted short-time shift when freezing a CDMD Voronoi fit. Interpolation provides short-vs-long comparisons where acquired b-values differ.

**How it was tested**

Class-median signals were compared at fixed b by interpolating log signal between measured b-values within each timing block. The resulting timing contrasts were compared with protocol-specific predictions made by keeping the CDMD Voronoi parameters fixed.

Method references — [time_dependence.py](../analysis/post_abstract_strategy/probes/time_dependence.py)

**Evidence**

- [time_dependence_modelfree.csv](../analysis/post_abstract_strategy/work/time_dependence_modelfree.csv)
- [time_dependence_jointfit.csv](../analysis/post_abstract_strategy/work/time_dependence_jointfit.csv)

**Figures**

- [Observed and predicted timing dependence](../analysis/post_abstract_strategy/cortical_decay_figures_v2/05_signal_vs_diffusion_time.png)
- [Matched-shell decays](../analysis/post_abstract_strategy/cortical_decay_figures_v2/01_matched_decay_v2.png)
- [Transferred decay and residuals](../analysis/post_abstract_strategy/cortical_decay_figures_v2/03_transfer_predictions_v2.png)

</details>

<details>
<summary>054. Reference and one-subject stress tests tracked normalization and noise floors</summary>

CSF diffusivity, odd/even shell variance and real-versus-magnitude checks provide separate calibration diagnostics. The diffusivity-scale profiles show how the preferred scale and uncertainty vary across tissue, amplitude assumptions and b-range.

**How it was tested**

The team measured low-b behavior in CSF and estimated signal variability from odd/even direction halves. It compared the same subject’s real and magnitude decays and fit a range of diffusivity scale factors with different b-ranges and amplitude treatments.

Method references — [X2_one_subject_digest.md](../analysis/post_abstract_strategy/agent_reports/X2_one_subject_digest.md) · [cdmd_floor_bias.py](../analysis/post_abstract_strategy/probes/cdmd_floor_bias.py)

**Evidence**

- [floor_check_sub-002.csv](../analysis/post_abstract_strategy/work/one_subject/floor_check_sub-002.csv)
- [floor_bias_sub-002.csv](../analysis/post_abstract_strategy/work/one_subject/floor_bias_sub-002.csv)
- [E_alpha_profile_sub-002.csv](../analysis/post_abstract_strategy/work/one_subject/E_alpha_profile_sub-002.csv)

**Figures**

- [Baseline and residual checks](../analysis/post_abstract_strategy/explainer_v3/v3_01_noise_and_residuals.png)
- [Diffusivity and amplitude profiles](../analysis/post_abstract_strategy/explainer_v3/v3_02_diffusivity_and_amplitude.png)

</details>

<details>
<summary>055. WAND adds more timings with coupled b-values</summary>

The WAND AxCaliber probe used magnitude scans from two subjects at Δ=18, 30, 42 and 55 ms. Each timing used a different pair of b-values and 30 directions per shell. The data therefore provide only limited separation of timing and b dependence.

**How it was tested**

For each of the two WAND subjects, the probe formed shell means at each of four diffusion times, estimated noise from split directions, and fit different timing subsets with fixed and free amplitude. Signal ratios at shared b were estimated by log-linear interpolation from the available b-values.

Method references — [X1_wand_run.md](../analysis/post_abstract_strategy/agent_reports/X1_wand_run.md) · [wand_test.py](../analysis/post_abstract_strategy/probes/wand_test.py)

**Evidence**

- [wand_modelfree.csv](../analysis/post_abstract_strategy/work/wand_modelfree.csv)
- [wand_fits.csv](../analysis/post_abstract_strategy/work/wand_fits.csv)

</details>

<details>
<summary>056. The anatomical rank did not validate fitted soma fraction</summary>

Across nine GM regions, estimated soma fraction against the assumed histological rank gave Spearman −0.083 in CDMD and −0.150 in C2. Some smaller, selected subsets were more favorable. ROIs partly overlap and ranks are proxies for anatomy.

**How it was tested**

The preregistered comparison arranged nine gray-matter regions in an anatomy-based soma-share order. Regional neuropil fits were compared with those ranks using Spearman correlation, with CDMD and C2 evaluated separately. The ranks were an anatomical proxy.

Method references — [DESIGN_AND_PREREGISTRATION.md](../analysis/phisoma_transect_validation/DESIGN_AND_PREREGISTRATION.md) · [phisoma transect validation report](../analysis/phisoma_transect_validation/REPORT.md)

**Evidence**

- [statistical_tests_summary.csv](../analysis/phisoma_transect_validation/tables/statistical_tests_summary.csv)
- [neuropil5d_roi_summary.csv](../analysis/phisoma_transect_validation/tables/neuropil5d_roi_summary.csv)

**Figures**

- [Regional rank and fitted soma fraction](../analysis/phisoma_transect_validation/figures/fig1_cytoarchitectonic_transect.png)
- [Human ROIs against synthetic sweep](../analysis/phisoma_transect_validation/figures/fig2_phase_diagram_overlay.png)
- [C2 atlas registration and masks](../analysis/phisoma_transect_validation/figures/fig0_c2_atlas_fusion_qa.png)

</details>

<details>
<summary>057. Loss of V1 explains most of the erosion-associated rank change</summary>

The rank correlation with Voronoi volume ratio was 0.500 across all nine regions, 0.833 after dropping V1 from those same un-eroded data and 0.857 after erosion of the remaining eight.

**How it was tested**

The reanalysis compared rank correlations for the original nine ROIs, the same full masks with V1 omitted, and the eight regions that survived erosion. Holding the ROI list constant in the last two comparisons isolates the change attributable to the mask operation from the change in which regions were included.

Method references — [audit.py](../analysis/independent_review_2026_12_06/audit.py) · [phisoma transect validation report](../analysis/phisoma_transect_validation/REPORT.md)

**Evidence**

- [rank.csv](../analysis/independent_review_2026_12_06/rank.csv)
- [voronoi_crosswindow_12roi.csv](../analysis/phisoma_transect_validation/tables/voronoi_crosswindow_12roi.csv)

**Figures**

- [Un-eroded and eroded ROI comparisons](../analysis/phisoma_transect_validation/figures/fig1_cytoarchitectonic_transect.png)
- [Boundary and mask effects](../analysis/phisoma_transect_validation/figures/fig3_boundary_transects_and_mixing.png)

</details>

<details>
<summary>058. Regional associations depend on the endpoint and shared noise</summary>

The regional rank showed a stronger association with forward transfer error than with the within-CDMD scaling exponent. In the simulated null, reusing the same noisy signals produced an association between the two fit summaries. The association weakened when the noise was independent. Shared anatomy and ROI definition still affect the observed associations.

**How it was tested**

The analysis used independently assigned anatomical ranks and assessed volume ratios, forward transfer error and within-CDMD scaling separately. Null simulations fit two model summaries to the same or independent noise draws. Additional tests split participants or sessions and varied ROI erosion and partial-volume controls.

Method references — [DESIGN_AND_PREREGISTRATION.md](../analysis/phisoma_transect_validation/DESIGN_AND_PREREGISTRATION.md) · [phisoma transect validation report](../analysis/phisoma_transect_validation/REPORT.md)

**Evidence**

- [synthetic_noise_null_summary.csv](../analysis/phisoma_transect_validation/tables/synthetic_noise_null_summary.csv)
- [boundary_transects_and_mixing.csv](../analysis/phisoma_transect_validation/tables/boundary_transects_and_mixing.csv)
- [cdmd_within_beta_summary.csv](../analysis/phisoma_transect_validation/tables/cdmd_within_beta_summary.csv)

**Figures**

- [Shared-noise controls](../analysis/phisoma_transect_validation/figures/fig4_anticircularity_and_controls.png)
- [Regional boundary checks](../analysis/phisoma_transect_validation/figures/fig3_boundary_transects_and_mixing.png)

</details>

<details>
<summary>059. Preprocessed C2 retained the volume difference under the declared decision rule</summary>

Six primary variants yielded ratios about 0.42–0.49, below the registered 0.65 cutoff. Tested mask and signal perturbations on sub-01 gave about 0.39–0.53. The comparison remains cross-dataset.

**How it was tested**

The preregistration reused the same b-shell class rule and set a maximum volume ratio of 0.65 for six preprocessed comparisons. It treated fixed and free amplitude as separate variants. Follow-up fits perturbed masks and signal handling on C2 sub-01.

Method references — [PREPROCESSED_TEST_PREREGISTRATION.md](../analysis/post_abstract_strategy/work/PREPROCESSED_TEST_PREREGISTRATION.md) · [PREPROCESSED_TEST_STATUS.md](../analysis/post_abstract_strategy/work/PREPROCESSED_TEST_STATUS.md)

**Evidence**

- [preproc_test_ratios.csv](../analysis/post_abstract_strategy/work/preproc_test_ratios.csv)
- [PREPROCESSED_TEST_STATUS.md](../analysis/post_abstract_strategy/work/PREPROCESSED_TEST_STATUS.md)

**Figures**

- [Preprocessing and robustness checks](../analysis/post_abstract_strategy/explainer_v3/v3_05_window_robustness.png)
- [Exploratory C2 anatomical mask](../analysis/post_abstract_strategy/work/c2_sub01_anat_gm_qc.png)

</details>

<details>
<summary>060. Thermal and structured-discrepancy likelihoods gave different interval widths</summary>

In P1.1, the thermal-only proxy reduced cortical 90% interval widths to 39%, 44% and 42% of the working-error estimates for efflux, density and volume. Adding leave-one-subject-out structured discrepancy preserved broadly similar cortical centers. This audit used sampled voxels and a thermal proxy.

**How it was tested**

For each held-out CDMD subject, fits used either a constant error scale, a thermal proxy propagated from b₀ repeats, or that thermal covariance plus structured residual covariance estimated from the other 13 subjects. The audit compared marginal 90% intervals for the same sampled voxels under all three settings.

Method references — [p1 1 discrepancy and transfer readme](../analysis/priority1_audits/p1_1_discrepancy_and_transfer/README.md)

**Evidence**

- [subject_tier_summary.csv](../analysis/priority1_audits/p1_1_discrepancy_and_transfer/subject_tier_summary.csv)
- [subject_noise_covariances.npz](../analysis/priority1_audits/p1_1_discrepancy_and_transfer/subject_noise_covariances.npz)

**Figures**

- [Likelihood sensitivity of cortical marginals](../analysis/priority1_audits/figures/fig1_cortex_marginals_14sub.png)

</details>

<details>
<summary>061. Magnitude-matched display was recomputed on the same CDMD cortex mask</summary>

The profile redo holds the original 60,786-voxel anatomy-based CDMD ROI fixed and changes only reconstruction and correction. Its C2 comparison uses a 15,901-voxel signal-selected class. The separate map redo uses the same slice and checks stored colors against fit values.

**How it was tested**

The replot kept the original sub-002 cortical voxel set, substituted magnitude shell means corrected by subtracting the estimated noise contribution from their second moment, and reran profiles. The separate slice-map replot retained the previous masks and checked the displayed values against the saved fits.

Method references — [magnitude_cortical_provenance.md](../analysis/post_abstract_strategy/lab_meeting_2026-11-20/review/magnitude_cortical_provenance.md) · [magnitude_map_provenance.md](../analysis/post_abstract_strategy/lab_meeting_2026-11-20/review/magnitude_map_provenance.md)

**Evidence**

- [magnitude_cortical_inputs.npz](../analysis/post_abstract_strategy/lab_meeting_2026-11-20/review/magnitude_cortical_inputs.npz)
- [magnitude_cortical_summary.csv](../analysis/post_abstract_strategy/lab_meeting_2026-11-20/review/magnitude_cortical_summary.csv)
- [magnitude_map_validation.csv](../analysis/post_abstract_strategy/lab_meeting_2026-11-20/review/magnitude_map_validation.csv)

**Figures**

- [Recomputed cortical profiles](../analysis/post_abstract_strategy/lab_meeting_2026-11-20/review/fig1_cortex_magnitude.png)
- [Recomputed axial maps](../analysis/post_abstract_strategy/lab_meeting_2026-11-20/review/madi_map_comparison_magnitude.png)

</details>

## Biophysical counterexamples and independent checks

<details>
<summary>062. Soma-free signals reproduce several apparent MADI shifts</summary>

Across 72 stick-plus-water simulations, the median C2/CDMD volume ratio was about 0.58. Practically impermeable tissues could still produce positive fitted efflux and a short-time transfer residual. The simulated amplitude shift did not reproduce the human asymmetry.

**How it was tested**

A finite-pulse SMEX model generated the signals of stick-plus-water substrates across a grid of fractions, diffusivities and exchange times. The same tissue was simulated at each acquisition, then fit independently with the two Voronoi banks to compare apparent volume, efflux and frozen transfer error.

Method references — [alternative substrate comparison report](../analysis/post_abstract_strategy/alternative_substrate_comparison/REPORT.md)

**Evidence**

- [primary_pairs.csv](../analysis/post_abstract_strategy/alternative_substrate_comparison/tables/primary_pairs.csv)
- [zero_exchange_check.csv](../analysis/post_abstract_strategy/alternative_substrate_comparison/tables/zero_exchange_check.csv)
- [transfer_residuals.csv](../analysis/post_abstract_strategy/alternative_substrate_comparison/tables/transfer_residuals.csv)

**Figures**

- [Synthetic apparent volume and efflux](../analysis/post_abstract_strategy/alternative_substrate_comparison/figures/fig1_volume_exchange.png)
- [Synthetic transfer and residuals](../analysis/post_abstract_strategy/alternative_substrate_comparison/figures/fig2_signals_transfer.png)

</details>

<details>
<summary>063. Amplitude, noise, relaxation and simple contaminants were stress-tested</summary>

The early window controls vary stick or dot contamination, amplitude, diffusivity or size mixture. The soma-free study adds seeded noise, TE with compartment T₂ and CSF, and compares amplitudes. Results depend on the nuisance model and the fitted scale.

**How it was tested**

The window controls changed one modeled nuisance at a time, including a stick or dot fraction, baseline scale, diffusivity or size distribution. Separate soma-free simulations added repeated noise draws and echo-time-dependent compartment weighting, then repeated matched fits under fixed and free amplitude.

Method references — [window_controls.py](../analysis/post_abstract_strategy/probes/window_controls.py) · [alternative substrate comparison report](../analysis/post_abstract_strategy/alternative_substrate_comparison/REPORT.md)

**Evidence**

- [window_null_sims.csv](../analysis/post_abstract_strategy/work/window_null_sims.csv)
- [window_controls.csv](../analysis/post_abstract_strategy/work/window_controls.csv)
- [noise_summary.csv](../analysis/post_abstract_strategy/alternative_substrate_comparison/tables/noise_summary.csv)
- [te_arm_summary.csv](../analysis/post_abstract_strategy/alternative_substrate_comparison/tables/te_arm_summary.csv)

**Figures**

- [Noise and control fits](../analysis/post_abstract_strategy/alternative_substrate_comparison/figures/fig3_robustness_controls.png)
- [Echo-time and compartment T₂ sensitivity](../analysis/post_abstract_strategy/alternative_substrate_comparison/figures/fig4_te_t2_arm.png)
- [Human window and nuisance controls](../analysis/post_abstract_strategy/explainer_v3/v3_05_window_robustness.png)

</details>

<details>
<summary>064. A synthetic impermeable cortex-like neuropil fit yielded apparent efflux</summary>

The hybrid sphere–cylinder model has no open intracellular soma–neurite junction. The zero-permeability benchmark returned apparent Voronoi rates of 8 and 16 s⁻¹ under CDMD and C2, with a forward transfer excess near 54.

**How it was tested**

A simulated gray-matter-like phantom contained impermeable spheres and neurites alongside an extracellular pool. The test fit its CDMD and C2 timing signals with the closed-cell library, then used the CDMD fit to predict C2 and compared with the target’s own best fit.

Method references — [neuropil phantom validation report](../analysis/post_abstract_strategy/neuropil_phantom_validation/REPORT.md)

**Evidence**

- [archetypes_summary.csv](../analysis/post_abstract_strategy/neuropil_phantom_validation/tables/archetypes_summary.csv)
- [x3d_vs_twin_pairs.csv](../analysis/post_abstract_strategy/neuropil_phantom_validation/tables/x3d_vs_twin_pairs.csv)

**Figures**

- [Phantom-derived transfer signals](../analysis/post_abstract_strategy/neuropil_phantom_validation/figures/fig1_archetype_transfer_and_residuals.png)
- [Explicit and effective ECS comparison](../analysis/post_abstract_strategy/neuropil_phantom_validation/figures/fig3_x3d_vs_effective_ecs.png)

</details>

<details>
<summary>065. Soma-rich phantoms sometimes agree across windows while missing the size</summary>

Among 136 synthetic cases with intracellular soma share ≥0.8 with R²/(2Dᵢ)≤13 ms, 105 gave C2/CDMD volume ratios in [0.8, 1.2]. Of those 105, 51 also recovered the known sphere volume to within ±20% at both timings. These counts use the fixed-amplitude best fits.

**How it was tested**

The reanalysis selected fixed-amplitude Sobol phantoms with intracellular soma share ≥0.8 and R²/(2Dᵢ)≤13 ms. It counted agreement between fitted volumes separately from accuracy against the generating sphere volume for both acquisitions.

Method references — [audit.py](../analysis/independent_review_2026_12_06/audit.py) · [neuropil phantom validation report](../analysis/post_abstract_strategy/neuropil_phantom_validation/REPORT.md)

**Evidence**

- [sobol_phase_diagram.csv](../analysis/post_abstract_strategy/neuropil_phantom_validation/tables/sobol_phase_diagram.csv)
- [phantoms.csv](../analysis/independent_review_2026_12_06/phantoms.csv)

**Figures**

- [Soma fraction sweep](../analysis/post_abstract_strategy/neuropil_phantom_validation/figures/fig2_phisoma_invariance_phase_diagram.png)
- [Regional overlay](../analysis/phisoma_transect_validation/figures/fig2_phase_diagram_overlay.png)

</details>

<details>
<summary>066. The closed-cell restriction crossing does not identify a physiological rate component</summary>

At representative fitted geometries, about four fifths of the nominal rate needed to reach a long/short signal ratio of 0.90 was already needed to bring the modeled ratio down to 1.00. This is a property of the chosen library paths.

**How it was tested**

At a fixed representative geometry, the probe swept nominal efflux and calculated the long-to-short signal ratio at common b. It read the rates where the ratio reached 1.00 and 0.90. These thresholds describe how the library curve responds to changing its rate parameter.

Method references — [d0_probe2.py](../analysis/post_abstract_strategy/probes/d0_probe2.py) · [MADI_paper_proposal_and_evidence_audit_2026-12-05.md](../docs/MADI_paper_proposal_and_evidence_audit_2026-12-05.md)

**Evidence**

- [d0_probe2.py](../analysis/post_abstract_strategy/probes/d0_probe2.py)
- [MADI_paper_proposal_and_evidence_audit_2026-12-05.md](../docs/MADI_paper_proposal_and_evidence_audit_2026-12-05.md)

**Figures**

- [Restriction crossing at fixed geometry](../analysis/post_abstract_strategy/explainer_v3/v3_03_restriction_offset.png)
- [Timing and apparent efflux](../analysis/priority1_audits/figures/fig8_powerlaw_empirical_and_kio_tradeoff.png)

</details>

<details>
<summary>067. A crossed timing test changed fit estimates even with identical target signals</summary>

The independent fixed-amplitude check fitted the exact same nonexchanging stick-plus-ball decay. At δ=8 ms, changing the separation pair moved volume from 0.318 to 0.508 pL and apparent efflux from 45 to 24 s⁻¹. Residuals remained measurable.

**How it was tested**

The test generated the same ideal nonexchanging stick-plus-ball decay on the same b-grid. It fit that target at several combinations of pulse width and short/long separation pairs using the stored universal bank and fixed baseline, so changes in the best fit reflect the timing-specific bank predictions.

Method references — [MADI_reconciled_assessment_2026-12-06.md](../docs/MADI_reconciled_assessment_2026-12-06.md)

**Evidence**

- [MADI_reconciled_assessment_2026-12-06.md](../docs/MADI_reconciled_assessment_2026-12-06.md)
- [madi_dense_universal_remediated.npz](../data/libraries/madi_dense_universal_remediated.npz)
- [surface.csv](../analysis/priority1_audits/p1_2_scaling_and_kurtosis/surface.csv)

**Figures**

- [Related timing-surface probe](../analysis/priority1_audits/figures/fig7_scaling_laws_and_exponent_plane.png)

</details>

<details>
<summary>068. Terms for membrane rate, exchange time and apparent recovery have different definitions</summary>

With κ=0.034 µm/ms and cylinder radius 0.5 µm, κA/V gives nominal neurite efflux 136 s⁻¹ and a 7.35 ms reciprocal rate. A sphere of radius 6 µm gives 17 s⁻¹ and 58.8 ms. A fitted FEXI recovery time or a multi-pool mixing mode depends on additional transport and encoding assumptions.

**How it was tested**

The nominal one-way rate was computed as permeability times surface area per volume, using 2/r for a long cylinder and 3/r for a sphere. Taking its reciprocal gives the associated residence-time estimate. A two-pool mixing rate also includes the return rate.

Method references — [SPEC.md](../analysis/neuropil_waveform_pilot/SPEC.md)

**Evidence**

- [SPEC.md](../analysis/neuropil_waveform_pilot/SPEC.md)
- [c2_harmonized_residence_times.csv](../analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/c2_harmonized_residence_times.csv)

**Figures**

- [Neuropil residence-time summaries](../analysis/neuropil_waveform_pilot/figures/realdata/pdf_residence_times.png)
- [Model-specific rate and time comparison](../analysis/neuropil_waveform_pilot/figures/realdata/pdf_residence_overview.png)

</details>

<details>
<summary>069. Independent off-grid simulations support interpolation for most tested shells</summary>

The 50-point P1.3 CDMD check gave median acquired-shell absolute error 0.091 and maximum 0.488 in units of the working discrepancy scale. C2 was checked separately. These samples do not cover the entire mapped parameter space.

**How it was tested**

The off-grid validation generated independent signals for 10 gray-matter-like density/volume geometries at five intermediate rates each. It measured absolute interpolation error against these simulated signals at the acquired shells and compared those errors with Monte Carlo standard errors.

Method references — [p1 3 gm mc and microphysics readme](../analysis/priority1_audits/p1_3_gm_mc_and_microphysics/README.md)

**Evidence**

- [acquired_shell_metrics.json](../analysis/priority1_audits/p1_3_gm_mc_and_microphysics/acquired_shell_metrics.json)
- [interpolation_c2_acquired_shells.csv](../analysis/priority1_audits/p1_3_gm_mc_and_microphysics/interpolation_c2_acquired_shells.csv)

**Figures**

- [Off-grid simulation errors](../analysis/priority1_audits/figures/fig5_p1_3_interp_and_db.png)

</details>

<details>
<summary>070. The phase proxy and length-scale tests delimit a simple scaling explanation</summary>

The timing surface sampled 805 stored timing pairs for 72 synthetic tissues. Finite-b cumulant fits to the zero-efflux ensemble varied with b-range. Gradient dephasing lengths can be comparable to the restriction scale at high b, which limits interpretation from asymptotic scaling alone.

**How it was tested**

The timing sweep fit synthetic SMEX decays with closed-cell bank signals at 805 stored timing pairs and a common b design. A separate test fit low-b log-signal cumulants over different b-ranges and compared gradient dephasing lengths with fitted spherical-equivalent restriction lengths.

Method references — [p1 2 scaling and kurtosis readme](../analysis/priority1_audits/p1_2_scaling_and_kurtosis/README.md) · [localization.py](../analysis/priority1_audits/p1_2_scaling_and_kurtosis/localization.py)

**Evidence**

- [phase_proxy.csv](../analysis/priority1_audits/p1_2_scaling_and_kurtosis/phase_proxy.csv)
- [surface.csv](../analysis/priority1_audits/p1_2_scaling_and_kurtosis/surface.csv)

**Figures**

- [Timing surface and exponents](../analysis/priority1_audits/figures/fig7_scaling_laws_and_exponent_plane.png)
- [Cumulant fit windows](../analysis/priority1_audits/p1_2_scaling_and_kurtosis/profiles_and_cumulant_window.png)

</details>

<details>
<summary>071. The Eq. 5 label and histological comparison require consistent weighting</summary>

For a representative fitted cortical geometry at vᵢ=0.89 and V=0.76 pL, the reference cell-mean A/V is 0.699 µm⁻¹. The corresponding fitted density of 1.17 million cells/mm³ is high relative to the unmatched human V1 count example. A local Gaussian wall-crossing conversion is insufficient to universally rescale all efflux labels.

**How it was tested**

The analysis evaluated the reference table’s cell-mean surface-to-volume ratio at the chosen packing and volume. It then used the model relation between packing, cell density and cell volume to compare the implied density with a published V1 count, accounting for the difference between a cell-mean ratio and a volume-weighted ratio.

Method references — [MADI_reconciled_assessment_2026-12-06.md](../docs/MADI_reconciled_assessment_2026-12-06.md)

**Evidence**

- [geometry_reference_si_kappa_0p9.npz](../data/geometry_reference_si_kappa_0p9.npz)
- [MADI_reconciled_assessment_2026-12-06.md](../docs/MADI_reconciled_assessment_2026-12-06.md)

**Figures**

- [Regional geometry context](../analysis/cdmd_cohort/pi_update/figure_geometry_regions.png)
- [Separate sphere-lattice rate calibration in panel B](../analysis/connected_cell_validation/stage2/out/fig3_exchange.png)

</details>

<details>
<summary>072. Plots isolate source-only and target-refitted residuals</summary>

The cortical decay comparison has separate-fit, joint-fit and frozen-transfer panels. A separate simulated example includes residuals for the target-refitted and frozen-transfer curves. The source tables identify which curve used target measurements during fitting.

**How it was tested**

For each target shell set, one panel shows a fit made directly to that data. The transfer panel instead predicts it using the source fit with tissue parameters frozen. The joint fit shares tissue parameters across both, with amplitude handling recorded for each model comparison.

Method references — [cortical decay figures v2 readme](../analysis/post_abstract_strategy/cortical_decay_figures_v2/README.md) · [alternative substrate comparison report](../analysis/post_abstract_strategy/alternative_substrate_comparison/REPORT.md)

**Evidence**

- [figure04_residual_values.csv](../analysis/post_abstract_strategy/lab_meeting_2026-11-20/review/figure04_residual_values.csv)
- [derived_timing_ratios.csv](../analysis/post_abstract_strategy/cortical_decay_figures_v2/derived_timing_ratios.csv)
- [derived_v_profile.csv](../analysis/post_abstract_strategy/cortical_decay_figures_v2/derived_v_profile.csv)

**Figures**

- [Separate fits and residuals](../analysis/post_abstract_strategy/cortical_decay_figures_v2/02_separate_fits_v2.png)
- [Transferred fits and residuals](../analysis/post_abstract_strategy/cortical_decay_figures_v2/03_transfer_predictions_v2.png)
- [Separate, joint and transfer scores](../analysis/post_abstract_strategy/cortical_decay_figures_v2/04_model_comparison_v2.png)
- [Example with plotted transfer residuals](../analysis/post_abstract_strategy/lab_meeting_2026-11-20/review/figure04_example.png)

</details>

## Neuropil waveform pilot and human model comparisons

<details>
<summary>073. The waveform pilot built a validated simulation and surrogate bank</summary>

The first-stage verification exercised 152 encoding columns and the merge procedure for a planned 1,088-point bank. Later pilot output includes the full bank. The production model uses separate spheres and straight cylinders with effective extracellular diffusion and randomized neurite re-entry.

**How it was tested**

The pilot simulated finite spheres, neurites and an effective extracellular pool under PGSE, tensor-valued and FEXI waveforms. The first stage checked limits, rotations, rate derivatives and shard merging before production. A surrogate was then trained to evaluate the simulation bank more quickly.

Method references — [SPEC.md](../analysis/neuropil_waveform_pilot/SPEC.md) · [STAGE1_VERIFICATION.md](../analysis/neuropil_waveform_pilot/STAGE1_VERIFICATION.md)

**Evidence**

- [verified_pilot_metrics.json](../analysis/neuropil_waveform_pilot/verified_pilot_metrics.json)
- [stage1_physics_gates.json](../analysis/neuropil_waveform_pilot/outputs/stage1_physics_gates.json)
- [diag_score_kappa.json](../analysis/neuropil_waveform_pilot/outputs/diag_score_kappa.json)
- [DEVIATIONS.md](../analysis/neuropil_waveform_pilot/DEVIATIONS.md)
- [Stage 1 verification](../analysis/neuropil_waveform_pilot/STAGE1_VERIFICATION.md)

**Figures**

- [Waveforms and model response](../analysis/neuropil_waveform_pilot/figures/fig1_waveform_physics.png)
- [Surrogate validation and derivatives](../analysis/neuropil_waveform_pilot/figures/figS1_surrogate_noise_jacobian.png)

</details>

<details>
<summary>074. The 80 mT/m design improved Fisher precision but missed the SNR-50 target</summary>

The optimized design uses 180 volumes with 4 b₀, 106 PGSE, 59 STE and 11 filtered FEXI. At SNR 50 the median relative CRLB for κ was about 49%, compared with 104% for PGSE alone and 88% for the balanced combined design. The precision criterion was 30%.

**How it was tested**

Each 80 mT/m candidate protocol was scored with a Fisher matrix that accounts for uncertainty in baseline amplitude. The optimization allocated repeats across waveforms using an information-based objective. It then assessed relative permeability bounds on the simulated parameter set, including points held out from the design step.

Method references — [PILOT_DECISION_REPORT.md](../analysis/neuropil_waveform_pilot/PILOT_DECISION_REPORT.md)

**Evidence**

- [protocols.json](../analysis/neuropil_waveform_pilot/outputs/stage2/protocols.json)
- [crlb_summary.csv](../analysis/neuropil_waveform_pilot/outputs/stage2/tables/crlb_summary.csv)
- [crlb_archetypes.csv](../analysis/neuropil_waveform_pilot/outputs/stage2/tables/crlb_archetypes.csv)

**Figures**

- [Design-specific CRLB and precision](../analysis/neuropil_waveform_pilot/figures/fig2_crlb_landscapes.png)

</details>

<details>
<summary>075. Specificity improved for the tested structural family</summary>

At the study’s decision threshold, zero positive detections were observed in the simulated null trials for the two combined designs. PGSE reached 11.2% in the deep-WM T₂ mismatch condition. The simulations used four archetypes and repeated noise.

**How it was tested**

For each protocol and each of four zero-permeability archetypes, the study fit 250 simulated Gaussian noise realizations at SNR 50. It counted detections when the 90% posterior interval excluded permeability at or below 0.0025 µm/ms, under matched and perturbed compartment T₂.

Method references — [PILOT_DECISION_REPORT.md](../analysis/neuropil_waveform_pilot/PILOT_DECISION_REPORT.md) · [03_recovery_and_bias.py](../analysis/neuropil_waveform_pilot/stage2/03_recovery_and_bias.py)

**Evidence**

- [specificity.csv](../analysis/neuropil_waveform_pilot/outputs/stage2/tables/specificity.csv)
- [03_recovery.json](../analysis/neuropil_waveform_pilot/outputs/stage2/03_recovery.json)

**Figures**

- [Null and positive-control recovery](../analysis/neuropil_waveform_pilot/figures/fig3_archetype_posteriors_and_specificity.png)

</details>

<details>
<summary>076. Better average Fisher precision did not guarantee better cortical recovery</summary>

At true cortical κ=0.020 µm/ms the optimized synthetic recovery had median posterior mean 0.0344, RMSE 0.0155 and 70.4% coverage for nominal 90% intervals. PGSE-only RMSE was 0.0131 with wider intervals.

**How it was tested**

The study generated 250 noisy cortical decays at a known permeability and SNR 50 for each protocol, then fit them with the surrogate posterior. It compared fitted posterior means with truth by RMSE and counted how often nominal 90% intervals covered the generating value.

Method references — [PILOT_DECISION_REPORT.md](../analysis/neuropil_waveform_pilot/PILOT_DECISION_REPORT.md) · [03_recovery_and_bias.py](../analysis/neuropil_waveform_pilot/stage2/03_recovery_and_bias.py)

**Evidence**

- [recovery_summary.csv](../analysis/neuropil_waveform_pilot/outputs/stage2/tables/recovery_summary.csv)

**Figures**

- [Archetype posterior recovery](../analysis/neuropil_waveform_pilot/figures/fig3_archetype_posteriors_and_specificity.png)

</details>

<details>
<summary>077. Relaxation and extracellular modeling were material sources of bias</summary>

The tested T₂ perturbation shifted deep-WM κ by +0.011 to +0.018 µm/ms. Explicit-geometry comparisons found effective ECS could bias packing by about 0.05–0.10. The relaxation perturbation approximates mismatch.

**How it was tested**

The T₂ test perturbed the relative signal weights of soma, neurites and extracellular water before fitting with the reference model. A separate check fit matched signals from explicit 3D packed geometries and their effective extracellular counterparts, then compared parameter shifts.

Method references — [PILOT_DECISION_REPORT.md](../analysis/neuropil_waveform_pilot/PILOT_DECISION_REPORT.md)

**Evidence**

- [t2_bias.csv](../analysis/neuropil_waveform_pilot/outputs/stage2/tables/t2_bias.csv)
- [explicit3d_bias.csv](../analysis/neuropil_waveform_pilot/outputs/stage2/tables/explicit3d_bias.csv)

**Figures**

- [Relaxation and ECS sensitivity](../analysis/neuropil_waveform_pilot/figures/fig4_t2_and_explicit3d_sensitivity.png)

</details>

<details>
<summary>078. Real CDMD neuropil fits report model-dependent residence and rate summaries</summary>

Saved real-data fits and posterior summaries compare neuropil and legacy models. The converted residence times depend on fixed radii and rate definitions.

**How it was tested**

The analysis fit nine direction-averaged, part-real CDMD shells voxel by voxel with the five-parameter neuropil bank and marginalized the baseline amplitude. It derived compartment-specific residence times from permeability and geometry for each candidate, then summarized the weighted time distributions.

Method references — [fit_cdmd.py](../analysis/neuropil_waveform_pilot/realdata/fit_cdmd.py) · [fit_residence.py](../analysis/neuropil_waveform_pilot/realdata/fit_residence.py)

**Evidence**

- [cdmd_model_comparison.json](../analysis/neuropil_waveform_pilot/outputs/realdata/cdmd_model_comparison.json)
- [cdmd_tau_ex_summary.json](../analysis/neuropil_waveform_pilot/outputs/realdata/cdmd_tau_ex_summary.json)
- [cdmd_residence_summary.json](../analysis/neuropil_waveform_pilot/outputs/realdata/cdmd_residence_summary.json)

**Figures**

- [Posterior parameter overview](../analysis/neuropil_waveform_pilot/figures/realdata/pdf_overview.png)
- [Residence-time overview](../analysis/neuropil_waveform_pilot/figures/realdata/pdf_residence_overview.png)
- [Permeability distributions](../analysis/neuropil_waveform_pilot/figures/realdata/pdf_kappa_m.png)
- [Exchange-time maps](../analysis/neuropil_waveform_pilot/figures/realdata/cohort_axial_tau_ex.png)
- [Intracellular residence maps](../analysis/neuropil_waveform_pilot/figures/realdata/cohort_axial_tau_i.png)
- [Neurite residence maps](../analysis/neuropil_waveform_pilot/figures/realdata/cohort_axial_tau_n.png)
- [Soma residence maps](../analysis/neuropil_waveform_pilot/figures/realdata/cohort_axial_tau_s.png)
- [CDMD model residual comparison](../analysis/neuropil_waveform_pilot/figures/realdata/model_comparison_chi2.png)
- [Cohort permeability maps](../analysis/neuropil_waveform_pilot/figures/realdata/cohort_axial_kappa_m.png)
- [Cohort soma-fraction maps](../analysis/neuropil_waveform_pilot/figures/realdata/cohort_axial_phi_soma.png)
- [Cohort soma-radius maps](../analysis/neuropil_waveform_pilot/figures/realdata/cohort_axial_R_s.png)
- [Cohort intracellular diffusivity maps](../analysis/neuropil_waveform_pilot/figures/realdata/cohort_axial_D_i.png)
- [Cohort intracellular fraction maps](../analysis/neuropil_waveform_pilot/figures/realdata/cohort_axial_v_i.png)

</details>

<details>
<summary>079. The paired 18-shell bank predicts both timing windows from common candidates</summary>

The paired bank stores 524,288 parameter candidates evaluated at nine CDMD and nine C2 shells. The CDMD half exactly reproduces the leading rows of its source bank. Five-fold validation of the C2 surrogate gave median absolute signal error 0.0589 times the working discrepancy scale.

**How it was tested**

Two waveform-specific surrogates were evaluated on the same scrambled Sobol parameter draws, producing paired nine-shell CDMD and C2 signals for each candidate. The C2 surrogate was assessed with five-fold validation against simulations, and the CDMD columns were compared directly to the source bank.

Method references — [build_paired_bank_18.py](../analysis/neuropil_waveform_pilot/realdata/build_paired_bank_18.py) · [c2 and joint18 report](../analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/REPORT.md)

**Evidence**

- [bank_paired_18_check.json](../analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/bank_paired_18_check.json)
- [surrogate_c2_validation.json](../analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/surrogate_c2_validation.json)
- [Paired prediction bank](../analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/bank_paired_18_2p19.npz)

</details>

<details>
<summary>080. Harmonized neuropil fits yielded similar average cortical κ across datasets</summary>

In the free-baseline fits the reported cortical permeability summary is 0.0330 µm/ms for C2 sub-01 and 0.0375 µm/ms for the three-subject CDMD aggregate. In C2 cortex with fixed S₀, neuropil improved raw residual loss in 63.1% of voxels and met the study’s +4 AIC penalty in 3.4%.

**How it was tested**

The study used harmonized anatomical masks and nine-shell signals to fit the neuropil and Voronoi banks, with the baseline either fixed or free. It compared regional permeability summaries across datasets and counted voxelwise residual improvements before and after the penalty for the neuropil model’s two additional parameters.

Method references — [c2 and joint18 report](../analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/REPORT.md) · [fit_c2_harmonized.py](../analysis/neuropil_waveform_pilot/realdata/fit_c2_harmonized.py)

**Evidence**

- [c2_harmonized_voxelwise_params.csv](../analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/c2_harmonized_voxelwise_params.csv)
- [c2_harmonized_vs_p11_madi.csv](../analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/c2_harmonized_vs_p11_madi.csv)
- [Harmonized comparison report](../analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/REPORT.md)

**Figures**

- [CDMD permeability distributions for context](../analysis/neuropil_waveform_pilot/figures/realdata/pdf_kappa_m.png)

</details>

<details>
<summary>081. SMEX remains a strong competitor in 18-shell human fits</summary>

SMEX had lower median absolute joint-fit loss than neuropil across the four amplitude treatments in the seven signal-selected pairs. For transfer, the original report mixed posterior-averaged neuropil predictions with competitor point estimates. The later audit puts Voronoi and neuropil on common terms. Only 93 of the 379 selected CDMD voxels were cortical.

**How it was tested**

The 18-shell comparison fit two nine-shell signals jointly with shared tissue parameters, under four baseline treatments. It compared the absolute joint loss across Voronoi, Voronoi plus stick, SMEX and neuropil. Directional transfer was scored separately, with the prediction conventions documented for each model.

Method references — [c2 and joint18 report](../analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/REPORT.md) · [run_joint18_transfer.py](../analysis/neuropil_waveform_pilot/realdata/run_joint18_transfer.py)

**Evidence**

- [joint18_transfer_4way_race.csv](../analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/joint18_transfer_4way_race.csv)
- [MADI_independent_review_2026-12-06.md](../docs/MADI_independent_review_2026-12-06.md)

**Figures**

- [Transfer comparison in panel C](../analysis/independent_review_2026_12_06/evidence.png)

</details>

<details>
<summary>082. Copying measured shells leads the median transfer score on the selected human sample</summary>

With fixed amplitude, median forward and reverse absolute transfer scores were 2.60 and 2.60 for copying source measurements at corresponding shells, 4.42 and 4.26 for neuropil posterior-averaged predictions, and 45.97 and 22.29 for Voronoi posterior-averaged predictions. Dropping the two selection shells from scoring preserved the median copy advantage. The separate anatomical analysis behaves differently.

**How it was tested**

For each direction of transfer, the reanalysis copied each measured source shell to the same b-value in the matched target timing block, or predicted it by averaging bank signals using source posterior weights. It scored squared target residuals at the same error scale and repeated the comparison after excluding the two target shells used for sample selection.

Method references — [MADI_independent_review_2026-12-06.md](../docs/MADI_independent_review_2026-12-06.md) · [audit.py](../analysis/independent_review_2026_12_06/audit.py)

**Evidence**

- [transfer.csv](../analysis/independent_review_2026_12_06/transfer.csv)

**Figures**

- [Copy benchmark in panel C](../analysis/independent_review_2026_12_06/evidence.png)

</details>

<details>
<summary>083. The apparent neuropil volume ratio depends on its size prior</summary>

On the same paired bank and likelihood, prior weights uniform in log volume, radius or volume gave median C2/CDMD soma-volume ratios of 1.00, 1.12 and 1.41.

**How it was tested**

The analysis kept signals, candidates and likelihood fixed and changed only the prior weights corresponding to uniform log volume, radius or volume. It recomputed the posterior volume summary in each window and compared its C2/CDMD ratio.

Method references — [MADI_independent_review_2026-12-06.md](../docs/MADI_independent_review_2026-12-06.md) · [audit.py](../analysis/independent_review_2026_12_06/audit.py)

**Evidence**

- [transfer.csv](../analysis/independent_review_2026_12_06/transfer.csv)

**Figures**

- [Size-prior sensitivity in panel D](../analysis/independent_review_2026_12_06/evidence.png)

</details>

<details>
<summary>084. Public datasets cover complementary encodings</summary>

The scout identified human PGSE and tensor-encoding options and separate ex vivo exchange data. The report provides documented access, waveforms and known gaps. These files are an inventory of external evidence and validation candidates.

**How it was tested**

The scout reviewed accessible dataset descriptions, metadata, waveforms and download routes. Its rubric separates diffusion-time PGSE, tensor encoding and independent exchange-sensitive encoding, then scores readiness, cohort compatibility and access friction.

Method references — [DATASET_RANKING_REPORT.md](../analysis/neuropil_waveform_pilot/dataset_scout/DATASET_RANKING_REPORT.md)

**Evidence**

- [candidate_datasets.json](../analysis/neuropil_waveform_pilot/dataset_scout/candidate_datasets.json)
- [DATASET_RANKING_REPORT.md](../analysis/neuropil_waveform_pilot/dataset_scout/DATASET_RANKING_REPORT.md)

</details>

<details>
<summary>085. White matter exposed limitations of the isotropic neuropil comparator</summary>

In cortical comparator pairs neuropil reduced the joint loss relative to Voronoi, but deep-WM transfer favored SMEX in the saved comparison. The apparent high fitted soma share in WM has broad uncertainty and possible contributions from model mismatch and selection.

**How it was tested**

The analysis fit shared models to anatomical deep-white-matter decays across the two timing windows, then evaluated predictions in both directions. It also examined the fitted soma-share distribution in tract-dominated ROIs as a test of the isotropic-neurite assumption.

Method references — [c2 and joint18 report](../analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/REPORT.md) · [phisoma transect validation report](../analysis/phisoma_transect_validation/REPORT.md)

**Evidence**

- [joint18_transfer_4way_race.csv](../analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/joint18_transfer_4way_race.csv)
- [neuropil5d_roi_summary.csv](../analysis/phisoma_transect_validation/tables/neuropil5d_roi_summary.csv)

**Figures**

- [Regional fitted soma fractions for context](../analysis/phisoma_transect_validation/figures/fig1_cytoarchitectonic_transect.png)

</details>

<details>
<summary>086. The simulated waveform bank passed surrogate and derivative comparisons</summary>

The pilot compared held-out emulator errors to Monte Carlo uncertainty and checked analytic derivatives by finite differences. Its reported median cross-validation absolute signal error was about 0.017 times the single-volume noise scale. The held-out p95 was about 0.343 times that scale. These checks evaluate the surrogate within the simulated family.

**How it was tested**

The pilot checked predicted signals on held-out Sobol folds and benchmark cases, and compared the errors with simulation noise. It also compared analytic and finite-difference derivatives at simulated points, since the Fisher calculation depends on signal slopes as well as signal values.

Method references — [PILOT_DECISION_REPORT.md](../analysis/neuropil_waveform_pilot/PILOT_DECISION_REPORT.md) · [01_validate_and_surrogate.py](../analysis/neuropil_waveform_pilot/stage2/01_validate_and_surrogate.py)

**Evidence**

- [surrogate_validation.csv](../analysis/neuropil_waveform_pilot/outputs/stage2/tables/surrogate_validation.csv)
- [01_validation.json](../analysis/neuropil_waveform_pilot/outputs/stage2/01_validation.json)
- [diag_timestep.json](../analysis/neuropil_waveform_pilot/outputs/diag_timestep.json)

**Figures**

- [Signal and derivative validation](../analysis/neuropil_waveform_pilot/figures/figS1_surrogate_noise_jacobian.png)

</details>

## Connected-cell Sol experiment

<details>
<summary>087. The Sol return passed provenance checks</summary>

The returned preflight, pilot and 64 production runs match the frozen code, manifests, version and output checksums. The archive is the source for refitting.

**How it was tested**

The return checker matched the archive and each run to the frozen manifest and code identity. It verified the expected run sets, output hashes, completion status and record structure before the downstream fits.

Method references — [connected cell validation report](../analysis/connected_cell_validation/REPORT.md) · [check_returns.py](../analysis/connected_cell_validation/stage2/check_returns.py)

**Evidence**

- [ccv_return.tar.gz](../analysis/connected_cell_validation/sol_returns/ccv_return.tar.gz)
- [check_returns.json](../analysis/connected_cell_validation/stage2/out/check_returns.json)

</details>

<details>
<summary>088. The signal timestep gate failed</summary>

Changing the time step from 1 to 0.25 µs shifted signals by up to 0.0044 and 0.0072 in the thick and thin cases, above the 0.0022 gate. Fitted volumes changed by less than 1% in those two cases. Junction endpoints are exploratory under the preregistration. The most extreme shapes lack direct fine-step checks.

**How it was tested**

The two convergence phantoms were rerun at 1, 0.5 and 0.25 µs. The preregistered signal check compared the maximum shell difference between 1 and 0.25 µs with one fifth of the working signal tolerance. The downstream comparison of fitted volumes checks sensitivity even though the signal criterion failed.

Method references — [connected cell validation design](../analysis/connected_cell_validation/DESIGN.md) · [connected cell validation report](../analysis/connected_cell_validation/REPORT.md)

**Evidence**

- [gates_production.json](../analysis/connected_cell_validation/stage2/out/gates_production.json)
- [fig6_g9.png](../analysis/connected_cell_validation/stage2/out/fig6_g9.png)
- [AMENDMENTS.md](../analysis/connected_cell_validation/docs/AMENDMENTS.md)

**Figures**

- [Signal difference by time step](../analysis/connected_cell_validation/stage2/out/fig6_g9.png)

</details>

<details>
<summary>089. Compact sphere recovery also failed its precondition</summary>

Small spheres were undersized and several larger spheres had poor residuals. This constrains causal attribution to topology because extracellular construction and compact geometry also differ from the bank.

**How it was tested**

The positive controls simulated compact spheres with known volume. Their signals were fit with the same closed-cell bank and error treatment as the connected shapes, then assessed against the preset volume agreement and fit-loss criteria. This tests recovery under a simpler known shape.

Method references — [connected cell validation design](../analysis/connected_cell_validation/DESIGN.md) · [connected cell validation report](../analysis/connected_cell_validation/REPORT.md)

**Evidence**

- [cells_primary_D3_CDMD.csv](../analysis/connected_cell_validation/stage2/out/tables/cells_primary_D3_CDMD.csv)
- [cells_coprimary_D3_C2.csv](../analysis/connected_cell_validation/stage2/out/tables/cells_coprimary_D3_C2.csv)

**Figures**

- [Compact controls and size estimates](../analysis/connected_cell_validation/stage2/out/fig1_cytometry.png)
- [Volume and exchange profiles](../analysis/connected_cell_validation/stage2/out/fig5_profiles.png)

</details>

<details>
<summary>090. Longer processes increased true volume and reduced fitted volume</summary>

With a 6 µm-radius soma and six processes, true volume rose from 1.11 to 3.93 pL as processes lengthened. Fitted volume fell from 0.70 to 0.43 pL under CDMD timing and from 0.71 to 0.30 pL under C2 timing. At fixed 80% packing, fitted density increased while true density declined. The failed signal convergence gate makes these junction results exploratory.

**How it was tested**

The simulations lengthened six processes attached to a fixed-radius soma. Geometry gives the true total volume, and keeping the simulated intracellular fraction constant determines the true density. The fits were free to vary density, volume and rate within each protocol’s bank.

Method references — [connected cell validation design](../analysis/connected_cell_validation/DESIGN.md) · [connected cell validation report](../analysis/connected_cell_validation/REPORT.md)

**Evidence**

- [cells_primary_D3_CDMD.csv](../analysis/connected_cell_validation/stage2/out/tables/cells_primary_D3_CDMD.csv)
- [cells_coprimary_D3_C2.csv](../analysis/connected_cell_validation/stage2/out/tables/cells_coprimary_D3_C2.csv)
- [rescore.csv](../analysis/independent_review_2026_12_06/connected_results/rescore.csv)

**Figures**

- [Truth and fits versus process length](../analysis/independent_review_2026_12_06/connected_results/length_series.png)
- [Volume and geometry comparisons](../analysis/connected_cell_validation/stage2/out/fig1_cytometry.png)

</details>

<details>
<summary>091. The 40 µm cell fit closely at about one-third of true volume</summary>

The 1.67 pL cell gave fitted volumes of 0.56 and 0.50 pL under CDMD and C2 timing. Restricting the bank to volumes within a factor of 1.25 of truth raised minimum scaled loss from 1.23 to 300.56 and from 1.13 to 243.07. This comparison uses the likelihood score across candidates before applying prior weights.

**How it was tested**

For the 40 µm-process case, the reanalysis enumerated all admissible bank entries and scored their shell residuals. It compared the unrestricted minimum with the minimum among candidates whose volume lay between true volume divided by 1.25 and true volume multiplied by 1.25.

Method references — [rescore.py](../analysis/independent_review_2026_12_06/connected_results/rescore.py)

**Evidence**

- [rescore.csv](../analysis/independent_review_2026_12_06/connected_results/rescore.csv)
- [fig5_profiles.png](../analysis/connected_cell_validation/stage2/out/fig5_profiles.png)

**Figures**

- [40 µm example alongside known size](../analysis/connected_cell_validation/stage2/out/fig1_cytometry.png)
- [Volume and rate profiles](../analysis/connected_cell_validation/stage2/out/fig5_profiles.png)

</details>

<details>
<summary>092. Capping the junctions changed the signal with modest fitted volume change</summary>

Opening the thick and thin capped twins changed fitted volume by roughly 3–6%. The thick twin’s median apparent efflux rose by 3 s⁻¹ under CDMD timing and 4 s⁻¹ under C2 timing. An exploratory mixture of isolated sphere and process signals also approximated the connected-cell fitted volumes.

**How it was tested**

The simulations compared a soma with open process junctions to matched capped compartments, with the same total component volumes. The test compared signal changes, fitted log-volume ratios and apparent rates. The exploratory mixture check combined separately simulated sphere and process signals with their volume weights.

Method references — [connected cell validation design](../analysis/connected_cell_validation/DESIGN.md) · [connected cell validation report](../analysis/connected_cell_validation/REPORT.md)

**Evidence**

- [endpoints.json](../analysis/connected_cell_validation/stage2/out/endpoints.json)
- [junction_transfer.csv](../analysis/connected_cell_validation/stage2/out/tables/junction_transfer.csv)

**Figures**

- [Connected and capped controls](../analysis/connected_cell_validation/stage2/out/fig1_cytometry.png)
- [Apparent efflux by geometry](../analysis/connected_cell_validation/stage2/out/fig3_exchange.png)

</details>

<details>
<summary>093. Impermeable cells and capsules can receive positive fitted efflux</summary>

Connected cells returned median apparent kᵢₒ 3–19 s⁻¹ despite zero membrane crossings. A standalone impermeable capsule also gave positive rates. At C2 timing the noise rule triggered 57.5% of trials for the shortest connected cell and 56.5% for the smallest sphere, qualifying the report’s aggregate specificity language.

**How it was tested**

The connected and capsule simulations had impermeable outer membranes. The test compared unrestricted fits with fits forced to zero efflux, and used preset loss and posterior-interval criteria for apparent exchange. Noisy repeats measured how often those criteria were triggered, including in compact controls.

Method references — [connected cell validation design](../analysis/connected_cell_validation/DESIGN.md) · [connected cell validation report](../analysis/connected_cell_validation/REPORT.md)

**Evidence**

- [cells_coprimary_D3_C2.csv](../analysis/connected_cell_validation/stage2/out/tables/cells_coprimary_D3_C2.csv)
- [rescore.csv](../analysis/independent_review_2026_12_06/connected_results/rescore.csv)

**Figures**

- [Impermeable and permeable comparisons](../analysis/connected_cell_validation/stage2/out/fig3_exchange.png)
- [Apparent efflux across the length series](../analysis/independent_review_2026_12_06/connected_results/length_series.png)

</details>

<details>
<summary>094. The permeable lattice control detected true flux</summary>

Accepted crossings recovered rates near 10, 30 and 60 s⁻¹ with matched inflow and outflow. The measured flux-to-Eq. 5 label ratio was near 1.382 in this sphere lattice at the tested step. Treat this factor as geometry- and implementation-specific.

**How it was tested**

In the explicit extracellular-space lattice, simulated walkers could cross permeable sphere boundaries. The test counted accepted outward and inward crossings and estimated physical outflux by dividing outward crossings by time spent inside. It compared that estimate with the geometry’s nominal library rate label.

Method references — [connected cell validation design](../analysis/connected_cell_validation/DESIGN.md) · [connected cell validation report](../analysis/connected_cell_validation/REPORT.md)

**Evidence**

- [lattice.csv](../analysis/connected_cell_validation/stage2/out/tables/lattice.csv)

**Figures**

- [Measured lattice flux and fitted rate](../analysis/connected_cell_validation/stage2/out/fig3_exchange.png)

</details>

<details>
<summary>095. A local starting region strongly limits sensitivity to distant modifications</summary>

Coupled walks agreed until encountering the modified region. Measured signal differences lay below twice the 95% upper confidence bound on the encounter probability. For the tested configurations, the distance at which the signal difference plus two standard errors fell below the specified threshold was bracketed between 15 and 30 µm. The walks started within a defined local region.

**How it was tested**

Paired random walks started in the same local region and used identical random increments until they encountered a region that differed between geometries. The study estimated that encounter probability and compared measured signal differences with the bound implied by the fraction of paths that could differ.

Method references — [connected cell validation design](../analysis/connected_cell_validation/DESIGN.md) · [connected cell validation report](../analysis/connected_cell_validation/REPORT.md)

**Evidence**

- [locality.csv](../analysis/connected_cell_validation/stage2/out/tables/locality.csv)
- [fig2_locality.png](../analysis/connected_cell_validation/stage2/out/fig2_locality.png)

**Figures**

- [Conditional encounter and signal bounds](../analysis/connected_cell_validation/stage2/out/fig2_locality.png)

</details>

<details>
<summary>096. Timing agreement decreases in the most process-dominated shapes</summary>

At the specified log-volume equivalence margin, the longest-process and small-soma examples disagreed across timings. The crossed control attributed more of the shift to the separation pair than pulse width in the tested bank. Some combinations require research gradients.

**How it was tested**

The study fit each shape separately at the CDMD and C2 timings and compared the log ratio of fitted volumes with a preset equivalence margin. Crossed timing combinations changed pulse width and diffusion separation independently to examine their contributions.

Method references — [connected cell validation design](../analysis/connected_cell_validation/DESIGN.md) · [connected cell validation report](../analysis/connected_cell_validation/REPORT.md)

**Evidence**

- [endpoints.json](../analysis/connected_cell_validation/stage2/out/endpoints.json)
- [hardware.csv](../analysis/connected_cell_validation/stage2/out/tables/hardware.csv)
- [fig4_timing.png](../analysis/connected_cell_validation/stage2/out/fig4_timing.png)

**Figures**

- [Timing comparison](../analysis/connected_cell_validation/stage2/out/fig4_timing.png)

</details>

<details>
<summary>097. Simple models can outperform MADI on held-out process-dominated signals</summary>

Frozen Voronoi predictions beat copy-at-matched-b for the short and intermediate thick-process examples. The small-soma phantom instead favored copying or a stick-plus-ball fit. The tested neuropil surrogate transferred best overall. The prediction table carries the direct held-out tests.

**How it was tested**

One protocol’s signals were used to fit model parameters and the other protocol’s signals were withheld for prediction scoring. The comparison applies the same target residual measure to Voronoi predictions, stick-plus-ball, the neuropil surrogate and copying observations at matched b.

Method references — [connected cell validation report](../analysis/connected_cell_validation/REPORT.md)

**Evidence**

- [prediction_errors.csv](../analysis/connected_cell_validation/stage2/out/tables/prediction_errors.csv)

</details>

<details>
<summary>098. The direction, diffusivity and fit sensitivity analyses preserve the broad volume trend</summary>

The connected-cell volume discrepancy persisted under the tested changes in baseline amplitude, prior, packing, extracellular diffusivity, cell density and directional averaging. Across these checks, the largest change in log volume error was about 0.16, for the tested extracellular diffusivity setting of 1 µm²/ms.

**How it was tested**

The study reran fits under variations in directional averaging, intrinsic or extracellular diffusivity, simulated packing or density, prior and treatment of baseline amplitude. It compared each resulting log-volume error with the primary run to see which changes could account for the volume discrepancy.

Method references — [connected cell validation design](../analysis/connected_cell_validation/DESIGN.md) · [connected cell validation report](../analysis/connected_cell_validation/REPORT.md)

**Evidence**

- [sensitivity.csv](../analysis/connected_cell_validation/stage2/out/tables/sensitivity.csv)
- [descriptor_correlations.json](../analysis/connected_cell_validation/stage2/out/descriptor_correlations.json)

**Figures**

- [Primary volume trend for comparison](../analysis/connected_cell_validation/stage2/out/fig1_cytometry.png)

</details>

## Glioma, edema and rodent FSE

<details>
<summary>099. Very large fitted glioma volumes coincided with fast diffusion and poor fit</summary>

In sub-125 the large-volume branch had higher low-b ADC and much larger residual-to-noise ratios. A geometric control did not support the initial ridge explanation. This is a single-subject model-mismatch finding.

**How it was tested**

The sub-125 audit stratified voxels by fitted volume and compared low-b ADC and residual error relative to a noise estimate. It also examined candidate boundaries and tested whether the local Fisher direction alone could reproduce the large-volume branch.

Method references — [fisher_phase4.md](../docs/fisher_phases/fisher_phase4.md)

**Evidence**

- [table4_2_condition_arms_cutoff_sweep.csv](../docs/provenance/figures/fisher_phase4/table4_2_condition_arms_cutoff_sweep.csv)
- [baseline_bayes.json](../data/outputs/fisher_phase4_sub-125/baseline_bayes/baseline_bayes.json)
- [fisher_phase4.md](../docs/fisher_phases/fisher_phase4.md)

**Figures**

- [Low-b ADC versus fitted size](../docs/provenance/figures/fisher_phase4/fig4_1_adc_vs_volume.png)
- [Residuals versus fitted size](../docs/provenance/figures/fisher_phase4/fig4_3_residual_discriminator.png)
- [Geometric ridge test](../docs/provenance/figures/fisher_phase4/fig4_4_ridge.png)

</details>

<details>
<summary>100. Baseline and trust-floor choices affect the glioma tail</summary>

Free baseline reduced the proportion of fitted voxels above 20 pL and extended the tail above 50 pL. The trust-floor variants reduced the extremes. Almost all of the problematic nodes lacked the interior stencil used by the Fisher analysis. The record flags a posterior-product packing calculation and an incorrectly labeled legacy case.

**How it was tested**

The audit reran sub-125 with fixed or fitted baseline and with two signal-floor rules. The column rule removes an entire shell when any candidate falls below the floor. The candidate rule removes candidates that fall below it in any shell. The audit tabulated the volume tails and checked whether fitted entries had the neighbor nodes needed for an interior Fisher stencil.

Method references — [fisher_phase4.md](../docs/fisher_phases/fisher_phase4.md) · [fitting_methods.md](../docs/fitting_methods.md)

**Evidence**

- [fit_s0_bayes.json](../data/outputs/fisher_phase4_sub-125/fit_s0_bayes/fit_s0_bayes.json)
- [trust_floor_candidate_bayes.json](../data/outputs/fisher_phase4_sub-125/trust_floor_candidate_bayes/trust_floor_candidate_bayes.json)
- [fisher_phase4.md](../docs/fisher_phases/fisher_phase4.md)

**Figures**

- [Baseline and trust-floor arms](../docs/provenance/figures/fisher_phase4/fig4_2_condition_arms.png)
- [Reporting at weakly identified nodes](../docs/provenance/figures/fisher_phase4/fig4_5_replacement.png)

</details>

<details>
<summary>101. Edema refit used per-subject error scales and the refined bank</summary>

The refined-library refit covered 10 subjects and 1,052,700 fitted voxels. Its verification record reports 100 maps, 259 CPU check voxels, 357 excluded zero-baseline voxels and subject-specific error scales from 0.00396 to 0.01101. The linked figure shows the regional likelihood profiles.

**How it was tested**

The refit used each subject’s retained shells and a refined timing-specific bank. It reused the subject-specific magnitude noise estimate and scaled it by the corrected median b₀ signal and shell direction count. Nonpositive corrected baselines were excluded. Regional profiles were computed from the saved median shell decays.

Method references — [run_edema_refit.py](../analysis/outputs/edema_refit_rhoV2x/run_edema_refit.py)

**Evidence**

- [cohort_verification.json](../analysis/outputs/edema_refit_rhoV2x/cohort_verification.json)
- [roi_profile_inputs.json](../analysis/outputs/edema_refit_rhoV2x/roi_profile_inputs.json)
- [edema_fit_profiles_library-rhoV2x.pdf](../analysis/outputs/edema_refit_rhoV2x/figures/edema_fit_profiles_library-rhoV2x.pdf)
- [edema_cohort_manifest.tsv](../data/manifests/edema_cohort_manifest.tsv)

**Figures**

- [Edema likelihood profiles](../analysis/outputs/edema_refit_rhoV2x/figures/edema_fit_profiles_library-rhoV2x.pdf)

</details>

<details>
<summary>102. Per-volume echo-phase correction removed much of an FSE split</summary>

In the single-slice FSE Test E, the RMS log dorsal–ventral ratio over b=1000–2500 fell from 0.525 to 0.097 after per-volume echo-phase correction. The all-shell apparent efflux split changed from +46 to −6.9 s⁻¹. Residual separation persisted at high b. The attempted geometric registration left the artifact largely unchanged.

**How it was tested**

The analysis compared the original reconstruction using pooled echo phase with one estimating echo phase per acquired volume. It checked dorsal-to-ventral signal ratios by gradient direction and b-value, repeated the same MADI arm fits and compared the effect with a separate registration attempt.

Method references — [fse v184 testE readme](../analysis/fse_v184_testE/README.md)

**Evidence**

- [README.md](../analysis/fse_v184_testE/README.md)
- [uncertainty_ambiguity_summary.json](../data/outputs/FSE-DWI_11-03-2026_v184_testE_pvecho/fits/uncertainty_ambiguity_summary.json)
- [NOT_USED.md](../data/outputs/FSE-DWI_11-03-2026_v184_testE/eddy_corrected/NOT_USED.md)

**Figures**

- [Phase-encode profiles before and after](../data/outputs/FSE-DWI_11-03-2026_v184_testE_pvecho/figures/compare/pe_profiles.png)
- [Directional ratios before and after](../data/outputs/FSE-DWI_11-03-2026_v184_testE_pvecho/figures/compare/ratio_per_direction_before_after.png)
- [Fit maps before and after](../data/outputs/FSE-DWI_11-03-2026_v184_testE_pvecho/figures/compare/maps_compare_means.png)
- [Unsuccessful registration QC](../data/outputs/FSE-DWI_11-03-2026_v184_testE/eddy_corrected/qc/edges_overlay.png)

</details>

<details>
<summary>103. Single-time and pooled FSE fits used adaptive discrepancy estimates</summary>

Each D15, D40 or pooled arm used a MAP fit to set its working discrepancy scale, then produced posterior means, relative widths and ambiguity maps at that scale. The reconstructions share the echo-phase and directional artifact limitations described in entry 102.

**How it was tested**

Each short-time, long-time or pooled arm first used the minimum-residual bank match. The pipeline estimated a residual scale from the median tissue loss adjusted for the number of fitted shells and parameters. It used this scale when it exceeded 1.5 times the shell noise estimate, then ran that arm’s Bayesian fit.

Method references — [fse v184 testE readme](../analysis/fse_v184_testE/README.md)

**Evidence**

- [D15_sigma.json](../data/outputs/FSE-DWI_11-03-2026_v184_testE_pvecho/fits/D15_sigma.json)
- [D40_sigma.json](../data/outputs/FSE-DWI_11-03-2026_v184_testE_pvecho/fits/D40_sigma.json)
- [all_sigma.json](../data/outputs/FSE-DWI_11-03-2026_v184_testE_pvecho/fits/all_sigma.json)

**Figures**

- [Refit means by arm](../data/outputs/FSE-DWI_11-03-2026_v184_testE_pvecho/fits/figures_qc/maps_means.png)
- [Refit uncertainty maps](../data/outputs/FSE-DWI_11-03-2026_v184_testE_pvecho/fits/figures_qc/maps_uncertainty.png)
- [Refit ambiguity maps](../data/outputs/FSE-DWI_11-03-2026_v184_testE_pvecho/fits/figures_qc/maps_ambiguity.png)
- [Point and posterior fit maps](../data/outputs/FSE-DWI_11-03-2026_v184_testE_pvecho/fits/figures_qc/maps_map_vs_bayes.png)
- [Long-to-short signal ratios](../data/outputs/FSE-DWI_11-03-2026_v184_testE_pvecho/figures/fig_delta_ratio.png)
- [Refit relative posterior widths](../data/outputs/FSE-DWI_11-03-2026_v184_testE_pvecho/fits/figures_qc/maps_relsd.png)

</details>

<details>
<summary>104. Older glioma and psilocybin output sets are retained</summary>

The historical paths contain maps and fit metadata. Their presence documents earlier applications. In this inventory, these records support fit provenance only.

**How it was tested**

The saved fit JSON files identify the estimator, library, input and output settings for these earlier applications. Those records are the appropriate source for reconstructing the individual fit setup.

Method references — [bayes_s-auto.json](../data/outputs/madi_output_glioma_v4.0/bayes_s-auto/bayes_s-auto.json) · [bayes_s-auto.json](../data/outputs/madi_output_psilocybin_v2.0/bayes_s-auto/bayes_s-auto.json)

**Evidence**

- [bayes_s-auto.json](../data/outputs/madi_output_glioma_v4.0/bayes_s-auto/bayes_s-auto.json)
- [bayes_s-auto.json](../data/outputs/madi_output_psilocybin_v2.0/bayes_s-auto/bayes_s-auto.json)

**Figures**

- [Legacy sub-187 volume map](../data/outputs/madi_output_glioma_v4.0/bayes_s-auto_187/V_mean.png)
- [Legacy sub-187 efflux map](../data/outputs/madi_output_glioma_v4.0/bayes_s-auto_187/kio_mean.png)
- [Legacy sub-187 density map](../data/outputs/madi_output_glioma_v4.0/bayes_s-auto_187/rho_mean.png)

</details>

## Technical records and evidence boundaries

<details>
<summary>105. Historical runs remain available through the executed ledger</summary>

The project ledger relates notebook and script runs to protocol settings, signal and variance columns and the historical cache tree. Earlier numerical outputs are useful for provenance when their conventions match the question.

**How it was tested**

The run ledger inventories older scripts and results with the saved protocol and Fisher settings. The companion notebook setup notes explain how to load the cache and reproduce the plotting inputs.

Method references — [project_state_report.md](../docs/provenance/bookkeeping_2026-09-26/project_state_report.md) · [setup_and_run.md](../analysis/exploratory_notebooks/setup_and_run.md)

**Evidence**

- [fim_run_ledger.csv](../docs/provenance/bookkeeping_2026-09-26/fim_run_ledger.csv)
- [file_inventory.csv](../docs/provenance/bookkeeping_2026-09-26/file_inventory.csv)
- [setup_and_run.md](../analysis/exploratory_notebooks/setup_and_run.md)

</details>

<details>
<summary>106. The model-fit software supports distinct estimators</summary>

Least-squares entry selection, physical-prior posterior moments and AMICO elastic-net mixtures answer different fitting questions. The support, trust floor, amplitude procedure and moment definitions affect how maps can be compared.

**How it was tested**

The bank matcher minimizes residual loss over individual candidates. The Bayesian method uses that fit likelihood plus a grid-weighted physical prior to summarize parameter distributions. The AMICO route estimates a nonnegative mixture of bank signals with elastic-net regularization.

Method references — [fitting_methods.md](../docs/fitting_methods.md)

**Evidence**

- [fitting_methods.md](../docs/fitting_methods.md)
- [fitters.py](../madi/fitters.py)
- [fitters_gpu.py](../madi/fitters_gpu.py)
- [biomarkers.py](../madi/biomarkers.py)

**Figures**

- [Historical fixed- and free-amplitude comparison](../data/outputs/_archive_pre_v5/controlled_s0_comparison_universal/01_synthetic_parameter_error_matched_neff.png)

</details>

<details>
<summary>107. The project has archived extraction and verification records</summary>

The priority audit verification logs and geometry provenance identify completed, partial and historical checks. The high-level manifest maps file movements and current report locations.

**How it was tested**

The verification records compare independently recomputed results with saved artifacts and record completed and partial checks. The reorganization manifest documents file moves so references can be traced back to the original analysis.

Method references — [verification readme](../analysis/priority1_audits/verification/README.md) · [reorg_2026-12_manifest.md](../docs/provenance/reorg_2026-12_manifest.md)

**Evidence**

- [README.md](../analysis/priority1_audits/verification/README.md)
- [README_partial.md](../analysis/priority1_audits/verification/README_partial.md)
- [reorg_2026-12_manifest.md](../docs/provenance/reorg_2026-12_manifest.md)
- [INDEX.md](../docs/INDEX.md)
- [Machine-readable reproduction checks](../analysis/priority1_audits/verification/repro_results.json)

</details>

<details>
<summary>108. Interactive tools and exploratory notebooks visualize existing information</summary>

The manifold explorer and stored plotting notebooks visualize bank decays, uncertainty and Fisher directions. The linked decay figures are examples from the plotting workflow.

**How it was tested**

The explorer loads bank signals and lets the reader compare decays and parameter directions interactively. The notebooks calculate noise-scaled differences and Fisher summaries for selected shells. Their technical notes identify the inputs and how to run the views.

Method references — [manifold explorer readme](../tools/manifold_explorer/README.md) · [setup_and_run.md](../analysis/exploratory_notebooks/setup_and_run.md)

**Evidence**

- [README.md](../tools/manifold_explorer/README.md)
- [protocol_statistics.xlsx](../analysis/fisher_and_manifold_plots/protocol_statistics.xlsx)
- [prod_inter_fisher_analysis.ipynb](../analysis/exploratory_notebooks/prod_inter_fisher_analysis.ipynb)

**Figures**

- [Library decay degeneracy visualization](../docs/figures/signal_decay_identifiability/madi_identifiability_degeneracy.png)
- [Reference decay curves](../docs/figures/signal_decay_identifiability/madi_signal_decay_reference.png)

</details>

<details>
<summary>109. The November and December syntheses record evolving interpretations</summary>

The November and December syntheses trace evolving interpretations of whole-cell integration, apparent exchange, and human cross-window transfer. The independent and connected-cell figures show later reanalysis and simulation results.

**How it was tested**

The syntheses compare hypotheses against prior experiments, published findings and independent checks on stored outputs. The later connected-cell study generated new simulated data and fit it to established banks to test specific interpretations of whole-cell volume and efflux.

Method references — [MADI_reconciled_assessment_2026-12-06.md](../docs/MADI_reconciled_assessment_2026-12-06.md) · [connected cell validation design](../analysis/connected_cell_validation/DESIGN.md)

**Evidence**

- [HUMAN_READABLE_SYNTHESIS.md](../docs/council_review_2026-11/HUMAN_READABLE_SYNTHESIS.md)
- [MADI_reconciled_assessment_2026-12-06.md](../docs/MADI_reconciled_assessment_2026-12-06.md)
- [MADI_independent_review_2026-12-06.md](../docs/MADI_independent_review_2026-12-06.md)
- [REPORT.md](../analysis/connected_cell_validation/REPORT.md)

**Figures**

- [Independent review composite](../analysis/independent_review_2026_12_06/evidence.png)
- [Later connected-cell series](../analysis/independent_review_2026_12_06/connected_results/length_series.png)

</details>

<details>
<summary>110. GPU and memory preflight verified inputs and exposed an NPZ constraint</summary>

The required 21 CDMD session directories and the C2 fit inputs were present. The universal NPZ needs selective extraction for true memory mapping. File availability alone did not verify scan or fitting completeness.

**How it was tested**

Preflight inventoried the required CDMD and C2 inputs, probed the runtime and checked the archive sizes. It noted that NumPy cannot memory-map individual NPZ members directly, so selective extraction to standalone arrays is needed for true memory mapping.

Method references — [preflight readme](../analysis/priority1_audits/preflight/README.md)

**Evidence**

- [inputs.csv](../analysis/priority1_audits/preflight/inputs.csv)
- [metrics.json](../analysis/priority1_audits/preflight/metrics.json)

</details>
