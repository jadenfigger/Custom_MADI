# Cortical exchange rankings and the native-grid mechanism

**The two fits reproducibly disagree on who ranks higher.** A fixed-rate example shows how geometry can generate that pattern. The evidence leaves the source of the human differences open. These figures check [the second briefing](../../pi_briefs/2026-12-17_PI_BRIEFING_2.md) and introduce no change to the research decision record.

## 1 · Repeatability and inversion

![First visits and repeats](Fig1_reproducibility.png)

**Audited human observation, Class 1.** In the MGH Connectome Diffusion Microstructure Dataset (CDMD), each point is a cortical median of voxelwise MADI posterior mean outward-rate labels. The real-valued fits used δ = 8 ms and echo time 77 ms. A1 used Δ = 19 ms at b = 2400, 4750 and 6000 s/mm². A2 used Δ = 49 ms at 2300, 4250 and 6750. Nominal directions were 64/64/64 and 32/64/64. One repeat had 60 at 6000. Timing, b and sampling change together.

A–B show same-day repeats after repositioning. C compares all first visits. D crosses visits in the same seven people. The descriptive margin is 1.96 times the root mean square of seven paired differences per fit, including drift. The margin screen drops 64 of 91 comparisons. All 27 retained comparisons reverse. People are the units of inference. Exact two-sided Kendall τ = −0.6703, p = 0.000451 for the first visits, descriptive in this discovery cohort. Leaving out one person yields **63–68/78** reversals on full masks. The briefing’s 66–71 applies to the 4,096-voxel subset.

## 2 · A fixed-rate counterexample on the native grid

![Singular values, directions and recovered rate curves](Fig2_native_grid.png)

**Exploratory analytical reconstruction.** A–B use centered differences from the central row to its 26 lattice neighbors, least squares through the origin, at nominal V = 0.955 pL, realized packing 0.687 and rate 60 s⁻¹. Columns use scales 0.5 in ln V, 0.10 in packing and 20 s⁻¹ in rate. Each single-time matrix has three nonzero singular values. Its third direction is weak. Effective rank depends on precision and scaling. Full-precision condition numbers are 259 and 4,415, versus 255 and 3,380 from rounded values. The joint value is 20.4.

With packing oriented positive, **packing and rate change relative sign**. Volume and rate have opposite signs at both times. A weak vector alone cannot predict a posterior mean or establish the human cause.

C uses the exact shells and stored quadrature weights, cellular rows with realized packing 0.40–0.99 and Gaussian width 0.010934. All generating rows have rate 60 s⁻¹ and packing 0.68–0.72. Lines connect sampled volumes. K₁₉ peaks locally at 76.915 s⁻¹ near 0.509 pL and falls to 58.695 at 2.869 pL. The sampled crest has no established universal position. K₄₉ dips from 70.590 to 70.223 over the final two shaded points, contradicting strict monotonicity.

D uses six rows at 0.45–3 pL. The independent-error check propagates √2 times stored shell standard errors through the posterior derivative with a fixed library. For independent Gaussian errors, expected ranks follow from pairwise normal probabilities. Independence between arms lets the product of centered expected ranks give expected Spearman correlation with the usual untied denominator. This is a first-order calculation. The previous 50 random trials were not rerun. For the separate split check, ensembles 1–20 generate signals and 21–40 supply the fit library, then the roles swap. Available (δ, Δ) pairs are (5, 15) and (20, 50) ms. The first split reproduces −0.771. Its short curve reaches 57.74 at 2.095 pL and ends at 59.20, so 57.7 is the minimum rather than the endpoint.

## 3 · Regional associations

![Regional apparent volumes and correlations](Fig3_regions.png)

**Descriptive, exploratory synthesis.** A locates the median fitted A1 volume relative to the simulated local crest. B shows Spearman correlations of the fitted quantities across the same 14 people in every row. Positive volume associations coexist with strongly negative rate associations in cortex and caudate. The short-arm rate–volume association weakens near the crest and becomes positive in cerebellar cortex. The cerebellar cross-arm rate correlation remains −0.235. Fitted volume is not an independent anatomical measurement. Hippocampus was outside the audited regional comparison.

## 4 · Perturbation mechanics

![Perturbations and Shapley attribution](Fig4_perturbations.png)

**Audited responses with exploratory grid comparison.** A–B compare per-person changes in the regional median after increasing a single normalized shell by 0.001. Diamonds show median native-grid responses at 60 s⁻¹ and packing 0.60–0.85 over 28 larger and 26 smaller geometries. The bands are retrospective. Human and native shells differ. Exact stored values give six matching signs for cerebral cortex and **five for cerebellar cortex**. Cerebellar A1 high-b changes by +0.00934 s⁻¹ (8/14 positive), against −0.07012 predicted. Only A1 low and middle change sign between regions. Rounding the per-person responses before taking medians accounts for small numerical differences from the briefing.

C averages individual Shapley contributions to the change of the cerebral cortical median. It uses all six orders of substitution among between-band mass, within-band geometry weights and conditional rate, with the primary 0.02 packing bands. The first two terms form geometry. The two bars sum to the mean individual response, whereas A reports medians. Cerebellar controls lack these counterfactual arrays. The local intervention survives the audit. The separate between-person attribution varied from 0 to 79 reversals across settings and was withdrawn.

## 5 · Limits of processing and discrimination

![Variant comparisons and decision limits](Fig5_limits.png)

**A–B, audited Class 1 controls.** V0 is baseline, V1 changes covariance, V2 bounds baseline uncertainty and V3 integrates signal scale. Counts use a common nested subset. Blind verification compared 400 low- versus high-packing simulated region pairs at unchanged rate per variant. V3 gives 118/400 false A1 gaps versus 116/400 in the original draw. All A1 variants exceed 5%.

**Magnitude variants, Class 2.** All nonfinite V4 rate rows coincide with zero magnitude baseline in the saved arrays. The proposed Bessel-underflow cause is unsupported. Six participants have finite ordinary medians in both fits. Ten of their 15 pairs reverse. Counting the other pairs as nonreversals gives a misleading 10/91. V4 remains invalid. V4s uses temporal noise and V4u uses uncorrected magnitude. Neither is an eligible repair.

**C, exploratory.** The local value uses the two unwhitened Jacobian columns from Figure 2. The grid value is a noise-weighted median over 319 available one-step density changes and 60→70 rate changes in the earlier exploratory screen. The two estimands differ. Neither proves the bound in D.

**D, internal non-confirmatory screen and exploratory Calculation N.** At 192 diffusion-weighted images, P uses three mixed-time shells with 64 directions each and SIX uses six with 32. Segments give attainable lower and numerical upper bounds for worst-group correct calls at 16 effective noise averages. Upper labels round outward. At 64 the marker gives the largest upper bound across 37 original designs. The rule may know the evaluation distribution. Refusals miss true steps and false calls must stay within 5% per null. The bound depends on the archived cases and Gaussian noise model. It is neither a measured human accuracy nor a general limit on diffusion MRI.

## Reproduction and source map

Run `python -B plot.py` from this folder with `PYTHONDONTWRITEBYTECODE=1`. Tested on Python 3.11.9, NumPy 2.1.0, SciPy 1.14.1 and Matplotlib 3.9.2. The script resolves inputs relative to itself and writes 400 dpi PNGs, editable-text SVGs and vector PDFs. Local-only simulation and audit arrays are required. No network, walkers, subject images or participant refits are used. Previously executed controls and Calculation N are read from their stored numerical outputs. No decision rules are rerun.

| Panels | Inputs relative to repository root |
|---|---|
| 1, 3 | `analysis/cdmd_cohort/pi_update/sd_region_medians_allrois_rhoV2x.csv` lines 2–467 and `analysis/cdmd_cohort/abstract/table1_retest_medians_rhoV2x.csv` lines 37–467. Audit Stage B verification lines 47–93. |
| 2, 4 | `analysis/reconciliation/phase1_dictionary_screen/results/source_aux_{19,49}.npz` grid, se and kios. `data/libraries/madi_dense_universal_remediated.npz` axes, parameters, weights and ensemble_means_subset. |
| 4, 5 | Under `analysis/2026-12-14_cdmd_estimator_audit_v2/`, config/audit_config.json, raw/A/perturb, raw/B/perturb_cortex, perturb_controls and variants. Stage A verification lines 98–132, Stage B lines 98–165, 273–321, 711 and 778–824. V4 diagnostics lines 1–40. |
| 5 | Under `analysis/reconciliation/audits/`, cdmd_estimator_audit_v2_blind_2026-12/verify_output.txt lines 191–225 and reconciliation_2026-12/verify_N_output.txt lines 1–40. Also `analysis/sandbox/2026-12-16_inversion-directions/out/nearest_orig.json` and analyze_orig.txt line 59. |
