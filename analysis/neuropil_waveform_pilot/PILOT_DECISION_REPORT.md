# Neuropil Waveform Pilot — Decision Report

Exchanging neuropil microstructure with clinical waveform encoding: LTE + STE + FEXI/DDE at 80 mT/m vs PGSE.

The pipeline renders this report from `stage2/report_template.md`. Every number comes from `verified_pilot_metrics.json` or from the CSV tables in `outputs/stage2/tables/`. `stage2/05_verify.py` re-derives them independently.

## 1. Decision

**Overall: CONDITIONAL**

| Criterion | Rule | Clinical80_PGSE (reference) | Clinical80_LTE_STE_FEXI | Clinical80_Optimized | Pass |
|---|---|---|---|---|---|
| C1 precision | max(median relCRLB κ_m, φ_soma) at SNR 50: ≤ 30 % with the reference ≥ 60 % | 104 % | 88 % | 49 % | False |
| C2 specificity | median suppression of spurious κ_m vs PGSE: ≥ 3× clean | 1× | 5.73× | 4.55× | True |
| C2 under T2 mismatch | same ratio, compartment T2s 80/65/100 ms; must also be ≥ 3× | 1× | 3.77× | 3.04× | (included above) |

"GO" requires one protocol to pass C1 and C2 together. "CONDITIONAL" means one criterion passes but no protocol passes both.

**Bottom line.**

- **C1 fails.** Precision falls short of the 30 % target, so no 80 mT/m protocol is ready for voxelwise κ_m mapping.
  - Clinical PGSE does fail as the brief expected: 104 %.
  - The Ds-optimal 80 mT/m design is the best clinical protocol at 49 %, close to the 300 mT/m Connectome protocol (40 %). The balanced LTE/STE/FEXI protocol reaches only 88 %.
  - At SNR 80 (§3), or by pooling about 3 voxels or an ROI, the optimized design reaches ≈ 30 % on κ_m.
- **C2 passes for both candidates, but marginally under T2 mismatch.**
  - Spurious κ_m at zero exchange is ≥ 3× lower than with clinical PGSE for both, clean and with compartment-T2 mismatch.
  - Under T2 mismatch the margin is small: 3.77× for LTE/STE/FEXI and 3.04× for Optimized.
  - Both have zero false exchange detections in all 4 × 250 zero-exchange realisations, with or without T2 mismatch. Clinical PGSE has false detections in deep WM (§5).
- **Status: CONDITIONAL.**
  - Proceed with the optimized 80 mT/m PGSE + STE design as an exchange *detector* and for ROI-level κ_m.
  - Do not treat it as a voxelwise κ_m map at SNR 50 / 180 volumes.
- **Two systematic effects outweigh the noise and must be handled before any in-vivo claim** (§6):
  - Compartment-T2 mismatch biases κ_m in white matter by +0.011 to +0.018. That is k_ne +44 to +71 s⁻¹, i.e. 2–3× the true value.
  - The effective-medium ECS biases v_i by +0.05 to +0.10.

## 2. What was simulated and how it was analysed

**Monte Carlo forward model.**
- Simulator: exchanging-neuropil boundary-hit MC (Stage 1, SPEC.md).
  - Somas: spheres. Neurites: cylinders. ECS: tortuosity-hindered.
  - Membrane permeability κ_m, with k_ne = 4000·κ_m s⁻¹.
- Points: 1088 parameter points, 1024 of them Sobol.
- Encodings: 152 encoding columns.
- Run: QC PASS, 4.7 A100 GPU-hours on Sol.
- Reproducibility: 136 points reproduced bit-identically on a second shard set.
- Monte Carlo noise: median SE 0.017 σ_vol; p95 0.050 σ_vol.
  - σ_vol is the per-volume clinical noise at SNR 50.
- Equilibrium occupancy: binomial |z| max 4.08. 30 of 1088 points exceed the Bonferroni threshold; roughly 54 are expected by chance.
- Drift: max 0.0014 per 100 ms.
- Independent replicates: 64 points, z-score SD 1.04 (ideal 1).

**Surrogate.**
- Representation: noise-whitened PCA, with one ARD-RBF Gaussian process per retained component.
- Rank: 35 components.
  - Rule: number of leading PCs with (lambda - nu_ens)/nu_ens >= 1 (signal variance >= MC noise variance).
  - Noise variance per PC is measured from 16 independent ensembles and checked on 64 seed-independent replicates: replicate/ensemble variance ratio 1.02 over the retained PCs and 0.97 over all PCs.
  - Truncation residual at rank 35: median 0.0058 σ_vol; p95 0.036 σ_vol.

**Out-of-sample accuracy.**

| Test | Median \|ΔS\| | p95 \|ΔS\| | Max \|ΔS\| |
|---|---|---|---|
| 5-fold CV on Sobol points | 0.017 σ_vol | 0.107 σ_vol | 1.24 σ_vol |
| 60 held-out benchmarks (free water excluded) | 0.037 σ_vol | 0.343 σ_vol | — |

The surrogate's error is about the same size as the Monte Carlo noise. It is 1–2 orders of magnitude below the acquisition noise.

**Jacobian.** The 1088 points carry an exact likelihood-ratio (score-function) estimate of ∂S/∂κ, added by the amendment.
- Analytic Jacobian vs finite differences on the surrogate: max relative error 5.6e-05.
- Surrogate ∂S/∂κ vs score estimate (990 points with κ > 0): median |z| 1.54 in score-SE units. The per-point Fisher κ-information ratio, surrogate/score, has median 1.000.
  - The surrogate carries all the κ information the Monte Carlo contains, unbiased.
  - Its residual per-column scatter of ~1.5 SE is the GP smoothing the raw MC noise.
- Wide-stencil common-random-number finite differences (32 points, Δκ = ±0.005, σ_m units): score vs FD median |z| 0.74; surrogate vs FD median |z| 1.16.

**Noise model and protocols.**
- 3T noise: T2 = 75 ms, T1 = 1300 ms, SNR_b0 = 50 at TE 70 ms.
  - Spin echo: sigma = 1/(SNR sqrt(N)) exp((TE-70)/T2).
  - Stimulated echo: sigma = 2/(SNR sqrt(N)) exp((TE-70)/T2) exp(t_m/T1), TE = filter + readout transverse time.
- Each protocol has 180 volumes, with equal time per protocol.
  - (a) Connectome_PGSE_A8: 300 mT/m reference.
  - (b) Clinical80_PGSE: 5 (δ, Δ) × 6 b ≤ 3000, each at its own minimum TE.
  - (c) Clinical80_LTE_STE_FEXI: balanced half B-tensor / half FEXI.
  - (d) Clinical80_Optimized: a Ds-optimal allocation for (φ_soma, κ_m) over every 80 mT/m row.
    - Objective: S0-marginalised log det, averaged over 256 design points. The other 768 Sobol points are held out and reproduce the design-point medians.
    - Result: 106 PGSE, 59 STE, 11 filtered FEXI, 0 LTE and 4 b0 volumes.

## 3. Precision: S0-marginalised CRLB (C1)

Median relCRLB (%) over the 1024 Sobol points at SNR 50:
- `median_relevant`: the subset with κ ≥ 0.01 and 0.1 ≤ φ ≤ 0.9.
- `median_heldout`: the 768 points not used to design (d).

| protocol | snr | param | median_all | median_relevant | median_heldout |
|---|---|---|---|---|---|
| Connectome_PGSE_A8 | 50.0 | v_i | 17.9 | 20.6 | 17.9 |
| Connectome_PGSE_A8 | 50.0 | phi_soma | 39.7 | 43.2 | 39.7 |
| Connectome_PGSE_A8 | 50.0 | R_s | 12.0 | 11.3 | 12.2 |
| Connectome_PGSE_A8 | 50.0 | kappa_m | 39.8 | 38.8 | 40.1 |
| Connectome_PGSE_A8 | 50.0 | D_i | 71.8 | 79.4 | 72.5 |
| Clinical80_PGSE | 50.0 | v_i | 38.4 | 43.4 | 38.2 |
| Clinical80_PGSE | 50.0 | phi_soma | 87.3 | 91.7 | 87.8 |
| Clinical80_PGSE | 50.0 | R_s | 39.6 | 36.7 | 39.7 |
| Clinical80_PGSE | 50.0 | kappa_m | 104 | 95.4 | 104 |
| Clinical80_PGSE | 50.0 | D_i | 155 | 169 | 155 |
| Clinical80_LTE_STE_FEXI | 50.0 | v_i | 28.0 | 36.6 | 28.0 |
| Clinical80_LTE_STE_FEXI | 50.0 | phi_soma | 62.6 | 71.7 | 62.6 |
| Clinical80_LTE_STE_FEXI | 50.0 | R_s | 22.1 | 22.5 | 21.9 |
| Clinical80_LTE_STE_FEXI | 50.0 | kappa_m | 87.8 | 94.6 | 88.3 |
| Clinical80_LTE_STE_FEXI | 50.0 | D_i | 105 | 125 | 108 |
| Clinical80_Optimized | 50.0 | v_i | 16.4 | 19.9 | 16.3 |
| Clinical80_Optimized | 50.0 | phi_soma | 37.3 | 42.3 | 37.8 |
| Clinical80_Optimized | 50.0 | R_s | 13.0 | 12.3 | 12.7 |
| Clinical80_Optimized | 50.0 | kappa_m | 49.1 | 48.9 | 49.5 |
| Clinical80_Optimized | 50.0 | D_i | 59.8 | 69.3 | 59.1 |

Median corr(φ_soma, κ_m) of the CRLB covariance:

| Protocol | corr |
|---|---|
| Connectome_PGSE_A8 | +0.65 |
| Clinical80_PGSE | +0.76 |
| Clinical80_LTE_STE_FEXI | +0.40 |
| Clinical80_Optimized | +0.74 |

Median CRLB SD of k_ne (s⁻¹):

| Protocol | SD k_ne |
|---|---|
| Connectome_PGSE_A8 | 44 |
| Clinical80_PGSE | 95 |
| Clinical80_LTE_STE_FEXI | 89 |
| Clinical80_Optimized | 43 |

At SNR 80, median relCRLB (κ_m / φ_soma):

| Protocol | κ_m | φ_soma |
|---|---|---|
| Clinical80_Optimized | 31 % | 23 % |
| Connectome_PGSE_A8 | 25 % | 25 % |

**Reading.**
- Optimizing the 80 mT/m acquisition halves the clinical-PGSE uncertainty on κ_m and φ_soma. Its precision is comparable to the 300 mT/m Connectome protocol (κ_m slightly worse, φ_soma slightly better), but it does not reach the 30 % target at SNR 50.
- The balanced LTE/STE/FEXI protocol (c) gains much less. The joint-information gain comes from STE plus PGSE, not from FEXI: the Ds-optimal design keeps only 11 filtered-FEXI volumes.
  - FEXI's long TE (114 ms) and stimulated-echo factor 2·exp(t_m/T1) cost more SNR than its exchange weighting returns.
- Per-archetype values (fig2, table A4) are very heterogeneous. κ_m is best determined in soma-rich tissue (glioma core) and worst in deep WM, where φ_soma is 0.03.

![CRLB landscapes](figures/fig2_crlb_landscapes.png)

## 4. Recovery with a Bayesian surrogate posterior

**Inference set-up.**
- 250 noise realisations per protocol × archetype, at SNR 50 with Gaussian noise.
- Truth: the Sol Monte Carlo signal at the archetype point, not the surrogate.
- Posterior: uniform prior on the simulation box, with S0 marginalised analytically.
- Sampler: per-realisation adaptive importance sampling.
  - Stage 0: 2¹⁹-point prior bank.
  - Stages 1–2: two 2048-draw multivariate-t₅ stages, combined by deterministic mixture.
  - Kish n_eff: median 41–839 per cell; table A1 lists each.
- MAP: refined with bounded least squares using the analytic surrogate Jacobian.

**Results.**
- **Deep WM, Optimized design:** κ_m = 0.0102 (truth 0.010, RMSE 0.0014) and φ_soma = 0.041 (truth 0.03).
  - Clinical PGSE in the same tissue: κ_m = 0.0327 and φ_soma = 0.279.
  - That is a prior-dominated answer; its 90 % CI coverage is 0.46 for κ_m.
  - The PGSE + STE contrast resolves the soma/neurite partition that PGSE alone cannot.
- **Glioma core** (soma-rich, κ_m = 0.03): κ_m is recovered by every protocol, RMSE ≤ 0.006.
- **Cortical GM and infiltrated edema** (κ_m = 0.02): every protocol, including Connectome, returns posterior means of 0.027–0.037.
  - The reason is shrinkage toward the prior centre. With relCRLB ≈ 50–100 % the likelihood is too weak to pin κ_m.
  - It is not a model bias: 90 % CI coverage stays ≥ 0.88 in most of these cells.
  - Exceptions are Connectome (0.66) and Optimized (0.70) in cortical GM, where the posterior is narrower than the shrinkage offset.
- **v_i** is recovered within ±0.035 everywhere except clinical PGSE in deep WM (−0.055).
- **D_i** is weakly determined, with 90 % CI width 0.7–1.3 µm²/ms out of a 1.5 µm²/ms prior range.

![Archetype posteriors and specificity](figures/fig3_archetype_posteriors_and_specificity.png)

## 5. Specificity at zero exchange (C2)

| protocol | archetype | variant | median_post_mean_kappa | median_post_mean_k_ne_per_s | median_map_kappa | fp_rate_post_median_gt_45 | fp_rate_ci_excludes_detect | n_eff_median | suppression_ratio_vs_clinical_pgse |
|---|---|---|---|---|---|---|---|---|---|
| Connectome_PGSE_A8 | cortical_GM | clean | 9.01e-04 | 3.60 | 1.51e-10 | 0 | 0 | 217 | 2.79 |
| Connectome_PGSE_A8 | cortical_GM | T2 | 0.00127 | 5.08 | 5.61e-04 | 0 | 0.00800 | 197 | 2.46 |
| Connectome_PGSE_A8 | deep_WM | clean | 0.00102 | 4.09 | 3.20e-04 | 0 | 0 | 172 | 1.87 |
| Connectome_PGSE_A8 | deep_WM | T2 | 0.00232 | 9.30 | 0.00219 | 0.0680 | 0.0960 | 81.4 | 2.34 |
| Connectome_PGSE_A8 | glioma_core | clean | 9.09e-04 | 3.63 | 1.60e-16 | 0 | 0 | 123 | 1.28 |
| Connectome_PGSE_A8 | glioma_core | T2 | 6.45e-04 | 2.58 | 3.30e-16 | 0 | 0 | 65.6 | 0.958 |
| Connectome_PGSE_A8 | infiltrated_edema | clean | 0.00148 | 5.93 | 2.57e-05 | 0 | 0 | 200 | 1.92 |
| Connectome_PGSE_A8 | infiltrated_edema | T2 | 0.00135 | 5.40 | 4.74e-04 | 0 | 0 | 209 | 1.07 |
| Clinical80_PGSE | cortical_GM | clean | 0.00251 | 10.0 | 8.85e-12 | 0 | 0 | 144 | 1.00 |
| Clinical80_PGSE | cortical_GM | T2 | 0.00312 | 12.5 | 3.18e-04 | 0 | 0.00800 | 149 | 1.00 |
| Clinical80_PGSE | deep_WM | clean | 0.00191 | 7.65 | 5.32e-13 | 0.0280 | 0.0240 | 87.0 | 1.00 |
| Clinical80_PGSE | deep_WM | T2 | 0.00543 | 21.7 | 0.00163 | 0.0560 | 0.112 | 95.9 | 1.00 |
| Clinical80_PGSE | glioma_core | clean | 0.00116 | 4.65 | 9.94e-13 | 0 | 0 | 494 | 1.00 |
| Clinical80_PGSE | glioma_core | T2 | 6.18e-04 | 2.47 | 1.59e-17 | 0 | 0 | 258 | 1.00 |
| Clinical80_PGSE | infiltrated_edema | clean | 0.00284 | 11.4 | 4.55e-04 | 0 | 0.00400 | 242 | 1.00 |
| Clinical80_PGSE | infiltrated_edema | T2 | 0.00145 | 5.79 | 2.27e-04 | 0 | 0 | 326 | 1.00 |
| Clinical80_LTE_STE_FEXI | cortical_GM | clean | 4.37e-04 | 1.75 | 3.33e-15 | 0 | 0 | 492 | 5.74 |
| Clinical80_LTE_STE_FEXI | cortical_GM | T2 | 5.88e-04 | 2.35 | 1.21e-04 | 0 | 0 | 529 | 5.31 |
| Clinical80_LTE_STE_FEXI | deep_WM | clean | 2.23e-04 | 0.891 | 3.37e-17 | 0 | 0 | 371 | 8.59 |
| Clinical80_LTE_STE_FEXI | deep_WM | T2 | 3.74e-04 | 1.49 | 2.27e-13 | 0 | 0 | 382 | 14.5 |
| Clinical80_LTE_STE_FEXI | glioma_core | clean | 0.00173 | 6.90 | 2.75e-14 | 0 | 0 | 471 | 0.674 |
| Clinical80_LTE_STE_FEXI | glioma_core | T2 | 9.57e-04 | 3.83 | 4.30e-17 | 0 | 0 | 452 | 0.645 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | clean | 4.96e-04 | 1.98 | 2.70e-15 | 0 | 0 | 484 | 5.73 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | T2 | 6.51e-04 | 2.60 | 1.78e-04 | 0 | 0 | 509 | 2.23 |
| Clinical80_Optimized | cortical_GM | clean | 4.93e-04 | 1.97 | 3.49e-05 | 0 | 0 | 682 | 5.09 |
| Clinical80_Optimized | cortical_GM | T2 | 7.91e-04 | 3.16 | 4.10e-04 | 0 | 0 | 683 | 3.95 |
| Clinical80_Optimized | deep_WM | clean | 2.59e-04 | 1.04 | 7.52e-19 | 0 | 0 | 406 | 7.37 |
| Clinical80_Optimized | deep_WM | T2 | 8.30e-04 | 3.32 | 6.92e-04 | 0 | 0 | 569 | 6.55 |
| Clinical80_Optimized | glioma_core | clean | 9.92e-04 | 3.97 | 2.02e-04 | 0 | 0 | 580 | 1.17 |
| Clinical80_Optimized | glioma_core | T2 | 4.03e-04 | 1.61 | 1.08e-16 | 0 | 0 | 60.1 | 1.53 |
| Clinical80_Optimized | infiltrated_edema | clean | 7.08e-04 | 2.83 | 2.98e-06 | 0 | 0 | 600 | 4.01 |
| Clinical80_Optimized | infiltrated_edema | T2 | 6.81e-04 | 2.73 | 8.47e-14 | 0 | 0 | 327 | 2.13 |

**Truths.** Each archetype is re-simulated with κ_m = 0; the other parameters are unchanged.
- `clean`: the Monte Carlo signal itself.
- `T2`: the same noise draws plus the exact no-exchange compartment-T2 perturbation (soma 80, neurite 65, ECS 100 ms vs the 75 ms assumed by the model).

**Measures.**
- `fp_rate_post_median_gt_45`: the posterior median exceeds the legacy k_ne = 45 s⁻¹.
- `fp_rate_ci_excludes_detect`: the 90 % CI excludes κ_m ≤ 0.0025 (k_ne 10 s⁻¹), meaning exchange is "detected".

**Findings.**
- **The legacy false positive is not reproduced at its full size.** No protocol produces a median posterior k_ne near 45 s⁻¹, even under T2 mismatch.
  - The worst case is clinical PGSE in deep WM with T2 mismatch: median 21.7 s⁻¹.
  - In that case 0.112 of realisations falsely detect exchange, and 0.056 have a posterior median above 45 s⁻¹.
  - Connectome PGSE behaves similarly in deep WM with T2 mismatch: 0.096 false detections.
  - LTE/STE/FEXI and Optimized have **zero** false detections in every archetype, clean and T2.
- **What the suppression ratio measures.** The C2 ratio is the median posterior-mean κ_m of clinical PGSE divided by that of the protocol.
  - Near the κ = 0 boundary this mostly measures how narrow the κ posterior is. It is a joint precision-and-specificity measure, not a pure bias measure.
  - It is 2–15× in cortical GM, deep WM and edema (≥ 4× in all clean cases) and below 1 in glioma core (0.67 / 1.17), where PGSE already pins κ_m.
  - Glioma core alone does not drive the median.
- **Limits of this test.** In a self-consistent forward model with a 3-compartment T2 mismatch, single-PGSE MADI still overestimates exchange in white matter, by up to ~22 s⁻¹. That is about half the legacy 45 s⁻¹ level. Explaining the rest of the legacy false positive needs misspecifications this pilot does not test (§8).

## 6. Robustness: compartment-T2 mismatch and explicit-3D geometry

**Compartment-T2 mismatch** (fig4a; table A2 gives absolute shifts, % of prior range and coverage).
- The perturbation is large: max |ΔS| reaches 3.5–22 σ per row. At any TE away from the T2-matched reference, the compartment weights shift with TE.
- **Deep WM.** All four protocols shift κ_m by +0.011 to +0.018 (+18 to +29 % of the prior range), φ_soma by +0.09 to +0.18 and R_s by −0.9 to −1.5 µm.
  - 90 % CI coverage of κ_m falls to 0.06–0.66.
  - In soma-poor tissue, the model absorbs the TE-dependent reweighting of neurite (65 ms) vs ECS (100 ms) signal into φ_soma, R_s and κ_m.
- **Optimized in glioma core.** T2 mismatch shifts κ_m by -0.0100, with coverage 0.00.
  - The design's narrow information about κ_m makes it the most precise protocol and also the least forgiving of misspecification.
- **Implication.** Any multi-TE clinical design must either:
  - fit compartment T2s, for example with a TE-diverse b = 0 / low-b block, as nuisance parameters; or
  - be TE-matched across rows. That costs SNR, and the design should be re-optimised with T2 as a nuisance parameter.
- This perturbation is exact at κ_m = 0 and an upper bound for κ_m > 0, because exchange averages the compartment T2s.

**Explicit-3D packed geometry vs the boundary-hit effective medium** (16 geometries, fig4b–c, table A3).
- The explicit-3D signal is systematically higher. The mean per-family offset is 0.74–0.77 σ_vol for PGSE and B-tensor, and 0.13 σ_vol for FEXI. The effective-medium ECS under-predicts hindrance.
- Noise-free MAP shifts when the explicit-3D signal is fitted with the boundary-hit model:
  - v_i: +0.057 for clinical PGSE, +0.096 for Optimized.
  - D_i: up to +0.41 µm²/ms for Optimized.
  - κ_m: only +0.0003 to +0.0021 (≤ 8 s⁻¹).
- So κ_m and specificity are robust to the ECS approximation, while v_i and D_i are not. They need an explicit-geometry calibration before they are reported quantitatively.

![T2 and explicit-3D sensitivity](figures/fig4_t2_and_explicit3d_sensitivity.png)

## 7. Waveform physics

![Waveform physics](figures/fig1_waveform_physics.png)

![Surrogate noise and Jacobian](figures/figS1_surrogate_noise_jacobian.png)

- **STE vs LTE** (fig1b). At equal b and TE, STE attenuates more than LTE in soma-rich tissue (glioma) and in GM. The gap encodes the soma/neurite partition: isotropic encoding removes the stick orientational-variance term.
  - This is the information the optimised design buys, with 59 STE volumes.
- **PGSE timing** (fig1c). Changing (δ, Δ) at 80 mT/m barely changes the signal: shells at the same b differ by ≤ 0.03 at b = 3000.
  - The clinical gradient limit leaves almost no diffusion-time contrast. That is why clinical PGSE alone cannot separate exchange from restriction.
- **FEXI** (fig1d). The filtered/reference ratio relaxes with t_m only in exchanging tissue; the κ = 0 variants are flat. The amplitude is small: the ratio changes by 0.01–0.08 between t_m = 15 and 250 ms.
  - Each FEXI volume pays the stimulated-echo factor 2·exp(t_m/T1) and a 114 ms transverse time.
  - The Ds-optimal design accordingly keeps only 11 filtered-FEXI volumes, with no extra t_m references.

## 8. Limitations

- **Forward model.**
  - One permeability κ_m is shared by soma and neurite membranes, with k_ne = 4000·κ_m (r_n = 0.5 µm).
  - The ECS is an effective medium; §6 quantifies the bias against explicit-3D packings.
  - There is no myelin, no axonal undulation and no orientation dispersion beyond the powder average.
- **Surrogate inference.**
  - The p95 surrogate error is 0.11 σ_vol, but the maximum is 1.2 σ_vol.
  - Benchmarks at κ = 0 are the worst-fitted (p95 0.2–0.33 σ_vol).
  - Recovery uses the Monte Carlo truth, so surrogate error enters the reported bias.
- **Prior and sampling.**
  - The uniform box prior pulls weakly identified parameters toward the box centre (§4).
  - Connectome deep WM has the lowest importance-sampling n_eff (p10 15).
- **Noise model.** Gaussian noise with no Rician floor. At b ≥ 2500 and TE ≥ 104 ms the per-volume SNR falls to ~5–8, where magnitude bias starts to matter.
- **T2 test.** A 3-compartment perturbation derived from a no-exchange model. The sphere uses the Gaussian-phase approximation, which reaches 2.3 σ error for Connectome in glioma.
  - Not modelled: T2 heterogeneity within compartments, and T1 differences for stimulated echoes.
- **Design (d).** Optimised for log det Cov(φ_soma, κ_m) averaged over the prior, at known T2.
  - It is not robust to T2 nuisance (§6) and was not re-optimised under it.
  - It omits hardware realities: PNS, eddy currents, gradient non-linearity, motion and cardiac pulsation.
- **Fixed acquisition.** 180 volumes at a fixed 3T noise model, with no parallel imaging, SMS or SNR gains from denoising.

## 9. Recommendation

1. **Adopt Clinical80_Optimized as the clinical base protocol.** Its family mix is ~4 b0 + 106 PGSE + 59 STE + 11 filtered FEXI (protocols.json). It halves the clinical-PGSE CRLB, to a level comparable to the 300 mT/m Connectome reference. It also removes false exchange detections at κ_m = 0.
2. **Before in-vivo work, make T2 a nuisance parameter.**
   - Add compartment T2s, or one T2 per compartment family, to the S0-marginalised Fisher matrix.
   - Re-run the Ds-optimal allocation with a TE-diverse low-b block.
   - Repeat the §6 stress test.
   - Go/No-Go for this step: κ_m coverage ≥ 0.8 in deep WM under T2 mismatch.
3. **Report κ_m (k_ne) as an ROI or detection measure at SNR 50.** Voxelwise maps need SNR ≥ 80, or denoising that is equivalent, to reach ≈ 30 % median relCRLB.
4. **Calibrate v_i and D_i** against the explicit-3D geometries (§6) before reporting them quantitatively. κ_m needs no such calibration.
5. **The legacy 45 s⁻¹ false positive is only partly explained here.**
   - Compartment-T2 mismatch with single-PGSE accounts for up to ~22 s⁻¹ in white matter.
   - Next, test the legacy fitting model itself (Gaussian ECS, fixed diffusivities, no soma compartment) against these Monte Carlo signals, using the existing per-point outputs.

## Appendix

### A1. Recovery (posterior mean, SNR 50, 250 realisations)

| protocol | archetype | param | truth | median_post_mean | bias_post_mean | rmse_post_mean | coverage_90 | median_ci90_width | n_eff_median |
|---|---|---|---|---|---|---|---|---|---|
| Connectome_PGSE_A8 | cortical_GM | v_i | 0.700 | 0.724 | 0.0259 | 0.0331 | 1.00 | 0.159 | 151 |
| Connectome_PGSE_A8 | cortical_GM | phi_soma | 0.250 | 0.362 | 0.105 | 0.121 | 0.908 | 0.345 | 151 |
| Connectome_PGSE_A8 | cortical_GM | R_s | 6.00 | 5.72 | -0.187 | 0.374 | 0.872 | 1.19 | 151 |
| Connectome_PGSE_A8 | cortical_GM | kappa_m | 0.0200 | 0.0367 | 0.0154 | 0.0168 | 0.664 | 0.0376 | 151 |
| Connectome_PGSE_A8 | cortical_GM | D_i | 2.00 | 2.27 | 0.290 | 0.305 | 1.00 | 1.31 | 151 |
| Connectome_PGSE_A8 | deep_WM | v_i | 0.800 | 0.767 | -0.0341 | 0.0479 | 0.928 | 0.161 | 40.7 |
| Connectome_PGSE_A8 | deep_WM | phi_soma | 0.0300 | 0.169 | 0.158 | 0.203 | 0.704 | 0.401 | 40.7 |
| Connectome_PGSE_A8 | deep_WM | R_s | 4.00 | 4.00 | 0.331 | 0.970 | 0.924 | 2.66 | 40.7 |
| Connectome_PGSE_A8 | deep_WM | kappa_m | 0.0100 | 0.0246 | 0.0159 | 0.0200 | 0.748 | 0.0412 | 40.7 |
| Connectome_PGSE_A8 | deep_WM | D_i | 2.30 | 2.33 | 0.0241 | 0.135 | 1.00 | 1.16 | 40.7 |
| Connectome_PGSE_A8 | glioma_core | v_i | 0.850 | 0.856 | 0.00505 | 0.00862 | 0.988 | 0.0484 | 569 |
| Connectome_PGSE_A8 | glioma_core | phi_soma | 0.900 | 0.881 | -0.0288 | 0.0517 | 0.964 | 0.221 | 569 |
| Connectome_PGSE_A8 | glioma_core | R_s | 7.00 | 7.07 | 0.0848 | 0.112 | 0.844 | 0.288 | 569 |
| Connectome_PGSE_A8 | glioma_core | kappa_m | 0.0300 | 0.0289 | -0.00167 | 0.00424 | 0.952 | 0.0168 | 569 |
| Connectome_PGSE_A8 | glioma_core | D_i | 1.80 | 1.94 | 0.154 | 0.210 | 0.960 | 0.749 | 569 |
| Connectome_PGSE_A8 | infiltrated_edema | v_i | 0.500 | 0.497 | -0.00253 | 0.0109 | 0.992 | 0.0779 | 324 |
| Connectome_PGSE_A8 | infiltrated_edema | phi_soma | 0.350 | 0.475 | 0.134 | 0.150 | 0.948 | 0.410 | 324 |
| Connectome_PGSE_A8 | infiltrated_edema | R_s | 6.00 | 5.89 | -0.0797 | 0.223 | 0.984 | 0.809 | 324 |
| Connectome_PGSE_A8 | infiltrated_edema | kappa_m | 0.0200 | 0.0326 | 0.0131 | 0.0142 | 0.900 | 0.0362 | 324 |
| Connectome_PGSE_A8 | infiltrated_edema | D_i | 2.20 | 2.31 | 0.109 | 0.141 | 1.00 | 1.29 | 324 |
| Clinical80_PGSE | cortical_GM | v_i | 0.700 | 0.728 | 0.0294 | 0.0360 | 1.00 | 0.180 | 201 |
| Clinical80_PGSE | cortical_GM | phi_soma | 0.250 | 0.335 | 0.0837 | 0.111 | 0.980 | 0.444 | 201 |
| Clinical80_PGSE | cortical_GM | R_s | 6.00 | 6.32 | 0.331 | 0.623 | 0.944 | 2.68 | 201 |
| Clinical80_PGSE | cortical_GM | kappa_m | 0.0200 | 0.0313 | 0.0114 | 0.0131 | 0.984 | 0.0433 | 201 |
| Clinical80_PGSE | cortical_GM | D_i | 2.00 | 2.28 | 0.282 | 0.290 | 1.00 | 1.31 | 201 |
| Clinical80_PGSE | deep_WM | v_i | 0.800 | 0.745 | -0.0555 | 0.0611 | 0.960 | 0.192 | 169 |
| Clinical80_PGSE | deep_WM | phi_soma | 0.0300 | 0.279 | 0.249 | 0.260 | 0.356 | 0.473 | 169 |
| Clinical80_PGSE | deep_WM | R_s | 4.00 | 4.37 | 0.474 | 0.760 | 0.964 | 2.55 | 169 |
| Clinical80_PGSE | deep_WM | kappa_m | 0.0100 | 0.0327 | 0.0228 | 0.0237 | 0.464 | 0.0452 | 169 |
| Clinical80_PGSE | deep_WM | D_i | 2.30 | 2.34 | 0.0367 | 0.0824 | 1.00 | 1.29 | 169 |
| Clinical80_PGSE | glioma_core | v_i | 0.850 | 0.858 | 0.00742 | 0.00948 | 0.968 | 0.0467 | 619 |
| Clinical80_PGSE | glioma_core | phi_soma | 0.900 | 0.858 | -0.0558 | 0.0833 | 0.980 | 0.320 | 619 |
| Clinical80_PGSE | glioma_core | R_s | 7.00 | 7.10 | 0.101 | 0.179 | 0.944 | 0.699 | 619 |
| Clinical80_PGSE | glioma_core | kappa_m | 0.0300 | 0.0279 | -0.00259 | 0.00458 | 0.968 | 0.0180 | 619 |
| Clinical80_PGSE | glioma_core | D_i | 1.80 | 1.95 | 0.167 | 0.238 | 1.00 | 1.04 | 619 |
| Clinical80_PGSE | infiltrated_edema | v_i | 0.500 | 0.503 | 0.00283 | 0.0113 | 1.00 | 0.0932 | 249 |
| Clinical80_PGSE | infiltrated_edema | phi_soma | 0.350 | 0.433 | 0.0851 | 0.121 | 0.996 | 0.576 | 249 |
| Clinical80_PGSE | infiltrated_edema | R_s | 6.00 | 6.28 | 0.282 | 0.573 | 0.900 | 2.15 | 249 |
| Clinical80_PGSE | infiltrated_edema | kappa_m | 0.0200 | 0.0286 | 0.00882 | 0.0112 | 0.996 | 0.0455 | 249 |
| Clinical80_PGSE | infiltrated_edema | D_i | 2.20 | 2.30 | 0.104 | 0.115 | 1.00 | 1.31 | 249 |
| Clinical80_LTE_STE_FEXI | cortical_GM | v_i | 0.700 | 0.724 | 0.0211 | 0.0362 | 1.00 | 0.192 | 355 |
| Clinical80_LTE_STE_FEXI | cortical_GM | phi_soma | 0.250 | 0.364 | 0.108 | 0.135 | 0.972 | 0.460 | 355 |
| Clinical80_LTE_STE_FEXI | cortical_GM | R_s | 6.00 | 5.65 | -0.335 | 0.801 | 0.884 | 2.62 | 355 |
| Clinical80_LTE_STE_FEXI | cortical_GM | kappa_m | 0.0200 | 0.0359 | 0.0144 | 0.0156 | 0.884 | 0.0419 | 355 |
| Clinical80_LTE_STE_FEXI | cortical_GM | D_i | 2.00 | 2.26 | 0.260 | 0.267 | 1.00 | 1.32 | 355 |
| Clinical80_LTE_STE_FEXI | deep_WM | v_i | 0.800 | 0.773 | -0.0305 | 0.0407 | 0.988 | 0.187 | 257 |
| Clinical80_LTE_STE_FEXI | deep_WM | phi_soma | 0.0300 | 0.104 | 0.102 | 0.133 | 0.772 | 0.249 | 257 |
| Clinical80_LTE_STE_FEXI | deep_WM | R_s | 4.00 | 6.69 | 2.62 | 2.76 | 0.616 | 5.07 | 257 |
| Clinical80_LTE_STE_FEXI | deep_WM | kappa_m | 0.0100 | 0.0143 | 0.00655 | 0.00931 | 0.884 | 0.0198 | 257 |
| Clinical80_LTE_STE_FEXI | deep_WM | D_i | 2.30 | 2.24 | -0.0577 | 0.111 | 1.00 | 1.15 | 257 |
| Clinical80_LTE_STE_FEXI | glioma_core | v_i | 0.850 | 0.854 | 9.94e-04 | 0.0109 | 1.00 | 0.0581 | 666 |
| Clinical80_LTE_STE_FEXI | glioma_core | phi_soma | 0.900 | 0.839 | -0.0656 | 0.0769 | 1.00 | 0.337 | 666 |
| Clinical80_LTE_STE_FEXI | glioma_core | R_s | 7.00 | 7.09 | 0.0779 | 0.171 | 0.948 | 0.648 | 666 |
| Clinical80_LTE_STE_FEXI | glioma_core | kappa_m | 0.0300 | 0.0254 | -0.00415 | 0.00572 | 0.996 | 0.0272 | 666 |
| Clinical80_LTE_STE_FEXI | glioma_core | D_i | 1.80 | 1.93 | 0.145 | 0.208 | 1.00 | 1.02 | 666 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | v_i | 0.500 | 0.502 | 0.00258 | 0.0157 | 1.00 | 0.0986 | 467 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | phi_soma | 0.350 | 0.441 | 0.0860 | 0.120 | 0.976 | 0.502 | 467 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | R_s | 6.00 | 5.60 | -0.328 | 0.757 | 0.940 | 2.84 | 467 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | kappa_m | 0.0200 | 0.0305 | 0.00981 | 0.0120 | 0.972 | 0.0424 | 467 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | D_i | 2.20 | 2.29 | 0.0912 | 0.114 | 1.00 | 1.33 | 467 |
| Clinical80_Optimized | cortical_GM | v_i | 0.700 | 0.718 | 0.0199 | 0.0306 | 1.00 | 0.163 | 557 |
| Clinical80_Optimized | cortical_GM | phi_soma | 0.250 | 0.368 | 0.120 | 0.136 | 0.820 | 0.347 | 557 |
| Clinical80_Optimized | cortical_GM | R_s | 6.00 | 6.12 | 0.0990 | 0.355 | 0.864 | 1.08 | 557 |
| Clinical80_Optimized | cortical_GM | kappa_m | 0.0200 | 0.0344 | 0.0144 | 0.0155 | 0.704 | 0.0343 | 557 |
| Clinical80_Optimized | cortical_GM | D_i | 2.00 | 2.24 | 0.236 | 0.259 | 1.00 | 1.31 | 557 |
| Clinical80_Optimized | deep_WM | v_i | 0.800 | 0.781 | -0.0227 | 0.0363 | 0.992 | 0.171 | 489 |
| Clinical80_Optimized | deep_WM | phi_soma | 0.0300 | 0.0406 | 0.0126 | 0.0225 | 0.944 | 0.0737 | 489 |
| Clinical80_Optimized | deep_WM | R_s | 4.00 | 5.83 | 1.87 | 2.00 | 0.892 | 5.63 | 489 |
| Clinical80_Optimized | deep_WM | kappa_m | 0.0100 | 0.0102 | 3.23e-04 | 0.00138 | 1.00 | 0.00702 | 489 |
| Clinical80_Optimized | deep_WM | D_i | 2.30 | 2.20 | -0.106 | 0.178 | 1.00 | 1.00 | 489 |
| Clinical80_Optimized | glioma_core | v_i | 0.850 | 0.854 | 0.00353 | 0.00902 | 0.984 | 0.0555 | 839 |
| Clinical80_Optimized | glioma_core | phi_soma | 0.900 | 0.849 | -0.0619 | 0.0926 | 0.920 | 0.264 | 839 |
| Clinical80_Optimized | glioma_core | R_s | 7.00 | 7.04 | 0.0422 | 0.0997 | 0.920 | 0.354 | 839 |
| Clinical80_Optimized | glioma_core | kappa_m | 0.0300 | 0.0272 | -0.00308 | 0.00516 | 0.876 | 0.0137 | 839 |
| Clinical80_Optimized | glioma_core | D_i | 1.80 | 1.87 | 0.0854 | 0.167 | 0.992 | 0.714 | 839 |
| Clinical80_Optimized | infiltrated_edema | v_i | 0.500 | 0.500 | 5.15e-04 | 0.0119 | 1.00 | 0.0872 | 723 |
| Clinical80_Optimized | infiltrated_edema | phi_soma | 0.350 | 0.426 | 0.0814 | 0.103 | 0.984 | 0.364 | 723 |
| Clinical80_Optimized | infiltrated_edema | R_s | 6.00 | 6.07 | 0.0506 | 0.343 | 0.940 | 1.22 | 723 |
| Clinical80_Optimized | infiltrated_edema | kappa_m | 0.0200 | 0.0274 | 0.00796 | 0.00934 | 0.976 | 0.0289 | 723 |
| Clinical80_Optimized | infiltrated_edema | D_i | 2.20 | 2.28 | 0.0725 | 0.0967 | 1.00 | 1.32 | 723 |

### A2. Compartment-T2 shift of the posterior mean

| protocol | archetype | param | truth | shift_post_mean | shift_pct_of_prior_range | rel_shift_post_mean_pct | coverage_90_clean | coverage_90_t2 |
|---|---|---|---|---|---|---|---|---|
| Connectome_PGSE_A8 | cortical_GM | v_i | 0.700 | -0.0201 | -4.66 | -2.87 | 1.00 | 1.00 |
| Connectome_PGSE_A8 | cortical_GM | phi_soma | 0.250 | -0.0558 | -5.58 | -22.3 | 0.908 | 0.968 |
| Connectome_PGSE_A8 | cortical_GM | R_s | 6.00 | 0.176 | 2.51 | 2.93 | 0.872 | 0.964 |
| Connectome_PGSE_A8 | cortical_GM | kappa_m | 0.0200 | -0.00183 | -3.05 | -9.14 | 0.664 | 0.648 |
| Connectome_PGSE_A8 | cortical_GM | D_i | 2.00 | 0.0335 | 2.24 | 1.68 | 1.00 | 1.00 |
| Connectome_PGSE_A8 | deep_WM | v_i | 0.800 | -0.0802 | -18.7 | -10.0 | 0.928 | 0.128 |
| Connectome_PGSE_A8 | deep_WM | phi_soma | 0.0300 | 0.135 | 13.5 | 450 | 0.704 | 0.408 |
| Connectome_PGSE_A8 | deep_WM | R_s | 4.00 | -0.911 | -13.0 | -22.8 | 0.924 | 0.336 |
| Connectome_PGSE_A8 | deep_WM | kappa_m | 0.0100 | 0.0173 | 28.8 | 173 | 0.748 | 0.272 |
| Connectome_PGSE_A8 | deep_WM | D_i | 2.30 | -0.0291 | -1.94 | -1.27 | 1.00 | 0.964 |
| Connectome_PGSE_A8 | glioma_core | v_i | 0.850 | 0.00402 | 0.936 | 0.473 | 0.988 | 0.964 |
| Connectome_PGSE_A8 | glioma_core | phi_soma | 0.900 | 0.0162 | 1.62 | 1.80 | 0.964 | 0.956 |
| Connectome_PGSE_A8 | glioma_core | R_s | 7.00 | 0.153 | 2.18 | 2.18 | 0.844 | 0.0280 |
| Connectome_PGSE_A8 | glioma_core | kappa_m | 0.0300 | -0.00142 | -2.37 | -4.73 | 0.952 | 0.928 |
| Connectome_PGSE_A8 | glioma_core | D_i | 1.80 | 0.271 | 18.1 | 15.1 | 0.960 | 0.600 |
| Connectome_PGSE_A8 | infiltrated_edema | v_i | 0.500 | -0.0179 | -4.16 | -3.58 | 0.992 | 0.912 |
| Connectome_PGSE_A8 | infiltrated_edema | phi_soma | 0.350 | -0.0174 | -1.74 | -4.97 | 0.948 | 0.968 |
| Connectome_PGSE_A8 | infiltrated_edema | R_s | 6.00 | 0.163 | 2.32 | 2.71 | 0.984 | 0.980 |
| Connectome_PGSE_A8 | infiltrated_edema | kappa_m | 0.0200 | 0.00279 | 4.65 | 13.9 | 0.900 | 0.592 |
| Connectome_PGSE_A8 | infiltrated_edema | D_i | 2.20 | 0.187 | 12.5 | 8.49 | 1.00 | 0.984 |
| Clinical80_PGSE | cortical_GM | v_i | 0.700 | -0.0468 | -10.9 | -6.69 | 1.00 | 1.00 |
| Clinical80_PGSE | cortical_GM | phi_soma | 0.250 | -0.0162 | -1.62 | -6.48 | 0.980 | 1.00 |
| Clinical80_PGSE | cortical_GM | R_s | 6.00 | -0.298 | -4.25 | -4.96 | 0.944 | 0.964 |
| Clinical80_PGSE | cortical_GM | kappa_m | 0.0200 | 0.00191 | 3.18 | 9.55 | 0.984 | 0.976 |
| Clinical80_PGSE | cortical_GM | D_i | 2.00 | 0.0159 | 1.06 | 0.797 | 1.00 | 1.00 |
| Clinical80_PGSE | deep_WM | v_i | 0.800 | -0.108 | -25.0 | -13.5 | 0.960 | 0.148 |
| Clinical80_PGSE | deep_WM | phi_soma | 0.0300 | 0.182 | 18.2 | 607 | 0.356 | 0.212 |
| Clinical80_PGSE | deep_WM | R_s | 4.00 | -1.01 | -14.5 | -25.3 | 0.964 | 0.496 |
| Clinical80_PGSE | deep_WM | kappa_m | 0.0100 | 0.0157 | 26.1 | 157 | 0.464 | 0.0560 |
| Clinical80_PGSE | deep_WM | D_i | 2.30 | -0.00664 | -0.443 | -0.289 | 1.00 | 1.00 |
| Clinical80_PGSE | glioma_core | v_i | 0.850 | -7.37e-04 | -0.171 | -0.0867 | 0.968 | 0.984 |
| Clinical80_PGSE | glioma_core | phi_soma | 0.900 | -0.00969 | -0.969 | -1.08 | 0.980 | 0.948 |
| Clinical80_PGSE | glioma_core | R_s | 7.00 | 0.359 | 5.12 | 5.12 | 0.944 | 0.0640 |
| Clinical80_PGSE | glioma_core | kappa_m | 0.0300 | -0.00561 | -9.36 | -18.7 | 0.968 | 0.416 |
| Clinical80_PGSE | glioma_core | D_i | 1.80 | 0.0319 | 2.13 | 1.77 | 1.00 | 0.992 |
| Clinical80_PGSE | infiltrated_edema | v_i | 0.500 | -0.0252 | -5.85 | -5.03 | 1.00 | 0.868 |
| Clinical80_PGSE | infiltrated_edema | phi_soma | 0.350 | -0.00678 | -0.678 | -1.94 | 0.996 | 0.988 |
| Clinical80_PGSE | infiltrated_edema | R_s | 6.00 | 0.196 | 2.80 | 3.27 | 0.900 | 0.764 |
| Clinical80_PGSE | infiltrated_edema | kappa_m | 0.0200 | 0.00476 | 7.93 | 23.8 | 0.996 | 0.936 |
| Clinical80_PGSE | infiltrated_edema | D_i | 2.20 | 0.191 | 12.8 | 8.70 | 1.00 | 0.984 |
| Clinical80_LTE_STE_FEXI | cortical_GM | v_i | 0.700 | -0.0670 | -15.6 | -9.57 | 1.00 | 0.916 |
| Clinical80_LTE_STE_FEXI | cortical_GM | phi_soma | 0.250 | 0.0155 | 1.55 | 6.22 | 0.972 | 0.948 |
| Clinical80_LTE_STE_FEXI | cortical_GM | R_s | 6.00 | -0.598 | -8.54 | -9.97 | 0.884 | 0.668 |
| Clinical80_LTE_STE_FEXI | cortical_GM | kappa_m | 0.0200 | 0.00325 | 5.42 | 16.3 | 0.884 | 0.584 |
| Clinical80_LTE_STE_FEXI | cortical_GM | D_i | 2.00 | 0.00215 | 0.144 | 0.108 | 1.00 | 1.00 |
| Clinical80_LTE_STE_FEXI | deep_WM | v_i | 0.800 | -0.0714 | -16.6 | -8.93 | 0.988 | 0.680 |
| Clinical80_LTE_STE_FEXI | deep_WM | phi_soma | 0.0300 | 0.108 | 10.8 | 359 | 0.772 | 0.368 |
| Clinical80_LTE_STE_FEXI | deep_WM | R_s | 4.00 | -0.934 | -13.3 | -23.4 | 0.616 | 0.796 |
| Clinical80_LTE_STE_FEXI | deep_WM | kappa_m | 0.0100 | 0.0177 | 29.4 | 177 | 0.884 | 0.112 |
| Clinical80_LTE_STE_FEXI | deep_WM | D_i | 2.30 | 0.0527 | 3.51 | 2.29 | 1.00 | 1.00 |
| Clinical80_LTE_STE_FEXI | glioma_core | v_i | 0.850 | -0.00622 | -1.45 | -0.732 | 1.00 | 1.00 |
| Clinical80_LTE_STE_FEXI | glioma_core | phi_soma | 0.900 | -0.0396 | -3.96 | -4.40 | 1.00 | 0.988 |
| Clinical80_LTE_STE_FEXI | glioma_core | R_s | 7.00 | 0.0189 | 0.270 | 0.270 | 0.948 | 0.936 |
| Clinical80_LTE_STE_FEXI | glioma_core | kappa_m | 0.0300 | -0.00375 | -6.24 | -12.5 | 0.996 | 0.916 |
| Clinical80_LTE_STE_FEXI | glioma_core | D_i | 1.80 | 0.0672 | 4.48 | 3.73 | 1.00 | 1.00 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | v_i | 0.500 | -0.0299 | -6.96 | -5.98 | 1.00 | 0.652 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | phi_soma | 0.350 | -0.0819 | -8.19 | -23.4 | 0.976 | 0.996 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | R_s | 6.00 | -0.208 | -2.98 | -3.47 | 0.940 | 0.924 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | kappa_m | 0.0200 | -0.00191 | -3.19 | -9.56 | 0.972 | 0.968 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | D_i | 2.20 | 0.279 | 18.6 | 12.7 | 1.00 | 0.808 |
| Clinical80_Optimized | cortical_GM | v_i | 0.700 | -0.0497 | -11.6 | -7.10 | 1.00 | 0.988 |
| Clinical80_Optimized | cortical_GM | phi_soma | 0.250 | -0.0200 | -2.00 | -7.99 | 0.820 | 0.852 |
| Clinical80_Optimized | cortical_GM | R_s | 6.00 | -0.486 | -6.95 | -8.11 | 0.864 | 0.800 |
| Clinical80_Optimized | cortical_GM | kappa_m | 0.0200 | 0.00193 | 3.21 | 9.63 | 0.704 | 0.184 |
| Clinical80_Optimized | cortical_GM | D_i | 2.00 | -0.0362 | -2.41 | -1.81 | 1.00 | 1.00 |
| Clinical80_Optimized | deep_WM | v_i | 0.800 | -0.0804 | -18.7 | -10.1 | 0.992 | 0.692 |
| Clinical80_Optimized | deep_WM | phi_soma | 0.0300 | 0.0927 | 9.27 | 309 | 0.944 | 0.844 |
| Clinical80_Optimized | deep_WM | R_s | 4.00 | -1.49 | -21.3 | -37.3 | 0.892 | 0.904 |
| Clinical80_Optimized | deep_WM | kappa_m | 0.0100 | 0.0111 | 18.5 | 111 | 1.00 | 0.660 |
| Clinical80_Optimized | deep_WM | D_i | 2.30 | -0.0754 | -5.02 | -3.28 | 1.00 | 0.972 |
| Clinical80_Optimized | glioma_core | v_i | 0.850 | -0.0116 | -2.70 | -1.37 | 0.984 | 0.964 |
| Clinical80_Optimized | glioma_core | phi_soma | 0.900 | -0.0929 | -9.29 | -10.3 | 0.920 | 0.120 |
| Clinical80_Optimized | glioma_core | R_s | 7.00 | 0.0582 | 0.831 | 0.831 | 0.920 | 0.780 |
| Clinical80_Optimized | glioma_core | kappa_m | 0.0300 | -0.00997 | -16.6 | -33.2 | 0.876 | 0 |
| Clinical80_Optimized | glioma_core | D_i | 1.80 | -0.182 | -12.1 | -10.1 | 0.992 | 0.936 |
| Clinical80_Optimized | infiltrated_edema | v_i | 0.500 | -0.0255 | -5.93 | -5.10 | 1.00 | 0.712 |
| Clinical80_Optimized | infiltrated_edema | phi_soma | 0.350 | -0.0521 | -5.21 | -14.9 | 0.984 | 1.00 |
| Clinical80_Optimized | infiltrated_edema | R_s | 6.00 | -0.121 | -1.73 | -2.02 | 0.940 | 0.948 |
| Clinical80_Optimized | infiltrated_edema | kappa_m | 0.0200 | 4.51e-06 | 0.00752 | 0.0226 | 0.976 | 0.748 |
| Clinical80_Optimized | infiltrated_edema | D_i | 2.20 | 0.248 | 16.5 | 11.3 | 1.00 | 0.908 |

### A3. Explicit-3D minus boundary-hit twin, noise-free MAP shift (median over 16 geometries)

| protocol | param | median_shift | median_rel_shift_pct |
|---|---|---|---|
| Connectome_PGSE_A8 | v_i | 0.0464 | 9.56 |
| Connectome_PGSE_A8 | phi_soma | -0.00695 |  |
| Connectome_PGSE_A8 | R_s | -0.140 | -1.79 |
| Connectome_PGSE_A8 | kappa_m | 0.00149 | 4.99 |
| Connectome_PGSE_A8 | D_i | -0.0631 | -2.89 |
| Clinical80_PGSE | v_i | 0.0566 | 10.9 |
| Clinical80_PGSE | phi_soma | -0.00867 |  |
| Clinical80_PGSE | R_s | -0.0102 | -0.219 |
| Clinical80_PGSE | kappa_m | 0.00206 | 6.95 |
| Clinical80_PGSE | D_i | -0.0817 | -2.21 |
| Clinical80_LTE_STE_FEXI | v_i | 0.0647 | 12.5 |
| Clinical80_LTE_STE_FEXI | phi_soma | -0.0278 |  |
| Clinical80_LTE_STE_FEXI | R_s | 0.130 | 1.74 |
| Clinical80_LTE_STE_FEXI | kappa_m | 4.32e-04 | 2.65 |
| Clinical80_LTE_STE_FEXI | D_i | 0.0786 | 3.48 |
| Clinical80_Optimized | v_i | 0.0956 | 19.2 |
| Clinical80_Optimized | phi_soma | -0.0447 |  |
| Clinical80_Optimized | R_s | 0.0725 | 0.990 |
| Clinical80_Optimized | kappa_m | 3.22e-04 | 2.63 |
| Clinical80_Optimized | D_i | 0.405 | 15.9 |

### A4. Archetype relCRLB (%), SNR 50

| protocol | archetype | param | relCRLB_pct_snr50 |
|---|---|---|---|
| Connectome_PGSE_A8 | cortical_GM | v_i | 79.5 |
| Connectome_PGSE_A8 | cortical_GM | phi_soma | 107 |
| Connectome_PGSE_A8 | cortical_GM | R_s | 26.8 |
| Connectome_PGSE_A8 | cortical_GM | kappa_m | 35.1 |
| Connectome_PGSE_A8 | cortical_GM | D_i | 239 |
| Connectome_PGSE_A8 | deep_WM | v_i | 16.9 |
| Connectome_PGSE_A8 | deep_WM | phi_soma | 304 |
| Connectome_PGSE_A8 | deep_WM | R_s | 69.3 |
| Connectome_PGSE_A8 | deep_WM | kappa_m | 96.1 |
| Connectome_PGSE_A8 | deep_WM | D_i | 41.1 |
| Connectome_PGSE_A8 | glioma_core | v_i | 3.52 |
| Connectome_PGSE_A8 | glioma_core | phi_soma | 17.6 |
| Connectome_PGSE_A8 | glioma_core | R_s | 1.60 |
| Connectome_PGSE_A8 | glioma_core | kappa_m | 30.5 |
| Connectome_PGSE_A8 | glioma_core | D_i | 21.1 |
| Connectome_PGSE_A8 | infiltrated_edema | v_i | 34.5 |
| Connectome_PGSE_A8 | infiltrated_edema | phi_soma | 70.7 |
| Connectome_PGSE_A8 | infiltrated_edema | R_s | 22.2 |
| Connectome_PGSE_A8 | infiltrated_edema | kappa_m | 55.3 |
| Connectome_PGSE_A8 | infiltrated_edema | D_i | 131 |
| Clinical80_PGSE | cortical_GM | v_i | 153 |
| Clinical80_PGSE | cortical_GM | phi_soma | 106 |
| Clinical80_PGSE | cortical_GM | R_s | 45.4 |
| Clinical80_PGSE | cortical_GM | kappa_m | 362 |
| Clinical80_PGSE | cortical_GM | D_i | 487 |
| Clinical80_PGSE | deep_WM | v_i | 20.1 |
| Clinical80_PGSE | deep_WM | phi_soma | 667 |
| Clinical80_PGSE | deep_WM | R_s | 161 |
| Clinical80_PGSE | deep_WM | kappa_m | 161 |
| Clinical80_PGSE | deep_WM | D_i | 45.3 |
| Clinical80_PGSE | glioma_core | v_i | 10.1 |
| Clinical80_PGSE | glioma_core | phi_soma | 34.7 |
| Clinical80_PGSE | glioma_core | R_s | 7.46 |
| Clinical80_PGSE | glioma_core | kappa_m | 24.4 |
| Clinical80_PGSE | glioma_core | D_i | 82.3 |
| Clinical80_PGSE | infiltrated_edema | v_i | 164 |
| Clinical80_PGSE | infiltrated_edema | phi_soma | 341 |
| Clinical80_PGSE | infiltrated_edema | R_s | 121 |
| Clinical80_PGSE | infiltrated_edema | kappa_m | 244 |
| Clinical80_PGSE | infiltrated_edema | D_i | 638 |
| Clinical80_LTE_STE_FEXI | cortical_GM | v_i | 68.5 |
| Clinical80_LTE_STE_FEXI | cortical_GM | phi_soma | 55.4 |
| Clinical80_LTE_STE_FEXI | cortical_GM | R_s | 12.0 |
| Clinical80_LTE_STE_FEXI | cortical_GM | kappa_m | 149 |
| Clinical80_LTE_STE_FEXI | cortical_GM | D_i | 212 |
| Clinical80_LTE_STE_FEXI | deep_WM | v_i | 23.6 |
| Clinical80_LTE_STE_FEXI | deep_WM | phi_soma | 168 |
| Clinical80_LTE_STE_FEXI | deep_WM | R_s | 226 |
| Clinical80_LTE_STE_FEXI | deep_WM | kappa_m | 76.3 |
| Clinical80_LTE_STE_FEXI | deep_WM | D_i | 43.8 |
| Clinical80_LTE_STE_FEXI | glioma_core | v_i | 8.78 |
| Clinical80_LTE_STE_FEXI | glioma_core | phi_soma | 30.3 |
| Clinical80_LTE_STE_FEXI | glioma_core | R_s | 5.64 |
| Clinical80_LTE_STE_FEXI | glioma_core | kappa_m | 41.0 |
| Clinical80_LTE_STE_FEXI | glioma_core | D_i | 73.5 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | v_i | 57.7 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | phi_soma | 55.0 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | R_s | 23.7 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | kappa_m | 116 |
| Clinical80_LTE_STE_FEXI | infiltrated_edema | D_i | 236 |
| Clinical80_Optimized | cortical_GM | v_i | 44.9 |
| Clinical80_Optimized | cortical_GM | phi_soma | 22.1 |
| Clinical80_Optimized | cortical_GM | R_s | 9.58 |
| Clinical80_Optimized | cortical_GM | kappa_m | 107 |
| Clinical80_Optimized | cortical_GM | D_i | 142 |
| Clinical80_Optimized | deep_WM | v_i | 13.6 |
| Clinical80_Optimized | deep_WM | phi_soma | 73.2 |
| Clinical80_Optimized | deep_WM | R_s | 83.4 |
| Clinical80_Optimized | deep_WM | kappa_m | 40.2 |
| Clinical80_Optimized | deep_WM | D_i | 27.8 |
| Clinical80_Optimized | glioma_core | v_i | 7.38 |
| Clinical80_Optimized | glioma_core | phi_soma | 22.3 |
| Clinical80_Optimized | glioma_core | R_s | 4.06 |
| Clinical80_Optimized | glioma_core | kappa_m | 12.1 |
| Clinical80_Optimized | glioma_core | D_i | 51.6 |
| Clinical80_Optimized | infiltrated_edema | v_i | 39.7 |
| Clinical80_Optimized | infiltrated_edema | phi_soma | 30.9 |
| Clinical80_Optimized | infiltrated_edema | R_s | 18.7 |
| Clinical80_Optimized | infiltrated_edema | kappa_m | 76.4 |
| Clinical80_Optimized | infiltrated_edema | D_i | 156 |

### A5. CRLB summary at all SNRs

| protocol | snr | param | median_all | median_relevant | median_heldout |
|---|---|---|---|---|---|
| Connectome_PGSE_A8 | 30.0 | v_i | 29.8 | 34.4 | 29.8 |
| Connectome_PGSE_A8 | 30.0 | phi_soma | 66.2 | 72.1 | 66.2 |
| Connectome_PGSE_A8 | 30.0 | R_s | 19.9 | 18.8 | 20.3 |
| Connectome_PGSE_A8 | 30.0 | kappa_m | 66.4 | 64.7 | 66.8 |
| Connectome_PGSE_A8 | 30.0 | D_i | 120 | 132 | 121 |
| Connectome_PGSE_A8 | 50.0 | v_i | 17.9 | 20.6 | 17.9 |
| Connectome_PGSE_A8 | 50.0 | phi_soma | 39.7 | 43.2 | 39.7 |
| Connectome_PGSE_A8 | 50.0 | R_s | 12.0 | 11.3 | 12.2 |
| Connectome_PGSE_A8 | 50.0 | kappa_m | 39.8 | 38.8 | 40.1 |
| Connectome_PGSE_A8 | 50.0 | D_i | 71.8 | 79.4 | 72.5 |
| Connectome_PGSE_A8 | 80.0 | v_i | 11.2 | 12.9 | 11.2 |
| Connectome_PGSE_A8 | 80.0 | phi_soma | 24.8 | 27.0 | 24.8 |
| Connectome_PGSE_A8 | 80.0 | R_s | 7.48 | 7.07 | 7.61 |
| Connectome_PGSE_A8 | 80.0 | kappa_m | 24.9 | 24.2 | 25.0 |
| Connectome_PGSE_A8 | 80.0 | D_i | 44.9 | 49.6 | 45.3 |
| Clinical80_PGSE | 30.0 | v_i | 64.1 | 72.3 | 63.7 |
| Clinical80_PGSE | 30.0 | phi_soma | 145 | 153 | 146 |
| Clinical80_PGSE | 30.0 | R_s | 66.0 | 61.2 | 66.2 |
| Clinical80_PGSE | 30.0 | kappa_m | 173 | 159 | 173 |
| Clinical80_PGSE | 30.0 | D_i | 259 | 282 | 259 |
| Clinical80_PGSE | 50.0 | v_i | 38.4 | 43.4 | 38.2 |
| Clinical80_PGSE | 50.0 | phi_soma | 87.3 | 91.7 | 87.8 |
| Clinical80_PGSE | 50.0 | R_s | 39.6 | 36.7 | 39.7 |
| Clinical80_PGSE | 50.0 | kappa_m | 104 | 95.4 | 104 |
| Clinical80_PGSE | 50.0 | D_i | 155 | 169 | 155 |
| Clinical80_PGSE | 80.0 | v_i | 24.0 | 27.1 | 23.9 |
| Clinical80_PGSE | 80.0 | phi_soma | 54.6 | 57.3 | 54.9 |
| Clinical80_PGSE | 80.0 | R_s | 24.7 | 23.0 | 24.8 |
| Clinical80_PGSE | 80.0 | kappa_m | 64.9 | 59.6 | 64.9 |
| Clinical80_PGSE | 80.0 | D_i | 97.1 | 106 | 97.2 |
| Clinical80_LTE_STE_FEXI | 30.0 | v_i | 46.7 | 61.0 | 46.7 |
| Clinical80_LTE_STE_FEXI | 30.0 | phi_soma | 104 | 119 | 104 |
| Clinical80_LTE_STE_FEXI | 30.0 | R_s | 36.8 | 37.5 | 36.4 |
| Clinical80_LTE_STE_FEXI | 30.0 | kappa_m | 146 | 158 | 147 |
| Clinical80_LTE_STE_FEXI | 30.0 | D_i | 176 | 209 | 180 |
| Clinical80_LTE_STE_FEXI | 50.0 | v_i | 28.0 | 36.6 | 28.0 |
| Clinical80_LTE_STE_FEXI | 50.0 | phi_soma | 62.6 | 71.7 | 62.6 |
| Clinical80_LTE_STE_FEXI | 50.0 | R_s | 22.1 | 22.5 | 21.9 |
| Clinical80_LTE_STE_FEXI | 50.0 | kappa_m | 87.8 | 94.6 | 88.3 |
| Clinical80_LTE_STE_FEXI | 50.0 | D_i | 105 | 125 | 108 |
| Clinical80_LTE_STE_FEXI | 80.0 | v_i | 17.5 | 22.9 | 17.5 |
| Clinical80_LTE_STE_FEXI | 80.0 | phi_soma | 39.1 | 44.8 | 39.1 |
| Clinical80_LTE_STE_FEXI | 80.0 | R_s | 13.8 | 14.1 | 13.7 |
| Clinical80_LTE_STE_FEXI | 80.0 | kappa_m | 54.9 | 59.1 | 55.2 |
| Clinical80_LTE_STE_FEXI | 80.0 | D_i | 65.9 | 78.3 | 67.4 |
| Clinical80_Optimized | 30.0 | v_i | 27.4 | 33.1 | 27.1 |
| Clinical80_Optimized | 30.0 | phi_soma | 62.1 | 70.6 | 63.0 |
| Clinical80_Optimized | 30.0 | R_s | 21.6 | 20.6 | 21.2 |
| Clinical80_Optimized | 30.0 | kappa_m | 81.9 | 81.5 | 82.6 |
| Clinical80_Optimized | 30.0 | D_i | 99.7 | 115 | 98.6 |
| Clinical80_Optimized | 50.0 | v_i | 16.4 | 19.9 | 16.3 |
| Clinical80_Optimized | 50.0 | phi_soma | 37.3 | 42.3 | 37.8 |
| Clinical80_Optimized | 50.0 | R_s | 13.0 | 12.3 | 12.7 |
| Clinical80_Optimized | 50.0 | kappa_m | 49.1 | 48.9 | 49.5 |
| Clinical80_Optimized | 50.0 | D_i | 59.8 | 69.3 | 59.1 |
| Clinical80_Optimized | 80.0 | v_i | 10.3 | 12.4 | 10.2 |
| Clinical80_Optimized | 80.0 | phi_soma | 23.3 | 26.5 | 23.6 |
| Clinical80_Optimized | 80.0 | R_s | 8.12 | 7.71 | 7.96 |
| Clinical80_Optimized | 80.0 | kappa_m | 30.7 | 30.6 | 31.0 |
| Clinical80_Optimized | 80.0 | D_i | 37.4 | 43.3 | 37.0 |

### A6. Surrogate validation metrics

| metric | value |
|---|---|
| surrogate_cv.median_abs_dS | 7.39e-04 |
| surrogate_cv.p95_abs_dS | 0.00318 |
| surrogate_cv.max_abs_dS | 0.0310 |
| surrogate_cv.median_abs_dS_over_sigma_vol | 0.0171 |
| surrogate_cv.p95_abs_dS_over_sigma_vol | 0.107 |
| surrogate_cv.max_abs_dS_over_sigma_vol | 1.24 |
| surrogate_cv.mc_se_over_sigma_vol_median | 0.0174 |
| surrogate_cv.z_vs_mc_se_median | 1.13 |
| surrogate_benchmarks.n | 60.0 |
| surrogate_benchmarks.median_abs_dS_over_sigma_vol | 0.0367 |
| surrogate_benchmarks.p95_abs_dS_over_sigma_vol | 0.343 |
| surrogate_benchmarks.max_abs_dS_over_sigma_vol | 1.19 |
| explicit3d_vs_bh.overall_max_abs_dS_over_sigma_vol | 2.92 |
| explicit3d_vs_bh.overall_median_mean_abs_dS_over_sigma_vol | 0.474 |
| pca_noise.rank | 35.0 |
| pca_noise.replicate_over_ensemble_ratio_mean_all | 0.974 |
| audit.qc_status | PASS |

### Reproduce

```
python -m analysis.neuropil_waveform_pilot.stage2.01_validate_and_surrogate
python -m analysis.neuropil_waveform_pilot.stage2.02_protocol_fisher
python -m analysis.neuropil_waveform_pilot.stage2.03_recovery_and_bias
python -m analysis.neuropil_waveform_pilot.stage2.04_figures_and_report
python -m analysis.neuropil_waveform_pilot.stage2.05_verify
```
