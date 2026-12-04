# Neuropil Waveform Pilot — Decision Report

Exchanging neuropil microstructure with clinical waveform encoding: LTE + STE + FEXI/DDE at 80 mT/m vs PGSE.

The pipeline renders this report from `stage2/report_template.md`. Every number comes from `verified_pilot_metrics.json` or from the CSV tables in `outputs/stage2/tables/`. `stage2/05_verify.py` re-derives them independently.

## 1. Decision

**Overall: {{M:criteria.overall}}**

| Criterion | Rule | Clinical80_PGSE (reference) | Clinical80_LTE_STE_FEXI | Clinical80_Optimized | Pass |
|---|---|---|---|---|---|
| C1 precision | max(median relCRLB κ_m, φ_soma) at SNR 50: ≤ 30 % with the reference ≥ 60 % | {{M:criteria.C1.ref:.0f}} % | {{M:criteria.C1.value_by_protocol.Clinical80_LTE_STE_FEXI:.0f}} % | {{M:criteria.C1.value_by_protocol.Clinical80_Optimized:.0f}} % | {{M:criteria.C1.pass}} |
| C2 specificity | median suppression of spurious κ_m vs PGSE: ≥ 3× clean | 1× | {{M:criteria.C2.ratio_clean_by_protocol.Clinical80_LTE_STE_FEXI:.2f}}× | {{M:criteria.C2.ratio_clean_by_protocol.Clinical80_Optimized:.2f}}× | {{M:criteria.C2.pass}} |
| C2 under T2 mismatch | same ratio, compartment T2s 80/65/100 ms; must also be ≥ 3× | 1× | {{M:criteria.C2.ratio_t2_by_protocol.Clinical80_LTE_STE_FEXI:.2f}}× | {{M:criteria.C2.ratio_t2_by_protocol.Clinical80_Optimized:.2f}}× | (included above) |

"GO" requires one protocol to pass C1 and C2 together. "CONDITIONAL" means one criterion passes but no protocol passes both.

**Bottom line.**

- **C1 fails.** Precision falls short of the 30 % target, so no 80 mT/m protocol is ready for voxelwise κ_m mapping.
  - Clinical PGSE does fail as the brief expected: {{M:criteria.C1.ref:.0f}} %.
  - The Ds-optimal 80 mT/m design is the best clinical protocol at {{M:criteria.C1.value_by_protocol.Clinical80_Optimized:.0f}} %, close to the 300 mT/m Connectome protocol ({{M:crlb.Connectome_PGSE_A8.by_snr.50.median_relCRLB_pct.kappa_m:.0f}} %). The balanced LTE/STE/FEXI protocol reaches only {{M:criteria.C1.value_by_protocol.Clinical80_LTE_STE_FEXI:.0f}} %.
  - At SNR 80 (§3), or by pooling about 3 voxels or an ROI, the optimized design reaches ≈ 30 % on κ_m.
- **C2 passes for both candidates, but marginally under T2 mismatch.**
  - Spurious κ_m at zero exchange is ≥ 3× lower than with clinical PGSE for both, clean and with compartment-T2 mismatch.
  - Under T2 mismatch the margin is small: {{M:criteria.C2.ratio_t2_by_protocol.Clinical80_LTE_STE_FEXI:.2f}}× for LTE/STE/FEXI and {{M:criteria.C2.ratio_t2_by_protocol.Clinical80_Optimized:.2f}}× for Optimized.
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
- Points: {{M:data.n_points}} parameter points, {{M:data.n_sobol_points}} of them Sobol.
- Encodings: {{M:data.n_columns}} encoding columns.
- Run: QC {{M:surrogate.qc_status}}, {{M:surrogate.audit.runtime_gpu_hours:.1f}} A100 GPU-hours on Sol.
- Reproducibility: 136 points reproduced bit-identically on a second shard set.
- Monte Carlo noise: median SE {{M:surrogate.audit.mc_se.median_in_sigma_vol:.3f}} σ_vol; p95 {{M:surrogate.audit.mc_se.p95_in_sigma_vol:.3f}} σ_vol.
  - σ_vol is the per-volume clinical noise at SNR 50.
- Equilibrium occupancy: binomial |z| max {{M:surrogate.audit.equilibrium_binomial.max_abs_z:.2f}}. {{M:surrogate.audit.equilibrium_binomial.n_points_over_bonferroni}} of 1088 points exceed the Bonferroni threshold; roughly 54 are expected by chance.
- Drift: max {{M:surrogate.audit.equilibrium_binomial.max_abs_drift_per_100ms:.4f}} per 100 ms.
- Independent replicates: {{M:surrogate.audit.replicate_qc.n}} points, z-score SD {{M:surrogate.audit.replicate_qc.z_std:.2f}} (ideal 1).

**Surrogate.**
- Representation: noise-whitened PCA, with one ARD-RBF Gaussian process per retained component.
- Rank: {{M:surrogate.pca_rank}} components.
  - Rule: {{M:surrogate.pca.rank_rule}}.
  - Noise variance per PC is measured from 16 independent ensembles and checked on 64 seed-independent replicates: replicate/ensemble variance ratio {{M:surrogate.pca.replicate_over_ensemble_ratio_mean_first_rank:.2f}} over the retained PCs and {{M:surrogate.replicate_over_ensemble_ratio_mean_all:.2f}} over all PCs.
  - Truncation residual at rank 35: median {{M:surrogate.pca.truncation_residual_in_sigma_vol.35.median:.4f}} σ_vol; p95 {{M:surrogate.pca.truncation_residual_in_sigma_vol.35.p95:.3f}} σ_vol.

**Out-of-sample accuracy.**

| Test | Median \|ΔS\| | p95 \|ΔS\| | Max \|ΔS\| |
|---|---|---|---|
| 5-fold CV on Sobol points | {{M:surrogate.cv.median_abs_dS_over_sigma_vol:.3f}} σ_vol | {{M:surrogate.cv.p95_abs_dS_over_sigma_vol:.3f}} σ_vol | {{M:surrogate.cv.max_abs_dS_over_sigma_vol:.2f}} σ_vol |
| {{M:surrogate.benchmarks.n}} held-out benchmarks (free water excluded) | {{M:surrogate.benchmarks.median_abs_dS_over_sigma_vol:.3f}} σ_vol | {{M:surrogate.benchmarks.p95_abs_dS_over_sigma_vol:.3f}} σ_vol | — |

The surrogate's error is about the same size as the Monte Carlo noise. It is 1–2 orders of magnitude below the acquisition noise.

**Jacobian.** The 1088 points carry an exact likelihood-ratio (score-function) estimate of ∂S/∂κ, added by the amendment.
- Analytic Jacobian vs finite differences on the surrogate: max relative error {{M:surrogate.jacobian.own_fd.max_rel_err:.1e}}.
- Surrogate ∂S/∂κ vs score estimate ({{M:surrogate.jacobian.vs_score.n_points}} points with κ > 0): median |z| {{M:surrogate.jacobian.vs_score.median_abs_z:.2f}} in score-SE units. The per-point Fisher κ-information ratio, surrogate/score, has median {{M:surrogate.jacobian.vs_score.fisher_kappa_ratio_median:.3f}}.
  - The surrogate carries all the κ information the Monte Carlo contains, unbiased.
  - Its residual per-column scatter of ~1.5 SE is the GP smoothing the raw MC noise.
- Wide-stencil common-random-number finite differences ({{M:surrogate.jacobian.crn_stencil.n}} points, Δκ = ±0.005, σ_m units): score vs FD median |z| {{M:surrogate.jacobian.crn_stencil.score_vs_fd_median_of_median_abs_z:.2f}}; surrogate vs FD median |z| {{M:surrogate.jacobian.crn_stencil.surrogate_vs_fd_median_of_median_abs_z:.2f}}.

**Noise model and protocols.**
- 3T noise: T2 = 75 ms, T1 = 1300 ms, SNR_b0 = 50 at TE 70 ms.
  - Spin echo: {{M:data.noise_model.spin_echo}}.
  - Stimulated echo: {{M:data.noise_model.stimulated_echo}}.
- Each protocol has {{M:data.n_volumes_per_protocol}} volumes, with equal time per protocol.
  - (a) Connectome_PGSE_A8: 300 mT/m reference.
  - (b) Clinical80_PGSE: 5 (δ, Δ) × 6 b ≤ 3000, each at its own minimum TE.
  - (c) Clinical80_LTE_STE_FEXI: balanced half B-tensor / half FEXI.
  - (d) Clinical80_Optimized: a Ds-optimal allocation for (φ_soma, κ_m) over every 80 mT/m row.
    - Objective: S0-marginalised log det, averaged over 256 design points. The other 768 Sobol points are held out and reproduce the design-point medians.
    - Result: {{M:data.design_d_family_volumes.PGSE_Clinical80}} PGSE, {{M:data.design_d_family_volumes.STE}} STE, {{M:data.design_d_family_volumes.FEXI_filtered}} filtered FEXI, {{M:data.design_d_family_volumes.LTE}} LTE and {{M:data.design_d_family_volumes.b0}} b0 volumes.

## 3. Precision: S0-marginalised CRLB (C1)

Median relCRLB (%) over the 1024 Sobol points at SNR 50:
- `median_relevant`: the subset with κ ≥ 0.01 and 0.1 ≤ φ ≤ 0.9.
- `median_heldout`: the 768 points not used to design (d).

{{TABLE:crlb_summary}}

Median corr(φ_soma, κ_m) of the CRLB covariance:

| Protocol | corr |
|---|---|
| Connectome_PGSE_A8 | {{M:crlb.Connectome_PGSE_A8.corr_phi_kappa.median:+.2f}} |
| Clinical80_PGSE | {{M:crlb.Clinical80_PGSE.corr_phi_kappa.median:+.2f}} |
| Clinical80_LTE_STE_FEXI | {{M:crlb.Clinical80_LTE_STE_FEXI.corr_phi_kappa.median:+.2f}} |
| Clinical80_Optimized | {{M:crlb.Clinical80_Optimized.corr_phi_kappa.median:+.2f}} |

Median CRLB SD of k_ne (s⁻¹):

| Protocol | SD k_ne |
|---|---|
| Connectome_PGSE_A8 | {{M:crlb.Connectome_PGSE_A8.median_sd_k_ne_per_s:.0f}} |
| Clinical80_PGSE | {{M:crlb.Clinical80_PGSE.median_sd_k_ne_per_s:.0f}} |
| Clinical80_LTE_STE_FEXI | {{M:crlb.Clinical80_LTE_STE_FEXI.median_sd_k_ne_per_s:.0f}} |
| Clinical80_Optimized | {{M:crlb.Clinical80_Optimized.median_sd_k_ne_per_s:.0f}} |

At SNR 80, median relCRLB (κ_m / φ_soma):

| Protocol | κ_m | φ_soma |
|---|---|---|
| Clinical80_Optimized | {{M:crlb.Clinical80_Optimized.by_snr.80.median_relCRLB_pct.kappa_m:.0f}} % | {{M:crlb.Clinical80_Optimized.by_snr.80.median_relCRLB_pct.phi_soma:.0f}} % |
| Connectome_PGSE_A8 | {{M:crlb.Connectome_PGSE_A8.by_snr.80.median_relCRLB_pct.kappa_m:.0f}} % | {{M:crlb.Connectome_PGSE_A8.by_snr.80.median_relCRLB_pct.phi_soma:.0f}} % |

**Reading.**
- Optimizing the 80 mT/m acquisition halves the clinical-PGSE uncertainty on κ_m and φ_soma. Its precision is comparable to the 300 mT/m Connectome protocol (κ_m slightly worse, φ_soma slightly better), but it does not reach the 30 % target at SNR 50.
- The balanced LTE/STE/FEXI protocol (c) gains much less. The joint-information gain comes from STE plus PGSE, not from FEXI: the Ds-optimal design keeps only {{M:data.design_d_family_volumes.FEXI_filtered}} filtered-FEXI volumes.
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
- **Deep WM, Optimized design:** κ_m = {{M:recovery.by_protocol.Clinical80_Optimized.deep_WM.kappa_m.median_post_mean:.4f}} (truth 0.010, RMSE {{M:recovery.by_protocol.Clinical80_Optimized.deep_WM.kappa_m.rmse_post_mean:.4f}}) and φ_soma = {{M:recovery.by_protocol.Clinical80_Optimized.deep_WM.phi_soma.median_post_mean:.3f}} (truth 0.03).
  - Clinical PGSE in the same tissue: κ_m = {{M:recovery.by_protocol.Clinical80_PGSE.deep_WM.kappa_m.median_post_mean:.4f}} and φ_soma = {{M:recovery.by_protocol.Clinical80_PGSE.deep_WM.phi_soma.median_post_mean:.3f}}.
  - That is a prior-dominated answer; its 90 % CI coverage is {{M:recovery.by_protocol.Clinical80_PGSE.deep_WM.kappa_m.coverage_90:.2f}} for κ_m.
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

{{TABLE:specificity}}

**Truths.** Each archetype is re-simulated with κ_m = 0; the other parameters are unchanged.
- `clean`: the Monte Carlo signal itself.
- `T2`: the same noise draws plus the exact no-exchange compartment-T2 perturbation (soma 80, neurite 65, ECS 100 ms vs the 75 ms assumed by the model).

**Measures.**
- `fp_rate_post_median_gt_45`: the posterior median exceeds the legacy k_ne = 45 s⁻¹.
- `fp_rate_ci_excludes_detect`: the 90 % CI excludes κ_m ≤ 0.0025 (k_ne 10 s⁻¹), meaning exchange is "detected".

**Findings.**
- **The legacy false positive is not reproduced at its full size.** No protocol produces a median posterior k_ne near 45 s⁻¹, even under T2 mismatch.
  - The worst case is clinical PGSE in deep WM with T2 mismatch: median {{M:specificity.T2.Clinical80_PGSE.deep_WM.median_post_mean_k_ne_per_s:.1f}} s⁻¹.
  - In that case {{M:specificity.T2.Clinical80_PGSE.deep_WM.fp_rate_ci_excludes_detect:.3f}} of realisations falsely detect exchange, and {{M:specificity.T2.Clinical80_PGSE.deep_WM.fp_rate_post_median_gt_45:.3f}} have a posterior median above 45 s⁻¹.
  - Connectome PGSE behaves similarly in deep WM with T2 mismatch: {{M:specificity.T2.Connectome_PGSE_A8.deep_WM.fp_rate_ci_excludes_detect:.3f}} false detections.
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
- **Optimized in glioma core.** T2 mismatch shifts κ_m by {{M:t2.bias.Clinical80_Optimized.glioma_core.kappa_m.shift_post_mean:+.4f}}, with coverage {{M:t2.bias.Clinical80_Optimized.glioma_core.kappa_m.coverage_90_t2:.2f}}.
  - The design's narrow information about κ_m makes it the most precise protocol and also the least forgiving of misspecification.
- **Implication.** Any multi-TE clinical design must either:
  - fit compartment T2s, for example with a TE-diverse b = 0 / low-b block, as nuisance parameters; or
  - be TE-matched across rows. That costs SNR, and the design should be re-optimised with T2 as a nuisance parameter.
- This perturbation is exact at κ_m = 0 and an upper bound for κ_m > 0, because exchange averages the compartment T2s.

**Explicit-3D packed geometry vs the boundary-hit effective medium** (16 geometries, fig4b–c, table A3).
- The explicit-3D signal is systematically higher. The mean per-family offset is 0.74–0.77 σ_vol for PGSE and B-tensor, and 0.13 σ_vol for FEXI. The effective-medium ECS under-predicts hindrance.
- Noise-free MAP shifts when the explicit-3D signal is fitted with the boundary-hit model:
  - v_i: +{{M:explicit3d.bias.Clinical80_PGSE.v_i.median_shift:.3f}} for clinical PGSE, +{{M:explicit3d.bias.Clinical80_Optimized.v_i.median_shift:.3f}} for Optimized.
  - D_i: up to +{{M:explicit3d.bias.Clinical80_Optimized.D_i.median_shift:.2f}} µm²/ms for Optimized.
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

{{TABLE:recovery_summary}}

### A2. Compartment-T2 shift of the posterior mean

{{TABLE:t2_bias}}

### A3. Explicit-3D minus boundary-hit twin, noise-free MAP shift (median over 16 geometries)

{{TABLE:explicit3d_bias}}

### A4. Archetype relCRLB (%), SNR 50

{{TABLE:crlb_archetypes}}

### A5. CRLB summary at all SNRs

{{TABLE:crlb_summary_all}}

### A6. Surrogate validation metrics

{{TABLE:surrogate_validation}}

### Reproduce

```
python -m analysis.neuropil_waveform_pilot.stage2.01_validate_and_surrogate
python -m analysis.neuropil_waveform_pilot.stage2.02_protocol_fisher
python -m analysis.neuropil_waveform_pilot.stage2.03_recovery_and_bias
python -m analysis.neuropil_waveform_pilot.stage2.04_figures_and_report
python -m analysis.neuropil_waveform_pilot.stage2.05_verify
```
