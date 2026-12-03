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
