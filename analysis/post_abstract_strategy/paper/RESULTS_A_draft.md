# Results, subsections 3.1 to 3.6 (draft A)

Draft built only from repository files. Every number carries a source tag (A1 to A44) that points to `SOURCES_results_A.md`. `[RE-AUDIT]` marks a number taken from the submitted abstract or its Table 1; the memo (section 7.7) says these need a re-audit before publication. `[TO VERIFY]` marks a gap. Unless stated, the data are CDMD: 14 subjects, delta 8 ms, Delta 19 and 49 ms.

## 3.1 Signal falls with diffusion time in grey matter

We compared the signal at the two diffusion times, without a library fit. In grey matter, S(Δ49)/S(Δ19) was 0.96–0.97 at b = 2300 s/mm² [A1] [RE-AUDIT] and 0.88–0.92 at b = 4250 s/mm² [A2] [RE-AUDIT]. In white matter it was 0.99–1.00 [A3] [RE-AUDIT]. The Δ19 signal was interpolated (PCHIP, log space) between neighbouring Δ19 shells. The abstract gives these as ranges and does not say whether they span subjects or regions. The audit reproduces them as ratios of region means [TO VERIFY: subject-level ratio file not located]. The lower ratio at the longer diffusion time is consistent with exchange. This check does not separate exchange from other causes.

## 3.2 One diffusion time leaves cell density and volume weakly determined

Table 1 gives the posterior SD/mean and the test–retest wCV for each protocol.

**Table 1.** Posterior SD/mean (%) and test–retest wCV (%) by protocol. SD/mean: median over five GM regions and 14 subjects [A4–A6, RE-AUDIT]. wCV: median over five GM regions, seven test–retest pairs [A7–A9, RE-AUDIT].

| Quantity | Δ19 (3) | Δ19 (5) | Δ49 (3) | Δ49 (4) | Mixed A (3) | Mixed B (3) | All 9 |
|---|---|---|---|---|---|---|---|
| ρ SD/mean | 81 | 73 | 96 | 86 | 41 | 41 | 13 |
| V SD/mean | 62 | 62 | 115 | 110 | 29 | 26 | 13 |
| k_io SD/mean | 50 | 44 | 43 | 30 | 36 | 38 | 20 |
| ρ wCV | 2.4 | 3.8 | 1.0 | 1.5 | 4.8 | 2.9 | 4.6 |
| V wCV | 3.0 | 4.2 | 1.7 | 5.7 | 3.1 | 2.5 | 3.4 |
| k_io wCV | 1.0 | 3.0 | 2.4 | 1.7 | 4.2 | 2.8 | 5.1 |

With Δ19 alone, median ρ SD/mean was 81% and V SD/mean was 62% [A4, A5] [RE-AUDIT]. With Δ49 alone they were 96% and 115% [A4, A5] [RE-AUDIT]. Across regions the abstract gives 69–101% for ρ and 57–130% for V at one Δ [A10] [RE-AUDIT]. Single-Δ ρ estimates were 1.0–2.9 times the nine-shell value [A14] [RE-AUDIT]. Five Δ19 shells changed these little: ρ 73% and V 62% [A4, A5] [RE-AUDIT]. Three shells over two Δ gave ρ 41% and 41%, and V 29% and 26% [A4, A5] [RE-AUDIT]. Nine shells gave ρ 13% and V 13% [A4, A5] [RE-AUDIT].

The lowest wCV for ρ (1.0%, Δ49 three shells) belongs to the protocol with the widest posterior (96%) [A7, A4] [RE-AUDIT]. Nine shells gave ρ wCV 4.6% and k_io wCV 5.1% [A7, A9] [RE-AUDIT]. We read this as repeatability without identifiability.

## 3.3 The second diffusion time resolves size versus count

Table 2 gives profile-likelihood 95% sets, which use no prior.

**Table 2.** Profile-likelihood 95% identified sets (χ² 3.84, σ_m), in decades, as the range over the five GM regions. Ratio column: posterior SD over prior SD for ln(ρ/V), range over regions. Sources A16–A18. These values come from the 2 November audit, which predates the 2× ρ/V refit [TO VERIFY].

| Protocol | ρ | V | ln(ρ/V) SD/prior |
|---|---|---|---|
| Δ19 (3) | 1.21–1.46 | 1.19–1.55 | 0.34–0.37 |
| Δ19 (5) | 1.15–1.40 | 1.11–1.43 | 0.31–0.35 |
| Δ49 (3) | 1.71–2.00 | 1.67–2.22 | 0.50–0.61 |
| Δ49 (4) | 1.45–1.98 | 1.45–2.19 | 0.44–0.58 |
| Mixed A (3) | 0.26–0.51 | 0.27–0.53 | 0.09–0.16 |
| Mixed B (3) | 0.26–0.59 | 0.24–0.51 | 0.09–0.18 |
| All 9 | 0.12–0.23 | 0.10–0.21 | 0.04–0.08 |

With one Δ the ρ set spans 1.2 to 2.0 decades. With three shells over two Δ it spans 0.26 to 0.59 decades, and with nine shells 0.12 to 0.23 decades [A16]. V gives the same ordering [A17]. The gain lies along ln(ρ/V). Single-Δ arms give posterior/prior SD in ln(ρ/V) of 0.31–0.61, mixed three-shell arms give 0.09–0.18, and nine shells give 0.04–0.08 [A18]. The packing fraction v_i did not improve at three shells. Its posterior/prior SD in ln v_i was 0.32–0.69 for single-Δ arms and 0.30–0.76 for mixed arms [A19]. Only nine shells narrowed it, to 5–8% relative SD [A20].

Single-Δ posteriors are not flat. The 90% interval of log10 ρ spans 0.9–1.7 decades [A21]. The memo gives the prior width as 2.7 decades [TO VERIFY]. With a calibrated likelihood in simulation (40 on-grid truths, 150 replicates each), the mixed advantage grew to about 6–9× [A22].

Equal volume budgets did not change the ranking. A short-TE bonus for Δ19 (an assumed gain, not measured) still left mixed ρ width 3.6–4.3× narrower than the best single-Δ arm [A23].

## 3.4 The advantage survives nuisance parameters (one subject)

We refitted one CDMD subject (sub-002, real-valued data, 600 grey-matter voxels) under three tiers. T0 fixes the amplitude at 1 and the diffusivity scale α at 1. T1 frees the amplitude. T2 frees both the amplitude and α.

**Table 3.** Posterior SD/mean for ρ and V, sub-002, 600 grey-matter voxels, σ_m likelihood, median over voxels. Two decimals, rounded from the three-decimal log values [A24, A25]. Not an abstract number. Source rows: `run_sub-002.log` section D; `agent_reports/X2_one_subject_digest.md` lines 63–72.

| Protocol (shells) | ρ T0 | ρ T1 | ρ T2 | V T0 | V T1 | V T2 |
|---|---|---|---|---|---|---|
| Δ19 (3) | 0.80 | 0.81 | 0.89 | 0.63 | 0.63 | 0.79 |
| Δ49 (3) | 0.96 | 0.96 | 1.16 | 1.10 | 1.11 | 1.24 |
| Mixed A (3) | 0.37 | 0.51 | 0.70 | 0.27 | 0.30 | 0.46 |
| Mixed B (3) | 0.37 | 0.42 | 0.63 | 0.24 | 0.24 | 0.39 |
| Δ19 (5) | 0.72 | 0.73 | 0.84 | 0.63 | 0.64 | 0.79 |
| Δ49 (4) | 0.85 | 0.85 | 1.02 | 1.05 | 1.06 | 1.17 |
| Mixed (4) | 0.19 | 0.25 | 0.34 | 0.22 | 0.24 | 0.34 |
| Mixed (5a) | 0.19 | 0.24 | 0.34 | 0.19 | 0.19 | 0.33 |
| Mixed (5b) | 0.17 | 0.22 | 0.28 | 0.15 | 0.17 | 0.31 |
| All 9 | 0.13 | 0.18 | 0.24 | 0.12 | 0.13 | 0.30 |

At three shells the ratio of the mean of the two single-Δ arms to the mean of the two mixed arms was 2.38 (T0), 1.92 (T1) and 1.55 (T2) for ρ. For V it was 3.44, 3.24 and 2.38 [A26]. The smallest of these averaged ratios is 1.55 [A26]; the least favourable single pairing in Table 3 (Δ19 three shells against Mixed A, T2) gives 0.89/0.70 = 1.28 for ρ (derived; found by the consistency check, report F4). With the thermal-plus-discrepancy likelihood, the ρ ratios ranged from 2.79 to 7.78 and the V ratios from 2.45 to 6.92 [A26].

Under T2 the diffusivity scale had a posterior mean of 0.75–0.82 (σ_m) and 0.74–0.82 (thermal-plus-discrepancy), with posterior SD 0.17–0.19 [A27]. The memo reports that its posterior is essentially its prior on a flat 0.5–1.1 grid [memo section 12.1]. The scale is therefore not identified in this subject. The CSF apparent diffusivity was 3.18 and 3.20 µm²/ms at Δ19 and Δ49 [A29]. So a scale below 1 in tissue is not a b-calibration error. Across the 14 subjects the free amplitude was 1.11 ± 0.06 (class-median fits; `work/cdmd_between_subject_spread.log`, amplitude column, lines 22–35: mean 1.111, SD 0.064; located by the consistency check, report F4).

## 3.5 The library does not fit at the thermal noise level

The fixed misfit tolerance was σ_m = 0.0109 [A30]. The measured full-average noise was 0.0039–0.0048 for 64-direction shells and 0.0065–0.0071 for 32-direction shells, with RMS 0.0050 [A31]. So σ_m is 2.2 times the measured noise [A32]. The nine-shell χ²_min was 18–37, and 23.6 in cortex, at σ_m [A33].

In sub-002 the median nine-shell χ² at thermal noise was 30.8, with regional medians from 19.8 to 43.7 [A35]. Every regional median exceeds 9, the number of shells, which is the expected χ² for an adequate fit with known noise. The replicable residual per shell had SD 0.0031–0.0138, which is 0.74–2.97 times the thermal SD of 0.0038–0.0062 [A34]. It was largest at Δ19 b = 1500 and Δ49 b = 9850 s/mm² [A34].

The residuals are structured in b. Across 14 subjects, the Δ19 block sat below the Δ49 block in every region, by 0.08–0.30 σ_m, a difference the memo traces to the single Δ49 b = 9850 shell [A38]. The single-Δ fits are also misfit. The Δ49 four-shell χ² of 6.6 on 1 degree of freedom is rejected at 5% (p ≈ 0.01, derived). The Δ19 five-shell χ² of 4.4 on 2 degrees of freedom is not (p ≈ 0.11, derived) [A36]. The widths in this paper are therefore misfit-tolerance widths, not thermal-noise uncertainties.

## 3.6 What the exchange rate absorbs

At the fitted grey-matter geometry (ρ = 1.12, V = 0.82), the library predicts S(Δ49)/S(Δ19) = 2.01 at b = 4250 s/mm² with k_io = 0 [A39]. The memo rounds this to 2.0. The predicted ratio is 1.0 at k_io ≈ 50 s⁻¹ and 0.90 at k_io ≈ 62 s⁻¹ [A40]. The data show 0.88–0.92 [A2] [RE-AUDIT]. About 50 s⁻¹ of the rate therefore cancels the predicted restriction rise. The remaining 12 s⁻¹ (62 − 50, derived) produces the observed drop [A41]. About 80% of the fitted rate offsets restriction (50/62 = 0.81, derived) [A42].

The Δ19-only k_io was 1.6–2.0 times the nine-shell value in deep grey matter [A12] [RE-AUDIT]. At the nine-shell geometry, Δ19-only and Δ49-only fits give k_io within 0.2–1.1% (Δ19) and 0.1–0.7% (Δ49) of the nine-shell value [A43]. In simulation with model-generated data, Δ19 posterior means overshoot the true k_io by 20–24 s⁻¹, and Δ49 by 0.6–1.0 s⁻¹ [A44]. We read the Δ19 excess as an estimator bias of the posterior mean, not as Δ-dependent exchange.

## Numbers I could not source

1. Amplitude 1.11 ± 0.06 across 14 subjects (memo section 12.1, lines 920–921). No file with the 14-subject values was found. The probe file gives only cortical 1.13 for one configuration [TO VERIFY].
2. The restriction arithmetic script or log. `analysis/post_abstract_strategy/probes/outputs/` contains only the amplitude and D₀ probe logs. The 2.01, 1.0 at 50, and 0.90 at 62 values come from agent report R3, which cites `outputs/crossmodel.md`. I did not open that file [TO VERIFY].
3. Prior width of 2.7 decades for ρ (FINDINGS line 116 only) [TO VERIFY].
4. Whether the 14-subject model-free ratio range in the abstract is over subjects or regions [TO VERIFY].
5. The per-protocol cells of the submitted abstract's Table 1. The submitted text file has no table body, so I took the cells from `table1_relsd_rhoV2x.csv`. I did not check them against the submitted .docx [TO VERIFY].
6. The 3.6–4.3× cost figure: taken from FINDINGS, not rechecked in `c1_cost_summary.csv` [A23].
7. The calibrated 6–9× figure: taken from FINDINGS, not rechecked in its simulation output [A22].

## Disagreements between files

1. Single-Δ ρ SD/mean range: the abstract gives 69–101% [A10]; FINDINGS line 10 says 68–102%.
2. Mixed ρ ratio: the abstract gives 0.94–1.28; the audit's ratio of cohort medians gives 0.9323–1.283 [audit_values.csv line 173], i.e. 0.93–1.28 (see A14).
3. Nine-shell wCV: the rhoV2x Table 1 gives ρ 4.6% and k_io 5.1% [A7, A9]; the audit's table gives 4.5% and 5.2% from the pre-refit `table1_retest_medians.csv` [audit_values.csv lines 79 and 72].
4. Mixed ln(ρ/V) SD/prior: FINDINGS line 110 says 0.09–0.19; the CSV gives 0.09–0.18 (A4 maximum 0.184). Table 2 uses 0.18.
5. FINDINGS line 34 calls the Δ19 five-shell χ² of 4.4 on 2 dof a rejection. At 2 dof that is p ≈ 0.11. I report it as not rejected at 5% [A36].
6. Thermal-plus-discrepancy ratios: memo section 12.1 gives ρ 2.8–5.6 and V 2.5–5.9. The X2 table gives ρ 2.79–7.78 and V 2.45–6.92 across all four ratios [A26]. I use the X2 range.
7. Memo ρ ratio at three shells, T2: memo "1.6", X2 "1.55". I quote 1.55 [A26].
8. The memo's "the data show 0.90" is the library value at k_io ≈ 62 [A40]. The data band is 0.88–0.92 [A2].
9. Provenance: the prior-free sets (Table 2) and the coordinate CSV come from the 2 November audit, before the 2× refit that produced the abstract numbers (memo section 7.7).
