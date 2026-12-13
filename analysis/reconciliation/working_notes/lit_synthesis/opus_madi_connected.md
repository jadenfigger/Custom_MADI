# Opus × MADI: final report against the full-text corpus

Inputs: `_board/4_final/final_report.md` and `docs/literature/master_distilled.md` (LIT-SCHEMA-v1.0). Author-proven claims (§§1–8 of each record) are cited by `paper_id`/`QF`/`DO_NOT_CLAIM`. Project connections are labelled **[link]**. Rate hygiene used throughout: MADI `k_io` is one-way. NEXI/SMEX `t_ex` is two-way, so `k_io = (1−f)/t_ex` (`mezzano_2026_cdmd_gm_benchmark` §2; `chan_2025_nexi_500mtm_c2` DO_NOT_CLAIM-01). FEXI/DEXSY AXR ≈ `k_io/v_o` (`kiselev_li_2026_fexi_neurons` DO_NOT_CLAIM-04).

Coverage note: 1.4 MB is too large to read in one pass, so I read the corpus index and full or §§5–9 records for 18 directly relevant papers. Those were mezzano, kiselev_li, simsek, olesen, oliveira, jallais_2026, dong, chan, uhl_2025, williamson_2025, coelho_2022, chakwizira_2026, springer part1/part2, schlegel, mitra_halperin_1995, quinn and lee_hargreaves. I did not read the classical CRLB, FSE and EPG records closely.

---

## 1. Reality check

**Strengthened**
- **Paper M (timing separates size from count).** `mezzano_2026` QF-05 shows the same failure pattern for SANDI. Restricting to Δ=19 ms moves R_s from 24.77 to 9.49 µm. The single-Δ fit then predicts a signal *rise* at Δ=49, which inverts the measured decay. `jallais_2026` QF-01/QF-06 shows that the Δ range acts as a bandpass on `t_ex`. `olesen_2022_smex` §7 proves sign opposition: dS/dt ≥ 0 for Gaussian restriction and ≤ 0 for Kärger exchange. **[link]** That is the theoretical backbone of the convexity contrast C<0 (14/14 subjects) and the human ratio of 0.903.
- **Finalist 1 (repeatable but rank-reversed).** `coelho_2022_reproducibility_prior` QF-03 and DO_NOT_CLAIM-02 show that the smallest COV (~3%) belonged to the *least* identifiable parameter, through prior pull. **[link]** A1's 1.46% wCV is therefore a warning sign, not support. The niche is open: Mezzano DO_NOT_CLAIM-01 and Dong DO_NOT_CLAIM-06 did no repeatability analysis, and Jallais QF-08 checked only degeneracy rates in N=2.
- **Finalist 4 (averaging operator).** No GM paper crosses averaging order with estimator: Mezzano DO_NOT_CLAIM-01, Jallais DO_NOT_CLAIM-06, Dong §7. Two papers do show the hazard. `springer_2023_madi_part2` DO_NOT_CLAIM-02: in the caudate, the product of the regional ρ and V medians is 0.079, below the library floor of 0.5. `schlegel_2026` DO_NOT_CLAIM-02 shows the same problem. `jallais_2026` QF-06 shows a third operator, uncertainty thresholding: the cortical `t_ex` MAP mean falls from 46.3 to 5.5 ms as filtering tightens.

**Narrowed or conditional**
- **Finalist 3 (k_min).** `williamson_2025_passive_bilayer_exchange` DO_NOT_CLAIM-01/02 overturns the active-water-cycling interpretation: ouabain lowers AXR through osmotic reweighting. A positive k_min therefore bounds passive bilayer, surface-to-volume and geometric exchange together, never pump activity. `simsek_2026_spines_sde` QF-08 adds that converting k to P through smooth-shaft S/V overestimates permeability by 24–60%.
- **Paper M's widths and the 69 s⁻¹ cortical rate.** Noise handling alone moves `t_ex` 1.5–2.2× (`mezzano` QF-03, DO_NOT_CLAIM-04; `chan` QF-02: 2.67× falls to 1.54× with Rician-mean correction). `oliveira_2026` QF-03 finds +53 to +81% `t_ex` bias at SNR 50. Any absolute rate comparison has to state real versus magnitude data and the noise model.
- **Using TE/T₂ to explain the human shift.** Every GM model in the corpus assumes equal T₂ (Mezzano §3, Dong DO_NOT_CLAIM-07). The confound is real but unresolved everywhere. `chan` §7 lists TE 54 versus 68 ms as an *unresolved* contributor.

**Partly scooped or contradicted**
- **"Impermeable geometry produces apparent exchange."** This is scooped for SDE. `simsek_2026` QF-05/QF-06 shows NEXI k_ex of 0.01–0.1 ms⁻¹ at ξ=0, with a nonzero intercept that rises with spine fraction. `chakwizira_2026_spines_dde_fwf` QF-03 reports SDE K(t) up to 200 s⁻¹ with no membrane crossing. Kiselev & Li QF-03 cover FEXI. What remains open is **connected soma–arbor cells under SDE**: Kiselev DO_NOT_CLAIM-02 calls this untested, Şimşek has no somas, and Oliveira's somas are disconnected.
- **Human cross-scanner transfer (Finalist 2's human leg).** `chan_2025` QF-02 already ran a *paired, same-subject, same-hardware* protocol swap. Our CDMD/C2 comparison is unpaired, uses signal-selected masks and changes scanner, TE and cohort together. Chan's design dominates ours.
- **The rat FSE sign reversal.** `lee_hargreaves_2022_dw_fse_phase` §7 already gives the mechanism: non-CPMG phase errors from eddy currents redistribute signal along phase encode, even in a static phantom (DO_NOT_CLAIM-03).
- **Contradicted author inference.** `springer_2023_madi_part2` §7 MODEL_CONDITIONAL says, by inference and without proof, that cortical V≈6 pL integrates soma plus processes through the well-mixed condition. **[link]** Finalist 2's arbor series contradicts this. True volume went from 1.107 to 3.934 pL while fitted V went from 0.697 to 0.428 pL. Separately, `mitra_halperin_1995` DO_NOT_CLAIM-01/02 shows that the finite-δ shrinkage theorem holds only for convex pores, so arbors are theoretically uncharted.

---

## 2. Three high-impact hypotheses

### H1. Soma–arbor geometry cannot reproduce the human diffusion-time decline; only spine-scale compartments or membrane flux can

**Claim.** Under CDMD SDE (δ=8 ms, Δ=19/49 ms), every impermeable connected soma–arbor cell yields ratio >1 and C>0. Producing the human signature (ratio <1, C<0) requires either (a) a fast geometric compartment at spine scale, with a volume fraction we would bound, or (b) κ>0. This would falsify, for whole neurons, the Kiselev–Li hypothesis that geometric exchange explains fast SDE cortical `t_ex`.

**Literature friction.** Four results disagree with no adjudicating test:
- `kiselev_li_2026` (§7 MODEL_CONDITIONAL bullet 3; DO_NOT_CLAIM-02) proposes geometric exchange for SDE `t_ex`≈13 ms but did not simulate SDE.
- `oliveira_2026` QF-05 finds that 10% impermeable somas flip the signal to restriction-dominated and break NEXI.
- `simsek_2026` QF-06 and `chakwizira_2026` QF-03 show that impermeable *spines* do produce exchange-like SDE decay.
- `olesen` §7 gives the sign theorem.

So soma restriction pushes toward a rise, spines push toward a decline, and nobody has put both in one connected cell, scored against human signals rather than fitted rates.

**Anchor.** All 32 saved production null signals have ratio ≥1.031 and C ≥ +0.00995. Opening a neck lowers the ratio (1.530→1.476 thick; 1.533→1.502 thin) but does not cross 1. The human cortex ratio is 0.903. Three things are missing: spines, a flux-calibrated permeability twin, and fine-step convergence at L10/L160 (G9 failed).

**Reviewer #2.**
- "Şimşek already showed this." Rebuttal: Şimşek has no soma, no human data and no joint-signal test.
- "Your cells inherit SWC soma inflation." Kiselev QF-01 reports soma fractions of 71–81%, against roughly ⅔ in real cortex, and DO_NOT_CLAIM-06 reports SWC volumes 3–4× too small.
- **Traps:**
  - Kiselev DO_NOT_CLAIM-03: never call a geometric rate permeability.
  - Williamson DO_NOT_CLAIM-01: a positive κ is not pump activity.
  - Chakwizira DO_NOT_CLAIM-02: their k of 25/50 s⁻¹ is two-way, so k_io is 5/10 s⁻¹ at f_in=0.8.

### H2. Repeatability certifies the prior, not the tissue: single-Δ exchange rates are reproducible and still invert subject order

**Claim.** In synthetic cohorts with known rates, the single-Δ CDMD estimator (A1) keeps wCV below 2% while its correlation with true `k_io` is ≤0. It inverts or flattens ranks, not just shrinks them. The pattern carries over to NEXI/SMEX fitted to single-Δ data. This would undercut test–retest qualification of exchange biomarkers for cohort and group studies.

**Literature friction.**
- `coelho_2022` QF-03 shows the variance–bias trade only for WM diffusivities and makes no ranking claim (DO_NOT_CLAIM-04: no GM, no exchange).
- `uhl_2025_reduced_nexi_c2` QF-05 has the closest overlap: the "Heuristic Corner" protocol had *lower* `t_ex` wsCV (8.4% versus 10.9%) yet was biased and unstable. That is a hint, but it involves no ranks and no truth.
- `quinn_2023_sloppy_information_geometry` §7 supplies the mechanism: hyperribbon collapse onto boundary submodels.
- Neither CDMD GM paper (Mezzano, Dong) measured repeatability.

**Anchor.** In cortex, A1–A8 gives Pearson −0.921 and Spearman −0.952. The cross-visit check (A1 visit 1 against A8 visit 2) gives −0.856/−0.962. The weak direction lies 2.95° from constant packing. What we lack is a **truth reference** (final report §5 check 5) and a continuous-model replication.

**Reviewer #2.**
- "A8 is also a fit, and n=14."
- "Prior shrinkage is textbook." Rebuttal: shrinkage pulls toward a constant, while inversion requires a signed cross-talk derivative ∂k̂/∂ρ < 0.
- **Traps:**
  - Coelho DO_NOT_CLAIM-01: do not attribute the S_ij Jacobian to that paper.
  - Quinn DO_NOT_CLAIM-03: do not call a ridge "structurally unidentifiable".
  - Jallais DO_NOT_CLAIM-05: posterior IQR divided by prior width is not relative error.

### H3. MADI's "cell volume" measures local confinement under finite δ, not cell size, so V-driven biology needs re-reading

**Claim.** For non-convex connected cells, fitted V falls as true V grows because finite-δ centre-of-mass averaging scales with the local confinement length, not the cell's extent. V at fixed local composition is set by process caliber and δ, so fitted V is not monotone in cell size.

**Literature friction.**
- `springer_2023_madi_part2` QF-08 and §7 MODEL_CONDITIONAL read 6 pL as an integrated soma plus processes.
- `schlegel_2026` QF-02 rests its tumor `k_io·V` contrast (10.5 versus 21.7, p<0.001) mainly on V (0.46 versus 2.00 pL), while `k_io` itself changed only +17% (not significant).
- `mitra_halperin_1995` DO_NOT_CLAIM-01/02 says the convex-pore shrinkage rule cannot be extended to branched cells, so the direction of the bias in arbors is an open theoretical question.

**Anchor.**
- From L10 to L160, the log–log slope of fitted against true volume is −0.361 at CDMD timings and −0.680 at C2 timings.
- Forcing fitted V within 1.25× of truth raises loss from 1.23 to 300.6.
- The process water share rises from 18% to 77%. This is the confound.

What is missing:
- the matched-composition redistribution test (final report §4 row 4);
- the L10/L160 fine-step check;
- a sphere recovery that passes (R4–R6 failed).

**Reviewer #2.**
- "This is fraction redistribution, not size." That is why matched water fractions are essential.
- "Schlegel's ρ correlates with histology (R²=0.40)." Yes, but the slope is 1.73 (DO_NOT_CLAIM-04), and V has never been validated.
- **Traps:**
  - Springer part 2 DO_NOT_CLAIM-03: V was never claimed to be soma-only.
  - Kiselev DO_NOT_CLAIM-06: compute true volume from meshes, not SWC metadata.
  - Mitra–Halperin DO_NOT_CLAIM-01: do not assert a monotone δ rule.

---

## 3. Repo archaeology and minimum killer tests

**Part A: hunt list for a cheap search agent**
1. **True-volume provenance in `analysis/connected_cell_validation/stage2/` and `ccv/`.** Is "true V" mesh-integrated or skeleton-summed? Is it water-weighted or count-weighted? What is the soma volume fraction per L? This checks H3 against Kiselev DO_NOT_CLAIM-06 and the 71–81% soma inflation.
2. **Spine or neck parameters in the geometry generator.** Do any substrates already have sub-µm necks or heads? `junction_transfer.csv` neck recrossings at 0.337/0.482/0.688 per walker per ms suggest step-limited narrow escape, compared with Şimşek QF-02's k_sp→sh ≈ 0.27 ms⁻¹. This decides whether H1 needs new geometry or only a parameter sweep.
3. **Estimator bounds in `nexi_comparison/fit_nexi.py` and `regional_fits.py`.** Check the lower `t_ex` bound (15 ms versus 1 ms; Dong DO_NOT_CLAIM-01), whether D_i>D_e is enforced, the real-versus-magnitude input per arm, and the narrow-pulse versus ODE kernel (Mezzano DO_NOT_CLAIM-02). Any of these could move Finalist 4's 1.42×–5.82× ratios.
4. **Edge occupancy per subject in `two_delta_hypotheses/outputs/a3_*` and `a4_*`.** Look for A1 posterior mass at the `k_io` limits (0/130) and the v_i/packing bounds, then correlate it with each subject's A1–A8 residual rank. This is a zero-compute test of whether H2 is boundary pinning or an interior ridge.
5. **Flux calibration in the bank (`madi/fitters.py` plus library metadata).** Were `k_io` labels mapped with Springer Eq. 5 or with a Gaussian planar flux? The two differ by √(6/π)=1.382 (`springer_2023_madi_part1` §9; lattice F-21). Every rate-level k_min statement depends on this.

**Part B: minimum killer tests (H1 is the strongest)**
1. **Spine toggle on a fixed shape.** Take the impermeable L40 connected cell and add mushroom spines: ρ ∈ {0, 1, 2} µm⁻¹, ν_tot up to 0.16 (Şimşek geometry), κ=0. Use CDMD δ=8 ms, Δ=19/49 ms, b ∈ {4250, 4750, 6000} s/mm², 1 and 0.25 µs steps, 20% Gaussian extracellular water. Readouts are ratio and C. *If* C<0 at κ=0 with plausible ν_tot, the geometric explanation survives. *If not*, membrane flux is needed in this family.
2. **Flux-calibrated permeability twin on that same shape.** Use κ ∈ {0, 0.004 (Kiselev QF-06), 0.02 µm/ms (Oliveira's default)}, with crossings counted as committed escapes rather than recrossings. Fit `k_io` with the production bank and profile the smallest κ that is jointly compatible with the 14-subject cortical signals under subject covariance (`subject_noise_covariances.npz`). This yields k_min with a defined family, tolerance and convention.
3. **Truth-referenced synthetic cohort (H2).** Draw n=14 synthetic subjects with `k_io`, ρ and V spread like cortex. Give each two visits with independent empirical noise, then a third condition with added held-out residuals. Fit A1 and A8 using the same estimator, posterior-mean `k_io`, and voxel-first aggregation by median. Decide on two outcomes: corr(A1, truth) ≤ 0 together with corr(A1, A8) < −0.8, and the response when packing support is widened.
4. **Continuous-model portability.** Fit NEXI/SMEX with `t_ex` ∈ [1, 150] ms and a Rician-mean model to CDMD Δ=19-only versus two-Δ data in the same 7 repeat subjects. If rank inversion reappears, H2 is not MADI-specific.

---

## 4. Kill list

- **Any pump, Na⁺/K⁺-ATPase or active-water-cycling reading of `k_io` or k_min.** `williamson_2025` DO_NOT_CLAIM-01/02 overturns it, and the Kiselev QF-07 conversion leaves a roughly 10× gap.
- **"Intracellular motion mimics exchange" as a standalone claim.** Şimşek QF-05/06, Chakwizira QF-03 and Kiselev QF-03 already cover it. Keep only the human-signal joint test from H1.
- **The cross-scanner human prediction race as a headline.** `chan_2025` QF-02's paired design beats our unpaired CDMD/C2 comparison. Demote it to a supplement.
- **TE/T₂ as a mechanism paper.** It is crowded (multi-TE IMPULSED, `coelho` QF-05), and in our data TE is confounded with scanner and cohort. Keep it as a limitations sensitivity table.
- **Rat FSE as a finding.** `lee_hargreaves_2022` §7 already gives the mechanism. Keep it as QC.
- **Recovering Springer's 6 pL by changing the summary statistic.** The source is n=1, a single slice (DO_NOT_CLAIM-06), on a coarse library (QF-06 bimodality). It cannot be falsified.
- **"Neuropil restores invariance."** It depends on the prior (volume ratios 1.00/1.12/1.41), and Mezzano DO_NOT_CLAIM-06 shows that better residuals do not mean anatomically accurate parameters.
