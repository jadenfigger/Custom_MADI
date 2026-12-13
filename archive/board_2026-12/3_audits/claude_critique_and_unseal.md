# Stage 3C — 6-Axis Critique and Prior-Ideas Reconciliation (Claude)

Compiled 2026-12-10. Inputs: `_board/2_evolved/finalists.md` (and the three `*_evolved.md` files it cites), `_board/0_ledger/*`, `_board/_sealed_prior_ideas.md` (now unsealed), `docs/` (reconciled assessment, independent review, synthesis files), `analysis/post_abstract_strategy/paper/` and `analysis/cdmd_cohort/abstract/`. Spot checks went to the primary tables where a finalist's headline number rests on a single source. Nothing was rerun.

**Three source checks change the critique. Read these first.**

1. **Finalist 1's "r_retest = +0.93" is not a retest correlation.** In `analysis/cdmd_cohort/outputs/agreement_with_A8.md`, +0.93 is the across-subject Pearson r between arm **A2** and A8 for cortical k_io, from the same first sessions. The "−0.86 to −0.92" range combines two regions: cortical GM (A1 vs A8, r = −0.92) and caudate (r = −0.86). In A1, putamen is −0.03 and WM and thalamus are positive (0.47–0.61). The "inversion" therefore holds in 2 of 5 regions of one arm, at n = 14.
2. **Finalist 4's 5× gap is mostly not about aggregation order.** In `analysis/cdmd_cohort/nexi_comparison/outputs/comparison.md`, cortical SMEX gives r_ie = 10.2 s⁻¹ from the ROI-mean fit and 51.2 s⁻¹ as the median of voxel **posterior means** under a log-uniform t_ex prior. But the voxelwise **NLS** median t_ex is 51.9 ms, against 67.3 ms for the ROI fit. That is roughly a 1.3× aggregation gap. The remaining ~4× comes from taking the posterior mean of a reciprocal quantity (1/t_ex) under a log-uniform prior, with 23% of voxels at the 150 ms bound. The rate definition is the same on both sides (r_ie), so Opus's weakest-link worry about mismatched definitions does not apply. A different confound replaces it.
3. **Finalist 3's prior art and the project's own reviews already narrow it.** `docs/MADI_reconciled_assessment_2026-12-06.md` explicitly *rejects* "80% efflux 'artificial'" and a universal 1.382 correction. It also cites spine–shaft simulations (NMR Biomed, doi 10.1002/nbm.70382) and FEXI in neurons (arXiv:2601.20657) as work that already separates "movement inside a cell from crossing its membrane". This is the 2026 FEXI paper behind the user's worry.

---

## TASK 1 — Six-axis critique

### Finalist 1 — Repeatable Rank Inversion (sloppy-manifold ridge projection)

**1. Originality.** The conceptual leap is partly real and partly repackaged.
- *Repackaged:* "Repeatable ≠ identifiable" is already Claim D of the paper draft ("Firm"), the submitted abstract ("repeatable is not identifiable"), blind-brainstorm idea #3, G3 idea I5 and memo §7.8. The idea itself is not new to this project. It is also standard in sloppy-model theory (Quinn et al. 2023) and in prior-shrinkage statistics.
- *Real:* the new piece is the *sign*. The claim is that misspecified projection onto a bounded ridge can produce a repeatable **negative** between-subject ordering, not merely a null one. That would be a useful warning for QIBA-style validation.
- *Weak:* the sign currently rests on one arm (A1), at n = 14, in 2 of 5 regions.

**2. Overstatement.**
- "r_retest = +0.93" mislabels an A2–A8 cross-arm correlation as test–retest (see source check 1).
- "Inverts between-person rankings across protocols" overstates the evidence, which is one protocol (A1) against a reference (A8) that is itself a model fit, not truth. Calling the A8 ordering "physiological ranking" assumes the conclusion.
- "wCV < 2%" does not match the ledger: nine-shell regional wCV is 4.6–5.1%. Single-Δ is lower, but no file gives < 2%.
- "Identical boundary pinning drives" the φ_soma null, glioma blow-ups and waveform undercoverage. No analysis tested pinning as the cause in those three settings.

**3. Overgeneralization.**
- One closed-cell model with a hard 0.40 ≤ v_i ≤ 0.99 band and one prior generates every instance. The thesis stretches this to "QIBA imaging biomarkers, pharmacometrics, SBI".
- The φ_soma, glioma and waveform cases come from different models (neuropil 5D, Voronoi MAP and a surrogate posterior) and different failure modes:
  - shared-noise spatial correlation (T-32);
  - a candidate-set cap on posterior width (A-29);
  - misspecification-driven undercoverage (A-38).
- Grouping these as one attractor mechanism is the overgeneralization.

**4. Evidentiary gap (thinnest link).** Between-subject variance in A8 cortical k_io is tiny: 68.6 ± 5.2 s⁻¹, a CV of about 7.6%, against a within-subject wCV of about 5%. When true between-subject spread is close to retest noise, the A1–A8 correlation is dominated by how each subject's noise and nuisance (amplitude, S0) projects onto the ridge, not by biology. An r = −0.92 then most likely reflects a k–ρ ridge trade-off. Each subject's ρ estimate moves along the sloppy direction, and A1's k_io moves the opposite way to A8's. This is a known ridge artefact, which is exactly Opus's kill reason. No test separates "ridge artefact with no real ranking" from "real ranking inverted". That would need a substrate with known, varied truth.

**5. Methodological justification.** The existing tests do not isolate the mechanism.
- Nothing perturbs ridge geometry and shows the sign follows.
- Nothing simulates a synthetic cohort with known between-subject variation to see whether A1 inverts it.
- The A1 rescan correlation with A8 was not computed (7 rescans exist).
- The "Var_retest/Var_posterior ≪ 1" diagnostic is proposed but never validated against a case with known truth.
- F-09/T-19 (conditioning on geometry recovers k_io within 0.5–2%) supports a ridge trade-off in general. It does not support inversion.

**6. Narrative cohesion.** The core (A1 vs A8 plus the 2.95° ridge) is one paper. The add-ons (φ_soma ICC, glioma 41.79 pL node, waveform coverage) are three other papers' anomalies attached as "the same mechanism". Strip them, and what remains is a short note on a single-cohort anomaly.

**Repair path (inexpensive, in-repo):**
- simulate 14 synthetic subjects drawn with known k_io/ρ/V spread around the A8 cortical means, with measured noise and nuisance;
- fit A1 and A8;
- report the distribution of r(A1, truth) and r(A1, A8);
- recompute r on the 7 rescans.

If r(A1, truth) ≈ 0 while r(A1, A8) < 0, the finding is "ridge-induced spurious anti-correlation between protocols", which is more modest and more general. If r(A1, truth) < 0 across synthetic cohorts, the strong claim survives.

---

### Finalist 2 — Morphological Erasure & Inverted Arbor Growth

**1. Originality.** This is the most original framing in the set, but the user's note is right that its core idea exists.
- Prior work already covers the core idea, "macroscopic diffusion coarse-grains microstructure, and only a few effective parameters survive". It is Novikov's effective-medium/degeneracy program (Novikov et al. 2019, NMR Biomed, doi 10.1002/nbm.3998, cited in the reconciled assessment), Burcaw et al. on structural disorder setting apparent size, and µGUIDE degeneracy.
- What is new is the *inverse-model* demonstration: a realistic 3D cellular bank is beaten out-of-sample by copying the signal and by SMEX.
- So is the specific *negative* size slope (β = −0.36/−0.68): bigger cells look smaller.
- The "renormalization horizon / universality class" language adds nothing measurable and is the "repackaged jargon" risk.

**2. Overstatement.**
- "Erases 3D cell topology": connected vs capped signals differ by up to **9.7 σ_m** (A-21). Topology is *in the signal*; it is absent from **V_app**. That is a statement about the estimator, not about the physics.
- "~3-mode effective manifold": the ledger supports 20 PCs (F-28), not 3. No analysis counted the modes.
- "Non-identifiable in principle": shown only for PGSE at two timing pairs.
- "Carry zero histological soma signal": the φ_soma test had no histology. The 9-ROI rank used an atlas-derived anatomical ordering (T-31: "no direct histology"), and the Dice gate failed.
- "15–30 µm locality horizon": T-46 is exploratory and inherits the failed G9 timestep gate.

**3. Overgeneralization.**
- From "a closed-Voronoi library fitted to PGSE at Δ13–55 ms" to "realistic 3D cellular libraries lose" in general. The 3D neuropil bank actually *beats* Voronoi in the transfer race (4.42 vs 45.97). It loses only to copying and SMEX, and only on 7 selected pairs with 93/379 cortical voxels.
- The thesis also ignores its own counterevidence:
  - in soma-rich phantoms (φ_soma ≥ 0.8), the V ratio returns to about 1.08 (F-18);
  - 62.7% of phantoms at φ 0.6–0.7 agree across windows (T-35).

  Erasure is therefore regime-dependent (process-dominated vs soma-dominated), not universal.

**4. Evidentiary gap.** The thinnest link joins simulation to human. The "many-to-one collapse" is shown in silico. The human legs (transfer race, AIC 3.4%) are unpaired CDMD/C2 subjects with different TE, scanner and preprocessing (A-18, Q1), and WAND reverses direction (A-15). The connected-cell leg fails its own controls:
- G9 timestep convergence failed (A-32);
- the compact-sphere positive control failed (R4 −0.60; A-22).

A reviewer will ask: if the simulator cannot recover a small sphere, why trust its claim that big arbors look small?

**5. Methodological justification.** Partial.
- The capped-twin experiment (identical compartments, junctions open vs closed) is a well-isolated intervention. It is the strongest piece of evidence in the whole board, and it shows V_app is connectivity-blind.
- The arbor-growth sweep varies process length ℓ while holding soma fixed. That is clean for "V_app ≠ V_cell". But it confounds whole-cell volume with process volume fraction, so "inverted growth" may simply be "process fraction up, apparent size down", which the mixture result (A19) already explains.
- Nothing tests the "erasure" claim itself, i.e. information loss. That would need a Fisher or mutual-information calculation between topology classes at fixed signal, which has not been done.

**6. Narrative cohesion.** This is two papers taped together:
- **(a)** a known-truth simulation paper, "what V_app measures in connected cells": β < 0, mixture equivalence, geometric k_io at κ = 0, agreement ≠ accuracy;
- **(b)** a human model-selection paper, "cellular banks lose out-of-sample to effective models across scanners".

(a) is nearly complete in-repo, once G9 and E6 are repaired or bounded. (b) rests on unpaired data and conflicts with WAND. Fusing them lets (b)'s weakness contaminate (a).

---

### Finalist 3 — Restriction-Recoil Tax & Zero-Flux Envelope (k_min)

**1. Originality.** This is the weakest on originality, for three reasons.
- Restriction and exchange opposing each other in time-dependent PGSE is stated in Chakwizira et al. 2023 (NMR Biomed 36:e4827).
- Exchange-like signal across impermeable membranes is the explicit result of the 2025/26 spine–shaft simulations and the 2026 FEXI-in-neurons preprint. The user's worry is justified.
- The project's own prior docs already contain the core content: paper Claim G, "~80% of k_io offsets restriction"; lab-meeting wording "MADI can require substantial nominal exchange even when the generating tissue barely exchanges"; reconciled assessment item 1, "lead with the controlled counterexample".

What is new: (i) **reporting a geometry interval [k_min, k_max]** as a rule; (ii) the **capped/open twin** neck intervention as the specific test. (i) is a methodological reporting proposal. (ii) is a clean experiment, but it has not been run at the relevant contrast.

**2. Overstatement.**
- "How much metabolic exchange is consumed cancelling recoil": the 80% is a ratio of *library* rates at fixed geometry. The reconciled assessment explicitly says it "cannot separate fictitious from physiological flux".
- "k_min ≈ 0 in GM" (Opus prediction): the zero-flux substrates that are actual geometries give **3–19 s⁻¹** (connected cells) and **8–18 s⁻¹** (neuropil), far below 69. Only the analytic SMEX "effectively non-exchanging" sticks reach 20–90, and those are model limits, not geometries. The geometric evidence currently *supports* a positive lower bound on non-geometric rate, roughly 50 s⁻¹. That is the opposite of the headline.
- "Geometry-bounded lower limit k_min" implies a bound. Nothing was computed over a family. It is a proposed calculation.

**3. Overgeneralization.** "Reformulating dMRI exchange" covers NEXI, SMEX, FEXI and porous-media NMR. But the recoil "tax" (S49/S19 = 2.014 at k = 0) is specific to closed convex Voronoi cells. NEXI and SMEX have no closed-cavity recoil, because sticks are unrestricted along their axis. The 80% figure does not transfer to other model families without new calculation.

**4. Evidentiary gap.** The decisive link is missing: no impermeable geometry reproduces the human signal (S49/S19 = 0.903 together with the 14/14 negative convexity) within noise. Codex's twin test (does opening the neck *lower* S49/S19 at b = 4250?) has not been run. The direction of the junction effect at that contrast is "unresolved" (codex_evolved). Junction signals fail timestep convergence, and the bias scales as t_s^−½ (A-32), which is exactly the quantity the twin test needs.

**5. Methodological justification.** The proposed test (twin geometry, open vs capped, equal water fractions) isolates the mechanism well, as an intervention design. The existing tests do not: they show that *fits* assign k > 0 to zero-flux substrates. They do not show that *the signal feature* responsible is the same one that drives the human 0.903. The numerics problem is serious: the junction-transfer endpoints were demoted to exploratory because no t_s converges. Without a walk-on-spheres or encounter-based scheme (Grebenkov, lit §4.4), the k_min computation inherits an unbounded discretization bias at exactly the junctions it is about.

**6. Narrative cohesion.** Cohesive as a single question ("how much of the fitted rate needs membranes?"). But as written it fuses two parents that disagree on the answer:
- Codex: open necks *pay* the tax, so geometry explains the rate;
- Opus: k_min ≈ 0.

The geometric data (3–19 s⁻¹) currently sit between them. The paper needs to choose a hypothesis before the twin run, or it will read as post hoc.

---

### Finalist 4 (Wildcard) — Estimator & Aggregation Non-Commutativity

**1. Originality.** The general point (Jensen gap; fit-then-average ≠ average-then-fit) is textbook. It has been raised in dMRI before: ROI-vs-voxel fitting is discussed in NODDI/DKI repeatability work, and posterior-mean vs MAP of reciprocal parameters is a known Bayesian caveat. Two things are genuinely useful and under-discussed: (a) *quantifying* how much of the published GM exchange spread (t_ex 10–16 ms vs ≳100 ms; MADI II's 6.6 vs 69 s⁻¹) is explained by summary-statistic choice alone; (b) the multimodal-V mechanism, where two non-overlapping wells (A-17) make the mean of voxel estimates land between modes. The user found this the most appealing idea. The appeal is real, but it is a "measurement science" paper, not a mechanism paper.

**2. Overstatement.**
- "5–10× discrepancies driven by aggregation". Source check 2 shows the clean ROI-vs-voxel NLS gap is about 1.3× (67.3 vs 51.9 ms t_ex). The 5× is mainly *posterior mean of 1/t_ex under a log-uniform prior with bound-piling*. That is a reciprocal-parameterization and prior effect, which the finalist title lists but the evidence chain attributes to aggregation.
- "~6 pL smoothed mode = MADI II's published GM V": a numerical coincidence from an *unweighted Δ49 MAP* branch (A-25). It does not show that Springer's analysis used that summary.
- A-13 (V 0.815 vs 0.754) is voxel *selection*, not aggregation order (Opus's own caveat).

**3. Overgeneralization.** "Any nonlinear biomarker pooled across voxels, subjects or studies…" is true in principle. The *size* of the effect depends on posterior width and multimodality, so it is large only for poorly identified parameters. That is a restatement of the identifiability problem (F-01/F-03), not an independent mechanism. In well-identified arms (A8, SD 11%), the gap should be small, which is the thesis's own prediction.

**4. Evidentiary gap.** The prediction (aggregation gap scales with within-ROI posterior width: large in A1/A2, small in A8) has not been computed. It is cheap: every arm's voxel posteriors and the ROI signals already exist. The MADI II reconciliation ("discrepancy should shrink when both analyses use the same summary") cannot be tested without Springer's per-voxel data. The project's own simulation of Springer's protocol on his truth also failed to return his point (A-24, Q10). So aggregation is not yet the dominant explanation there either: CSF (20–30%) and SNR did more.

**5. Methodological justification.** None of the cited numbers come from a controlled 2×2 design. The needed design is {ROI-signal fit, voxel fit then summarize} × {MAP, posterior mean, posterior median}, on the same voxels, same model, same prior, same parameterization (t_ex and 1/t_ex both reported). T-26 mixes posterior-mean-of-reciprocal with aggregation. A-25 mixes estimator weighting with arm. A-13 is selection.

**6. Narrative cohesion.** Cohesive if scoped as "the summary statistic is a hidden protocol parameter". Incohesive if it also tries to explain the MADI II gap, the glioma node pile and spatial shared-noise r = 0.604. Those are three different mechanisms: a Jensen gap, boundary piling, and spatial autocorrelation.

---

## TASK 2 — Unsealing and reconciliation with prior ideas

### 2.1 Did prior work contain sharper insights or stronger validation assets than the finalists?

**Yes, in five specific places.**

| Prior asset (source) | Why it is sharper or stronger than what survived |
|---|---|
| **Controlled stick counterexample** (`docs/MADI_reconciled_assessment_2026-12-06.md`, "New controlled check"): an exactly timing-*independent* stick+Gaussian signal yields fitted V 0.318–0.508 pL depending only on the Δ pair, and forcing k = 0 costs 277–367 Q units | Cleaner than anything in Finalists 2 or 3. The truth has *no* time dependence, so any V shift or positive k is purely an inverse-model artefact. No MC numerics are involved (analytic target against the saved bank), so G9/A-32 do not apply. The finalists cite F-19 but omit the k = 0 cost and the fixed-δ crossed design. |
| **Within-CDMD near-best set overlap** (independent review): common tolerance T median 0.86, maximum 2.46; only 14.4%/8.3% of posterior mass transfers | A same-subject, same-TE, same-scanner result. It sidesteps A-18 (unpaired subjects), which weakens Finalists 2 and 4. None of the finalists uses it. |
| **Three-shell convexity contrast C ≥ 0 under any positive mixture of Gaussian kernels**: 14/14 and 7/7 negative | A model-free *inequality with a stated null*. It is a stronger "invariant" than the S49/S19 ratio that Finalist 2 invokes. The reconciled assessment also adds the direction audit (0.3–7° mismatches; sub-002 ses-2 has 60 directions), which a reviewer will need. |
| **Prior-free profile-likelihood identified sets** (paper Claim C; council worker 10 "conditional identified set") | The rigorous form of Finalist 1's identifiability argument. Finalist 1 uses posterior-SD and wCV language that Opus correctly flags as prior-contaminated (F-04: single-Δ ρ posterior/prior SD of 1.06–1.10). |
| **"What would change the verdict?" four-branch decision table** (reconciled assessment) and the **five-test submission plan** (independent review) | Pre-specified falsification structure that every finalist lacks. The finalists each name one "weakest link". The prior docs name the experiments that would settle the matter. |

**Two prior insights were sharper but did not survive:**
- *"V is a diffusion-time matching variable"* (G4 hostile review), together with the *motional-narrowing / finite-pulse account* (council hypothesis A; V-vs-δ surface). This is a concrete, testable mechanism for the window shift. Finalist 2's "coarse-graining" vaguely reaches toward it but drops the testable form (vary δ at fixed effective time).
- *Library as referee* (memo rank 4; TODO #13): fit SMEX and NEXI to library signals with known k_io and V, to map where analytical t_ex is biased. Finalists 3 and 4 both need this tool, and neither mentions it.

**One prior idea is weaker than its finalist descendant:**
- Paper Claim G ("~80% offsets restriction") was already downgraded by the reconciled assessment. Finalist 3 re-inflates it. The finalist is worse here.

### 2.2 Per-finalist disposition of prior methodology work

The prior methodology corpus has a clear core, call it **Paper M**:
- the multi-Δ identifiability paper (T7/T8/T15/T20 lineage);
- the ISMRM abstract;
- identified sets;
- the 2.95° ridge;
- Δ19 k_io estimator bias;
- the convexity contrast;
- the CDMD→C2 window shift with the three-model race;
- the stick counterexample.

The owner's stated aim is "a paper of just the benefits of multiple diffusion times in MADI". The abstract commits a May 2027 talk to this content.

| Finalist | Disposition of prior methodology work | Boundary |
|---|---|---|
| **F1 Rank Inversion** | **Fold into Paper M** as one Results subsection plus one Discussion paragraph ("repeatable is not identifiable, and can be anti-ordered"). Do **not** spin it off: on its own it is a single-arm, n = 14 anomaly that requires Paper M's ridge machinery to explain. The model-agnostic diagnostic (memo §7.8: "repeatability–shrinkage diagnostic as a stand-alone… paper on NODDI/SANDI/NEXI, second paper, not first") stays deferred until the synthetic-cohort test in §1 is done. | — |
| **F2 Morphological Erasure** | **Spin off as Paper 2 (connected-cell / known-truth substrate paper).** The connected-cell study, the 1,024-phantom phase diagram, capped twins, mixture equivalence and the stick counterexample form a complete simulation paper with its own preregistration. Retire the "renormalization / universality class" framing and the human transfer-race leg from this paper. | **Paper M** = human data, two Δ, identifiability, window shift *observed*. **Paper 2** = known-truth substrates, which explain *what V_app and k_io measure* (local compartment mixture; geometric k at κ = 0; agreement ≠ accuracy). Paper M cites Paper 2 for interpretation. Paper 2 uses no human fits except to state the regime (φ_soma) where cortex likely sits. The stick counterexample (analytic, no MC) goes in **Paper M** as its interpretive bridge, because it needs no G9 repair. |
| **F3 Recoil Tax / k_min** | **Fold the core into Paper 2**, as its exchange section: geometric k at zero crossings, the capped/open twin as the intervention, and the [k_min, k_max] reporting rule proposed, not claimed. **Retire** the "80% of metabolic flux is consumed" headline (already rejected in the reconciled assessment) and the "k_min ≈ 0" prediction (contradicted by 3–19 s⁻¹). In Paper M, keep Claim G only as library arithmetic. | Running the twin test requires a converged junction scheme. Until then this is a section in Paper 2 with explicit exploratory status, not a paper. |
| **F4 Aggregation** | **Retire as a paper for now. Fold the in-repo 2×2 check into Paper M's Methods/Supplement** as a reporting standard ("we report ROI-signal and voxel-posterior summaries; the gap is X"). Promote it to a short standalone note **only** if the 2×2 design shows a gap greater than 2× attributable to order rather than reciprocal parameterization. | Boundary if promoted: a measurement-science note across MADI/SMEX/NEXI on summary-statistic choice. No biophysics, no MADI II reconciliation claim. |

**Retire completely (from all three papers):**
- "MADI k_io = sodium-pump flux" or any metabolic claim (council, independent review and reconciled assessment all agree);
- universal 1.382 correction;
- "10–20-fold surface area";
- tumour phase-transition / glioma threshold (Paper 2 of the 12-05 synthesis);
- "Neuropil_5D restores invariance" as a headline (the prior-dependent V ratio of 1.00/1.12/1.41 kills it);
- "prior-dominated" wording (replace it with identified sets);
- the clinical 80 mT/m waveform design as a result (C1 failed);
- FSE echo-phase as a paper (Codex mutation). It belongs as a methods caveat in the rat follow-up, see memory note `fse-dwi-v184-echo-phase-artefact`.

**Keep as prospective work (Paper 3, not now):** same-subject, fixed-TE, multi-Δ plus δ-varied acquisition (Chan et al. data request; council decisive-tests table). This is the only experiment that resolves Q1, and with it the human legs of F2 and F4.

---

## TASK 3 — Head-to-head decision matrix

Ratings are relative across the four finalists. "Paper M" is the existing multi-Δ identifiability manuscript lineage.

| | **F1 Rank Inversion** | **F2 Morphological Erasure** | **F3 Recoil Tax / k_min** | **F4 Aggregation** |
|---|---|---|---|---|
| **Conceptual impact** | Medium. The repeatable-but-anti-ordered warning is useful beyond dMRI *if* the synthetic test confirms it; otherwise it falls to "ridge artefact". | **High** in its narrowed form, "V_app reports a local compartment mixture; bigger cells can look smaller; fit quality gives no warning". Medium as "erasure". | Medium-low. Precedented by spine/FEXI 2025–26 work; the reporting-interval idea is the main contribution. | Medium-low as biophysics; medium as a reporting standard. |
| **Risk of rejection** | High. n = 14, 2/5 regions, a mislabeled +0.93, reference = model fit, no truth. | Medium. G9 and E6 failures are the attack surface; the human leg is unpaired and WAND reverses. Low if scoped to known-truth only with the controls repaired or bounded. | High. Novelty is contested; the headline prediction is contradicted by its own 3–19 s⁻¹ data; the key test is unrun and needs new numerics. | Medium. Easy to accept as a short note; hard to sell as a full paper once the clean gap shrinks to about 1.3×. |
| **Evidence already in hand** | Partial. The anomaly exists; the mechanism test (synthetic cohort, rescan r) is missing but cheap and in-repo. | **Most.** The 64-run connected-cell production run, 1,024 phantoms, capped twins, mixture equivalence and the analytic stick counterexample are all complete. | Least. Arithmetic plus fits to zero-flux substrates; the decisive twin experiment and a converged junction scheme are both missing. | Partial. The numbers exist, but confounded; the clean 2×2 needs about one day of reanalysis on existing posteriors. |
| **Companion-paper synergy with Paper M** | **High**: a natural subsection of Paper M, using the same data and ridge. | **High**: clean split (human observation vs known-truth interpretation), mutual citation, no shared figures. | Medium: becomes Paper 2's exchange section. | Medium: a reporting standard inside Paper M. |
| **Recommended disposition** | Fold into Paper M (after the synthetic-cohort check) | **Spin off as Paper 2** (known-truth substrates) | Merge into Paper 2 as exploratory section; retire the headline | Fold the 2×2 check into Paper M; standalone only if the gap is above 2× |

**Bottom line.** The board's strongest output is not any single finalist. It is the **F2-core + F3-core** known-truth paper (Paper 2) as a companion to the already-drafted multi-Δ Paper M, with F1 and F4 absorbed into Paper M as subsections. Before committing, run three in-repo checks:
1. the synthetic-cohort rank test (F1);
2. the 2×2 aggregation × estimator table (F4);
3. a bounded statement of G9 and E6 consequences (F2/F3).

None needs new scanner data or a Sol run, except a converged junction scheme if the F3 twin test is pursued.
