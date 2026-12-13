# SEALED — Prior Paper Ideas, Titles, Framings and Brainstorms (Custom_MADI)

> **SEALED until Stage 3.** Do not open during Stages 1–2. This file quarantines every prior paper title, outline, abstract framing, venue target, "methods paper" framing, and brainstorm list found in the repository, so that later stages can generate ideas blind.
>
> Compiled 2026-12-10 (Stage 0) from read-only subagent sweeps. All paths are repo-relative. Text in quotes is verbatim; everything else is a compact paraphrase.

---

## 0. Quick index of every proposed title

| # | Title (verbatim) | Kind | Source |
|---|---|---|---|
| T1 | "Mixing diffusion times at a fixed shell budget resolves the restriction–exchange trade-off in simulation-based diffusion MRI" | conference abstract working title (WM/thalamus, exchange-led) | `analysis/cdmd_cohort/abstract/draft_v1.md`, `ABSTRACT_REFERENCE.md` |
| T2 | "One diffusion time is not enough: water-exchange estimates depend on the Δ chosen" | short alternative abstract title | `analysis/cdmd_cohort/abstract/ABSTRACT_REFERENCE.md` |
| T3 | "A second diffusion time, not more b-values, constrains simulation-library cell metrics in human grey matter" | GM-only abstract draft | `analysis/cdmd_cohort/abstract/draft_v3_gm.md` |
| T4 | "A second diffusion time narrows exchange, cell density, and volume posteriors in simulation-library diffusion models of grey matter" | abstract final v2 (121 chars) | `analysis/post_abstract_strategy/sources/abstract_final_v2_10-26.txt` |
| T5 | "A second diffusion time narrows exchange, cell density, and volume posteriors in simulation-library diffusion models of human grey matter" | submitted ISMRM 2027 abstract (28 Oct 2026; 137 chars, over the 125 limit) | `analysis/post_abstract_strategy/sources/abstract_downloads_modified_10-28.txt`; `docs/strategy_2026-11/post_abstract_strategy_2026-11-12.md` §1–2 |
| T6 | "What a second diffusion time does and does not identify in simulation-library models of grey matter" | strategy memo working title | `docs/strategy_2026-11/post_abstract_strategy_2026-11-12.md` §7.7 |
| T7 | "What a second diffusion time identifies, and what it does not, in simulation-library diffusion models of human grey matter" | paper draft working title | `analysis/post_abstract_strategy/paper/OUTLINE.md`; `docs/strategy_2026-11/post_abstract_catchup_2026-11-13.md` |
| T8 | "A second diffusion time identifies the size parameter of a simulation-library diffusion model, but in grey matter that size depends on the diffusion times used." | alternative paper title | `analysis/post_abstract_strategy/paper/OUTLINE.md` |
| T9 | "Conditional identifiability and cross-acquisition prediction in a closed-cell diffusion MRI model" | council "defensible title" | `docs/council_review_2026-11/FINAL_MASTER_REPORT_v2.md`; `HUMAN_READABLE_SYNTHESIS.md` |
| T10 | "A second diffusion time is necessary but not sufficient: identifiability, motional-narrowing compensation, and acquisition-dependent parameters" (+ "in closed-cell and exchange models of grey matter" in the Opus tier-2 version) | council alternative title | `docs/council_review_2026-11/HUMAN_READABLE_SYNTHESIS.md`; `tier2_frontier/opus_5_5_synthesis_v2.md` |
| T11 | "pipeline artefacts that masquerade as diffusion-time dependence" | short methods piece / reviewer checklist | `docs/council_review_2026-11/tier1_workers/` (worker 13, haiku novelty) |
| T12 | "apparent cell size and exchange rate in simulation-library diffusion MRI are set by the diffusion-time window" | conditional title if the window test showed tracking | `docs/strategy_2026-11/post_abstract_strategy_2026-11-12.md` §7.2 |
| T13 | "Conditional Identifiability, Cross-Window Falsification, and Neuropil Resolution of Closed-Cell Diffusion MRI" | "Paper 1 — In-Repo Complete" | `docs/critical_review_and_synthesis_2026-12-05.md` §4 (L100) |
| T14 | "Same-Subject Fixed-TE Window Invariance & Multi-Waveform Neuropil Imaging" | Paper 2 | `docs/critical_review_and_synthesis_2026-12-05.md` §4 (L102) |
| T15 | "Testing whole-cell interpretation in closed-cell diffusion MRI: diffusion-time identifiability, cross-window prediction, and neurite confounding in human gray matter" | Paper 1 working title | `docs/unified_master_synthesis_and_paper_plan_2026-12-05.md` §4 (L131) |
| T16 | "What does a closed-cell diffusion MRI fit measure in gray matter?" | document title / framing question | `docs/MADI_paper_proposal_and_evidence_audit_2026-12-05.md` L1 |
| T17 | "Diffusion timing and the interpretation of apparent cell volume and exchange in gray matter" | working title | `docs/MADI_paper_proposal_and_evidence_audit_2026-12-05.md` L13–14 |
| T18 | "Diffusion timing and the limits of whole-cell interpretation in gray-matter diffusion MRI" | proposed title | `docs/MADI_independent_review_2026-12-06.md` L19 |
| T19 | "What can a precise MADI fit tell us about a cell?" | document title | `docs/MADI_independent_review_2026-12-06.md` L1 |
| T20 | "Diffusion timing and the interpretation of apparent cell volume and efflux in gray matter" | recommended title | `docs/MADI_reconciled_assessment_2026-12-06.md` L11–12 |
| T21 | "What does MADI volume measure in neural tissue?" | document title | `docs/MADI_reconciled_assessment_2026-12-06.md` L1 |
| T22 | "Critical Review, Cross-Repository Synthesis, and Project Direction" | document title | `docs/critical_review_and_synthesis_2026-12-05.md` L1 |
| T23 | "Next directions from the two-diffusion-time abstract" | blind brainstorm title (1 Nov) | `analysis/post_abstract_strategy/sources/blind_report_next_directions.txt` |

Other title-level messages:
- Lab-meeting suggested message: "Combining diffusion times identifies the closed-cell model's geometry more tightly. It does not by itself establish that the fitted geometry or exchange is a tissue property." (`analysis/post_abstract_strategy/lab_meeting_2026-11-20/speaker_notes.md`)
- Owner's stated aim (16 Oct transcript): "it would be best to publish a paper of just the benefits of multiple diffusion times in MADI"; Fisher work to follow. Owner prefers titles without a colon. (`agent_reports/R1_mindset_presubmission.md`; strategy memo §5)
- ABSTRACT_REFERENCE says not to put "MADI" in the title.

---

## 1. Target venues

- **ISMRM 2027 standard abstract** (submitted): deadline 28 Oct 2026 23:59 UTC; impact ≤40 words, synopsis ≤100, body ≤750, ≤5 figures, captions ≤500 chars, 3:2 preview figure; category Diffusion, "Deep Dive into New Dimensions" oral sessions (which include exchange); Vancouver, 8–13 May 2027. Authors on the downloaded version: Jaden Figger, Scott C. Beeman. (`analysis/cdmd_cohort/abstract/ABSTRACT_REFERENCE.md`; `sources/abstract_downloads_modified_10-28.txt`)
- **Magnetic Resonance in Medicine**: 5000 words, structured abstract (Purpose/Methods/Results/Conclusion), ≤10 figures; frame the cross-dataset part as a technical finding about model validity. (`analysis/post_abstract_strategy/paper/OUTLINE.md`; `INTRO_DISCUSSION_draft.md`)
- **Imaging Neuroscience**: no hard limit, data/code statement, full robustness tables; closest to NEXI/SMEX readers. (`paper/OUTLINE.md`)
- **NMR in Biomedicine**: home of the MADI papers; would read as methodological follow-up/critique; expect a MADI-group reviewer; put D0 and σ_m issues early. (`paper/OUTLINE.md`)
- Generic "focused methods journal submission" vs "stronger general-interest contribution" (needs prospective or connected-cell demonstration of local vs global property). (`docs/MADI_independent_review_2026-12-06.md` L283)
- The docs/ synthesis/review files and the council/strategy files name no journal.

---

## 2. Conference abstract framings (chronological)

**draft_v1 / ABSTRACT_REFERENCE (WM/thalamus, exchange-led)** — `analysis/cdmd_cohort/abstract/draft_v1.md`, `ABSTRACT_REFERENCE.md`
- Impact: "Water-exchange estimates from simulation-library diffusion models depended on which diffusion time was acquired."
- Story arc: model-free Δ effect → matched-budget test → "Mixed-Δ protocols recover the tissue contrast" (GM–WM contrast 0.99 for Mixed A) → all protocols repeatable.
- Conclusion: "simulation-library exchange estimates need at least two diffusion times, which costs nothing at a fixed shell count."
- 3–4 figures. Words to avoid: cell density as biological truth, "metabolic", "sodium pump", "accurate".

**draft_v3_gm (GM-only)** — `analysis/cdmd_cohort/abstract/draft_v3_gm.md`
- Impact: "Simulation-library diffusion models fitted at one diffusion time give repeatable but largely prior-driven cell estimates, even with more b-values."

**Submitted version (final_v2, downloads_modified 10-28)** — `analysis/post_abstract_strategy/sources/*.txt`
- Cell density and volume "prior-dominated" with one Δ; three shells over two Δ cut SD/mean two- to four-fold; "repeatable is not identifiable"; WM exchange two-fold between Δ19 and Δ49; mixed protocols agree with the nine-shell fit.
- Impact: "Acquiring two diffusion times, at no extra shell cost, should become standard for these methods."
- Future-work sentence (28 Oct): "Future work will add diffusion times and use Fisher information to optimize acquisition protocols." The 26 Oct draft had a different future-work sentence and a shorter title (not quoted anywhere).

**Post-submission corrections to the abstract framing** — `docs/strategy_2026-11/post_abstract_explainer_2026-11-12.md`; strategy memo §7.7
- For the May talk: drop "prior-dominated", add no-prior numbers, state that GM volume depends on the diffusion times chosen. "The May talk should already carry part (ii)."
- Restate Δ19 k_io excess as estimator bias; narrow the "single diffusion time" novelty claim; add Chan 2025, Lee 2025, Dong 2025, Hill 2021, Nedjati-Gilani 2017, Jallais 2025.

**Unstructured paper abstract** — `analysis/post_abstract_strategy/paper/INTRO_DISCUSSION_draft.md`
- Profile-likelihood 95% sets (ρ 1.2–2.0 decades single-Δ vs 0.26–0.59 three shells over two Δ); gain along ln(ρ/V); free amplitude and diffusivity scale in one subject; rejection at thermal noise; C2 volume 0.37–0.40 vs 0.75–0.88 pL; cross-fit χ² 18–50 vs 2.8–6.0; protocol dependence "likely, but not established".
- Conclusion: "A second diffusion time identifies the size parameter of a simulation-library diffusion model, and it does so without a prior." Library methods should sample ≥2 Δ and report volumes as apparent for the protocol.

**Unified-synthesis abstract blueprint** — `docs/unified_master_synthesis_and_paper_plan_2026-12-05.md` L133–136
- Question: does multi-Δ sampling in the Voronoi MADI library give protocol-invariant whole-cell volume and efflux in GM?
- Human: 14 CDMD, Δ 19/49; three-shell convexity contrast negative in 14/14 cortical means (sign test p<1e-4; S49/S19 0.888–0.903 vs WM 0.984–0.994); two-Δ narrows ln(ρ/V) sets from 1.15–2.00 to 0.12–0.23 decades; removes single-Δ MAP V≈6 pL artefact (49.99%→0.04% voxels ≥3 pL).
- Substrates: 1,120 3D soma–neurite–ECS + 72 soma-free SMEX substrates; closed-cell fits on impermeable neurites return efflux 8–50 s⁻¹, V ratio 0.53–0.58; cross-window agreement 77% in soma-dominated substrates but size accuracy ~49% within ±20%.
- Multi-compartment: exchanging neurites (SMEX or Neuropil_5D) cut like-for-like PP error 7–13× vs closed Voronoi cells.

**Proposal/audit abstract** — `docs/MADI_paper_proposal_and_evidence_audit_2026-12-05.md` L22–26
- Diffusion-time sampling that improves precision in a closed-cell MC model also supports reading estimates as cellular properties (the claim to be tested); 14 CDMD contrast negative in every cortical mean and smaller than WM in every participant; known-geometry substrates give nonzero efflux at zero permeability and acquisition-dependent volumes; window agreement improves in soma-rich substrates but does not guarantee size accuracy; exchanging neurites reduce prediction error (direction- and estimator-dependent).
- Closing: results motivate independent tests of acquisition dependence before reading fitted volume or exchange as cellular measurements. Hedge: the three-shell contrast was chosen during review.

---

## 3. Manuscript outlines and plans

### 3.1 `analysis/post_abstract_strategy/paper/` (draft manuscript)

**Thesis (OUTLINE.md):**
1. In a Bayesian fit of an MC library of permeable closed cells, one Δ leaves "few large cells" vs "many small cells" undetermined; a second Δ fixes it, without a prior, with free amplitude and diffusivity scale, with a measured error model.
2. In GM the fitted size is not a tissue constant: ~0.75–0.88 pL at Δ19/49 (CDMD) vs 0.37–0.40 pL at Δ13/30 (three C2 subjects). A cell fitted at one pair fails to predict the other; a stick-exchange model predicts several times better.
3. A second Δ is necessary but not sufficient for a cytometric reading; parameters are apparent, protocol-dependent.

**Claims A–J (with strength):** A one Δ leaves ρ,V weakly determined (firm); B three shells over two Δ narrow V 2–4×, ρ gain 1.6× with amplitude/diffusivity free (one subject); C gain is prior-free and along ln(ρ/V), packing does not improve (firm); D repeatable ≠ identifiable (firm); E model rejected at thermal noise, σ_m ≈2× thermal (firm as misfit); F Δ19-only high k_io is estimator bias; G ~80% of fitted k_io offsets restriction; H fitted V halves at shorter Δ ("likely"); I stick-exchange predicts across Δ pairs ~3–14× better; J neither model gives a stable exchange parameter.

**Sections:** Intro (~600 words: exchange/cell-size models; gap = single-Δ library use, "we found no prior report" of prior-free identified sets or protocol-dependent volume; two questions). Methods 2.1–2.7 (data table: CDMD 14 part-real + 7 rescans, C2 sub-02/03 raw, sub-01 raw+preprocessed; library D0=3, 40 ensembles, 74,664 refined entries; inference σ_m=0.010934, uniform prior, profile sets χ² 3.84 / simultaneous 7.81, wCV; seven protocols; nuisance tiers T0/T1/T2; 10-step cross-protocol pipeline; Rule 1 window test V<0.65 & k>1.3; Rule 2 preprocessed test; three-model race cell / cell+stick / SMEX; exploratory list). Results R1–R9: signal falls with Δ; one vs two Δ; where information lies; nuisances; misfit; k_io bias & restriction offset; changing Δ pair; model race; model-free time dependence. Discussion 1–7: what second Δ does; protocol advice; what the volume is (apparent length; Ramos-Llordén 2026, Chan 2025); why closed cells fail (neurite hypothesis); where a cell library should work (packed-cell tissue, phantoms, SMEX referee); limitations; what would change the conclusion.
- Voice rules: plain; no "novel", "striking", "remarkably"; "likely" for between-dataset evidence; first person plural.

**RESULTS_A_draft.md:** 3.1 S49/S19 0.96–0.97 at b2300, 0.88–0.92 at b4250; 3.2 Table 1 SD/mean & wCV; 3.3 Table 2 profile sets; 3.4 nuisance Table 3 (one subject; least favourable ratio 1.28); 3.5 misfit; 3.6 what k_io absorbs (2.01 at k=0; 50 s⁻¹ cancels restriction, ~80%).
**RESULTS_B_draft.md:** 3.7 V depends on Δ pair (Table 4; C2/CDMD ratio 0.42–0.58); 3.8 cell does not predict other pair (Table 5; χ² 39–50 vs 3.6–5.6 SMEX); 3.9 time dependence across four Δ (power-law exponent ~0.13–0.19).

**FIGURES_TABLES.md:** Fig 1 model-free ratio & acquisitions; 2 marginals; 3 profile-set decomposition; 4 joint ridge in (ln ρ, ln V); 5 nuisance tiers; 6 residuals by shell; 7 "key figure" (CDMD-fitted cell evaluated at C2 timings); 8 fitted V by dataset/variant; 9 model race; 10 time dependence. Tables 1–5 + S1–S3 (prereg rules, null sims, sub-01 robustness).

**TODO_ANALYSES.md:** must-have — 14-subject nuisance analysis; re-audit _rhoV2x abstract numbers; whole-brain matched CDMD fits ×14; same-subject two-protocol data (Chan et al. 2025 authors); anatomical GM for C2; red-team rebuild of sub-01; χ² in noise units or bootstrap; finer V grid 0.3–0.5 pL. Should-have — preprocess sub-02/03; gradient-nonlinearity correction; TE sensitivity; WAND with denoising; SMEX fitted to library signals ("library as referee"); draw Figs 5, 7–10.

**Inconsistencies in the drafts:** SMEX t_ex range 1.6–69 vs 3–69 ms; floor-ratio definitions; Table 1 numbers tagged RE-AUDIT; prior-free sets from pre-refit 2 Nov audit; Mezzano 2026 MRM publication unconfirmed.

### 3.2 `docs/strategy_2026-11/`
- **Strategy memo §0, §12.5–12.6 (supersede §8):** paper with two-part thesis (second Δ identifies size-like parameter; in GM it is protocol-dependent and stick-exchange predicts better), 4–6 weeks. Revised ranking: (1) firm up volume result on preprocessed data + Chan email; (2) write two-part paper; (3) point library at packed-cell tissue/phantoms with window-stability test; (4) library as referee for analytical models; (5) redirect Fisher to discrimination design or stable tissue. Dropped/deferred: non-exchanging stick add-on, two-diffusivity walker, pooling, emulator, WAND as decisive test, alive-then-dead brain.
- **§8 earlier ranking:** B nuisance reanalysis, A WAND window test, F paper, C held-out-Δ race, D discrimination design, E ground-truth ladder; decision-change table (WAND stable → histology validation; tracking → lead with window result).
- **Explainer:** submission plan "a paper on the benefit of multiple diffusion times, then Fisher-based protocol optimisation, plus rat scans with your FSE sequence"; then "a better paper with two parts", all public data.
- **Catch-up (13 Nov):** draft status (outline, figure plan, 53 refs, first drafts of all sections); owner decisions pending (Chan email, 14-subject runs, commit, outline read).

### 3.3 `docs/council_review_2026-11/`
- **FINAL_MASTER_REPORT_v2 lead proposition:** "The tested mixed-time acquisitions reduce size–density ambiguity within a closed-cell diffusion model, while nuisance sensitivity and cross-acquisition prediction expose limits in interpreting its fitted parameters as tissue measurements." Durable contributions ranked: (1) anatomy of conditional identification; (2) parameter meaning tested by prediction; (3) route to misleading exchange estimates; (4) precision-under-mismatch benchmark; (5) candidate finite-pulse restriction (motional narrowing) mechanism — may enter title if supported. Recommends a methods paper now, conditional on provenance/numerics/uncertainty checks. Roadmap: reconcile evidence → numerics → alternative-substrate transfer & uncertainty calibration → extend CDMD → new acquisition (controlled invariance, pulse width vs time) → biological validation.
- **v0:** paper "organized around" conditional identification; "develop the paper around conditional identification, uncertainty calibration, and controlled transfer"; validated density/volume/metabolic claims premature.
- **HUMAN_READABLE_SYNTHESIS (17 Nov):** both authors recommend a methods paper now; central proposition "the tested mixed-time acquisitions substantially reduce size–density ambiguity within MADI, while nuisance sensitivity, transfer tests and alternative-model controls show why that precision cannot yet be equated with cellular accuracy." Title T10 if no-closed-soma simulation reproduces the volume shift, otherwise T9; "Both papers are worth publishing." Hypotheses A finite-pulse motional narrowing (V-vs-δ surface); B window similarity law (V ∝ t^3/2 → ratio 4.8; t^3/4 → 2.2; tissue → 1); C relaxation/normalisation/packing/omitted compartments (CSF T2; TE 53 vs 77); D disorder + exchange both contribute; E membrane-area quantity mostly arithmetic; F protocol-matched change as biomarker. Decisive-tests table: discrepancy-aware refit; within-CDMD β profile; no-closed-soma substrate; TE-varied acquisition; pulse width varied at fixed effective time. Deprioritised: high-b two-point slope as disorder exponent; short-time S/V.
- **tier2 Opus synthesis v2:** literature value ranked (identifiability anatomy; motional-narrowing account; procedure; not yet: cell size/density/exchange as tissue measures). P0: fix explainer errors; find MADI-II δ, Δ and test scaling (t≈104 ms or δ·t≈3,150 ms²); invariance table across MADI/SMEX/NEXI/SANDIX. P1: cell-free-truth window null ("highest-value single computation"); within-CDMD V(t) ∝ t^β; narrowing check across δ grid; WAND fixed-b shape; discrepancy-aware refit + D_i≠D_e slice. P2: email Chan et al.; δ-varied rat acquisition at fixed Δ; osmotic challenge; frozen reproducible release with figure-to-artefact manifest.
- **tier2 Astra v0:** reconcile evidence with hashes; validate numerics off-grid and timestep; calibrate cohort inference; controlled acquisition-invariance experiment with bidirectional transfer & held-out timing; discrimination among closed-cell / neurite-exchange / disorder / restricted+exchange; reserve cellular/metabolic claims. "build the paper around conditional identification and the limits of parameter transfer."
- **tier1 workers (12):** 04 code audit — "an openly reproducible demonstration of when complementary diffusion times separate model parameters"; 05 skeptic — "freeze a modest, falsifiable paper claim", rerun 14-subject comparison, same-person multi-time scan; 06 trajectory — "reproducible demonstration of conditional identifiability and cross-protocol model failure"; 07 GPU numerics — "carefully bounded demonstration of when effective parameters move with acquisition" + "openly reproducible finite-pulse simulation benchmark"; 08 acquisition — re-optimise under named scanner limits, equal-time comparison, ~420 mT/m needed for b=2500, δ=2, Δ=50; 09 benchmarks — preregistered recovery matrix, free water → restriction phantoms → cells, frozen release; 10 Novikov lens — conditional-identifiability framing, model-free ADC(t) test, ratio-only window test, packing prior, retire absolute-volume headline, rename "prior-free" to "conditional identified set"; 11 Springer lens — express k_io as P and t_ex, add TE/T2 term, rewrite explainer §5 "ambiguous under the pre-registered rule", refit MADI-II protocol, TE-varied same-person comparison; 12 Jelescu lens — calibration null (δ scale, gradient scale, TE-T2, Rician floor), new prereg, discrepancy-aware refit, stratified α, D_i≠D_e slice, identified sets not points; 13 novelty — artefact attribution "the unconventional opportunity" (T11), release exact-truth library as identifiability benchmark, prior-free identified-set reporting standard; 14 narrative audit — verdict table (claim/test/outcome/status), Mitra-type t^(−1/2) short-time ADC check; 15 translational — protocol-matched relative change as biomarker, osmotic/swelling challenge, edema-vs-contralateral stress test.

### 3.4 `docs/critical_review_and_synthesis_2026-12-05.md`
- Refined core question (L9–14): do (ρ, V, k_io) from multi-Δ PGSE represent protocol-invariant properties or window-dependent apparent scales; does a 5D exchanging-neuropil model restore invariance, and which non-PGSE encodings (STE, filtered FEXI, multi-TE) are needed.
- §3.2 manuscript discipline rules: call κ_m on PGSE-only data an "effective neurite exchange rate"; pair identical mask and Rician-debiasing definitions; Rician-debiased CSF-eroded FreeSurfer GM map for C2 sub-01; caveat narrow-cleft step bias; Siemens power check at exact Gmax/fixed TE before scans.
- §4 roadmap: **Paper 1 (T13)**, "In-Repo Complete" — synthesise Fisher Phases 2–3, two_delta_hypotheses, P1.1–P1.4, 1,120-phantom Neuropil-to-Voronoi phase diagram (validity envelope φ_soma ~0.65–0.70, R_s ≤ ~8.5 µm), c2_and_joint18 4-way transfer race; headline: Neuropil_5D restores cross-window soma-volume invariance (V ratio 0.82–1.12) and bidirectional transfer (Δχ²_tr 2.8–6.9 vs Voronoi 18.6–54.6). **Paper 2 (T14)** — Arm A: same-subject TE-locked multi-Δ PGSE + whitened STE + multi-TE on volunteers; Arm B: multi-Δ glioma, predicted spatial phase transition (contralateral φ ~0.23 vs core ≥0.70–0.90).
- §2.6 clinical 80 mT/m multi-waveform allocation 4 b0 / 106 PGSE / 59 STE / 11 FEXI as candidate design result.

### 3.5 `docs/unified_master_synthesis_and_paper_plan_2026-12-05.md`
- §1.1 "Core Question for Paper 1" (L18): do precise (ρ, V, k_io) from multi-Δ PGSE measure acquisition-invariant whole-cell properties, or do open processes push the fit onto acquisition-dependent scales and geometry-induced apparent exchange?
- §4 "Paper 1 — Ready to Finalize Using Existing Repository Data", title T15; abstract blueprint in §2 above.
- Four figures: (1) human time dependence (3-shell contrast C, 14 participants); (2) identifiability vs cross-timing prediction (single vs two-Δ ridges, 2.95°, repeatability paradox, held-out residuals); (3) known-truth substrates (zero-permeability neurite control, restriction-crossing curves, 80% flat-ratio crossing, Sobol error maps); (4) estimator-matched multi-model comparison (Voronoi_MADI, MADI+Stick, SMEX, SANDIX, Neuropil_5D).
- Five pre-submission checks: repeat C on 7 rescans with block bootstrap & b0/gradient sensitivity; within-subject D19→D49 credible-set prediction; rebuild CDMD vs C2 with CSF-eroded masks, Rician-matched powder means, PP SMEX; audit posterior mass in tight-cleft corner (v_i ≥0.95, V ≤0.4 pL) & dimensionless predictors on Sobol table; complete φ_soma transect.
- Open questions to settle before submission (L117–124): credible-set transfer; Rician-matched comparison closing the a_C2 = 0.846 gap; whether φ_soma gradient predicts window sensitivity.
- Paper 2 "Prospective Research-Siemens & Glioma Program" (L149–151): 2A same-participant crossed (δ, Δ) PGSE + whitened STE + multi-t_m DDE/FEXI + multi-TE; 2B fixed-TE multi-Δ glioma, timing-invariance contrast normal cortex (φ ~0.23) vs tumour core, pathology where available.
- Metabolic claim chain (L100–104): four steps needed for any k_io·V / NKA claim; step 1 supported, 2–4 open.

### 3.6 `docs/MADI_paper_proposal_and_evidence_audit_2026-12-05.md`
- Recommendation: first paper as a test of whole-cell interpretation — does the same fitted geometry predict a different timing, and does it recover a known size.
- Central claim to test (L16–17): multiple diffusion times can separate parameters within a closed-cell library while leaving their cellular interpretation acquisition-dependent.
- Publication judgment (L19–20): "There is a credible methods paper here." Does not establish five parameters are necessary, cortical soma volume invariant, a tumour threshold, or membrane-flux vs intraneuronal separation. "The first paper can succeed even if SMEX remains the better predictor."
- Four-test framing (§1): within-model precision, repeatability, prediction across timings, accuracy & specificity.
- Candidate contribution (§6): whole-cell interpretation + quantitative failure in known substrates + uncertainty on the same axes + testable prediction of when interpretation fails.
- §7 "Paper I would submit": Figs (1) paired human contrast dots; (2) single/two-time profiles along constant ρV + held-out residuals; (3) known truth — impermeable straight-neurite, pure-sphere biased-stable, soma-rich accurate-volume, zero-efflux & flat-ratio crossings, Sobol error distribution; (4) absolute held-out errors for Voronoi/SMEX/SANDIX/neuropil + soma-volume & exchange uncertainty. Glioma, waveform optimisation, speedups, mapping → supplement/follow-up. Priority table: lock contrast & masks + retest; fit-one-predict-other both directions; anatomy-only masks; point/posterior-mean/predictive scores with absolute held-out error primary; tabulate agreement/size/rate error/numerical-risk flags. Reviewer-perspectives table (diffusion theory, exchange modelling, MADI developer, statistician, neuroanatomist).
- §8 beyond first paper: long process segments with different distant connections (first-passage calc); crossed pulse widths × separations, predict withheld timing, shared-b and shared-q pairs; waveforms maximising permeable vs impermeable branched disagreement (LTE vs STE, DDE mixing time); reassess clinical 180-volume pilot; glioma as independent validation (timing agreement vs size accuracy); "What would genuinely change the field?" — a transferable rule predicting when cellular interpretation fails and which encoding resolves it, or proof no local measurement recovers whole-cell identity.
- Divergence noted: synthesis calls Paper 1 "Ready to Finalize"; audit calls it a draft and exploratory.

### 3.7 `docs/MADI_independent_review_2026-12-06.md`
- Editorial decision (L5–9): "Pursue a methods paper. Revise the claim before submission." Reject validated cortical permeability / tumour phase-transition claims.
- Proposed question (L17): when does a precisely estimated Voronoi volume describe the full cell vs the length scales accessible during acquisition? Title T18. Every figure should separate precision, repeatability, prediction, compatibility, accuracy.
- Headline claims: cortical contrast sign repeats 14/14 and 7/7 (exploratory); within-CDMD near-best sets overlap (T median 0.86) but transfer fails; copy-the-source-signal beats neuropil posterior average (2.60 vs 4.42); soma-volume ratio prior-dependent 0.996/1.116/1.413; regional soma-rank association null (V1 removal gives 0.833).
- Section ideas: "How more data can give a more precise wrong answer"; "Why changing the pulse width matters"; "Which exchange time?" table; "A sharper test of whole-cell integration"; phantom section ("A model can assign positive efflux to a substrate with zero crossings"; 54/105 miss sphere volume in ≥1 window).
- Novelty claims to avoid: "exchanging neurites are novel", "FEXI requires membrane crossings". Potential contribution: quantify when MADI becomes falsely precise; separate source ambiguity from incompatible acquisitions; practical warning criterion; connected-cell mechanism.
- Simulated peer review: "Which mean volume?", "Which signal average?".
- Submission plan (5 tests): exploratory sign/compatibility with retest & block uncertainty; rebuild C2 anatomical comparisons with copy/SMEX baselines; numerical convergence & independent refits; one-factor-at-a-time compact vs finite-process geometries; same-people same-TE timing experiment with reserved timing.
- Four figures: what the scanner measured / what one timing constrains / what the geometry confounds / what actually predicts.
- Questions for subsequent work: local restriction moment vs mean size; E[k_io V] transfer; joint posterior vs marginals; few-component signal models vs copying; morphology/diffusivity effects on apparent exchange time. Dataset ideas: WAND extra separations; Chan et al. paired protocol.

### 3.8 `docs/MADI_reconciled_assessment_2026-12-06.md`
- Decision (L7): "Proceed with a methods paper on the physical interpretation of MADI." Headline: "A second diffusion time can constrain a volume parameter even when the tissue contains no compact cell of that volume." Title T20.
- Hypothesis (L14): compact cells link volume, surface and confinement time; a long thin process changes whole-cell volume but not transverse confinement.
- Evidence-to-conclusion table (5 human-section conclusions); controlled counterexample (ideal stick target → V 0.318–0.508 pL, efflux 24–45 s⁻¹) to lead.
- Rate calibration: √(6/π)≈1.38 is an area-calibration question; omit "10–20-fold surface-area" claim.
- "What the paper should carry forward" (5 items): lead with counterexample + residuals; connected-substrate whole-cell vs local test; human evidence in two parts; fair chance for simpler models (copy, SMEX, prior sensitivity, V1-removal); postpone metabolic/clinical claims (pilot 0.0344 vs truth 0.020).
- Literature positioning: Burcaw et al.; CEXI; multi-TE IMPULSED; Mezzano, Jallais, Oliveira; spine simulations; FEXI in neurons.
- "What would change the verdict?" — four branches. Next study pointer: `docs/Opus_Terra_connected_cell_Sol_prompt.md`.
- Rejected/downgraded: universal 1.382 rate correction; 80% efflux "artificial"; high soma share guarantees accurate volume; anatomical transect as future work.

---

## 4. Brainstorm / idea lists

### 4.1 Blind brainstorm, 1 Nov (18 directions) — `analysis/post_abstract_strategy/sources/blind_report_next_directions.txt`; status in strategy memo §3.3
1 dimensionless library reduction + kurtosis-peak rule for choosing Δ (★); 2 prior-free identified sets single vs two Δ (★); 3 repeatability–shrinkage identity as noise-model audit (★); 4 report membrane surface density S_V instead of count; 5 k_io as ECS-weighted composite of two pathways; 6 equal-cost vs equal-shell accounting (TE 77 penalty); 7 posterior-predictive residuals by Δ as misspecification test; 8 head-to-head vs SANDIX/NEXI/SMEX on held-out Δ; 9 global census of signal collisions; 10 hierarchical pooling as substitute for second Δ; 11 reopen discarded low-b shells and v_i floor 0.40; 12 residence-time distribution instead of single efflux rate; 13 joint diffusion–relaxation library; 14 discrimination design via δ at fixed Δ−δ/3; 15 differentiable emulator carrying simulator error; 16 κ_io–V scaling as passive vs active discriminator; 17 osmotic perturbation at fixed cell count; 18 estimate the change (BENCH-style).
Status after 2 Nov: kept/promoted 1,2,3,4,7,9,14,17,18; closed 5,6,16; reframed 8 (needs ≥3 Δ); demoted 10; killed 15; deferred 11,12,13.

### 4.2 Strategy memo post-2 Nov directions — `docs/strategy_2026-11/post_abstract_strategy_2026-11-12.md` §7
- A window-tracking test on WAND (branches: track / stable / split); B nuisance-robust reanalysis (three tiers, stratified α); C out-of-sample model race on held-out Δ; D design for discrimination (short Δ 6–10 ms and/or short δ); E ground-truth ladder: water-phantom Δ null → k=0 emulsion/microbeads → cell pellets ± aquaporin + osmotic series → alive-then-dead rat with sham; F the paper (T6).
- §7.8 preserved: matched-q ratio; repeatability–shrinkage diagnostic as a stand-alone model-agnostic method paper on NODDI/SANDI/NEXI ("second paper, not first"); replicate-residual decomposition; residual-subspace PCA; polydispersity as cause of amplitude >1; transfer prior from two-Δ cohort to Mayo glioma; refit with v_i 0.75–0.85; emulsion & AQP1-pellet phantoms; histology stereology for ρ; D_i≠D_e walker; residence-time recording; joint diffusion–relaxation library; OGSE/DDE libraries; digitise/request Springer curves; Bretthorst hybrid posterior; BENCH change inference; tumour as library's natural home.
- §9 unresolved questions: V tissue vs window? amplitude >1? D0′≈1.7–1.9 real? high-b tail misfit? Springer ~10× gap? single-Δ19 k_io anti-correlated with nine-shell? b=50 excess? rat two-Δ narrowing vs b≥4000 artefact? Lee 2025 prefactor? _rhoV2x numbers re-audit?
- Explainer: open ideas — phantoms (free water, restricted non-exchanging, cell pellet), packed-cell tumour model; shelved — WM library, emulator, pooling, two-diffusivity walker, alive-then-dead brain.

### 4.3 G1 physics ideas — `analysis/post_abstract_strategy/agent_reports/G1_ideas_physics.md`
1 recover Springer's cortical point through CDMD pipeline (top); 2 free D0 by exact scaling (D0 as prior on size); 3 protocol attractor (human/rat coincidence reads out protocol); 4 matched-q two-Δ comparison; 5 polydisperse zero-exchange null; 6 exchange-free stick null (slow D_par); 7 amplitude split (a=1.13 normalisation vs misfit); 8 first form-factor zero at Δ19 (D0-free size); 9 slow extracellular compartment (D_e 0.2–0.5); 10 permeability plausibility (P = 130 µm/s implied). Ranking 1, then 2 and 7.

### 4.4 G2 experiment ideas — `agent_reports/G2_ideas_experiment.md`
Hypotheses H_A passive exchange, H_B restriction artefact, H_C active cycling, H_D window-set size, H_E sequence artefact. E1 impermeable water-in-fluorocarbon emulsion (top); E2 packed RBC hematocrit series; E3 isogenic AQP1 HEK pair; E4 ouabain/ATP depletion; E5 rat terminal ischaemia time course; E6 mannitol osmotic challenge; E7 sequence-artefact floor on emulsion (FSE, pvecho, vendor SE); E8 gradient/b/D0 calibration; E9 rat two-Δ protocol arithmetic (Δ15/40, b≤4000); E10 osmotic size titration of one cell line; high-risk: histology-matched in-situ ground truth (~10× ρ gap).

### 4.5 G3 inference ideas — `agent_reports/G3_ideas_inference.md`
I1 discrepancy-aware likelihood (GP or sandwich); I2 replicate-residual decomposition (7 rescans); I3 leave-one-Δ-out predictive comparison (WAND); I4 discrimination design by mutual information; I5 repeatable-but-not-identifiable diagnostic (RR, SI, BS); I6 hierarchical pooling; I7 identified sets & robust functionals; I8 parametric negative controls (stick+sphere truths, "do first"); I9 scale-free apparent-V test; I10 amplitude/normalisation audit.

### 4.6 G5 adjacent-field ideas — `agent_reports/G5_ideas_adjacent_fields.md`
Top three: non-exchanging polydisperse null-truth test; scaling of fitted size with Δ (V ∝ Δ^1.5); packing-fraction constraint from ECS (v_i 0.75–0.85). Per field: petrophysics short-time expansion; colloid v_i conservation (PCMBS, osmotic series); SAXS-style cumulant audit; MRF dictionary coherence/SVD rank; PK structural identifiability; astronomy blinding & tension tests; seismology resolution kernels; TMA+ and EM ground truth; shutter-speed relaxometry; climate emergent constraint. Wild: Bayesian model average over geometry classes.

### 4.7 G4 hostile review — `agent_reports/G4_hostile_review.md`
Structural: ρ not independent (ρ = v_i/(1e-6 V)); V is a diffusion-time matching variable; k_io largely a restriction offset. Expert A (NEXI/SMEX): missing neurites; two-Δ gain is restriction not exchange; no soma/disorder; rejected at thermal noise; TE/T2 ignored; k_io outside published range. Expert B (MADI originator): single-Δ prior-dominated; active cycling untested; Springer disagreement dismissed; noise model; fixed D0; n=7 repeatability. Expert C (referee): prior unstated; identifiability asserted (proposes Jacobian SVD); misspecified likelihood; no SBC calibration; forking paths; small n. Drop list: "narrows exchange", "k_io reports active cycling", "cell density map", ρ as independent, "identifiable", rat in-vivo values, scale-free explanation, claims MADI II values wrong. Failing premises of the abstract: library models exchange; k_io measures exchange; posteriors describe uncertainty; numbers reflect current analysis; generalisation beyond one dataset.

### 4.8 BRIEF / BRIEF2 / BRIEF3, R1 — `agent_reports/`
BRIEF/BRIEF2 frame the state of evidence; BRIEF3 records the window-test rule (V ratio <0.65 & k ratio >1.3 = tracking) and C2/CDMD V 0.42–0.58, k 1.46–2.25. R1 records the owner mindset pre-submission (paper on multi-Δ benefits; no-colon titles).

### 4.9 Lab meeting 20 Nov 2026 — `analysis/post_abstract_strategy/lab_meeting_2026-11-20/speaker_notes.md`
Sections: Connectome 2.0 intro; parameter maps (2 subjects); cortical marginals/profiles; alternative-substrate SMEX experiment (72 tissues). Optional figures: size-vs-count rotated posterior; restriction/exchange compensation (S49/S19 = 2.014 at k=0, ~50 s⁻¹ needed). Wording: "MADI can require substantial nominal exchange even when the generating tissue barely exchanges."; hedge "does not demonstrate that human cortex lacks somas."

### 4.10 task.txt (Astra 6.2 orchestrator prompt) — `task.txt`
Four workstreams: P1.1 14-subject LOSO discrepancy + T0/T1/T2 tiers + voxelwise CDMD→C2 transfer; P1.2 within-CDMD β-profile + library phase-kurtosis surface; P1.3 GPU MC audits (off-grid interpolation, cleft step size, detailed-balance walk D_i<D_e); P1.4 14-subject Springer reconciliation. Output SUMMARY_REPORT.md (800–1200 words). (These ran; results are in `analysis/priority1_audits/`.)
