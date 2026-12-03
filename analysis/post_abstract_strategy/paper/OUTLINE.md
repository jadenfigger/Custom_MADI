# Paper outline (lead's design, 13 Nov 2026)

Status: first outline. Everything in `paper/` is a draft built only from numbers already in the repository; nothing
here has been rerun for the paper. Companion files: `FIGURES_TABLES.md`, `METHODS_draft.md`, `RESULTS_draft.md`,
`INTRO_DISCUSSION_draft.md`, `REFERENCES.md`, `SOURCES.md` (file and line for every number), `TODO_ANALYSES.md`.

## Working title

What a second diffusion time identifies, and what it does not, in simulation-library diffusion models of human grey
matter

(Alternative, plainer: A second diffusion time identifies the size parameter of a simulation-library diffusion model,
but in grey matter that size depends on the diffusion times used.)

## Thesis in three sentences

1. In a Bayesian fit of a Monte Carlo library of permeable, closed cells, one diffusion time leaves the split between
   "few large cells" and "many small cells" undetermined, and a second diffusion time determines it; this holds without
   any prior, with a free signal amplitude and diffusivity scale, and with a measured error model.
2. In human grey matter the size so determined is not a tissue constant: the same pipeline and the same b-values give
   about 0.75-0.88 pL at Δ 19/49 ms (CDMD) and 0.37-0.40 pL at Δ 13/30 ms (three Connectome 2.0 subjects, one of them
   analysed raw and preprocessed), and a cell fitted at one pair of diffusion times fails to predict the other, where a
   stick-exchange model predicts it several times better.
3. So a second diffusion time is necessary for these models and is not sufficient for a cytometric reading in grey
   matter; the parameters are apparent, protocol-dependent quantities there.

The Task 1 result (memo section 12.9) lets part (ii) be stated as a finding, with the between-dataset caveat. It is not
a "careful null".

## What is claimed, and how strongly

| Claim | Evidence in the repository | Strength to write |
|---|---|---|
| A. One Δ leaves ρ and V weakly determined; more b-values at that Δ barely help | 14 subjects, abstract outputs; 2 Nov audit | Firm (14 subjects) |
| B. Three shells over two Δ narrow ρ and V two- to four-fold; nine shells more | Same | Firm for V; for ρ at three shells conditional on fixed amplitude (1.6x with amplitude and diffusivity free, one subject) |
| C. The gain is prior-free and lies along ln(ρ/V); packing fraction does not improve | 2 Nov audit (profile sets, coordinates) | Firm (14 subjects) |
| D. Repeatable is not identifiable | Abstract test-retest; audit | Firm |
| E. The model is rejected at thermal noise; σ_m is a tolerance about twice thermal | Audit; one-subject error model | Firm as a statement about misfit |
| F. Δ19-only high k_io is an estimator bias, not Δ-dependent exchange | Audit simulation | Firm |
| G. Most of fitted k_io offsets the model's own restriction | Audit arithmetic; memo section 0 item 3 | Arithmetic firm; interpretation ours |
| H. Fitted V halves at shorter diffusion times | CDMD sub-002 vs three C2 subjects; preprocessed control; robustness | "Likely": one CDMD subject in the matched comparison, different subjects, scanner, TE |
| I. A stick-exchange model predicts across diffusion-time pairs about 3-14 times better than the cell library (by direction and subject) | Three-way race, both directions, three C2 subjects | Same strength as H; χ² is relative (σ_m units) |
| J. Neither model yields a stable exchange parameter | k_io ratio 0.9-1.8; SMEX t_ex 3-69 ms | Firm as instability; no claim about biology |

Novelty wording allowed by the memo's literature search (sections 6, 12.4; moderate confidence, abstract-level for
much of it): "we found no prior report" of (a) prior-free identified sets for a diffusion microstructure model, (b) a
controlled demonstration that a single-size permeable-cell fit returns a protocol-dependent volume. Do NOT claim that
multi-Δ has never been used with simulation-trained estimators (Nedjati-Gilani 2017; Hill 2021 exist); the claim is
restricted to published MADI-type library implementations.

## Section-by-section argument

### Introduction (about 600 words)
1. Exchange and cell-size models of grey matter: analytical (Kärger, NEXI/SMEX, SANDIX) and simulation-library (MADI).
   What the library promises: k_io, ρ, V from a single direction-averaged decay.
2. The gap: published library implementations use one diffusion time; whether one Δ identifies three parameters has
   not been tested with the posterior; analytical-model literature already knows exchange and restriction trade off
   and that time dependence carries the information (Olesen 2022; Jelescu 2022; Chan 2025; Dong 2025).
3. Two questions: (i) what does a second Δ add, measured without leaning on the prior or on a fixed noise level;
   (ii) is the parameter it identifies a property of the tissue, tested by changing the diffusion-time pair at fixed
   b-values.
4. One-paragraph summary of findings and of the limits (public data only; between-dataset comparison for (ii)).

### Methods
1. Data: CDMD (14 subjects, 7 retest); Connectome 2.0 `ds007739` (sub-02, sub-03, raw) and `ds006181` (sub-01, raw and
   preprocessed). Acquisition table.
2. Library: independent implementation of the contracted-Voronoi permeable-cell Monte Carlo; parameter ranges; D₀ = 3;
   interpolation; 2x ρ/V refinement; protocol-matched libraries; the b-scaling law used to free D₀.
3. Inference: prior; Gaussian likelihood with σ_m; posterior summaries (mean, SD/mean); prior-free profile-likelihood
   sets; nuisance tiers T0/T1/T2; measured thermal-plus-discrepancy error model.
4. Protocol comparison: seven protocols; matched shell counts; regions (FreeSurfer).
5. Cross-protocol test: common pipeline (per-volume noise from the b = 50 odd/even split, floor corrections, voxel
   rule, class-median fits); pre-registered rules (two files, with what each asked and what was met); raw versus
   preprocessed control; out-of-sample χ²; three-way model race (cell library; + stick; SMEX) with bounds and starts.
6. What was exploratory versus pre-specified (stated plainly).

### Results
R1. Model-free: signal falls with Δ in grey matter (abstract Fig. 1). 
R2. One Δ versus two: posterior SD/mean per protocol (abstract Table 1), then prior-free 95% sets (decades of ρ).
R3. Where the information lies: ln(ρ/V) improves, v_i does not at three shells.
R4. Robustness to nuisances (one subject): tier table; smallest arm-averaged ratio 1.55 (least favourable single pairing 1.28); diffusivity scale not identified.
R5. Fit quality: rejected at thermal noise; discrepancy 0.74-2.97x thermal; residual structure in b.
R6. k_io: Δ19 bias is an estimator effect; restriction-offset arithmetic.
R7. Changing the diffusion-time pair: V table across CDMD and three C2 subjects; raw versus preprocessed; robustness;
    k_io not consistent.
R8. Model race: separate, joint, out-of-sample both directions; stick add-on; SMEX parameter instability.
R9. Model-free time dependence across the four diffusion times (power-law exponent about 0.13-0.19 at b about 4250;
    WAND 0.17-0.20) — marked as supporting, uncorrected data.

### Discussion (about 1000 words)
1. What the second Δ does: resolves size versus count; why b-values at one Δ cannot (2-3 independent numbers).
2. Protocol advice for library methods, and its limit.
3. What the fitted volume is: an apparent length scale set jointly by tissue and diffusion-time window; relation to
   Ramos-Llordén 2026 (apparent soma radius and axon diameter move with protocol) and to NEXI t_ex growing with window
   (Chan 2025).
4. Why closed cells fail across windows in grey matter: neurite (stick-like) signal; exchange parameter doing the work
   of geometry.
5. Where a cell library should work: packed-cell tissue, phantoms; the library as an exact finite-pulse reference for
   analytical models.
6. Limitations (must all appear): one CDMD subject in the matched comparison; different subjects, scanner, TE 53 vs
   77 ms; nominal b-values, gradient nonlinearity; signal-based voxel class; σ_m-unit χ²; discrete grid; exploratory
   controls; rule history (first rule's exchange half not met; second rule met with the CSF-mask blemish); one-subject
   nuisance analysis; WAND not usable for fits.
7. What would change the conclusion: same-subject two-protocol data; a 14-subject nuisance analysis.

## Journal-neutral notes

- Magnetic Resonance in Medicine: 5000-word limit, structured abstract, Methods before Results; the cross-dataset
  part must be framed as a technical finding about model validity; fewer figures (max 10 figures+tables).
- Imaging Neuroscience: no hard length limit, data/code availability statement expected, room for the full
  robustness tables in the main text; closest to the NEXI/SMEX readership (Uhl 2024, Chan 2025 are there).
- NMR in Biomedicine: home of the MADI papers; the paper would read as a direct methodological follow-up and critique;
  expect a reviewer from the MADI group; put the D₀ and σ_m issues early.
- For all: Bayesian framing kept (posterior SD/mean as the main uncertainty summary, as the PI prefers), with the
  prior-free sets as the guard against "it is just the prior".

## Voice

Plain and direct. No "novel", "striking", "remarkably". Say "likely" where the evidence is between-dataset. Report
numbers with their unit and their n. Short sentences. First person plural.
