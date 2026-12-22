# R3 · Identifiability · review

- Reviewer: R3 (Identifiability) | Date: 2026-12-16 | Model and session: DeepSeek V4.1 Flash (ASU), fresh session at repo root | Reading order: E-WIN, E-COH, E-RES
- Files read: `docs/research_campaigns/exchange_identifiability_2026-12/review_packet.md`; `research_decision_record.md` (1–400); `analysis/2026-12-14_cdmd_estimator_audit_v2/src/core.py`, `prereg.md`, `verify_cdmd_audit_v2_stageB_output.txt` (700–839); `analysis/independent_review_2026_12_06/audit.py`, `within.csv`; `analysis/two_delta_hypotheses/FINDINGS.md`, `outputs/a2_profile_sets.csv`, `outputs/b2_library_pca.csv`; `analysis/reconciliation/working_notes/estimator_brainstorm/round2/round2.md`; `analysis/astra_campaign/reports/post_campaign_ideas.md` (105–184); `analysis/post_abstract_strategy/probes/pas.py` (1–44); `madi/walker_gpu.py` (35–74); `docs/deviations_from_paper.md` (70–129).
- Commands and calculations run: read-only `read`/`grep`/`glob`; pure-numeric Code Mode JS (no shell/Python in this session): re-derived the minimax-regret median/max from `within.csv`; E-WIN hazard and window-average crossing demonstrations; a two-window non-identifiability grid. No fits, no simulations, no library-array reads.
- Deviations: no Python interpreter and no shell, so I could not inspect `.npz` arrays or run `git`; library claims rest on text outputs and code. Everything else followed the prompt.

## 1. Verdicts

| Experiment | Verdict | Confidence | One-line reason |
|---|---|---|---|
| E-WIN | redesign before running | medium | Its two toy observables are not interchangeable; "genuine crossing" is undefined until one is fixed, and the A1/A2 bridge confounds window with b. |
| E-COH | run with listed changes | medium | The right question and the only experiment aimed at the identifiability problem, but its composition law is unanchored and its "true geometry" control is the known adverse control. |
| E-RES | redesign before running | medium | Its central hypothesis is already contradicted for the composition perturbations that matter: zero residual with near-total order damage is the dominant A1 in-bank regime. |

## 2. Findings

| ID | Experiment and step | Finding | Severity | Evidence |
|---|---|---|---|---|
| F1 | all three; any rate-ordering claim | The between-person differences being ranked (s_b = 2.34 and 2.59 s⁻¹) are ~25–55× smaller than the profile-likelihood 95 % interval for the same quantity in the same arms: 130 s⁻¹ for a 3-shell single Δ (includes k=0), 90 s⁻¹ even for the mixed 2+1 arm A3, 60 s⁻¹ for nine shells. The per-arm ordering is therefore a prior/geometry functional, not a rate identification. E-COH is the one design that addresses this; E-RES and E-WIN nonetheless read orderings as rate evidence. | blocking | `analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv:2,18,44,60,86,102,128,144`; `research_decision_record.md:60-66`; [executed, historical] |
| F2 | E-RES question and step 2 | Zero residual with damaged order is not an edge case; it is the dominant A1 in-bank regime. A fixed-rate geometry shift has exactly zero residual yet gives false gaps in 0.998 of A1 cases (0.000 in A2). An independent Class 2 construction shifts 5 % of baseline signal between environments and mimics a 60→70 step; its best possible distance at the 192-measurement budget is 2.247, below the 2.4865 needed for 80 % power (≤72.6 %), and the decisive shell differs by 0.0007 ≈ 0.06 σ_m. E-RES must sample the vanishing-mixing limit or it will select perturbations by detectability. | blocking | `verify_cdmd_audit_v2_stageB_output.txt:722,726` [executed]; `round2.md:25,27,47` [Class 2, hypothesis-generating] |
| F3 | E-COH step 5 | "True voxel geometry supplied" is the recorded adverse control, not a validation. With geometry fixed, the ordinary posterior gives 0/28 opposite pairs but median false gaps 10.49–22.92 s⁻¹ ordered inversely to packing; at fixed geometry the A1 posterior fails to rise for 5 of 8 noiseless 1-pL geometries at 60→70. It cannot separate estimator bias from information loss because the rate stays unidentified even with geometry known. | major | `research_decision_record.md:87-95` [accepted]; F1 profile sets |
| F4 | E-COH step 2 | The population composition law is free. The human data already contain the ingredient that would make a zero-rate-variation cohort reproduce the inversion: fitted v_i and V are stable across arms (+0.899/+0.811), while A1 and A2 differ sharply in composition sensitivity (−5.57 vs +0.20 s⁻¹ median shift for a fixed-rate v_i shift). "Modest and broad geometry spread" does not pin this; without anchoring to the observed fitted-v_i spread the result cannot falsify anything. | major | `research_decision_record.md:79`; `verify_cdmd_audit_v2_stageB_output.txt:722,726` |
| F5 | E-WIN steps 1–2 and 4(i) | The two toy observables can disagree. For one pair the instantaneous hazard reverses between 19 and 49 ms while the window average does not; at 100 ms the same pair is ordered oppositely by the two (hazard 10.01 vs 6.67, window average 16.93 vs 27.73). The weights-only control is an algebraic identity (both observables are monotone in w at fixed rates), so it has no power. | major | Appendix derivation; self-generated arithmetic |
| F6 | E-WIN step 3 | A1 and A2 share no b value, so the bank bridge cannot attribute a fitted reversal to the observation window. A common-b triplet exists only as a numerical Cartesian-product cell; 6750 at 19 ms is flagged infeasible (≈307.6 mT/m). | major | `review_packet.md` §3.1; `research_decision_record.md:188` |
| F7 | all; E-COH steps 1 and 5 | Same-bank, on-grid inverse crime. A truth drawn at a library node is an exact candidate with zero residual; the noiseless forward-lookup check therefore passes by construction. On-grid truths are already a named plausible cause of miscalibration, and the refined bank is a deterministic interpolation of the original. | major | `pas.py:21-29`; `FINDINGS.md:137`; `review_packet.md:232-234` |
| F8 | E-RES steps 3–4 | The residual scale is not commensurate with the degeneracy. Cortical minimax regret is 0.38–2.46 σ_m² (median 0.86), i.e. many candidates are compatible within ~1 χ². The design compares perturbations "at similar signal distance" but not residual change against candidate-to-candidate regret, and does not report near-minimizer multiplicity. | minor | `within.csv` P11 cortical_GM rows, median/max re-derived; `review_packet.md` §4 |
| F9 | E-RES step 5 | A two-constituent fit is underdetermined on the arms as fitted: ≥6 parameters for 3 observations per arm. It is meaningful only on the nine-shell union, and even there it needs a stated parameter count and a profile/identifiability check; one case is not evidence. | minor | `review_packet.md` §2.2, §3.1 |
| F10 | E-COH step 1 | Prior mass and k-grid density are not specified. q = ρV dlnρ dlnV dkio with piecewise-linear dkio (density changes at 30 s⁻¹); the refined grid has ~4× the nodes. Total-mass preservation (0.02 %) is claimed but per-node mass is not; at width 0.001 the grid changes the opposite count from 62/91 (refined) to 41/91 (original). | minor | `FINDINGS.md:54`; `research_decision_record.md:137`; `review_packet.md` §2.2 |
| F11 | all | CSF is outside the model yet is the most plausible in-vivo composition confound, and its damage is already quantified: voxel false-gap fractions 0.114→0.490 (A1) and 0.055→0.240 (A2) for f = 0.05→0.20. E-RES's perturbation list and E-COH's composition law omit it. | minor | `verify_cdmd_audit_v2_stageB_output.txt:751-753,773-775` |

## 3. Falsification attempts

| Target | Method | Refuting result (stated before looking) | Outcome | Evidence |
|---|---|---|---|---|
| E-COH §1/§5: "Keep every truth in the fit support … noiseless forward lookup check for the generating node" validates the benchmark | Check what a truth at a library node implies for the likelihood | I would have had to find that off-grid truths are feasible, or that the generating node is not an exact candidate | Refuted: truth is an exact candidate, so lookup residual is 0 by construction; on-grid truth is a known miscalibration cause | `pas.py:21-29`; `FINDINGS.md:137` |
| E-COH §5: "repeat a small subset with true voxel geometry supplied and the same rate prior conditional on geometry" locates the failure | Compare with the recorded fixed-geometry controls | I would have had to find that fixed geometry preserves a meaningful rate ordering | Refuted: 0/28 opposite but 10.49–22.92 s⁻¹ false gaps ordered inversely to packing; 5/8 A1 fail to rise at fixed geometry | `research_decision_record.md:87-95` |
| E-RES question: "Is a detectable failure to fit the signal a useful warning that the fitted exchange ordering is wrong?" | Executed in-bank v_i-shift control; Class 2 mixture distance | I would have had to find no case of large order damage at near-zero residual | Refuted: 0.998 A1 false gaps at zero residual; best 192-measurement mixture distance 2.247 below the 2.4865 threshold | `verify_cdmd_audit_v2_stageB_output.txt:722`; `round2.md:27,47` |
| E-RES §4: "check the false alarm rate on fresh pure draws" bounds the relevant error | Ask whether pure-draw false alarms bound false negatives | I would have had to find false alarms and false negatives symmetric | Refuted: pure draws contain no perturbation, so they say nothing about the missed-damage rate | Logic; F2 |
| E-WIN §2: "Vary weights alone with the same two rates as a negative control for hazard crossing" is a meaningful check | Analytic monotonicity in w at fixed rates | I would have had to find a weights-only pair that crosses | Refuted/vacuous: both observables are monotone in w for all t, so the control cannot fail | Appendix |
| E-WIN §4(i): tabulating "toy hazard and window-average order" gives two independent checks | Construct one pair, evaluate both | I would have had to find that they always agree | Refuted: hazard reverses at 19/49 ms where the window average does not; opposite order at 100 ms | Appendix |
| E-COH §1: "Use the refined bank if feasible" as independent truth | Check whether the refined grid is an independent simulation | I would have had to find it was independently generated | Refuted: deterministic Clough–Tocher interpolation of the original; original nodes appear retained | `review_packet.md:232-234`; `research_decision_record.md:217` |

## 4. Recommendations

1. **Re-scope all three around the identified width (F1).** For every case, report the profile-likelihood interval for k and the ratio of the between-person difference to that interval. Any ordering that lives inside the interval is an estimator/prior statement, not exchange. A design that cannot report this ratio is not a rate experiment.
2. **E-COH: make the anchored composition law primary (F4).** Use "constant rate, composition varying across people" as the lead law; draw person-level composition from the observed fitted-v_i spread (obtainable from the audit's existing 4,096-prefix outputs, no subject reads); pre-register 76/91, r_s = −0.82 and the 27/27 above-margin screen before the first cohort. This is the cheapest test that can surprise us, and it follows directly from the −5.57/+0.20 sensitivity asymmetry.
3. **E-COH: replace the "true geometry" control (F3).** Supply the true rate and let geometry be free, and report the profile width of k at the true geometry. Keep fixed geometry only as the labelled adverse control, not as validation.
4. **E-RES: change the primary endpoint to the false-negative rate (F2, F11).** Title the quantity P(low residual ∧ damaged order). Sample mixing fraction from 0 upward, including the in-bank geometry-shift limit; add CSF at f = 0.05/0.10/0.20 from the existing control. The question is not whether residual can warn; it is how small a composition change escapes the warning.
5. **E-RES: calibrate residual against degeneracy (F8, F9).** Report near-minimizer multiplicity and compare residual changes with the 0.38–2.46 σ_m² regret scale, not only with noise. Run the two-constituent fit on nine shells with a stated parameter count and a profile check.
6. **E-WIN: fix one observable and derive the condition (F5, F6).** Choose the window average as the attenuation analogue, state that the hazard is not what PGSE measures, and replace the grid with the analytic rule: two specimens cross iff the orderings of mean rate and slow rate differ. Drop the claim that A1/A2 isolates the window.

## 5. Replacement experiments

### 5.1 E-RES replacement · `residual-false-negative`

**Question.** At what composition change does the nine-shell residual stop warning of A1/A2 ordering damage?
**Design.** Original bank, nine shells (5 at 19 ms, 4 at 49 ms). 40 outcome-independent geometries; for each, mixtures (1−f)·S(g,60) + f·S(g′,60) at the SAME rate with g′ a fixed-rate neighbour, f ∈ {0, 0.01, 0.02, 0.05, 0.10, 0.20}; plus the in-bank geometry shift (f→0 limit), CSF at 0.05/0.10/0.20, and a sham. Fit V0 on A1, A2 and nine shells. Record scaled residual, near-minimiser count, gap and ordering.
**Falsifier.** If P(low residual | ordering changed by >margin) > 0.5 at every f above the detection floor, residual is not a warning.
**Cost.** ~20 min local CPU (3–9 columns, 40×6×3 fits).
**Outcomes.** Low → residual usable as a gate. High → report the smallest f at which it becomes usable and the extra observable needed.
**Better than original.** It measures the error that matters (missed damage), includes the in-bank limit, and avoids selecting perturbations by detectability.
**Constraint.** None beyond Track 0.

### 5.2 E-WIN replacement · `crossing-condition`

**Question.** Does a single-rate fit reverse only when the underlying observable reverses?
**Design.** Use the analytic rule (crossing iff mean-rate and slow-rate orderings differ). Select pairs that (a) cross inside 19–49 ms, (b) cross outside, (c) never cross. Compute the window average only; hazard as diagnostic. Build the bank signal as a same-geometry convex combination at the fitted common-b triplet; fit V0 with geometry known and free.
**Falsifier.** A fitted reversal on a non-crossing pair with geometry known.
**Cost.** ~15 min CPU.
**Outcomes.** Reversal without crossing → inference; coincidence → the single rate is adequate on that family.
**Better than original.** Removes the undefined "genuine crossing" and the b/Δ confound; replaces a grid search with a proof.
**Constraint.** None.

## 6. Packet issues

- The packet never gives the identified width of k. It reports the human s_b and margins (§2.5) and the proxy decomposition (§2.6) but omits the profile-set table already on disk (`a2_profile_sets.csv`), which is the single most decisive identifiability fact for all three designs. That is an omission, not an error.
- §2.2 flags that reviewers should verify the prior weights but does not state the refined-grid per-node mass or whether the original 369 nodes are retained (1463 is close to 4×369, suggesting they are). Both matter for F7/F10; I could not verify them.
- §4 quotes the minimax excess (median 0.86, max 2.46) without units or near-minimiser counts; a reader can take 0.86 as a signal-to-noise ratio rather than σ_m².
- §2.4 names the within()-style candidate path but not `pas.Lib`, which renormalises q after the v_i filter. Minor, but it is the path `within()` actually uses.
- Mild steer: the common text (§7.0) and E-COH §1 presuppose the refined grid as the default. No anchoring from the withheld material was detectable; I did not open it.

## 7. Limits of this review

- No Python interpreter or shell in this session. I could not open the `.npz` libraries, run V0 or any fit, or use `git`. All library facts come from text outputs and code; the profile sets and PCA are historical executed outputs (2026-11) whose provenance I did not re-run.
- I did not open the withheld source document, `reviews/`, `reconciliation/`, `synthesis/`, other prompts, `data/subjects/**`, `truth_*` or `node_modules`. I did not contact other sessions.
- The mixture-distance numbers are Class 2 working notes; I use them only to establish that a near-degenerate perturbation exists, not as a magnitude for people.
- I could not verify the refined-grid per-node prior mass, node retention, or the per-person fitted-v_i spread (the +0.899 correlation is taken from the RDR).
- The E-WIN algebra is about the toy only; it says nothing about PGSE.

## Appendix

E-WIN toy (self-generated, no repository data):

```js
P(t,w,a,b)  = w*exp(-a*t) + (1-w)*exp(-b*t)
haz(t,...)  = (w*a*e^{-at} + (1-w)*b*e^{-bt}) / P(t)
wavg(t,...) = -ln(P(t))/t
```

Both are monotone in w at fixed (a,b), so the weights-only control cannot cross.
Pair A = (w=0.6, a=120, b=8), Pair B = (0.05, 20, 9), t in seconds:

| t | h_A | h_B | H_A | H_B |
|---:|---:|---:|---:|---:|
| 0.019 | 24.973 | 9.451 | 47.576 | 9.499 |
| 0.049 | 8.691 | 9.328 | 26.574 | 9.430 |

Hazard reverses; window average does not. For (0.5,100,10) vs (0.9,62,5) at t = 0.1 s: hazard 10.01 vs 6.67, window average 16.93 vs 27.73 (opposite order).
Two-window non-identifiability: a grid search found 7 distinct (w,a,b) reproducing the same hazard pair (20, 9) at 19 and 49 ms to <0.02.
Minimax regret re-derivation: sorted P11 cortical_GM values from `within.csv` give median (0.7160+0.9953)/2 = 0.8557 and max 2.4626, matching the packet's 0.86/2.46.
