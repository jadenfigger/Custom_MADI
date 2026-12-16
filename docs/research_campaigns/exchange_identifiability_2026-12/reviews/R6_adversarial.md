# R6 · Adversarial criticism · review

- Reviewer: R6 (Adversarial criticism) | Date: 2026-12-16 | Model and session: DeepSeek V4.1 Flash (ASU), OpenCode session, fresh (no forked context) | Reading order: E-WIN, E-RES, E-COH
- Files read: `review_packet.md` (full); `research_decision_record.md:1-400`; `docs/agent_workflows/exploratory_sprint.md`; `analysis/2026-12-14_cdmd_estimator_audit_v2/{REPORT.md,config/audit_config.json,src/core.py,run_stage.py:1-120,verify_cdmd_audit_v2_stageB_output.txt:95-139,700-849}`; `analysis/independent_review_2026_12_06/{audit.py:60-154,within.csv}`; `analysis/two_delta_hypotheses/FINDINGS.md`; `analysis/astra_campaign/reports/post_campaign_ideas.md`; `analysis/astra_campaign/A_shared_clock/reports/final.md:1-20`; `docs/MADI_findings_index.md:1600-1630,2230-2260`; `madi/walker_gpu.py:40-59`; `madi/fitters.py:140-192`; `madi/library.py:1308-1352`; directory listings (`data/libraries`, `analysis/sandbox`)
- Commands and calculations run: no shell or Python was available in this session (see Deviations). Calculations were done in the Code Mode JavaScript runtime and by hand: two-exponential survival/hazard/window-average grid sampling (Appendix A), plus algebra. No library array, NIfTI or npz file was loaded.
- Deviations from this prompt: (1) The session had no shell/exec tool, so `git`, `grep`-by-command and Python were unavailable; all numeric checks are analytic or JavaScript toy calculations on self-generated arrays (allowed by §3, but the library-array inspection permitted by §3 could not be done, and `**/*.npz` contents are therefore unverified). (2) A server restart interrupted the run mid-review; it resumed in a copy of the session and no completed work was repeated. (3) `README.md` in the campaign folder and all `reviews/` contents were left unopened, as required.

## 1. Verdicts

| Experiment | Verdict | Confidence | One-line reason |
|---|---|---|---|
| E-WIN | run with listed changes | medium | The existence question is answered by arithmetic before the sprint (5.7% of random specimen pairs cross, median smaller gap 1.8 s⁻¹), and the estimator transmits only 7–26% of an imposed rate step, so the only informative content is a resolution-matched bridge that the design does not currently define. |
| E-RES | redesign before running | high | Its warning statistic is defined on a nine-shell joint fit that never produced the human inversion and that is already nearly compatible with one candidate on record (minimax excess 0.38–2.46 σ_m²) while the arms disagree 76/91; the verdict also flips with an unset error scale. |
| E-COH | run with listed changes | medium | Its own noise model (person-specific baseline gain) already produces the target pattern (arms move oppositely in 14/14 scans; opposite count stays 75–80/91), so "reproduction" is reachable without any population law unless the decision rule is gated. |

## 2. Findings

| ID | Experiment and step | Finding | Severity | Evidence |
|---|---|---|---|---|
| F1 | E-RES, step 3 (a),(b) | The warning quantity is a *joint nine-shell* residual and minimax excess. The human inversion was produced by two independent three-shell fits; on record the nine-shell geometry lies inside each single-Δ 95% likelihood set for 95–99% of voxels and conditional single-Δ rates agree within 0.5–2%, so the joint residual carries no arm-specific information about the inversion. | blocking | `FINDINGS.md:29,150-153`; arm definitions RDR:36-37 |
| F2 | E-COH, step 3 vs Decision | The generating model contains a second, unlisted explanation of the target. A shared/visit-wide baseline error moves A1 and A2 regional medians in opposite directions in 14/14 scans each for every s0/s1/all-shell intervention, and the opposite count stays at 75–80/91. A person-specific offset therefore reproduces the pattern with no rate change and no geometry change. The Decision paragraph counts "reproduction under that law" without requiring the offset to be zero. | blocking | verify_stageB:98-127; REPORT.md:77-78 |
| F3 | E-RES, step 3 (a) | "Scaled by stated measurement errors" leaves the scale free, and the scale decides the verdict. At σ_m the nine-shell fit is compatible for 95–99% of voxels; at the measured thermal noise every fit is rejected (χ² 18–37 over 9 shells). σ_m is 2.2× the measured noise. A residual-warning threshold set on one width is contradicted by the other. | blocking | FINDINGS.md:28-33,153 |
| F4 | E-RES, step 3 ("account for correlated errors … use marginal covariances") | The only implementation of a covariance-weighted joint score reads `subject_noise_covariances.npz` and per-subject ROI means, i.e. participant-level inputs, which §7.0 forbids ("No participant-level inputs or fitting"). The sprint must either breach its own fence or silently drop the correction and report the σ_m-weighted excess. | major | `audit.py:114-131`; packet §7.0 |
| F5 | E-WIN, step 2 | "Can two specimens genuinely change their relative escape behavior between observation windows" is already answered: 5.7% of random supported-label/weight pairs cross, 15,286 of 22,752 crossings have both gaps above 1 s⁻¹, and the largest observed crossing pair is 21.6/23.3 s⁻¹. The toy step cannot fail; only the size distribution can inform. | major | Appendix A(2),(3) |
| F6 | E-WIN, step 4 | There is no single "toy order" to compare against the fit. At the same window, hazard order and window-average order disagree for 5.3% (19 ms) and 11.4% (49 ms) of pairs. Step 4 tabulates both as if they were one quantity. | major | Appendix A(4) |
| F7 | E-WIN, steps 3-5 | The label→hazard bridge cannot be falsified with the permitted inputs: residence times are "not recorded by design" and the survival/dwell-time sweep is recorded as blocked. Any toy-versus-fit disagreement is attributable to the unverifiable map, which is the proposal's own escape clause. | major | `FINDINGS.md:195`; packet §2.3 |
| F8 | E-WIN, step 4 ("fitted single-rate order with geometry known and free") | The design has no resolution floor. The V0 region-level transmission of an imposed rate step is slope 0.262–0.264 (A1) and 0.068–0.070 (A2); the dictionary medians for 60→70 s⁻¹ are +1.25 and +1.84. A toy crossing of a few s⁻¹ maps to a fitted gap of ~0.1–0.4 s⁻¹ in A2 — below the human repeat error (s_w = 1.03). Most crossings are therefore invisible to the estimator, and "the fits miss it" is uninformative. | major | verify_stageB:722,726,796; RDR:101,63 |
| F9 | E-WIN, step 5 (menu of causes) | The attribution menu — "changing shell weights or freeing geometry" — omits an already executed mechanism: two separation pairs fitted to *identical* target signals moved apparent efflux from 45 to 24 s⁻¹. A fit reversal without hazard crossing will be attributed to the wrong cause. | major | findings index 067 (`MADI_findings_index.md:1626-1629`) |
| F10 | EWIN, step 2 (matched-initial-mean control) | The control does not remove crossings, only shrink them: matched h(0) examples cross with gaps of 0.04–0.36 s⁻¹ (one at 12 s⁻¹). Reporting them as "genuine crossings" would conflate a knife-edge with a resolvable reversal. | minor | Appendix A(5) |
| F11 | E-COH, steps 2-4 | The law ladder has no stopping rule. "Modest and broad geometry spread", voxel count, noise scale, "correlated change stress case … if affordable" and "many independent cohort draws where feasible" are all free, and the Decision line treats *any* positive law as sufficiency. A sprint that escalates law complexity until reproduction appears is unfalsifiable and is not stopped by the cap (a 14×V×2 V0 fit at ~4 ms/voxel leaves room for hundreds of draws). | major | packet §7.1 (2),(3); cost from REPORT.md:30-38 and run_stage.py:96-120 |
| F12 | E-COH, step 2 vs step 4 | The Decision paragraph is not gated on the landmark that step 4 itself says to show: "Show whether the signal range and spread are remotely comparable before calling it human-like." A cohort whose median noise is far larger than the human 0.84 s⁻¹ can produce 76/91 between-arm reversals while reversing within-arm repeats far more often than the human 1/21. | major | RDR:51-52,62-63; packet §7.1 (4) |
| F13 | E-COH, step 2 ("avoiding accidental prior changes from grid density") | The generating law and the fitting prior are the same object unless something prevents it: candidate weights are the stored per-entry `weight` fields used directly as log-quadrature mass. Sampling "a persistent distribution … of single-node voxels" from the *refined* grid samples the interpolated grid's density, not a physical measure. The mitigation is left to the sprint. | minor | `library.py:1343-1351`; `core.py:253-287`; cfg library = rhoV2x (`audit_config.json:5`) |
| F14 | All three, process | Track 0 forbids `prereg.md`, deviations logs and locks, and allows in-place iteration, so every choice above is recorded only in an append-only `LAB_NOTES.md`. The freedoms in F1, F3, F11 and F12 are therefore unconstrained by construction, not by accident. | minor | `exploratory_sprint.md:41-50,104-119` |

## 3. Falsification attempts

| # | Target | Method | Refuting result (stated first) | Outcome | Evidence |
|---|---|---|---|---|---|
| 1 | E-WIN §7.3(2): "Vary weights alone with the same two rates as a negative control for hazard crossing." | Exact algebra plus 200,000 random same-rate/different-weight pairs, both functionals. | Any pair with equal (k_f,k_s) and unequal w whose order changes between 19 and 49 ms. | **survived** (control is valid: 0/200,000; h(t) is monotone in w because dh/dw = (k_f−k_s)u/(1−w(1−u))² > 0) | Appendix A(1) |
| 2 | E-WIN §7.3 question: "Can two specimens genuinely change their relative escape behavior between observation windows" | 400,000 random specimen pairs over the packet's label grid, w~U(0,1); count window-average crossings and their sizes. | Crossings absent, knife-edge, or confined to degenerate w. | **refuted** (the claim is robust and generic): 5.7% cross; median smaller gap 1.83 s⁻¹, 90th pct 6.27, max 21.6; 67% of crossings exceed 1 s⁻¹ | Appendix A(2),(3) |
| 3 | E-WIN §7.3(5): "For a genuine toy crossing that fits miss, identify a third time or independent physical readout that could discriminate" | Compare the sizes found in (2) with the recorded transmission of an imposed rate step (region slope 0.262/0.068; dictionary medians +1.25/+1.84 per 10 s⁻¹). | If a 10 s⁻¹ step propagates at ≫10% in both arms, then a resolved crossing should be visible and a "miss" would be informative. | **refuted**: A2 transmits 7–18%, so a 2 s⁻¹ crossing maps to 0.14–0.36 s⁻¹, below the A2 repeat error (1.03) | verify_stageB:726,796; RDR:63,101 |
| 4 | E-RES question: "Is a detectable failure to fit the signal a useful warning that the fitted exchange ordering is wrong?" | Check the human cortical data for co-occurrence of a near-compatible fit and an inverted ordering; check whether residual magnitude tracks rate error anywhere on record. | Refuted if a near-zero residual coexists with the inversion, or if residual magnitude is uncorrelated with rate error. | **refuted on record** for the joint fit: minimax excess 0.38–2.46 σ_m² across 14 cortical means with 76/91 inverted; and forward-error projections give Spearman(echo RMS, loss) = −0.308/0.280/0.263 across three solvers | `within.csv` col `minimax_regret` rows 2–80; `post_campaign_ideas.md:161-169`; RDR:50 |
| 5 | E-RES §7.2(3)(a): "Absolute best common nine-shell residual after refitting, scaled by stated measurement errors." | Test scale-dependence using the two widths already on record for the same data. | If the same data are "compatible" at one width and "rejected" at another, the diagnostic is not a property of the data. | **refuted**: 95–99% of voxels compatible at σ_m; all fits rejected at measured noise (χ² 18–37 on 9 shells); σ_m = 2.2× thermal | FINDINGS.md:28-33,153 |
| 6 | E-COH question: "How readily can correctly specified single-geometry voxels produce the combined CDMD pattern without any missing tissue physics?" | Search the executed interventions for a mechanism inside the design's own noise model that yields arm-opposite medians. | Survives only if no such mechanism exists, or if its magnitude is negligible relative to the between-person spread. | **refuted as phrased**: s0/s1/all-shell perturbations move the two arms oppositely in 14/14 scans each, with magnitudes 0.45–1.52 s⁻¹ — 20–65% of the A1 between-person SD (2.34) — and the opposite count stays 75–80/91 | verify_stageB:98-127; RDR:62 |
| 7 | E-COH §7.1(1): "Keep every truth in the fit support." | Check whether in-support truths are recovered well enough for cohort ordering to be about the truth. | Survives if in-support rate information dominates the fitted spread. | **indeterminate, adverse**: same-bank 60→70 steps are recovered at slope 0.26 (A1) / 0.07 (A2), and the Δ19 posterior mean overshoots model-generated truth by +20–24 s⁻¹ while Δ49 is unbiased — an arm-specific bias comparable to or larger than any plausible population rate spread | verify_stageB:722,726; FINDINGS.md:165-168 |

## 4. Recommendations

1. **E-RES: do not use the nine-shell minimax excess as the warning statistic** (F1, F3). Either move the whole question onto the estimator that produced the inversion (three-shell single-arm fits) or state that the question is about the A8 joint fit and stop mentioning the human inversion.
2. **E-RES: fix the error scale before scoring** (F3). Pre-declare one of the two on-record widths, compute both, and make the *agreement between them* the reported outcome rather than either one. A case that alarms at one width and not the other is a null result.
3. **E-RES: resolve the fence conflict first** (F4). Ask the PI in writing whether stored per-subject noise covariances count as "participant-level inputs". If not, replace the covariance-weighted score with a synthetic correlated-error generator and drop "as in `within()`" from the design.
4. **E-COH: split the decision into two declared cells** (F2): reproduction with the visit-wide baseline term fixed at zero, and reproduction at the human repeat scale. Report both; a positive only in the second is a statement about acquisition gain, not about tissue.
5. **E-COH: gate "reproduction" on the within-arm landmarks first** (F12). Require the simulated within-arm repeat reversal count and between-person spread to bracket the human 1/21, 2.34 and 2.59 s⁻¹ before any between-arm count is interpreted.
6. **E-COH: pre-commit the law ladder** (F11). Fix the number of laws, their free parameters, the voxel count and the draw count in the first `LAB_NOTES` entry; declare that the simplest law that reproduces wins, and that adding a law after seeing a failure is reported as such.
7. **E-WIN: add a resolution floor and delete the label→hazard claim** (F7, F8). Compute crossings only in units the fits can register (≥4 s⁻¹ window-average separation), and pre-declare that no statement about whether the library label behaves like a first-exit hazard can be made from saved libraries.
8. **E-WIN: extend the step-5 attribution menu** (F9) with the separation-pair mechanism and with the recorded Δ19/Δ49 level bias, or the "weights vs geometry" dichotomy will absorb causes it does not own.
9. **E-WIN: replace the matched-initial-mean control** (F10) with a matched-*window-average-separation* control, which is the quantity the comparison actually uses.

## 5. Replacement experiments

### 5.1 Replacement for E-RES: "Does a misfit *direction* predict an ordering error?" (≤250 words)

**Question.** Does the *signed, shell-resolved* misfit of a three-shell V0 fit predict the direction of the fitted-rate error, where its magnitude does not?

**Design.** Use the original bank only, supported geometries, no human inputs. Draw 200 pure single-node cases across packing and size strata at rates 40–80 s⁻¹, and construct a paired "nuisance" member by applying one of: a shared baseline gain (0.5, 1, 2%), a single-shell offset at the highest b, and a b0-fraction mixture with a second geometry at the same rate. For each case compute (i) the three-shell residual vector *before* any rate interpretation, projected onto the local rate derivative (the `q = (I − HH⁺)j` projection of `post_campaign_ideas.md:109-121`), (ii) the V0 fitted gap, (iii) the ordering damage in A1 and A2 separately. Score only the sign agreement between (i) and the *change* in (ii)/(iii) from the paired pure case. Include 50 fresh pure draws to set the false-alarm range, and report every case, not selected cells.

**Falsifier.** Sign agreement no better than 50% in either arm once pre-existing V0 failures (the 68/369 A1 and 25/369 A2 backwards steps, RDR:104) are removed.

**Cost.** ≈20 min at the audit's measured ~4 ms per voxel-fit (`REPORT.md:30-38`), single process.

**What changes.** ≥80% sign agreement on the baseline-gain family with none on the mixture family would direct the next experiment at acquisition gain rather than tissue mixture; uniform 50% would close the "residual as warning" line.

**Why better.** It uses the estimator that produced the inversion, needs no participant covariance (F4), is scale-free by construction (F3), and cannot be satisfied by a joint-fit artefact (F1).

**Constraint to lift.** None; it stays inside Track 0. Reading `analysis/2026-12-14_cdmd_estimator_audit_v2/src/` read-only is already permitted by the common text.

### 5.2 Replacement for E-COH: "Which single knob reproduces 76/91?" (≤250 words)

**Question.** Holding the cohort construction fixed, which single generating knob — rate variation, geometry variation, or person-specific baseline gain — is *necessary* for the observed pattern?

**Design.** Four pre-declared cohorts of 14 people with 7 repeats, identical voxel counts (fixed at the largest the cap allows), identical noise draws where possible: (A) constant rate, geometry varying; (B) rate varying, geometry fixed at the population median; (C) constant rate, geometry fixed, person-specific visit gain varying over the human repeat range; (D) A+B with independent draws. Fit with V0, median over voxels per person, 20 independent cohort draws per cell with a fixed seed list. Report, per cell, the between-arm opposite count, within-arm repeat count, between-person SD and mean visit shift.

**Falsifier.** If cell (C) reaches ≥70/91 opposite while cell (A) stays ≤30/91, the pattern needs no tissue parameter at all and the population-law programme is misdirected.

**Cost.** 4 cells × 20 draws × 28 fits/person… at 200 voxels/person ≈ 20 min; 90 min is ample with attribution omitted.

**What changes.** (C) high → next experiment measures visit-wide baseline stability, not exchange. (C) low and (A) high → geometry redistribution is the target. All low → the tested laws cannot produce the pattern and the inversion needs the untested physics.

**Why better.** It makes F2 and F12 into the primary contrast, fixes the law ladder (F11), and cannot report "reproduction" without naming the knob.

**Constraint to lift.** None.

## 6. Packet issues

- **§5 pre-empts the adversarial lens.** It lists exactly the weaknesses a critic would find (same-bank controls, interpolation, width-vs-noise, regional proxy vs voxel fits) before §7 is read. That is useful for consistency but it also lets any reviewer appear to have found them, and it discourages looking for the ones not listed (F2, F4, F9). Reviewers' independence on these five points is not demonstrated by agreement.
- **Internal inconsistency with the fence.** §5 says "The proposals use saved libraries and published project summaries only", and §7.0 forbids "participant-level inputs or fitting", but §7.2 item 3 asks for correlated errors and marginal covariances, whose only implementation reads per-subject covariance files (`audit.py:126`). The packet should either flag the conflict or delete the covariance clause.
- **§2.7 describes `within()` as inspectable, but its inputs are not.** `within()` loads `subject_noise_covariances.npz` and `sub-*_roi_a8_fullmeans.npz`. A reviewer cannot re-derive the minimax numbers from permitted inputs; the numbers in §4 must be taken on trust, which contradicts §0's "re-derive any number you rely on".
- **Instruction-like sentences in an evidence section.** §2.2 ("Reviewers concerned with prior effects should verify how … uses these weights") and §4 ("Reviewers should note that the verifier and the recomputation are different calculations") direct attention rather than report evidence. They are mild, but they are the only two places where the packet tells a reviewer what to think about.
- **Minor, re-derivation.** The A1 repeat row gives R = 2.77 while 2.34/0.84 = 2.79; the rounded columns do not reproduce R (A2 does). Probably unrounded inputs, but a re-deriving reader will flag it. Similarly §2.2 names both `pair_deltas` and `pair_Deltas`, which reads as a typo; I could not check which exists.
- **Unverifiable.** §3.2's "between-ensemble signal variance is recorded in the source build but not carried into these two protocol files" and §7.4's sandbox claim (the latter I did confirm: `analysis/sandbox/**` does not exist).
- **Withheld sections.** I could not check whether the withheld "what earlier work leaves open" table or the "outcome → funding" mapping would change any finding. If the funding mapping is coarser than the proposals' decision paragraphs, that is a finding, not an omission.

## 7. Limits of this review

- No shell, Python or git in this session: I could not load `data/libraries/*.npz`, so every statement about realized `v_i`, rate labels, weights or the refined grid's density is either quoted from a document or marked as a check to be run. In particular F13 is not verified numerically, and the packet's library metadata (`55,845` interpolated entries; 1,173 RBF) is unchecked.
- I did not fit anything (forbidden), so all cost estimates are extrapolated from executed job times in `REPORT.md:30-38`, not measured.
- I did not read `analysis/adaptive_protocol/node_modules/`, `data/subjects/**`, `truth_*`, the source prompt, the campaign `README.md`, or any `reviews/` content.
- Toy calculations are double-precision JavaScript on a grid I sampled, not on the bank's realized entries; the 5.7% crossing base rate is a property of the label grid and uniform weights, and a deliberately "compact" grid chosen by a sprint could show a different rate. That dependence is itself the point of F5.
- I did not assess whether any replacement experiment would be worth its cost to the project; §5 gives cost and decision logic only.

## Appendix A · Toy calculations (Code Mode JavaScript, double precision)

```javascript
function P(t,kf,ks,w){ return w*Math.exp(-kf*t)+(1-w)*Math.exp(-ks*t); }
function haz(t,kf,ks,w){ return (w*kf*Math.exp(-kf*t)+(1-w)*ks*Math.exp(-ks*t))/P(t,kf,ks,w); }
function wavg(t,kf,ks,w){ return -Math.log(P(t,kf,ks,w))/t; }
const L=[]; for(let k=0;k<=30;k++)L.push(k); for(let k=35;k<=130;k+=5)L.push(k);  // packet §2.2
const sgn=x=>Math.abs(x)<1e-12?0:Math.sign(x);
// (1)+(2)+(3): sample pairs; (5): matched h(0) search
```

1. **Weight-only control** (same `kf,ks`, `w1≠w2`): 0 order changes in 200,000 pairs. Analytic reason: `dh/dw = (kf−ks)u/(1−w(1−u))² > 0` for `u=e^{−(kf−ks)t}<1`, so both functionals are monotone in `w`.
2. **General pairs** (rates and `w` free, uniform over the label grid): 11,474/200,000 (5.7%) show a window-average crossing between 19 and 49 ms; hazard crossings 11.7% (2,342/20,000).
3. **Crossing sizes**: of 22,752 crossings, the smaller of the two gaps has median 1.83 s⁻¹, 90th percentile 6.27, maximum 21.6; 15,286 (67%) exceed 1 s⁻¹. Same-`w`, different-rate pairs cross at 5.5% (10,965/200,000), so crossings are driven by the rate pair, not by the weight.
4. **Same-window disagreement** between hazard order and window-average order: 5.3% at 19 ms, 11.4% at 49 ms (20,000 pairs each). Derivation behind the test: `−log P(t)/t = (1/t)∫₀ᵗ h`, so a 19↔49 crossing of window averages requires the average hazard difference on [19,49] to have opposite sign to that on [0,19] and larger magnitude (`|seg| > (19/30)|D₁₉/19|`), which forces `h_A−h_B` to change sign somewhere in (0,49).
5. **Matched h(0)**: pairs with `w₁kf₁+(1−w₁)ks₁ = w₂kf₂+(1−w₂)ks₂` do cross, e.g. `(kf,ks,w)=(1,28,0.021)` vs `(110,27,0.005)` with gaps +0.04/−0.26 s⁻¹, and `(20,10,0.76)` vs `(90,17,0.008)` with +0.10/−0.05 s⁻¹. The control constrains the `t→0` limit, not the crossing.
6. **Window depth**: `k·t` at 19 ms is 0.67–2.47 and at 49 ms 1.72–6.37 for k = 35–130 s⁻¹. Both windows are at or beyond one well-mixed exchange time for the supported labels (`t_ex = (1−f)/k`; at k=60, f=0.4, `t_ex` = 10 ms), so the toy's "two windows" are not a short/long pair.
