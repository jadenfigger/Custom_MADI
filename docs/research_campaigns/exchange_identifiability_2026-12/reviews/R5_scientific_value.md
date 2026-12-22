# R5 · Scientific value · review

- Reviewer: R5 (Scientific value) | Date: 2026-12-16 | Model and session: DeepSeek V4.1 Flash (ASU), fresh session at repo root on the review packet's branch line | Reading order: E-RES, E-COH, E-WIN
- Files read: `docs/research_campaigns/exchange_identifiability_2026-12/review_packet.md`; `research_decision_record.md` (1–400); `docs/agent_workflows/exploratory_sprint.md`; `analysis/independent_review_2026_12_06/audit.py`, `within.csv`; `analysis/two_delta_hypotheses/FINDINGS.md`; `analysis/astra_campaign/A_shared_clock/reports/final.md`; `analysis/astra_campaign/reports/post_campaign_ideas.md`; `analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageB_output.txt` (lines 45–74, 710–779); `analysis/cdmd_cohort/abstract/table1_retest_medians_rhoV2x.csv` (cortical_GM rows); `data/libraries/madi_cdmd_d8_D19-49.json` (header fields, `pairs`, `target_b_values`, `interpolation`, `n_entries`); `docs/MADI_findings_index.md` (index 047); directory listings of `analysis/`, `data/libraries/`.
- Commands and calculations run: no shell was available in this session; all calculations were made in the session's JavaScript runtime on analytic or self-generated arrays (Appendix). Statistics re-derived from `within.csv` and `table1_retest_medians_rhoV2x.csv` by hand/JS. No file written except this report; no `__pycache__` possible.
- Deviations from this prompt: none in scope. Substitute for "read-only commands": I could not run `git`, so branch and commit state, and the absence of earlier sandbox branches, are taken from the filesystem and the packet; and I could not open `.npz` arrays, so library array contents are unverified (§7).

## 1. Verdicts

| Experiment | Verdict | Confidence | One-line reason |
|---|---|---|---|
| E-COH | run with listed changes | high | The only one of the three that can produce a *named finalist* for the record's own revival trigger, and it can be turned into a discriminating test using three numbers already on disk. |
| E-RES | run with listed changes | medium | Its primary quantity (absolute residual size) has no dynamic range in the regime where the human fits live; the question survives only if moved to a directional statistic. |
| E-WIN | redesign before running | medium-high | Its first two steps answer — in twenty lines — a question whose answer is already "yes, but at gaps below your own repeat margin"; the 60-min budget is spent on existence, not on the number that would decide anything. |

## 2. Findings

| ID | Experiment and step | Finding | Severity | Evidence |
|---|---|---|---|---|
| F1 | E-WIN §7.3.1–2 ("Can two specimens genuinely change their relative escape behavior…") | With `P(t)=w e^{-k_f t}+(1-w)e^{-k_s t}`, reversals of the 19→49 ms window-average order exist but are rare and small where the project's rates actually sit: on the supported labels 35–70 s⁻¹ and `w∈[0.2,0.8]`, **2.7 %** of random specimen pairs reverse, median 19 ms gap **0.91 s⁻¹**, and **0 of 538** flippers exceed both arms' repeat margins (2.34, 2.86 s⁻¹). The human pattern is 76/91 and 27/27 above both margins. A toy crossing mechanism is therefore two orders of magnitude too weak at this scale; demonstrating that crossings *exist* changes no belief. | blocking | Appendix A1; `research_decision_record.md:74`; `...stageB_output.txt:59-60` |
| F2 | E-WIN §7.3.2, whole study | The *only* decisive toy number is the achievable reversal **fraction under a stated population law**, which is population-dependent: on the full supported label grid the reversal rate is 6.4 %, and 34 % of those clear both margins. The proposal already asks to "report all denominators and avoid interpreting grid frequency as biological prevalence" (§7.3.2) but treats that as a caveat rather than the deliverable. | major | Appendix A1 |
| F3 | E-COH §7.1.2 ("Use modest and broad geometry spread") | The design varies between-person geometry without pinning it to the observed spread, which is narrow. On the 7 repeats (first visits, cortical_GM), the region-median fitted cell density is essentially one value per arm (CV **9 %** in A1, **1.3 %** in A2) and the arm means sit a factor **2.00** apart in density and **1.15** in volume. A "broad" law would therefore demonstrate sufficiency under a law the human medians do not exhibit; a positive would be unrepresentative and a negative uninformative. | major | `analysis/cdmd_cohort/abstract/table1_retest_medians_rhoV2x.csv` (cortical_GM lines 2–487), derivation in §Appendix A3 |
| F4 | E-COH step 4 (joint reporting) | Three outcome-independent targets are already executed and would convert E-COH from "some law can reverse" into a discriminating test: (i) fixed-rate `v_i`-shift false-gap fraction **0.998 (A1) vs 0.000 (A2)**; (ii) voxel 60↔70 direction accuracy **0.665/0.660 (A1)** and **0.733/0.732 (A2)** with median steps +1.96/+2.38 s⁻¹; (iii) cross-arm packing-band overlap **0.823** and region slopes 0.262/0.068. Without (i)–(iii), the design has no way to reject a law that reverses the cohort for the wrong reason. | major (value-raising) | `...stageB_output.txt:722-729`; `:530` |
| F5 | E-RES §7.2.3a ("Absolute best common nine-shell residual") | Quantity (a) has no dynamic range where it is needed. The two-block minimax excess over the nine shells is **0.38–2.46 χ² units (median 0.856)** across the 14 cortical means — a common candidate fits everyone; at thermal noise, by contrast, every nine-shell fit is rejected (χ² ≈ 18–37 on 9 shells). Residual size is therefore either uniformly small or uniformly large, and cannot order people. | blocking | `analysis/independent_review_2026_12_06/within.csv` (P11 cortical_GM rows), recomputed median 0.8557 max 2.4626; `analysis/two_delta_hypotheses/FINDINGS.md:33-34` |
| F6 | E-RES §7.2.1–3 | A cheaper warning variable with executed support already exists: the signed projection Δθ̂ = qᵀe/qᵀq with `z_bias = Δθ̂/s_local`, which predicted the median rate displacement across 20 cases to **0.0084 s⁻¹** mean absolute error, Spearman **0.994** with observed shift (vs 0.765 for raw signal RMS). E-RES's residual family is a re-derivation of a weaker version of this. | major | `analysis/astra_campaign/reports/post_campaign_ideas.md:111-119,137` |
| F7 | E-RES cap, 75 min | The cap sits between two coherent sizes. The informative core (noiseless, direction/projection only, magnitude + sign) is well under 15 min; the full design (3 quantities × paired noise × empirical residual null on fresh pure draws × thermal-vs-σ_m × 2 arm shell lists) is several hours. Under §7.0's own rule ("skip a probe if its cap cannot support a meaningful check") the cap will skip precisely the controls that decide the question. | minor | packet §7.0 (`review_packet.md:345`), §7.2 steps 3–4 |
| F8 | All three, decision value | Under the 2026-12-16 Hold the only decision any Class 2 output can change is whether to ask the PI for a clean confirmatory run, and the record names its trigger as "a named finalist and an unresolved comparison requiring fresh truth" (`research_decision_record.md:273`). Only E-COH can plausibly produce that. E-WIN and E-RES can at most close an option. Priority should follow that, not the 15-min cost differences. | major | `research_decision_record.md:273,399-400`; `docs/agent_workflows/exploratory_sprint.md:104-116` |
| F9 | Generality, all three | None of the three produces a claim that travels beyond one library (18 820 entries × 20 columns), one estimator (V0, fixed σ_m) and one cohort. The transferable content is the *design rules* (E-WIN's falsifier for a shared window ordering; E-RES's residual-as-diagnostic question), not any number. No output will be citable as evidence about tissue; at best as a methods warning about a fitting rule. | minor | `data/libraries/madi_cdmd_d8_D19-49.json:572-573`; packet §5 (`review_packet.md:300-318`) |
| F10 | E-WIN §7.3.3 (bank bridge) | The bridge object — convex combinations of two normalized bank signals "from the same geometry at the two labels" — is a static mixture of two non-exchanging populations that share a geometry but carry different permeability labels, which is a physically odd object. The record already requires this construction as a mismatch panel and as a "two-component mixture where the relative fast and slow contributions differ between cases". Its novelty is therefore low; its interpretation (a crossing in a mixture of labels ≠ a crossing in exchange kinetics) is the weak step the proposal itself flags. | minor | `research_decision_record.md:168,215,259` |

## 3. Falsification attempts

| Target | Method | Refuting result (stated before looking) | Outcome | Evidence |
|---|---|---|---|---|
| E-WIN: "Can two specimens genuinely change their relative escape behavior between observation windows" (§7.3, Question) | Toy sweep, 40 000 random specimen pairs, 20 000 on a compact label grid; window-average `-log P(t)/t` at 19 and 49 ms | The claim fails as a *scientific* target if reversals require gaps well below the project's own repeat margin, since the observed reversals are above it | Refuted in the compact regime (2.7 % reversal, median gap 0.91 s⁻¹, 0/538 clearing both margins); only weakly true on the broad grid (6.4 %) | Appendix A1; `research_decision_record.md:74` |
| E-WIN: "Verify the single-rate limit and the sign of the hazard derivative" (§7.3.1) | Dense sweep of 648 `(w,k_f,k_s)` combinations, t ∈ (0,0.4] s | Any combination where the conditional hazard or the window average *increases* with t would show the check can fail and is worth running | Survived as a "check" and therefore failed as a check: 0/648 violations. For a two-exponential mixture the conditional hazard is a weighted mean of the two rates whose weights shift monotonically toward the slow rate, so h′(t)<0 always, and `-log P(t)/t` inherits the same monotonicity. The instruction verifies a theorem, not an implementation | Appendix A2 |
| E-COH: "log a few simple population laws … use modest and broad geometry spread" (§7.1.2) | Re-derive between-person spread of region-median fitted geometry from the stored retest table (7 repeats, first visits) | If the observed between-person spread of the *median* geometry is much narrower than "broad", the broad branch tests a law off the data | Refuted for the broad branch: CV 9 % (A1) / 1.3 % (A2) in density; V CV 7.7 %/2.6 %; arm means ×2.00 and ×1.15 | Appendix A3; `table1_retest_medians_rhoV2x.csv` |
| E-RES: "Is a detectable failure to fit the signal a useful warning that the fitted exchange ordering is wrong?" (§7.2, Question) | Check whether absolute residual size varies across people at the working width | Refuted if the best common candidate already fits every cortical mean to within a few χ² units, leaving no range to warn on | Refuted for magnitude at σ_m (minimax excess 0.38–2.46, median 0.86); at thermal noise nothing fits. Residual size is a step function, not a graded warning | `within.csv`; `FINDINGS.md:33-34` |
| Packet §4: "median 0.86, maximum 2.46 across 14 cortical means" | Recompute from `within.csv`, P11 cortical_GM | A different median/max would mean the packet's cited statistic is wrong | Survived: 0.8557 and 2.4626 | packet §4 (`review_packet.md:288-290`); my recomputation |
| E-WIN step 3, novelty of the convex-combination bridge | Read the accepted record's mismatch and mixture requirements | Refuted as novel if the record already specifies two-rate mixtures as a required panel | Refuted as novel; interpretation risk stands | `research_decision_record.md:168,215,259` |

## 4. Recommendations

1. **Re-scope E-WIN before running (F1, F2, F10).** Do not spend a sprint establishing that two-exponential specimens can cross. Compute, in one script, the reversal fraction and the margin-clearing fraction over the supported label grid under two or three *named* population laws, and report those fractions as the result. Keep only the bridge (steps 3–4) and only if it is framed as "does a single-rate fit invert a pair that the toy orders consistently". Budget ≤ 20 min. If the reversal fraction stays far below 76/91 for every admissible law, record that the genuine-crossing alternative is closed *within this idealization* — that is a real, citable decision, and it redirects effort to the estimator.
2. **Move E-RES's primary quantity from residual size to residual direction (F5, F6).** Make the projection statistic Δθ̂, `z_bias` the warning variable, calibrated on noiseless known-step cases, with residual magnitude kept only as a secondary. Pre-specify a single discriminating endpoint: the separation (e.g. AUC) between cases whose A1/A2 fitted order is preserved and cases where it is damaged, on fresh pure draws. If that separation is not materially above 0.5, the answer is "residuals do not warn" and the sprint should stop rather than proceed through steps 3–5.
3. **Fix E-RES's cap to whichever size it picks (F7).** Either the ≤15-min directional core, or a ≥4 h design that can afford the empirical residual null and the thermal-vs-σ_m sensitivity. A 75-min cap will invoke §7.0's skip rule on the deciding controls.
4. **Give E-COH four targets, not one (F3, F4).** Before generating, freeze the population law to the observed spreads and require the cohort to reproduce jointly: (i) 76/91 first-visit reversals *and* high repeat agreement; (ii) the A1/A2 arm-mean geometry shifts ×2.00 in density and ×1.15 in volume; (iii) the fixed-rate `v_i`-shift false-gap asymmetry 0.998 vs 0.000; (iv) voxel 60↔70 direction accuracy 0.66 (A1) and 0.73 (A2). A law that reverses (i) but fails (iii) has demonstrated the wrong mechanism, which is the most useful outcome the sprint can produce.
5. **Simulate the repeat subset both ways (minor).** E-COH §7.1.3 selects 7 of 14 "independently"; the observed repeat subset is the first seven participants, not a random draw. Run both and report whether the screening statistics depend on the selection.
6. **Order the work by revival value (F8).** Run E-COH first and alone. If its triage memo cannot name a finalist and an unresolved comparison needing fresh truth, the other two will not either, and the PI's Hold stands unquestioned.
7. **State the generality limit in each memo (F9).** Each triage memo should say in one line that the result is a property of this bank, this estimator and this cohort, and name the condition under which it would transfer (a second estimator family, or independent participants).

## 5. Replacement experiments

**Replacement for E-WIN — "How extreme must the population be for window crossings to matter?"**

*Question.* Within the proposal's own two-hazard idealization, what is the maximum achievable fraction of person pairs whose 19 ms and 49 ms order differs *and* whose gaps clear both arms' repeat margins (2.34 and 2.86 s⁻¹)?

*Design.* Analytic or 10⁴-draw enumeration over the supported labels (0–30 by 1, 35–130 by 5), intracellular fraction 0.2–0.8, under three named laws fixed in advance: (a) independent rates and weights, (b) weights and fast rate anticorrelated at fixed mean rate, (c) every person's crossing time placed inside 20–45 ms by construction. Controls: the single-rate limit (w→1, must reproduce one exponential), an exact-tie case, and the monotonicity assertion h′(t)<0, −log P′(t)<0 over the grid. Report the fraction for each law with its denominators, plus the median gap at each window.

*Falsifier.* The central hypothesis is "a biologically admissible population law can produce the observed pattern". It fails if law (a) and any law that keeps per-person mean rates inside the observed 35–70 s⁻¹ range cannot exceed a small fraction (say <20 %) of margin-clearing reversals. (c) is then visibly fine-tuned by construction and cannot be evidence.

*Cost.* Under 10 minutes, one process, no data.

*What changes.* If (a) fails and (c) is the only survivor: the genuine-window-crossing explanation of the CDMD inversion is closed within this idealization, and E-WIN's toy half should never be run. If (a) succeeds: the crossing alternative becomes a live, quantifiable rival and the numbers become the target a later simulator must hit.

*Why better.* It yields the one number that bears on the human observation instead of a demonstration that crossings exist, at one sixth of the cap. *Constraints to lift:* none.

## 6. Packet issues

- **Anchoring, unflagged.** The packet supplies the working hypothesis for two of three designs without saying so. §4's audit summary retains "geometry redistribution remains plausible" and the local high-*b* response (`review_packet.md:270-273`), which *is* E-COH's premise; and §4's index-022 line — "a short-time rate excess reappeared when fitting data generated by the bank itself" (`review_packet.md:285-287`) — is E-WIN's inference-reversal branch. This is legitimate evidence, but a reviewer should know the packet pre-points both ways.
- **Value-relevant omission (F4).** §4 cites the region-level slopes 0.262/0.068 (`review_packet.md:275-277`) but omits the internal-control numbers a designer could actually use as falsifiers: the fixed-rate `v_i`-shift false-gap fraction 0.998 vs 0.000 and the voxel direction accuracies 0.665/0.733 (`...stageB_output.txt:722-729`). E-COH as written has no falsifier because the packet withheld the strongest one available.
- **Value-relevant omission (F3).** Nothing in §1–§4 tells a reviewer that the *region-median* fitted cell density is nearly constant across people within an arm. Without it, E-COH's "modest and broad geometry spread" branches look equally plausible when one of them is off the data.
- **No numerical error found.** I re-derived the §1 ordering table, the §2.5 repeat table, the §2.2 support counts (369×51+1 free-water = 18 820 entries, `data/libraries/madi_cdmd_d8_D19-49.json:572`), and the index-047 statistic cited in §4; all matched. §7.4's claim that no `analysis/sandbox/` exists is confirmed by the filesystem.

## 7. Limits of this review

- No shell or Python tool existed in this session. I could not run `git`, so the branch, base commit and the absence of prior sandbox branches are taken from the packet and directory listings rather than verified. All toy calculations were done in JavaScript on analytic arrays (Appendix), not with the project's code.
- `.npz` files are binary and could not be opened. Every library fact I use comes from the sidecar JSON (`pairs`, `target_b_values`, `interpolation`, `n_entries`) or the packet; `weights`, `pair_deltas`, `kio` and the refined grid's realised `v_i` are **unverified** by me.
- `data/subjects/**` was not read (denied). The geometry spreads in F3 come from the stored regional summary table, which is a derived output of the *median over voxels*; per-voxel geometry spread is much wider and I did not measure it.
- I could not reconcile `research_decision_record.md:79`'s "correlated positively across arms (+0.899 and +0.811)" with `table1_retest_medians_rhoV2x.csv`: over the 7 repeats' first visits I obtain a cross-arm correlation of **−0.92** for the density–volume product. Different sample (14 vs 7), grid or statistic may explain it; **unverified**, and F3 rests only on the spreads and ratios, which are sample-matched.
- I ran no fits, posteriors or dictionary scoring, and I did not evaluate whether any outcome would be correct rather than merely informative.

## Appendix

**A1 · E-WIN reversal rates** (analytic two-hazard survival, no library, no fitting; `t1 = 0.019 s`, `t2 = 0.049 s`):

```js
function kavg(t,w,kf,ks){const P=w*Math.exp(-kf*t)+(1-w)*Math.exp(-ks*t);return -Math.log(P)/t;}
// compact grid: labels 35..70 step 5, w in [0.2,0.8], 20000 pairs, paired draws
// result: flipFraction 0.0269 ; flippers 538 ; clearing both margins (2.34 and 2.86 s^-1) 0
//         median |gap| at 19 ms among flippers: 0.91 s^-1
// broad grid: labels 1..30 step 1 plus 35..130 step 5, w in [0.1,0.9], 40000 pairs
// result: flipFraction 0.0639 ; flippers 2557 ; clearing both margins 875 (34% of flippers)
//         median |gap| at 19 ms among flippers: 4.56 s^-1
// a crossing exists, e.g. A=(w .5, kf 100, ks 10), B=(w .9, kf 40, ks 10):
//         A: 37.73 -> 23.90 ; B: 36.10 -> 34.10 s^-1   (order reverses between the windows)
```

**A2 · monotonicity sweep.** `hz(t,w,kf,ks) = (w kf e^{-kf t} + (1-w) ks e^{-ks t}) / P(t)`; over `w ∈ {0.05…0.95}`, `kf ∈ {5,20,40,60,80,100,130}`, `ks ∈ {1,5,10,20,30,40,60}` with `ks<kf`, `t` from 0.0005 to 0.4 s in 0.0005 steps: **648 combinations, 0 violations** of either h decreasing or −log P(t)/t decreasing. The step-1 instruction to "verify the sign of the hazard derivative" cannot fail, so it is not an implementation check.

**A3 · observed geometry spread** (`analysis/cdmd_cohort/abstract/table1_retest_medians_rhoV2x.csv`, `cortical_GM`, `ses-01`, sub-001…007):

| Quantity | A1 (Δ=19 ms) | A2 (Δ=49 ms) | Cross-arm |
|---|---|---|---|
| Region-median density (CSV grid units), range | 1.087–1.474 | 2.499–2.609 | mean ratio **2.00** |
| Density CV across people | 9.3 % | 1.3 % | r = −0.81 |
| Region-median volume, range (pL) | 0.850–1.095 | 1.052–1.151 | mean ratio **1.15** |
| Volume CV across people | 7.7 % | 2.6 % | r = +0.85 |
| Density×volume, range | 1.191–1.253 | 2.628–2.936 | r = −0.92 |

The CSV density column is on a scaled grid; only the ratios and correlations are used (unit conversion **unverified**).

**A4 · minimax excess recomputation** from `analysis/independent_review_2026_12_06/within.csv`, rows `group=P11`, `roi=cortical_GM` (14 values): sorted 0.380, 0.472, 0.535, 0.571, 0.655, 0.697, 0.716, 0.995, 1.007, 1.008, 1.012, 1.317, 1.353, 2.463 → median **0.8557**, max **2.4626**, consistent with `docs/MADI_findings_index.md:1158`.
