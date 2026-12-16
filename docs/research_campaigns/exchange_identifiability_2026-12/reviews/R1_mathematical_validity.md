# R1 · Mathematical validity · review

- Reviewer: R1 (Mathematical validity) | Date: 2026-12-16 | Model and session: DeepSeek V4.1 Flash (ASU), fresh session at repo root | Reading order: E-COH, E-RES, E-WIN
- Files read: `docs/research_campaigns/exchange_identifiability_2026-12/review_packet.md`; `analysis/independent_review_2026_12_06/audit.py`; `analysis/independent_review_2026_12_06/within.csv`; `analysis/2026-12-14_cdmd_estimator_audit_v2/src/core.py`; `.../config/audit_config.json`; `.../verify_cdmd_audit_v2_stageA_output.txt` (lines 140–179); `research_decision_record.md` (lines 1–295, 370–400); `analysis/two_delta_hypotheses/FINDINGS.md` (lines 1–45); `docs/MADI_findings_index.md` (lines 1152–1165, 2236–2257); `madi/walker_gpu.py` (lines 38–67); grep hits in `analysis/astra_campaign/reports/post_campaign_ideas.md`; `.git/HEAD`
- Commands and calculations run: no shell or Python executable was available in this session; all derivations are analytic and all toy calculations are JavaScript (Appendix A1–A5), deterministic, CPU < 1 s, no files written outside this report
- Deviations from this prompt: none intentional. A repository-wide grep returned one preview line from `analysis/reconciliation/audits/prompts/independent_reconciliation_prompt.md`; I did not open that file or any other prompt.
- Source tiers (packet §0): `review_packet.md` §7 = proposal, quoted only as the target under test; `research_decision_record.md` = accepted decision record; `audit.py`, `core.py`, `audit_config.json` = executed code; `verify_cdmd_audit_v2_stageA_output.txt`, `within.csv` = executed outputs; `FINDINGS.md` (2026-11) and `MADI_findings_index.md` = executed historical, cited with that caveat; Appendix A1–A5 = my own derivations and toy calculations.

## 1. Verdicts

| Experiment | Verdict | Confidence | One-line reason |
|---|---|---|---|
| E-COH | run with listed changes | medium | Structure and dependence are sound; the population-law variance split and the three decision categories must be pre-specified against a zero-parameter one-factor identity. |
| E-RES | run with listed changes | medium | Residual and ordering are scored on different shell sets, (a),(b) are algebraically one quantity, and the 60→70 step is below the project's own repeat margin. |
| E-WIN | run with listed changes | medium | The "49 ms window average" is a nested cumulative average, the survival time convention is unset, and the toy–bank link is undefined. |

## 2. Findings

| ID | Experiment and step | Finding | Severity | Evidence |
|---|---|---|---|---|
| W1 | E-WIN step 1 | The 49 ms "window average" is a nested cumulative average, not a second window: $0.049\,W(49)=0.019\,W(19)+0.030\,\bar h(19,49)$ holds exactly (max numeric error 1.8e-15), so 39% of $W(49)$'s weight is the 19 ms interval. An ordering flip in $W$ is a flip of nested interval averages and need not be a flip of the instantaneous hazard at the two readout times. | major | packet:392; App. A1 |
| W2 | E-WIN step 2 | The "matched-initial-mean control" is not a control against crossing, and the design does not say what it controls for. With $m_0=60$ s⁻¹ fixed and rates within the label grid, 5.1–6.6% of pairs still reverse the hazard order between 19 and 49 ms (3.0–4.3% for $W$), and 13–23% of $W$ reversals have no hazard reversal at the two readout times. Matching $m_0$ fixes only $h(0)$; the crossing is governed by the initial rate variance and the long-time tail, which stay free. Read as "crossings survive matching the initial mean", the claim needs the initial rate variance matched too; read as a control, it fails. No rule says which of $h,W$ defines a "genuine crossing". | major | packet:393; App. A2 |
| W3 | E-WIN steps 1,4 | The survival time $t$ is never tied to the acquisition. "Compare order at 19 and 49 ms" implies $t=\Delta$, but $t=\Delta-\delta/3$ ($\delta=8$ ms, RDR:32) changes the 19-vs-49 ordering for 4.3% of matched-$m_0$ pairs against a 3.9% reversal base rate: the convention is as large as the effect. | major | packet:392-393; RDR:32; App. A3 |
| W4 | E-WIN steps 3–5 | No map is defined from the two-rate survival hazard to the bank signal, so "(i) toy hazard and window-average order" and "(iii) fitted single-rate order" rank different functionals; "alignment across those levels" is only coincidence of ranks and cannot attribute a disagreement to shell weights or freeing geometry. The b0-fraction caveat is stated correctly; the label→hazard factor (measured 1.382, geometry-specific) is not carried. | major | packet:393-395; docs/MADI_findings_index.md:2248 |
| C1 | E-COH steps 2–3 | The planned laws span regions that cannot match the record. With one shared sign-flipping person factor and independent visit noise, $\rho=-\sqrt{q_1q_2}$ exactly, $q=1-s_w^2/s_b^2$; recorded $s_b,s_w$ give −0.856 vs observed −0.824 ($n=14$, SE≈0.28). The residual permits at most $|L_1L_2|\le s_{b1}s_{b2}(\rho_{\rm obs}+0.856)=0.196$, a positive-loading channel of ≤0.44 s⁻¹ geometric mean (≈3.5–4% of shared variance). "Rate varying independently of geometry" exceeds this unless its spread is pre-set near 0.4 s⁻¹, which the design does not state. | major | packet:359; RDR:50,62-63; App. A4 |
| C2 | E-COH Decision | The three categories ("robust reproduction / reproduction only at extremes or near-ties / no reproduction") have no numeric criterion; "state thresholds up front" is conditional on "If counting joint hits". Noiselessly the target is unreachable: the recorded same-label noiseless analogue is 11/28 opposite ($\rho\approx+0.33$), not 76/91, so "no reproduction noiselessly" should be pre-stated. | major | packet:361,364; RDR:89 |
| S2 | E-RES step 3 | Default (a),(b) use nine shells = A6∪A7 (5 at 19 ms, 4 at 49 ms) while (c) ordering uses A1∪A2 (3+3). A1⊂A6 and A2⊂A7, so the residual includes 1500, 3450 and 9850 s/mm² shells that no fitted arm sees; a case can show a large nine-shell residual with unchanged A1/A2 ordering. | major | packet:378; audit.py:107; RDR:36-41 |
| S3 | E-RES step 1 | The "known 60 to 70 per second step" is sub-margin: recorded median fitted change +1.25 (A1) and +1.84 (A2) s⁻¹ against the project's own repeat screening margins 2.34 and 2.86. Every 60-vs-70 ordering lies inside the recorded unresolved band, so the noisy 2×2 table cannot separate "preserved" from noise. | major | packet:376; RDR:101,62-63 |
| S1 | E-RES step 3 | (a) and (b) are not independent. With $u=q-\min q$, $v=r-\min r$ and $P=(u+v)_{\min}$, $m=\min_c\max(u_c,v_c)$ always satisfies $P/2\le m\le P$ (audit.py:121 asserts it; toy ratio 0.505–1.000, mean 0.73–0.78). (b) is (a) minus the separate block minima, within a factor 2, so the "three quantities" have two independent legs. In the 5/4 split the 5-shell block supplies the max in 71% of a 1,463-candidate toy (50% = symmetric). | major | audit.py:99-121; App. A5 |
| S4 | E-RES step 4 | The synthetic same-bank null is not transferable to human residuals: recorded human nine-shell $\chi^2_{\min}$ is 18–37 (cortex 23.6) at $\sigma_m$, while a same-bank pure draw has its generating node in support and near-zero excess. "Fresh pure draws" must also mean fresh geometries, not fresh noise on one geometry table. | major | FINDINGS.md:33; packet:376,379 |
| A1 | all | Every named check is an implementation check. Direct summation, noiseless lookup, zero-mixing recovery, nonnegative weights and the hazard-derivative sign are satisfied by construction (the sign is a theorem: numeric max $h'=1.1\times10^{-8}$). None can detect W1–S4. | minor | App. A1 |
| W5 | E-WIN step 2 | The "compact grid of supported labels" is a grid of simulator coordinates used as first-exit hazards; the measured flux-to-label ratio is 1.382 and geometry-specific. The proposal flags the label as nominal, so this is a units caveat. | minor | docs/MADI_findings_index.md:2248; packet:392 |
| C3 | E-COH steps 3–4 | The dependence structure is right (shared baseline within a visit, independent visit noise, counts over cohorts) and the shared baseline is a genuine sign-flipping factor (executed: +0.413 s⁻¹ A1, −0.170 s⁻¹ A2 per +1%, opposite loadings). But the baseline-error scale, voxel count and median convention (even count, ties) are unset, and $s_w$ from 7 repeats has relative SE 0.27. | minor | packet:360-361; stageA:156,158; App. A4 |

## 3. Falsification attempts

| Target | Method | Refuting result (stated before looking) | Outcome | Evidence |
|---|---|---|---|---|
| "Verify the single-rate limit and the sign of the hazard derivative" (packet:392) | Rewrite $h$ as the rate mean under weights $\propto w e^{-k_ft}$; numeric derivative over 2,000 admissible $(w,k_f,k_s)$ at 5 times | Any $(w,k_f,k_s)$ with $h'>0$ or $W'>0$ | survived (max $h'=+1.1\times10^{-8}$; max $W'=-0.23$); but the check is a theorem and cannot fail on a conceptual error | App. A1 |
| "Vary weights alone with the same two rates as a negative control for hazard crossing" (packet:393) | Show $w/P(w)$ increases in $w$; 20,000-pair sweep, fixed rates | Any fixed-rate pair with $w_1\ne w_2$ whose 19/49 ms order reverses | survived (0/20,000 for $h$ and $W$); the control is valid | App. A2 |
| "Include a matched-initial-mean control" (packet:393) as a control against crossing | Sweep $m_0=60$, $k_s\in[1,130]$, $k_f\le130$, $w\in[0.05,0.97]$ (0.28M pairs) | Any equal-$m_0$ pair whose hazard order reverses between 19 and 49 ms | refuted (6.3%; 5.1–6.6% over $m_0=40,60,80$); the control does not exclude crossing | App. A2 |
| "Use the instantaneous conditional hazard … and window average $-\log P(t)/t$ separately. … Compare order at 19 and 49 ms" (packet:392-393) | Derive the nesting identity for the cumulative average; numeric check | A case where $49W(49)\ne19W(19)+30\bar h(19,49)$ | refuted as a two-window comparison (identity exact to 1.8e-15) | App. A1 |
| Same, under an unstated time convention | Recompute ordering at $t=\Delta$ vs $t=\Delta-\delta/3$ | If the convention changes fewer orderings than the reversal base rate, it is harmless | refuted: 4.26% vs 3.89% (Δ/3) and 4.45% (Δ/2); convention is not pinned | App. A3 |
| "Explicitly state when the b0 signal fractions equal the intracellular starting fractions" (packet:394) | Normalize a two-population mixture; check condition | If $y=fy_1+(1-f)y_2$ fails to be normalized when $S_1(0)=S_2(0)=1$, the stated condition is wrong | survived: the condition is exactly equal PD·T2 per unit water. Library $S(0)=1$ itself unverified | derivation; library unverified |
| (a) "Absolute best common nine-shell residual" and (b) "Excess loss of the best compromise over separate timing minima" as separate evidence (packet:378) | Proof of the sandwich plus 1,463-candidate toy | Any case with $m$ outside $[P/2,P]$ | refuted as independent (ratio 0.505–1.000; 5-shell block supplies max 71%) | audit.py:121; App. A5 |
| "pairs at equal rate and at a known 60 to 70 per second step" as a resolvable ordered contrast (packet:376) | Compare to recorded repeat margins | If recorded median fitted change is below the recorded margin, the step is unresolvable | refuted: 1.25/1.84 < 2.34/2.86 | RDR:101,62-63 |
| "the same nine observations split by timing as in within()" vs "(c) A1 and A2 V0 fitted gaps" (packet:378) | Compare shell lists | If the nine and six sets differ, residual and ordering are on different data | refuted: nine = A6∪A7, six = A1∪A2, both proper subsets | RDR:36-41; audit.py:107 |
| RDR:56 "Shared within-visit noise alone is an inadequate explanation" (the shared-noise channel) | One-factor algebra; put the executed ±1% baseline response on the same footing | If shared within-visit noise could produce $\rho\le-0.8$, the RDR claim fails | survived: same-sign shared noise forces $\rho>0$; the sign-flipping baseline channel has loadings $(+0.413,-0.170)$ s⁻¹ per 1% (stageA:156,158), so matching $|L_1L_2|=5.188$ needs an 8.6% between-person baseline-error SD. The identity predicts −0.856 from $s_b,s_w$ alone | stageA:156,158; App. A4 |
| E-COH step 2 law "rate varying independently of geometry" (packet:359) as generator of the observed pattern | Bound the positively-loading channel from the same identity | A positive-loading channel larger than the ~4% residual that still matches $\rho_{\rm obs}$ | refuted unless the rate spread is set $\lesssim0.44$ s⁻¹ | App. A4 |

## 4. Recommendations

1. **E-RES:** make the six-shell (A1∪A2, 3+3) score the primary residual/compatibility set and report the nine-shell version only as a secondary shell-role diagnostic (S2).
2. **E-RES:** treat (b) as the single compatibility score and report the separate block minima explicitly; do not present (a) and (b) as independent evidence, and normalise each block by its shell count or report the 5/4 asymmetry (S1).
3. **E-RES:** for the noisy leg use a true step whose noiseless paired response exceeds the recorded margin, or define "damaged ordering" in units of the noiseless paired response; otherwise state that the noisy leg is a resolution study (S3).
4. **E-RES:** draw fresh geometries (not only fresh noise) for the null range; report residuals as within-synthetic ranks and drop any transfer of a residual cut to CDMD residuals (S4).
5. **E-COH:** pre-specify the shared-variance split and use $\rho=-\sqrt{q_1q_2}$ as an acceptance identity; make "constant rate, geometry varying" the primary law, and report the bound on any rate-variance channel (C1).
6. **E-COH:** write numeric thresholds for the three decision categories before running; pre-state that the noiseless leg is expected to give roughly 11/28, not 76/91 (C2).
7. **E-WIN:** define the 49 ms window on the disjoint interval average $\bar h(19,49)=(49W(49)-19W(19))/30$; keep $W$ as a cumulative diagnostic only (W1).
8. **E-WIN:** pre-specify $t=\Delta$ and report the $\Delta-\delta/3$ sensitivity; replace the matched-initial-mean control with a match on the initial rate variance (short-time slope), and state which observable defines a crossing (W2, W3).
9. **E-WIN & E-COH:** state the toy↔bank map (label→hazard factor 1.382 with range; b0-fraction vs water-fraction condition) or drop causal language; replace implementation checks with invariance checks (block-size symmetry, $\sigma$-scale, time convention) (W4, A1, W5).

## 5. Replacement experiments

### Replacement for E-COH — calibrated single-factor reproduction
**Question:** Can a correctly specified single-geometry population with one sign-flipping person factor reproduce the recorded triple $(s_b,s_w,\rho)$ and the 76/91 reversal count?
**Design:** Fix geometry spread from the library's realized $v_i$ distribution and rate spread as a single pre-specified fraction. Draw cohorts of 14 (7 repeats), latent voxels fixed, independent visit noise with one free scale, plus the recorded high-b loading (+1.0, −0.6) s⁻¹ per 0.001 and baseline loading (+0.41, −0.17) s⁻¹ per 1% as the only arm-specific factors. Solve the noise scale that matches $s_w$; do not tune geometry spread to reversal counts. Require the identity $\rho=-\sqrt{q_1q_2}$ as a pre-registered constraint.
**Falsifying result:** the noise scale that matches $s_w$ cannot produce ≥70/91 opposite pairs with $\rho\le-0.7$ in ≥10% of cohorts.
**Cost:** ≤90 min, same cap.
**Under each outcome:** if it reproduces, the single-factor law is sufficient and the next test is an independent off-grid geometry panel; if not, the residual positive channel must be named before any experiment.
**Why better:** three targets, one free scale, one identity — identified, unlike the original's four free parameters.
**Constraint:** none.

### Replacement for E-WIN — disjoint-window crossing with a fixed map
**Question:** On two disjoint observation intervals, can two specimens reverse their relative escape order, and is that reversal reproduced by a single-rate fit?
**Design:** Pre-specify $t=\Delta$ and the grid of $(k_s,\text{gap},w)$ within the label grid. Report the instantaneous hazard and the disjoint interval average $\bar h(0,19)$ and $\bar h(19,49)$; match specimens on $m_0$ and on the initial rate variance. Map label to hazard with the measured 1.382 factor (range reported). On the same pairs, form bank-signal convex combinations and report the fitted order with geometry known and free, using the *finite-difference* response for orientation, not a local derivative.
**Falsifying result:** no pair with matched $m_0$ and matched initial variance reverses on $\bar h(19,49)$, or no reversal survives the geometry-known fit.
**Cost:** 45 min.
**Under each outcome:** a non-empty crossing set defines the population parameters the mechanism needs; an empty set retires the "genuine crossing" explanation for this grid.
**Why better:** removes nesting, fixes the convention, defines the map.
**Constraint:** none.

## 6. Packet issues

1. §2.7 (packet:185-189) states `within()`'s formula but not which nine shells they are (A6∪A7, not A1∪A2) or that each block is normalised by its own minimum (5 vs 4 terms). Both omissions matter for E-RES step 3.
2. §2.1 (packet:81-85) calls the baseline error "a shared multiplicative error across shells of a visit", which reads as common-mode. The executed ±1% output is opposite-signed across arms (+0.413 vs −0.170 s⁻¹, stageA:156,158), so it is a sign-flipping factor. The wording could lead a reviewer to discount it wrongly.
3. No numerical errors found in the transcribed figures I recomputed: 91 = C(14,2), 21 = C(7,2), 27 = 91−64, 68 = 369−301, 25 = 369−344, $1.96\sqrt2\cdot0.84=2.33\approx2.34$.
4. Anchoring: I did not need the withheld sections; §7 is self-contained for this lens.

## 7. Limits of this review

- No shell or Python execution was available, so I could not open the `.npz` libraries, re-derive recorded numbers from raw arrays, or verify b0 normalisation, realised $v_i$, or refined-grid prior weights. Evidence is code reading, text outputs (`verify_*_stageA_output.txt`, `within.csv`) and analytic or self-generated calculations.
- The one-factor identity is Pearson; the record gives Spearman. With $n=14$ (SE≈0.28) the 0.032 gap is inside sampling error, so the 0.44 s⁻¹ bound is indicative, not exact.
- I did not verify that the refined grid's quadrature weights `q` are a valid prior (unverified).
- Physical realism, novelty and scientific value were not assessed.

## Appendix

**A1 — hazard, cumulative average, nesting (E-WIN).** With $P=w e^{-k_ft}+(1-w)e^{-k_st}$, $a=we^{-k_ft}$, $b=(1-w)e^{-k_st}$:
$h(t)=(ak_f+bk_s)/(a+b)$ is the rate mean under weights $a,b$, which shift to $k_s$ as $t$ grows, so $h'\le0$; $W(t)=-\log P(t)/t$ is the mean of $h$ over $[0,t]$, so $W'\le0$; and $T\,W(T)=\int_0^T h$, giving $49W(49)-19W(19)=\int_{19}^{49}h\,dt=30\bar h(19,49)$. Code: `hz(t,w,kf,ks)`, `W(t,...)`; derivatives by central difference at $t\in\{0.005,0.019,0.049,0.1,0.3\}$, 2,000 draws, $k_s\in[5,85]$, $k_f-k_s\in[5,125]$, $w\in[0.02,0.98]$: max $h'=1.07\times10^{-8}$, max $W'=-0.2266$, identity error $1.8\times10^{-15}$.

**A2 — weights-only control and matched-$m_0$ crossings (E-WIN).** For fixed $(k_f,k_s)$, $w/P(w)=1/(e^{-k_ft}+((1-w)/w)e^{-k_st})$ increases in $w$ (derivative $b/(wa+(1-w)b)^2>0$), so ordering never changes with $w$; 20,000 pairs gave 0 reversals for $h$ and $W$. For matched $m_0$, set $k_f=(m_0-(1-w)k_s)/w$ and sweep $k_s\in[1,130]$, $k_f\le130$, $w\in[0.05,0.97]$, $m_0\in\{40,60,80\}$: hazard reversals / pairs = 8,442/165,649 (5.1%), 17,898/284,089 (6.3%), 22,690/342,225 (6.6%); $W$ reversals 3.05%, 3.9%, 4.34%; $W$ reversals without a hazard reversal 1,860 / 3,900 / 5,082.

**A3 — time convention (E-WIN).** Same matched-$m_0=60$ sweep; fraction of pairs whose $W(19)$ vs $W(49)$ order differs from the $W(\Delta-\delta/3)$ vs $W(\Delta-\delta/2)$ order: 4.26% and 4.45% (300,304 pairs), against 3.89% within-convention reversals.

**A4 — one-factor identity and bounds (E-COH).** $s_{b1}=2.34,s_{w1}=0.84$; $s_{b2}=2.59,s_{w2}=1.03$ → $R_1=2.786$, $R_2=2.515$, $q_1=0.8711$, $q_2=0.8418$, $-\sqrt{q_1q_2}=-0.856$. If $X_a=\mu_a+L_aZ+\varepsilon_a$ with independent $Z,\varepsilon_a$, then $\rho=L_1L_2/(s_{b1}s_{b2})$ and $s_{ba}^2=L_a^2+s_{wa}^2$. Adding a second shared loading $(M_1,M_2)$ gives $\rho_{\rm obs}=(L_1L_2+M_1M_2)/(s_{b1}s_{b2})$ with the first term bounded by $-\sqrt{(s_{b1}^2-s_{w1}^2)(s_{b2}^2-s_{w2}^2)}=-5.188$: hence $M_1M_2\le6.0606(-0.824+0.856)=0.1963$ and $\sqrt{M_1M_2}\le0.443$ s⁻¹. Opposite-arm probability $\arccos(\rho)/\pi$: 0.827 at −0.856 (75/91), 0.808 at −0.824 (74/91), 0.5 at 0. Relative SE of $s_w$ for $n=7$: $1/\sqrt{14}=0.267$. Baseline channel: executed loadings $(+0.413,-0.170)$ s⁻¹ per +1% baseline (stageA:156,158), so $L_1L_2=-0.0702\,\sigma_e^2$ ($\sigma_e$ in %); matching $|L_1L_2|=5.188$ needs $\sigma_e=8.6\%$.

**A5 — minimax sandwich and block asymmetry (E-RES).** For every $c$, $\max(u_c,v_c)\ge(u_c+v_c)/2$ gives $m\ge P/2$; at $c^*=\arg\min(u+v)$, $\max\le u+v=P$ gives $m\le P$. Toy: 1,463 candidates × 9 shells with equal per-shell model deviations (scale 6–30) and Gaussian noise; U-block = first 5 shells, V-block = last 4; across three variants $m/P\in[0.504,1.000]$, mean 0.73–0.78, and the 5-shell block supplied the max in 70.6–72.1% of draws.
