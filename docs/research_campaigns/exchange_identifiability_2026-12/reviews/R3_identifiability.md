# R3 · Identifiability · review

- Reviewer: R3 (Identifiability) | Date: 2026-12-16 | Model and session: DeepSeek V4.1 Flash (ASU), fresh session, branch `research/exchange-identifiability-2026-12` | Reading order: E-WIN, E-COH, E-RES
- Files read: `docs/research_campaigns/exchange_identifiability_2026-12/review_packet.md`; `research_decision_record.md` (lines 1–400); `analysis/2026-12-14_cdmd_estimator_audit_v2/prereg.md`, `src/core.py`, `verify_cdmd_audit_v2_stageB_output.txt` (700–839); `analysis/independent_review_2026_12_06/audit.py`, `within.csv`; `analysis/two_delta_hypotheses/FINDINGS.md`, `outputs/a2_profile_sets.csv`, `outputs/b2_library_pca.csv`; `analysis/post_abstract_strategy/probes/pas.py`; `analysis/astra_campaign/reports/post_campaign_ideas.md` (105–184); `analysis/reconciliation/working_notes/estimator_brainstorm/round2/round2.md`; `madi/walker_gpu.py` (50–74); `docs/deviations_from_paper.md` (70–129)
- Commands and calculations run: read-only file reads and greps; two Code Mode numeric calculations (JS): the E-WIN toy hazard/window-average algebra and a re-derivation of `within.csv` minimax regret. No Python interpreter or shell was exposed in this harness, so no `git` and no `.npz` array reads were possible.
- Deviations from this prompt: (1) no shell/Python tool was available, so "inspect library arrays read-only" was done via executed text outputs only, and no repository command could be run; (2) the session was interrupted by a model-request failure and resumed in a fork of the same session; no work was repeated and no file was re-read beyond a specific line.

## 1. Verdicts

| Experiment | Verdict | Confidence | One-line reason |
|---|---|---|---|
| E-WIN | redesign before running | medium | The two toy observables are not interchangeable and can order the same pair oppositely at the same window; "genuine crossing" is undefined until one observable and an analytic criterion are fixed. |
| E-COH | run with listed changes | high | The right question, but the composition law must be anchored to observed fitted $v_i$, and step 5's true-geometry control is a known adverse control, not a validation. |
| E-RES | run with listed changes | medium | The premise (residual warns of ordering damage) is already contradicted for in-bank composition change; reframe around the false-negative rate at vanishing mixing fraction. |

## 2. Findings

| ID | Experiment and step | Finding | Severity | Evidence |
|---|---|---|---|---|
| F1 | All; any step using a single arm | A single three-shell arm carries essentially no rate information. The profile-likelihood 95% set for $k_{io}$ spans the whole support and includes 0 for both A1 (Δ=19, 3 shells) and A2 (Δ=49, 3 shells) in **every** GM region. Six mixed shells narrow the span to 90 s⁻¹; nine shells to 60 s⁻¹. The between-person spread being ranked is $s_b$ = 2.34 (A1) / 2.59 (A2) s⁻¹. The person ordering is therefore a prior-and-geometry functional, not a rate estimate. | blocking | `analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv` lines 2 and 18 (A1: span 130, `has_kio0`=1.0), 44 and 60 (A2: 130/105/60, `has_kio0`=1.0), 86 (A3 3+3: 90), 128 and 144 (A8: 60, `has_kio0`=0.0); `research_decision_record.md:62-63` |
| F2 | E-COH step 5 | "True voxel geometry supplied and the same rate prior conditional on geometry" is the record's own adverse control, not a validation. Fixed geometry weights give 0/28 opposite but 10.49–22.92 s⁻¹ false gaps ordered inversely to packing, and at 60→70 s⁻¹ only **3/8** A1 geometries rise even when the geometry label is in the bank and there is no noise. The control cannot separate estimator bias from residual information loss. | blocking | `research_decision_record.md:90-95` |
| F3 | E-COH steps 2–4 | The human inversion is quantitatively consistent with **zero** between-person rate variation. A constant-rate $v_i$ shift (geometry only, no rate change) moves the regional median by −5.57 s⁻¹ in A1 and +0.20 s⁻¹ in A2; the observed between-arm median difference is 2.49 s⁻¹ and $s_b$ is 2.3–2.6 s⁻¹; fitted $v_i$ correlates +0.899 across arms. Stable composition plus opposite arm sensitivity to composition predicts a negative A1–A2 correlation without any rate variation. | major | `verify_cdmd_audit_v2_stageB_output.txt:722,726`; `research_decision_record.md:62-63,79` |
| F4 | E-RES premise (Question, step 4) | Zero residual with damaged ordering is already demonstrated and is the dominant A1 regime: an in-bank change of geometry at fixed rate has *exactly* zero residual and a 0.998 false-gap fraction in A1. As mixing fraction → 0 the proposed mixture perturbation tends to this in-bank case, so the false-negative regime is a neighbourhood of zero mixing. The proposal as written does not make the false-negative rate the primary endpoint. | major | `verify_cdmd_audit_v2_stageB_output.txt:722,726`; `within.csv` (re-derived: median minimax regret 0.86, max 2.46) |
| F5 | E-RES step 5 | A two-constituent fit is underdetermined on a three-shell arm (3 observations against ≥6 parameters) and near-saturated on nine shells. It cannot serve as the identifiability control on the arms that produce the human endpoint. | major | `review_packet.md` §2.2, §3.1; `research_decision_record.md:36-37` |
| F6 | E-WIN steps 1–2 | The instantaneous hazard and the window average are not interchangeable: for a constructed pair the hazard order reverses inside (19, 49) ms while the window-average order does not; at 100 ms the same pair is ordered oppositely by the two observables. "Genuine crossing" is therefore undefined without a fixed observable. Separately, the weights-only null has zero power by construction (both observables are monotone in $w$ at fixed rates). | major | Appendix, calculation (a) |
| F7 | E-WIN step 3 | Convex combinations of normalised bank signals at one geometry lie inside the bank's own one-parameter signal curve, so the fitted single rate is a projection onto that curve — an inverse crime. Worse, A1 {2400, 4750, 6000} and A2 {2300, 4250, 6750} share **no** $b$ value, so any A1–A2 fitted-order difference confounds window with weighting; common-$b$ triplets at both Δ exist only as interpolated numerical cells. | major | `research_decision_record.md:36-37,188`; packet §3.1 |
| F8 | E-COH step 1/5 | Truths drawn from the bank are exact zero-residual candidates for every voxel, so the posterior cannot be as broad as for off-grid tissue. The "noiseless forward lookup check for the generating node" will pass by construction and must not be counted as validation. The record already flags on-grid truths as a plausible cause of miscalibration. | major | `analysis/two_delta_hypotheses/FINDINGS.md:137` |
| F9 | E-RES step 3b | The nine-shell minimax excess is tiny (median 0.86, max 2.46 in χ² units over 14 cortical means), i.e. many candidates are compatible. Reporting the excess alone hides the multiplicity that sets the actual discrimination scale; residual changes should be scaled to candidate-to-candidate scatter, not to σ. | minor | `within.csv` (re-derived); `analysis/independent_review_2026_12_06/audit.py:107` |
| F10 | E-COH step 1 | Grid and width are not fixed before running. The refined bank is a deterministic interpolant of the original (total mass preserved to 0.02%), yet the endpoint is grid-sensitive at narrow width (62/91 refined versus 41/91 original at 0.001). Without a declared grid and width the cohort result is not reproducible. | minor | `FINDINGS.md:55`; `research_decision_record.md:137`; `prereg.md:21` (74,613 = 1,463×51) |
| F11 | E-RES step 2 | CSF is the most plausible in-vivo composition confound and is already measured, but is not among the proposed perturbations. It is outside the model ($v_i$ floor 0.40), so it must raise residual — the "detectable" pole of the contrast — and it already produces false gaps in 0.114 / 0.236 / 0.490 of A1 voxels at $f$ = 0.05 / 0.10 / 0.20. | minor | `verify_cdmd_audit_v2_stageB_output.txt:751-753,773-775` |

## 3. Falsification attempts

| Target | Method | Refuting result (stated before looking) | Outcome | Evidence |
|---|---|---|---|---|
| E-COH Decision: "A positive case shows sufficiency under that law. A negative cannot prove missing biology." | Profile-likelihood widths plus the constant-rate $v_i$-shift control | If both arms' rate intervals were comparable to $s_b$ and the geometry control produced little between-arm difference, the stated asymmetry would be benign and a positive would be informative | **Refuted**: a positive is also uninformative, because the population law is invented and neither arm constrains the rate | `a2_profile_sets.csv:2,18,44,60`; `verify…:722,726` |
| E-COH step 5: "repeat a small subset with true voxel geometry supplied and the same rate prior conditional on geometry" locates the failure | Check the record's own fixed-geometry results | If supplying true geometry restored sign-consistent rate ordering, the control would be diagnostic | **Refuted**: the ordering becomes inverse to packing with 10–23 s⁻¹ false gaps, and only 3/8 A1 cases rise at 60→70 | `research_decision_record.md:90-95` |
| E-RES Question: "Is a detectable failure to fit the signal a useful warning that the fitted exchange ordering is wrong?" | In-bank geometry-shift control; minimax excess | If an in-bank composition change caused little ordering damage, residual would be a plausible warning | **Refuted** for in-bank composition (zero residual, 0.998 false gaps in A1); **indeterminate** outside the bank | `verify…:722`; `within.csv` |
| E-RES step 5: the two-constituent fit is an identifiability control | Parameter counting against the arm lists | If 3 observations could support ≥6 free parameters, the control would be valid | **Refuted** on three-shell arms; indeterminate on nine shells | packet §2.2, §3.1 |
| E-WIN steps 2 and 4: "Compare order at 19 and 49 ms" / "toy hazard and window-average order" is a consistent discriminator | Analytic algebra plus numeric toy | If the two observables always agreed on order at a given window, the comparison would be a consistency check | **Refuted**: they disagree at 100 ms and can reverse under one but not the other inside (19, 49) ms | Appendix, calculation (a) |
| E-WIN step 3: "Form convex combinations of normalized bank signals from the same geometry at the two labels" bridges toy to signal | Structure of the bank plus the A1/A2 shell lists | If a convex combination at one geometry were outside the bank's rate curve, the fitted rate would carry new information | **Refuted**: the mixture lies on the same one-parameter curve, and A1/A2 share no $b$ | `research_decision_record.md:36-37,188` |
| Caution: "The fit width is not the simulated measurement noise" (packet §7.0) and use V0 as reference | Compare $\sigma_m$ with measured thermal noise | If $\sigma_m$ were calibrated, V0 widths could be read as uncertainties | **Survived**: $\sigma_m$ is 2.2× the measured thermal noise; widths are misfit tolerances, so F1's interval is a lower bound on ignorance | `FINDINGS.md:124` |

## 4. Recommendations

1. Make "constant rate, composition varying across people" the **primary** E-COH law, with the person-level composition spread anchored to the observed between-person spread of fitted $v_i$, not "modest and broad" (F3). If that law reproduces 76/91 and $r_s \approx -0.82$, the human inversion needs no rate variation at all.
2. Replace E-COH step 5's true-geometry control with two probes: supply the true **rate** and free the geometry, and report the profile-likelihood width of $k$ at the true geometry (F2, F1). A posterior mean that does not equal truth is not the finding; a width that spans the support is.
3. State F1 in every experiment's framing and report, per arm, the ratio of between-person spread to identified rate width. It is the single number that determines what the experiment can conclude.
4. In E-RES, make the **false-negative rate** (low residual, damaged ordering) the primary endpoint and sample mixing fraction down to zero, including the in-bank geometry shift as the zero-residual pole (F4). Add the existing CSF control as the detectable pole (F11).
5. Run the two-constituent control only on the nine-shell union, with the parameter count stated and a near-minimiser multiplicity report (F5, F9).
6. In E-WIN, fix one toy observable a priori — the window average is the closer analogue of an attenuation — and replace the grid search with the analytic crossing condition (order of mean rate versus order of slow rate) (F6).
7. Relabel E-WIN step 3 as a numerical illustration only; do not use A1/A2 to test a "window" effect because $b$ is confounded; use the interpolated common-$b$ triplet only as a bank sanity check (F7).
8. Declare grid, width and on-grid-truth status before running; report both grids where the endpoint is grid-sensitive, and do not count the generating-node lookup as validation (F8, F10).

## 5. Replacement experiments

**R-E-COH · observed-composition cohort.** Question: with **no** between-person rate variation, and person composition drawn from the observed fitted-$v_i$ distribution, does a 14-person cohort reproduce 76/91 opposite and $r_s \approx -0.82$? Design: original bank, V0, three shells per arm; each person is a persistent voxel distribution whose realised $v_i$ is sampled to match the observed inter-person spread; latent voxels fixed across visits, noise redrawn; 200 independent cohort draws. Falsifier: the joint distribution of (opposite count, $r_s$) excludes 76/91 and −0.82 at, say, the 5th–95th percentile. Cost: within the proposed 90 min. If it reproduces, the human inversion is a composition-and-estimator effect and no exchange interpretation survives; if it does not, the residual gap is the first quantitative target for missing physics. Better than the original because the law is fixed by data, so a positive cannot be dismissed as an invented population. Constraint: none beyond Track 0; no new MC.

**R-E-RES · false-negative frontier.** Question: as a fixed-rate composition perturbation grows from zero, which happens first — the residual becomes detectable, or the A1 ordering breaks? Design: one geometry-shifted in-bank pole (zero residual, known damage) and one out-of-bank CSF pole; sweep mixing fraction over a fixed grid; score residual, minimax excess, gap change and sign; report the two thresholds and their order. Falsifier: the ordering-break threshold lies *below* the residual-detection threshold. Cost: within 75 min. If detection comes first, residual is a usable warning; if damage comes first, it is not, and the useful observable is the second moment of the voxel distribution. Better because it measures the quantity that decides usefulness, rather than a table of examples. Constraint: none.

**R-E-WIN · analytic crossing plus projection.** Question: under a fixed observable (window average), does the toy crossing condition (mean-rate order opposite to slow-rate order) predict whether a single-rate bank fit reverses? Design: enumerate the condition on a pre-declared rate grid; then project the corresponding convex signal combinations onto the same-geometry bank curve and record the fitted-order change; compare at 19 and 49 ms. Falsifier: fitted reversals occur with no toy crossing and no observable change of order. Cost: within 60 min. If the condition predicts fit reversals, the reversal is inference-side and a third time cannot help; if not, the bank's non-exponential shape carries the reversal. Better because it removes the arbitrary choice of observable and the inverse-crime grid search. Constraint: none.

## 6. Packet issues

- The list of explanations the record keeps open (packet §1) omits the identifiability explanation that the record's own outputs most directly support: with three shells at one Δ the rate is not constrained, so the ordering is prior-and-geometry driven. That omission is the most consequential anchoring in the packet for this lens.
- Packet §5 "Width versus noise" says $\sigma_m$ is a working width but does not give the measured ratio (2.2×), which changes how F1 should be read.
- Packet §2.2 does not say whether the refined grid retains the original nodes as candidates, which determines whether E-COH's "keep every truth in the fit support" also keeps every truth on-grid. I could not verify this without array access.
- No transcription problem was found in the three proposals; the §2.7 description of `within()` matches `audit.py:107` (five 19 ms plus four 49 ms shells).

## 7. Limits of this review

I could not run Python or a shell, so I did not inspect `.npz` keys, shapes, per-node weights or the refined-grid node set, did not run `git`, and did not recompute any posterior. All library facts are taken from executed text outputs and the record. The profile-likelihood intervals in `a2_profile_sets.csv` are historical executed outputs, not recomputed here, and they are per-voxel; I did not verify how they aggregate to the regional median. I did not use V4, did not read `data/subjects/**`, and did not verify the human numbers from raw fits. The composition-rival arithmetic in `round2.md` is Class 2 working notes and is cited only as hypothesis-generating.

## Appendix

Calculation (a): E-WIN toy observables, $P(t)=w e^{-at}+(1-w)e^{-bt}$, $h=-P'/P$, $H=-\ln P/t$, $t$ in seconds.

```js
function haz(t,w,a,b){const e1=Math.exp(-a*t),e2=Math.exp(-b*t);
  return (w*a*e1+(1-w)*b*e2)/(w*e1+(1-w)*e2);}
function wavg(t,w,a,b){const P=w*Math.exp(-a*t)+(1-w)*Math.exp(-b*t);
  return -Math.log(P)/t;}
// weights-only null (same a,b; w = .2,.5,.8) is ordered by w at every t: no crossing.
// pair that reverses under hazard inside (19,49) ms but not under the window average:
const s1={w:0.6,a:120,b:8}, s2={w:0.05,a:20,b:9};
// t=.019: h1=24.97 > h2=9.45, H1=47.58 > H2=9.50
// t=.049: h1= 8.69 < h2=9.33 (reversal), H1=26.57 > H2=9.43 (no reversal)
// observables disagree at one window: s1={.5,100,10}, s3={.9,62,5}
// t=.1: h=10.01 vs 6.67  but  H=16.93 vs 27.73
```

Analytic crossing condition: both $h(t)$ and $H(t)$ decrease monotonically from the mean rate $wa+(1-w)b$ at $t=0$ to $b$ as $t\to\infty$. A pair crosses iff the order of mean rates differs from the order of $b$; varying $w$ at fixed $(a,b)$ cannot cross. Two windows give two numbers for three parameters, so $(w,a,b)$ is not identified: a coarse solve found multiple triples matching a single two-window hazard pair.

Calculation (b): minimax regret re-derived from `within.csv`, P11 `cortical_GM` rows (lines 2, 8, 14, 20, 26, 32, 38, 44, 50, 56, 62, 68, 74, 80): $n=14$, median 0.8557, max 2.4626, min 0.3803. Between-arm median difference 62.32 − 59.83 = 2.49 s⁻¹; $\sqrt{(s_{b,A1}^2+s_{b,A2}^2)/2}=2.47$, ratio 1.01.
