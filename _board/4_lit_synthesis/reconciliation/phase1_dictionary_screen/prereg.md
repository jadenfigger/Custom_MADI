# Phase 1 internal development preregistration

**Frozen 12 December 2026, before any primary comparison result was computed.** Machine-readable copy: [config/phase1_config.json](config/phase1_config.json).
This is an internal development plan. It is not, and must not be presented as, independent confirmatory evidence: the same Monte Carlo signals serve as truth, rival and estimator candidates.

**What had been seen before freezing.** The data contract ([results/data_contract.json](results/data_contract.json)), the reproduced prior controls ([results/controls_reproduction.json](results/controls_reproduction.json), all seven reference values matched exactly), the panel construction counts ([results/panel_summary.json](results/panel_summary.json)) and two descriptive signal summaries (median 60→70 signal change per column across all geometries; median signal per column at 60 s⁻¹). No rival distance, matching bound, protocol comparison or noisy estimator result had been computed.

## 1. Primary question

At an equal budget of 192 diffusion-weighted volumes, do six shells at 32 directions (19 ms: 2400/4750/6000; 49 ms: 2300/4250/6750 s/mm²) separate a 60→70 s⁻¹ change of the MADI ensemble outward-rate label from equal-label geometry changes better than the strongest mixed three-shell design at 64 directions, and does the production estimator recover the information that is present?

## 2. Eligible entries, grouping, weighting

- Dictionary: original `madi_cdmd_d8_D19-49.npz`, supported cellular entries (realized vi 0.40–0.99, free water excluded): 369 geometries × 51 labels. The refined grid is a sensitivity only.
- Rows: nominal V. Within a row, sort by realized vi; adjacent pairs are edges. Two single-geometry rows are ineligible for edges but remain rivals.
- Held out: the row at nominal V = 0.95464 pL (8 geometries), also excluded as a rival, until the development ranking is frozen. Returned as a named adverse check.
- Families: the remaining 47 rows in V order, index mod 3 → CAL (16), SEL (16), EVAL (15). Splits are by geometry family; they are not independent physical truth (shared random streams).
- Weights: equal per row, equal per edge within row; unchanged-geometry strata split each edge weight equally between endpoints; each stratum renormalised to 1.

## 3. Strata

Primary operating point 60→70 s⁻¹. Step strata: sign (+: 60→70, −: 70→60) × packing of sample 2 relative to sample 1 (same, up, down). Null strata: common label 60, 65, 70 × (same, up, down); "same" is identical geometry and label (measurement-noise-only control). Secondary: (i) broad — row extremes ("wide") and adjacent-row nearest-vi pairs ("size"); (ii) operating points 20→21, 20→22, 20→24, 60→65, 100→105, 100→110, 100→120 with every grid label in [lo, hi] as a common null. 25→26.25 and similar fractional targets are unsupported and are not created.

## 4. Protocols and cost

As in the decision record (192: A1, A3, SIX, DC, MATCH; 30 mixed triplets from 19 ms {2400, 3450, 4750, 6000} and 49 ms {4250, 6750, 9850} at 64 directions; 160 replay: A2, A4). MATCH uses 19 ms/4250 and 49 ms/2400, 6000, which were not acquired. It is a numerical control only. A 32-direction shell is represented only by its thermal SD √2 larger. The stored powder mean is identical. Feasibility (gradient at δ = 8 ms from 290 mT/m at 19 ms/6000), baselines (12 interspersed + 5 reverse) and the missing 19 ms/1500 ADC-screen shell (+32 DWIs and 2 baselines if required) are tabulated, never borrowed.

## 5. Noise models

Per sample: Σ = diag(σ_j²)/n_eff + σ₀² s sᵀ + diag((c s_j)²) + diag((a s_j √(64/N_j))²), σ_j = scale × 0.005 √(64/N_j). s = development median signal (labels 60–70, development rows), identical for all hypotheses. Samples independent; joint covariance block-diagonal. Scales 0.5/1/2; n_eff 1/16/64/∞; σ₀, c ∈ {1%, 2%}; provisional angular a ∈ {0.5%, 1%} not reduced by n_eff. **Primary precision: scale 1, n_eff 16, thermal only.** The working width 0.010934 is an estimator setting, not a noise model. Singular Σ: whiten on its support; mean differences with a null-space component are reported as unsupported (mutually singular), never pseudo-inverted.

## 6. Rival families

For each step case, the closest null in: ADJ (identical or adjacent-edge geometries, any non-held-out row, common label in [lo, hi]) — **primary**; BROAD (any two non-held-out geometries chosen independently, common label in [lo, hi]); ANYRATE (any common grid label); OPP and OPP_ANY (labels ordered opposite to the truth); REFINED_BROAD (sensitivity). Searches are exhaustive over the finite set. The block-diagonal covariance makes BROAD/ANYRATE/OPP separable per sample, which is exact; it is verified against brute force on subsets.

## 7. Endpoints and decision bounds

**Experiment A (information).** Primary: weighted fraction of step cases per stratum with ADJ distance d ≥ d_crit = Φ⁻¹(0.95) + Φ⁻¹(0.80) = 2.4865 at primary precision. Secondary: same for other families and scenarios; required repeats n_req = ⌈(d_crit/d₁)²⌉ (thermal only); matching-bound ceilings on average correct-call probability (cutoffs 0.5, 1, 1.5, 2, 2.4865), minimum over cutoffs and the 9 null strata, per step stratum. The pointwise bound is necessary, never sufficient. The ceiling is valid only for the specified weighted distribution and the observations actually supplied.

**Experiment B (estimator).** Noiseless: signed response, fraction of the step recovered, sign (correct/reversed/tied), false gaps, Q_P = q₀.₉₅(|F|)/median(D) (nonpositive denominator fails), boundary posterior means (< 5 or > 125 s⁻¹). Noisy (200 draws per entry, primary scenario plus two): correct, wrong, abstain, false call, tie, failure, all over the full eligible denominator, at threshold-free sign, fixed 5 s⁻¹ and CAL-calibrated cutoffs, with coverage-versus-error curves. Direct contrast ΔC, oriented on CAL noiseless step+_same, with its own CAL-calibrated cutoff. Matched timing differences for MATCH only.

## 8. Ties, boundaries, failures

Exact ties (|gap| = 0) are counted separately and are never calls. Boundary estimates remain in all denominators and are flagged. Any NaN or failed fit counts as a miss for power and as a false call for safety. No case is dropped.

## 9. Development selection (frozen before EVAL and the held-out row are examined)

- Strongest information triplet: SEL rows, primary precision, ADJ: maximise worst step-stratum fraction with d ≥ d_crit; ties broken by the mean fraction, then by name.
- Strongest practical triplet: SEL rows, ORD, primary noisy scenario, calibrated cutoff: among triplets with every null stratum's false-call rate ≤ 5%, maximise the worst step-stratum correct-call rate; ties broken by lower worst false-call rate, then by name. If none qualifies, keep the least unsafe for comparison only.
- Conventional triplet: SEL rows, ORD, primary noisy scenario: minimise weighted mean |K − k_true| over panel sample entries.
- A3 is a fixed reference. It is never the sole comparator.

## 10. Decision branches (evaluated on EVAL rows; Experiment A also on all development rows)

Let *worst* denote the minimum over the six primary step strata.

1. **Six-shell advantage**: SIX exceeds both selected triplets by ≥ 0.10 in worst ADJ fraction ≥ d_crit at primary precision **or** lifts a worst-stratum ceiling below 0.8 to ≥ 0.8, and the advantage keeps its sign under scale 0.5 and 2, baseline 1%, angular 1% and refined rivals → consider a small independent confirmation.
2. **Triplet equivalent**: some triplet is within 0.10 of SIX on worst fraction and on worst ceiling → retain the simpler acquisition within the tested domain.
3. **Estimator failure**: at primary precision some protocol has worst ADJ fraction ≥ 0.8, yet its ORD estimator has worst-stratum noisy correct-call < 0.8 or any null false-call > 5% (calibrated cutoff), or noiseless sign errors on cases with d ≥ d_crit → prioritise estimator development.
4. **Indistinguishable**: every protocol has worst ceiling < 0.8 at primary precision **and** at n_eff 64 → investigate an alternative measurement or report a resolution limit.
5. **Numerical dependence**: a branch 1–4 conclusion changes when the distances are corrected for Monte Carlo variance, the rivals come from the refined grid, or the b-interpolation is changed → prioritise targeted forward verification.
6. **Noise dependence**: a branch 1–4 conclusion changes between thermal-only and coherent or angular scenarios → prioritise measurement-error characterisation.
7. **Simple contrast adequate**: ΔC's noisy correct-call rate is within 0.10 of the best fitted method at matched calibrated false-call → retain the simpler endpoint.

Branches 5 and 6 take precedence when they overturn 1–4. Multiple branches are reported. A primary recommendation is chosen by judgment from the full table.

## 11. Shortcuts and their verification

Separable per-sample nearest-neighbour searches (exact under block-diagonal covariance) are checked against brute-force stacked searches. Whitened distances are checked against direct quadratic forms. Max-flow by integer-capacity `scipy.sparse.csgraph.maximum_flow` with capacities floored at 10⁻⁹ resolution: flooring can only reduce matched mass, and the ceiling is non-increasing in matched mass, so the result stays valid; checked against an LP and hand examples. The posterior is checked against `check_decision.fit`.

## 12. What would overturn the physical hypothesis

The bet is that sampling time dependence at several weightings exposes a change of exchange that packing cannot reproduce. It is overturned in this dictionary if, for every protocol including SIX, consequential ADJ rivals remain below d_crit at n_eff 64 for most of a step stratum, or if the SIX advantage disappears under the coherent and angular scenarios. It is weakened if SIX helps only because two of its shells were never available to the triplets and an equal-cost triplet using those shells matches it.

## Deviation log

| Date | Change | Reason | Outcomes visible at the time? |
|---|---|---|---|
| 2026-12-12 | **Amendment A1 (post-freeze, exploratory): b1500 acquisition sensitivity.** Adds 19 ms/1500 at 32 directions in equal-budget designs: six SIX-with-one-shell-replaced designs, A2+1500, A4+1500, and A3 plus each frozen selected triplet with 1500 added and one shell reduced from 64 to 32 (three reductions each). Same panel, weights, strata, rival families, covariance scenarios, draws, calibration and scoring. Exploratory challengers are selected on SEL rows with the original information and practical rules. Also: a noiseless analysis of the cohort ADC(19 ms, 1500) inclusion rule (ADC = ln(S0/S1500)/1500 ≤ 1.5×10⁻³ mm²/s, S1500 > 0) on dictionary entries. The original primary analysis is unchanged and never filtered by ADC. | Investigator request: b1500 is acquired, in the dictionary, and already needed by the ADC screen; a CAL-only local diagnostic (not run here) motivated it. | **Yes, partly.** Visible when the amendment arrived: the data contract; the reproduced controls; noiseless Experiment B aggregate tables on all development rows (CAL+SEL+EVAL pooled, not separated) for A1, A2, A3, A4, DC, MATCH and SIX; noiseless contrast C and matched-timing summaries; the held-out-row freezing control (28/28 false calls at 5 s⁻¹ for every protocol); run logs. **Not yet visible:** any Experiment A distance, fraction or ceiling; any noisy result; any per-family (SEL/EVAL) result; any amended-design result. The amended designs were never evaluated before this entry. Because pooled noiseless tables that include EVAL rows had been seen, the amendment is not an independent evaluation. |
| 2026-12-12 | **A1 disclosure:** before the exploratory challengers were selected, the information-level tables (Experiment A ADJ/BROAD/OPP fractions and worst ceilings) for the first 11 amended designs had been printed for EVAL and SEL rows. Exploratory selection then followed the original SEL-only mechanical rules (`selection_amendment.json`). | Process transparency. | Yes (amended EVAL information results seen); the amended comparison is therefore not an independent evaluation. |
| 2026-12-12 | Noisy runs beyond the primary scenario were limited to: main + replay protocols and the three frozen triplets at th_s1_n64 and base1_n16 (ORD); DW for SIX, MATCH, A2, A4; TW for A1, A3, SIX, DC, MATCH; REF for SIX, A3, A2 and the three triplets; for A1, the three strongest amended designs (A2+1500, information-triplet+1500r19-3450, conventional-triplet+1500r19-3450) at the same scenarios plus DW and REF. | Runtime (~2 min per protocol-scenario, ~6 min for REF). | Primary noisy results for originals were visible (after frozen selection). |
| 2026-12-12 | Branch 7 is evaluated literally but reported as **degenerate** where both the contrast and the fitted method are near zero correct-call rate. | Literal reading would "retain the simpler endpoint" when both fail. | Yes. |
| 2026-12-12 | Branch 3 is evaluated literally (requires worst ADJ fraction ≥ 0.8, met by no protocol). The ceiling-vs-estimator shortfall is reported separately as a descriptive finding, not as branch 3. | Pre-registered condition. | Yes. |
