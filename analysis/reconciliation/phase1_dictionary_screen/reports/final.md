# Phase 1: exchange identifiability and acquisition dictionary screen

*Final report, 2026-12-12. Internal development screen; preregistered internally (`prereg.md`, frozen 2026-12-12), **not confirmatory**. All results come from the existing MADI dictionary. There are no new simulations, no human data, and no remote compute.*

## 0. The question in one paragraph

The MADI dictionary predicts the powder-averaged diffusion signal for a tissue geometry (packing ρ and cell volume V) and an outward exchange-rate label k_io. Suppose two tissue samples differ only in k_io (60 → 70 s⁻¹). Can a 192-DWI acquisition tell that apart from the case where k_io is the same and the geometry differs instead? We compared the 6-shell design (SIX: 19 ms {2400, 4750, 6000}, 49 ms {2300, 4250, 6750}, 32 directions each) with 3-shell × 64-direction designs (A3 and all 30 mixed triplets), plus reference designs (A1, DC, MATCH, A2, A4). The screen separates three outcomes:

1. the measurements do not contain the information;
2. the information is present but the estimator fails;
3. the comparison is reliable within a domain.

A post-freeze, exploratory amendment (A1) then asked whether the already-acquired Δ19 ms, b = 1500 shell changes the answer (§7).

## 1. Short answer

- **Mostly outcome 1, with a large additional estimator shortfall (outcome 2).** At the primary precision (thermal SD 0.005 at 64 directions, n_eff = 16 voxel-equivalents), no design separates more than ~44% of rate steps from their nearest equal-rate "adjacent geometry" rival at the detection-grade distance d_crit = 2.49 (worst stratum, EVAL rows).
- **Ceilings.** Matching-bound ceilings on the best achievable average correct-call rate are 0.70–0.79 for original designs, all below 0.8. The production posterior-mean estimator realises only 0–15% correct calls in its worst stratum at a calibrated 2.5% false-call cutoff.
- **SIX versus triplets.** SIX is slightly better than the selected triplets, but not by the preregistered margin: +0.03 to +0.06 in worst fraction, and a worst ceiling of 0.783 against 0.73–0.75. Several triplets lie within 0.10 of SIX. **Branch 2 (triplet equivalent) holds; branch 1 (six-shell advantage) does not.**
- **Exploratory b1500 (A1).** Using the Δ19/b1500 shell in an equal-budget design consistently raises worst-stratum information by +0.03 to +0.05. It lifts worst ceilings to 0.79–0.84, past 0.8 for several designs, and roughly doubles the estimator's worst correct-call rate. The best design is the four-shell A2+1500: 19 ms/1500 (32), 49 ms/2300 (32), 49 ms/4250 (64), 49 ms/6750 (64), with worst correct-call 0.20–0.22 at false-call ≤ 3.2%. This is still far from reliable.

**Recommendation: do not fund a six-shell confirmation.** The acquisition choice is not the limiting factor; the remaining reach is limited by information at this precision and by the estimator. Details in §8.

## 2. What was computed (and what was not)

| Experiment | What | Where |
|---|---|---|
| Data contract | 369 supported geometries × 51 labels × 20 columns. Only b = 0, 1500, 6000 are exact simulated columns; other b were PCHIP-interpolated (log S) from the 500-s/mm² source grid. Monte Carlo SE ≈ 3 × 10⁻⁴ per entry. | `results/data_contract.json` |
| Controls | All 7 decision-record controls reproduced exactly (e.g. 301/369, 344/369, 0/28). | `results/controls_reproduction.json` |
| Panel | Development rows split CAL / SEL / EVAL (16/16/15 rows, 104 adjacency edges each). Step strata = sign (±) × packing change of sample 2 (same, up, down). Null strata = common label 60/65/70 × packing. The 8-geometry highlighted row (V = 0.95464 pL) was held out of everything until selection was frozen. | `results/panel_*` |
| A: information | Exhaustive nearest-rival search with whitened distance d = ‖Σ^{-1/2}(μ_truth − μ_rival)‖ across two samples. Rival families: ADJ (identical or adjacent geometries, equal label in [60, 70]; primary), BROAD (any geometries), ANYRATE (any equal label), OPP/OPP_ANY (labels ordered against the truth). 31 noise scenarios. Matching-bound ceilings. | `results/expA/` |
| B: estimator | Production posterior mean (vi 0.40–0.99, quadrature prior, Gaussian width 0.010934, fixed S0) on noiseless signals and on 200 noise draws per entry. Calibrated cutoff from CAL nulls (worst-stratum 97.5% quantile). Variants: ORD (production), DW (direction-weighted), TW (true-noise-weighted), REF (refined dictionary). Direct contrast C and matched timing differences. | `results/expB/`, `results/noisy/` |
| Numerics | Monte Carlo noise injection (5 replicates), MC separation of identified rivals, refined-grid rivals, alternative b-interpolation. | `results/numerics/` |
| A1 amendment | 20 equal-budget b1500 designs through A, B and noisy fits, sensitivity on the strongest three, shell contributions, ADC-screen analysis. | `results/amendment/` |

The noise components are kept separate throughout: thermal noise (per shell, √(64/N) scaling, reduced by n_eff); a shared baseline (σ₀² s sᵀ); a shell-coherent term (c s_j); provisional angular-sampling uncertainty (a s_j √(64/N), not reduced by n_eff); and simulator error (MC SE, treated only in §5). **The working likelihood width 0.010934 is an estimator setting, not a noise model.**

## 3. Information (Experiment A)

**Worst step-stratum fraction of cases with ADJ distance ≥ d_crit** (EVAL rows; the stratum with the lowest fraction):

| Protocol | th_s1_n16 (primary) | th_s1_n64 | BROAD n16 | OPP n16 | worst ceiling n16 | worst ceiling n64 |
|---|---|---|---|---|---|---|
| A1 | 0.367 | 0.424 | 0.297 | 0.371 | 0.730 | 0.896 |
| A3 | 0.427 | 0.509 | 0.410 | 0.427 | 0.772 | 0.913 |
| **SIX** | **0.427** | 0.499 | 0.410 | 0.455 | **0.783** | 0.909 |
| DC | 0.342 | 0.424 | 0.265 | 0.348 | 0.733 | 0.821 |
| MATCH (numerical control) | 0.436 | 0.526 | 0.410 | 0.460 | 0.783 | 0.912 |
| A2 (160 DWI) | 0.418 | 0.508 | 0.112 | 0.249 | 0.750 | 0.867 |
| A4 (160 DWI) | 0.427 | 0.450 | 0.401 | 0.436 | 0.724 | 0.869 |
| info triplet T_19-3450_49-4250_49-6750 | 0.392 | 0.482 | 0.331 | 0.400 | 0.749 | 0.851 |
| practical triplet T_19-2400_19-6000_49-9850 | 0.367 | 0.441 | 0.349 | 0.393 | 0.734 | 0.901 |
| conventional triplet T_19-3450_19-6000_49-9850 | 0.355 | 0.423 | 0.342 | 0.367 | 0.697 | 0.828 |

How to read it:

- **Fractions.** About 56–66% of rate steps have an equal-rate geometry rival closer than d_crit in at least one stratum. For those cases, no test at α = 0.05 reaches 80% power at this precision. This is a per-case (pointwise) statement.
- **Ceilings** bound the *average* correct-call probability any decision rule could achieve over the weighted case distribution at ≤ 5% false calls. They are higher (0.70–0.78) because a rule can trade cases against each other.
- **More data helps only slowly.** Quadrupling n_eff (n16 → n64) raises worst fractions by only ~0.07–0.09: many rivals are almost exact.
- **Rate is the hard axis, not geometry.** BROAD and ANYRATE fractions equal or fall below ADJ. A2 (49 ms only) is almost blind against remote geometry rivals (BROAD 0.11).
- **Packing direction matters.** The hardest steps are those with no packing change, where the nearest rival is a pair of neighbouring geometries at one common rate, and those where packing rises together with the rate (step+_up / step−_down). In step+_up, both changes push the signal in partly opposite directions and cancel (Fig. F4). When packing falls as the rate rises, separation is best (SIX: 0.61 against 0.43).

Figures:

- `figures/F1_separation_heatmap` — all noise scenarios.
- `figures/F2_fraction_below_dcrit` — by rival family.
- `figures/F3_ceilings_by_stratum`
- `figures/F6_six_vs_triplets` — SIX against all 30 triplets.

**SIX vs A3 shell contribution.** Under thermal noise, d²_SIX = ½ d²(A3 shells at 32 dirs) + ½ d²(extra shells at 32 dirs). SIX therefore gains only where its extra shells move the rival more than A3's own shells do. A3's rival is typically separated less than twice as well by the extra shells, so SIX gains little. After re-optimisation, a new rival close to the old one replaces it.

## 4. A concrete rival pair (Fig. F7)

The **truth**: one tissue (geometry 162: intracellular volume fraction vi = 0.45, V = 2.1 pL) measured twice, first with k_io = 60 s⁻¹ and then with k_io = 70 s⁻¹.

**A3's nearest rival** (the weighted-median case): both samples at k_io = 70 s⁻¹, but sample 1 is a more tightly packed geometry (vi = 0.59) and sample 2 a slightly looser neighbour (vi = 0.53).

Under A3's shells (19/2400, 19/6000, 49/4250), the sample-2 − sample-1 differences of truth and rival are almost the same:

| Shell | Truth (×10⁻³) | Rival (×10⁻³) |
|---|---|---|
| 19/2400 | −4.9 | −4.1 |
| 19/6000 | −1.0 | −0.8 |
| 49/4250 | −2.6 | −1.5 |

For comparison, one SD of a difference at primary precision is 2.5 × 10⁻³. The whitened distance is d = 1.25, about half of d_crit. Adding SIX's extra shells does not help much: SIX's own nearest rival sits at d = 1.46.

**In plain words:** "the exchange rate went up" and "the exchange rate was already high and the tissue got slightly looser" both shift all shells in the same direction with nearly the same shell-to-shell ratio. The dictionary says the signal cannot tell them apart at these noise levels.

## 5. Robustness (numerical and noise)

- **Monte Carlo variance.** Injecting a second copy of each entry's MC noise changes worst fractions by ≤ 0.03 (SD across 5 replicates ≤ 0.015). Correcting identified-rival distances for MC variance inflation changes them by ≤ 0.03. MC noise contributes a median of ~0.55–0.68 to d² at primary precision, so it is not negligible for near-rivals, but it is not decisive. (`results/numerics/`, `results/report/numerics_summary.csv`.)
- **b-interpolation.** PCHIP on S instead of on log S makes no change at three decimals.
- **Refined-grid rivals.** BROAD worst fractions drop by 0.03–0.05 for SIX, A3 and the triplets (SIX 0.410 → 0.375; info triplet 0.331 → 0.286). They drop a lot for A1, DC and A2, whose remote rivals were grid-limited. No branch conclusion changes. **Branch 5 does not trigger.**
- **Coherent and angular noise** (baseline 1–2%, shell-coherent 1–2%, angular 0.5–1%). Worst DEV fractions change by ≤ 0.02 and the SIX-minus-triplet sign is preserved. **Branch 6 does not trigger.** At n_eff = ∞, baseline and coherent terms set floors (`F1`).

## 6. Estimator (Experiment B)

**Noiseless** (development rows, ORD):

- The posterior mean recovers only a median of 0.5–4.2 s⁻¹ of the 10 s⁻¹ step in the worst stratum.
- Correct-sign rates are 0.66–0.88, so 12–34% of worst-stratum steps come out with the wrong sign.
- Null gaps at constant rate have q95 |F| of 4–8 s⁻¹. At a fixed 5 s⁻¹ cutoff the null false-call rate reaches 8–29% (DC worst).
- Q_P = q95(|null|)/median(step) = 4–20 (it should be < 1 for a usable estimator).

**Freezing control.** Common out-of-pair weights produce 28/28 false calls at 5 s⁻¹ for every protocol.

**Noisy** (EVAL rows, primary scenario, calibrated cutoff; worst step stratum, worst null stratum):

| Protocol | worst correct (ORD) | mean correct | worst false | mean abstain | mean \|K − k\| (s⁻¹) |
|---|---|---|---|---|---|
| A1 | 0.024 | 0.131 | 0.024 | 0.87 | 10.6 |
| A3 | 0.011 | 0.078 | 0.023 | 0.92 | 11.0 |
| SIX | 0.067 | 0.155 | 0.020 | 0.84 | 11.3 |
| DC | 0.000 | 0.012 | 0.020 | 0.98 | 11.7 |
| MATCH | 0.070 | 0.160 | 0.020 | 0.84 | 11.3 |
| A2 | 0.147 | 0.199 | 0.032 | 0.80 | 10.1 |
| A4 | 0.077 | 0.163 | 0.020 | 0.83 | 11.5 |
| info triplet | 0.009 | 0.102 | 0.029 | 0.90 | 11.0 |
| practical triplet | 0.114 | 0.197 | 0.020 | 0.80 | 9.5 |
| conventional triplet | 0.014 | 0.100 | 0.017 | 0.90 | 9.1 |

**Likelihood variants.** TW (true-noise weighting) helps a little: SIX 0.067 → 0.104, A3 0.011 → 0.090. DW and REF change little; DW slightly lowers SIX. n_eff = 64 roughly doubles SIX (0.130). Baseline noise changes little.

**Simple endpoints.** The direct contrast C (DC) and matched timing differences (MATCH) have correct-call rates of ~0.000–0.001. Their noiseless response to the label is at chance (oriented ΔC ~ ±5 × 10⁻⁵).

**The estimator gap.** The ceilings (0.70–0.78) are an order of magnitude above realised worst correct-call rates (0.00–0.15). The calibrated cutoff (2.5% worst-null false-call) is stricter than the ceiling's 5%. Even so, the posterior mean leaves most of the available information unused. This is a descriptive finding: preregistered branch 3 requires a protocol with worst fraction ≥ 0.8, and none qualifies.

Figure: `figures/F5_separation_vs_estimator`.

## 7. Exploratory amendment A1: the Δ19/b1500 shell

*Dated post-freeze amendment (`prereg.md` deviation log). When it arrived, only the data contract, the controls, pooled noiseless Experiment B tables (including EVAL rows) and the freezing control were visible. Before the exploratory challengers were selected, information-level EVAL tables for 11 amended designs had been displayed. **The amendment is therefore not an independent evaluation.** Original selections were frozen first and are unchanged.*

### 7.1 Designs

All designs have 192 DWIs.

- Six SIX variants: one shell replaced by 19/1500 at 32 directions.
- A2+1500 and A4+1500.
- A3 and each frozen triplet with 19/1500 at 32 directions added and one original shell reduced from 64 to 32 directions (3 reductions each).

That gives 20 distinct designs; no protocols were duplicated. All are gradient-feasible (≤ 290 mT/m).

### 7.2 Results

EVAL rows, primary precision:

| Design | worst ADJ frac | worst ceiling | worst correct (ORD) | worst false | ORD n64 | DW |
|---|---|---|---|---|---|---|
| SIX (ref) | 0.427 | 0.783 | 0.067 | 0.020 | 0.130 | 0.052 |
| A2 (ref, 160 DWI) | 0.418 | 0.750 | 0.147 | 0.032 | 0.184 | 0.148 |
| **A2+1500** (exploratory info & practical challenger) | **0.473** | **0.821** | **0.197** | 0.032 | 0.313 | 0.275 |
| info triplet + 1500 (3450 → 32) | 0.459 | 0.798 | 0.185 | 0.029 | 0.317 | 0.200 |
| conventional triplet + 1500 (3450 → 32) | 0.429 | 0.791 | 0.213 | 0.024 | 0.300 | 0.198 |
| SIXr19-6000 | 0.464 | 0.838 | 0.151 | 0.027 | — | — |
| A3+1500r19-6000 | 0.459 | 0.839 | 0.126 | 0.025 | — | — |
| A4+1500 | 0.455 | 0.810 | 0.077 | 0.023 | — | — |

**Sensitivity checks** on A2+1500, the two triplet+1500 challengers and their comparators:

- MC injection: A2+1500 0.477 ± 0.013.
- Refined rivals: BROAD 0.418, against 0.375 for SIX.
- Baseline 1%: the ordering is unchanged.
- REF likelihood: worst correct is similar (0.196).
- DW likelihood: A2+1500 improves to 0.275.

**Why b1500 helps, and why only a little** (`results/report/amend_contributions_summary.csv`, `results/amendment/local_sensitivity.csv`):

- **Raw precision and leverage.** At b = 1500 both the rate response and the packing response are ~1.6–2× larger in absolute signal than at 19/2400 (median rate response −0.0104 against −0.0062). With the same absolute thermal SD, b1500 is simply a more precise shell for this contrast.
- **Different balance.** Its rate-to-packing ratio is −0.76, against −0.85 to −0.90 for the 19 ms shells used and −0.90 to −1.04 at 49 ms. It points in a slightly different direction in signal space, which is what helps against equal-rate geometry rivals.
- **It eliminates the old rival.** For each reference design's nearest ADJ rival, b1500 contributes 50–92% of the challenger's squared separation from that rival. The old rival's median d² rises from 0.7–5.0 to 9–26.
- **But other rivals replace it.** After global re-optimisation the challenger's own nearest rival has median d² of only 5–9. Of the cases the reference left below d_crit, only 5–16% become separated. About 25–65% of the new rivals are the *same* rival pair, now further away; the rest are new pairs. b1500 almost never makes a case worse (≤ 0.2%).
- **The estimator exploits part of the gain.** Noiseless worst median response rises from 1.2 (SIX) to 3.0 s⁻¹ (A2+1500). Noisy worst correct-call roughly doubles to triples. The improvement is larger, relatively, than the information gain: b1500's large, well-measured response suits the posterior-mean weighting.

### 7.3 ADC screening (noiseless diagnostic on dictionary entries)

The rule is ADC = ln(S0/S1500)/1500 ≤ 1.5 × 10⁻³ mm²/s. This is equivalent to S1500 ≥ 0.105 (`results/amendment/adc/`).

- **It is a cell-volume filter.** It retains 52% of development geometries at k = 60, 100% of the smallest-V tertile and 0% of the largest-V tertile. Within the dictionary it removes most large-cell geometries.
- **It depends on the label.** Retention falls from 52.4% to 49.9% as k goes from 60 to 70 s⁻¹, because faster exchange raises ADC.
- **Inclusion changes between paired samples** in 2.3% of same-packing steps and 4.5% of packing-down/rate-up steps (EVAL). For constant-rate nulls it changes in 1.8–2.7%.
- **These flips are comparable to the 5% false-call budget and the 2–3% realised false-call rates**, so a screened analysis could be biased toward or against detecting a change. The primary panel was never filtered.
- **Not tested:** the noisy screen. The cohort computes the screen from per-voxel shell-averaged b1500 and b0, and the illustrative noise model does not specify the per-voxel b0 averaging. We report the noiseless diagnostic only.

### 7.4 Acquisition cost

TR 3.8 s, 12 interspersed + 5 reverse-phase b0.

| | Fixed anatomical inclusion | With ADC screen required |
|---|---|---|
| Any original 192-DWI design | 13.24 min | **15.39 min** (+32 DWI + 2 b0 for the screen shell) |
| A2, A4 (160 DWI) | 11.21 min | 13.36 min |
| Any b1500 192-DWI design | 13.24 min | **13.24 min** (screen shell already acquired) |

Acquiring b1500, fitting b1500 and screening on b1500 are three separate decisions:

- **Acquiring** it is required anyway if the ADC screen is kept.
- **Fitting** it is where the information and estimator gain comes from.
- **Screening** on it is where the selection concern lies.

## 8. Decision

### 8.1 Preregistered branches (original study; EVAL rows; amendment excluded)

| Branch | Holds? | Evidence |
|---|---|---|
| 1. Six-shell advantage | **No** | SIX − selected triplets: +0.060 and +0.035 in worst fraction (< 0.10). SIX worst ceiling 0.783 < 0.8. The sign is preserved under scale 0.5/2, baseline 1% and angular 1%. |
| 2. Triplet equivalent | **Yes** | 27 of 30 triplets lie within 0.10 of SIX on both worst fraction and worst ceiling, including all three frozen selections. |
| 3. Estimator failure | No (as written) | No protocol has worst fraction ≥ 0.8. A large ceiling-to-estimator gap is reported descriptively (§6). |
| 4. Indistinguishable | No | Worst ceilings < 0.8 at n16 (0.70–0.79), but 0.78–0.93 at n64, and ≥ 0.8 for most designs. The limit is precision-dependent, not absolute. |
| 5. Numerical dependence | No | MC, refined-rival and interpolation sensitivities change no branch. |
| 6. Noise dependence | No | Coherent and angular scenarios preserve the conclusions. |
| 7. Simple contrast adequate | Degenerate | C and T are within 0.10 of the fitted method only because both are near zero (see deviation log). |

**Primary recommendation (judgment from the full table):**

- **Retain a simpler three-shell acquisition** within the tested domain. Do not fund a six-shell independent confirmation.
- **Give next priority to the estimator**, not the acquisition. The decision rule realises a worst correct-call rate of ≤ 0.15 where a matching-bound ceiling of ~0.75–0.78 is available.
- **Report a precision-dependent resolution limit**: at n_eff = 16, more than half of rate steps have an equal-rate geometry rival within d_crit.

Per the instructions, **the next experiment is not started.**

### 8.2 Amended (exploratory) recommendation, reported separately

If any acquisition change is made, include Δ19/b1500 at 32 directions in place of a 64-direction shell, e.g. A2+1500. At equal cost it adds +0.03 to +0.05 in information. It lifts worst ceilings past 0.8 and roughly doubles the estimator's worst correct-call rate. When the ADC screen is required anyway, it saves 2.15 min (34 volumes) per session. This changes *which* simple acquisition to prefer. It does not change the conclusion that the acquisition is not the bottleneck.

### 8.3 Answers to the amendment questions

**A. Would omitting b1500 have changed our recommended acquisition, estimator or next experiment?**
The acquisition: yes. Without b1500 we would recommend a 64-direction triplet; with it, a b1500-containing equal-budget design (A2+1500 or triplet+1500) is preferred. The estimator priority and the next experiment: no.

**B. Does b1500 improve the information available after genuinely equal-cost reallocation and global rival re-optimisation?**
Yes, modestly and consistently. All 20 designs improve on their originals: +0.03 to +0.05 worst fraction, ceilings +0.03 to +0.07, robust to MC noise and refined rivals. Most of the gain disappears on re-optimisation, because other rivals replace the eliminated ones.

**C. Does the existing estimator exploit any improvement?**
Partly. Worst correct-call goes from 0.07 to 0.15–0.21 at a similar false-call rate, and DW adds more for A2+1500 (0.275). It remains far below the ceilings.

**D. Does a simpler four-shell design with b1500 match or outperform six-shell designs?**
Within this dictionary, yes. A2+1500 beats SIX and every SIX-with-b1500 variant on worst fraction (0.473 against ≤ 0.464) and worst correct-call (0.197 against ≤ 0.159). Its worst ceiling is slightly lower than the best SIX variants (0.821 against 0.838), so on the ceiling it matches rather than wins. Caveat: its 49 ms/4250 and 49 ms/6750 shells carry most of the rate information, and it depends on a single 19 ms shell.

**E. Does the use of b1500 for ADC screening introduce a material selection concern?**
Yes, potentially. In the dictionary the screen acts as a cell-volume filter and its retention depends on the exchange label. Inclusion flips between paired samples in up to ~4.5% of steps, comparable to the false-call budget. Keep the primary analysis unscreened, or apply one common mask to both samples.

**F. What is the strongest remaining reason an apparent b1500 advantage might fail with real tissue or independent signals?**
At b = 1500 the signal is most sensitive to everything the dictionary leaves out or idealises:

- extracellular, free-water and CSF partial volume;
- Gaussian-phase and powder-average approximations at lower b;
- the fixed baseline and S0 normalisation (b1500 sits next to b0 in the shared normalisation).

The b1500 advantage rests on a large, cleanly modelled absolute response. A real-tissue model residual of order 10⁻² at b1500 would swamp the 10⁻² rate response it exploits. Truth and rivals here come from the *same* simulator, so this mismatch is invisible in the screen.

## 9. Strongest counterargument to the recommendation

The whole screen is internal to one dictionary. Truth, rivals and the estimator's library share the same forward model, Monte Carlo realisation (common random numbers) and b-interpolation. In that setting "rate looks like packing" could be an artefact of how this simulator parameterises geometry (ρ, V on a coarse grid) rather than a property of tissue. A model with different geometry degrees of freedom might break the degeneracy, which would make the six-shell design's extra timing information valuable after all. Conversely, misspecification could make every design worse than reported. Our refined-grid check shows rivals get *closer*, not further, as the geometry grid is refined, which argues against the first possibility, but it cannot exclude a different model family.

## 10. Smallest additional observation that could change the recommendation

A test–retest estimate of the **shell-mean signal variability and model residual at Δ19/b1500 and Δ49/4250 in the target tissue**, i.e. the real n_eff and coherent error per shell, from existing repeated acquisitions.

- If the effective precision is ~4× better than assumed (n_eff ≳ 64), worst ceilings exceed 0.9 and SIX's lead over triplets stays below 0.1. The acquisition recommendation stands, but branch 4's resolution limit lifts.
- If b1500 carries a coherent residual ≳ 1% of signal, the amended preference for b1500 designs should be withdrawn.

## 11. Limits and guards

- Dictionary results; no generalisation to human cortex.
- No claim of global protocol optimality: only the listed finite designs were tested.
- The k_io label is the MADI I Eq. 5 ensemble outward rate. It is not a two-way exchange rate (k = k_io/(1 − f) for a two-site model), not 1/⟨τ_i⟩, and not AXR.
- The 8-geometry highlighted row was used only after selection: adverse-row results are in `results/noisy/noisy_strata.csv` (rows = ADVERSE) and `results/expB/`.
- MATCH uses unacquired shells (numerical control only).
- 32-direction shells are represented by a √2 larger thermal SD; the angular term is provisional.

## 12. Files

- `results/report/branches.json` — decision table.
- `results/report/*.csv` — summary tables.
- `reports/decision.json` — machine-readable decision.
- `figures/` — F1–F7 and FA1–FA2, as PNG and PDF.
- `results/logs/run_commands.txt` — every command run.
- `results/input_manifest.json` — hashes, environment, seeds, runtime.
- `prereg.md` — protocol and deviation log.
- `tests/test_phase1.py` — 15 verification tests.
