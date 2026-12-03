# T1 red-team: "window-tracking" test (H_track vs H_cell)

Scope: reasoning and arithmetic only, no web search, no repository edits. Arithmetic was checked in Python (scratchpad). Items marked [sim] need a simulation before they can be trusted.

## 0. Verdict up front

The test is worth running, but not as specified. The decisive problems are not statistical power (170 subjects makes random error irrelevant) but (a) the long pair is not identified once amplitude is free, (b) H_track's exponent 3/2 is exactly the signature of a time-independent deficit, which a stick compartment, a noise floor, or a fixed amplitude produce naturally, and (c) the prediction band is wider than the single number 3.2 suggests. The run is worth doing only after a null-simulation gate and a pre-registered rule are in place.

## 1. Arithmetic and the prediction

Effective times t = Delta - delta/3 with delta = 7 ms:

| Delta | t (ms) |
|---|---|
| 18 | 15.67 |
| 30 | 27.67 |
| 42 | 39.67 |
| 55 | 52.67 |

- Pair-mean t ratio (long/short) = 46.17/21.67 = 2.13. V ratio = 2.13^1.5 = 3.11. k ratio = 0.47.
- Geometric-mean t ratio = 2.20. V ratio = 3.25.
- The brief's 3.2 is therefore a pair-average choice. The honest band depends on which Delta carries the information: min-min (18 vs 42) gives V ratio 4.0; max-max (30 vs 55) gives 2.6; min-max gives 1.7. Predicted k ratio spans about 0.30-0.70 across these choices. Report the prediction as a band, 2.6-4.0, not 3.2.
- H_track is not two independent predictions. V ~ t^1.5 and k ~ 1/t come from the same scale parameter. Check v_i stability as well. With v_i fixed, rho = 1e6 v_i/V, so H_track also predicts rho_long/rho_short ~ 0.32.
- Within-pair leverage is small: t ratios 1.76 (short) and 1.33 (long), versus 2.84 in CDMD. The cross-pair test works only because the pair-mean lever is 2.13, which confounds time with the within-pair b and attenuation structure.
- Cross-dataset check (rat vs human, cortex): H_track predicts rat V = 0.54-0.57 pL from human 0.69-0.76. H_cell predicts 0.69-0.76. Observed rat 0.41-0.43 means an implicit exponent V ~ t^2.86, not 1.5. Rat and human differ in delta (5 vs 8 ms), field, b-range and an artefact at b >= 4000, so this does not identify the exponent. It does mean the cross-dataset evidence does not support 1.5 cleanly.
- Dimensionless groups check out: D0 t/V^(2/3) = 0.60 (human, t = 16.3 ms, V = 0.73) and 0.72 (rat, t = 13.3, V = 0.415). Both are of the "0.5-0.7" order in the brief.
- k_io evidence is weak. Rat/human cortex k ratio is 71/69 = 1.03, versus 1.00 (H_cell) and 1.23 (H_track, k t constant). Ranges overlap (rat 57-75, human 44-69), so this does not discriminate. It mildly disfavours H_track's point prediction.

## 2. Confound 1: b and Delta are confounded, and b/t is nearly constant

WAND b/t values (s/mm^2 per ms): low shells 140, 145, 146, 147; high shells 281, 289, 292, 294. Gradient amplitude G ~ sqrt(b/t)/delta is therefore matched across Delta within each shell index. The b-range difference between pairs is really an attenuation-range difference (long pair is more attenuated, up to b = 11600, 15500), not a gradient difference.

Consequences:
- Under H_cell with a misspecified model (the audit says the model is rejected at thermal noise, with residuals structured in b), V shifts with the attenuation span the fit sees. So a spurious V shift arises without any time dependence of tissue. [sim]
- Separation: (i) truncate both pairs to a data-driven common attenuation window (e.g. keep only points with S in the same interval, or fixed b*D_app(t) window); (ii) simulate H_cell truth (V = 0.73, k = 60, the library's own signal) through the exact WAND shells, with Rician noise at the expected SNR_0, and fit the same pairs. The null distribution of V_long/V_short is the gate. Record how far it sits from 1.
- Delta also changes delta/t: 0.45 and 0.25 (short), 0.18 and 0.13 (long). The library handles this through its scaling law, but misfit at small delta/t (long pair) is a separate source of bias. Simulate it, do not assume it.

## 3. Confound 2: identifiability

- Parameters: rho, V, k_io (v_i is a constraint, not free), plus a free amplitude a if used. Short pair: 4 data, 3 parameters, 1 dof. With amplitude free: 4 data, 4 parameters, 0 dof. Long pair: 3 usable data (b = 15500 is outside the library), 3 parameters, 0 dof. With amplitude free, the long pair is underdetermined and its V is prior-set.
- Consequence: fixing a = 1 gives the long pair 0 dof but is biased (audit: fitted a ~1.13 on cortex, chi2 23.6 -> 13.8). Freeing a leaves the long pair with no information. The test cannot be run on the long pair without choosing one of these. This must be decided in advance; report results under both and under a in [0.9, 1.2].
- The abstract's 16-48% relative SD (three shells over two Delta) is not a calibrated uncertainty on this model: the audit found the model rejected, so the posteriors are overconfident. The posterior relative SD on V for a 3-shell pair would need to be below ~0.2 in log to separate a 2.6-4.0 shift (ln 1.0-1.4) at 3 SD, which the abstract's numbers do not reliably deliver with 3-4 shells.
- Power is not the bottleneck: 170 subjects gives tiny random error. The threat is systematic bias. Spend the budget on null simulations, not subjects.

## 4. Confound 3: Rician floor at b = 8000-15500 [sim]

- Magnitude data: at S/sigma below ~3 the Rician mean is biased upward, and at zero signal it is sigma*sqrt(pi/2) ~ 1.25 sigma. Estimate of S0 SNR is needed: with SNR_0 ~ 30-50 (sigma 0.02-0.03), any point at S below ~0.1 is floor-affected. GM signals at b = 8000-11600 are plausibly 1e-2 to 1e-3 of S0, so they are at or under the floor.
- Direction: the floor flattens the high-b tail. The fit can absorb this by lowering restriction (larger V) or by raising k or amplitude, so the sign of the bias on V_long/V_short is not determined by reasoning. The NEXI paper's own attribution to noise floor (Chan et al.) shows the same issue exists in the literature. Do not assume a direction.
- Controls: (i) average over the 30 directions as S^2 and correct (not mean of magnitudes); (ii) check whether WAND is magnitude-only and what its noise maps show (unverified); (iii) fit with a Rician/noncentral-chi likelihood rather than Gaussian, and with a and without; (iv) drop shells with S below a threshold and show the ratio is stable.

## 5. Confound 4: stick compartment and time-independent deficits

Key observation: V ~ t^(3/2) is what the fit returns when the observed restriction-like deficit is independent of t. Sphere restriction deficit scales ~ sqrt(D0 t)/R; holding that fixed gives R ~ sqrt(D0 t), so V ~ t^1.5. Similarly k t constant means the exchange deficit is t-independent. So H_track is the statement "both deficits are t-independent", which is exactly what a non-exchanging, non-restricting fraction produces.

- Stick (D_par ~1.7 um^2/ms, no t-dependence) plus permeable spheres: the stick adds a Delta-independent fraction. At short t the sphere restriction is weakest, so the fit must lower V_short to explain the apparent decay. At long t the stick does not decline, so V_long is pushed up. Expected direction: V_long/V_short > 1 spuriously. This is H_track-mimicking. [sim, reasoning only]
- Opposite: the noise floor (section 4) and b-range effects push the other way. An anti-track result (V_long < V_short) is therefore not a clean H_cell signal either.
- So a stick can mimic H_track; the opposite pattern is most plausibly floor or attenuation effects, not sticks. Both must be simulated.
- Amplitude a = 1.13 (fitted, greater than 1) is itself a symptom of a fixed deficit or excess, and the audit already reports a stick helps deep GM. The test should include a stick model variant on the simulated H_cell truth to see whether the ratio moves.

## 6. Scale-free medium: is V ~ t^1.5 exact?

No. The exponent 1.5 holds only if (i) the restriction deficit is t-independent, and (ii) the other groups (bD0, v_i, k t, delta/t) are held fixed across pairs. If the medium has a power-law D(t) ~ t^(-beta) with beta not 0, the fitted size scales as V ~ t^(3(1/2 - beta')) with beta' the exponent of the observed restriction deficit. H_track (1.5) is beta' = 0. Fixed-size spheres give beta' = 1/2 at short times, then saturate at long times.

Regime check: for R ~ 5.5 um and D0 = 3 um^2/ms, the crossover t_c = R^2/D0 ~ 10 ms. WAND times (15.7-52.7 ms) are 1.5-5 t_c. So a fixed-size sphere is already in the intermediate-to-plateau regime across the window, and its t-dependence is not a power law. Any single-size fit will therefore give a t-dependent V even with fixed tissue, and the 1.5 exponent is not guaranteed for H_cell either. The H_cell null simulation (section 2) handles this.

## 7. Cheaper and cleaner tests

(a) Out-of-sample predictive comparison (recommended primary test). Take the CDMD cortex parameters (V 0.76, k 69, rho 1.1e6, v_i ~0.9) with amplitude free. Predict WAND shells under two hypotheses: H_cell (unchanged) and H_track (V scaled by (t_WAND/t_CDMD)^1.5, k by the inverse). Compare held-out log-likelihood across WAND subjects, using the same shell truncation. Only the amplitude is fitted. This avoids the long-pair identifiability problem. Caveat: CDMD and WAND are different scanners, gradients and subjects; the test is a relative comparison, and CDMD fits are rejected at thermal noise.

(b) Model-free Gaussian-regime time-dependence. Use the lowest-b shell per Delta (b <= ~4400) to get D_app(t) = -ln(S/S0)/b, with S0 from the same Delta. Fit ln D_app vs ln t across the four Deltas. A fixed-size sphere predicts a curved log-log profile bending toward the plateau (local slope changing across t_c); a scale-free power law predicts a straight line with slope beta. Check curvature with the 3 non-crossing points plus CDMD/rat for consistency. This is cheap, uses no library, and reads directly on the exponent.

(c) Null simulation gate (mandatory before the real fit): simulate H_cell and H_track truths through WAND shells with Rician noise, stick and no-stick, with a and without. Report the distribution of V_long/V_short under each. Only the real-data result outside the H_cell null band counts.

## 8. Pre-registered decision rule (proposed)

Primary statistic: V_long/V_short (pair-mean t) from the out-of-sample predictive comparison (a) and from the fit with a = 1 on attenuation-matched shells.

- H_track supported only if: predictive log-likelihood favours H_track by a pre-set margin; V_long/V_short lies in [2.0, 4.5] under all three amplitude settings; the k ratio and v_i stability are consistent with the same scale parameter; the effect persists after attenuation matching; and the H_cell null band (simulated, with stick and floor) sits below the observed ratio at 97.5%.
- H_cell supported if the observed ratio lies within the H_cell null band and the predictive comparison favours H_cell.
- Uninterpretable (report, do not interpret) if: the long pair posterior SD in ln V exceeds 0.5 (prior-dominated), the stick or amplitude choice moves the ratio by more than the effect size, the floor-sensitivity check changes sign, or the null band is wider than the 2.6-4.0 window.
- Pre-register the amplitude choice (a = 1 primary, a free sensitivity), the shell-truncation rule, the SNR_0 source, and the noise model before looking at WAND fits.

## 9. Three most dangerous confounds (ranked)

1. Time-independent deficit (non-exchanging stick, amplitude, fixed fraction): reproduces the exact 3/2 exponent and the k t constancy. Most dangerous because it is the same signature as H_track.
2. Rician noise floor at high b in the long pair: biases the very shells that carry the long-pair V; direction not known in advance; cannot be ruled out by WAND alone without SNR_0 and noise-model checks.
3. b/attenuation span versus Delta, and the amplitude/identifiability trade-off: the long pair has 0 dof once a is free, and the b-range difference shifts V under H_cell.

## 10. Revised minimal design

1. Confirm WAND data type (magnitude vs complex), SNR_0 and noise maps (unverified; check headers/documentation first).
2. Null simulations (H_cell, H_track; stick/no-stick; a = 1/free; Rician) through exact WAND shells, to define the null band for V_long/V_short and k ratio. Gate: the real analysis proceeds only if the null band is narrower than the predicted H_track effect.
3. Model-free Gaussian-regime D_app(t) curvature across the four Deltas (test 7b).
4. Out-of-sample predictive comparison H_cell vs H_track using CDMD cortex parameters (test 7a).
5. Pair fits on attenuation-matched shells, a = 1 primary, a free sensitivity; report posterior SD in ln V and whether it is prior-dominated.
6. Crossed pairs (18+42, 30+55) as a consistency check: under H_track the V of a pair should follow its effective mean t, not its Delta labels.
7. Report every outcome under the pre-registered rule in section 8, including the uninterpretable one.

Files consulted: C:\Users\jaden\AppData\Local\Temp\claude\d16fc66cfaad16b4\0748e752-223d-4df3-b68b-ac66c1ea2fa3\scratchpad\BRIEF.md, ...\BRIEF2_state_of_evidence.md. No literature checked (no web search per assignment). The Chan et al. 2025 numbers are as quoted in the proposal and were not verified here.
