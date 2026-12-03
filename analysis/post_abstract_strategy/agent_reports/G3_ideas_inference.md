# G3: Statistics / inference / experimental-design ideas for the MADI project

Scope: ten ideas, written as a Bayesian statistician working on misspecified simulators. No web search. Facts are tagged [project] (observed in the project data or code, as summarised in BRIEF2), [lit] (published, from memory), or [unsure]. Numbers quoted from BRIEF/BRIEF2 are not re-derived here.

Working premises taken from the state of evidence:
- The library model is rejected at thermal noise (chi2 18-37 on nine shells), and the fixed sigma_m = 0.011 absorbs misfit. [project]
- A free amplitude a (S -> aS) gives a ~ 1.13 and cuts cortical chi2 from 23.6 to 13.8. [project]
- At k_io = 0 the library predicts S(D49)/S(D19) = 2.0 at b = 4250; the data give 0.90. [project]
- The library obeys an exact scaling law: normalised signal depends on v_i, b*D0, D0*t/V^(2/3), k_io*t and delta/t. [project] (Whether t means Delta or Delta - delta/3 is [unsure].)
- Two-Delta gain is entirely along ln(rho/V); v_i is not improved. [project]
- Public human data: CDMD (two Delta, 19 and 49 ms, delta 8 ms, 14 subjects, 7 rescanned) [project]; WAND (four Delta at about 18/30/42/55 ms, only two b-values per Delta, delta about 7 ms) [lit/unverified]; Connectome 2.0 (two Delta, 8 b per Delta) [lit/unverified]. I assume the "2 and 4 diffusion times" pair in the assignment is CDMD and WAND [unsure].

---

## Ranking by value of information per unit effort

| Rank | Idea | Effort | Why this position |
|---|---|---|---|
| 1 | I8 Parametric negative controls for the exchange claim | Low (library lookups plus analytic sticks) | Directly tests the headline k_io claim; could kill it in a day |
| 2 | I2 Replicate-residual decomposition of misfit | Low (existing 7 rescans) | Decides whether the rejection is systematic or noise; needed before any honest-uncertainty claim |
| 3 | I10 Amplitude and normalisation audit | Very low | Free amplitude a = 1.13 is unexplained; cheap to rule out artefacts |
| 4 | I3 Leave-one-Delta-out predictive comparison | Medium | Tests the model on the thing that matters (extrapolation in Delta), with the right null |
| 5 | I7 Identified sets and robust functionals (reporting) | Low | Changes what is reported at no compute cost |
| 6 | I1 Discrepancy-aware likelihood and calibrated coverage | Medium | Needed for honest uncertainty; depends on I2 for the discrepancy scale |
| 7 | I4 Discrimination design over library plus rival | Medium-high | Highest value for the FSE rat plan; needs an analytic rival implemented carefully |
| 8 | I9 Scale-free apparent-V test (risky, keep alive) | Medium | Bold reinterpretation; cheap test, but per-Delta V is poorly identified |
| 9 | I5 Repeatability-versus-identifiability diagnostic | Medium | General method and publishable, but slower and the payoff is for the paper, not the next measurement |
| 10 | I6 Hierarchical pooling as a substitute for a second Delta | Medium | Expected answer is "no"; worth one simulation to show it |

First: I8 and I2 in parallel (both are read-only analyses on existing outputs). Risky idea to keep alive: I9.

---

## I1. Honest uncertainty under rejection: discrepancy-aware likelihood

**Claim.** With the model rejected at thermal noise, posteriors computed with sigma = thermal noise are overconfident. The posterior widths reported for rho and V (and for k_io) are conditional on a model known to be wrong, so they must be widened in the directions that misfit can mimic. Two concrete routes are given.

**Method A: additive GP discrepancy.**
y(b,Delta) = mu(theta; b, Delta) + delta(b, Delta) + eps,  eps ~ N(0, sigma^2 I),
delta ~ GP(0, tau^2 k_b(b,b') k_D(Delta,Delta')).
Marginal likelihood: y ~ N(mu(theta), Sigma_delta + sigma^2 I). For the two-Delta design, k_D is a 2x2 matrix (identity or a free correlation). tau is not free: take it from the replicate decomposition in I2 (systematic residual SD). Without I2, tau is a nuisance and the posterior will widen by an arbitrary amount.

**Method B: sandwich (misspecified Bernstein-von Mises).** Use the pseudo-true parameter theta* (the closest library point in KL sense) and the sandwich covariance
Sigma_sand = (J^T J)^(-1) [ J^T diag(r^2) J ] (J^T J)^(-1),
with J the Jacobian of the library signal with respect to (ln rho, ln V, k_io) at theta*, and r the residuals. The Jacobian comes from finite differences on the library grid, so it is noisy; use smoothed local regression or a small local re-simulation. Report the sandwich-scaled posterior as the "misspecification-honest" result.

**Smallest decisive test.** Simulate from a misspecified truth (for example the sticks-plus-sphere, k = 0 model of I8) at the CDMD protocol, with noise matched to measured thermal noise. Fit the library. Compute empirical coverage of nominal 90% intervals for pseudo-true ln(rho/V) and k_io, across about 200 noise draws.
- Predicted under the thermal-noise posterior: coverage of k_io well below 90% (guess 30-60%) [unsure].
- Predicted under sandwich or GP-A (with tau from I2): coverage near nominal, with intervals wider mainly along the single-Delta ridge in (V, k_io). [unsure]
- If coverage is still poor under sandwich, the single-model framing itself is the problem and I9 becomes more important.

**Pitfalls.** The "truth" for a rival is only defined through its KL projection onto the library, so every coverage statement must name the pseudo-true target. The GP discrepancy can absorb the very Delta dependence that carries the two-Delta information; constrain delta to have a Delta-independent amplitude or check that the two-Delta gain survives. With 14 subjects the sandwich is noisy; estimate it per voxel in simulation, not from the group.

**What each outcome changes.** If widened intervals still exclude the Springer-group point (k_io about 6.6 s^-1, V about 5 pL), the disagreement is robust to misfit and the statement can be made. If they do not, the ISMRM result has to be written as conditional on the model class, not as a posterior finding.

---

## I2. Replicate-residual decomposition of misfit

**Claim.** The seven rescans let us split the misfit into a reproducible part (systematic model error, which a discrepancy term should carry) and a non-reproducible part (noise or physiological variation). This is the empirical basis for I1's tau, and it tells us whether the thermal-noise rejection is a model statement or a noise-model statement.

**Method.** For each subject s and scan t in {1,2}, fit the library to scan t. To avoid fitting scan noise into the residual, evaluate scan t' on the fit from scan t (cross-fit) and vice versa. Let r_s,t(b,Delta) be the cross-fitted residual vector.
- Systematic variance (shared across scans): V_sys = mean over s and b of [ r_s,1(b) * r_s,2(b) ] (independent noise cancels in expectation).
- Random variance: V_rand = mean over s, b of [ (r_s,1(b) - r_s,2(b))^2 / 2 ].
- Shape check: the cross-scan correlation of the residual profile over b, rho_12(b) = corr over s of r_s,1(b) and r_s,2(b).
- Null: permute scan labels across subjects (7 pairs, 14! order is too large, so use random pair-swaps) to get the null distribution of V_sys.

**Smallest decisive test.** Compute V_sys and V_rand and the profile correlation.
- If the residual shape (positive at lowest b, negative mid b, positive at highest b) is reproducible, rho_12 is high (above 0.5) and V_sys is significant against the null. Then the rejection is a model statement, and tau in I1 is about sqrt(V_sys).
- If rho_12 is near zero and V_rand is comparable to the chi2 excess, the rejection is a noise-model or physiological problem, and the thermal sigma may be underestimated at some b (Rician or non-Gaussian noise, b-dependent SNR, motion). Then fix the noise model before touching the physics.

**Pitfalls.** Seven subjects is a small sample; report the permutation null, not a p-value from normal theory. Rescans may be on different days, so physiological change is in V_rand; this biases toward "noise". Residuals computed within the same fit are biased toward zero; the cross-fit is required.

**What each outcome changes.** It decides which of two stories goes into the paper (model misfit versus noise model) and gives I1 its tau. It is the cheapest check that can change the framing of the headline.

---

## I3. Leave-one-Delta-out predictive comparison across rival families

**Claim.** The relevant question for rival models is whether they extrapolate in diffusion time, not how well they fit the Delta they were trained on. Train each model on the shells of one Delta, predict the held-out Delta, and score.

**Models (complexity matched as far as possible).**
- M1: MADI library, (ln rho, ln V, k_io) plus fixed D0 and amplitude a (give a a prior N(1, 0.05) in all models, or none).
- M2a: sticks plus non-exchanging sphere (two compartments, no exchange), with D_par, D_in, volume fraction and sphere radius free.
- M2b: sticks plus sphere with Karger exchange (NEXI-like or sphere+exchange), with comparable parameter count.
- M3: scale-free or disordered medium, e.g. a power-law (or log-uniform) distribution of sphere radii without exchange, with one extra shape parameter.
- M0: flexible phenomenological null, separately per Delta (for example a bi-exponential in b with free amplitudes), to calibrate what is predictable at all.

**Method.** For each subject and each held-out Delta h, let train = other Deltas.
- Posterior on training data, theta_j with weights w_j(y_train) for M1 (library sum); MCMC or importance sampling for the analytic rivals.
- Log predictive density of held-out shells: log p(y_h | y_train, M) = log sum_j w_j N(y_h; mu_j(h), Sigma).
- Sigma: thermal sigma (for comparability) and the sandwich version (I1).
- Paired difference: Delta-ELPD(M1 - M2) per subject, mean and SE across subjects, clustering rescans within subject.

Posterior predictive check on a targeted functional: T = S(b_high, D49)/S(b_high, D19) (data about 0.90; model at k = 0 about 2.0). For each model, compute the posterior predictive p-value of T. This is not out of sample, so present it as a diagnostic only.

**Data.** CDMD has two Delta, so LODO is a one-step extrapolation with one Delta training. WAND has four Delta with two b each; LODO there trains on three Delta and predicts the fourth, which is a much better test of extrapolation. Use WAND for the main test and CDMD for replication. Note WAND's two b-values per Delta carry about two numbers per Delta, so single-Delta fits are very underdetermined there.

**Smallest decisive test.** Simulate from M2a and M1 at the CDMD and WAND protocols with matched noise. Compute the LODO ELPD gap. If, under a truth, the gap is within noise (SE larger than the gap), the test has no power at this n and the data cannot discriminate.

**Predictions.**
- If the library were the true generator, held-out Delta predictions should be within noise. Since it is rejected, expect M1 to lose ELPD to whichever rival captures the Delta trend (probably M2a or M3) [unsure].
- The M0 null tells us the ceiling; if no model beats M0 on held-out Delta, all models are only describing within-Delta shape.

**Pitfalls.** Amplitude a must be treated identically across models, or the comparison is about normalisation. Rivals with more parameters can win LODO by flexibility; use the flexible null M0 and penalise via ELPD rather than fit. Clustering matters: 14 CDMD subjects contain 7 duplicate pairs, so effective n is about 7 for rescan-based claims.

**What each outcome changes.** A clear M2 or M3 win on held-out Delta moves the paper from "fitted k_io" to "model-class choice". A tie with M0 means the Delta-dependence is not resolvable from these data, which should be stated.

---

## I4. Designing acquisitions to discriminate models rather than to sharpen parameters

**Claim.** The next protocol should maximise expected information about which model class generated the data, not reduce posterior SD of rho and V. The objective is the mutual information between model index and data.

**Objective.** For models m in {M1 (library), M2 (analytic rival)} with prior pi(m), parameters theta_m with prior p(theta_m | m), and design xi (a set of (b, Delta, delta) acquisitions plus a direction scheme):
U(xi) = I(M; Y | xi) = sum_m pi(m) E_{theta|m} [ KL( p(y | m, theta, xi) || p_bar(y | xi) ) ],
with p_bar(y|xi) = sum_m pi(m) p(y | m, xi) and p(y | m, xi) = integral of p(y | theta, m, xi) p(theta | m) dtheta.

**Computation from a discrete library plus an analytic rival.**
- M1 side is exact and cheap: for the library grid j with prior weights w_j, p(y | M1, xi) = sum_j w_j N(y; mu_j(xi), sigma^2 I). Since mu_j(xi) is a lookup from the library at any (b, Delta, delta) it covers, every candidate design is an evaluation with no new simulation.
- M2 side: p(y | M2, xi) by importance sampling over prior draws of phi, or by Laplace per draw if a quadratic approximation holds.
- Monte Carlo estimator: draw N samples (m_n, theta_n, y_n) from the prior predictive; U_hat = (1/N) sum_n log [ p(y_n | m_n, xi) / sum_m pi(m) p(y_n | m, xi) ].
- Maximum is log 2 (about 0.69 nats) with equal priors.
- Optimisation: exchange algorithm (Fedorov-style) over the candidate set (b in the library's 25 values, Delta on the library grid, delta fixed at the hardware value), with a budget of N_shells. Greedy forward selection is adequate as a first pass.

**Cheaper surrogate (T-optimality, Atkinson-style).**
T(xi) = sum_i [ mu_1(x_i; theta_1*) - mu_2(x_i; phi*(xi, theta_1*)) ]^2 / sigma^2,
where theta_1* is a posterior draw of M1 and phi* is the least-squares fit of M2 to M1's curve at xi. Average over theta_1 draws and take the symmetric version (swap roles). Use this to screen; use U for the final choice.

**Smallest decisive test.** Compute U for (a) the nine-shell CDMD design, (b) the planned rat FSE design (delta 5, Delta 15/40, b 1000-6000), and (c) the optimal design at the same budget. Compare with a few nats-fraction threshold, for example requiring the optimal design to exceed the planned design by at least 0.05 nats. If the gain is below that, the planned rat sequence should not be changed for model discrimination.

**Predictions (to check).** The best discriminating designs should exploit the Delta ratio at high b, where restriction-only and exchange models differ most. This is where the library's k = 0 prediction (2.0) and the data (0.90) diverge. The optimal Delta set is probably spread widely (ratio about 2.5 or more), not clustered [unsure]. Under M2a truths, the nine-shell CDMD design will give U well under 0.1 nats [unsure].

**Pitfalls.** The rival's parametrisation controls the result; use a set of rivals and a maximin or average over them. D0 must be free in both models, or discrimination trivially comes from a D0 mismatch. Gradient and b-value limits of the scanner must be checked. U is a model-level criterion; a design that discriminates may be poor at estimating parameters, so report both.

**What each outcome changes.** This decides the rat FSE protocol and whether an extra human acquisition is worth requesting. If discrimination gains are small everywhere, the honest answer is that the current data cannot separate the families, and that is a result.

---

## I5. "Repeatable but not identifiable" as a general diagnostic

**Claim.** Test-retest repeatability of a Bayesian or grid estimator can be produced entirely by the prior. A general diagnostic should separate the data-driven part of repeatability from the prior-driven part, for any microstructure model.

**Quantities.** For parameter k of a model with prior p_0(theta_k):
- Shrinkage index: SI_k = 1 - Var(theta_k | y) / Var_0(theta_k), averaged over subjects; near 0 means data are uninformative, near 1 means data-dominated.
- Between-subject prior dominance: BS_k = Var_subjects( E[theta_k | y_s] ) / Var_0(theta_k); small BS means the estimates across subjects barely move from the prior.
- Null repeatability: wCV_null_k = within-subject CV obtained when the same pipeline is run on simulated replicates whose truth is drawn at random from the prior (no subject information). If observed wCV_k is close to wCV_null_k, repeatability is prior-produced.
- Repeatability ratio: RR_k = wCV_obs,k / wCV_null,k. RR near 1 means "repeatable, not identifiable"; RR much less than 1 means the data are doing work.
- Diagnostic flag: repeatable (low wCV) AND BS_k small AND profile-likelihood interval wide.

**Method.** Simulate the full pipeline (noise, grid posterior, the same prior) at the real protocol, both with truths from a physiological range and from the prior. Compute the four quantities. Repeat for a parameter known to be identifiable (for example a free D0 with the diffusion-time-independent signal, or v_i), as a positive control.

**Smallest decisive test.** Apply to the existing GM results. Prediction: rho and V show RR near 1 and BS small; the identifiable control shows RR well below 1 and BS near 1 [unsure]. A failure would be RR well below 1 for rho/V, which would mean the repeatability is data-driven after all.

**Pitfalls.** wCV_null depends on the prior; run a sensitivity over prior choices (uniform, log-uniform, population-informed). Low wCV can also come from low physiological variance across rescans; the null separates this only if the noise model is realistic. This diagnostic is necessary but not sufficient for identifiability; profile likelihood (I7) is still needed.

**What each outcome changes.** If confirmed, this becomes a general reporting rule: repeatability is reported only with RR and BS. It is a paper, not a next measurement; medium priority.

---

## I6. Can hierarchical pooling substitute for a second diffusion time?

**Claim.** Population pooling (empirical Bayes or full Bayes across subjects or voxels) narrows subject posteriors, which looks like added information. But the narrowing is prior-driven and cannot reveal a direction the population does not contain. Pooling is not a substitute for a second Delta.

**Method.** Model theta_s ~ N(mu, Sigma) across subjects, with y_s | theta_s from single-Delta likelihoods. Empirical Bayes maximises integral of prod_s p(y_s | theta_s) N(theta_s; mu, Sigma) over (mu, Sigma); on the library grid these integrals are sums. Use full Bayes with weakly informative hyperpriors, because 7 independent subjects is too few for stable Sigma. Shrinkage along eigen-directions k: 1 - lambda_k, where lambda_k is the posterior-to-prior variance ratio.

**Smallest decisive test.** Two-part.
1. Known-truth simulation: draw truths from a population with known Sigma (taken from the two-Delta fits), simulate single-Delta data, run hierarchical and non-hierarchical fits, and compare RMSE of ln(rho/V) against the two-Delta estimator.
2. Injection: insert a subject whose true ln(rho/V) lies well outside the population range, and check how much the hierarchical posterior shrinks it.

**Predictions.** Hierarchical single-Delta posteriors will look narrower than two-Delta posteriors along ln(rho/V) when Sigma is estimated tight, but the injected atypical subject will be shrunk strongly (more than about half the deviation) [unsure]. Pooling will therefore reproduce the two-Delta identified set only where the population happens to be tight, and will be biased where it is not.

**Pitfalls.** Rescans are not independent subjects; model subject as a random effect. Population choice (cortex vs putamen vs whole brain) changes the answer. Empirical Bayes can collapse Sigma to near zero in small samples, which gives spuriously narrow posteriors.

**What each outcome changes.** If pooling shrinks an injected outlier heavily, the approach is ruled out as a replacement for a second Delta and should be reported as a prior assumption. If it does not, pooling may be a useful complement for rat data, which has few voxels per animal.

---

## I7. Report identified sets and robust functionals, not point-identified parameters

**Claim.** Given the scaling law and the rejection, the defensible outputs are (a) identified sets for quantities the data constrain, (b) the dimensionless groups the data constrain, and (c) model-free functionals computed directly from the data.

**Dimensionless groups.** From the scaling law, per Delta the normalised signal depends on v_i, Pi_1 = D0 t / V^(2/3) and Pi_2 = k_io t (with t the diffusion time, [unsure] whether Delta or Delta - delta/3), plus delta/t. So report identified sets in (v_i, ln Pi_1, ln Pi_2) and translate to (rho, V, k_io) at the end. This makes clear that single-Delta ridges are a statement about one combination, not about V alone.

**Identified sets.** Profile-likelihood sets at a threshold from the rejection-aware likelihood (I1): Delta chi2 below the chi2_k quantile, scaled by the sandwich factor or by tau. Report for ln(rho/V) (the only direction the two-Delta data constrain), not rho and V separately. Do not claim v_i improves.

**Robust functionals.** Quantities computed model-free from data:
- R(b) = S(b, D49) / S(b, D19) with bootstrap CIs over subjects. The data give about 0.90 at high b.
- Apparent kurtosis peak location and its Delta trend.
- Cross-model bounds: the range of k_io reproduced across all rival families that fit the data within the rejection threshold, which needs I8 and I3 to define.

**Smallest decisive test.** Compute the profile-likelihood identified sets for ln(rho/V) under each candidate noise and discrepancy model. If the width changes by more than a factor of about 2 between models, the set is not robust and must be reported as a range across models.

**Pitfalls.** An identified set is conditional on the model class; "robust" means robust across a stated class. Profile likelihood on a grid can be ragged; smooth or use a fine grid.

**What each outcome changes.** This changes the reporting rule for the paper and the ISMRM follow-up. It costs little compute and should be done regardless of the other ideas.

---

## I8. Parametric negative controls for the exchange claim (rank 1)

**Claim.** The headline k_io is only evidence for exchange if non-exchanging rivals, fitted with the same library, do not reproduce the observed k_io, V and residual pattern. The k = 0 prediction already shows the library needs about 50 s^-1 to cancel its own restriction, which suggests k_io may mostly absorb a restriction-shape mismatch [project]. Test this directly.

**Method.**
1. Set up truths at the CDMD protocol (delta 8, Delta 19/49, the nine b-values), noise matched to measured thermal sigma (about 0.005) and Rician if appropriate.
2. Truth families:
   - T0: sticks plus non-exchanging sphere (M2a), with parameters fitted to the cortex data under that rival (not under MADI). Sticks use the isotropic-averaged Dawson-type form with D_par; sphere restriction from a standard series or Monte Carlo [unsure of the exact closed form to cite].
   - T1: exchanging truths with known k_io (6.6, 20, 40, 60 s^-1) at the fitted geometry, to map the estimator's bias curve.
   - T2: the library entry itself at k = 0, for reference.
3. Fit each simulated dataset with the same MADI library and the same likelihood as the real analysis (fixed sigma = 0.011 and thermal sigma).
4. Record posterior mean and interval for k_io, rho, V, chi2, and the observed-type statistic R(b) from I3.

**Smallest decisive test.** Run 200 noise draws per truth. The headline comparison is whether T0 reproduces the observed k_io (about 35-63 s^-1) and V (0.6-0.9 pL) with a comparable chi2.
- If T0 yields k_io above 30 s^-1 in most draws, the headline k_io does not discriminate exchange from restriction mismatch, and the exchange claim must be withdrawn or heavily qualified.
- If T0 yields k_io near 0-10 s^-1, the exchange estimate is real signal and the headline stands (conditional on the library).
- The T1 bias curve gives a calibrated map from the estimate to the truth, which is needed anyway for the single-Delta bias the audit noted.

**Pitfalls.** T0 is only one rival; the result shows that a non-exchanging rival can mimic the fit, not that exchange is absent. Choose T0 parameters from the rival's own fit, not from MADI's, to avoid circularity. Sticks and spheres in random orientation are not the same as the library's isotropic cells, so the mismatch is by construction; it is the point of the test.

**What each outcome changes.** This decides whether k_io appears in the paper as a finding, a bounded estimate, or only as a nuisance. It is the cheapest test of the central claim. Do first.

---

## I9. Scale-free (no characteristic length) test via apparent V across diffusion times (risky, keep alive)

**Claim.** If the tissue has no single characteristic size in the diffusion-time window, a single-size model returns an apparent V that changes with Delta. The earlier observation that fitted V scales roughly as (diffusion time)^(3/2) across human and rat datasets [project, inferred from the coincidence in BRIEF2] would be a signature of this, not of a cell size.

**Method.**
1. Fit single-Delta MADI separately at each Delta in CDMD (19, 49) and in WAND (four Delta, but two b each, so use with caution). Record V_app(Delta) and its posterior.
2. Simulate two truths at the same protocol:
   - A: single-size cells at V0 at every Delta (should return V_app ratio about 1 if the library is right).
   - B: a log-uniform or power-law radius distribution with the exponent chosen to match the observed kurtosis, with no exchange. Fit single-size MADI per Delta and record V_app ratios.
3. Compare the observed V_app ratio (49 vs 19) with the distributions from A and B.

**Scaling caveat.** A naive prediction is V_app ratio = (49/19)^(3/2), about 4.1. That is not exact: the scaling law includes delta/t, and delta/Delta differs between the two Deltas, so the prediction must come from simulation, not from the formula. Mark the naive value as a heuristic.

**Smallest decisive test.** Compare the observed log V_app ratio with the simulated distributions under A and B. Power is limited because per-Delta V is poorly identified (posterior SD 60-130% of the mean in single-Delta fits [project]), so the test may return "uninformative". Report the simulated power before running the real comparison.

**Predictions.** Under A, the ratio is close to 1 with the spread from the single-Delta ridge. Under B, the ratio is well above 1. The observed ratio decides. [unsure which way the data will fall.]

**Pitfalls.** Per-Delta fits are exactly the regime where the ridge in (V, k_io) dominates. Two Deltas is a small sample for a trend; WAND's four Deltas help but have only two b each. Do not present a V-trend as evidence for scale-free tissue without matching power.

**What each outcome changes.** If confirmed, the reported quantity changes from "cell size" to a size-distribution or fractal exponent, which is a large reframing. If the test is underpowered, it changes nothing except that the claim is off the table. Keep alive because the payoff is large and the test is cheap.

---

## I10. Amplitude and normalisation audit

**Claim.** The free amplitude a ~ 1.13 (greater than 1) is unexplained and should be treated as a measured quantity before any model comparison. It is not CSF partial volume, which would push a below 1 [project]. Candidate causes: normalisation to b = 0 (S0 mismatch or different reference acquisition), Rician or noise-floor bias, or a systematic b-dependent calibration.

**Method and checks.**
1. Fit a separately per shell (keeping the rest of the model fixed). If a is the same across shells, it is a global normalisation. If it varies with b, it is a signal-shape problem.
2. Rician bias: for magnitude data, E|S + n| is approximately sqrt(S^2 + 2 sigma^2) at low SNR, with relative bias about sigma^2/(2 S^2) at high SNR. Compute the expected bias at each b from the measured S and sigma. Note that this bias is positive at high b (low S), which matches the positive residual at b = 9850, but it cannot explain the positive residual at b = 1500 [project pattern]. So the bias accounts for part of the pattern only.
3. Compare a across regions with known differences (WM, CSF-rich regions) and across voxels. A global a across regions points to normalisation.
4. If a water or phantom reference exists in the scanner data, check its S0 [unsure whether available].

**Smallest decisive test.** Refit the nine-shell cortical data with a fixed to 1 and with a per-shell free, and with the Rician-corrected signal. Predicted: if the chi2 drop from a survives Rician correction and is shell-independent, it is a normalisation issue with a clear source; if it is shell-dependent and survives correction, it is a signal-shape misfit, which feeds I2 and I8.

**Pitfalls.** A free amplitude absorbs mean misfit and hides structure, so do not keep it free in the final fit without a prior. Use a prior N(1, 0.05) or a measured normalisation.

**What each outcome changes.** This is a prerequisite for the chi2 numbers quoted in the abstract, and for interpreting I2 and I8. Very cheap; do alongside I2.

---

## Summary of what to do first

1. I8 (negative controls) and I2 (replicate-residual decomposition), in parallel. Both use existing outputs and library lookups. Their results decide whether the exchange headline survives and whether the rejection is model or noise.
2. I10 (amplitude audit) in the same pass, since it feeds I2 and I8.
3. I7 (identified sets and dimensionless groups) for the reporting rule, after I2 and I8 give the width scale.
4. I3 (LODO) on WAND and CDMD, then I1 (discrepancy-aware coverage) using I2's tau.
5. I4 (discrimination design) before committing the rat FSE protocol.

Risky idea to keep alive: I9 (scale-free reinterpretation). It would change what the parameters mean, and it is cheap to test once power is computed.

Known gaps: no literature search was done (per assignment); the closed forms for sticks and restricted spheres to cite, and the exact WAND and Connectome 2.0 parameters, are [unsure] and need checking against sources before use.
