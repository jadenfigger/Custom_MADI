# G5: Adjacent-fields lens on the MADI inference problem

Scope: no web search. Literature points are from memory and are tagged [recall] (standard textbook or well-known result) or [unsure] (specific number, citation or attribution I could not check). Project facts are tagged [project] and come from BRIEF.md / BRIEF2_state_of_evidence.md.

Problem restated: recover exchange rate k_io, cell density rho and cell volume V (with v_i = 1e-6 rho V) from a decay in b and diffusion time, using a library of Monte Carlo signals whose model is known to be imperfect. Current symptoms [project]: model rejected at thermal noise (chi2 18-37 on 9 shells); a free amplitude a ~1.13 cuts cortex chi2 23.6 -> 13.8; restriction makes S(Delta49)/S(Delta19) = 2.0 at k=0 while the data show 0.90, so ~80% of fitted k_io offsets modelled restriction; single-Delta ridges in (V, k_io); fitted v_i ~0.9 versus ECS ~20% in cortex [unsure on the ECS value, recall ~0.2].

---

## 1. Petrophysics / porous-media NMR

Analogy: rock NMR and diffusion (Mitra, Sen, Schwartz and co-workers, early 1990s [recall]) faces the same inverse problem: infer pore size and surface-to-volume ratio from D(t) across diffusion times, with a model that is only approximately right. They use model-light asymptotes. At short time, for impermeable surfaces, D(t)/D0 = 1 - (4/(9 sqrt(pi))) (S/V) sqrt(D0 t) [recall, coefficient to be verified]. The long-time tail is set by tortuosity and gives a 1/t correction. Interpolation between the two is done with a rational (Pade-type) form.

Transferable idea: use the short-time asymptote as an analytic anchor that does not depend on the library. Permeability enters at the next order (a linear-in-t term) [unsure on the exact coefficient]. So the sqrt(t) coefficient gives S/V of the cells, and the linear-t coefficient gives exchange. The two are separable in principle, which the library-based fit does not exploit.

Smallest test: from the library, compute apparent D(Delta) at Delta = 1-5 ms (outside the current CDMD range, which starts at 19 ms, so this is a library-internal check). Fit D(t) = D0 [1 + a sqrt(t) + c t] with the library's own signal. Check (i) whether a matches the Voronoi S/V implied by the library's V and (ii) whether c tracks k_io. This tests whether the library's exchange is visible at all in the linear term.

Expected outcomes: if c is near zero for k_io = 50 s^-1, the library's exchange is not identifiable from short-time data and the Delta 19/49 data must do all the work. If c is large and tracks k_io, the expansion is a usable, model-light exchange estimator that could be tested against the rat FSE-DWI data at Delta 15.

Why it might fail: finite pulse width (delta 5-8 ms) is not much smaller than Delta 15-19 ms, so the delta-to-zero asymptote does not apply to the data. Also Poisson-Voronoi cells are not spheres, so S/V-to-V conversion needs calibration on the library itself, not on the sphere formula.

Related idea from the same field: a log-normal or two-size mixture of V is standard in rock NMR for restricted diffusion. Applied here, it is the cheapest route to a non-exchanging alternative (see Top idea 1).

---

## 2. Polymer / colloid and membrane biophysics

Analogy: red-cell and vesicle studies measure water exchange (permeability) against independent cell count and mean cell volume. Hematology counters (Coulter-principle impedance) give count and MCV independently of NMR, and hematocrit = count x MCV is a conservation identity [recall]. Membrane studies use osmotic shocks to change V with known direction, and aquaporin inhibitors (for example PCMBS on red-cell AQP1, [recall, unsure on the citation]) to switch exchange off with a known target.

Transferable idea: treat v_i = rho x V as a conserved, independently measurable quantity (an intracellular fraction, hematocrit-like). Every fit should be checked against an independent v_i. The project's fits sit at v_i ~0.9 [project], which implies extracellular fraction ~10%, while cortical ECS is usually quoted near 20% [unsure]. A fit that violates an independent conservation law is a diagnostic, not a parameter estimate.

Smallest test: refit the nine-shell cortex data with v_i constrained to [0.75, 0.85] (Top idea 3), and report how k_io and V move.

Expected outcomes: if k_io falls substantially with the constraint, the high k_io was partly a v_i-compensation. If nothing moves, the v_i constraint is not the source of the bias.

Ground-truth phantom (higher effort, see wild/next steps): red-cell suspension at known hematocrit with Coulter MCV, osmotic series for V, and PCMBS for exchange. Expected: MADI V tracks MCV; exchange falls with PCMBS.

Why it might fail: red cells are biconcave, not Poisson-Voronoi; intracellular hemoglobin changes the intracellular diffusivity, which breaks the single D0 = 3 um^2/ms assumption [recall]; hematocrit of about 40% violates the dilute limit the library may assume (the library uses a packing-fraction constraint, so this needs checking).

---

## 3. Small-angle scattering (SAXS/SANS) and dynamic light scattering

Analogy: scattering separates form factor (intra-particle shape) from structure factor (inter-particle packing). Porod's invariant Q = integral of q^2 I(q) dq is model-free and gives volume fraction times contrast squared. Guinier analysis gives radius of gyration from low-q curvature without a shape model. DLS cumulant analysis gives mean and width of the size distribution as the first two cumulants, with no model for the distribution. Contrast variation isolates one component by matching scattering length density.

Transferable idea: a cumulant audit of the b-decay. At each Delta, extract the model-free apparent diffusivity D_app(Delta) and kurtosis K_app(Delta) from the signal, then compare the library's predicted D_app and K_app for each (k_io, rho, V) to the data. This converts the global chi2 rejection into which summary is wrong. Restriction-driven and exchange-driven features have different signatures in the cumulants: restriction changes D_app with Delta, exchange changes K_app and its Delta-dependence. The fact that kurtosis peaks near 14-18 ms [project] is already a cumulant-level signal.

Smallest test: for CDMD cortex, compute D_app and K_app per Delta with a bootstrap, and compare the library's predictions for the best fit. Report residuals in these two numbers.

Expected outcomes: if the residual is concentrated in D_app(Delta), restriction geometry is wrong (points to the simulator's V distribution or geometry). If it is in K_app at Delta 49, exchange or intra-compartment heterogeneity is wrong.

Why it might fail: cumulants at finite b are not independent, and the kurtosis is sensitive to the highest-b shells where the thermal noise and the known Delta 49 b9850 residual pattern dominate [project]. Summaries also hide the joint structure the likelihood uses.

---

## 4. MR fingerprinting and quantitative MRI

Analogy: MRF builds a dictionary of simulated signals, compresses it with SVD into a low-rank subspace, measures dictionary coherence (how similar entries are, which bounds identifiability), optimises the sequence to decorrelate entries, and handles model error with dictionary augmentation or learned mappings [recall]. This is the closest field to the present problem.

Transferable idea, three parts:
(a) Effective rank. SVD of the library signal matrix (entries x protocol measurements), with noise weighting at sigma_thermal. The number of singular values above noise gives the count of independent numbers the protocol carries. This replaces the hand-count "2-3 numbers for one Delta, ~4 for two" [project] with a measured value.
(b) Coherence as identifiability. For each protocol, count library pairs whose signals differ by less than the thermal noise. This is a discrete analogue of the prior-free identified sets, and it does not need a local Jacobian.
(c) Model-error term. MRF models error as a structured residual. The free amplitude a ~1.13 [project] is a crude version. Replace it with a smooth bias delta(b, Delta) (for example a low-order polynomial in b for each Delta) jointly fitted, and report how the k_io and V posteriors widen.

Smallest test: (a) and (b) are cheap, computed on the existing library. (c) is a fit with extra nuisance parameters.

Expected outcomes: (a) likely gives about 3-5 significant singular values for two Deltas, consistent with "~4" but measured. (b) should show that single-Delta coherence is high along the V-k_io ridge. (c) should widen k_io if the bias term can absorb exchange.

Why it might fail: SVD rank depends on normalisation and on the library's sampling density (unevenly sampled k_io, 0-130 s^-1, will distort the rank). Coherence assumes the truth is inside the library, which the rejection says it is not [project]. A flexible bias term can absorb the exchange signal, so the widening in (c) may be an identifiability trade-off rather than a correction.

---

## 5. Pharmacokinetics / compartmental modelling and systems biology

Analogy: structural identifiability (is the map from parameters to output injective, even with perfect data?) versus practical identifiability (are the data good enough?). Profile likelihood gives the practical identified set for each parameter. Reparameterisation to identifiable combinations (for example, only the product ka x V is identified) is standard, and optimal sampling design targets the quantity of interest rather than all parameters [recall].

Transferable idea, three parts:
(a) Reparameterise to the dimensionless groups implied by the exact scaling law [project]: signal depends on v_i, b D0, D0 t / V^(2/3), k_io t and delta/t. Report posteriors in (k_io Delta, D0 Delta / V^(2/3), v_i). Inference: at a single Delta, V and k_io enter through a pair of combinations, so the ridge is a near-singularity of the map, not an accident of the prior. Treat as inference to verify with a Jacobian.
(b) Cross-Delta consistency. The two single-Delta ridges should intersect at one (V, k_io). The project already reports the intersection [project]; formalise it as a test: the intersection must lie inside both profile-likelihood sets at the same time. If it does not, the one-size model is rejected in the parameters, not only in chi2.
(c) Design for the quantity of interest. Optimise the Delta choice for the Fisher information on ln(rho/V) (the size-versus-count axis where the gain lies [project]) rather than D-optimality over all three parameters.

Smallest test: (a) Jacobian of the library signal at the fitted point with respect to log(k), log(V), log(rho), SVD for identifiable combinations. (b) profile likelihood for k_io over the joint two-Delta fit. (c) Fisher on the reduced parameter across a Delta grid of 5-80 ms.

Expected outcomes: (a) rank 2 at one Delta, rank 3 with two Deltas at high SNR, with the weak direction along the ridge. (b) intersection may lie outside the profile set. (c) the best added Delta for ln(rho/V) may differ from the D-optimal Delta.

Why it might fail: local Jacobians and Fisher are optimistic when the model is rejected [project]; profile sets depend on the thermal sigma, which is itself inflated (sigma 0.011 vs measured 0.0049 [project]).

---

## 6. Astronomy / cosmology and particle physics

Analogy: emulators replace expensive simulators; nuisance parameters are marginalised; blind analysis hides the answer until the pipeline is frozen; tension metrics (Bayesian evidence ratios, "suspiciousness" between joint and separate fits [recall, name unsure]) test whether two datasets are consistent with one model; simulation-based inference with misspecification uses discrepancy functions (Kennedy and O'Hagan type) or coverage tests on a second simulator [recall].

Transferable idea, three parts:
(a) Closed-world versus open-world coverage. Generate synthetic data from a second simulator (for example, polydisperse non-exchanging, or sticks plus spheres) and run the library fit on it. Measure the bias in k_io, rho and V. This tests whether the library's k_io is a restriction artefact. Top idea 1 is the cheapest version.
(b) Tension between diffusion times. Treat the Delta 19 and Delta 49 data as two experiments that must share (k_io, rho, V). The Bayesian evidence for joint versus separate fits is the tension statistic. A strong tension means the one-size model is wrong, which is what the chi2 suggests [project].
(c) Blinding the next abstract. Lock all pipeline choices (sigma, stick, amplitude, v_i bounds) on 7 subjects, then apply once to the other 7. The ISMRM 2027 claim was made after the researcher had seen results [project]; a lock removes the analyst-degree-of-freedom objection.

Smallest test: (a) is a library computation (see Top 1). (b) evidence ratio on the existing grid, possibly coarse with 18.8k entries. (c) a protocol change with no compute.

Expected outcomes: (a) if k_io is large on k=0 data, the exchange inference is dead for this model. (b) significant tension. (c) the Delta-narrowing claim may or may not survive on the held-out half.

Why it might fail: evidence depends on prior volume and on grid spacing, both arbitrary here; blinding with 7 subjects has low power; the CDMD data have been seen, so a blind is not truly blind.

---

## 7. Seismology / geophysical inversion

Analogy: non-uniqueness is handled by resolution matrices R = (G^T G + lambda I)^-1 G^T G and Backus-Gilbert averaging kernels. Each row of R says which linear combination of model parameters the data actually resolve, and its spread says how much it mixes other parameters [recall]. The model estimate is reported as the combination that is resolved, not as the individual parameter.

Transferable idea: compute the Backus-Gilbert resolution kernel for the linearised library model at the fitted point, in log-parameters. Report what is resolved: for example, whether the resolved combination for k_io includes a large ln V component. If the k_io kernel is dominated by ln V and restriction directions, the reported k_io is really a trade-off estimate.

Smallest test: Jacobian J of the library signal (log k, log V, log rho) at the fit, SVD, truncated-rank resolution R = V_r V_r^T for each truncation, look at the k_io row.

Expected outcomes: k_io's kernel mixes with V and with the restriction direction; the spread is large at one Delta and smaller with two. The truncation level is the key choice; the L-curve will show whether there is a clear corner.

Why it might fail: linearisation fails across the ridge; truncation is arbitrary; resolution describes the mean estimate, not the posterior; and the rejected model means the linearised kernel is around the wrong point [unsure how much this matters].

---

## 8. Cell biology measurements for ground truth

Analogy: real-time iontophoresis of TMA+ (Nicholson and co-workers, [recall]) gives extracellular volume fraction alpha (about 0.2 in brain [unsure]) and tortuosity lambda (about 1.6 [unsure]). Two-photon ECS imaging with fluorescent dextrans gives ECS size and tortuosity in vivo. FIB-SEM or EM volume reconstructions give cell count, volume distribution and membrane area per volume directly. Flow cytometry gives size distributions for dissociated cells, biased toward large cells [recall].

Transferable idea: EM or TMA+ measurements of alpha, cell-size distribution and S/V give v_i, polydispersity and S/V without MRI. These are a set of independent targets for the library, which the current fit does not use.

Smallest test (literature and compute, no experiment): (i) compare fitted v_i ~0.9 [project] to alpha ~0.2 [unsure]; (ii) compute the library's extracellular-only tortuosity at v_i = 0.8 and compare to lambda ~1.6 [unsure].

Expected outcomes: if the library's ECS tortuosity is far from 1.6, the Voronoi geometry (or single D0 for extracellular water) is wrong. If it matches but v_i = 0.9 is excluded, the constraint from alpha should be imposed. Note: the library uses one D0 inside and outside [project], so its long-time tortuosity is set by geometry alone, which is a sharp, checkable difference from TMA+ data.

Why it might fail: TMA+ tortuosity involves tracer binding and electrostatics; alpha depends on method and on fixation for EM (shrinkage of 10-20% is common [unsure]); EM tissue is ex vivo, whereas the MRI data are in vivo [unsure for CDMD].

---

## 9. Chemistry: isotope and tracer methods

Analogy: shutter-speed relaxometry uses an extracellular paramagnetic agent (Gd-based or Mn-based) that shortens T1 only outside cells; the biexponential T1 recovery then gives the water exchange rate constant k_io without any diffusion encoding, so it has no restriction confound [recall; the exact model and citation are unsure]. D2O or 17O labelling gives water exchange by tracer-level methods [recall; feasibility in vivo is unsure].

Transferable idea: a restriction-free calibration of k_io. Relaxometry and tracer exchange are the only methods in the list that do not share the restriction confound, so they are the right test of the claim that the diffusion k_io is inflated. Project notes already say relaxometric methods give hundreds of ms [project; from the state file, to be verified], i.e., k of a few s^-1, which is far below MADI k_io of 35-75 s^-1 [project].

Smallest test: in the rat at 9.4 T, inversion recovery with and without a low-dose extracellular agent, with the same protocol for both, fit the biexponential T1 and compare k_io to the FSE-DWI MADI values.

Expected outcomes: if relaxometric k_io is several times smaller than MADI, the diffusion exchange is confounded, as the restriction-only test predicts. If they agree, the diffusion k_io is validated.

Why it might fail: contrast agents change exchange; the shutter-speed model assumes the agent stays extracellular; the fast-exchange regime averages T1, so the observable may not be sensitive at the rates in question; and the in-house sequence is still being debugged [project]. Mn is toxic and changes intracellular T1 [unsure].

---

## 10. Climate / weather model evaluation

Analogy: multi-model ensembles give structural uncertainty across model families. Emergent constraints regress a target quantity on an observable across models, then use the observed value of the observable to constrain the target [recall]. "Model democracy" (equal weighting of models) is a known pitfall; models share biases, so agreement is not independence [recall].

Transferable idea: build a small ensemble of structurally different forward models (Voronoi library, spheres with exchange, sticks plus exchange, cylinders, and the SANDIX/NEXI families [project mentions NEXI and SANDIX]). For each, simulate the CDMD protocol over a random parameter set. Find an observable (for example S(Delta49)/S(Delta19) at a fixed b) that correlates across models with k_io. If the CDMD value of the observable falls in that relation, the emergent constraint suggests k_io. The spread across families is the structural uncertainty, and it should be reported as such.

Smallest test: 5-8 model families, 200 random draws each, one observable, one regression, leave-one-family-out prediction.

Expected outcomes: likely a weak relation. The main output may be that the structural spread exceeds the claimed effect, which is itself a useful result.

Why it might fail: the families share D0 = 3 um^2/ms and similar restriction assumptions, so their agreement may be a common bias; with few families the regression is unstable; and do not average k_io across families (model democracy), since NEXI and MADI disagree by 3-8x [project].

---

## Top ideas, ranked by value per effort

1. Non-exchanging polydisperse null-truth test (cheap, decisive for the exchange claim). Exact linear mixtures of k = 0 library signals (sum over V values weighted by water fraction; exact without exchange) give a non-exchanging, polydisperse "truth". Fit it with the single-size library at the CDMD protocol. If the fit returns k_io ~ 30-60 s^-1, the reported exchange is produced by polydispersity or restriction, not by exchange. If it returns k_io near 0, the exchange claim survives this null. Effort: hours, library only.

2. Scaling of fitted size with diffusion time. The fitted V follows roughly (diffusion time)^(3/2) between the human and rat datasets [project; hypothesis]. That is what a diffusion-length match (sqrt(D Delta) ~ V^(1/3)) would produce regardless of tissue. Test it on a tissue with at least three diffusion times on the same subjects (public WAND has four Delta values [project; unverified access]). If V_fit scales as Delta^(3/2), V is a property of the window, not the tissue. Effort: fits on existing data plus one public dataset.

3. Packing-fraction constraint from independent ECS/EM values. Refit with v_i in [0.75, 0.85] (ECS 15-25% [unsure]) and report k_io and V shifts. Effort: one refit. Value: tests whether the high k_io is partly a v_i trade-off.

Follow-up with high value but high effort: a restriction-free exchange calibration (shutter-speed relaxometry in the rat, or a red-cell phantom with Coulter MCV, osmotic series, and PCMBS).

## Wild idea worth keeping alive

Replace the single-cell-size model with a Bayesian model average over geometry classes (Voronoi, polydisperse spheres, fractal or scale-free media, lamellar or sticks), each with its own exchange, and ask which classes fit the data at thermal noise. If several classes with k_io = 0 fit as well as the exchanging one, the exchange claim is a model-choice artefact, and the right output is a posterior over geometry, not a k_io. The scale-free hypothesis in the state file [project] is the natural first class to add. Keep it alive as the principled answer to "the simulator is imperfect": make the geometry itself uncertain.
