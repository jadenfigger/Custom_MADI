# G4: Hostile expert review of the ISMRM 2027 abstract and a future full paper

Scope: thought exercise only. No web search. Numbers are from BRIEF.md and BRIEF2_state_of_evidence.md. Items tagged [unsure] are factual claims I could not check here. Items tagged [project] are the project's own results. Items tagged [lit] are published claims, cited from the briefs and not verified in this session.

---

## 0. The three structural problems that every expert will find first

These are not one expert's objection. They are the weakest points of the whole argument, and the abstract currently leans on them.

1. **rho is not an independent observable.** The library signal depends only on v_i, b*D0, D0*t/V^(2/3), k_io*t and delta/t [project]. Cell number density enters only through v_i = 1e-6 * rho * V. So rho = v_i/(1e-6 V). The brief says the two-Delta gain lies entirely along ln(rho/V) and that v_i does not improve [project]. Therefore the rho narrowing is V narrowing, with rho inheriting the prior on v_i (0.40-0.99). Calling the output a "cell density map" is not supported by the data. Only V (and a size-like combination) is informed.
2. **V is a diffusion-time matching variable.** The signal depends on D0*t/V^(2/3). The striking coincidence in BRIEF2 (V scaling as t^(3/2) between human and rat) is exactly what a dimensionless-group match predicts. With D0 = 3 um^2/ms, the diffusion length at t = 19 ms is about 7.5 um, which is close to the fitted cell scale. The fitted "size" is therefore the length scale on which the data change slope, not a measured cell size [project inference].
3. **k_io is largely a restriction offset.** At k_io = 0 the library predicts S(Delta49)/S(Delta19) = 2.0 at b = 4250, and the data show 0.90. About 80% of the fitted k_io is needed to cancel the model's own restriction [project]. The abstract's "exchange" language is therefore not supported by the model comparison on its own.

If the paper is built on these three points, it fails under expert review regardless of how careful the identifiability analysis is.

---

## 1. Expert A: grey-matter exchange modeller (NEXI/SMEX community, Karger)

Belief: time dependence in grey matter is exchange between neurites and extracellular space, plus soma restriction and structural disorder. Sticks plus Karger exchange is the right base model.

### A1. The model is missing neurites, so k_io absorbs stick and restriction physics
- (i) **Correct.** The library is isotropic cells only, no sticks [project]. The restriction offset explains about 80% of k_io [project]. NEXI on the same voxels gives t_ex ~67 ms, neurite efflux ~10 s^-1, while MADI k_io is 3-8x larger but rank-correlated (Spearman 0.87) [project]. Sphere plus exchange gives ~39 s^-1 in cortex [project]. This is the strongest objection in the whole review.
- (ii) **Cheapest test.** Fit the nine-shell CDMD cortex data (delta 8, Delta 19/49, b 1500-9850) with a stick + sphere + Karger model, at thermal noise, with the same parameter bounds. Compare chi2 with the MADI library (currently 18-37 on 9 shells [project]). Then simulate a stick + Karger tissue with known t_ex, fit MADI two-Delta to it, and report whether k_io recovers 1/t_ex or the restriction offset. This is a few days of work on existing code plus a new simulator.
- (iii) **Phrasing.** State in the main text that k_io is a model-conditional effective rate, not a measured exchange rate. Put the NEXI and sphere-exchange comparison in the results, not the supplement. Remove "exchange" from the title and from the claim that two Delta narrow "exchange posteriors" unless the simulation in (ii) shows recovery.

### A2. The two-Delta gain is restriction physics, not exchange physics
- (i) **Mostly correct.** The gain is along ln(rho/V), the size axis, and not along a packing or exchange axis [project]. A Delta-dependence in a non-exchanging restricted compartment is what the library is sensitive to. The abstract's framing ("narrows exchange") implies a different physical origin than the data show.
- (ii) **Cheapest test.** Simulate a restricted-only tissue (k_io = 0, sphere of known V, no sticks) with the CDMD protocol and noise. Run the two-Delta library fit. If the posterior recovers V and k_io = 0 with the same precision as the real-data result, the "exchange" label is not needed. If it returns k_io ~ 50 s^-1 on zero-exchange data, the claim is refuted and the paper must say so.
- (iii) **Phrasing.** Report the result as "two diffusion times constrain an effective size-count combination". Do not say "exchange" until (ii) is run.

### A3. Soma restriction and structural disorder are absent
- (i) **Correct, and important.** The library uses a single contracted Poisson-Voronoi size distribution with one D0. Real grey matter has a soma/neurite split and a broad size distribution. The fitted V ~ t^(3/2) scaling across human and rat [project, BRIEF2] is what disorder would produce. This is [unsure] as an interpretation, but the observation itself is project data.
- (ii) **Cheapest test.** Within one dataset, fit Delta 19 only and Delta 49 only (same subjects, same b-values). If V depends systematically on which Delta is used, the single-size model is failing. This needs no new simulation. A second test: simulate a log-normal size distribution (sigma of ln V ~ 0.3-0.5) and see whether the single-size fit returns a V that depends on t.
- (iii) **Phrasing.** Describe V as an effective size under a single-size assumption and show the Delta-dependence explicitly. Do not call it a cell volume in the abstract.

### A4. The model is rejected at thermal noise, so the posteriors are conditional on a wrong model
- (i) **Correct.** chi2 18-37 on 9 shells [project]. Residuals are structured in b: positive at Delta19 b1500, negative mid-b, positive at Delta49 b9850 [project]. A free amplitude a = 1.13 cuts cortical chi2 from 23.6 to 13.8 [project]. A neurite expert will read a > 1 as a sign of a missing compartment or a normalisation problem, not partial volume (the brief already says it is not CSF partial volume).
- (ii) **Cheapest test.** Fit a stick + sphere + Karger model and the library with the same free amplitude, and report chi2 for both at thermal noise. Use posterior predictive checks on the residual pattern.
- (iii) **Phrasing.** Put the chi2 rejection in the main results. Do not present posterior SDs as if the model were adequate. Say which of the posteriors survive a better model.

### A5. The TE and T2 are ignored
- (i) **Plausibly correct [unsure].** TE = 77 ms with no T2 in the library [project]. Compartment-specific T2 would bias amplitudes, and T2-exchange effects would look like Delta-independent or TE-dependent amplitude shifts. The amplitude a = 1.13 could be partly T2 or b0 normalisation. I cannot tell which from the briefs.
- (ii) **Cheapest test.** Fit a T2 difference (intra vs extra) as a free amplitude term per compartment, or check the b0 normalisation per Delta. Use the existing TE 77 ms data.
- (iii) **Phrasing.** State explicitly that T2 is not modelled and that amplitude is a free nuisance parameter with its value reported.

### A6. The k_io values are outside the published range
- (i) **Correct as a comparison [project vs lit].** Fitted GM k_io ~35-63 s^-1 corresponds to a lifetime of roughly 16-29 ms. Published human GM exchange times are ~40-100+ ms at long diffusion times, and ~3-10 ms in rodent short-diffusion-time work [lit, to be verified]. An exchange expert will say MADI k_io is in the wrong regime for human grey matter.
- (ii) **Cheapest test.** Compile the published t_ex values with their diffusion protocols and convert to k_io = 1/t_ex. Show where the MADI value sits under each protocol. No new fits needed.
- (iii) **Phrasing.** Do not claim agreement or disagreement with any literature exchange value until this table exists.

---

## 2. Expert B: originator of the simulation-library method (k_io = active water cycling; single-Delta gives density and volume maps)

Belief: k_io reports Na+/K+-ATPase-driven active water cycling. Single-diffusion-time fits give meaningful cell density and volume maps.

### B1. Single-Delta posteriors are prior-dominated, so the maps are not meaningful
- (i) **Correct.** Single-Delta SD/mean for rho is 69-101% and for V is 57-130% even with all shells [project]. Test-retest wCV is lowest where posteriors are most prior-like [project]. That is the paper's central observation. B may argue that the posterior mean still ranks regions correctly, and that is a fair point to test.
- (ii) **Cheapest test.** (a) Simulate a truth map with known rho and V over the CDMD protocol at real noise and compute the rank correlation between truth and single-Delta posterior mean, and between truth and two-Delta posterior mean. (b) Compare prior-only posterior mean rank with the data posterior mean rank. If the prior alone reproduces the single-Delta ranks, the map is uninformative.
- (iii) **Phrasing.** Present the prior-only comparison as the first result. Frame single-Delta maps as "prior-dominated for rho and V", not as "uninformative about cell density" in general.

### B2. Active water cycling is not tested, and the library has no active flux
- (i) **Correct that the project does not test it.** The library has passive, uniformly permeable membranes, one k_io, and no ion or pump term [project]. Nothing in the data distinguishes active from passive exchange. The brief notes that Springer's group argues active and Williamson, Basser et al. (bioRxiv 2024.12.12.628254) argue passive [lit, preprint]. The project cannot settle this.
- (ii) **Cheapest test.** There is no cheap test of the mechanism. The honest test is a pharmacological or metabolic perturbation (for example a Na+/K+-ATPase inhibitor) in a preclinical model with the two-Delta protocol. That needs ethics approval and a validated scan, and it is not available now [unsure on approval timelines].
- (iii) **Phrasing.** Remove any statement that k_io reports active transport from the abstract. Say that k_io is an effective passive-model rate, and that the active/passive question is open and not addressed here.

### B3. The disagreement with MADI II (k_io 6.6 vs 35-63 s^-1; V 6 vs 0.6-0.9 pL) is dismissed too quickly
- (i) **Partly correct.** The project rejects Springer's cortical point decisively (delta chi2 ~390), and the cause is unresolved [project]. B will say the mismatch is a protocol, noise, or fitting problem in the project's pipeline, not a finding about tissue. The project cannot currently rule this out.
- (ii) **Cheapest test.** Simulate MADI II's original protocol (single Delta, their b-values and noise) with the project's library at Springer's reported parameters. Refit and check whether the project's fitter returns 6.6 s^-1 and 6 pL. If it does not, the fitter is biased relative to the original method. This is a direct test with existing code.
- (iii) **Phrasing.** State both values, say the disagreement is unexplained, and list the three candidate causes (protocol, noise model, fitter). Do not claim the project's numbers are more correct.

### B4. The noise model is wrong, so the fit is wrong
- (i) **Correct.** sigma_m = 0.011 is 2.2x the measured thermal noise, which means it absorbs model misfit [project]. B will say a fixed sigma is standard in the original method and that the project changed the likelihood without validating it. Both points are fair.
- (ii) **Cheapest test.** Measure thermal noise from the CDMD b0 or background data, refit with that sigma, and show the parameter shifts. Also refit with sigma in {0.005, 0.011, 0.02} to show sensitivity.
- (iii) **Phrasing.** Report sigma as a measured quantity and the misfit as a separate issue. Show that conclusions hold across the sigma range, or say which do not.

### B5. D0 is fixed at 3 um^2/ms, both inside and outside cells
- (i) **Correct as a restriction.** Extracellular diffusivity in grey matter is usually lower than free water, and B's model would have a separate extracellular D. The library uses one D0 [project]. This matters because V and k_io trade off against D0 through the scaling law.
- (ii) **Cheapest test.** Use the scaling law (signal depends on b*D0 and D0*t/V^(2/3)) to reinterpret the existing library at D0 in {2, 3, 4} um^2/ms, without new simulation. Report how V and k_io move. This is partly reparametrisation, so it should be checked against one direct simulation at a second D0.
- (iii) **Phrasing.** State D0 as a fixed prior with its sensitivity. Do not present V or k_io as absolute values without it.

### B6. Repeatability is treated as a warning sign rather than as evidence of method quality
- (i) **Partly wrong.** The paper's claim "repeatable is not identifiable" is a good claim, but B will say test-retest on 7 rescanned subjects is a weak sample. The wCV CIs are wide and the sample is small [project].
- (ii) **Cheapest test.** Bootstrap the wCV over subjects and report the CI. Compare with the prior-only wCV (posterior prior-driven repeatability).
- (iii) **Phrasing.** Report the small-sample CI and the prior-only reference explicitly.

---

## 3. Expert C: statistician and journal referee (identifiability, calibration, overclaiming)

Concern: identifiability, calibration, and overclaiming. Prior-dependence and forking paths.

### C1. "Narrows posteriors" is prior-dependent, and the prior is not stated
- (i) **Correct.** The posterior width depends on the prior over the grid. The briefs do not state the prior, and the rho narrowing is inherited from a uniform-looking v_i prior [project, inference]. A referee will ask for prior sensitivity. The profile-likelihood identified sets (rho 1.2-2.0 decades for one Delta, 0.26-0.59 for three shells over two Delta, 0.12-0.23 for nine shells [project]) are the prior-free result and should be the headline.
- (ii) **Cheapest test.** Report posterior widths under three priors (uniform on the grid, log-uniform, and a data-independent prior that matches the library density). Report the profile-likelihood identified sets alongside. No new simulation needed.
- (iii) **Phrasing.** Lead with identified sets. Give posterior SDs as secondary, with the prior stated.

### C2. Identifiability is asserted but not measured
- (i) **Correct.** The single-Delta multi-b decay carries 2-3 independent numbers and nine shells over two Delta carry ~4 [project]. The model has more free quantities than that: rho, V, k_io, amplitude, and sigma. So at least some directions are not identified by any protocol. The ridge structure in (V, k_io) [project] is a direct sign of this. Calling the parameters "identifiable" is not supported.
- (ii) **Cheapest test.** Compute the Jacobian of the signal with respect to the identified parameters at the fitted point, take its SVD, and report the effective rank and the singular value spectrum for one and two Delta. The Fisher/CRLB machinery already exists in this project (paused, but the code is there). This is the cheapest decisive analysis for C.
- (iii) **Phrasing.** Replace "identifiable" with "effective rank of the protocol Jacobian is N" and state which directions remain unconstrained.

### C3. Misspecified likelihood makes the uncertainties meaningless
- (i) **Correct.** The model is rejected at thermal noise [project]. Posteriors conditional on a rejected model do not have their nominal coverage. Using sigma = 0.011 to absorb misfit makes the likelihood a tuning choice, not a noise model.
- (ii) **Cheapest test.** Refit with measured sigma and a model-error term, and show whether the two-Delta gain survives. If it does, the claim is stronger. If not, that is the result.
- (iii) **Phrasing.** Present the model rejection in the main text. State that all posterior widths are conditional on the library model and a fixed sigma.

### C4. No calibration: the paper never tests coverage
- (i) **Correct, and this is the biggest gap.** There is no simulation-based calibration, no coverage test of posterior intervals, and no test of bias (B3 in section 2 mentions estimator bias on the k_io ridge [project]). The brief says single-Delta k_io is biased upward by estimator bias on a degenerate ridge [project]. A referee will want coverage.
- (ii) **Cheapest test.** Simulation-based calibration: draw truth from the library prior, simulate CDMD-like data with real noise and a realistic sampling of b, fit, and compute the coverage of 50%, 90% intervals for rho, V, k_io, v_i. Do this for one Delta and two Delta. This takes a few hours of compute on existing code and is the single most valuable calibration result.
- (iii) **Phrasing.** Report coverage in the main results. If coverage fails for k_io at one Delta, say so.

### C5. Forking paths and post-hoc analyses
- (i) **Correct.** The analysis has been changed several times: the 2x rho/V refit, the stick model, the amplitude a, the ln(rho/V) split, the striking coincidence hypothesis, and the "post-submission audit" [project]. The abstract's numbers come from the _rhoV2x outputs [project, memory], and the audit of 2 Nov came after submission. [unsure] whether the abstract's numbers match the current refit. A referee who sees this sequence will ask which analysis was pre-specified.
- (ii) **Cheapest test.** Write down the frozen analysis (library version, sigma, prior, b-set, subject set) and state which results were pre-specified and which were found after the audit. Report all analysis variants in a supplementary table, including the rejected ones.
- (iii) **Phrasing.** Describe the audit as a post-submission audit in the full paper, with the changes it made. Do not present the post-audit results as if they were the original claim.

### C6. Small n and the subset problem
- (i) **Correct.** 14 subjects with real-valued data, 7 rescanned [brief]. The wCV and the "repeatable" claim rest on 7. The k_io and V claims are one public dataset.
- (ii) **Cheapest test.** Bootstrap over subjects for all headline numbers. Report a second public dataset if one fits the protocol (WAND or Connectome 2.0 are listed in BRIEF2 with different Delta and b-sets [lit/unverified]). A cross-dataset check would be strong.
- (iii) **Phrasing.** Limit claims to "in this dataset" and report subject-level CIs.

---

## 4. Inversion: what would change each expert's mind, and can the project deliver it?

### A (NEXI/SMEX)
- **Belief to change:** that grey-matter Delta-dependence is neurite-soma exchange, so the non-exchanging library is the wrong model.
- **Result that would move them:** a stick + sphere + Karger model and a MADI-type library both fit the nine shells at thermal noise, and the MADI two-Delta k_io tracks the Karger t_ex in simulation with known truth. Or a restricted-only simulation (A2 test) returns k_io ~0 and V unchanged, which would show the exchange label is not needed by the data.
- **Can the project deliver it?** Partly. The NEXI comparison exists [project], but the simulation of stick + Karger truth and the fit of the library to it do not exist yet. The library has no sticks, so the truth-recovery test needs a new simulator. This is feasible with existing machinery in a few weeks [unsure on effort]. The stick-model chi2 comparison at thermal noise is achievable within days.

### B (simulation-library originator)
- **Belief to change:** that single-Delta fits give meaningful density and volume maps, and that k_io is an active-cycling rate.
- **Result that would move them:** (a) calibration coverage showing single-Delta rho and V intervals are nominal on simulated truth with real noise; or (b) refitting Springer's original protocol and reproducing 6.6 s^-1 and 6 pL on the project's fitter, which would show the disagreement is in the data-tissue link and not the fitter. For k_io being active, the only convincing result is a perturbation experiment (Na+/K+-ATPase inhibition). That is not in reach now.
- **Can the project deliver it?** For (a): yes, cheap (C4 above). For (b): yes, cheap (B3 above). For active cycling: no. Not with human data, and the preclinical rat program is not set up for it [unsure on ethics and feasibility].

### C (statistician/referee)
- **Belief to change:** that the paper overclaims identifiability and uses an invalid likelihood, so its headline numbers are not trustworthy.
- **Result that would move them:** a calibrated coverage study (C4) showing nominal coverage for the two-Delta gain, plus an effective-rank analysis (C2) showing which directions are identified, plus a noise-consistent refit (C3) in which the two-Delta gain survives.
- **Can the project deliver it?** Yes. All three analyses are cheap, use existing code, and do not need new data. This is the most positionable of the three experts. The Fisher/CRLB code is already in the repository.

---

## 5. The five most valuable next steps (from this adversarial perspective)

1. **Simulation-based calibration and effective-rank analysis on CDMD-like data** (C2 and C4). Fit coverage for rho, V, k_io, and v_i at one and two Delta, with real noise, and report the Jacobian effective rank. This is decisive for referee and for B's single-Delta claim, and it is cheap. Do this first.
2. **Stick + sphere + Karger comparison at thermal noise, on the same nine shells, with the amplitude and T2 options** (A1, A4, A5). Report chi2 for each model. This is decisive for the exchange expert and tests the 80% restriction-offset claim directly.
3. **Truth-recovery test under misspecification** (A1 and A2). Simulate (a) stick + Karger with known t_ex, and (b) restricted-only with k_io = 0. Fit MADI two-Delta to each and report what k_io and V return. This tests whether "exchange" is recoverable at all.
4. **Measured noise, sigma sensitivity, and D0 sensitivity** (B4, B5, C3). Measure thermal noise from the data, refit at several sigma and several D0 (using the scaling law), and show which conclusions survive. This removes the largest free choice in the current pipeline.
5. **Frozen analysis plus the Springer-protocol refit** (C5 and B3). Freeze the pipeline, write down what was pre-specified, and refit Springer's single-Delta protocol to check whether the project's fitter reproduces 6.6 s^-1 and 6 pL. This settles whether the disagreement with MADI II is in the fitter or in the data.

Rat FSE-DWI: do not use the rat two-Delta result as evidence until the b >= 4000 artefact is removed and a per-echo phase correction is validated [project]. The rat strand is valuable, but it is the least ready.

---

## 6. Claims that should be dropped or heavily softened

- **"Narrows exchange posteriors"** (and any exchange language in the title or abstract). The data show a size-count gain. Drop "exchange" unless A1 or A2 tests support it.
- **"k_io reports Na+/K+-ATPase active water cycling"**. Not tested. Drop entirely.
- **"Cell density map" and "cell volume map"** from single-Delta fits. The posteriors are prior-dominated (69-101% and 57-130% SD) [project]. Replace with "effective parameters under a single-size model".
- **rho as an independent quantity.** rho = v_i/(1e-6 V), and v_i does not improve [project]. Report V and v_i; drop rho as a separate headline, or state that its narrowing is inherited from V.
- **"Identifiable"** for any parameter set, unless the effective-rank analysis supports it.
- **Rat in-vivo k_io and V values** (k_io ~57-75 s^-1, V ~0.4-0.7 pL) until the FSE-DWI artefact is fixed and validated [project].
- **"Scale-free / disordered neuropil" explanation** of the t^(3/2) scaling. It is a hypothesis. It can appear as one, not as a result.
- **"Repeatable is not identifiable"** as a general principle. It is a result on 7 subjects with a prior-dominated posterior. State it as that.
- **Any claim that the MADI II cortical values are wrong.** The disagreement is unexplained [project]. Say so.

---

## 7. Premises of the abstract that are wrong or unsupported

1. **That the library models grey-matter exchange.** The library has no sticks, no exchange-specific structure beyond a single uniform efflux, and no T2 [project]. The model is rejected at thermal noise [project]. The premise is unsupported.
2. **That k_io is a measure of exchange.** About 80% of fitted k_io offsets modelled restriction [project]. The premise is wrong as stated.
3. **That the two-Delta gain is an information gain about cell density.** The gain is in V (through the size-count split), and rho inherits it through v_i [project]. Partly wrong.
4. **That the posterior widths describe uncertainty.** They are conditional on a rejected model, a fixed sigma that absorbs misfit, and an unstated prior. No coverage test exists [project]. Unsupported.
5. **That the human grey-matter values are cell properties.** rho ~1.1e6 cells/uL is roughly 10x the cytometry order of magnitude (~1e5 cells per mm^3) [lit, order of magnitude], and V ~0.76 pL is several-fold below the soma volumes of several pL [lit]. The fitted values are effective parameters, not cell properties. Wrong as a premise.
6. **That the packing fraction is reasonable.** v_i ~0.9, against an extracellular space of ~20% [lit], would imply a packing near the 0.99 bound and a cell-free space that the tissue does not have. The fit is pushed toward the high-packing end, and this is not discussed [project inference; [unsure] on the ECS figure].
7. **That single-Delta MADI is a valid method for grey matter.** The brief shows its posteriors are prior-dominated for rho and V and its k_io is biased on a ridge [project]. The premise of the original method is contested by the project's own data.
8. **That the abstract's numbers reflect the current analysis.** The numbers are from the pre-audit submission, and the refit and audit came later [project; [unsure] whether the submitted numbers match the _rhoV2x outputs].
9. **That the project's gain generalises beyond one public dataset.** One dataset, 14 subjects, 7 rescanned [project]. The premise is a single-dataset result.

---

## 8. Bluntest one-line verdict

The two-Delta gain is real as a prior-free identified-set shrinkage along a size-count direction. Everything the abstract currently says about exchange, cell density and cell volume goes beyond that, and an expert in any of the three camps can take it apart with a cheap analysis that the project has not yet run.
