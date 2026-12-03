# G1: Physics and theory lens, ten ideas for the next step

Scope: thinking only, no web search, nothing in the repository touched. Every number below is either (a) taken from BRIEF.md / BRIEF2_state_of_evidence.md (tagged [brief]), or (b) my hand arithmetic (tagged [calc]). No hand calculation has been checked against the library; where a library check is the decisive step, I say so. Literature claims I am not sure of are tagged [unsure].

## 0. Constants and arithmetic used throughout

- Units: 1 um^2/ms = 1e-3 mm^2/s, so D0 = 3 um^2/ms = 3e-3 mm^2/s (free-water-like). 1 pL = 1000 um^3.
- Effective diffusion time t = Delta - delta/3 [calc]:
  - Human (CDMD, delta 8): t19 = 16.33 ms, t49 = 46.33 ms; t49/t19 = 2.84.
  - Rat (delta 5): t15 = 13.33 ms, t40 = 38.33 ms; t40/t15 = 2.88.
- Cortex sphere radius: V = 0.76 pL = 760 um^3 gives R = 5.66 um [calc]. Rat V = 0.55 pL gives R = 5.1 um.
- Dimensionless restriction time tau = D0 t / V^(2/3) [calc]:
  - Human V^(2/3) = 83.2 um^2. tau19 = 49.0/83.2 = 0.59; tau49 = 139/83.2 = 1.67.
  - Rat V^(2/3) = 67.1 um^2. tau15 = 40/67.1 = 0.60; tau40 = 115/67.1 = 1.71.
  - These match the brief's "same dimensionless groups" [brief].
- Narrow-pulse sphere form factor: F(x) = 3(sin x - x cos x)/x^3, x = qR, with q = sqrt(b/t) [calc]. Closed (non-exchanging) spheres at long t approach the echo plateau F^2(q), not zero (Callaghan-type result [unsure on exact citation]). Because q falls as t rises at fixed b, the plateau rises with Delta. This is the mechanism behind the brief's "signal rises with Delta" (S49/S19 = 2.0 at b = 4250, k = 0).
- Caveat: delta = 8 ms is not short against R^2/D = 32/3 = 10.7 ms, so narrow-pulse numbers are order-of-magnitude only. The library is the arbiter. Finite delta shifts zero locations and reduces Delta ratios by tens of percent.
- First-eigenmode check [calc]: lambda1 = alpha^2 D / R^2 = 4.33 x 3/32 = 0.41 ms^-1, so lambda1 t19 = 6.6 and the intracellular signal has reached its plateau at Delta 19. Plateau is also reached at Delta 49.
- Exchange time and permeability [calc]: tau_ex = 1/k = 14.5 ms for k = 69 s^-1, which is close to Delta19 (exchange regime). Sphere membrane permeability P = k V/S = k R/3: P = 69 x 5.66/3 = 130 um/s for the fitted cortex; P = 6.6 x 11.3/3 = 25 um/s for Springer's cortex (R from V = 6 pL).
- v_i check [calc]: 1e-6 x rho x V = 1e-6 x 1.1e6 x 0.76 = 0.84, not the ~0.9 quoted in the brief. Minor, but check which numbers are being quoted.

## 1. Ideas

### Idea 1. Recover Springer's cortical point through the CDMD protocol before believing either point (inverse-crime-free recovery)

Claim: The pipeline may not be able to return the MADI-II cortical values (k 6.6 s^-1, rho 0.11e6, V 6 pL) even when they are the truth. If so, the rejection of that point (delta chi2 ~390 [brief]) is partly pipeline bias, and the fitted GM values (V 0.76 pL, k 69) are partly the pipeline's attractor.

Mechanism [calc]: The brief already reports a known upward bias of single-Delta k on a degenerate ridge, which proves the estimator is not neutral. For the MADI-II point, V = 6000 um^3 gives V^(2/3) = 330 um^2, so tau19 = 49.0/330 = 0.15 and tau49 = 139/330 = 0.42. The fit lands at tau = 0.59 / 1.67, which is a different region of the library. For a fitter that is drawn to tau ~ 0.6 regardless of truth, the MADI-II point would be rejected for reasons unrelated to the data.

Smallest discriminating test: Generate synthetic CDMD data (same nine shells, same delta/Delta) from a truth at (V = 6 pL, rho = 0.11e6, k = 6.6), with noise sigma = 0.005 and 0.011, 50 realisations each. Run the production fitter exactly as used on real data. Use an independent truth generator (a different MC seed/grid, or an analytic sphere-plus-exchange model if one is available [unsure]) so the test is not an inverse crime.

Predictions:
- Unbiased pipeline: fitted V within about 30% of 6 and k within about 3 s^-1 of 6.6. Springer's point is then genuinely in tension with the CDMD data.
- Attractor: fitted V 0.6-1.0 pL and k 35-65 s^-1 regardless of the 6 pL truth. Then the rejection of Springer's point and the GM values both come from the pipeline.
- Partial: V recovered but k inflated by 3-8x. Then the exchange values are biased and the V values are usable.

What would make it fail: The test itself has no failure mode of its own; it fails to be decisive only if the truth generator and the fitter share a hidden assumption. Check that the truth generator's signal at Delta19 b=1500 agrees with the library to MC error before running the fits.

What each outcome changes: Unbiased: keep the Springer-disagreement claim, move on to idea 4. Attractor: retract absolute GM V and k claims, report only identified combinations, and freeze Fisher/CRLB work (see section 3). Partial: report V, flag k as biased.

### Idea 2. Free D0 by exact scaling: the fixed D0 = 3 um^2/ms converts the data's restriction time into a cell size (premise challenge)

Claim: The library's scaling law makes V a deterministic function of the assumed D0. The fixed D0 = 3 um^2/ms is therefore a prior on cell size, and at the data's restriction time no physically allowed D0 gives a soma-sized V.

Mechanism [calc]: The signal depends only on v, bD0, D0 t/V^(2/3), kt, and delta/t. Holding the data fixed while changing D0 to D0' requires:
- V' = V (D0'/3)^(3/2)
- rho' = rho (3/D0')^(3/2)
- k' = k (k t is invariant, so k_io does not depend on D0)
- The library b-argument becomes b_lib = b D0'/3.

Numbers:
- D0' = 1 um^2/ms gives V = 0.15 pL (R = 3.3 um) and rho = 5.7e6 per uL.
- D0' = 6 gives V = 2.15 pL (R = 8.0 um) and rho = 3.9e5 per uL.
- Cytometry [brief, order-of-magnitude]: about 1e5 cells per mm^3 and somas of several pL. With v ~ 0.84 and rho = 1e5 per uL, V = 0.84e6/1e5 = 8.4 pL (R ~ 12.6 um).
- Solving V = 8.4 pL at the data's tau = 0.59 needs D0' = 3 x (8.4/0.76)^(2/3) = 3 x 4.97 = 14.9 um^2/ms, five times free water. So under this scaling, no physical D0 makes the fitted restriction scale equal a soma size.

Smallest discriminating test: Refit the nine-shell cortex with D0' in {1, 1.5, 2, 3, 3.5} using the mapping above. Caveat: b_lib = b D0'/3 must stay within the library's 0-12,000 range, so D0' above ~3.6 cannot be tested without extending the library b range. Record chi2, V, rho, and k at each D0'.

Predictions:
- D0 is not identified (chi2 flat across the grid): V and rho are not absolute quantities. Report ratios only.
- D0 identified near 3 (within about 0.5) with V stable: the library assumption is not contradicted, but the cytometry mismatch (0.76 vs 8.4 pL) stays. "Cell size" is then the wrong label.
- D0 identified near 1-1.5 with Delta chi2 > 10: V is prior-driven and its absolute value means nothing.
- k_fit moves by more than 5% across the grid: the fitter violates the scaling law, which is a bug check, not a physics result.

What would make it fail: b_lib out of range (see above). Or the free-D0 fit is degenerate with v, in which case the D0 axis needs a separate prior and I would say so.

What each outcome changes: The "size versus count" interpretation of the two-Delta gain (the only information gain found) must be restated as a D0-conditional statement. The ISMRM-style claim about rho and V is not interpretable without this test.

### Idea 3. The "same dimensionless groups in rat and human" is a protocol attractor, not tissue similarity (coincidence test)

Claim: Human and rat fits coincide because the two protocols have nearly the same Delta ratio (2.84 vs 2.88) and nearly the same delta/t. A fitter confined to the library will return the same tau values for many different truths. The coincidence is a readout of the protocol.

Mechanism [calc]: Both datasets sit at tau = 0.6 and 1.7 [section 0]. Because t49/t19 is almost identical in both protocols, any fit that places the short-Delta tau near 0.6 automatically places the long-Delta tau near 1.7. The V ratio, 0.76/0.55 = 1.38, matches (t19/t15)^(3/2) = (16.33/13.33)^(3/2) = 1.36 [calc]. Equal dimensionless groups in two species are therefore what the protocol predicts, whatever the tissue.

Smallest discriminating test: Build a grid of truths: V in {0.2, 0.4, 0.8, 1.6, 3.2, 6.4} pL, k in {0, 6.6, 30, 69} s^-1, with v fixed at 0.84 and noise sigma = 0.005. Fit each truth with the CDMD protocol and with the rat protocol (its own b-set, delta 5, Delta 15/40). Plot fitted V against true V for each protocol.

Predictions:
- Attractor: fitted V stays in 0.6-1.0 pL for true V in 0.4-3.2 pL in both protocols. Then the human and rat values are both protocol outputs, and the coincidence is explained.
- Identity: fitted V within about 30% of true V. Then the human V of 0.76 is a real measurement, and the cross-species similarity is worth taking seriously.
- Mixed: the CDMD map is identity but the rat map collapses. Then the protocols differ and the coincidence is partly accidental.

What would make it fail: If the library cannot represent the rat b-set (rat b-values only go to 6000, so the high-b tail is absent), the rat map is not comparable. Restrict the comparison to the shared b-range and say so.

What each outcome changes: Attractor: drop the cross-species similarity claim, and add an identifiability/attractor section to any protocol design. This also reframes the PI's Fisher/CRLB plan: the CRLB is computed around a truth the pipeline cannot reach (see section 3).

### Idea 4. Matched-q two-Delta comparison on existing shells (inverted design: match the variable restriction depends on, not b)

Claim: Restriction in closed cells depends on q = sqrt(b/t), not on b. If b is chosen so that q is constant across Delta (b proportional to t), the closed-cell plateau F^2(qR) cancels exactly, and any Delta dependence left at matched q must come from exchange (or finite-delta artefacts). This separates exchange from restriction using data already on disk.

Mechanism [calc]:
- Pair A: human Delta19 b = 1500 gives q = sqrt(1500/0.01633) = 303 mm^-1 = 0.303 um^-1. Human Delta49 b = 4250 gives q = sqrt(4250/0.04633) = 303 mm^-1. Matched (the brief's b = 4250 shell).
- Pair B: Delta19 b = 3470 and Delta49 b = 9850 (q = 461 mm^-1, matched within 1%). The brief's highest shell.
- Plateau for pair A: x = qR = 1.71 gives F = 0.74 and F^2 = 0.54, the same at both Delta. Closed-cell prediction for the ratio at matched q: about 1 (plus finite-delta and extracellular corrections, perhaps +/-20%).
- Exchange prediction: a naive exp(-k Delta t) with Delta t = 0.030 s gives exp(-69 x 0.030) = 0.13. This is a loose bound, because at k t of about 1 the exponential shortcut overstates the loss. The library must give the real value; I would expect 0.1-0.5.

Smallest discriminating test: From the nine-shell CDMD data, compute R_q = S49(b_matched) / S19(b_low) for both pairs. Compare with the k = 0 library prediction at the same q, computed for the fitted geometry. Do not use the brief's equal-b ratio (0.90 at b = 4250), which is not matched in q.

Predictions:
- Restriction-only: R_q within 0.8-1.2 of the k = 0 library prediction.
- Exchange-driven: R_q 0.1-0.5, far below the k = 0 prediction.
- Data-driven misfit: R_q equal to the k = 0 prediction but the decay curve shape still wrong. Then exchange is not the explanation at all.

What would make it fail: (i) The library k = 0 ratio at matched q is not close to 1 once finite delta is included. Then the test is not discriminating and I would fall back to idea 6. (ii) The S49 value at b = 9850 is below the noise floor (signal of order 1%). Check SNR first.

What each outcome changes: R_q near 1 would mean the Delta dependence that the k_io result rests on is not an exchange signature. That would undercut the headline exchange value. R_q of 0.5 or less would keep exchange in play, and would force resolution of the naive-versus-brief arithmetic (section 2).

### Idea 5. Can polydisperse cells with zero exchange manufacture k_io of 30-60 s^-1? (keep alive: high impact, low probability)

Claim: A lognormal spread of cell volumes, with no exchange at all, can make a monodisperse library return apparent k_io of tens of s^-1 and V values that rise with Delta as V proportional to Delta^(3/2). In that case the exchange finding is a dispersion artefact.

Mechanism: The restriction plateau and form-factor zeros are sensitive to the size distribution. Spreads change the effective plateau at each Delta differently, so a single-V fit can absorb the difference as exchange. I cannot say the sign from first principles, so the library must compute it. The V ~ Delta^(3/2) pattern is a warning sign in itself: a single-V fit to a dispersed system returns an effective size that tracks the diffusion length sqrt(D t).

Numbers [calc]: For sigma_lnV = 0.5, the 5-95% range of V is exp(-0.82) to exp(+0.82), a factor of about 0.44 to 2.3 in volume, or about 0.76 to 1.3 in radius.

Smallest discriminating test: Synthetic truth: a lognormal mixture of library entries over V at k = 0, rho chosen to give v = 0.84, CDMD protocol, sigma = 0.005. Sweep sigma_lnV in {0.2, 0.4, 0.6}. Fit with the monodisperse library.

Predictions:
- Dispersion does not mimic exchange: fitted k at most about 5 s^-1 for sigma_lnV up to 0.4.
- Dispersion mimics exchange: fitted k 30-60 s^-1 with chi2 comparable to the real cortex (18-37 on nine shells). Then the real misfit may be dispersion, and every library result needs a dispersed version.

What would make it fail: If the mixture fits give chi2 far above the real data's (100 or more), dispersion is not a candidate for the observed misfit and the idea dies.

What each outcome changes: Mimic: the exchange claim is not supported, and the library must be rebuilt with a distribution (a large change). Non-mimic: the exchange signal is stronger, since the one obvious confound is excluded.

Effort is the main cost (mixture library, noise simulation, and fitter integration). It is a multi-day job, not a day.

### Idea 6. Exchange-free null: does a non-exchanging stick plus a sphere with k = 0 need exchange at all?

Claim: The brief says a non-exchanging stick helps deep grey matter but not cortex. The decisive question is whether the stick can cancel the restriction rise at high b. It can only if its diffusivity is very slow.

Mechanism [calc]: A stick (infinitely thin, no restriction along its axis) contributes exp(-b D_par) with no Delta dependence. At b = 4250 the contribution is:
- D_par = 1.5 um^2/ms: exp(-4250 x 1.5e-3) = exp(-6.4) = 0.002. Negligible.
- D_par = 0.5: exp(-2.1) = 0.12. Not negligible.
- D_par = 0.3: exp(-1.3) = 0.27.

So a stick cancels the restriction rise only if D_par is about 0.5 um^2/ms or less, which is below typical axonal water diffusivity along fibres [unsure]. A stick fit that rescues the Delta ratio should therefore return an implausibly slow D_par.

Smallest discriminating test: Fit cortex with sphere k = 0, a stick with free fraction and D_par, a free amplitude a (as in the brief's 11.3 model), and compare with the same model with k free. Report D_par.

Predictions:
- Stick rescues without exchange: chi2 at or below about 15 and D_par about 0.3-0.5. Then exchange is not required, but the stick is physically suspect.
- Partial: chi2 18-25 with D_par pinned at a bound. Exchange is probably still needed.
- Exchange required: chi2 30 or more at k = 0, and D_par at or above 1.2. Exchange is required, and the stick is not the answer.

What would make it fail: D_par and the stick fraction are strongly degenerate with v, in which case report the profile instead of a point estimate.

What each outcome changes: Rescue with implausibly slow D_par: a real but physically unlikely explanation; say so in any write-up. Exchange required: the k_io claim survives this objection.

### Idea 7. The amplitude a = 1.13 is either normalisation or misfit, and the test is a per-Delta and per-b split (cheap, decisive about the amplitude)

Claim: An amplitude above 1 means data exceed model overall, which a closed-compartment model with S(b=0) = 1 cannot produce. It is therefore a normalisation or a low-b/high-b misfit, not a physical signal. CSF partial volume would lower a, so the brief is right that it is not partial volume.

Mechanism: TE = 77 ms is common to both Delta. Any T2 weighting is therefore Delta-independent. If the b = 0 reference is measured at the same TE, T2 cancels in S/S0. If S is normalised to an external reference at another TE, a absorbs T2, and a is Delta-independent. A Delta-dependent a cannot come from T2 and must be a diffusion misfit.

Rician bias [calc]: For magnitude data with noise sigma, the bias is about sigma^2/(2S). At sigma = 0.005: S = 0.05 gives 0.25%, S = 0.01 gives 1.3%, S = 0.005 gives 5%. Rician bias is negligible for most shells, but matters at the lowest-signal shells (the highest b). The brief's positive residual at b = 9850 (Delta49) is in the range where this matters.

Smallest discriminating test:
1. Fit a separately for Delta19 and Delta49 (a19, a49).
2. Fit a using only b >= 1500 versus all shells, if b = 0 shells exist.
3. Repeat with a Rician-corrected noise model at the highest-b shells.

Predictions:
- a19 = a49 = 1.13 within error, stable across b-subsets, and the Rician correction removes the high-b residual: a is a normalisation constant. Benign, but the chi2 improvement from 23.6 to 13.8 is then a tuning artefact, not evidence that the model is missing something.
- a19 differs from a49: a diffusion-related misfit. The exchange fit is then trading against a.
- a changes with the b-subset: the amplitude is absorbing the low-b misfit, which points at idea 9.

What would make it fail: Fewer than about two shells per Delta to constrain a separately.

What each outcome changes: Normalisation: report chi2 without a free amplitude as the primary statistic. Misfit: a is a diagnostic, and idea 9 becomes the priority.

### Idea 8. Look for the first form-factor zero at Delta19 (reinterpreting high-b structure as a diffraction signature; D0-free size readout)

Claim: For a near-monodisperse closed sphere, the Delta19 signal has its first zero at a b that depends only on R, not on D0. For R = 5.4-6.2 um that zero lies at b = 8,600-11,300 s/mm^2. A dispersed or exchanging system fills the zero in. Seeing it would be the first size estimate that does not depend on D0.

Mechanism [calc]: The first zero of F is at x = 4.49, so q = 4.49/R. For R = 5.66 um, q = 0.79 um^-1 = 794 mm^-1, and b = q^2 t19 = 6.3e5 x 0.01633 = 10,300 s/mm^2. The zero depends on q and R only; D0 does not enter. The b-values for the same q at Delta19 and Delta49 therefore give R directly.

Signal floor along the way [calc, narrow pulse, sphere only]:
- b = 6000: q = 0.61 um^-1, x = 3.43, F^2 = 0.05.
- b = 8000: x = 3.96, F^2 = 0.009.
- b = 10,300: F^2 = 0.

So the intracellular signal falls from about 5% to about 1% between b = 6000 and 8000. That is at or below the noise floor (sigma of about 0.5-1%) for real CDMD data. The test is therefore only as good as the SNR at b >= 6000 at Delta19.

Smallest discriminating test: From the CDMD Delta19 shells, look at the signal at b in 6000-12000 (if shells exist above 9850 [brief says the dataset goes to 17,800, but the nine-shell fit uses 1500-9850]). Compare with the k = 0 monodisperse prediction at the fitted R, including finite delta from the library.

Predictions:
- Monodisperse restriction: signal falls to the noise floor (below about 1%) by b = 8000-10,000.
- Dispersion or exchange: a persistent plateau of 2-5% at b = 8000-10,000.
- Neither detectable: SNR too low, and the test is not decisive.

What would make it fail: No Delta19 shells above 9850, or SNR below about 100 at b = 8000. Also the library range stops at 12,000, which covers the first zero but not the second (b about 30,000).

What each outcome changes: A visible zero gives a D0-free cell size and a direct check on idea 2. Its absence is weak evidence against monodisperse restriction, not proof of exchange.

### Idea 9. A slow extracellular compartment that the single-D library cannot represent (premise challenge: one diffusivity for everything)

Claim: The library gives the intracellular and extracellular water the same D0 = 3 um^2/ms. Brain extracellular water is slower because of tortuosity [unsure on values: tortuosity about 1.5-1.6 in brain extracellular space, D_e perhaps 0.2-0.5 um^2/ms]. A small slow compartment could produce the structured high-b residual, and k_io might be absorbing it.

Mechanism [calc]: Add an analytic compartment S = (1 - f) S_lib + f exp(-b D_e), with no MC cost:
- f = 0.15, D_e = 0.3 um^2/ms: at b = 9850 the slow term is 0.15 x exp(-2.96) = 0.008. Relative to the Delta49 plateau of about 0.18, that is +4%, the size of the observed residual.
- At b = 1500 the same term is 0.15 x exp(-0.45) = 0.10. That is large at low b, so the fit must redistribute the low-b part. This is a real constraint on whether the idea works.

Smallest discriminating test: Refit cortex with the analytic slow compartment, with f and D_e free and the library unchanged. Record chi2 and the changes in k, V, rho.

Predictions:
- Slow water real: D_e converges to 0.2-0.5, f to 0.05-0.2, Delta chi2 of 10 or more. Then the residual is a physical compartment, and k_io drops by 30% or more when it is included. That would be the decisive result for the exchange question.
- No slow water: D_e runs to the upper bound (near free) and chi2 does not improve. The residual is elsewhere (idea 7 or 5).
- Degenerate: D_e and f trade with k or v. Report the profile.

What would make it fail: The slow term cannot be separated from k and the amplitude a. Check with a profile over D_e before believing any point estimate.

What each outcome changes: If k drops by 30% or more when the slow compartment is included, the exchange estimate was partly absorbing an unmodelled slow compartment, and the abstract's k_io claim needs qualifying.

### Idea 10. Physical plausibility of the exchange rate: the implied membrane permeability (premise challenge: is 69 s^-1 a membrane?)

Claim: Under the sphere geometry, the fitted grey-matter k = 69 s^-1 implies membrane water permeability P = 130 um/s. That is in the range of red-cell water permeability [unsure], which is far above what one would expect for neuronal or glial membranes [unsure]. MADI-II's 6.6 s^-1 implies 25 um/s. The "active water cycling" interpretation needs this number to be physically possible.

Mechanism [calc]: P = k V/S. For a sphere, S/V = 3/R, so P = kR/3. The result depends strongly on geometry: for a neurite-like cylinder of radius 1 um, S/V = 2 um^-1 and P = 69/2 = 35 um/s. So the same k is 4 times less demanding under a neurite geometry. The permeability argument is therefore a statement about the sphere assumption, not only about k.

Smallest discriminating test: Check literature values of brain membrane water permeability [unsure on all values; this needs a literature search that I did not do]. Compare with P = 25 (MADI-II, sphere) and P = 130 (fit, sphere) and P = 35 (fit, neurite).

Predictions:
- Literature brain membranes about 5-50 um/s: the sphere reading of the fit (130) is implausible, and k is probably standing in for something else. The neurite reading (35) is marginal.
- Literature values of 100 um/s or more: the fit is physically possible.

What would make it fail: The geometry is unknown, so P is only as good as S/V. This is why the test is weak.

What each outcome changes: Implausible: drop the "active water cycling" interpretation of k and report k as an effective parameter. Plausible: no change, but the geometry must be stated alongside P.

## 2. Arithmetic problems in the current argument

- Naive exponential shortcut. The brief says k of about 50 s^-1 is needed to cancel the restriction (ratio 2.0 to 1.0), plus about 12 s^-1 to produce the 10% drop, so about 62 s^-1 in total, and that this is about 80% of the fitted 69 s^-1. A simple exp(-k Delta t) with Delta t = 0.030 s gives:
  - 2.0 to 1.0: k = ln 2 / 0.030 = 23 s^-1.
  - 2.0 to 0.90: k = ln(2.2) / 0.030 = 27 s^-1.
  - So the naive value is about 39% of 69, not 80%. The discrepancy is exactly the regime (k t of about 1-3) where the exponential shortcut fails. Either number may be wrong. The 80% figure should not be quoted until it is recomputed from the library.
- v_i = 0.84 from the quoted rho and V, not 0.9 (section 0).
- Cytometry mismatch (idea 2) is a larger problem than the exchange-rate arithmetic.

## 3. Consequences for the Fisher/CRLB plan

The PI wants Fisher-information protocol optimisation next. The model is rejected at thermal noise (chi2 18-37 on nine shells) and the fit is attractor-prone (ideas 1 and 3). A CRLB computed around a point the pipeline cannot reach is the optimal design for a biased model. I would not start the Fisher work until idea 1 passes. A bias-aware design (idea 3's attractor map, extended to candidate protocols) is the version worth doing.

## 4. Ranking

Score = (value of information, 1-5) x (probability the test is decisive, 0-1) / (effort, days). Scores are my judgement, not measured.

| Rank | Idea | VOI | P(decisive) | Effort (days) | Score |
|---|---|---|---|---|---|
| 1 | 2. Free D0 by scaling | 4 | 0.6 | 0.5 | 4.8 |
| 2 | 7. Amplitude split | 2 | 0.7 | 0.3 | 4.7 |
| 3 | 10. Permeability plausibility | 3 | 0.3 | 0.2 | 4.5 |
| 4 | 1. Recovery of Springer's point | 5 | 0.7 | 2 | 1.75 |
| 5 | 4. Matched-q comparison | 5 | 0.5 | 1.5 | 1.67 |
| 6 | 6. Stick null | 3 | 0.5 | 1 | 1.5 |
| 7 | 3. Protocol attractor map | 4 | 0.6 | 3 | 0.8 |
| 8 | 9. Slow extracellular compartment | 3 | 0.4 | 1.5 | 0.8 |
| 9 | 5. Polydisperse null | 5 | 0.4 | 4 | 0.5 |
| 10 | 8. First zero at Delta19 | 3 | 0.2 | 2 | 0.3 |

The formula favours ideas 2, 7 and 10. I would not do them first. Idea 2's result is uninterpretable if the fitter is biased, and idea 7 only changes the statistic. Idea 1 is the prerequisite: it tells us whether the pipeline can return a known truth at all. So the first action is idea 1, with the formula's top-ranked ideas (2 and 7) run immediately after, since each is cheap once the recovery test is in place.

Single idea to do first: Idea 1 (recovery of Springer's point through the CDMD protocol). It is the only test that tells us whether any absolute GM number in the project means anything.

Risky idea to keep alive: Idea 5 (polydisperse null). Probability is low (0.4 is my guess, not an estimate from data), but if polydispersity mimics the fitted k, the exchange claim falls, along with the single-V library. That is the largest possible change to the project.

## 5. What each outcome means for the project's next decision

- Idea 1 attractor or partial: retract absolute GM V and k from any write-up; report identified combinations and the two-Delta information gain only; freeze Fisher work.
- Idea 1 unbiased: keep the Springer-disagreement claim; proceed to ideas 4 and 6, which test whether the exchange is needed.
- Idea 2 identifies D0 near 1-1.5: "cell size" language goes; report D0-conditional V values.
- Idea 4 ratio near 1: the exchange signature that the k_io headline rests on is not supported at matched q; downgrade the headline.
- Idea 6 D_par pinned at 0.3-0.5 with chi2 at or below 15: exchange not required, but the stick fit is physically suspect, and this should be said.
- Idea 7 a constant across Delta: the chi2 improvement from 23.6 to 13.8 is a normalisation effect, not evidence of misfit. Report chi2 without a free amplitude as primary.
- Idea 10 implausible P: drop the "active water cycling" reading of k.

Note on timing: the brief says the ISMRM 2027 abstract was submitted around 28 Oct 2026, and today is 12 Nov 2026 [brief, calc]. These outcomes therefore bear on a correction, a follow-up, or the journal version, not on the submitted abstract.

## 6. Files and inputs used

- Brief: C:\Users\jaden\AppData\Local\Temp\claude\d16fc66cfaad16b4\0748e752-223d-4df3-b68b-ac66c1ea2fa3\scratchpad\BRIEF.md
- State of evidence: C:\Users\jaden\AppData\Local\Temp\claude\d16fc66cfaad16b4\0748e752-223d-4df3-b68b-ac66c1ea2fa3\scratchpad\BRIEF2_state_of_evidence.md
- Repository was not read or modified in this assignment. The library and CDMD shell list (for the matched-q pairs and the b-range above 9850) need to be checked against the actual files before any of the tests above is run.
