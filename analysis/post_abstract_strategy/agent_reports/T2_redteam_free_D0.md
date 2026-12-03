# T2 red-team: free diffusivity scale D0 (claims A, B, proposal C)

Scope: reasoning and algebra only, no web search, no repository changes. Sources: BRIEF.md and BRIEF2_state_of_evidence.md. Tags: [alg] = derived here; [brief] = taken from the briefs (not re-checked against data); [inf] = inference.

## 1. Claim A: scaling identity

### 1.1 Check of the mapping [alg]

Let the physical system have diffusivity D' = alpha*D0, cell volume V, density rho, efflux k, timings delta and Delta, and gradient b = q^2 (Delta - delta/3), q = gamma*G*delta. Let the library point be (V_L, rho_L, k_L, b_L) at D0. Require equal dimensionless groups:

- v: rho_L V_L = rho V
- b D: b_L D0 = b alpha D0, so b_L = alpha b
- D t / L^2 with L = V^(1/3): D0 t / V_L^(2/3) = alpha D0 t / V^(2/3), so V_L = alpha^(-3/2) V, i.e. V = alpha^(3/2) V_L
- then rho = alpha^(-3/2) rho_L (from v)
- k t: same t, so k_L = k (only if the membrane term below holds)

So the claim's formula and relabelling are algebraically correct: S(b, V, rho, k; alpha D0) = S_lib(alpha b, V alpha^(-3/2), rho alpha^(3/2), k; D0). Checked each group.

Length and gradient check: L_phys = alpha^(1/2) L_lib. Gradient wavenumber q_lib = alpha^(1/2) q_phys, so q L is invariant (the physically meaningful gradient group). b = q^2 (Delta - delta/3) with fixed times gives b_lib = alpha b. Consistent.

### 1.2 Membrane term: k_io is NOT automatically invariant [alg]

k = (A/V) P, with <A/V> proportional to 1/L, so (A/V)_phys = alpha^(-1/2) (A/V)_lib.

- If the membrane is fixed as a dimensionless permeability (equivalently P L / D0 fixed, i.e. P proportional to sqrt(D0)), then k_io is invariant. This is what the MC rule P_W = p_p sqrt(D0/(6 t_s)) does, since p_p is a per-encounter probability and is held fixed. The claim is correct under this convention.
- If the physical permeability P_W (um/ms) is held fixed, then k_phys = alpha^(-1/2) k_lib. At alpha = 0.6 this is a factor 1.29.

So "k_io unchanged" is a convention about what the membrane means, not a consequence of the scaling. The identity needs the convention stated.

### 1.3 Finite delta [alg]

Exact. delta and Delta are times and are not rescaled; delta/Delta and D0 delta / L^2 are functions of the groups already held fixed. The library must contain the physical delta and Delta (delta = 8 ms, Delta = 19/49 ms are inside the stated grids). The mapping inherits the library's MC discretisation error (step size relative to L depends on D0 t_s / L^2, which is invariant under the relabel), so it adds no new error but does not remove the library's own.

### 1.4 Hidden assumptions and failure modes [alg/inf]

1. One diffusivity for intra and extracellular water. D_i/D_e is an extra dimensionless group the identity cannot absorb. A single alpha cannot emulate a two-diffusivity system.
2. b is exactly q^2 (Delta - delta/3) with the nominal gradient and timing. Any gradient or timing miscalibration is indistinguishable from alpha (section 2.2).
3. Range: alpha*b_max must lie inside the library b-range (12,000). For b = 17,800 this requires alpha <= 0.67, as the brief states; for alpha < 1 the library is also interpolated at high b, where the grid is coarse.
4. No T2 is included, so the identity says nothing about amplitude (a).
5. The identity says nothing about whether the model is right. It is an exact statement about the library, not evidence for D0 < 3.

### 1.5 Verdict A

Correct as an algebraic identity for the library's stated model, with the explicit convention that the membrane is fixed as a dimensionless permeability (P L / D0). "k_io is unchanged" is true only under that convention. The identity cannot establish alpha ~ 0.6 as physical, and it does not cover D_i != D_e.

## 2. Result B: alpha ~ 0.6, amplitude ~ 1.1

### 2.1 Numerical consistency checks [alg]

- Reported cortical shifts are V 0.76 -> 0.46 pL, v_i 0.91 -> 0.51, rho unchanged, k 65 -> 50.
- A correct identity applied to a fixed library point (V_L = 0.76, rho_L = 1.1e6) at alpha = 0.6 gives V = 0.76 x 0.465 = 0.35 pL and rho = 1.1e6 x 2.15 = 2.4e6 cells/uL, with v unchanged (0.91). The reported pattern (V x ~0.6, rho x 1, v x ~0.6) is not what the identity gives on any single library point. It is the pattern you would get from V_true = alpha V_lib with rho not relabelled.
- The alpha-profile changes the selected library point, so the fitted values change legitimately. The identity is checkable only if the per-voxel (V_lib, rho_lib, alpha) triples are reported. Ask for them. Until then, treat the relabelling code as unverified.
- Cortical chi2 at alpha = 1 is quoted as both 23.4 and 25.6 (mean vs region median?). Reconcile before reporting.

### 2.2 What else produces alpha < 1 [inf]

Each alternative is listed with the signature that distinguishes it from a lower intrinsic D0:

- Gradient strength or timing miscalibration (b-scale). Uniform in b, Delta and tissue, so it cannot be separated from D0 by the fit. It does predict alpha = 1 in free water/CSF only if D0 in CSF is also off, so it is testable: free water at 37 C has D close to 3 um^2/ms (general knowledge, not checked here). Magnitude check: alpha = 0.6 needs a 29% gradient-strength error or a 23% delta error. A 6 ms change in Delta-minus-delta/3 for Delta 19 to 49 changes b by only about 6%, so a Delta-specific timing error cannot produce the observed effect alone.
- Non-exchanging sticks/neurites. They decay more slowly at high b than spheres. A lower D0 is the cheapest compensation. Predicts a high-b tail that is not matched by any geometry, and Delta-independent sticks.
- Polydispersity. The brief's own noise-free test shows amplitude 1.1-1.2 and k ~ 0-5 from a single-size library fit. So amplitude > 1 and an apparently lower D are both produced by shape mismatch alone. This is the most direct evidence that amplitude is a symptom, not a fitted quantity.
- Two diffusivities (D_e > D_i). The low-b decay is set by the fast extracellular walkers and the high-b tail by the slow intracellular walkers. A single D0 compromises between them, so alpha depends on the b-range. This predicts alpha_low ~ 1 and alpha_high ~ 0.5.
- T2 at TE 77 ms. Compartment T2 weights v and produces a Delta-independent amplitude (same TE for all shells). It cannot alter the b-shape, so it cannot produce alpha. It can produce amplitude != 1 when the normalisation reference differs from the model's effective S(0). Diagnostic: amplitude should be the same for Delta 19 and 49 if T2 or gain is responsible.
- Restricted geometry mismatch. Wrong cell shape or size changes the Delta-dependence; it can be partly traded for alpha, as the scaling shows.
- Rician noise floor. Would raise the high-b tail and push alpha down. The brief states data are real-valued, so this is excluded only if the phase/sign handling was verified. Keep it on the list.
- Partial-volume CSF. A fraction of free water adds a slow-to-fast component, so it does not by itself give amplitude > 1 for a normalised mixture. The brief's argument (amplitude > 1 excludes CSF) is correct for a convex mixture normalised to S(0) = 1, but only if the normalisation is the true S(0). The data have no b = 0 shell in the nine-shell fit (b 1500-9850), so the amplitude is not anchored at all.

### 2.3 Identifiability and degeneracy [alg/inf]

- Five parameters (V, rho, k, alpha, a) against about four effective independent numbers from nine shells over two Delta. The fit is at or beyond the identifiability limit before any misfit is considered. The brief's single-Delta "2-3 numbers" already show the MADI ridge.
- alpha and a are close substitutes. Alone, alpha takes chi2 from 23.4 to 13.6 (cortex) and a takes it to 13.8. Together, 9.6. Each adds ~4 on top of the other. This is a shared residual direction, not two independent effects.
- The alpha-v coupling is expected: alpha moves bD0 and D0 t / V^(2/3) together, and v is the intracellular amplitude fraction.
- Calibration of the chi2 curve: with thermal sigma, dof = 9 - 4 = 5 and chi2 = 18 at the minimum, the scale is about 3.6 per dof. The 7.6 drop between alpha = 0.6 and 1.0 becomes about 2 in these units, below 3.84 (1 dof). The "shallow curve" is therefore not evidence for alpha ~ 0.6 once misfit is accounted for. This calculation is illustrative and assumes a correct dof.
- Only three subjects. Voxels within a subject are correlated; the effective sample size for the "all five regions" statement is about 3, not 1800.

### 2.4 Amplitude and the nine-shell misfit [inf]

With the nine-shell design (b >= 1500), there is no anchor at S(0). The amplitude therefore absorbs the level of the decay and is strongly correlated with alpha. Include the low-b shells (b 50-950 exist in the data) so that the amplitude is anchored and alpha is constrained by the decay rate at low b, where restriction is smaller.

### 2.5 Verdict B

The numbers are reproducible computations, but "alpha ~ 0.6 means D0 is about 1.8 um^2/ms" is not established. alpha is a single-parameter proxy for at least five different misspecifications (calibration, sticks, polydispersity, D_i/D_e, b-range dependence), and amplitude is a substitute for alpha. The uniformity of alpha across all five regions is compatible with both a global calibration error and a physical D0 (the model asserts D0 is tissue-independent), so it does not discriminate.

## 3. Proposal C

### (i) Marginalising D0 and amplitude over nine shells: not defensible as a headline

Marginalising a parameter that is a misfit proxy widens identified sets by an amount that depends on the prior on alpha. Report instead: (a) alpha = 1 results as the primary model-conditional result; (b) alpha-profiled results as a sensitivity analysis; (c) identified sets with alpha and a both free, stated as conditional on the single-D library.

### (ii) Interpret alpha ~ 0.6 as evidence that D0 = 3 is too high; conclude v and V are conditional on D0

The "conditional on D0" part is correct and valuable. "D0 is too high" is an overreach (section 2.5). A physical consistency check is available and cuts against the proposal: cytometry gives roughly 20% extracellular space in cortex (brief, [lit, order of magnitude]), i.e. v_i of about 0.8. Fitted v_i is 0.91 at alpha = 1 and 0.51 at alpha = 0.6. Neither matches 0.8; the value near 0.8 corresponds to alpha between these. The cytometric prior on v therefore chooses alpha, and the choice is prior-dependent. State that rather than presenting alpha as a measurement.

"v_i ~ 0.9 in cortex is not a tissue property" is defensible. It is conditional on the model, on the membrane convention and on the calibration.

### (iii) Skip the two-diffusivity walker for now: not justified as stated

- The walker tests the most likely physical misspecification (D_i != D_e with about 20% ECS). The alpha result is what a two-D system would look like. Skipping it leaves the central alternative untested while the single-D fit is being interpreted.
- Claim A cannot emulate it. The scaling absorbs one overall diffusivity only. D_e/D_i is a new group and needs new Monte Carlo runs. Cost is roughly a multiplier equal to the number of D_e/D_i values, restricted to grey-matter parameter space.
- The strongest case for doing it now: a minimal test with one extra parameter (D_i free, D_e fixed to a stated value, with D_e treated as a prior and reported). If the rejection at thermal noise disappears and alpha goes to 1, the single-D result is explained. If not, the geometry and calibration tests become the priority. A scoped test is cheaper than the full walker and resolves more than the alpha profile.
- Counter-case: a second free diffusivity adds a parameter to a fit already at the identifiability limit. Its value depends on the D_e prior, which is not well known. Doing it with fixed D_e and without priors would give a result that is itself conditional.

## 4. Separating "D0 is lower" from "geometry is wrong"

Most informative single analysis: a stratified alpha profile with controls.

1. Fit alpha separately on low-b shells (b 50-950, amplitude anchored at S(0) = 1), on high-b shells, and per Delta (19 and 49).
2. Repeat on CSF/ventricle voxels and on white matter as controls.

Predictions:
- Lower intrinsic D0: alpha similar on low and high b, same across Delta; CSF/free water alpha ~ 1 (CSF is extracellular free water, not restricted).
- Gradient calibration: alpha same everywhere, including CSF (CSF also off by the same factor).
- Two diffusivities: alpha_low ~ 1, alpha_high ~ 0.5; CSF ~ 1.
- Sticks/polydispersity/geometry: alpha depends on Delta and on tissue type (white matter differs from grey), and the decay shape misfit persists in the high-b residuals.
- T2/gain: amplitude is the same for Delta 19 and 49.

The low-b ADC ratio ADC(49)/ADC(19) is a model-light test of geometry: it depends on D0 t/V^(2/3) and not on the level of D0. The absolute ADC level tests D0. Restriction predicts ADC decreasing with Delta, and the brief reports S(49)/S(19) = 0.90 at b = 4250 (ADC rising with Delta). That sign is unexplained by restriction and needs checking before any interpretation. Check it on the low-b shells first.

Also: the very high b shells (13,500 and 17,800) fit poorly (chi2 34-41), and alpha*b reaches 10,680 near the library edge at 12,000. Check interpolation and edge effects before attributing the misfit to physics.

## 5. Flaws in the per-voxel alpha profile

- Overfitting: an extra free parameter per voxel with 9 shells. Use held-out shells: fit on Delta 19, predict Delta 49, and vice versa. Predictive performance is the right criterion for a misspecified model.
- Multiple comparisons: five regions times an alpha grid times three subjects. Report all grid results, not the minimum.
- Grid coarseness: a "median 0.55-0.65" from a coarse grid is quantised. Use a fine grid on log alpha and show the full profile per subject.
- Chi2 calibration: use a noise scale fitted to residuals, or a bootstrap over voxels within subject, not the thermal chi2 distribution.
- Subject-level inference: report per-subject alpha; with 3 subjects the between-subject spread is the uncertainty.

Pre-register before further fits:
- alpha grid (range, spacing), shells included (decide on low b before looking), amplitude handling (fixed at 1 vs free), noise model (thermal vs residual-scaled), regions, control definitions (CSF, WM), held-out-Delta criterion, and the external prior on v (if used).
- Decision thresholds: what alpha value and CI would count as "D0 lower", "calibration", or "two diffusivities".
- Membrane convention for k_io (fixed P L/D0, or fixed P_W) stated in advance.

## 6. Wording a careful paper could defend today

"Within a single-diffusivity library (D = 3 um^2/ms), a best-fit diffusivity scale of about 0.6 was needed to match three subjects' nine-shell grey-matter data. This scale is not separable from b-calibration, non-exchanging anisotropic compartments, polydispersity, or a two-diffusivity structure, and the fitted volume, packing and efflux parameters are conditional on it. The library model is rejected at the measured thermal noise level. We therefore do not interpret the fitted k_io or packing fraction as tissue properties."

Do not write: "D0 is 1.8 um^2/ms", "the fixed D0 is too high", or "v_i ~ 0.9 is an artefact of D0" without the controls above.

## 7. Verdicts and single follow-up

- A: Correct as an identity for the library, under the explicit convention that the membrane is a fixed dimensionless permeability (k_io invariant only then). Exact for finite delta. Single-D only.
- B: Computations plausible but unverified (reported V/rho/v pattern does not match the identity; chi2 values inconsistent between 23.4 and 25.6; alpha and amplitude substitute for each other; amplitude > 1 reproduced by polydispersity; 3 subjects). Not evidence that D0 is 1.8.
- C: (i) not defensible as a headline; (ii) partly defensible ("conditional on D0"), "D0 too high" is not; (iii) not justified as stated; a scoped two-diffusivity test is the strongest case for doing it now.

Single most informative follow-up: the stratified alpha profile (low-b vs high-b, per Delta, with CSF and white-matter controls). It discriminates lower D0, gradient calibration, two diffusivities, and geometry in one run.
