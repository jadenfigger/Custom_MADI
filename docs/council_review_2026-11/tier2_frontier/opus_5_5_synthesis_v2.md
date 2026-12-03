I have what I need. Final checks complete; writing the synthesis.

# Tier-2 Synthesis: the post-abstract MADI work after 12 worker audits (6 Terra 6.1 + 6 Haiku 5.5)

**Scope.** I read all 12 worker reports (04ΓÇô15) and the whole of `madi_post_abstract_v3.html`. I then checked every contested claim against the underlying files. Those files were `preproc_test_ratios.csv`, `WINDOW_TEST_PREREGISTRATION.md`, `PREPROCESSED_TEST_PREREGISTRATION.md`/`_STATUS.md`, `cortical_decay_figures/model_scores.csv` and `roi_model_parameters.md`, `nexi_comparison/outputs/crossmodel.md`, `interp_to_equation/probe_results.json` and `probe_output.txt`, `E_alpha_profile_sub-002.csv`, `d0_probe2.py`, `FINDINGS.md`, `P3_preproc_fits.md`, `T5_redteam_preproc.md`, `R3_cdmd_side_analyses.md`, `madi/library.py` and `fse_v184_testE/README.md`. I did not rerun any fits. Python and `git diff` were not approved in this session, so every check is a direct reading of archived outputs. Any calculation I did by hand is marked as such.

---

## I. Core Verdict & Literature Value

**[EVIDENCE]** All 12 workers agree on the core result, and it holds up. Within the closed-cell Voronoi library, adding a second diffusion time shrinks the identified set along ln(╧ü/V), the size-versus-count direction, not along packing ln(╧üV). At equal volume count, the ╧ü span falls from 1.21ΓÇô2.00 decades to 0.26ΓÇô0.59 decades (HTML lines 120ΓÇô126; `FINDINGS.md` lines 73ΓÇô81). The on-grid calibrated simulation reaches 0.90ΓÇô0.93 coverage of nominal 90% intervals (`FINDINGS.md:98ΓÇô99`).

**[EVIDENCE]** Neither model family holds its parameters fixed across acquisitions. The swarm missed this. All of them treated the CDMD-versus-Connectome shift as a property of MADI's cell volume. The archived ROI table (`roi_model_parameters.md`) shows SMEX moving at least as much:

| Selection | SMEX t_ex, CDMD ΓåÆ C2 | SMEX f, CDMD ΓåÆ C2 | MADI V, CDMD ΓåÆ C2 |
|---|---|---|---|
| Cortex | 46.5 ΓåÆ **1.0 (floor)** ms | 0.29 ΓåÆ 0.76 | 0.815 ΓåÆ 0.402 pL |
| Whole-brain class | 34.2 ΓåÆ 6.5 ms | 0.32 ΓåÆ 0.51 | 0.754 ΓåÆ 0.372 pL |
| Striatum-like | 70.1 ΓåÆ 13.2 ms | 0.40 ΓåÆ 0.49 | 0.754 ΓåÆ 0.344 pL |

In cortex, forcing one parameter set onto both datasets costs SMEX as much as MADI. The joint ╧ç┬▓ is 12.56 for SMEX against 12.19 for MADI, with separate-fit totals of 0.57 and 2.30 (`model_scores.csv`). SMEX only wins clearly on the whole-brain class, where its joint score is 3.51 against 11.76.

**[EXTRAPOLATION]** That changes how to read the result. "Fitted volume depends on the acquisition" (HTML line 303) is not a special defect of the cell library. It is the general symptom of fitting a fixed-scale compartment model to a medium whose effective description changes with the window being probed. This is Novikov's coarse-graining argument, now visible in two unrelated model families on the same data.

**Literature value, ranked.**
1. **[EVIDENCEΓåÆEXTRAPOLATION]** The identifiability anatomy itself: profile-based identified sets, the ln ╧üV / ln ╧ü/V decomposition, and the two-ridge mechanism in which ╬ö19 is limited by exchange and ╬ö49 by geometry (`FINDINGS.md:93ΓÇô97`). This is reusable and more transparent than most compartment-model papers.
2. **[EXTRAPOLATION]** A mechanistic account of why the MADI rate comes out large and why fitted size depends on acquisition. Section III.1 derives this from motional narrowing, and the derivation ties together Figures 11, 12, 14 and 16. Nobody in the swarm put it together.
3. **[EVIDENCE]** The procedure: pre-registration, frozen-parameter transfer across protocols, and honest "ambiguous" outcomes.
4. **Not yet supportable:** cell size, cell density, or exchange rates as tissue measurements. Section III.3 adds a physical-plausibility argument none of the workers raised. The fitted ╧ü is roughly 10ΓÇô40├ù histological cortical cell density.

---

## II. Verified Consensus & Adjudicated Disagreements

### II.A Fact-check of load-bearing worker claims

| Worker | Claim | Verdict | Basis |
|---|---|---|---|
| 05 (Terra) | FINDINGS' "every single-╬ö fit rejected" includes ╧ç┬▓ 4.4 on 2 df, which is not significant | **Correct** | `FINDINGS.md:34`. p Γëê 0.11, while ╬ö49's 6.6 on 1 df (p Γëê 0.01) is significant |
| 08 (Terra) | The adaptive design shell (b 2500, ╬┤ 2, ╬ö 50) needs about 420 mT/m | **Correct** | My hand calculation gives 421 mT/m |
| 04, 06 (Terra) | Zero-exchange stick or SMEX signals give a MADI rate of about 27ΓÇô45 sΓü╗┬╣ | **Correct** | `crossmodel.md` ┬ºB: t_ex = 10Γü╢ gives k_io 26.6ΓÇô44.7 sΓü╗┬╣ for f 0.5ΓÇô0.3 |
| 11 (Haiku) | The 27ΓÇô45 sΓü╗┬╣ figure "is not in the logs" | **Wrong, missed source** | Same file as above |
| 10, 11 (Haiku) | Figure 14's median rate ratio is 0.0025 (IQR 0.0005ΓÇô0.41) | **Correct** | `probe_results.json:541`, `probe_output.txt:69` |
| 15 (Haiku) | `probe_results.json` shows 0.0286, not 0.0025 | **Misread** | 0.0286 is the Monte Carlo standard error over ╧â_m (`probe_output.txt:5`) |
| 13 (Haiku) | 0.0025 may be a units error | **Unfounded**, though the worry has a real cause | The IQR floor is exactly 1/2100, which looks like k pinned at a bound. **[EXTRAPOLATION]** With D_i Γëê D_e the K├ñrger rate becomes invisible (HTML line 188), so k drifts to its limit |
| 13 (Haiku) | 0.4ΓÇô0.8 pL cells have radius 0.46ΓÇô0.58 ┬╡m, "well below soma size" | **10├ù arithmetic error; conclusion reversed** | r = (3V/4╧Ç)^{1/3} = 4.6ΓÇô5.8 ┬╡m (diameter 9ΓÇô12 ┬╡m), within soma range. Worker 10 got 5.8 ┬╡m right |
| 12 (Haiku) | Fig 10 numbers in the explainer (0.76ΓåÆ0.46 pL, packing 0.91ΓåÆ0.51, rate 65ΓåÆ50) do not match the cited CSV | **Correct, and a real explainer error** | `E_alpha_profile_sub-002.csv` (nine, a=1, cortex) gives V 0.882ΓåÆ0.422, v_i 0.835ΓåÆ0.479, k 50ΓåÆ45 at ╬▒ 0.55 |
| 12 (Haiku) | With amplitude free, ╬▒╠é = 1.15 on an interval of 0.40ΓÇô1.20 | **Correct** | Same CSV. The interval is the whole grid, so ╬▒ is not identified |
| 15 (Haiku) | The ╬▒-probe ran on the coarse grid, and this is undisclosed | **Correct** | `d0_probe2.py:2`: "Coarse grid (no 2x rho/V refinement)" |
| 15 (Haiku) | The refined nine-shell ratio of 0.10 falls outside the stated 4ΓÇô8% | **Correct** | `degeneracy_figures/README.md:43` |
| 12 (Haiku) | "SMEX t_ex at the 1 ms floor in 13/14 cortical sessions" | **Misattributed** | That is **SANDIX** (sticks + soma + exchange), per `R3:91`. Cortical NEXI t_ex in CDMD is about 67 ms (`R3:248`) |
| 11 (Haiku) | SMEX D_i is at its bound in "three of four" fits | **Understated** | All six SMEX rows in `roi_model_parameters.md` hit a bound: five at D_i = 3.5, one at t_ex = 1 ms |
| 10 (Haiku) | Cortical MADI joint ╧ç┬▓ 12.19 against 2.30 separate | **Correct, but incomplete** | SMEX's cortical joint fit is 12.56. The joint-fit failure is shared by both models (Section I) |
| 10 (Haiku) | v_i = 0.961 sits against a library ceiling of 0.99 | **Correct** | `library.py:133,248` |
| 13, 14 (Haiku) | The preregistered CSF gate failed and was replaced after fitting | **Correct** | `P3:291`: 2.52ΓÇô2.64 ┬╡m┬▓/m s against a required 2.8ΓÇô3.5, on 1 voxel. `T5:36ΓÇô40` calls the replacement "goalpost-moving" |
| 14 (Haiku) | The volume-only rule was written at 18:57, after the joint rule (13:50) | **Correct, but needs context** | It was a new test, written before any ds006181 image was on disk (`PREPROCESSED_TEST_PREREGISTRATION.md:3ΓÇô6`). It is prospective for the new data, but the endpoint was chosen after the rate gate had already been seen to fail |
| 15 (Haiku) | The explainer's rat row ("narrowing also seen") is softer than the README | **Correct** | `fse_v184_testE/README.md:75,79`: the fix works only at b Γëñ 2500, and n_eff is 13.7 |
| 12 (Haiku) | About 390 uncommitted lines in core files | **Unverified by me** (git diff not approved) | The session-start git status does confirm `madi/fitters.py`, `madi/library.py` and `scripts/fit_data.py` are modified and `analysis/post_abstract_strategy/` is untracked |

**Pattern across the two families.** **[EVIDENCE]** The Terra workers (04ΓÇô09) were cautious, organised around provenance, and broadly correct. They tended to inherit numbers from the HTML without checking them: none spotted the Fig 10 drift, and Worker 07 repeated the "12%ΓåÆ30%" width straight from the HTML. The Haiku workers (10ΓÇô15) cross-checked numbers more aggressively and found most of the explainer-level discrepancies. They also produced every outright error in the table above: the radius, the 0.0286 misread, the SANDIX/SMEX mix-up, and the TE logic discussed in II.B(d).

### II.B Fault lines, adjudicated

**(a) Is "volume tracks acquisition" the one robust result (Worker 12), or only a transportability warning (Terra 05, 06, 07, 09)?**

**[EVIDENCE]** The worry that the number is fragile is valid, but in a way nobody noticed: the window-test outcome is quantised by the library grid. Across all 30 class-median variants in `preproc_test_ratios.csv`:
- Connectome V takes only two values, 0.3717 and 0.4020 pL, which are adjacent grid nodes.
- k_io moves in 5 sΓü╗┬╣ steps.
- The CDMD comparator is a single fit to one subject (sub-002), with V 0.754 at a=1 or 0.882 with amplitude free.

So "robust across preprocessing and floor treatments" largely means that perturbations smaller than half a grid cell leave the fit on the same node. The amplitude-fixed rate gate (> 1.3) is missed by exactly one grid step: the maximum is 95/75 = 1.267, and 100/75 = 1.333 would pass.

**[EXTRAPOLATION]** My ruling: the direction of the volume shift is robust. Its size, and the rate-gate verdict, are not resolved at the grid's precision.

**(b) Was the joint pre-registered rule "never met" (Worker 11) or "not met consistently" (the explainer)?**

**[EVIDENCE]** The pre-registration reports amplitude-fixed and amplitude-free results "side by side" and does not make a=1 the primary decision (`WINDOW_TEST_PREREGISTRATION.md:7ΓÇô8`). The results split cleanly:
- At a=1, every variant is **ambiguous**.
- With amplitude free, all three subjects pass both gates under both floor corrections named in the rule (k ratio 1.33ΓÇô1.67). Only the uncorrected "none" variant fails. That variant is not one of the "two noise-floor corrections" in the rule, so the "uninterpretable" clause is not triggered.

The amplitude-free pass comes almost entirely from the CDMD comparator moving from 75 to 60 sΓü╗┬╣, again in one subject.

**[EXTRAPOLATION]** The accurate statement is: "Ambiguous with amplitude fixed. Tracking with amplitude free, driven by the single-subject CDMD comparator. Not resolved at grid precision." The explainer's wording is closer to this than Worker 11's.

**(c) Can a short-time ΓêÜt (Mitra) analysis extract S/V without the library (Workers 10, 12, 14)?**

**[EXTRAPOLATION, hand calculation]** Not with these data. For the fitted cells (R Γëê 4.6ΓÇô5.8 ┬╡m, DΓéÇ = 3 ┬╡m┬▓/ms), the slowest intracellular eigenmode decays in ╧äΓéü = R┬▓/(╬╝Γéü┬▓DΓéÇ) Γëê 1.6ΓÇô2.6 ms (╬╝Γéü Γëê 2.08). Every PGSE time used here (t ΓëÑ 11 ms) and every pulse width (╬┤ = 5ΓÇô8 ms) is longer than ╧äΓéü. These protocols therefore probe the long-time and motional-narrowing regime, not the S/V regime. Workers 11 and 13 sensed this, and Worker 13 correctly quoted DΓéÇt/V^{2/3} Γëê 0.63ΓÇô1.78 (`FINDINGS.md:216`).

S/V needs oscillating-gradient (OGSE) data at roughly 100 Hz or more, so t below about 2 ms. Connectome 2.0 can do this, and it should go into the paired-protocol request.

**(d) Is TE/TΓéé reweighting about 20%, comparable to the volume effect (Worker 11)?**

**[EXTRAPOLATION]** The calculation contradicts its own premise. Under Springer's shutter-speed logic, TE reweights compartment fractions only when exchange is slow relative to the relaxation difference (k Γë¬ |╬öRΓéé|). If MADI's k_io Γëê 85 sΓü╗┬╣ were real, the system would be in fast exchange against ╬öRΓéé Γëê 10 sΓü╗┬╣, and TE reweighting would be suppressed. The 20% figure applies only if the true rate is slow, around 1ΓÇô2 sΓü╗┬╣, as in Springer-group Gd relaxometry.

So the size of the TE confound depends on the very rate in dispute. That circularity can only be broken by TE-varied data acquired alongside the diffusion data.

There is a separate TE route nobody quantified. CSF (TΓéé Γëê 1.5ΓÇô2 s) against tissue (Γëê 80 ms) gains about exp(0.024 ├ù 12) Γëê 1.33├ù relative weight at TE 77 compared with TE 53. That changes S/SΓéÇ through the b = 0 normalisation, and it lands on exactly the amplitude parameter *a* whose treatment flips the rate verdict.

**(e) Does the exchange-time conversion "hide a hundred-fold gap" (Workers 10, 11)?**

**[EVIDENCE]** The arithmetic is right: (1 ΓêÆ 0.961)/85 = 0.46 ms and (1 ΓêÆ 0.866)/110 = 1.2 ms.

**[EXTRAPOLATION]** The interpretation is not. As v_i approaches 1, t_ex = (1 ΓêÆ v_i)/k_io is ill-conditioned and is dominated by how long water stays in the tiny extracellular pool. The physically comparable numbers are the intracellular lifetimes: MADI's 1/k_io Γëê 12 ms against SMEX's neurite residence 1/r_ie = t_ex/(1 ΓêÆ f) Γëê 65 ms for CDMD cortex. That is about a 5├ù gap, not 100├ù.

More fundamentally, the two models split the water differently. SMEX's "outside" pool contains the somas, while MADI's "cell" pool contains nearly everything. Their rates describe different membranes. Matching conventions (HTML line 196) is necessary, but it is not enough to make the rates comparable.

**(f) Does SMEX's better transfer make it the better tissue model?**

**[EVIDENCE]** SMEX D_i sits at its 3.5 ┬╡m┬▓/ms bound in five of six fits. That is above free water at 37 ┬░C (about 3.0) and above the library's own DΓéÇ = 3. SMEX's t_ex also collapses on Connectome.

**[EXTRAPOLATION]** SMEX transfers better partly because it uses physically implausible parameters. Its advantage is predictive, not interpretive, and its parameters are no more acquisition-invariant than MADI's (Section I).

**(g) Translational lens (Worker 15 only).** **[EVIDENCE]** Correct that the project contains no pathology data. **[EXTRAPOLATION]** I agree that only protocol-matched relative change is defensible clinically. The osmotic-challenge proposal is the right first physiological test (Section V).

---

## III. Novel Extensions & Deeper Theoretical Critique

### III.1 The closed-cell library operates in the motional-narrowing regime, which explains the big rate, the transfer failure and the "window law"

**[EVIDENCE]** In `crossmodel.md` ┬ºA, the GM node (V 0.815 pL, v_i 0.91) with zero exchange gives long/short signal ratios of 1.49, 2.01 and 2.54 at b = 2300, 4250 and 6000. Taking logs and dividing by b gives 1.73, 1.64 and 1.55 ├ù 10Γü╗Γü┤ per s/mm┬▓, which is nearly linear in b.

**[EXTRAPOLATION]** Linearity in b is the fingerprint of Gaussian-phase motional narrowing. Inside a restricted cell, once ╬┤ is longer than ╧äΓéü, ln S_i Γëê ΓêÆc┬╖╬│┬▓G┬▓╬┤RΓü┤/DΓéÇ (for spheres, c = 8/175). At fixed b, ╬│┬▓G┬▓╬┤ = b/(╬┤t), so:

  **ln S_i Γê¥ ΓêÆb┬╖RΓü┤ / (DΓéÇ┬╖╬┤┬╖t)**

At fixed b, a closed cell's signal therefore *rises* steeply as t or ╬┤ increases, because the gradient amplitude G drops. Using the sphere formula at R = 5.8 ┬╡m, my hand estimate is ln-ratio Γëê 0.36 at b 4250, against 0.70 from the library. That is within 2├ù even though Voronoi cells are not spheres. This one relation accounts for four separate observations:

1. **Figure 11 (HTML 205).** Impermeable cells give a long/short ratio near 2, and the observed ratio is about 0.9. A k_io of 50ΓÇô62 sΓü╗┬╣ is needed just to cancel the model's own narrowing rise. The data contain no rise to cancel: zero-exchange SMEX gives a ratio of exactly 1.00 (`crossmodel.md` ┬ºB). Most of k_io is therefore the cost of the model's restriction physics, which matches the explainer's line 209.
2. **The transfer failure has a narrowing signature.** **[EVIDENCE]** When the CDMD cell predicts Connectome data, the residuals are +2.3 to +3.5 ╧â_m in all five short-time shells and about 0 in the four long-time shells. This holds in every floor treatment, including "none" (`P3:240ΓÇô250`). At b = 6000 the observed short-time signal is about 0.07 against 0.038 predicted, nearly double. Amplitude or TE effects scale all shells together and cannot produce a block-specific pattern. **[EXTRAPOLATION]** The Connectome short block has half CDMD's ╬┤┬╖t (66 against 131 ms┬▓). The closed cell therefore predicts twice the narrowing attenuation there, and the tissue does not show it. That is the behaviour of sticks or Gaussian compartments, whose signal does not change with timing at fixed b, not of finite closed cells.
3. **The "window law" is the wrong scaling.** If a single-protocol fit adjusts R to match a fixed observed attenuation, RΓü┤ Γê¥ DΓéÇ┬╖╬┤┬╖t, which gives **V Γê¥ (╬┤t)^{3/4}**, not the pre-registered t^{3/2}. Hand calculation: (6┬╖17.5 / 8┬╖27.5)^{3/4} = 0.575, against 0.51 for t^{3/2}. Both lie within about one grid step of the observed 0.42ΓÇô0.53. The "0.49 against 0.51" agreement is therefore not a sharp confirmation of either law. **The discriminating experiment is to vary ╬┤ at fixed ╬ö.** Under the narrowing law V Γê¥ ╬┤^{3/4}; under the window law V does not change with ╬┤; for a tissue property, nothing changes.
4. **A falsifiable account of the Springer-point mismatch.** The current analysis puts a penalty of about 389 on the original Springer point (6 pL, 0.11 million/┬╡L), and R3 says reconciling it would need an unphysical SΓéÇ. If the volume gap is a scaling effect, Springer's MADI-II protocol should have an effective t of about 27.5 ├ù (6/0.815)^{2/3} Γëê 104 ms under the window law, or ╬┤┬╖t Γëê 220 ├ù 7.36^{4/3} Γëê 3,150 ms┬▓ under the narrowing law. Clinical 3T PGSE with long ╬┤ (20ΓÇô40 ms) can land in that range. **Pulling ╬┤ and ╬ö from the MADI-II methods costs an hour** and would either explain the "unexplained" mismatch or rule out the scaling account.

### III.2 Use the fixed-b timing ratio as the primary observable, with a test of its shape

**[EVIDENCE]** Spearman correlation of k_io with (1 ΓêÆ ratio at b 4250) across all 18,819 library entries is 0.68 (`crossmodel.md:7`). MADI's rate is largely a monotone transform of this one model-free number, passed through the library's narrowing offset.

**[EVIDENCE]** The model-free series at b = 4250 (HTML line 270) declines within each scanner: Connectome 0.106 ΓåÆ 0.091 (t 11 ΓåÆ 28 ms) and CDMD 0.103 ΓåÆ 0.090 (16.3 ΓåÆ 46.3 ms). Each comparison is within one scanner, one TE and one subject.

**[EXTRAPOLATION, hand calculation, rough]** A decline at fixed high b is the signature of falling kurtosis K(t). The ratio of the two within-scanner drops, which partly cancels scanner and TE confounds, is about 1.13 (ΓêÆ0.153 / ΓêÆ0.135). Candidate time-dependence laws predict:

| Law | Predicted drop ratio |
|---|---|
| K├ñrger exchange, t_ex = 15 ms | 0.77 |
| K├ñrger exchange, long-time 1/t | 1.39 |
| K├ñrger exchange, t_ex = 3ΓÇô5 ms | 1.03ΓÇô1.17 |
| Power law t^{ΓêÆ1/2} (Novikov's 1D structural disorder) | **1.12** |

The observed 1.13 sits on the disorder-type law, or on exchange about 5ΓÇô10├ù faster than the NEXI/SMEX literature range of roughly 20ΓÇô60 ms.

This rests on two shaky assumptions. At bD Γëê 3ΓÇô4 the cumulant expansion does not converge, and KΓéÇ may differ between datasets. Treat it as a hypothesis generator, not a result.

**The proper test:** fit the shape of ln S(t) at fixed b across WAND's four times, which share one scanner and one TE. Compare power-law, K├ñrger and MADI-library curves, and repeat on the paired Connectome data. This is the specific "Novikov test" the swarm gestured at, and it needs no new data.

### III.3 Fitted density is far above histology: ╧ü is an effective quantity

**[EVIDENCE]** Fitted ╧ü ranges from 1.18 to 2.4 ├ù 10Γü╢ cells/┬╡L (`roi_model_parameters.md`).

**[EXTRAPOLATION; histology values to verify]** Human cortical neuron and glia densities together are of order 0.05ΓÇô0.1 ├ù 10Γü╢/┬╡L, since 1 ┬╡L = 1 mm┬│. MADI's ╧ü is therefore 10ΓÇô40├ù too high to be a cell count. The DΓéÇ scaling symmetry makes this worse: ╧üΓÇ▓ = ╬▒^{ΓêÆ3/2}╧ü, so a more realistic lower DΓéÇ raises ╧ü further.

At the same time, the library's membrane area per volume (about 0.5 ┬╡mΓü╗┬╣, from Γƒ¿A/VΓƒ⌐V^{1/3} Γëê 5 at V Γëê 0.8 pL) is roughly 10├ù *below* neuropil values. Neurites of about 0.3 ┬╡m diameter give S/V Γëê 13 ┬╡mΓü╗┬╣.

**Interpretation:** at t ΓëÑ 11 ms, structure finer than ΓêÜ(DΓéÇt) Γëê 6ΓÇô12 ┬╡m is averaged into an effective diffusivity, which is Novikov's coarse-graining. The library has no way to represent that averaging, because DΓéÇ = 3 inside its cells. So it tiles the neuropil into about 10 ┬╡m effective compartments and assigns all the hindrance to their walls.

The ╬▒-probe preferring ╬▒ Γëê 0.55 (DΓéÇ Γëê 1.65 ┬╡m┬▓/ms) is consistent with a coarse-grained neuropil diffusivity. However, ╬▒ is unidentified once amplitude is freed. The packing coordinate is also bound-dominated in both regimes: v_i is 0.96, near the 0.99 ceiling, at ╬▒ = 1, and 0.40ΓÇô0.49, near the 0.40 floor, at the best ╬▒ (`E_alpha_profile_sub-002.csv`). Packing should be reported as unidentified rather than as a tissue fraction.

### III.4 Packing is effectively defined by the normalisation, because the fits contain no low b

**[EVIDENCE]** The fits use short-time b 1500ΓÇô6000 and long-time b 2300ΓÇô9850 (`WINDOW_TEST_PREREGISTRATION.md:6`). Adding low-b shells moves the cortical ╬▒╠é from 0.55 to 0.75 and v_i from 0.48 to 0.69 (`E_alpha_profile_sub-002.csv`).

**[EXTRAPOLATION]** Extracellular water (D_e Γëê 0.8ΓÇô1.5 ┬╡m┬▓/ms) is almost fully attenuated by b Γëê 2400. v_i is therefore set mainly by the intercept, which depends on amplitude, CSF partial volume, IVIM and TE. That explains why amplitude treatment flips the rate verdict. The "b ΓëÑ 1000" design choice (project memory) turns packing into a nuisance parameter. Either add a low-b block or state openly that v_i is not identified.

### III.5 The confound-free window test is already in the cohort data

**[EVIDENCE]** Within CDMD (same subject, scanner and TE), forcing one parameter set across ╬ö19 and ╬ö49 adds about 15ΓÇô20 to ╧ç┬▓ at measured thermal noise, on 3 df (cortex 14.6). A stick compartment removes this in hippocampus and cerebellum but not in cortex (`FINDINGS.md:159ΓÇô162`). No worker used this.

**[EXTRAPOLATION]** Make it a nested parametric test: V(t) = VΓéÇ(t/tΓéÇ)^╬▓, and analogously k(t), fitted to the nine shells of each of the 14 subjects. Profile ╬▓ and test ╬▓ = 0 (tissue property), ╬▓ = 3/2 (window law) and ╬▓ = 3/4 with ╬┤ (narrowing law). Then repeat across WAND's four times. This replaces the confounded n=1-against-n=3 cross-scanner comparison with a 14-subject within-acquisition test, and it needs no new data.

### III.6 The missing null: a tissue with no cells at all

**[EVIDENCE]** The window null simulations use a fixed library entry plus contaminants applied identically to both protocols (`window_null_sims.py:2,43`). No null has stick-plus-exchange truth.

**[EXTRAPOLATION]** Generate SMEX/NEXI truths across t_ex 10ΓÇô60 ms, f 0.3ΓÇô0.5 and D_i 2ΓÇô3, at **both** protocols' ╬┤ and ╬ö, and fit each with MADI. If the C2/CDMD volume ratio of about 0.45ΓÇô0.55 reappears, the "window effect" is fully explained as closed-cell misspecification of a cell-free tissue. That would be a clean, publishable mechanism. The code and both libraries already exist; extend `crossmodel.md` ┬ºB to the Connectome timings.

---

## IV. Peer Reception Matrix & Required Controls

All of the following are **[EXTRAPOLATION]**: reasoned forecasts, not statements by these researchers.

| | **Novikov** | **Springer** | **Jelescu** |
|---|---|---|---|
| **Will value** | The ridge decomposition and identified sets; parameters measured against the probed window (III.1) | Explicit exchange; the candid "effective closed-cell" framing (HTML 303); the zero-exchange control showing 27ΓÇô45 sΓü╗┬╣ is not exchange | The candour about bounds (HTML 234); ridge and degeneracy analysis; pre-registration |
| **Main objection** | A Monte Carlo library at DΓéÇ = 3 cannot represent coarse-grained neuropil, and "V" is an artefact of the window. The t^{3/2} law is ad hoc; derive scaling from the regime (III.1) | k_io Γëê 85 sΓü╗┬╣ is mostly a narrowing offset, not efflux. The TE confound can't be bounded without knowing k (II.B d). The MADI-II point is dismissed without refitting his protocol and timing (III.1.4) | Inverse-crime recovery (on-grid truths, `FINDINGS.md:98`); SMEX at an unphysical D_i; ╧ü 10ΓÇô40├ù histology (III.3); n=1 CDMD comparator |
| **Decisive control** | Four-time shape test of ln S(t) at fixed b (III.2); OGSE for short-time S/V; parameter invariance across windows as the model-selection criterion | TE-varied acquisition at fixed diffusion timing; diffusionΓÇôTΓéé model with exchange; MADI-II ╬┤/╬ö refit | Off-grid, cell-free-truth recovery (III.6); 14-subject comparator; independent anchor (phantom or osmotic swelling, then histology) |
| **Likely verdict now** | "Interesting demonstration of model non-invariance; not a size estimator" | "Rate not interpretable as transmembrane exchange" | "A careful degeneracy paper; tissue claims unsupported" |

**Required controls before any tissue claim:**
1. Within-acquisition parametric window test (III.5).
2. Cell-free-truth window null (III.6).
3. Grid-continuous ratios with voxel bootstrap and all 14 CDMD subjects.
4. Discrepancy-aware likelihood using measured per-shell ╧â (thermal RMS 0.0050 against ╧â_m 0.010934).
5. A ╬┤-varied acquisition.
6. A physical anchor.

---

## V. Prioritized Next Steps

**P0 ΓÇö hours, existing files, no new Monte Carlo**
1. **Correct the explainer's record errors:**
   - Fig 10 numbers should follow the CSV: V 0.882ΓåÆ0.422, v_i 0.835ΓåÆ0.479, k 50ΓåÆ45, coarse grid disclosed.
   - Rat row: "fix valid only at b Γëñ 2500; n_eff 13.7".
   - Reconcile the 85 / 70 / 75 sΓü╗┬╣ figures.
   - Window verdict as split in II.B(b), with grid quantisation stated.
   - "The prespecified CSF check failed and was replaced after fitting" instead of "passed with a qualifying change".
   - Give the Fig 14 IQR.
   - Mark the whole-brain scores as archived.
   - Flag ╧ç┬▓ 4.4 on 2 df as not significant.
   - Mark the 6.6 sΓü╗┬╣ / 6 pL Springer values as unverified.
2. **Find the MADI-II ╬┤ and ╬ö** and test the scaling predictions in III.1.4: t Γëê 104 ms or ╬┤┬╖t Γëê 3,150 ms┬▓.
3. **Build a parameter-invariance table** of C2/CDMD ratios for every model (MADI, SMEX, NEXI, SANDIX). The data are already in `roi_model_parameters.md` and R3.

**P1 ΓÇö days, existing code and libraries**
4. **Cell-free-truth window null** (III.6). This is the highest-value single computation.
5. **Within-CDMD V(t) Γê¥ t^╬▓ test** across 14 subjects (III.5), then WAND.
6. **Narrowing check across the library's ╬┤ grid** (d5ΓÇôd8 libraries): confirm ln S Γê¥ b/(╬┤t) at k = 0, and derive the predicted V scaling.
7. **WAND fixed-b shape test** (III.2): power law against K├ñrger against MADI.
8. Grid-continuous ratios with bootstrap and the 14-subject comparator; then the discrepancy-aware refit and the D_i Γëá D_e slice that FINDINGS already ranks first.

**P2 ΓÇö weeks to months, needs the PI's decision or new data**
9. **Email Chan et al. for the paired Connectome 2.0 data.** This needs the PI's go-ahead (`PREPROCESSED_TEST_STATUS.md`, "Still open"). Ask whether OGSE and TE-varied scans exist for the same subjects.
10. **╬┤-varied acquisition at fixed ╬ö.** The rat at 9.4 T is cheapest, restricted to b Γëñ 2500 given the FSE artefacts. This decides between the narrowing law, the window law and a tissue property.
11. **Osmotic challenge in rat or ex vivo**, with known volume change. Does V track real cell swelling at all?
12. **Freeze a reproducible release:** commit the modified `madi/` files, hash the libraries, and add a figure-to-artefact manifest (Terra 04, 07, 09).

**Recommended paper framing:** *"A second diffusion time is necessary but not sufficient: identifiability, motional-narrowing compensation, and acquisition-dependent parameters in closed-cell and exchange models of grey matter."* Lead with the identifiability anatomy and the mechanism in III.1. Present fitted V, ╧ü and k_io as effective-medium encodings, with the fixed-b timing ratio as the observable that carries the information.
