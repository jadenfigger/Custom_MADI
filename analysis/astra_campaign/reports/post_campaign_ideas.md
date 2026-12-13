# When does a better measurement buy a better exchange estimate?

*A decision after the three ASTRA simulations · 12 December 2026*

**I would spend the Master's project on deciding where to add simulations to a diffusion MRI library before spending more time on the scanner.** A small forward-model error can imitate exactly the change in exchange that a protocol was designed to see. With the same signal library, that error can matter much more for one waveform than another. A useful paper would give the person building the library a way to locate those errors, fix the expensive ones first and know when further numerical work is wasted.

The clue was in the signs of the errors. In Study C, **all 20 median estimates were too high in each of the three acquisition arms**. Even the sealed standards acquired an apparent outward rate. A calculation made for this report predicts almost all of that displacement in the two arms with extra waveforms. Changing one interpolation rule, without generating a single new diffusion trajectory, roughly halved the error in a small noiseless refit. Study B supplies a stringent counterexample to any promise that this will rescue all exchange fits.

The second project is for a lab that can change its pulse sequence. **Use two mixing times to decide which filter combinations are worth measuring at all the other times.** The most interesting output would be a recipe for spending the rest of the scan, including a way to test whether the measurements one proposes to skip can actually be predicted.

## I. What changed after the campaign

The source of the eight proposals is [the original synthesis](../../astra_field_synthesis.md). I used the [49-record field corpus](../../../../docs/literature/master_distilled_field_only.md) for equations, conditions and limits. Paper links below open individual records, where QF identifies a quantitative finding and the numbered guards are the `DO_NOT_CLAIM` entries. I also checked selected work outside that collection for competing methods. The three decisions below are frozen simulation results. All new calculations are in Part II, are retrospective and leave those decisions intact.

### First agree on what the number would mean

For two equilibrated, well-mixed pools, let $f$ be the fraction inside **among the exchanging pools**. Balance requires $f k_{io}=(1-f)k_{oi}$. Then

$$
t_{ex}=\frac{1}{k_{io}+k_{oi}}=(1-f)\tau_i,\qquad \tau_i=\frac{1}{k_{io}}.
$$

Study B calls the first quantity $\tau$. MADI's $k_{io}$ and C's target are outward rates. At $f=0.35$, a 13 ms two-way time implies 20 ms one way. The approximately 4 ms reported in fixed rat cortex by Olesen is already one way. A nonexchanging soma must be removed before normalizing the fractions. FEXI's apparent exchange rate (AXR) describes recovery under a particular filter, detection, time window and plateau convention. It has no automatic place in this conversion. Rates in ms⁻¹ are multiplied by 1,000 to obtain s⁻¹. [Chan, Eq 1 and guards 1–2](../../../../docs/literature/distilled/chan_2025_nexi_500mtm_c2.md) · [Olesen, QF 3 and guards 1–2](../../../../docs/literature/distilled/olesen_2022_smex.md) · [Jallais, EQ 4](../../../../docs/literature/distilled/jallais_2026_bayesian_exchange_restriction.md) · [Kiselev–Li, EQ 6 and guards 2–5](../../../../docs/literature/distilled/kiselev_li_2026_fexi_neurons.md)

In C, the interface length is 12 µm and the interior area is 96 µm². With unit depth, equal densities and $P$ in µm/ms, the equilibrium outward rate in s⁻¹ is $1000(12/96)P=125P$. The reverse rate is $250P$. At $P=0.06$, those are 7.5 and 15 s⁻¹, with zero **net** equilibrium flux. Their sum would give 44.4 ms in a well-mixed reduction. The explicit [redistribution calculation](../C_neck_wall/reports/review01/transport.csv) departs from that reduction by as much as 0.0207 in interior concentration at 40 ms. It allows return. Neither that curve nor a first-exit lifetime was C's scoring target.

### A · What the separate curves concealed

[Reviewed report](../A_shared_clock/reports/final.md) · [Verdict](../A_shared_clock/reports/verdict.json) · [Case table](../A_shared_clock/derived/per_case.csv) · [Nulls](../A_shared_clock/derived/null_sizes.csv) · [Stress tests](../A_shared_clock/derived/secondary.csv)

**Supported.** On 36 fixed, sealed, folded tubes, nine ordered filter–detector combinations and seven delays, the joint test rejected in 73.9% of draws versus 1.7% for the multiplicity-controlled separate curves. The paired difference was 0.7215, with a 95% bootstrap interval of 0.7184–0.7245 at signal SD 0.004. The largest simultaneous null upper bound was 0.0309 against a gate of 0.08. The narrow interval describes repeated noise on that panel. Individual advantages ranged from 0.032 to 0.989.

The key constraint is physical. In one separable recovery mode, changing how hard the preparation excites it multiplies the response of **every** detector by the same factor. A bend lets water migrate between differently oriented segments. Two spatial patterns can then each make an excellent-looking recovery curve while requiring different detector weightings. The separate fits never ask whether those weightings agree. In 79.5% of draws at least one separate rate reached a bound, compared with 0.09% for the joint rate. Widening the search changed no tested rejection decisions. All primary transients were resolved.

Three details change how I would use this result.

- **The clock you can see depends on the window.** At length 96 µm and diffusivity 1 µm²/ms, joint rejection fell to 11.5%, and the median fitted rate was roughly ten times the slowest physical rate. One sealed case fitted at 10.24 s⁻¹ with the slowest mode at 1.07 s⁻¹. Predicting the interior of the withheld third preparation after anchoring its endpoints failed the matched check only about 6% of the time in that group.
- **Detection needs a stated scale.** With an orthogonal, fast added mode, joint power jumped from 25.4% at amplitude 0.04 to 99.5% at 0.08. These are particular loadings and a rate of 0.2 ms⁻¹. The [grid](../A_shared_clock/derived/sensitivity.csv) gives no universal detection limit. Doubling noise to 0.008 cut primary-style joint rejection to 26.4%. The equal-step scaling diagnostic was overwhelmed by noise.
- **A very strong positive can be technical.** Detector-dependent decay made 85.9% of genuine null draws reject. Exact correction and variance propagation brought that to 1.4% while retaining 70.0% rejection in tubes. A 50:50 length mixture gave 66.6% rejection without this decay. Unknown relaxation remains a live problem.

This sharpens [Kiselev–Li's accepted postprint, EQ 2, 4 and QF 3–5, 8](../../../../docs/literature/distilled/kiselev_li_2026_fexi_neurons.md). The same sealed simulations at 5, 10 and 20 ms gave roughly 200 ms with a fixed plateau and 12–15 ms with a free one. Three observations for three free parameters offer little test of shape. Their permeability comparison also changed extracellular conditions. A offers a different source of information, the relationships **between** curves. It used instantaneous filters and linear real signals. Converting a log ratio to an ADC and then applying the same rank test would change the mathematics.

### B · An accurate forward solution can leave the inverse problem almost untouched

[Reviewed report](../B_solver_audit/reports/review_r02_v1/final.md) · [Decision](../B_solver_audit/reports/review_r02_v1/decision.json) · [Arm losses](../B_solver_audit/reports/review_r02_v1/tables/arm_summary_recomputed.csv) · [Bounds](../B_solver_audit/reports/review_r02_v1/tables/bound_occupancy_by_parameter.csv) · [Adverse truths](../B_solver_audit/reports/review_r02_v1/tables/least_favourable_cases.csv)

**The proposed narrow-pulse advantage was contradicted.** At SNR 50 the converged finite-pulse loss minus narrow-pulse loss was −0.00692, 95% interval −0.01331 to −0.00159, inside the prespecified ±0.02 equivalence band. The loss was capped absolute log error in two-way time. A negative sign favors the finite-pulse arm. All fits resolved, all nine production sentinels passed, and the 48-start and wider-support audits did not reverse the comparison.

The 128 truths used isotropically distributed sticks and an extracellular pool, known baseline, equal relaxation and Gaussian noise. Eight shells were sampled at separations 19 and 49 ms with 8 ms pulses. The distinction between solving the equations and recovering their parameters is unusually clear.

| Arm | Maximum signal discrepancy, training and holdout | Mean noiseless loss | Mean loss at SNR 50 |
|---|---:|---:|---:|
| Narrow pulse, N | 0.0034 | 0.0273 | 1.0987 |
| Coarse finite pulse, F2 | 0.0029 | 0.0490 | 1.0780 |
| Finer finite pulse, F8 | 0.00019 | 0.00343 | 1.0909 |
| Converged finite pulse, F★ | 0.00000015 | 0.00000267 | 1.0918 |

F2 did slightly **better** on noisy loss than both N and F★. The proposed mechanism in which coarse discretization creates an advantage for N failed. Bias interacting with noise and constraints is plausible. The experiment did not separate those contributions. For T116, N had the worst noiseless N error but beat F★ by 0.102 on mean noisy loss. On T036 the contrast went the other way by about 0.24.

For F★ at SNR 50, 61.8% hit some bound, 22.6% hit a time bound and 24.6% hit the **lower** neurite diffusivity bound. About 24% of fits in each arm had a distinct near-tie within one χ² unit. On the 16-truth audit, wider bounds moved time estimates in 58% of fits and worsened loss. More starts made comparatively little difference. Even SNR 100 left F★ loss at 0.726. Yet prediction at 34 ms with 4 and 12 ms pulses cost about 0.367 noise SD in RMSE across arms at SNR 50. A 70:30 mixture gave about 0.358 SD even though it had no single true time. **A new timing can be easy to interpolate and almost useless for adjudicating a parameter.**

This narrows the dispute raised by [Mezzano, EQ 5, QF 5, 7, 9–10 and guard 2](../../../../docs/literature/distilled/mezzano_2026_cdmd_gm_benchmark.md). That benchmark reported better recovery by NEXI on SMEX simulations and proposed a numerical explanation. B tested one mechanism independently. It cannot diagnose the published implementation. [Chan, QF 2–5 and guards 4–5](../../../../docs/literature/distilled/chan_2025_nexi_500mtm_c2.md) found a diffusivity ceiling in six regional fits and a paired protocol time ratio that changed from 2.67 to 1.54 when processing changed. B's lower-bound pileup cautions against treating every bound hit as the same failure. B omitted soma restriction, reconstruction differences and variable relaxation.

There is an instructive exception to easy prediction. In Mezzano's data, extrapolating SANDI from 19 to 49 ms predicted the **wrong sign** of signal change. That is a useful failure. A holdout should force competing explanations to disagree by more than repeat noise. [Olesen's rival soma assignments, QF 4 and guard 6](../../../../docs/literature/distilled/olesen_2022_smex.md), near 7 and 13 µm in fixed rat cortex, remain a better target for this strategy than a general solver contest.

### C · The most revealing comparator was a repeat

[Reviewed report](../C_neck_wall/reports/review01/final.md) · [Decision](../C_neck_wall/reports/review01/decision.json) · [All panels](../C_neck_wall/reports/review01/summary.csv) · [Cases](../C_neck_wall/reports/review01/cases.csv) · [Calibration](../C_neck_wall/reports/review01/calibration.csv)

**Inconclusive.** In a 2D box, the internal slit changed width while membrane area and inside/outside volumes stayed fixed. Even the sealed geometry included external water. All designs used 20 shots of 80 ms each. Twelve double diffusion encoding (DDE) observations were common. D repeated the extreme gaps. AA used two copies of four A measurements. AB replaced the second copy with B, which had the same power spectrum as A.

| What changed | Mean absolute outward-rate error, s⁻¹ | What one can attribute |
|---|---:|---|
| D | 0.81721 | Reference allocation |
| AA | 0.38728 | Most of the improvement was already available with A alone plus the common DDE |
| AB | 0.37567 | Replacing the second A saved 0.01161 s⁻¹ on average |

AB gained 54.03% over D (paired 97.5% interval 53.52–54.52%) and 3.00% over AA (1.97–4.01%). It beat AA in 16 of 20 case means. In case 18, at a true 7.5 s⁻¹, AA was better, 0.777 versus 0.799 s⁻¹ error. The incremental benefit disappeared into uncertainty at SD 0.01 (−3.38% to +3.31%). The benefit over D remained about 44%. Shifting the slit retained both average gains. In primary fits, width-bound hits fell from 2,785 in D to 82 in AA and 54 in AB out of 20,000 each. The respective upper-permeability hits were 310, zero and zero. The new family appears to constrain nuisance geometry. These counts alone cannot assign the cause.

All eight designated high-permeability cases gave 1,000/1,000 AB positives each. The pooled sealed rate of 3.3% obscures the decision. At diffusivity 1.25 µm²/ms the two sealed widths gave 53 and 39 positives per 1,000 with simultaneous intervals 3.61–7.72% and 2.49–6.06%. Both straddle 5%. The other two passed. Even denser width sampling left the largest upper bound at 5.70%. All eight panels were inconclusive. There were no primary fit failures and one penalized D failure in the negative numerical shift panel. More draws could narrow the intervals without moving a systematic offset.

The physics control worked. [Spectral and noise controls](../C_neck_wall/reports/review01/null.csv) and [low-weighting coefficients](../C_neck_wall/reports/review01/coefficients.csv) show near-zero linear contrast in log A minus log B and a surviving quadratic term even when sealed. The largest sealed absolute difference, 0.01621, was well outside the illustrative noise-only band of about ±0.007. A matched spectrum removes stationary Gaussian second-order differences. Higher-order correlations still carry geometry. A chosen contrast can be physically real, easily detected and almost redundant given the rest of the protocol.

That distinction matters for [ResEx, human study EQ 5, QF 6–8 and guards 5–6](../../../../docs/literature/distilled/chakwizira_2023_fwf_human_brain_neuroimage.md). Matching a scalar restriction weighting is weaker than C's full spectral match. The [spine DDE preprint, QF 3–5 and guards 1, 3, 5–6](../../../../docs/literature/distilled/chakwizira_2026_spines_dde_fwf.md) reported promising separation with transient multi-Gaussian exchange modelling (tMGE) in its virtual extracellular model, with instability at fast exchange. That is a genuine competitor to beat. C did not compare against optimized tMGE. Separately, [Şimşek, QF 5 and guard 1](../../../../docs/literature/distilled/simsek_2026_spines_sde.md) obtained apparent NEXI times of 10–100 ms with 3 ms pulses on impermeable spiny processes plus external signal. Wider pulses attenuated the apparent rate. That is direct single-encoding simulation evidence, independent of FEXI.

### Which prior proposals survive?

| Original direction | Decision now |
|---|---|
| 1 · Shared recovery | Keep the cross-filter prediction. Split the question of how many patterns are visible from whether their time course is exponential. Project 2 does the first cheaply. |
| 2 · Neck versus wall | Retire the large headline gain as an argument for a matched pair. Preserve AA as the control and test whether the small incremental benefit survives a better library. |
| 3 · Area and recovery | Reserve for a phantom with independent transport. C held exchanging area fixed while reflecting length changed. Early surface sensitivity can therefore change at fixed imposed efflux. [Mitra et al., QF 1 and guards 1–2](../../../../docs/literature/distilled/mitra_1993_prb_short_time_diffusion.md) derive a single-pore narrow-pulse result, so their 3D coefficient cannot simply be applied to this 2D slit. |
| 4 · Cortical ordering | Keep the full anatomical denominator. Defer a threshold-prevalence paper until bounds actually exclude reversed orderings. B gives little reason to expect narrow intervals from two separations. |
| 5 · Rival anatomies | Promote the experimental criterion. Ask which acquisition rules out a whole rival branch after refitting and allowing simulation error. A third time in the middle need not do it. |
| 6 · Osmotic rescue | Keep as a collaborator-led perturbation. The [Williamson preprint, EQ 7, QF 4 and guards 1, 4–5](../../../../docs/literature/distilled/williamson_2025_passive_bilayer_exchange.md) motivates predicting amplitudes during continued pump inhibition. None of A–C tested metabolism. |
| 7 · Connected-domain count | Defer the general theorem. C never closed its internal slit to zero. For MADI, first establish whether density changes can be distinguished from volume changes in the actual library. |
| 8 · Reciprocal order | Keep reversed blocks as a technical control. Directional exchange at equilibrium in C had zero net current. No campaign experiment established active circulation. |

Two practical limits on this ranking come from the corpus. [Dong, QF 7 and guard 1](../../../../docs/literature/distilled/dong_2025_sandix_high_gradient.md) excluded times below 15 ms by construction and found limited benefit from simply adding more times in its sensitivity sweep. [Jallais, QF 5–6 and guards 1, 5](../../../../docs/literature/distilled/jallais_2026_bayesian_exchange_restriction.md) retained just 40.85% of NEXI and 26.73% of SANDIX voxels at the strict uncertainty threshold. Their retained 5.51 and 7.24 ms means describe selection on prior-normalized width. Neither result estimates how much cortex is fast. And [Schlegel, QF 6 and guard 4](../../../../docs/literature/distilled/schlegel_2026_madi_rat_glioma.md) reported a slope of 1.73 and $R^2=0.40$ comparing MADI density with glioma histology across differently summarized regions. Improving a library cannot by itself calibrate the biological label.

## II. Two papers worth a first experiment

### 1. Which simulation errors look like exchange?

**My bet for the Master's project.** Give a researcher with a simulation dictionary a ranked list of where another expensive forward calculation would most improve a specified measurement. In a protocol comparison, show whether the expected benefit of changing the acquisition exceeds what could be gained by improving the dictionary on the existing protocol. This is useful before scanning anyone.

A forward error has a direction across measurements. Suppose every candidate in a library is slightly too bright in the same way a lower permeability would make it bright. The fit increases permeability, removes much of the discrepancy and can finish with a reasonable residual. The opposite can happen too. A much larger error may be absorbed by a change in diffusivity with little effect on permeability. A rule such as “make each echo accurate to a tenth of the noise” cannot distinguish these cases.

#### A calculation one can do before a noisy fit

At a known test point between library nodes, subtract the library prediction from a higher-fidelity signal. Call the difference $e$. Divide both $e$ and the local signal derivatives by the noise SD, or whiten them with the measured covariance. Let $j$ be the derivative for the target and let $H$ contain derivatives for adjustments the fit is allowed to make, such as width and diffusivity. Remove from $j$ the component reproducible by those adjustments, leaving $q=(I-HH^+)j$, where the plus denotes a pseudoinverse. Then

$$
\widehat{\Delta\theta}=\frac{q^\top e}{q^\top q},\qquad
s_{\mathrm{local}}=\frac{1}{\|q\|},\qquad
z_{\mathrm{bias}}=\frac{\widehat{\Delta\theta}}{s_{\mathrm{local}}}.
$$

The first number predicts the signed displacement of the fitted target. The second is a local noise scale under the stated whitening. Their ratio asks how large the systematic displacement is in units of random uncertainty. This is ordinary linearized least squares. The proposed contribution is to **use it to make and verify a spending decision**.

Use full refits whenever $q$ is nearly zero, the proposed step crosses a bound or interpolation cell, or distinct fitting branches survive. At a sealed face the signed calculation is the unconstrained tendency. The actual fit cannot move to negative permeability. A good implementation would show where the approximation breaks and route those cases to a more expensive check. At a real voxel the reference signal at truth is unknown. This is a design-time tool for known standards and simulation points.

#### New evidence from the saved returns

**Exploratory, after inspecting the outcomes.** I reconstructed C's 54-node library and reproduced the stored [20-channel mismatch](../C_neck_wall/reports/review01/mismatch.csv) at all 20 primary points. The four [refinement checks](../C_neck_wall/reports/review01/refinement.csv) had shown maximum echo changes of $2.63\times10^{-5}$ or less. In contrast, the across-channel and across-case RMS difference between the interpolated library and refined truth was 0.00498, nearly twice the primary SD. That comparison contains both discretization and interpolation. The refinement checks alone cannot certify the estimator between nodes.

I projected this discrepancy onto the outward rate after allowing slit width and diffusivity to change. The table compares the predicted systematic shift with the **signed displacement of the median** in the original noisy fits, in s⁻¹. The comparison assumes that the noise contributes little median shift locally. No regression coefficients were trained on the medians.

| AB case | Imposed rate | Predicted shift | Observed median minus truth |
|---|---:|---:|---:|
| 0, sealed, lower diffusivity | 0 | +0.343 | +0.344 |
| 1, sealed, higher diffusivity | 0 | +0.170 | +0.168 |
| 10, sealed, lower diffusivity | 0 | +0.377 | +0.378 |
| 11, sealed, higher diffusivity | 0 | +0.161 | +0.173 |
| 18, largest AB error | 7.5 | +0.768 | +0.810 |

Across all 20 AB cases the mean absolute discrepancy between predicted and observed shifts was **0.0084 s⁻¹**. The Spearman correlation with absolute median error was 0.994 for the projected magnitude versus 0.765 for raw signal RMS. On the shifted slit the corresponding values were 0.955 versus 0.722. The shifted slit reuses the parameter grid and was already seen in the reviewed report. It is a stress test, not an independent validation. For D, the mean discrepancy was a much worse 0.112 s⁻¹ even though rank correlation was 0.995. Good ranking does not guarantee accurate correction.

There is a useful link to C's inconclusive gate. Locally, at a sealed boundary with only one free positive direction, the improvement in χ² is approximately $\max(0,Z+z_{\mathrm{bias}})^2$ for standard normal $Z$. At the frozen AB cutoff of 13.07274 this gives the following check.

| Sealed case | Predicted shift in local SDs | Approximate false calls | Observed false calls |
|---|---:|---:|---:|
| 0 | 1.93 | 4.60% | 5.3% |
| 1 | 1.51 | 1.78% | 2.1% |
| 10 | 1.93 | 4.57% | 3.9% |
| 11 | 1.35 | 1.17% | 1.9% |

The calculation identifies both troublesome cases, but it puts case 0 on the wrong side of 5%. That is precisely why I would use it to decide **where to test**, never to declare that a specificity criterion passed. The cutoff was estimated separately on other sealed substrates. A new decoder needs its own calibration.

**A cheap intervention.** C has intrinsic diffusivity nodes at 1, 1.5 and 2 µm²/ms. I replaced piecewise linear interpolation on that axis alone with the unique quadratic through those same three samples for each channel. Width and permeability stayed piecewise linear. I then fitted the stored noiseless signals in each arm using the same bounded three-start procedure for both interpolants. Starts were the nearest three signal nodes, without using true parameters. This is a diagnostic fit, less exhaustive than the signed production analysis.

| Off-grid panel and interpolant | D MAE | AA MAE | AB MAE |
|---|---:|---:|---:|
| Original slit, linear | 0.914 | 0.382 | 0.367 |
| Original slit, quadratic in diffusivity | 0.407 | 0.175 | 0.170 |
| Shifted slit, linear | 0.847 | 0.284 | 0.275 |
| Shifted slit, quadratic in diffusivity | 0.398 | 0.133 | 0.127 |

All entries are noiseless outward-rate errors in s⁻¹. Read across the first row and the extra B waveform saves about 0.015. Read down the AB column and the interpolation change saves about 0.198. The large advantage of including A over repeated DDE survives. The small extra advantage of B deserves a new noisy comparison. The quadratic still assigned about 0.18 and 0.20 s⁻¹ to the two lower-diffusivity sealed cases. It can overshoot between nodes. I tried several interpolation choices after seeing C, including log-signal variants. This table demonstrates leverage at fixed library size. It neither establishes the best interpolant nor revises C's verdict.

**A hard limit from B.** I repeated the projection on B's 128 known truths using the [training grid and signed estimators](../B_solver_audit/work/r02/src/bsolver/estimators.py), the independent reference echoes and the derivative with respect to $\log t_{ex}$. The table shows Spearman correlations across truths with [observed absolute log losses](../B_solver_audit/reports/review_r02_v1/tables/per_truth_contrasts.csv). Each noisy loss averages 16 draws.

| Approximation | Echo RMS vs noiseless loss | Absolute projection vs noiseless loss | Absolute projection vs SNR 50 loss |
|---|---:|---:|---:|
| N | −0.308 | 0.908 | −0.073 |
| F2 | 0.280 | 0.941 | 0.240 |
| F8 | 0.263 | 1.000 rounded | 0.246 |

An engineer targeting the largest raw signal errors for N could prioritize the wrong cases. An engineer promising better SNR 50 estimates on the strength of the middle column would also be wrong. When systematic error is small compared with random spread, competing minima or bounds, stop refining the propagator. Test a new measurement against the admissible alternatives. If every measurement within budget predicts nearly the same signal for them, report the unresolved range.

#### What would earn a paper

A practical implementation would take a protocol, noise covariance, fitting bounds, target and simulation budget. At sparse off-grid probes it would output the signed shift in physical units, the local noise scale, rival fits and a ranked list of cells and axes to refine. It would use cheap curvature estimates from neighboring nodes to **nominate** points, purchase a small number of independent reference signals to check the nominations, then rerank. Charge those probes to the budget.

A concrete first rule is available on a regular grid. At the midpoint of a cell of width $h$ along one axis, the error of a linear interpolant (true minus interpolated) is approximately $-h^2 S''/8$ for a smooth signal $S$. Estimate the curvature separately in each channel from neighboring nodes. Pass that vector through the projection above. Halving the spacing reduces the leading term by a factor of four at the **new** midpoints. Rank candidate splits by the predicted reduction in absolute target error per added simulation, recomputing the full vector with the other axes left in place. Errors along two axes can cancel, so refining just one can make the answer worse. Where second differences change sign abruptly or a new branch appears, spend a probe before trusting that ranking.

This prospective rule is a physical bet on smooth local responses. The retrospective calculation used the expensive reference at every test point. Repeating that shortcut in the budget comparison would make the claimed saving meaningless.

For a decision at zero, prioritize the worst positive standardized shift in sealed standards and require high-rate sensitivity. For continuous estimation prioritize absolute physical displacement. For protocol choice compare estimates after equal numerical budgets, and test ranking stability after refinement. When averaging $n$ independent repeats, a fixed displacement stays put while local noise falls as $1/\sqrt n$. The same defect becomes $\sqrt n$ times more conspicuous in noise units. This predicts a crossover where another average chiefly increases confidence in a displaced answer. It does **not** predict a monotonic false-call curve if cutoffs are recalibrated at each SNR.

**Where the novelty has to be.** [Error propagation in quantitative MRI](https://doi.org/10.1002/mrm.26713), [interpolated MR dictionaries](https://cds.ismrm.org/protected/18MProceedings/PDFfiles/4268.html) and [simulation-based dMRI fingerprinting](https://pmc.ncbi.nlm.nih.gov/articles/PMC6230496/) are established. [Villarreal Haro and colleagues' preprint](https://arxiv.org/abs/2609.38922) already separates extrapolation, local mismatch and degeneracy in a voxel reliability score. [Farooq and Lenglet, QF 9 and guard 1](../../../../docs/literature/distilled/farooq_lenglet_2026_dmri_design.md) optimize acquisition under a model, and the [POLAR preprint](https://arxiv.org/abs/2610.28099) goes directly after noisy fitted recovery, including NEXI and CEXI. The gap worth testing is narrower. **Can we predict which numerical errors will masquerade as positive exchange on unseen sealed controls, and use fewer reference solves to prevent them while preserving sensitivity?** A correlation plot or an improved spline alone falls short.

For MADI this matters because [Springer Part II, QF 1 and guards 1–3](../../../../docs/literature/distilled/springer_2023_madi_part2.md) describes over 14,000 entries but only 20 intracellular volume fractions and none strictly between zero and 0.5. A large entry count need not cover the direction that matters. On a discrete matcher, withhold entries and measure actual changes in the winning matches, including distant ties. Derivative scores require a meaningful continuous surrogate. Never interpolate across an excluded physical region to make the derivative exist. For a cell-averaged target, preserve the averaging convention in [Part I, guard 3](../../../../docs/literature/distilled/springer_2023_madi_part1.md). A mean of area-to-volume ratios generally differs from the ratio of means.

**The single bet that could sink it.** A few inexpensive probes must predict *which unseen cells will benefit from refinement*. The retrospective projection has access to truth. It has not earned that forecasting ability.

**The next small experiment.** Use the existing seven-width C grid as a development exercise. Hide complete intermediate widths, compute priorities from the remaining nodes, then reveal an equal number of whole signal vectors under three rules, uniform spacing, largest echo interpolation error estimated by cross-validation, and largest predicted outward-rate shift. Compare on still-hidden widths and charge every reference call. Width-only success cannot verify the diffusivity result. For a cheap independent test in three dimensions, create a small finite-pulse B dictionary with deliberately omitted diffusivity planes and use independent reference evaluations at fresh points. Lock priorities before revealing them. Compare to direct noiseless refitting of the same sparse probes, a strong simple baseline.

The decisive endpoint is lower worst-group error on untouched points per reference solve, followed by independently calibrated sealed calls and high-rate sensitivity in an exchange phantom or a small fresh slit panel. If a fixed quadratic or uniform refinement does as well at equal cost, use that simpler rule and drop the adaptive method. If refinement changes a protocol ranking only under implausibly low noise, the claim belongs in simulator validation. I would make that decision before commissioning a new campaign.

### 2. Can two delays tell us which filter combinations to keep?

**The instrument-facing alternative.** A lab planning multi-filter FEXI or diffusion exchange spectroscopy (DEXSY) could measure a small crossed set of filters at the earliest and latest usable delays. The readout is whether the change can be described by one preparation pattern times one detector pattern. It needs neither a fitted rate nor an estimate of the infinite-time plateau.

Let $M_{ij}(t)$ be the signed linear echo for preparation $i$ and detector $j$ after correction for known gain. Use three of each. Under $M(t)=C+uv^\top h(t)$ the **difference** $B=M(t_1)-M(t_2)$ has rank at most one, for any function $h$. All static channel offsets cancel. Two exponentials with identical loadings can pass. Two independent loadings with exactly the same rate can fail. A zero difference says nothing about the number of states. These edge cases distinguish this question from A's stricter shared-exponential test.

A useful adjustment to the earlier reasoning is that finite filters alone do not destroy the factorization. Let $a_i$ be the state after any fixed linear preparation and $d_j^\top$ the detector functional. In a closed two-state system with conserved mass and one decaying mode, the mixing propagator is $\Pi+e^{-kt}r\ell^\top$. Therefore

$$
M_{ij}(t)=d_j^\top\Pi a_i + (d_j^\top r)(\ell^\top a_i)e^{-kt}.
$$

The preparation and detection operators need never commute. This deduction is conditional on the **state entering the gap** and fixed blocks. Finite blocks can leave rich spatial structure, and crusher gradients can make the gap itself an encoding. Pool-dependent relaxation can turn the stationary component into a second decay. Averaging over differently oriented domains can sum nonparallel loadings even at one common rate. A positive result concerns the observable pattern in the voxel. It does not count chemical pools, microscopic lifetimes or membranes.

#### A two-delay calculation on A

With independent Gaussian channel noise of known SD $\sigma$ at both delays, divide the difference by $\sqrt2\sigma$. If its singular values are $s_1\ge s_2\ge s_3$, reject rank at most one when $s_2^2+s_3^2>9.488$, the 95th percentile of $\chi^2_4$.

Why this conservative cutoff works is short enough to check. Rotate columns so the true signal occupies only the first column. Independent spherical Gaussian noise keeps its distribution. Use the observed first column as a trial direction and project the remaining two columns onto it. Each has two independent residual noise components conditional on that first column. Their squared total has the stated law. The best rank-one fit has no larger residual. This also covers a zero signal. It is a bound, not an assertion that every fitted residual follows exactly that law.

**New retrospective result.** I took only 4 and 164 ms from A's stored noisy observations, with the original ordered pairs. That is 18 signal values instead of 63, before any reference scans. No time constant was fitted.

| Panel | Two-delay rejections | Frozen A joint rejection for context |
|---|---:|---:|
| Primary sealed tubes | 31,643 / 36,000 (87.9%) | 73.9% |
| Long, slow subset | 49.9% | 11.5% |
| Independent null draws | 597 / 14,000 (4.26%) | 0.6–2.1% by stratum |
| Tubes, SD 0.008 | 4,766 / 9,000 (53.0%) | 26.4% |
| Length mixtures | 7,563 / 9,000 (84.0%) | 66.6% |
| Nulls, uncorrected detector decay | 1,510 / 1,750 (86.3%) | 85.9% |
| Nulls, exactly corrected | 71 / 1,750 (4.06%) | 1.4% |

The targeted statistic discards noise from intermediate times and concentrates on the change in loadings. Its worst ordinary null stratum was 5.5% empirically. It also uses more of the nominal false-positive allowance than A's conservative omnibus test. The endpoints were selected after seeing A, the null hypotheses differ and the actual scan time has never been measured. **These data do not establish superior power at equal size or a scan-time saving.** The relaxation rows are an immediate veto on uncorrected use.

#### What the operator would do with the answer

If the change is strong and compatible with one pattern, use a well-measured pivot $(p,q)$. At additional times measure its row and column, five of the nine combinations. For a difference from the same reference delay, the one-pattern prediction is

$$
B_{ij}(t)=B_{iq}(t) B_{pj}(t)/B_{pq}(t).
$$

This identity explains the design. In analysis use a joint noise-weighted fit with shared-reference covariance and a pivot chosen on independent data. Do not divide by a noisy near-zero echo difference. Buy at least one withheld off-cross measurement at an intermediate time where a rival mode predicts the largest deviation. Score prediction error against a prespecified tolerance from repeats. Endpoint agreement alone cannot guarantee intermediate agreement. If the pilot rejects or the withheld prediction fails, keep the full grid and direct the next measurements toward the second pattern. If even the leading change is too weak, change the filter or delay window before trying to estimate a rate.

For seven delays the accounting starts at $18+5\times5=43$ ordered measurements versus 63. One check at each additional delay brings it to 48. Count reference scans, relaxation measurements, repeats and selection data on both sides. A reciprocal symmetric protocol may already need only six unique pairs per time. Compare against that cheaper baseline where justified. The publishable endpoint is **accurate held-out echoes per minute**, including the cases where the method declines to compress. A requirement to preserve parameter changes on off-bound standards would come before any claim about preserving parameter accuracy. [Uhl, QF 3, 5 and guard 3](../../../../docs/literature/distilled/uhl_2025_reduced_nexi_c2.md) illustrates why a small scan–rescan variation can accompany repeated diffusivity saturation.

Multi-direction FEXI already exists. [Human white-matter data](https://pubmed.ncbi.nlm.nih.gov/38525601/) show orientation-dependent AXR and even changes of filter-efficiency sign. [Rapid DEXSY](https://pmc.ncbi.nlm.nih.gov/articles/PMC10104504/) already exploits curvature in the acquisition domain, [FEXI design](https://doi.org/10.1002/mrm.26195) already optimizes rate precision, and [TEXI](https://pmc.ncbi.nlm.nih.gov/articles/PMC12005830/) deals explicitly with crushers and changing restriction weighting. [Statistical rank testing](https://repub.eur.nl/pub/1681) has a long history. The opportunity is a **prospective decision about which cross-measurements may be omitted, tested on the echoes omitted**, with a safe way to decline. A test applied to existing curves alone is too little.

[QTI, QF 1 and guard 1](../../../../docs/literature/distilled/westin_nilsson_2016_qti.md) motivates testing tensor shape against changing only direction, since linear encoding misses some static tensor covariance. Its static Gaussian tensor-distribution assumptions cannot validate exchange dynamics. If using a fast spin-echo readout, keep echo ordering fixed and repeat a sealed interface with reversed ordering and a single-echo reference. [Zhou, QF 2–3 and guard 1](../../../../docs/literature/distilled/zhou_1993_fse_ringing_blurring.md) addresses amplitude weighting across spatial frequencies, while [Lee–Hargreaves, QF 4](../../../../docs/literature/distilled/lee_hargreaves_2022_dw_fse_phase.md) shows reconstruction-dependent noise amplification. Neither is evidence for an artifact in cortical EPI.

**The single bet that could sink it.** After realistic relaxation and reference uncertainty, a sufficiently large fraction of preparations must have a transferable dominant pattern. The high rejection fraction in A may mean that very few can be compressed. A useful screen must demonstrate both successful savings and correct refusals.

**First test.** Make one finite-block two-state control with unequal pool relaxation, one static orientation mixture and one bent tube. Keep blocks fixed, model crushers explicitly, compare noiseless and noisy reference correction, and reserve an intermediate delay. Inject an extra pattern that is invisible to the endpoint difference but appears in the middle. Compare the adaptive row-and-column scan with equal-time fixed sparse and full acquisitions under matched null calibration. If the checks consume the savings or the extra pattern passes despite a consequential prediction error, drop compression. A conventional single-filter FEXI dataset cannot supply the missing rows retrospectively.

## Decision and reproducibility

I would start with the library project. It already has a same-budget intervention, a reason it works, an adverse case where numerical accuracy buys little, and a decisive low-cost test against simpler alternatives. It is also feasible without access to programmable scanner hardware. The second project has the greater acquisition upside if a collaborator can deliver independent filter and detector control. Its decisive question is how often the scan can actually be shortened.

The original structural diagnosis survives. Water can lose memory without crossing a membrane, and two mechanisms with the same reduced propagator and observations remain indistinguishable. The practical advance is to ask a different question before interpreting a rate. **Which changes in the echoes would this analysis mistake for the effect we care about, and what is the least expensive way to tell them apart?**

[check_ideas.py](check_ideas.py) reproduces the new numerical tables from the local A, B and C returns. Run `python -B check_ideas.py` from this report's folder with NumPy and SciPy in the campaign environment. It prints summaries and writes no study files. It uses A's saved noisy signals, B's independent cached references and analytic Jacobians, and C's real channels 0–19 and training vectors. For C the three derivative columns use forward steps of $10^{-6}$ in each native coordinate, including the right derivative at zero permeability. Detector compensation in A divides each column by its known gain at each time and scales its difference by the propagated SD. Arbitrary correlated noise would require new calibration.

The calculations use known simulation points, no new production runs, no human data and no prospective holdout. The cited external comparisons are targeted checks for overlap. They do not establish priority. The original [A verdict](../A_shared_clock/reports/verdict.json), [B driver verdict](../B_solver_audit/reports/review_r02_v1/generated_by_driver/verdict.json) and [C returned results](../C_neck_wall/work/r01/reports/return01/results.json) remain the record of the campaign.
