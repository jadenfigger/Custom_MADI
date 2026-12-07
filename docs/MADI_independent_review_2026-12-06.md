# What can a precise MADI fit tell us about a cell?

**Independent scientific review and reanalysis · 6 December 2026**

## Editorial decision

**Pursue a methods paper. Revise the claim before submission.** The project has evidence that adding a diffusion time makes some closed-cell parameters much easier to distinguish. It also has counterexamples in which the inferred volume or efflux has no corresponding physical meaning. It has yet to show that human cortex violates *every* plausible closed-cell model, that neurites explain the human discrepancy, or that a five-parameter replacement measures soma size or membrane permeability.

The most interesting observation is the combination of **a small, reproducible signal contrast, a large change in inferred size, and very different behavior within and across acquisitions**. A poor prediction from one fitted parameter set can have two causes. The source scan may permit many equally good answers. Alternatively, even the best compromise may be unable to explain both scans. The paper should separate those possibilities before interpreting a fitted quantity biologically.

My starting point was the [original synthesis](critical_review_and_synthesis_2026-12-05.md). I inspected its underlying artifacts, searched the literature and recomputed the fixed-amplitude transfer and phantom results before consulting the [evidence audit](MADI_paper_proposal_and_evidence_audit_2026-12-05.md) and [unified plan](unified_master_synthesis_and_paper_plan_2026-12-05.md). Their proposed checks motivated the subsequent compatibility, rescan and regional analyses. The section on disagreements below identifies what each record got right. The earlier audit deserves credit for the convexity contrast and matched posterior predictions.

### The claim worth testing

[Springer et al., MADI II, p. 14](https://doi.org/10.1002/nbm.4782) proposed that the measurement may effectively integrate the volume of a cell body and its processes for many cells. They acknowledged large neurons as potential exceptions and discussed absolute error. The proposal was not a theorem. Their derivation in [MADI I and supplement](https://doi.org/10.1002/nbm.4781) links efflux to permeability and geometry. If the fitted geometry is a local confinement scale, its conversion to whole-cell efflux or metabolic activity needs independent justification.

**Proposed question.** When does a cell volume precisely estimated by an exchanging Voronoi library describe the full cell, and when does it describe the length scales accessible to water during the acquisition?

**Proposed title.** *Diffusion timing and the limits of whole-cell interpretation in gray-matter diffusion MRI*

Distinguish five claims in every figure. Precision means a narrow range of answers given the model. Repeatability means similar answers on a repeat scan. Prediction means a source-only fit anticipates new measurements. Compatibility means at least one parameter set describes both sets adequately. Accuracy means agreement with independent truth about the specified physical quantity. None guarantees the next. A joint fit tests compatibility and has already seen the target.

## What I found in the saved measurements

![Four checks on measurement, prediction and parameter sensitivity](../analysis/independent_review_2026_12_06/evidence.png)

Panel A pairs scans from the same participant. B shows the smallest tolerance that allows one common parameter set. The within-participant split uses five and four shells. The cross-dataset split uses nine and nine, different tissue selections and different people. The columns are distinct experiments. C uses absolute error, which permits comparison to copying measured shells. D changes only the size prior. Points and lines across datasets are dependent comparisons, without population error bars.

### 1. A cortical signal feature survives rescanning

CDMD has rectangular-pulse nominal duration $\delta=8$ ms, separations $\Delta=19,49$ ms, and TE 77 ms. The nine fitted shells have different b-values at the two times. A ratio at $b=4250$ s/mm² requires estimating the missing short-time point. The earlier audit found a useful alternative.

If both times lie on the **same convex signal curve** $S(b)$, the secant slope from 4250 to 4750 cannot exceed the slope from 4750 to 6000. Rearranging gives

$$C=S_{49}(4250)-1.4S_{19}(4750)+0.4S_{19}(6000)\ge0.$$

Positive mixtures of fixed Gaussian attenuations satisfy this condition because $S''(b)=\sum w_j D_j^2 e^{-bD_j}\ge0$. Common spatial means preserve the inequality. Separate shellwise medians need not. A negative result rejects the *joint* assumptions of one shared curve, convexity and consistent measurement. Nonconvex restriction, timing dependence, calibration or direction sampling can each matter. A positive result is inconclusive.

| Regional mean, real reconstruction | Median $C$ in units of baseline | Participants with $C<0$ |
|---|---:|---:|
| Cortex, first scan | −0.00421 | 14/14 |
| Cortex, rescan | −0.00336 | 7/7 |
| Cerebral white matter, first scan | +0.00263 | 3/14 |
| Cerebral white matter, rescan | +0.00371 | 0/7 |

**New check.** All seven rescanned participants retained a negative cortical contrast. Six moved closer to zero. Median paired change was +0.00204 of baseline. Uncorrected and Rician-corrected magnitude first-scan means also gave 14/14 negative signs, with respective medians −0.00293 and −0.00373. These are reconstructions and repeats of the same participants. The real first-session cortical means from the two archives reproduce one another.

**What to print.** State that the sign repeats. Report its small size and the paired change. The original audit estimates that a median 5.37% relative increase of the long-time high-b signal alone would erase the first-scan sign. A common positive denominator for all three voxel signals cannot flip their voxel contrast, but run-dependent gains, spatial reweighting, gradient errors and direction sampling could. The exact 14/14 sign probability is 0.000122 two-sided or 0.000061 one-sided under an independent fair-sign null. The unified plan's $p<10^{-4}$ requires a directional test. Treat a retrospectively chosen feature as exploratory. Repeated scans share systematic errors.

### 2. A single best fit can fail spectacularly even when shared fits exist

For each window $w$ and candidate $\theta$, define the dimensionless residual score and the loss relative to that window's best candidate

$$Q_w(\theta)=\sum_{j\in w}[(S_j^{obs}-S_j(\theta))/0.010934]^2,\qquad
d_w(\theta)=Q_w(\theta)-\min_\theta Q_w(\theta).$$

Calculate $T=\min_\theta\max(d_1,d_2)$. A common candidate within $c$ score units of both minima exists exactly when $T\le c$. This is an exhaustive calculation on the saved bank. It is an **existence test**, with access to the target. There is no assumed confidence level. For the project's joint-minus-separate statistic $P=\min_\theta(d_1+d_2)$, $P/2\le T\le P$. This is a transparent way to interpret joint penalties, not a new physical law.

| Fixed-amplitude comparison | Median $T$ | Range or maximum |
|---|---:|---:|
| CDMD cortical means, 19 vs 49 ms, 14 participants, Voronoi | 0.86 | 0.38–2.46 |
| CDMD cortical rescans, same split, 7 participants, Voronoi | 0.78 | max 1.44 |
| CDMD vs C2, seven signal-selected pairs, Voronoi | 9.73 | 8.65–10.10 |
| Same pairs, five-parameter neuropil | 1.05 | 0.60–2.14 |
| Anatomical cortical cross-dataset comparison, Voronoi / neuropil | 7.98 / 8.04 | one comparison |

**Key distinction.** Within CDMD, the median excess error from freezing the single best cortical fit was 11.82 for 19→49 ms and 128.62 in reverse. Yet every participant admits a common candidate within 2.47 units of both minima. The median absolute joint score is 1.60. These timing splits also differ in b-range, making transfer partly a test of extrapolation. At this tolerance the bad point predictions cannot falsify the entire library.

**How much of the source fit survives?** With the original Voronoi weights, the median fraction of the source posterior assigned to candidates within 4 units of the target minimum was 14.4% forward and 8.3% reverse. The cutoff is illustrative and corresponds to a target likelihood at least $e^{-2}$ times its maximum under the working Gaussian error model. Thus a common answer exists, but most source weight goes to poorer target fits. This is a concrete demonstration of what a second timing contributes.

The tolerance matters. Reweighting each window by its marginal block of the saved P1.1 subject/region voxel noise covariance raises cortical median $T$ to 2.61, maximum 5.24. Neither weighting estimates the covariance of the regional mean. Using thermal error alone could expose model discrepancies hidden by the working scale. Compatibility at that scale is a numerical result, not statistical acceptance. A common candidate may also carry very little posterior mass. Predictive intervals and probability of accurate transfer still require calibration.

Across selected CDMD/C2 pairs, even giving the Voronoi model the target to choose among source fits within 4 units of its minimum leaves median absolute target scores of 23.65 forward and 16.07 reverse. Thus there is a discrepancy beyond the choice of one point estimate **for these data and this library**. The change from within-CDMD cannot be attributed uniquely to timing. Pulse width, TE, scanner, participant, normalization, selected voxels and number of fitted shells all change.

### 3. A simpler predictor changes the verdict on neuropil

The seven comparisons reuse CDMD sub-002 and three C2 participants in different reconstruction/correction pairings. Only 93 of 379 selected CDMD voxels are cortical in the earlier audit. The short-time rule thresholds signals at 1500 and 4750. Call this a **signal-selected mixed tissue sample**. The separate anatomical comparison pools CDMD and uses one C2 participant. Neither arm is seven independent matched cortical experiments.

I re-scored both saved banks with fixed amplitude, original weights and identical error scale. For posterior predictions, the quantity scored is the average predicted signal. The table also includes the existing SMEX and mixture point fits. Lower is better. Medians are taken across the seven pairs.

| Predictor | Absolute target $Q$, CDMD→C2 | Absolute target $Q$, C2→CDMD |
|---|---:|---:|
| Copy the source measurement at the matching b and short/long block | **2.60** | **2.60** |
| SMEX, single best fit | 3.41 | 7.72 |
| Neuropil, average prediction | 4.42 | 4.26 |
| Neuropil, single best fit | 9.48 | 5.51 |
| Voronoi plus a nonexchanging stick, single best fit | 22.07 | 10.76 |
| Voronoi, average prediction | 45.97 | 22.29 |
| Voronoi, single best fit | 47.83 | 24.13 |

The previous audit reports **excess** error, target error minus the model's own minimum on the target. I reproduce 45.13/20.00 for Voronoi and 3.48/3.18 for neuropil averages. The absolute scores above use a common reference. Median differences need not equal differences of medians. Neither score is a log predictive density or a calibrated goodness-of-fit probability. Raw error can be more interpretable as normalized signal RMSE, $0.010934\sqrt{Q/9}$. Forward median RMSE is about 0.59% of baseline for copying and 0.77% for neuropil.

**New baseline.** Copying beats the neuropil average on 4/7 pairs forward and 7/7 reverse. Omitting the two selection shells from target scoring leaves a median of 1.71 for copying versus 3.43/4.03 for neuropil. This check retains the selection rule and the full source fit. It does not remove selection bias. Copying preserves the distinction between short and long blocks and uses nine source observations. It is a prediction benchmark, neither a biophysical model nor evidence of time independence. It cannot extrapolate to an unseen b-value. Its success means the model has yet to demonstrate added predictive value for the timing *change* in these samples.

**Anatomy changes the result.** Across the P1.1 cortical pair, copy gives 27.08, Voronoi averages give 22.65/44.01 and neuropil averages 26.91/37.39. In deep white matter the corresponding values are 1.57, 91.11/74.43 and 32.76/22.41. A blanket statement that neuropil resolves human cortical prediction is unsupported. The reported 99.11/414.85 belong to a different 14-shell comparison and cannot be substituted here.

**Fair comparison.** SMEX has lower absolute joint error in every one of the four fitting modes and lower forward point error than neuropil. Neuropil wins reverse point transfer only at fixed amplitude. No SMEX posterior prediction is present in that comparison. A smaller joint-minus-separate penalty can arise because a model fits separate datasets less well. Prefer absolute target errors and uncertainty calibration. Approximate voxelwise AIC using an ad hoc discrepancy scale, hard bounds and weakly identified parameters cannot establish biological necessity.

### 4. Apparent soma-volume invariance depends on the prior

The paired neuropil bank samples radius uniformly from 3 to 10 µm. I reweighted exactly the same candidates by $1/R_s$ for uniform log volume and by $R_s^2$ for uniform volume. All other parameters, data, bounds and likelihood remain fixed. The summaries are medians of the seven ratios of posterior mean volumes.

| Uniform prior in | C2/CDMD soma volume | Forward / reverse absolute prediction score |
|---|---:|---:|
| Log soma volume | 0.996 | 4.56 / 5.00 |
| Soma radius, original | 1.116 | 4.42 / 4.26 |
| Soma volume | 1.413 | 3.90 / 3.41 |

The same data allow almost perfect agreement or a 41% shift. The original median C2 posterior SD of soma volume is 0.79 pL against a median posterior mean of 0.94 pL. The Voronoi volume ratio changes only from 0.511 to 0.511 rounded to three decimals under the tested physical versus log-geometry weighting. This asymmetry is important. Under profiled amplitude the existing neuropil best-fit ratio is 0.495 versus 1.109 for the posterior means. Voxelwise anatomical summaries, medians of fitted voxels and fits to a median signal estimate different things. $E[R_s^3]$ also differs from $E[R_s]^3$.

**Interpretation.** The two protocols constrain neuropil size differently. The model can predict similarly while its inferred size changes substantially. These three priors are sensitivity checks. No anatomical evidence picks the right one.

### 5. The regional study weakens the proposed biological explanation

The [transect study](../analysis/phisoma_transect_validation/REPORT.md) postdates all three documents. Its primary nine-region ordering is an anatomical hypothesis, without matched histological soma fractions. A cell count per tissue volume need not track the intracellular volume fraction in somas. Some ROIs overlap because the cortical mean includes individual cortical regions. The C2 masks use atlas transfer. Permuting these nine labels does not provide participant-level inference.

* Estimated soma fraction versus assumed rank is essentially null in all nine GM regions, Spearman $r_s=-0.083$ in CDMD and −0.150 in C2. Small favorable subgroups do not rescue the full-domain hypothesis.
* The B2 shared-amplitude Voronoi volume ratio correlates with rank at 0.500 un-eroded ($p=0.178$), and 0.857 eroded ($p=0.0107$). **New matched-region check.** Erosion loses visual cortex V1. Removing V1 alone from the un-eroded data yields **0.833**. Most of the apparent strengthening follows the change of regions. The remaining eight-region association warrants replication.
* Forward transfer excess decreases with rank ($r_s=-0.717$ un-eroded). The within-CDMD median individual scaling exponent has $r_s=0.358$, $p=0.346$, while the median joint penalty has $r_s=-0.733$, $p=0.031$. These are mixed results across related endpoints. The study's shared-noise control is valuable. Split subjects or sessions address shared measurement noise but cannot make either model a histological reference.

There is evidence of regional variation. No measurement here proves myelin caused the variation, validates a soma-fraction threshold, or shows that no individual healthy voxel reaches it.

## The physics behind the result

### How more data can give a more precise wrong answer

Write a measured decay as $S=M_w(\theta_0)+e_w+\epsilon$, where $e_w$ is systematic model error and $\epsilon$ is noise. For a smooth, locally identifiable fit away from bounds, the leading displacement of the best fit is

$$\delta\theta_w \simeq (J_w^\top W_w J_w)^{-1}J_w^\top W_w e_w.$$

$J$ contains the changes in signal produced by small parameter changes. $W$ weights the measurements. The part of the error parallel to the columns of $J$ is absorbed as parameter bias. Only the remaining part is visible in the residual. Change the timing, and both $e$ and $J$ can change. A second time can rotate the directions of sensitivity and narrow the fit around a biased answer. With singular directions or boundary optima, examine the full likelihood surface instead of using this formula.

**An important correction to the first draft.** In [two_delta_hypotheses, section A2](../analysis/two_delta_hypotheses/FINDINGS.md), 1.15–2.00, 0.26–0.59 and 0.12–0.23 decades are widths for **density $\rho$**, respectively across single-time selections, mixed three-shell selections and nine shells. They are not widths for $\ln(\rho/V)$. The weak direction lies close to changing density and volume oppositely, preserving $v_i=\rho V$ in consistent units. Density is cells/µL here and $V$ is pL, so $v_i=10^{-6}\rho V$. The ratio direction should use dimensionless reference values inside logs.

The 2.95° alignment and Fisher design results in [phases 2–3](fisher_phases/fisher_phase3.md) support this interpretation within the library. An exact Fisher matrix is positive semidefinite. A negative eigenvalue after Monte Carlo noise subtraction signals uncertainty in resolving a weak direction. The fraction positive definite is a numerical diagnostic on particular nodes, not proof that all single-time experiments lack information. A local bound misses distant minima. The Δ split also changes b coverage, direction counts and potentially scan cost.

**What the prior actually does.** The library uses physical-coordinate quadrature $\rho V\,d\log\rho\,d\log V\,dk$. With $u=\log(\rho V)$ and $v=\log(\rho/V)$ in reference units, the density in $u,v$ is proportional to $e^u/2$ inside the support. At fixed $u$ it is flat in $v$. The prior does not preferentially weight one end of an exactly constant-packing ridge in these log coordinates. Bounds, nuisance-volume effects and the use of means in physical units can still produce stable regional summaries with little individual information. Low repeatability error is compatible with shrinkage. Show the effect by reweighting and changing support before attributing it entirely to the prior.

A likelihood profile maximizes over other parameters. A marginal posterior integrates over them. Profiles dispense with quadrature weights but retain the model, grid bounds, noise scale and nuisance treatment. A profile is not itself a probability density. A 3.84 likelihood-rise threshold has a familiar one-parameter large-sample interpretation only under regularity. Three shells, estimated amplitude, boundaries and a weak ridge are poor conditions for assuming nominal coverage. Synthetic coverage inside the model does not calibrate tissue misspecification.

### Why changing the pulse width matters

For ideal rectangular PGSE pulses, $q=\gamma G\delta$ and $b=q^2(\Delta-\delta/3)$. At fixed $b,\delta$, larger $\Delta$ requires smaller $G$. An ideal straight zero-radius stick with constant axial diffusivity has the same attenuation at fixed b and orientation. An impermeable compact compartment behaves differently. In the long-pulse, weak-phase, well-separated limit, the intracellular attenuation scales approximately as

$$-\log S_i \propto \frac{bR^4}{D_i\delta(\Delta-\delta/3)}.$$

A longer separation can then *increase* the signal. In exchanging heterogeneous Gaussian pools, loss of persistent slow trajectories can *decrease* the high-b signal. These are regime-specific mechanisms. Whole-tissue signals can cross over. A finite porous medium, a bent cylinder and a branched cell do not obey a single sign rule.

Keep the library result that at three chosen geometries roughly 80% of the rate required to reach $S_{49}/S_{19}=0.90$ is already needed to reach 1.00. At one geometry the rates are about 50 and 62 s⁻¹. **There is no identifiable 12 s⁻¹ physiological remainder.** Holding fitted geometry fixed on one library path does not decompose a nonlinear biological signal. Likewise a proposed $V\propto[\delta(\Delta-\delta/3)]^{3/4}$ law follows only if this single-component attenuation, b, diffusivity and shape are held fixed. It is a hypothesis to test, not a correction formula for tissue.

A useful second lens at low b is $\log S=-bD+b^2D^2K/6+\cdots$. Time-dependent mean diffusivity $D$ and kurtosis $K$ can affect the signal in opposing ways. Ideal, stationary exchanging Gaussian compartments with fixed diffusivities have a constant first-order $D$ and exchange-dependent higher orders. Restricted or disordered compartments can change $D$ itself. Use lower shells to test both with a separate, supported expansion range. Extrapolating a truncated kurtosis expansion to 9850 s/mm² is unsafe. For a powder average, angular diffusivity variance contributes to curvature even with Gaussian diffusion along each direction.

The general signal averages $\exp[i\gamma\int g(t)\cdot r(t)\,dt]$ over paths, with relaxation weights where appropriate. The full effective gradient waveform matters. $\Delta-\delta/3$ alone does not specify sensitivity to exchange or restriction. Useful dimensionless controls include $D_i\Delta/R^2$, $D_i\delta/R^2$, $\kappa R/D_i$ and $qR$, plus packing, shape, diffusivity ratios and relaxation. Compare them on held-out substrates. A fitted two-window exponent cannot establish a universal scaling law.

### Which exchange time?

| Quantity | Definition and caution |
|---|---|
| Permeability $\kappa$ | Length/time. Identifying flux per area requires knowledge of the accessible area. |
| One-way efflux $k_{io}$ | Measured in inverse seconds. In a homogeneous, well-mixed, barrier-limited pool, $k_{io}=\kappa A/V$. Surface-to-volume ratio is part of the estimate. |
| Two-state exchange time $t_{ex}$ | $1/(k_{io}+k_{oi})$. At equilibrium $f_i k_{io}=f_e k_{oi}$, so $t_{ex}=f_e/k_{io}$ for two exhaustive pools. |
| Residence time $\tau_i$ | $1/k_{io}$ for an exponential waiting time. Heterogeneity, entry location and weighting matter. A random walker sampled inside a structure need not have an exponential residual lifetime. |
| Three-pool neuropil | Nominal $k_{ne}=2\kappa/r_n$ and $k_{se}=3\kappa/R_s$. Total intracellular flux per intracellular volume is $(1-\phi)k_{ne}+\phi k_{se}$. A connected three-state Markov approximation generally has two nonzero relaxation modes. |
| FEXI apparent exchange rate | A fit to recovery of filtered diffusion contrast across mixing times. Different modes can contribute with different amplitudes. Equality to a microscopic rate requires additional assumptions. |

For example, $\kappa=0.034$ µm/ms and $r_n=0.5$ µm imply $k_{ne}=136$ s⁻¹ and a nominal neurite residence time of 7.35 ms. For a 6 µm sphere the analogous values are 17 s⁻¹ and 58.8 ms. One permeability produced two lifetimes. A 7 ms neurite residence time does not validate a 7 ms NEXI exchange time. Holding $\kappa/r_n$ constant can preserve the dominant thin-process rate while changing the inferred permeability.

**Calibration matters.** MADI's [walker](../madi/walker_gpu.py) labels $k_{io}$ using Eq. 5 and the cell-average $\langle A/V\rangle$. That differs from $\langle A\rangle/\langle V\rangle$ and $1/\langle V/A\rangle$. The [neuropil implementation](../analysis/neuropil_waveform_pilot/DEVIATIONS.md) uses an exit-probability integral. For a locally flat boundary with uniform occupancy, Gaussian normal step variance $2D\,dt$ gives mean positive displacement $\sqrt{D\,dt/\pi}$. Multiplying by a transmission probability gives a one-way crossing flux per area per concentration of $p\sqrt{D/(\pi\,dt)}$. The Eq. 5 conversion uses $p\sqrt{D/(6\,dt)}$. Their ratio is $\sqrt{6/\pi}\approx1.38$ in this idealization. This does **not** authorize rescaling every published rate. Compare accepted crossing counts per intracellular occupancy time, cell weighting and survival distributions under matched geometry. Zero-permeability counterexamples are robust to a multiplicative conversion.

### A sharper test of whole-cell integration

At $D=2$ µm²/ms the one-dimensional free RMS displacement $\sqrt{2Dt}$ is about 7–14 µm over 13–49 ms. This is a guide to locality, not a hard cutoff. A sufficiently remote process can change total cellular volume while contributing very little information about *which soma owns it*. A connected neuron with known total volume is the missing reference in the present simulations.

**A constructive experiment.** Keep the imaged short segments, local caliber, soma geometry, occupied volume, orientations, relaxation and permeability matched. Outside the sampled region connect the same segments to different distant arbors, changing whole-cell volumes or their distribution. Couple walker paths until they encounter a changed region. For matched initial sampling and bounded normalized phase factors without differential relaxation, the magnitude of the difference in normalized complex signals is at most twice the probability of reaching the changed region before encoding ends. This follows by splitting the expectation into identical paths and affected paths, whose phase factors differ by at most two. Account separately for spins initially in differing regions if those regions are imaged.

This identifies a limit to recovering global connectivity from local paths. It does **not** refute a population correlation between local geometry and total size or the original qualified claim about many cells. A stronger practical test uses finite, connected, reconstructed cells covering biologically plausible variations in arbor size. Compare $V_{\rm app}$ against whole-cell volume, soma volume and a local surface-to-volume or restriction measure. Independently vary process length and permeability. Match the full distribution of local environments as far as possible. If global volume systematically wins out of sample after these controls, the proposed local-scale interpretation loses support.

## What the phantoms establish

The production [neuropil specification](../analysis/neuropil_waveform_pilot/SPEC.md) has spheres, straight infinite cylinders with fixed radius 0.5 µm, one common permeability, prescribed $D_e=3/(1+0.8v_i)$ and well-mixed extracellular re-entry with a fresh axis. The sphere and cylinder are separate pools connected through extracellular space. There is no direct intracellular soma–neurite connection. The 16 explicit obstacle checks have limited attainable packing and truncated rods. Calling all 1,120 substrates anatomically realistic 3D neurons materially misstates the model.

At zero permeability the cortical benchmark produces best-fit Voronoi rates of 8 and 16 s⁻¹ and forward excess score 53.97. A soma-free impermeable stick benchmark gives 15 and 23 s⁻¹. **A model can assign positive efflux to a substrate with zero crossings.** That is a counterexample to general specificity. It does not establish statistical detection above zero, the cause of the human time trend or a bias of a particular magnitude in the human brain.

I reproduced the earlier audit's $\pm20\%$ rule on the 1,024 Sobol points, fixed amplitude and best fits. These percentages describe coverage of the sampled parameter space, not frequencies in real tissue.

| Subset | Candidates | Window ratio in [0.8, 1.2] | Both volumes within 20% of sphere | Both tests |
|---|---:|---:|---:|---:|
| All | 1,024 | 363 | 239 | 196 |
| Intracellular soma share $\phi\ge0.8$ | 205 | 142 | 91 | 77 |
| Same plus $R^2/(2D_i)\le13$ ms | 136 | 105 | 61 | 51 |

Of the 105 agreeing fits in the favorable subset, 54 miss sphere volume in at least one window. Under a reciprocal tolerance of [0.8, 1.25], 53 of 105 pass both. The conclusion survives the definition change. A sphere component is not a known whole neuron. At $\phi=0$ the model's unused radius has no anatomical meaning. At high $\phi$, agreement improves on average. No validated discontinuity at 0.65–0.70 follows. The 13 ms rule gives 6.84–8.06 µm over $D_i=1.8$–2.5. A displacement time differs from a sphere's diffusion eigenmode time. Separate changes in diffusivity, topology, extracellular transport and size dispersion before assigning cause.

**Numerical safeguard.** P1.3 found a 0.0408 signal discrepancy in a tight-cleft step-size test. Under the original fixed-amplitude weights, I found posterior mass below $7.3\times10^{-13}$ in the proposed corner $v_i\ge0.95,V\le0.4$ pL for all nine regional/class pairs in both directions. The restricted bank contains 663 entries in this corner. Its tiny mass argues against this exact subset driving these regional summaries. Nearby geometries, other amplitudes and individual voxels remain unchecked. A biased simulation can itself repel posterior mass. Also test convergence near the actual mass and at crossing curves. A denser interpolated bank adds no independent Monte Carlo paths.

## Literature map and originality

These are my readings of the implications. The links distinguish published papers from manuscripts where possible. This was a targeted review, including accessible article text, abstracts and the project copies of MADI I/II and their supplements. It was not a systematic review. The file named MADI-3_Springer_2019.pdf is actually the 2026 Schlegel rat-glioma paper.

| Work | What it means for this project |
|---|---|
| [Novikov et al., theory and parameter estimation](https://doi.org/10.1002/nbm.3998), [On modeling](https://doi.org/10.1002/mrm.27101), [random walks with barriers](https://doi.org/10.1038/nphys1936) | Diffusion samples structure over length and time scales. Effective models can succeed within a regime. A convincing challenge specifies which functional dependence fails and at what scale. Acquisition-dependent apparent parameters are anticipated by this framework. |
| [Jelescu et al., degeneracy](https://pubmed.ncbi.nlm.nih.gov/26615981/), [Lee, Fieremans & Novikov, pulse-width experiment](https://arxiv.org/abs/1707.09426), [MEMENTO](https://pmc.ncbi.nlm.nih.gov/articles/PMC7615259/) | Multiple plausible solutions and tests by predicting changed acquisitions have clear precedent. Lee's use of an additional independent timing dimension is an especially useful design template. |
| [Fieremans et al., two-compartment Monte Carlo](https://doi.org/10.1002/nbm.1577), [Jensen, multi-compartment Kärger](https://doi.org/10.1002/mrm.29926) | Check the mixing regime and the definition of a measured rate. Even an ideal multi-pool analysis can constrain combinations or bounds, without identifying individual membrane rates. |
| [Lee et al., human time dependence](https://www.sciencedirect.com/science/article/pii/S1053811920305401), [Jelescu et al., NEXI](https://arxiv.org/abs/2108.06121), [Olesen et al., SMEX/SANDIX](https://arxiv.org/abs/2108.09983) | Structural disorder and exchanging compartments are competing explanations with different signatures. NEXI uses exchanging neurites and a surrounding pool. SMEX treats the finite waveform. SANDIX adds a restricted soma component. Time trends and the high-b stick law are established ideas. |
| [Palombo et al., SANDI](https://pmc.ncbi.nlm.nih.gov/articles/PMC8543044/), [Afzali et al., sphere-size limits](https://doi.org/10.1016/j.neuroimage.2021.118183), [human cortical mapping with exchange](https://www.sciencedirect.com/science/article/pii/S1053811925002617) | Adding somas to neurites is established. Radius, signal fraction, noise floor and encoding sensitivity interact. Tensor encoding is worth testing without assuming that it identifies a true soma volume. |
| [Uhl et al., human NEXI](https://pubmed.ncbi.nlm.nih.gov/40800458/), [Chan et al., 500 mT/m](https://pubmed.ncbi.nlm.nih.gov/40726825/) | Noise modeling matters. Chan reports faster apparent exchange using a 500 mT/m protocol than a 300 mT/m-compatible protocol in the same cohort. This is a closer precedent than a comparison of unrelated studies. It does not isolate the cause of the present volume shift. |
| [Mezzano et al., CDMD](https://doi.org/10.1002/mrm.70507), [Jallais et al., Bayesian model analysis](https://doi.org/10.1162/IMAG.a.1317), [Oliveira et al., numerical NEXI validation](https://doi.org/10.1162/IMAG.a.1381) | The same public dataset has been used to compare four gray-matter models. Exchange/soma uncertainty and departures from ideal neurites have also been studied directly. These are the closest competitors for novelty. |
| [Özarslan et al., curved projections](https://pubmed.ncbi.nlm.nih.gov/29675413/), [Şimşek et al., single encoding](https://doi.org/10.1002/nbm.70382), [Chakwizira et al., double encoding](https://doi.org/10.1002/nbm.70315) | Intracellular structure can alter high-b scaling and create exchange-like signals. Spine simulations provide a concrete mechanism. The sign and fitted bias depend on regime. DDE plus appropriate modeling can help in tested geometries. |
| [Khateri et al., FEXI](https://doi.org/10.1002/nbm.4804), [Kiselev & Li, accepted manuscript](https://arxiv.org/abs/2601.20657), [transient kurtosis and DDE](https://doi.org/10.1038/s41598-025-93084-4) | Geometry alone can produce filter recovery. In impermeable reconstructed neurons multiple diffusion modes contribute. Apparent rates depend on the mixing-time range and the fit. FEXI is not an independent permeability reference. |
| [Schlegel et al., rat glioma](https://doi.org/10.1002/nbm.70232) | The density–histology association is positive evidence that should be discussed. It does not validate whole-cell volume, a cortical rate or a universal tumor threshold. A fair critique allows useful relative tissue markers. |
| [Active-transport interpretation](https://pmc.ncbi.nlm.nih.gov/articles/PMC10032361/), [passive multi-site explanation](https://pmc.ncbi.nlm.nih.gov/articles/PMC13216834/), [passive bilayer evidence](https://pmc.ncbi.nlm.nih.gov/articles/PMC13419834/), [optical/NMR validation](https://pmc.ncbi.nlm.nih.gov/articles/PMC12930448/) | Physiological sensitivity and transporter specificity are distinct. Viable neonatal spinal-cord measurements challenge a universal active-transport interpretation. They cannot settle adult human cortex. The later passive result emphasizes the phospholipid bilayer, so the unified plan's attribution of dominance to AQP4/cotransport is incorrect. |

**Already challenged or disproved.** General claims that exchanging neurites are novel, that FEXI requires membrane crossings, or that a good fit uniquely establishes anatomy are untenable. **Open.** I found no direct demonstration that Springer's qualified whole-cell hypothesis fails generally in human cortex, and no reason to think that a simulation-based study of its limits is disqualified. **Potential contribution.** Quantify when a specific MADI measurement becomes falsely precise, distinguish source ambiguity from incompatible acquisitions, and give a practical warning criterion. Establish the mechanism with a connected-cell control. A different model ranking on a reused dataset alone is a much smaller contribution.

## Simulated peer review

These are my assessments from different specialties. They are not quotations, endorsements or predictions about named researchers.

| Reviewer | Likely praise | Strong objection | What would answer it |
|---|---|---|---|
| Transport theorist | The study attacks a concrete interpretation using different time scales. | “What statistical moment of what object does your fitted volume represent? Why expect a count average?” | Define the physical target and averaging measure. Derive a limiting case and test how its predictions fail outside the limit. |
| Gray-matter modeler | The zero-crossing control is valuable. The team can compare finite pulses and exchange. | “Changing from Voronoi to neuropil changes several mechanisms. You cannot attribute the gain to the soma or to permeability.” | Match extracellular diffusivity, orientation memory, radius bounds, noise and rate definition. Remove one mechanism at a time. Include SMEX and SANDIX without assuming the latter's 1 ms boundary is physiology. |
| Inverse-problems reviewer | Full likelihood sets and repeat scans are stronger than a map gallery. | “Your model is evaluated at a convenient noise scale, and your best apparent biomarker depends on the prior.” | Report absolute residuals, posterior concentration relative to the prior, boundary mass, sensitivity and held-out predictive coverage. Use a held-out participant/session to set the scale. |
| Acquisition specialist | The same-person repeats and waveform-aware simulation are strengths. | “TE, scanner, reconstruction, directions, b-grid and participants differ. Why is the change attributed to timing?” | Match the statistic predicted by the model, check per-shell effective b and gradient nonlinearity, and collect a crossed timing experiment. |
| MADI investigator | The library-specific reconciliation and histology discussion take the original work seriously. | “Your phantoms have no connected whole neuron. A fitted effective measure could remain biologically useful.” | Include positive controls, finite arbors, process-volume perturbations and external markers. Distinguish limits of absolute interpretation from relative sensitivity. |

### Two objections that deserve particular attention

**Which mean volume?** For a simple nonexchanging distribution of spheres, equal proton density and relaxation, the signal fraction is proportional to cell count times $R^3$. In the weak-attenuation wide-pulse limit above, averaging the leading $R^4$ term measures $R_{\rm eff}^4=\langle R^7\rangle_{\rm count}/\langle R^3\rangle_{\rm count}$. Count-mean volume instead scales with $\langle R^3\rangle_{\rm count}$. A fitted library can map one to the other if the distributional shape is fixed correctly. This limiting example shows why a broad size distribution or different tail can produce a stable but biased count-volume estimate. It is not an exact formula for the Voronoi library.

**Which signal average?** For ideal Rician magnitude $M$ at each direction, $E[M^2]=S^2+2\sigma^2$. Taking the square root *after* pooling debiased second moments estimates an angular RMS. Arithmetic powder averaging estimates the angular mean. The difference persists at zero noise whenever signals vary by direction. Applying an inverse Rician mean function to an already direction-averaged magnitude also need not recover the average latent signal. Model the measured directional statistic explicitly or use an independently validated arithmetic mean. Exact powder averaging of rotated copies of the same noninteracting fibers is rotation invariant. Disagreement in white matter does not by itself identify orientation dispersion or myelin as the cause. Axis memory across exchange, finite directional sampling and signal weighting are separate issues.

## Reconciliation of the three December 5 documents

| Claim | Resolution |
|---|---|
| Original synthesis declares the first paper complete and neuropil a resolution. | Reject that wording. The evidence audit's narrower interpretation is better supported. The unified plan still overstates the cortical result. Its abstract extends a posterior-prediction gain to SMEX without a SMEX posterior comparison. |
| Mixed timing improves precision and explains a discrepancy with Springer. | Keep the library-specific finding. The density-width correction matters. Low-b single-time point fits can recreate a large-volume mode and a GM/WM reversal, but the same pattern on a new acquisition cannot establish why the original participants gave those values. |
| More shells or unequal diffusivity cannot rescue the library. | Reject the universal statement. The timing survey and unequal-diffusivity tests cover specific geometries, assumptions and ranges. The within-CDMD compatibility result demonstrates why the type of failure matters. |
| 80% of human efflux is artificial. | Agree with the later audit. The crossing fractions describe a constrained library path. Physiological fractions remain unidentified. |
| High soma share guarantees accurate volume or identifies glioma. | Agree with the audited counts. Disagree with the unified plan's stronger causal language that unequal diffusivity necessarily causes inaccurate volume. No matched causal sweep or tumor validation establishes it. Soma share, cellularity and malignancy are different quantities. |
| Apparent soma and neurite rates are stable across acquisitions. | Broad posterior summaries may look similar. New prior sensitivity and anatomical transfer results weaken the inference. Formal equivalence requires a prespecified margin and adequate independent replication. |
| A negative convexity contrast establishes changing environments. | Keep the measured contrast and new rescan result. Its null also assumes convexity and matched measurement. It cannot identify exchange or establish a universal slope at fixed b. |
| Anatomical transect remains future work. | Superseded. The study is complete, with a null primary soma-rank association and sensitivity to which ROIs survive erosion. |
| Scanner pilot supports a permeability detector. | Restrict to simulation conditions. The precision criterion failed and cortical calibration is problematic even within the assumed model. |

### Clinical waveform pilot and glioma

The [pilot decision report](../analysis/neuropil_waveform_pilot/PILOT_DECISION_REPORT.md) gives a conditional result. At the tested 80 mT/m, 180-volume budget and baseline SNR 50, the optimized design allocates 4 baseline, 106 PGSE, 59 spherical tensor and 11 filtered FEXI volumes. The median relative precision bound for permeability is about 49%, above the 30% target. It is a local, model-based calculation over a selected parameter region. Averaging three voxels implicitly assumes independent noise and identical tissue. Repeated measurements cannot eliminate systematic error.

**Most consequential pilot result for this cortical paper.** For true cortical $\kappa=0.020$ µm/ms the optimized recovery table reports 0.0344, RMSE 0.0155 and 70.4% coverage for nominal 90% intervals. PGSE-only RMSE is 0.0131 with wider intervals. Improved average Fisher precision across the design population did not deliver better cortical point recovery in that test. The optimized estimate is close to the value reported for real cortex even when the synthetic truth is substantially lower. This is a warning about interpretation, not a numerical correction for human tissue.

Zero false detections means zero occurrences of the specified lower-bound rule in four simulated zero-permeability archetypes with 250 noise draws each. The rule tests whether the 5th percentile exceeds 0.0025 µm/ms. The quoted PGSE 11.2% applies to the deep-WM relaxation-mismatch condition. Realistic impermeable branched cells were absent. Compare true-positive sensitivity at the same false-positive rate. A continuous positive prior alone cannot serve as a calibrated test of a point null at zero.

The [recovery code](../analysis/neuropil_waveform_pilot/stage2/03_recovery_and_bias.py) adds a relaxation perturbation derived for nonexchanging compartments to exchanging signals. That is useful stress testing. At appreciable exchange, each path has a relaxation weight $\exp[-\int R_2(c(t))dt]$ during transverse evolution, with longitudinal evolution during storage. Fixed TE reduces one confound but leaves relaxation reweighting, and a common baseline amplitude cannot undo changes in pool fractions. The reported +0.011 to +0.018 µm/ms mismatch sensitivity is especially a WM warning. Timing and frequency content can differ between linear and spherical tensor waveforms even at identical b and TE. The optimized allocation alone does not isolate FEXI's incremental contribution.

The [glioma analysis](fisher_phases/fisher_phase4.md) identifies a poor-fit, fast-diffusing subset in one case. A discrete pure-water candidate and a tissue-plus-water mixture answer different questions. Infiltration, necrosis, edema, vasculature and relaxation can all change signals. Leave diagnostic and tumor-specific threshold claims out of the first paper. In a later matched study, quantify histological cell density, cell and nuclear size separately, process fraction and extracellular space. Register tissue samples to MRI with uncertainty. Nuclear size is not total cell size.

## A submission plan with explicit ways to lose the argument

| Priority | Test and endpoint | Result that changes the conclusion |
|---|---|---|
| 1, existing data | Treat the sign and within-CDMD compatibility results as exploratory. Estimate repeat-scan and spatial block uncertainty. Include run-specific gain/gradient sensitivity. Score held-out low-b shells and repeat sessions using source-only fits. | If modest calibration changes erase the contrast or models predict within repeat uncertainty, remove the human falsification claim. |
| 2, existing data | Rebuild C2 anatomical comparisons using the same observable, independent anatomical masks and likelihood. Match ROI sets before erosion. Show participants separately. Test all models against copying matched b-values and a flexible smooth baseline. Score absolute error, paired changes and predictive interval coverage. | If copy or SMEX remains comparable, reserve neuropil for explaining counterexamples. If the volume shift vanishes with harmonization, report preprocessing sensitivity. |
| 3, numerical validation | Check candidate density and step convergence at actual high-posterior geometries. Independently refine SMEX, SANDIX and neuropil fits. Repeat likelihood comparisons for fixed, baseline-anchored and free amplitude. Report the bounds and corner mass. | If numerical changes recover agreement, the affected result concerns implementation accuracy. |
| 4, mechanistic test | Match one factor at a time between compact cells and finite processes. Pair impermeable and permeable geometries, remembered and fresh orientation, fixed and free extracellular diffusion. Reserve connected geometries outside the training family. | If the phenotype disappears when extracellular diffusion or time-step errors are controlled, revise the mechanism. If connected-cell volume is recovered robustly, revise the integration critique. |
| 5, human confirmation | Same people, system and TE. Cross pulse width and separation, measure identical b-values at every timing, match directions, interleave blocks, repeat reference scans. Reserve a full timing combination for prediction. | If the shared fit predicts the reserved combination within calibrated uncertainty, the closed-cell model survives this test. Anatomical accuracy is still a separate question. |

**Prospective design principle.** Choose a feasible common b-range first. For rectangular pulses $\gamma G\delta=\sqrt{b/(\Delta-\delta/3)}$. Short pulses at high b demand high gradients. At $b=4250$, $\delta=6$ ms and $\Delta=13$ ms the ideal rectangular requirement is about 387 mT/m. The nominal 80 mT/m pilot cannot copy this experiment. Simulate the actual achievable waveforms and jointly optimize *model separation* and precision. Test a third timing window. Add spectrally controlled tensor encoding and mixing-time measurements only after showing the candidate mechanisms predict different outcomes above repeatability error.

The [dataset inventory](../analysis/neuropil_waveform_pilot/dataset_scout/DATASET_RANKING_REPORT.md) indicates WAND has additional separations but changes b along with them. It could test timing-dependent extrapolation. Separate human tensor data and ex vivo exchange data cannot serve as a same-tissue validation. A particularly valuable lead is the paired protocol structure reported by Chan et al. Access to those specific paired files is unverified. The local C2 training subjects are not documented matches to the CDMD subjects.

### Four main figures

1. **What the scanner measured.** Participant-level contrast with rescans, direct shell means and the calibration sensitivity required to erase it.
2. **What one timing constrains.** Profile surfaces, shared near-best candidates, point-transfer errors and absolute residuals. Include a positive within-library control.
3. **What the geometry confounds.** Impermeable substrate fits, high-soma agreement versus accuracy, and connected-cell comparisons if available. Show continuous distributions.
4. **What actually predicts.** Anatomical and signal-selected samples in separate panels, copy and SMEX benchmarks, both transfer directions and prior sensitivity. Report predictive intervals if calibrated.

**Questions for subsequent work.** Is a local restriction moment or surface-weighted flux more portable than mean cell size? Do $E[k_{io}V]$ or $E[\rho k_{io}V]$ transfer better because errors compensate? Use the joint posterior rather than multiplying marginal summaries. Could a small number of signal components predict new waveforms better than anatomical parameter estimates? Learn those components on training participants only and compare against copying. Can morphology and diffusivity variation explain the apparent efficacy of different exchange times across protocols? A mixed result could explain why useful clinical contrasts survive poor absolute cytometry.

**Publication outlook.** A focused methods journal submission is credible after uncertainty calibration and numerical controls. A stronger general-interest contribution would show, prospectively or in connected cells, how to tell *before interpreting a map* whether a protocol measures a local or global property. I would reject a manuscript whose main claim is validated cortical permeability or a tumor phase transition on the current evidence.

## Reproducibility and limits

The [analysis script](../analysis/independent_review_2026_12_06/audit.py) and [figure script](../analysis/independent_review_2026_12_06/figure.py) run from the repository root with the project's Python dependencies. They reuse the source-pair loader, paired banks, original Voronoi interpolation and saved region summaries. Run audit.py first, then figure.py. No new walks, surrogate training, scans or voxelwise reconstruction were performed. Assertions verify parameter alignment, joint and point scores, original posterior mean volumes and neuropil posterior predictions against the saved fixed-amplitude results. This checks scoring independently but cannot detect upstream errors shared with the original banks.

| Output | What can be checked |
|---|---|
| [transfer.csv](../analysis/independent_review_2026_12_06/transfer.csv) | Nine pairs, both directions, original and alternative priors. Source-only prediction, target-aware oracle bounds, compatibility and corner mass. |
| [within.csv](../analysis/independent_review_2026_12_06/within.csv) | Individual region means, repeat-session contrast, timing-split compatibility and marginal voxel-covariance sensitivity for P1.1. P1.1 and transect session 1 overlap. |
| [phantoms.csv](../analysis/independent_review_2026_12_06/phantoms.csv) | Agreement, sphere accuracy and joint counts. Factor 1.2 denotes the previous [0.8, 1.2] rule. Other factors $F$ use $[1/F,F]$. Rate differences compare distinct model labels and are not physical error estimates. |
| [rank.csv](../analysis/independent_review_2026_12_06/rank.csv) | Un-eroded and eroded Spearman correlations with each ROI omitted in turn. |

Additional evidence inspected included [forward-model deviations](deviations_from_paper.md), [library weights](../madi/library.py), [fitting code](../madi/fitters.py), [biomarkers](../madi/biomarkers.py), [Fisher code](../madi/fisher_crlb.py), [priority audits](../analysis/priority1_audits/SUMMARY_REPORT.md), [SANDIX results](../analysis/cdmd_cohort/sphere_exchange_comparison/README.md), [paired comparisons](../analysis/neuropil_waveform_pilot/realdata/run_joint18_transfer.py), [phantom fits](../analysis/post_abstract_strategy/neuropil_phantom_validation/REPORT.md) and the [regional study design](../analysis/phisoma_transect_validation/DESIGN_AND_PREREGISTRATION.md). The review followed the scientific claims across the project. It does not certify every algorithm, archived result or clinical claim. No source document was changed.
