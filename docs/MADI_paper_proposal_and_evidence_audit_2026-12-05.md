# What does a closed-cell diffusion MRI fit measure in gray matter?

**Paper proposal and evidence audit · 5 December 2026**

Companion to the [December 5 synthesis](critical_review_and_synthesis_2026-12-05.md). This document proposes a narrower first paper, describes the evidence that could overturn it, and separates the longer-term exchange program from claims ready for submission. The calculations use existing signals, simulation banks and fit outputs. No new simulations or scans were run.

## Recommendation

**Build the first paper around a test of whole-cell interpretation.** Can the same fitted cell geometry predict measurements made with a different gradient timing? When it can, does it recover a known physical size? These are different questions. The strongest result is that a model can give a narrow answer to a size question even in a substrate with no finite cell body to measure. Conversely, two acquisitions can agree on a size and both be wrong.

A specific hypothesis in [MADI II, pp. 14–15](https://doi.org/10.1002/nbm.4782) makes this worth pursuing. Springer and colleagues explicitly considered dendrites and suggested that MADI may effectively integrate cell-body and process volumes in many neural cells. They also acknowledged absolute errors and limitations of the library. A direct challenge to the **integration hypothesis** is more consequential and fairer than claiming that the authors overlooked neurites, or that these results invalidate every MADI contrast.

**Working title**  
*Diffusion timing and the interpretation of apparent cell volume and exchange in gray matter*

**Central claim to test**  
Multiple diffusion times can separate parameter values within a closed-cell library while leaving their cellular interpretation dependent on the acquisition. The saved neurite-containing substrates are sufficient to produce this behavior. Isolating geometry from other differences between the models requires additional controls. Human data motivate the test and constrain the explanations. They do not yet isolate its cause.

**Publication judgment**  
There is a credible methods paper here. The existing results support a study of when a model gives misleading cellular estimates. They fall short of establishing that five parameters are necessary, that cortical soma volume is invariant, that a tumor-specific threshold exists, or that MRI has separated membrane flux from movement inside a neuron. The first paper can succeed even if SMEX remains the better predictor.

### Proposed abstract

We investigated whether diffusion-time sampling that improves parameter precision in a closed-cell Monte Carlo model also supports the interpretation of its estimates as cellular properties. In 14 CDMD participants, a contrast formed from three measured diffusion shells was negative in every cortical gray-matter region mean and smaller in cortex than cerebral white matter in every participant. Under matched measurement conditions, the sign is inconsistent with a time-independent convex signal decay. In digital substrates with known geometry, a closed-cell fit returned nonzero efflux for impermeable neurites and acquisition-dependent volumes. Agreement between windows improved in soma-rich substrates, although agreement alone did not guarantee size accuracy. In an exploratory cross-dataset comparison, including exchanging neurites substantially reduced prediction error. Relative performance of models with and without explicit somas depended on prediction direction and estimator. These results motivate independent tests of acquisition dependence before interpreting fitted volume or exchange as a cellular measurement.

This is a draft for the present evidence. The three-shell contrast was chosen during this review and requires independent confirmation. The abstract deliberately stops short of attributing the human effect to a single mechanism.


### A short reading guide

- **PGSE** uses a pair of gradient pulses to make the MRI signal sensitive to displacement. $\delta$ is pulse duration, $\Delta$ is the separation between their onsets, and $b$ summarizes diffusion weighting. Different timing combinations can have the same $b$.
- **MADI** fits a library of signals from compact permeable cells. $\rho$ is cell number density, $V$ is mean cell volume and $k_{io}$ is the model's inside-to-outside rate. In consistent units the intracellular fraction is $v_i=\rho V$.
- **Neuropil** refers to the dense network of neural processes and other structures around cell bodies. Here “neuropil model” means one particular simplified geometry. A soma is a cell body. A neurite is a process such as an axon or dendrite.
- **NEXI and SMEX** model exchange involving thin processes. **SANDI** includes a soma contribution. **SANDIX** combines a soma contribution with neurite exchange. **FEXI** measures recovery after a diffusion filter. These names describe different models or measurements.
- A **posterior** describes how plausible parameter values are after combining data and prior assumptions. A posterior-averaged prediction averages the signals predicted by many plausible parameter sets. It can be accurate even when individual sizes are uncertain.
- **CDMD** and **C2** refer here to distinct datasets with pulse widths of 8 and 6 ms, separations of 19/49 and 13/30 ms, and echo times of 77 and 53 ms, respectively. Echo time changes how strongly different water environments contribute.

## 1. The physical question

A water molecule can repeatedly encounter the side wall of a thin dendrite while traveling freely along its length. Frequent wall encounters establish a short **transverse** length scale. They do not establish that water has sampled the ends, cell body, or full arbor. For free diffusion along one axis with $D=2\,\mu\mathrm m^2/\mathrm{ms}$, the root-mean-square displacement in 30 ms is $\sqrt{2Dt}\approx11\,\mu\mathrm m$. Extending a sufficiently long process changes total cell volume while barely changing what water far from its ends experiences in that interval.

A compact polyhedron couples several quantities that can vary independently in a neuron. Increasing its size increases its volume, lowers surface area per unit volume and increases the time needed to explore the interior. Lengthening a thin process can greatly increase volume with almost no change in local surface-to-volume ratio. **Which of these quantities is the fit actually following?** That question connects MADI to the idea of observing tissue at a diffusion-length-dependent scale in [Novikov et al.](https://arxiv.org/abs/1612.02059).

Four tests should be reported separately.

| Test | Question | What passing establishes |
|---|---|---|
| Within-model precision | Do alternative parameter values fit almost as well? | Discrimination within the assumed library and noise model |
| Repeatability | Does a repeat scan return similar estimates? | Stability of the full measurement and inference pipeline |
| Prediction across timings | Do frozen estimates predict data acquired at another timing? | Compatibility with that additional observation |
| Accuracy and specificity | Does an estimate track the intended physical property when competing properties change? | Evidence about a defined biological quantity under the tested conditions |

A broad likelihood can give repeatable posterior means because the prior keeps pulling them toward the same values. A narrow likelihood can concentrate around a biased value. And a good signal prediction may average over very different tissue parameters. The [single- versus two-time analysis](../analysis/two_delta_hypotheses/FINDINGS.md) and [priority audits](../analysis/priority1_audits/SUMMARY_REPORT.md) make a useful opening demonstration. Check prior sensitivity directly before attributing all repeatability to the prior. A profile removes integration weights but retains model assumptions, bounds, grid resolution and nuisance treatment. A conventional likelihood cutoff also needs calibration near boundaries and under model error.

## 2. Human evidence that does not require fitting either cellular model

### A three-shell test using the full anatomical regions

The CDMD short and long diffusion times have different shell lists. For instance, the long-time signal at $b=4250\,\mathrm{s/mm^2}$ is acquired, whereas its short-time counterpart is interpolated. The synthesis quotes 0.866 in CDMD and 0.806 in C2. Both values are present in the [figure source table](../analysis/post_abstract_strategy/cortical_decay_figures_v2/derived_timing_ratios.csv) for the displayed examples. Neither is a cohort estimate.

I used the 14 saved CDMD session-1 real-valued **full anatomical region means**, one decay per participant per region. The median cortical long-to-short ratio at 4250 was **0.888** with linear interpolation of log signal and **0.903** with shape-preserving cubic interpolation of log signal. Both methods placed all 14 below one. Cerebral white-matter medians were 0.984 and 0.994. The short-time estimate influences the magnitude.

There is a way to test a weaker hypothesis without estimating the missing shell. Suppose the two times share one convex signal curve $S(b)$. Any fixed positive mixture of Gaussian attenuations $\sum_j w_j e^{-bD_j}$ is convex because its second derivative is nonnegative. This includes ideal nonexchanging straight sticks after averaging over the same directions. For a convex curve the slope from 4250 to 4750 cannot exceed the slope from 4750 to 6000. Hence

$$
C = S_{49}(4250)-1.4\,S_{19}(4750)+0.4\,S_{19}(6000) \ \geq\ 0.
$$

The subscripts are pulse separations in ms. The coefficient $0.4=500/1250$ comes from shell spacing. The same inequality holds for a region mean with common voxel weights. No log transform, fitted diffusivity or interpolation is needed. This is an elementary consequence of convexity, with no claim of mathematical novelty.

| CDMD region | Median $C$ across participants, normalized signal | Participants with $C<0$ |
|---|---:|---:|
| Cortical gray matter | −0.00421 | 14/14 |
| Cerebral white matter | +0.00263 | 3/14 |
| Thalamus | −0.00239 | 11/14 |
| Caudate | −0.00719 | 14/14 |
| Putamen | −0.00655 | 14/14 |
| Hippocampus | −0.00756 | 14/14 |

Cortex had the lower contrast in **14/14 paired comparisons**. Repeating the calculation on the separate 100-voxel samples, taking the median of voxel contrasts within each participant, gave negative cortical values in 14/14 and negative white-matter values in 2/14. These are overlapping analyses of the same cohort.

**What the result means.** The measured cortical means violate a prediction of a single time-independent convex decay under common normalization, direction averaging, tissue weighting and accurate b-values. A negative value could reflect time dependence, a nonconvex decay, or differences in measurement conditions. It does not by itself reject exchanging MADI, show that somas exist, or identify membrane exchange. A positive value does not establish time independence.

**How fragile is the sign?** With the two short-time shells held fixed, the median increase needed in the long-time cortical signal to bring $C$ to zero was **5.37% of that shell signal** (range 1.63–8.62%). This is a useful calibration target. A shared scanner or preprocessing effect can recur in all 14 people. Test run-specific baseline normalization, gradient nonlinearity, angular quadrature, shell registration, motion, partial volume and reconstruction bias. Use independent repeats and paired participant-level uncertainty. The archival per-shell discrepancy scale used in model scoring is not the standard error of a regional contrast.

### What the seven cross-dataset comparisons actually contain

The [selection code](../analysis/post_abstract_strategy/probes/window_test.py) thresholds the short-time apparent diffusivity at 1500 and the signal at 4750. The [transfer loader](../analysis/neuropil_waveform_pilot/realdata/run_joint18_transfer.py) takes the **whole selected class**, including its noncortical tissues. Reconstructing the mask reproduced the nine real and corrected-magnitude medians in the input CSV.

| Labels among the 379 selected CDMD voxels | Count |
|---|---:|
| Cortical gray matter | 93 |
| Caudate / putamen / hippocampus | 79 / 80 / 76 |
| Thalamus / cerebellar cortex / cerebral white matter | 23 / 17 / 11 |

All seven reuse **CDMD sub-002** and combinations of C2 sub-01, sub-02 and sub-03, with reconstruction or correction variants. They are seven dependent comparisons of a signal-selected class. They are neither seven independent replications nor seven anatomically matched cortical samples. Selection also conditions on two shells being evaluated and may favor agreement there. The separate anatomical P1.1 comparison and voxelwise fits remain informative. This correction does not apply to those masks.

One measurement detail deserves an explicit control. The second-moment correction computes $\sqrt{\max(\langle M^2\rangle-2\sigma^2,0)}$. Under ideal Rician noise it targets a root-mean-square directional amplitude before finite-sample and clipping effects. For directionally varying true signals this can exceed the arithmetic powder mean predicted by the model. Compare both observables using direction-resolved data or fit the magnitude likelihood before averaging. The size of this effect in the selected tissues is unknown.

## 3. The model comparison after matching estimators

Fixed amplitude sets the normalized baseline to one. Profiled amplitude lets each dataset choose a scale within specified bounds. The B2 modes use baseline measurements to constrain the scale, with either a shared baseline within the acquisition or separate C2 acquisition blocks.

Lower scores are better. For each pair, the transfer excess is the target sum of squared residuals divided by $0.010934^2$, less the target's own refit score. Amplitude travels with the source estimate. The entries below are **medians of pair-level scores**. Different models have different subtracted baselines. Report absolute target errors alongside excess errors. A smaller joint-minus-separate penalty can result partly from worse separate fits. None of these quantities alone is a calibrated test statistic or a complexity-adjusted measure of superiority.

### Best-fit predictions

The [source CSV](../analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/joint18_transfer_4way_race.csv) has separate point-estimate and posterior-prediction columns. The bank entry maximizes the fitting objective before quadrature weights are applied. “Best fit” avoids ambiguity about the meaning of MAP on a nonuniform grid.

| Fixed amplitude, seven comparisons | Joint score | Joint minus separate | CDMD → C2 excess | C2 → CDMD excess |
|---|---:|---:|---:|---:|
| Voronoi MADI | 19.46 | 16.82 | 46.98 | 22.42 |
| MADI + nonexchanging stick | 7.61 | 5.69 | 21.85 | 9.15 |
| SMEX | 2.94 | 2.19 | 2.98 | 7.39 |
| Five-parameter neuropil | 3.83 | 1.66 | 9.12 | 4.42 |

**The synthesis is correct** that neuropil has the lowest median joint-minus-separate penalty in three modes. SMEX has the lowest absolute joint score in all four. At fixed amplitude, the median separate sum is 0.85 for SMEX and 2.02 for neuropil. Medians of differences need not equal differences of medians.

| Fitting mode | CDMD → C2, SMEX / neuropil | C2 → CDMD, SMEX / neuropil | Neuropil lower in reverse, pair count |
|---|---:|---:|---:|
| Fixed amplitude | 2.98 / 9.12 | 7.39 / 4.42 | 7/7 |
| B2 shared | 3.00 / 8.61 | 7.48 / 8.00 | 5/7 |
| B2 four blocks | 3.06 / 8.73 | 7.37 / 8.99 | 3/7 |
| Profiled amplitude | 2.95 / 7.88 | 7.02 / 10.36 | 2/7 |

SMEX has lower median point-estimate error going forward in every mode and in reverse in three modes. The same ordering holds using absolute median transfer scores. The shared-B2 reverse comparison illustrates how a ranking of medians can disagree with a majority of paired comparisons. The small, reused sample and unequal parameter bounds preclude a population ranking. The SMEX and stick values are reaggregations of saved fits. Their optimizers were not rerun.

### Predictions averaged over the source posterior

Only neuropil has populated posterior-prediction columns in the original four-model table. The synthesis compares these with point estimates for the other models. This is a legitimate description of **different prediction pipelines**. It leaves the contributions of estimator and tissue model entangled.

I calculated the missing Voronoi predictions from the two stored libraries, using the original quadrature weights, source amplitudes and scoring conventions. Independently rebuilding the source weights from direct residual sums reproduced the archived point transfer errors and volume ratios for both banks, and the neuropil posterior transfer errors, to within $1.1\times10^{-11}$ in this environment. The independent arithmetic uses the project's signal extraction, shell definitions and paired banks. It cannot verify the underlying forward physics.

| Mode | CDMD → C2, Voronoi / neuropil | C2 → CDMD, Voronoi / neuropil |
|---|---:|---:|
| Fixed amplitude | 45.13 / 3.48 | 20.00 / 3.18 |
| B2 shared | 49.25 / 5.89 | 22.08 / 6.68 |
| B2 four blocks | 49.28 / 6.01 | 22.09 / 6.88 |
| Profiled amplitude | 44.41 / 3.91 | 19.44 / 2.81 |

**The improvement over Voronoi survives a like-for-like calculation.** This materially strengthens the original conclusion for this class of signals. How posterior-averaged SMEX compares remains open. A point or posterior-mean prediction also omits the width and calibration of the predictive distribution.

In the separate full-ribbon P1.1 comparison at fixed amplitude, the joint scores are 17.32 for Voronoi, 16.94 for neuropil, 17.98 for SMEX and 12.93 for MADI + stick. The CDMD side pools anatomical samples across 14 participants and the C2 side uses one participant's anatomical mask. Partial volume, TE, magnitude noise and sampling differences are plausible explanations. No completed control establishes that correction or erosion will close the gap. The two human comparisons bracket an important sensitivity to how the target tissue is defined.

### Does volume become invariant?

| Mode | Voronoi best-fit volume ratio | Neuropil best-fit soma-volume ratio | Neuropil posterior-mean soma-volume ratio |
|---|---:|---:|---:|
| Fixed | 0.493 | 1.102 | 1.116 |
| B2 shared | 0.493 | 1.105 | 0.838 |
| B2 four blocks | 0.493 | 0.666 | 0.822 |
| Profiled | 0.456 | 0.495 | 1.109 |

These are C2/CDMD ratios for the seven comparisons. The synthesis quotes the last column correctly. The profiled mode gives a stark counterexample to estimator-independent stability. At fixed amplitude the median C2 posterior mean soma volume is 0.938 pL and the median within-fit posterior SD is 0.786 pL. CDMD gives 0.841 and 0.387 pL. These SDs describe uncertainty within a fit, not between-person variation. In the separate voxelwise analysis the reported volume ratios are approximately 0.71–0.78.

Voronoi mean cell volume and neuropil spherical soma volume are different physical targets. Even within neuropil, $E[R_s^3]$ generally differs from $E[R_s]^3$. Averaging a positively skewed volume distribution can hide a large shift in its best fit. The bank uses a uniform radius range of 3–10 µm, a fixed neurite radius and a prescribed extracellular diffusivity. Compare posterior and prior widths, profile likelihoods, alternate radius/volume priors and a soma-free submodel. Define an equivalence margin before testing invariance. Report prediction and parameter recovery side by side.

## 4. What the digital substrates prove, and where they stop

### A particularly strong negative control

The saved [archetypes](../analysis/post_abstract_strategy/neuropil_phantom_validation/tables/archetypes_summary.csv) include substrates with **zero membrane permeability**. With fixed amplitude, the cortical archetype yields fitted Voronoi $k_{io}=8$ and $16\,\mathrm{s^{-1}}$ across the two windows. A soma-free straight-neurite archetype at $v_i=0.70$ gives 15 and $23\,\mathrm{s^{-1}}$ and a fitted volume ratio of 0.577. Its posterior volume means ± within-fit SDs are **0.342 ± 0.033 pL** and **0.193 ± 0.020 pL**, despite the absence of any soma or finite whole-cell volume in that substrate. These are counterexamples to interpreting every positive point estimate as membrane flux. Calling them statistically significant detections would require a null-calibrated decision rule.

The two observations have different implications. A closed-cell model applied to these substrates can produce positive fitted exchange even when the true neurites are straight and impermeable. To explain a **decrease in the measured signal itself** with time requires additional physics or a measurement effect beyond time-independent ideal sticks. Explaining fitted exchange bias and explaining the human time dependence are separate tasks.

### Is there a sharp boundary at 65–70% soma?

I recalculated agreement and accuracy from the [1,024-point Sobol table](../analysis/post_abstract_strategy/neuropil_phantom_validation/tables/sobol_phase_diagram.csv). Here $\phi$ is the fraction of intracellular volume assigned to spheres. The whole-voxel fraction in the substrate is $v_i\phi$. As a descriptive stress test I used a ratio of 0.8–1.2 for agreement and the same tolerance relative to the known sphere volume for each fitted size. This is an illustrative choice, neither a biological threshold nor a clinical accuracy target.

| Fixed-amplitude subset | Total | Windows agree | Both estimates within 20% of sphere volume | Pass both tests |
|---|---:|---:|---:|---:|
| $\phi\ge0.80$ | 205 | 142 | 91 | 77 |
| Also $R_s^2/(2D_i)\le13$ ms | 136 | 105 | 61 | 51 |

The reported high-soma median ratio of 1.082 is correct. In the restricted subset, **54 of 105 agreeing fits** miss the sphere-size tolerance in at least one window. Sphere volume is a reference for the soma component. It is not ground truth for an entire connected cell. Even the pure-soma example with $R_s=3\,\mu\mathrm m$, $D_i=2$ and $\kappa=0.03$ returns 0.083 pL at both timings versus a known 0.113 pL. Conversely, the simulated glioma-core example recovers volume closely (1.414 pL versus 1.437 pL), while returning $v_i=0.963$ in both windows versus 0.85 in the substrate.

In successive five-percentage-point bins from $\phi=0.55$ to 0.80, fixed-amplitude agreement rates are approximately 44%, 69%, 57%, 69% and 78%. This supports a trend with overlap. It leaves open a sharper transition conditional on other parameters. A median close to one can also result from a mixture of upward and downward biases. A Sobol grid describes its chosen parameter space, not the prevalence of accurate estimates in patients.

**Check the proposed timescale.** Taking $R_s^2/(2D_i)\le13$ ms literally gives $R_s\le6.84$ µm at $D_i=1.8$ and $R_s\le8.06$ µm at 2.5. The 8.5 µm suggestion is an empirical heuristic. The diffusion displacement time and the sphere's slowest relevant correlation time also have different prefactors. Test dimensionless pulse width $D_i\delta/R_s^2$, separation $D_i\Delta/R_s^2$, permeability $\kappa R_s/D_i$, and encoding strength $qR_s$ against continuous signed and absolute errors. Compare a smooth model with a change-point model on held-out substrates before naming a boundary.

### How realistic is the simulation?

The [pilot specification](../analysis/neuropil_waveform_pilot/SPEC.md) uses finite spheres, straight cylinders of fixed 0.5 µm radius, shared membrane permeability, $D_e=3/(1+0.8v_i)$ and, in production, a fresh isotropic axis on neurite re-entry. Most of the 1,120 paired entries use an effective extracellular medium. There are 16 explicitly packed cross-checks and 16 companion entries. These checks are valuable, but the production substrate lacks connected soma–dendrite trees, spines, separate glial environments and a distribution of process calibers. The packed checks cover a restricted packing and soma-fraction range.

SMEX and neuropil differ in more than the presence of a soma. Some implementations retain local orientation across exchange events, and free versus prescribed extracellular diffusivity changes the fit. Powder averaging removes the absolute orientation of isolated equivalent fibers in the ideal limit. It does not erase correlations between orientations encountered along one water trajectory. This matters particularly when explaining white-matter performance. Isolate each modeling difference before attributing improved predictions to somas.

The [numerical audit](../analysis/priority1_audits/SUMMARY_REPORT.md) reports a step-size discrepancy of 0.0408 in a tight-cleft test at $v_i=0.96$, $V=0.4$ pL and $k_{io}=25\,\mathrm{s^{-1}}$. This is close to some inferred C2 geometries, although the rate and other conditions need not match. Measure posterior mass in regions with demonstrated numerical sensitivity. A single test cannot establish the error over that entire region. Numerical accuracy of the Voronoi library and surrogate accuracy of the five-parameter bank require separate checks.

## 5. Restriction, exchange and the disputed 80%

For rectangular PGSE, $b=(\gamma G\delta)^2(\Delta-\delta/3)$. Holding $b$ and pulse width $\delta$ fixed while increasing separation $\Delta$ lowers gradient amplitude $G$. In a compact impermeable compartment explored well before the second pulse, the displacement no longer grows like free diffusion. Reducing the gradient can therefore raise its signal. In the wide-pulse, long-separation, weak-dephasing sphere limit, the attenuation scales as

$$
-\log S_i\ \propto\ \frac{b\,R^4}{D_i\,\delta(\Delta-\delta/3)}.
$$

This is an asymptotic illustration. The full extracellular signal, size distribution, exchange and finite-pulse effects can change the behavior. A straight ideal stick with Gaussian axial diffusion has constant signal at fixed $b$ and orientation. In exchanging tissue, water can leave an environment where it was weakly attenuated and enter one where it is strongly attenuated. That can lower the high-b signal. [Olesen et al.](https://doi.org/10.1016/j.neuroimage.2022.118976) already developed this sign argument. Its application here is to the magnitude and portability of a particular library's inferred rate.

I re-read the saved CDMD library at 4250 and located downward crossings by interpolation between adjacent rates. The three nearest nodes are those requested by the [original probe](../analysis/post_abstract_strategy/probes/d0_probe2.py).

| Actual volume, pL | Ratio at zero efflux | Rate for ratio 1, s⁻¹ | Rate for ratio 0.90, s⁻¹ | First / second rate |
|---:|---:|---:|---:|---:|
| 0.815 | 2.014 | 50.10 | 61.90 | 0.809 |
| 0.754 | 1.936 | 39.55 | 49.39 | 0.801 |
| 0.697 | 1.861 | 35.45 | 44.33 | 0.800 |

**Keep the quantitative observation.** About four-fifths of the model rate needed to reach a ratio of 0.90 is already required to reach a flat ratio at these three geometries. This is a reproducible property of the library along a path with geometry held fixed. The absolute crossing rates differ substantially.

**Remove the physiological subtraction.** Nothing in this calculation decomposes biological flux into a spurious 50 and a true 12 s⁻¹. The model is nonlinear, the geometry was estimated, and water in a real restricted exchanging cell can require a genuine flux to counter a genuine restriction effect. Test the fraction over the data-supported geometry range, b-values and timings. A good figure would plot both crossings instead of labeling part of human exchange as an artifact.

### What a permeability estimate means

The production geometry implies $k_{ne}=2\kappa/r_n$ and $k_{se}=3\kappa/R_s$. At $\kappa=0.034\,\mu\mathrm m/\mathrm{ms}$, $r_n=0.5\,\mu\mathrm m$, $R_s=6\,\mu\mathrm m$, these are **136 and 17 s⁻¹**, with reciprocal times **7.35 and 58.8 ms**. These are nominal compartment-specific outflow scales. Converting the same fitted permeability into two rates does not supply two independent biological measurements. Sensitivity to the assumed radius matters. A rate may be well constrained while permeability and radius remain confounded.

In an equilibrated two-site model, $t_\mathrm{ex}=1/(k_{io}+k_{oi})$, whereas the inside residence time is $1/k_{io}$. Detailed balance gives $t_\mathrm{ex}=f_o/k_{io}$ when the fractions sum to one. A three-site network generally has two nonzero relaxation rates, with waveform-dependent weights. Neither a single NEXI time nor a FEXI apparent exchange rate has a universal conversion to the neuropil neurite lifetime. The inverse of a fraction-weighted efflux is also generally different from a fraction-weighted mean of lifetimes. Keep permeability in length/time units. Name the compartment and direction whenever reporting a rate.

## 6. What the literature supports, challenges and leaves open

This is a targeted review of primary papers, including abstracts and accessible full-text sections. It is not proof that no earlier study made a similar observation. The reviewer reactions below are my assessment, not statements by the cited researchers.

### The nearest precedents

| Work | Consequence for this paper |
|---|---|
| [Novikov et al., *On modeling*](https://doi.org/10.1002/mrm.27101), [theory and parameter estimation](https://arxiv.org/abs/1612.02059), [Jelescu et al., degeneracy](https://pubmed.ncbi.nlm.nih.gov/26615981/) | Ambiguity and scale-dependent effective parameters are established ideas. Show a specific failure with known truth, its physical cause and a useful diagnostic. Improving one Fisher eigenvalue does not establish global uniqueness. |
| [Lee, Fieremans & Novikov, varying pulse width](https://arxiv.org/abs/1707.09426) and [MEMENTO](https://pmc.ncbi.nlm.nih.gov/articles/PMC7615259/) | Testing new acquisitions is established practice. Lee's study is an especially useful blueprint for designing a change in pulse width that separates mechanisms fitting the original data. |
| [Jelescu et al., NEXI](https://arxiv.org/abs/2108.06121) and [Olesen et al., SMEX and SANDIX](https://doi.org/10.1016/j.neuroimage.2022.118976) | Exchanging neurites, the high-b time trend and combining soma with neurite exchange all have precedent. A new Monte Carlo implementation must show which extra physics changes a genuinely held-out prediction. |
| [Palombo et al., SANDI](https://pmc.ncbi.nlm.nih.gov/articles/PMC8543044/) and [human high-gradient cortical mapping with exchange](https://www.sciencedirect.com/science/article/pii/S1053811925002617) | A restricted soma signal is a serious alternative, especially at short times. Include SANDIX or an equivalent impermeable-soma comparator before arguing for permeable somas. |
| [Mezzano et al., 26-participant CDMD comparison](https://doi.org/10.1002/mrm.70507) | Four gray-matter models have already been compared in this dataset. NEXI and SMEX performed well, and noise treatment mattered even for real-valued data. A CDMD model leaderboard by itself offers limited novelty. |
| [Chan et al., 500 mT/m NEXI](https://pubmed.ncbi.nlm.nih.gov/39763747/) | A Connectome 1–compatible and a Connectome 2 protocol in the same cohort gave different exchange estimates. The investigators identified residual noise-floor bias as a plausible reason. Same-subject sampling alone cannot isolate geometry. Their measurements are a potential external validation opportunity if the required data and metadata can be obtained. |
| [Jallais et al., Bayesian analysis](https://doi.org/10.1162/IMAG.a.1317) and [Oliveira et al., numerical validation of NEXI](https://doi.org/10.1162/IMAG.a.1381) | The first documents uncertainty in exchange and soma estimates. The second found that even a small soma component could substantially bias an estimated exchange time in its substrates. A soma-free model can predict well while misestimating exchange. The strongest case for the fifth parameter is improved recovery under controlled tests. |

### Why the field has room for competing explanations

[Lee et al.](https://www.sciencedirect.com/science/article/pii/S1053811920305401) found human gray-matter time dependence consistent with structural disorder and raised difficulties for a simple exchange explanation. [Jelescu et al.](https://arxiv.org/abs/2108.06121) reported little diffusivity change and more appreciable kurtosis decay in their rat gray-matter window, favoring exchange. These studies sampled different tissues and regimes. In a mixture of locally Gaussian pools, exchange can reduce the spread of diffusivities sampled along a trajectory and hence reduce kurtosis while leaving the equilibrium mean diffusivity unchanged. Structural disorder along a process can make the diffusivity itself time dependent. Both mechanisms can coexist.

**Use the lower-b shells as an independent constraint.** Test whether each model that reproduces the high-b decrease also predicts the low-b diffusivity and, where the b-range supports it, kurtosis. Use a consistent finite-pulse model and check the sensitivity to the fitted b-range. With only two diffusion times, estimating a universal time exponent or several exchange times would be fragile. Do not extrapolate a truncated low-b expansion to 9850.

[Şimşek et al.](https://doi.org/10.1002/nbm.70382) found that diffusion between an impermeable dendrite and its spines can produce exchange-like single-encoding signals. In some low-contrast regimes, fitted rates were underestimated. [Chakwizira et al.](https://doi.org/10.1002/nbm.70315) demonstrated promising separation using double encoding and time-dependent exchange modeling in specific substrates. [Kiselev & Li, preprint](https://arxiv.org/abs/2601.20657) found multiexponential FEXI recovery even in impermeable reconstructed neurons. The apparent time depended on the mixing-time range and fitting assumptions. Their culture-based permeability estimate is a useful challenge to the much faster apparent cortical rates, with substantial differences in tissue, measurement and interpretation.

Together these papers support the synthesis's concern about **geometric exchange**. They do not establish a universal negative signal derivative for all bending, branching, swelling and spines, or a universal upward bias in a three-parameter Voronoi fit. Even when a shape adds exchange-like signal contrast, several fitted parameters can absorb it. Do not assign a sign to the fitted rate without testing the geometry and acquisition in question.

### The metabolic interpretation needs its own evidence

[MADI I](https://doi.org/10.1002/nbm.4781) and [MADI II](https://doi.org/10.1002/nbm.4782) motivate a relationship between water efflux and sodium-pump activity. [Earlier neural-tissue experiments](https://pmc.ncbi.nlm.nih.gov/articles/PMC10032361/) supported an active-transport interpretation. [Later work on passive exchange](https://pmc.ncbi.nlm.nih.gov/articles/PMC13419834/) found evidence for predominantly passive exchange in viable ex vivo neonatal mouse spinal cord and implicated changes in the relative contributions of pathways as extracellular volume changes. [Simultaneous optical and NMR measurements](https://pmc.ncbi.nlm.nih.gov/articles/PMC12930448/) support sensitivity to physiological changes without making every exchange measure specific to one mechanism.

This is a genuine challenge to the *specificity* of a metabolic interpretation. The later experiments do not directly settle adult human cortical PGSE. Track the chain of inference explicitly.

1. Does the signal indicate that water experiences different environments over time?
2. Can movement within cells be separated from transmembrane transport?
3. If membrane transport is present, can passive and activity-dependent contributions be separated?
4. Is there an independently tested calibration to sodium-pump turnover?

The current study addresses the first question and exposes ambiguity in the second. Analyze the stability of the derived $k_{io}V$ and $\rho k_{io}V$ products from the **joint** fit, since correlated errors may cancel or compound. Neither stability nor association with anatomy establishes a metabolic calibration.

### Is the idea already disproved or already published?

I found no direct disproof of the narrow claim about timing-dependent closed-cell fits. Several broader claims would repeat established results. The candidate contribution is the combination of **a particular whole-cell interpretation, a quantitative failure in known substrates, uncertainty on the same parameter axes, and an experimentally testable prediction of when the interpretation fails**. Independent validation of that prediction would be much more persuasive than a more elaborate library alone.

## 7. The paper I would submit

### Four main figures

1. **Human time dependence.** Paired dots for the 14 cortical and white-matter contrasts, with zero marked. Beside them, show the measured shells used to construct the contrast in one participant. Put interpolated ratios and repeat-session results in supporting material.
2. **Precision and prediction.** Show single- and two-time profiles along the approximately constant-$\rho V$ direction. Beside them, show frozen predictions and signed residuals at a held-out timing. Keep scanner, participant and reconstruction differences explicit.
3. **Known truth.** Display the impermeable straight-neurite example, a pure-sphere example with a stable biased estimate, and a soma-rich example with accurate volume. Plot the zero-efflux and flat-ratio crossings. Show the distribution of continuous errors across the Sobol space.
4. **What extra tissue physics buys.** Report absolute held-out errors for Voronoi, SMEX, SANDIX and neuropil under common estimators. Separate prediction from uncertainty in soma volume and exchange. Display the anatomical comparison even if the apparent advantage disappears.

Use minimal labels on the figures and put assumptions in captions. Reserve clinical waveform optimization, glioma, algorithm speedups and full mapping demonstrations for supporting material or follow-up work.

### Priority order using existing data

| Priority | Analysis | Result that would change the argument |
|---|---|---|
| 1 | Lock the contrast and masks, repeat on CDMD retest data where available, and assess baseline, gradient and angular effects. Use participant-level comparisons and spatial blocks for uncertainty within regions. | If correction or retesting removes the pattern, demote the human trend and investigate its acquisition dependence before claiming a tissue mechanism. |
| 2 | Fit one timing and predict the other within each participant, then reverse. Compare with holding out shells within each timing. Carry the full range of predictions permitted by a single-time fit. Use joint fits across both times as a distinct test. | If a credible set of closed-cell fits predicts the other timing, failure of a single best fit demonstrates instability. Stronger evidence of model inadequacy requires a miss across the plausible set. |
| 3 | Rebuild cross-dataset comparisons using anatomy-only cortical masks, comparable cortical depth and tissue fractions, both reconstruction variants where available, and identical directional observables. Never select voxels by the held-out shells. | If differences disappear, the mixed-class comparison remains a useful sensitivity analysis but cannot establish a cortical geometry effect. |
| 4 | Report the same point, posterior-mean and predictive-distribution scores for each model. Match nuisance handling, document bounds and prior sensitivity, and use absolute held-out score as the primary endpoint. | If SMEX matches neuropil, claim evidence for neurite-like motion. Treat the incremental value of somas as unresolved. |
| 5 | Tabulate agreement, size error and rate error separately, including zero-permeability controls and numerical-risk flags. Repeat across tolerances and examine the dimensionless variables above. | If no sharp change point survives, report continuous trends. If error tracks numerical-risk regions, narrow the claim accordingly. |

Choice of uncertainty model matters. The fixed score scale is a useful common yardstick, but correlated errors from normalization, reconstruction and region averaging violate a naive independent-shell interpretation. Under B2 the fit objective differs from the unweighted residual score reported in the transfer table. Avoid nominal $\chi^2$ significance or an AIC verdict without a defensible likelihood and consistent treatment of nuisance parameters. The reported voxelwise +4 penalty is a useful sensitivity comparison. It cannot determine the true number of tissue compartments.

For confirmation, specify a meaningful effect size and equivalence margin using repeatability and the intended use. Separate participants used to choose the test from those used to evaluate it. The same subjects, repeated correction methods and thousands of neighboring voxels cannot substitute for independent people.

### What different reviewers are likely to say

| Perspective | Likely praise | Hardest objection | Best response |
|---|---|---|---|
| Diffusion theory | You exploit timing to test a physical interpretation. | Which length or time does the fitted volume follow? | Derive a scaling prediction and vary pulse width independently of separation. |
| Exchange modeling | Impermeable controls expose a real specificity problem. | Why should SMEX, FEXI and MADI rates agree? | Specify their observables, directions, lifetime definitions and mixing assumptions. |
| MADI developer | You recover important features of the published single-time behavior. | Your library, waveform and inference differ from the original. | Document those differences, use matched conditions where possible and restrict conclusions to what was tested. |
| Statistician | You separate repeatability, precision and prediction. | The comparisons reuse people and the estimator changes with the model. | Use independent validation, paired errors, common estimators and calibrated predictive intervals. |
| Neuroanatomist | The shape hypothesis is experimentally meaningful. | A disconnected sphere is a poor stand-in for a complete neuron or glioma cell. | Define the size target and use independent morphology measurements before interpreting cell counts. |

## 8. Research beyond the first paper

**The cleanest test of the whole-cell hypothesis.** In future work, compare long, otherwise identical process segments with different distant connections or lengths. Keep local caliber, orientation, permeability and process fraction constant. Changing which distant branches belong to which cell changes whole-cell size or number while preserving local trajectories over short intervals. Predict how much signal difference could remain detectable as a function of diffusion length and distance to a changed connection. This can start as a diffusion first-passage calculation. It tests the information available about cell identity even with a perfect forward solver.

**The most informative human timing experiment.** Use the same participants, scanner, anatomical masks, b-values, echo time and reconstruction. Cross at least two pulse widths with several separations, subject to hardware constraints. Fit a subset and predict a timing combination withheld in advance. Include shared-b shells and, if feasible, shared-q pairs. Equal b and equal q ask different physical questions. Existing CDMD short/long pairs 1500/4250 and 3450/9850 are approximately matched in $q=\gamma G\delta$ and merit an exploratory check. They do not isolate intracellular water or fully cancel exchange. A four-time WAND analysis is also exploratory because b and timing change together.

**The decisive next exchange experiment.** Choose waveforms that maximize disagreement between plausible permeable and impermeable branched models *after* accounting for nuisance parameters. This differs from optimizing precision inside one model. Compare linear and spherical tensor encoding with controlled temporal spectra. For double diffusion encoding, vary relative direction and mixing time. Include unfiltered references, relaxation controls and tests of sensitivity to the recovery fitting window. [Free-waveform human experiments](https://arxiv.org/abs/2304.02764) offer a precedent. Neither spherical encoding nor a successful FEXI recovery fit uniquely identifies membrane transport.

**What the clinical pilot justifies.** The [decision report](../analysis/neuropil_waveform_pilot/PILOT_DECISION_REPORT.md) motivates further design work. The quoted 11.2% false-detection result applies to the deep-white-matter archetype with relaxation mismatch. The zero detections apply to the tested realizations and decision criterion. The simulated relaxation perturbation was derived from a nonexchanging approximation. At a common echo time, different tissue $T_2$ values still reweight the visible compartments. Stimulated-echo mixing can add $T_1$ effects. Reassess performance with relaxation and hardware limits before adopting the 180-volume allocation. The reported Cramér–Rao bound describes local model-conditional precision, not demonstrated human accuracy.

**Glioma should be an independent validation study.** A high density of nuclei is not equivalent to a high intracellular fraction in compact bodies. Processes, extracellular fluid, necrosis, infiltrating normal tissue and treatment can all affect the signal. [Tumor cytometry work on exchange bias](https://pmc.ncbi.nlm.nih.gov/articles/PMC5183568/) and [CEXI](https://doi.org/10.1002/mrm.29720) are relevant comparators. If independent morphology becomes available, test whether timing agreement predicts measured size accuracy, including negative cases. Without that reference, call the result a regional timing response.

**What would genuinely change the field?** A transferable rule that predicts, *before* looking at a new scan or tissue reference, when a cellular interpretation will fail and what extra encoding resolves the ambiguity. A robust demonstration that no accessible local measurement can recover whole-cell identity in a given regime would be valuable in its own right.

## 9. Reproducibility and limits of this audit

- Recalculated from stored signals or banks: tissue composition, shell contrasts, two interpolation methods, restriction crossings, Voronoi and neuropil best-fit transfer and volume ratios, and posterior-averaged transfer for both.
- Reaggregated from saved results: joint and separate scores, SMEX and stick results, posterior SDs and phantom error summaries. Inspected fit definitions and original MADI passages. No optimizer rerun for SMEX, new trajectories, surrogate training, raw scanner reconstruction or new biological validation.
- Additional claims from the synthesis, including the original Fisher analysis, prior coverage, clinical precision and glioma fit statistics, were not independently rerun. They should be described as project results, subject to their original assumptions.
- The script below is self-contained apart from the repository and existing data. Run from the repository root in its Python environment with bytecode disabled. It prints results to standard output. The large stored libraries and region files may be absent in a lightweight checkout. The helper that loads the original comparisons also reads the anatomical P1.1 files. Some arrays use object labels, so use only trusted project inputs.

<details>
<summary>Executable audit of the principal numerical results</summary>

```python
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from analysis.neuropil_waveform_pilot.realdata import run_joint18_transfer as t
import window_test as wt

J = Path(t.BANK_PATH).parent
r = pd.read_csv(J / "joint18_transfer_4way_race.csv")
r = r[r.group.eq("Human_7_comparators")]
keys = ["model", "mode", "pair_id"]
assert len(r) == 112 and not r.duplicated(keys).any()
print("PP entries per model", r.groupby("model").excess_tr_PP_CDMDtoC2.count())
dnames = ["CDMDtoC2", "C2toCDMD"]
print(r.groupby(keys[:2])[["chi2_joint_18", "V_ratio", "post_V_ratio"] +
      ["excess_tr_" + d for d in dnames]].median().round(4).to_string())

# Recreate CDMD selection on exactly the real/magnitude matched sample.
R, M = [np.load(t.WORK / ("cdmd_sub-002_ses-01_" + k + ".npz"), allow_pickle=True)
        for k in ("real", "mag")]
ix = {tuple(x): i for i,x in enumerate(R["shells"])}
k = ix[(19,50)]
diff = np.diff(M["half"][k],axis=0).ravel()
sig = np.zeros_like(diff,dtype=float)
for i in np.unique(R["tissue"]):
    sel = R["tissue"] == i
    x = diff[sel]
    sig[sel] = 1.4826*np.median(abs(x-np.median(x)))*np.sqrt(M["n_dirs"][k].sum())/2
ids = [ix[p] for p in t.SH_CDMD]
Y = np.sqrt(np.maximum(M["msq"][ids]-2*sig**2,0))
sel = wt.class_rule(Y[0],Y[3])
print("CDMD labels", dict(zip(R["tissues"],np.bincount(R["tissue"][sel],
                                                        minlength=len(R["tissues"])))))
win = pd.read_csv(t.WORK/"window_test_signals.csv",index_col=0)
for label,signals in [("CDMD real",R["full"][ids]),("CDMD mag 2nd-moment",Y)]:
    np.testing.assert_allclose(np.median(signals[:,sel],axis=1),win[label],atol=1e-7)

# Full anatomical region means, one contrast per participant.
a = []
for f in sorted(t.P11_DIR.glob("sub-*_roi_a8_fullmeans.npz")):
    z = np.load(f)
    np.testing.assert_equal(z["triples"][:,1:],t.SH_CDMD)
    a.append(z["means"])
a = np.array(a,dtype=float)
assert len(a) == 14
C = a[:,:,6]-1.4*a[:,:,3]+.4*a[:,:,4]
p = a[:,:,6]/np.exp(PchipInterpolator(t.B_SHORT,np.log(a[:,:,:5]),axis=2)(4250))
u = a[:,:,6]/(a[:,:,2]**(5/13)*a[:,:,3]**(8/13))
print(z["region_names"],np.median(C,0),(C<0).sum(0),sum(C[:,0]<C[:,1]))
print("log-linear, log-PCHIP",np.median(u,0),np.median(p,0))

H = t.WORK.parent/"neuropil_phantom_validation"/"tables"
s = pd.read_csv(H/"sobol_phase_diagram.csv")
s = s[(s["mode"]=="a_fixed") & (s.phi_soma>=.8)]
for g in [s,s[s.R_s_um**2/(2*s.D_i_um2_ms)<=13]]:
    good = lambda x: x.between(.8,1.2)
    stable = good(g.V_C2/g.V_CDMD)
    ref = (4*np.pi/3000)*g.R_s_um**3
    close = good(g.V_CDMD/ref) & good(g.V_C2/ref)
    print("n, stable, both close, intersection",len(g),stable.sum(),
          close.sum(),(close&stable).sum())

# Recompute both bank estimators using direct residual sums.
# Block amplitudes are collapsed for transfer exactly as in the source script.
def fit(y,X,q,mode,side):
    if mode.startswith("B2"):
        blocks = t.CDMD_BLOCK if side==0 else (t.C2_SHARED_BLOCK if mode=="B2_shared" else t.C2_4BLOCKS)
        Q, logdet, asum, sw, rss = 0., 0., 0., 0., 0.
        for ids,b0 in blocks:
            x, u, w = X[:,ids], y[ids], t.N_DIR_9[ids]
            denom = b0+(x*x)@w
            v = (b0+x@(u*w))/denom
            assert np.all(v>0)
            sq = (x*v[:,None]-u)**2
            Q = Q + sq@w + b0*(1-v)**2
            logdet = logdet+np.log(denom)
            rss = rss+sq.sum(1)
            asum = asum+(b0+w.sum())*v
            sw += b0+w.sum()
        amp = asum/sw
        ll = -.5*(logdet+9*np.log(Q))
    else:
        amp = np.ones(len(X)) if mode=="a_fixed" else np.clip(
            (X@y)/(X*X).sum(1),.8,1.25)
        rss = ((X*amp[:,None]-y)**2).sum(1)
        ll = -.5*rss/t.SIGMA_M**2
    best = np.argmax(ll)
    wgt = np.exp(ll-ll.max())*q
    return best,amp,wgt/wgt.sum(),rss[best]/t.SIGMA_M**2

pairs = [z for z in t.load_all_pairs() if z["group"]=="Human_7_comparators"]
L = [t.pas.Lib(t.WORK/name,vi_min=.40,vi_max=.99) for name in
     ["lib_d8_D19-49_allb_rhoV2x.npz","lib_d6_D13-30_allb_rhoV2x.npz"]]
for key in ["rho","V","vi","kio","q"]:
    np.testing.assert_equal(getattr(L[0],key),getattr(L[1],key))
bank = np.load(t.BANK_PATH)
sets = [("Voronoi_MADI",[L[0].signals(t.SH_CDMD),L[1].signals(t.SH_C2)],L[0].q,L[0].V),
        ("Neuropil_5D",[bank[k].astype(float) for k in ["S_cdmd","S_c2"]],1.,
         (4*np.pi/3000)*bank["theta"][:,2].astype(float)**3)]
lookup = r.set_index(keys)
for model, sigs, q, volume in sets:
    for mode in r["mode"].unique():
        vals, err = [], []
        for pair in pairs:
            row = lookup.loc[model,mode,pair["pair_id"]]
            y = [pair["y_cdmd"],pair["y_c2"]]
            f = [fit(y[i],sigs[i],q,mode,i) for i in range(2)]
            err.extend([abs(volume[f[1][0]]/volume[f[0][0]]-row.V_ratio),
                        abs((f[1][2]@volume)/(f[0][2]@volume)-row.post_V_ratio)])
            pp = []
            for i,d in enumerate(dnames):
                j = 1-i
                k,amp,wgt,_ = f[i]
                score = lambda pred: np.sum(((pred-y[j])/t.SIGMA_M)**2)-f[j][3]
                err.append(abs(score(amp[k]*sigs[j][k])-row["excess_tr_"+d]))
                pp.append(score((wgt*amp)@sigs[j]))
                if model=="Neuropil_5D":
                    err.append(abs(pp[-1]-row["excess_tr_PP_"+d]))
            vals.append(pp)
        print(model,mode,"median PP excess",np.median(vals,0),"max discrepancy",max(err))
        assert max(err)<1e-5

lib = L[0]
S = lib.signals([(19.,4250.),(49.,4250.)])
for density,vol in [(1.12,.82),(1.14,.76),(1.17,.69)]:
    dist = np.log(lib.rho/density)**2+np.log(lib.V/vol)**2
    ii = np.flatnonzero(np.isclose(dist,dist.min()))
    ii = ii[np.argsort(lib.kio[ii])]
    ratio = S[ii,1]/S[ii,0]
    print(density,vol,"actual",lib.rho[ii[0]],lib.V[ii[0]],"zero",ratio[0])
    for level in [1,.9]:
        for k in np.where((ratio[1:]<level)&(ratio[:-1]>=level))[0]:
            print(level,np.interp(level,ratio[[k+1,k]],lib.kio[ii[[k+1,k]]]))

for mode,g in r.groupby("mode"):
    print(mode,g.groupby("model")[["chi2_sep_sum","delta_chi2_joint_minus_sep"]].median())
    for d in dnames:
        x = g.pivot(index="pair_id",columns="model",values="excess_tr_"+d)
        print(d,"neuropil below SMEX",sum(x.Neuropil_5D<x.SMEX))
        print("absolute target errors",g.groupby("model")["chi2_tr_"+d].median())
print("Long shell offset %",np.percentile(-100*C[:,0]/a[:,0,6],[0,50,100]))
print("Ratios below one", (u<1).sum(0), (p<1).sum(0))
med = []
for f in sorted(t.P11_DIR.glob("sub-*_roi_a8.npz")):
    z = np.load(f)
    x = z["measured"].astype(float)
    c = x[:,6]-1.4*x[:,3]+.4*x[:,4]
    med.append([np.median(c[z["region"]==i]) for i in [0,1]])
print("Negative sample medians", (np.array(med)<0).sum(0))
n = pd.read_csv(J/"neuropil5d_joint18_params.csv")
n = n[(n["mode"]=="a_fixed") & n.group.eq("Human_7_comparators")]
print(n.filter(regex="V_soma_pL$").median())
x = pd.read_csv(H/"sobol_phase_diagram.csv")
x = x[x["mode"]=="a_fixed"]
print("Agreement by soma bin",x.V_ratio.between(.8,1.2).groupby(
    pd.cut(x.phi_soma,np.arange(.55,.81,.05)),observed=True).mean())
print("High-soma median ratio",s.V_ratio.median())
ar = pd.read_csv(H/"archetypes_summary.csv")
ex = ar[(ar["mode"]=="a_fixed") & (ar.label=="smex_stick") &
        (ar.kappa_m_um_ms==0) & (ar.v_i==.70)]
print(ex[["post_V_CDMD","post_V_CDMD_sd","post_V_C2","post_V_C2_sd"]])
```

</details>
