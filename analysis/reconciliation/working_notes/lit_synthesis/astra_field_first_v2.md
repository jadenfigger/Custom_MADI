# What does the exchange clock measure?

**Field-first research strategy · v2 | Diffusion and water-exchange MRI**

## Decision

Fund an experiment that can reject a membrane interpretation even when the fitted exchange map looks excellent. Its primary endpoint should be **how the measured recovery changes when the preparation changes**, with one preparation held out. Retain the best simple exchange model as a predictive baseline. Promote its time constant to a membrane rate only where an independent transport measurement and geometry controls support that conversion.

Two independent failures motivate this choice. A sealed neuron can recover after filtering. A human cortical dataset can yield similar regional maps and very different absolute times. The first failure survives perfect measurement. The second can survive biologically adequate modeling. Solving either alone leaves the other intact.

This assessment uses the 49 distilled records listed below. Bracketed numbers follow their index order. Calculations and proposed tests are my deductions. Evidence refers to the supplied records, including their version and substrate limits. No earlier synthesis or project implementation was used.

## 1. Two observations that change the research priority

### A clock can run inside a sealed cell

Kiselev and Li [24, accepted-postprint record, Fig. 4 and leakage simulations] solved the diffusion problem on four reconstructed human neurons. After a filter preferentially attenuates some locations, magnetization redistributes between differently oriented or differently restricted regions of the same connected cell. Detection samples that evolving distribution. No crossing of the outer membrane is necessary.

At zero permeability, fitting the first three mixing times (5, 10, 20 ms) gave a time near **200 ms** when the limiting diffusivity was fixed and **12–15 ms** when it floated. The latter fit has three parameters for three observations. Its apparent precision says little about the extrapolated plateau. Extending the window exposed modes lasting seconds. Cell 4 had a slowest time of 23 s. Adding permeation and idealized extracellular water actually **lengthened** the fixed-plateau fitted time in both cells examined. A monotonic calibration of that estimator against permeability can therefore fail even in simulation.

Three limits matter. The meshes were soma-heavy (71–81% by volume), the shortest times were mesh-sensitive, and this was double-PGSE FEXI. The numerical resemblance to Chan's cortical SDE estimate near 13 ms [9] establishes no common origin. The independent bridge to SDE comes from Simsek [40]. Impermeable spiny branches mixed with an isotropic external signal produced apparent NEXI times of 10–100 ms at 3 ms pulse width. At 15 ms the apparent rates fell below 10 per second in the reported range. Smooth branches, spines and whole trees need separate controls.

Chakwizira [8] supplies a constructive counterpoint. In the tested spine plus virtual extracellular model, multi-mixing-time DDE with transient kurtosis could separate spine-density and permeation effects, with instability at fast exchange and high density. The immediate question is whether this separation survives the long branch modes of [24]. A transient assigned to spines can leave slow intracellular modes in the fitted membrane channel.

### Agreement on the map can coexist with disagreement on the scale

Mezzano [27, Table S1 and Figs. 3–6] provides a human benchmark on Huang's CDMD resource [18]. These are **cortical ribbon means**, in ms, for two diffusion separations (19 and 49 ms).

| Model | Phase-corrected real data | Magnitude with Rician-mean correction | Ratio of means |
|---|---:|---:|---:|
| NEXI | 65.86 | 29.39 | 2.24 |
| SMEX | 39.94 | 21.08 | 1.89 |
| SANDIX | 38.68 | 26.15 | 1.48 |

The panels differ in sample size (14 versus 24–25). These ratios describe analyses of a common resource. They cannot isolate a processing effect or diagnose a Rician floor in the real channel. There was no scan–rescan test here. A paired intersection of participants, masks, shells and phase reconstructions is the necessary follow-up.

Four outcomes point to different decisions.

- **Fit.** On the same 16 magnitude shells, mean AICc favored corrected NEXI (−122.2) over SMEX (−114.8) and SANDIX (−99.3). Eight-shell SANDI belongs outside that ranking.
- **Physics.** Finite-pulse models moved intra-neurite diffusivity away from its upper bound. SMEX reduced extreme estimates while retaining much of NEXI's regional pattern. In two-time SMEX simulations NEXI could still recover parameters better. The proposed solver explanation needs a tolerance sweep and independent integration before attributing this to physical approximation.
- **Prediction.** SANDI fitted at 19 ms predicted a signal increase at 49 ms where cortex showed a decrease. Pooling both times inflated magnitude-derived sphere radius from 9.49 to 24.77 µm. The sign error rejects this extrapolation. Assigning the missing decay exclusively to permeation would outrun the evidence.
- **Estimator.** On identical 19 ms magnitude data, random forest and nonlinear least squares returned sphere fractions 0.42 and 0.16. The lower residuals of least squares coincided with loss of expected anatomical contrast. Anatomical familiarity and residual size each fail as independent validation.

The common lesson is sharper than a warning about bias. **Changing the plateau, the acquisition window or the inference procedure changes which features of a distributed process a scalar summarizes.** A biomarker may retain regional rank while losing absolute calibration.

## 2. Start with the measured quantity

For an ideal refocused pathway, a useful schematic complex signal is

$$
S[g]=S_0\,\mathbb E\left[
w(X_0)\exp\left(-\int R_2(X_t)dt\right)
\exp\left(i\gamma\int g_{\rm eff}(t)\cdot X_t\,dt\right)\right].
$$

Here the trajectory law carries restriction, connectivity and interface transmission. The weight includes preparation and initial sampling. Storage periods require longitudinal evolution. Multiple pathways require a sum before reconstruction and magnitude formation. A compartment label enters only through assumptions about these operations.

**Length scale.** In a smooth isotropic reflecting pore at short times and narrow pulses, the low-weighting diffusivity obeys [25,28,29,31]

$$
D(t)/D_0=1-\frac{4}{9\sqrt{\pi}}\frac{S}{V}\sqrt{D_0t}+O(t).
$$

Only a boundary layer of thickness of order $\sqrt{D_0t}$ has sampled a wall. This explains the leading sensitivity and why bead-pack validation does not establish cortical membrane area. Surface loss changes survivor weighting, edges alter higher terms, and finite pulses probe differences of trajectory averages [30]. At fixed nominal b, changing pulse width changes the sampled motion. Neither a universal effective time nor an unqualified short-time slope repairs this.

**Rate convention.** For two well-mixed stationary water pools with fractions $v_i+v_o=1$, detailed balance gives

$$
v_i k_{io}=v_o k_{oi},\quad
\tau_x=(k_{io}+k_{oi})^{-1}=v_o\tau_{io},\quad
k_{io}\simeq\kappa S_i/V_i .
$$

The final approximation requires mixing fast relative to loss and a suitably uniform permeability. Using 750 ms and 0.19 gives 142.5 ms [24]. Forcing 13 ms into the same model instead implies a 68 ms residence time. That discrepancy tests the joint assumptions about pools, fractions and measurement. It does not estimate the fraction of active transport. A fitted neurite signal fraction is especially unsafe as a replacement for total intracellular water fraction.

The leakage calibration in [24] used a rapidly relaxing external sink and the slow component to infer about 0.004 µm/ms (4 µm/s). Thin processes emptied faster. Williamson [48] considers much larger passive bilayer permeabilities and high local surface densities. These are different substrates, surface definitions and weighting schemes. Compare predicted leakage **and** filter recovery on one geometry before treating those numbers as rival measurements of a single constant. Boundary encounter statistics [15] offer a way to vary transmission separately from how frequently trajectories reach an interface.

### A useful test that eliminates the unknown plateau

For linear mixing with fixed preparation $a$ and detection $b$, write a signal-level response as

$$
Y_{ab}(t)=c_{ab}+\sum_n A_{ab,n}e^{-\lambda_n t}.
$$

This follows by expanding a time-independent reversible propagator in eigenmodes. Preparation and detection set the overlaps. Geometry and permeability can both change eigenvalues. A log-ratio ADC or normalized signal need not obey this expansion exactly. Use raw linear channels or propagate the full transformation.

For a positive deficit $F=\sum_n a_ne^{-\lambda_n t}$ with nonnegative weights, $-\partial_t\log F$ is a weighted mean rate and its derivative is minus the weighted rate variance. Late windows preferentially retain slow modes. Cross-channel weights can have either sign, so monotone slowing is conditional. With a free plateau and a short window, the intercept and slope mainly constrain $c+\sum A_n$ and $\sum A_n\lambda_n$. Curvature carries the extra information needed to separate amplitude from rate.

**Proposed observable.** Measure equally spaced mixing times and form $B_j=Y(t_j)-Y(t_j+h)$ across matched filter and detector settings. A single shared decaying mode predicts

$$
B_{j+1}=r B_j,\qquad r=e^{-\lambda h}.
$$

The constant plateau cancels. Fit the common multiplier jointly using the full covariance of the differences. Adjacent differences share a sample and are anticorrelated even for independent raw noise. Avoid voxelwise division by near-zero differences. With a separable single eigenmode and independently varied preparation and detection, each matrix $B_j$ also has rank at most one. Multiple equal-rate modes can pass the time test while failing separability.

A failure implicates additional dynamics, relaxation, drift or observation error. A pass establishes only one **resolved** decay over that window. A sealed bent cylinder in [24] can approach precisely this behavior. Estimate power against plausible two-mode alternatives before interpreting a pass. If the first difference is indistinguishable from zero, report no resolved recovery. Do not invert it into an extreme lifetime.

## 3. What can be identified, and at what cost?

### Choose the claim before optimizing the scan

| Claim | Minimum evidence | Main failure to challenge |
|---|---|---|
| Time-dependent contrast | Repeatable signed signal difference at matched weighting | TE, phase, gradient calibration, partial volume |
| Effective recovery time | Adequate curvature, window disclosure and held-out prediction | Plateau trade-off, distributed modes |
| Membrane sensitivity | Response to independently measured permeability at controlled geometry | Intracellular mixing and changing extracellular space |
| Absolute permeability | Independent surface and volume, validated mixing law and directional rate | Surface weighting, inaccessible regions, multiple pools |
| Metabolic flux | Independent flux assay and perturbation-specific calibration | Passive permeability, swelling, changing tissue composition |

The first two levels can be valuable clinical endpoints. Each subsequent row needs new information. Greater precision in a preceding row cannot supply it.

The coarse-graining argument [32] explains why SANDI, NEXI, SMEX and SANDIX can each work locally. Palombo's short-time approximation [35] was checked in a particular connected soma-and-cylinder model. Jelescu [21] found time-dependent apparent neurite fraction when exchange was omitted. Olesen [33] showed that branching can preserve a stick-like high-b tail and that soma contributions complicate its interpretation. Dong [13] motivates a slower soma pool through the roughly sixteenfold surface-density difference under equal permeability. These results allow a regime where soma is effectively slow while neurite contrast evolves. They do not guarantee that all evolving contrast leaves a cell.

Oliveira [34] provides a positive control. In the default simulated packing, true times of 39, 20 and 13 ms yielded NEXI estimates of 49, 23 and 15 ms. A true 393 ms saturated at 150 ms. The model tracks changes over part of this family. It should face the impermeable spine family in the same blinded challenge. Include both so that an estimator which always reports zero cannot win.

### Separate three sources of uncertainty

1. **Measurement.** Uhl [43] reported cortical summaries of 103.9 ms for NEXI, 42.3 ms with Rician-mean correction and 14.3 ms with a dot pool alone. A fitted stationary pool can absorb the noise floor. Chan [9] found a within-cohort C1/C2 ratio of 2.67 under one pipeline and 1.54 under another. Timing, TE, denoising and noise treatment changed together. Estimate complex noise and phase error from repeats, propagate powder averaging, and simulate the entire reconstruction. A Rician mean models an expectation and does not by itself specify a likelihood.
2. **Inference.** Jallais [19,20] shows why posterior shape and selection matter. Tightening the uncertainty cutoff from 50% to 10% moved mean cortical NEXI MAP time from 46.26 to 5.51 ms. Noise can merge modes and reduce flagged degeneracy. Publish unconditional distributions, retained fractions by region, boundary hits, prior sensitivity and coverage on unseen substrates. Report voxel fits and fits to averaged signals separately. Nonlinear inversion and averaging generally do not commute.
3. **Model discrepancy.** A narrow posterior may concentrate around the wrong projection. Compare fits across model families and calculate prediction errors on withheld pulse widths, filter directions and times. Hold out entire animals or people for biological generalization. Random voxel splits leak anatomy and acquisition effects.

For a whitened forward model let $j$ be the derivative with respect to permeability and $N$ the matrix of nuisance derivatives. Local information after profiling is

$$
I_{\kappa|\eta}=\|(I-NN^+)j\|^2 .
$$

If all dependence runs through $\kappa S/V$, log permeability and log surface density have identical derivatives. Repeating that experiment indefinitely cannot separate them. A separate surface measurement helps only if it weights the same accessible interface. Check finite changes with global profiles and pairs of competing substrates whose signals differ by less than repeat noise. The information-geometry work [37,39] motivates retaining predictions stable along broad parameter directions.

Classical design studies [1,3,5,10,11,14,36] show how strongly optimum shells depend on the target, parameter range, constraints and noise. A two-point optimum for one ADC cannot test curvature. Tensor encoding [46] adds sensitivity to anisotropy and variance. Free waveforms [6,7] can vary restriction and exchange weighting more independently within the low-frequency, slow-exchange approximation. Neither supplies a membrane label. Optimize the **worst-case separation of rival predictions after each rival refits its nuisance parameters**, per minute including TE loss. Reserve repeats and withheld acquisitions before optimizing. Use Uhl's 14-minute reduced protocol [44] as a practical comparator for compression after establishing which contrast must survive.

### Treat the readout as part of the experiment

For echo-train imaging, compute the gradient history including imaging, crushers and cross-terms for relevant coherence pathways. Propagate RF phase, stimulated echoes, longitudinal storage and relaxation with an extended phase graph or validated equivalent [16,17,45]. Assign echoes to the actual k-space lines and reconstruct before fitting. Diffusion preparation phase and echo modulation can produce spatially varying bias at a tissue boundary even if homogeneous phantom ADC is correct.

The speed advantage of DW-FSE [2] comes with sequence-specific calibration [4,12]. Lee and Hargreaves [26] demonstrate phase-aware non-CPMG strategies. Zhou [49] exposes the limitations of correcting spatially heterogeneous relaxation with one echo envelope. Jiang [23] found TE-dependent apparent fractions in some tumor models despite comparatively stable diameter. Acquire a reference single echo, reversed echo ordering, a TE-matched subset and a heterogeneous phantom. If a regional effect moves with echo ordering, suspend its tissue interpretation. Apply these checks to FSE implementations separately from the EPI evidence in [27].

## 4. The metabolic claim needs its own experiment

Springer [41,42] connects a random-walk library to cell density, volume and outward water turnover. A discrete library constrains admissible combinations through packing and sampling. Quantify how often distinct library entries fall inside an empirical noise ellipsoid, then test out-of-library branching, cell-size mixtures and extracellular heterogeneity. Report uncertainty in each product directly from joint samples.

With $V$ in pL per cell and $\rho$ in cells per µL, a consistent single population obeys

$$
v_i=10^{-6}\rho V,\qquad
10^{-6}\rho V k_{io}=v_i k_{io}.
$$

Thus tissue-normalized outward turnover may be stable even when size and density compensate. In a mixture the corresponding quantity is $\sum_c v_c k_{io,c}$, requiring volume weighting. Multiplying separate ROI medians generally violates the identity. Even exact outward turnover at equilibrium can coexist with zero net water flux. Conversion to ATP or glucose consumption needs a separate coupling model.

Schlegel [38] found rat glioma contrast and a density association with histology ($R^2=0.40$, slope 1.73, positive intercept). This supports a tissue association while exposing calibration error. Density validation leaves the exchange axis untested. Report agreement against identity, spatial registration uncertainty and animal-level intervals, alongside per-cell and per-tissue quantities [22].

Williamson [47,48] provides a particularly informative challenge. In the later spinal cord experiments, pump inhibition reduced apparent exchange by about 72% under standard conditions. Changing extracellular solutes could abolish or reverse that response. Pump state, ionic gradients, volume and passive transport are coupled. The sign reversal is a better test for a proposed metabolic model than another baseline correlation. A model calibrated on normal medium should predict the held-out altered-medium response with independently measured volume and energetic state. Failure limits the readout to a condition-specific physiological association.

## 5. A staged program with stopping rules

**Priority 1 — Reproduce the ambiguity on common ground.** Use the overlapping CDMD subjects with identical cortical masks and direction sets. Cross reconstruction, noise treatment, solver and model where statistically meaningful. Reproduce [27] before changing the estimator. Check finite-pulse integration against independent piecewise matrix propagation and the narrow-pulse limit. Use repeated baseline data to estimate drift. Report paired log-time shifts, regional ranks, bound fractions and signed prediction errors by shell. Two diffusion times cannot both train a flexible time dependence and supply independent temporal validation. Use the 19-to-49 ms extrapolation only for models estimable on the first time. Acquire a third time for the others.

**Priority 2 — Test whether one mode survives a change of filter.** Begin with a numerical factorial of straight, bent, branched and spiny cells, each sealed and permeable, with matched external fractions where feasible. Independently vary surface density, diffusivity and relaxation. Validate meshes by surface and volume convergence, particularly at the earliest time [24]. Compare two independent solvers on simple geometries. Record actual crossings, first exits, compartment autocorrelation and simulated MR signals separately.

A proposed preclinical pilot uses two filter strengths, two detection orientations and mixing times 5, 15, 25, 35, 45 ms plus 85, 165 and 325 ms where hardware and longitudinal signal permit. Include no-filter controls at each time, randomized repeats, and a second pulse width at matched b and TE where feasible. The early grid tests the plateau-free recurrence. Later points test extrapolation without declaring the last point an asymptote. Record actual timing including storage and filter duration. In [24] the illustrative impermeable recovery fell from 23% to 12% when moving from preclinical to clinical gradient constraints, and to 7% with a weaker clinical filter. Verify detectability before translating the grid.

Fit the common-mode restriction on a training subset. Predict the held-out filter's time course after calibrating its amplitude and offset on two points. Compare with transient-kurtosis DDE [8] and a regularized multimode baseline. Use a parametric bootstrap through reconstruction for the discrepancy statistic, including uncertainty in the estimated noise. Predeclare a 5% false-positive target on sealed controls for any **membrane-positive** decision. Separately test sensitivity on permeable controls. If confidence intervals are too broad to certify that target, report the experiment as inconclusive. If the model passes only on simple geometries, publish its operating domain.

**Priority 3 — Break the remaining causal ambiguity.** In matched preparations obtain independent morphology, extracellular fraction, compartment-selective leakage or tracer kinetics and an energetic assay. Cross ionic conditions with pump perturbation and recovery, monitoring temperature, viability, relaxation and swelling. A tracer with different transport requires its own calibration. Fit on baseline and one perturbation, then predict the withheld perturbation and recovery. Use biological specimens as independent units. Size the confirmatory study from pilot between-specimen variance and a prespecified meaningful transport difference.

**Priority 4 — Translate the smallest surviving endpoint.** Repeat in the same participants across sessions and scanners. Lock model, preprocessing, exclusion rules and units before external testing. Evaluate absolute agreement and rank separately. For tumor work, compare incremental predictive value against ADC, relaxation and conventional anatomy on held-out animals before a clinical cohort. If only rank transfers, retain a relative regional measure. If only the response curve transfers, publish that curve. If independently measured transport transfers as well, state the geometry, timing and physiological range over which the calibration holds.

### What would change this recommendation?

A shared rate that predicts unseen preparations, remains null as a membrane classifier in sealed realistic cells, tracks independently measured transport at fixed geometry and survives controlled geometry changes would justify prioritizing quantitative permeability. A further reproducible relation to measured energetic flux across ionic conditions would justify metabolic calibration. Until then, the strongest deliverable is a validated response to a specified preparation with explicit limits on its biological interpretation.

## Corpus traceability

Numbers identify records in the supplied master index. The two central records are [24] and [27]. All 49 record identifiers and their eight section headings were checked after recovering the omitted middle span.

- [1] `alexander_2008_dmri_experiment_design`
- [2] `beaulieu_1993_dw_fse_microscopy`
- [3] `brihuega_moreno_2003_crlb_diffusion`
- [4] `brockstedt_stahlberg_1998_fse_adc`
- [5] `caan_2010_crossing_fibers_crlb`
- [6] `chakwizira_2023_fwf_human_brain_neuroimage`
- [7] `chakwizira_2023_restriction_exchange_fwf`
- [8] `chakwizira_2026_spines_dde_fwf`
- [9] `chan_2025_nexi_500mtm_c2`
- [10] `coelho_2019_oed_multidimensional_dmri`
- [11] `coelho_2022_reproducibility_prior`
- [12] `dietrich_2009_dwi_bone_marrow_fse`
- [13] `dong_2025_sandix_high_gradient`
- [14] `farooq_lenglet_2026_dmri_design`
- [15] `grebenkov_2023_encounter_escape`
- [16] `hennig_1991_echoes_part1`
- [17] `hennig_1991_echoes_part2`
- [18] `huang_2022_cdmd_dataset`
- [19] `jallais_2026_bayesian_exchange_restriction`
- [20] `jallais_palombo_2024_uguide`
- [21] `jelescu_2022_nexi`
- [22] `jelescu_budde_2017_wm_model_validation`
- [23] `jiang_2024_multite_impulsed`
- [24] `kiselev_li_2026_fexi_neurons`
- [25] `latour_1993_time_dependent_diffusion_sv`
- [26] `lee_hargreaves_2022_dw_fse_phase`
- [27] `mezzano_2026_cdmd_gm_benchmark`
- [28] `mitra_1992_prl_diffusion_propagator`
- [29] `mitra_1993_prb_short_time_diffusion`
- [30] `mitra_halperin_1995_finite_pulse_com`
- [31] `mitra_sen_1992_prb_pore_surface_relaxation`
- [32] `novikov_2019_microstructure_theory`
- [33] `olesen_2022_smex`
- [34] `oliveira_2026_nexi_mc_validation`
- [35] `palombo_2020_sandi`
- [36] `poot_2009_optimal_design_dki`
- [37] `quinn_2023_sloppy_information_geometry`
- [38] `schlegel_2026_madi_rat_glioma`
- [39] `sethna_2024_sloppy_models_info_geometry`
- [40] `simsek_2026_spines_sde`
- [41] `springer_2023_madi_part1`
- [42] `springer_2023_madi_part2`
- [43] `uhl_2024_nexi_300mtm`
- [44] `uhl_2025_reduced_nexi_c2`
- [45] `weigel_2015_extended_phase_graphs`
- [46] `westin_nilsson_2016_qti`
- [47] `williamson_2023_active_water_exchange`
- [48] `williamson_2025_passive_bilayer_exchange`
- [49] `zhou_1993_fse_ringing_blurring`
