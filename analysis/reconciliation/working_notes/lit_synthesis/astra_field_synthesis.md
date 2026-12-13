# What does water forget? A testable agenda for diffusion and exchange MRI

## 1. Cross-run reconciliation & epistemic audit

### High-confidence convergence · Corpus-Grounded

All three runs separate **loss of diffusion memory, membrane passage and fitted recovery**. Sealed geometry can produce recovery. Conversely, transfer between identically encoded states can be invisible. Precision alone resolves neither error.

Revised runs 2 and 3 report all 49 distilled records. They share evidence, without independent raw-data verification. The separate Opus MADI analysis motivates controls only. Citations retain earlier anchors and group selected findings by topic. Short names refer to the full IDs at first use. Section 3 predictions are proposed tests.

### Disagreements & adjudication

**Corpus-Grounded — clocks.** For exchanging fractions $f_n,f_e$ and exit rates $r_n,r_e$, flux balance gives $f_nr_n=f_er_e$ and $t_{ex}=1/(r_n+r_e)=f_e/[r_n(f_n+f_e)]$. Exclude spectators. At normalized $f_n=0.35$, 13 ms implies 20 ms one-way. Fixed rat cortex’s 4 ms is already one-way. The separate culture conversion gives $0.19\times750\approx143$ ms two-way. Chan’s numerical bound requires inverse milliseconds (multiply by 1,000 for inverse seconds). Apparent exchange rate (AXR) has no automatic conversion.

- [Chan — `chan_2025_nexi_500mtm_c2` EQ-01 QF-01, QF-09 DO_NOT_CLAIM-01 DO_NOT_CLAIM-02 DO_NOT_CLAIM-03]
- [Olesen — `olesen_2022_smex` EQ-02 QF-01, QF-02, QF-03, QF-07 DO_NOT_CLAIM-01 DO_NOT_CLAIM-02]
- [Kiselev–Li — `kiselev_li_2026_fexi_neurons` (accepted postprint) EQ-06 QF-01, QF-02, QF-05, QF-06, QF-07, QF-10 DO_NOT_CLAIM-02 DO_NOT_CLAIM-04]

**Corpus-Grounded — different targets.** Tightening posterior-width cutoffs from 50% to 10% of prior span moved retained mean MAP times from 46.26 to 5.51 ms for NEXI and 45.58 to 7.24 ms for SANDIX. Prior-normalized width measures neither relative error nor cortical prevalence. Regional ranks can survive shifts in absolute calibration. [Jallais — `jallais_2026_bayesian_exchange_restriction` EQ-01 EQ-02 EQ-04 QF-01, QF-04, QF-05, QF-06, QF-07, QF-08 DO_NOT_CLAIM-01 DO_NOT_CLAIM-05 DO_NOT_CLAIM-06]

**Unresolved (Data-Limited).** Chan’s six regions all reached the diffusivity ceiling. The earlier twelve-fit count needs a protocol-by-region table. Isolating reconstruction, timing and relaxation requires paired raw data with independent TE variation. In simulations, NEXI recovered parameters better than the tested SMEX implementation on SMEX-generated data. Check integration tolerances, Jacobians and independent time-ordered propagation under identical objectives before attributing that result to physics. [Mezzano — `mezzano_2026_cdmd_gm_benchmark` EQ-05 QF-04, QF-07, QF-09, QF-10 DO_NOT_CLAIM-02]

**Conditional deduction from run 3.** Give membrane transfer and travel through an internal neck identical Markov generators, Gaussian state emissions, populations and relaxation. Their propagators agree for every waveform in that reduction. This proves structural ambiguity of the transition label there. Near-tied anatomical fits elsewhere establish only practical ambiguity. **Unresolved (Data-Limited)** — test whether microscopic return statistics or selective perturbations break the equivalence in real tissue. [Jelescu — `jelescu_2022_nexi` QF-01, QF-02, QF-03, QF-04, QF-05]

**[Provisional Judgment]** Test $a/k=1-f_i$ using independent high-$b$ stick loss $a$, low-$b$ kurtosis rate $k$ and exchanging fraction $f_i$ because reusing one NEXI fit makes agreement automatic. Even success permits geometric exchange.

**[Provisional Judgment]** Defer thermodynamic compensation because the two-temperature noise slope under independent equal log-rate errors (0.413 versus reported 0.470 mol/kJ) lacks replicate uncertainty. Resolving it requires disjoint temperature windows, repeat covariance and held-out predictions against a fixed-pathway mixture. [Williamson — `williamson_2025_passive_bilayer_exchange` (preprint) §5 EQ-01 EQ-02 EQ-03 EQ-07 QF-01, QF-05, QF-06, QF-08 DO_NOT_CLAIM-04 DO_NOT_CLAIM-06]

**[Provisional Judgment]** Keep boundary contact as a control because a sealed pore can show phase-weighted surface loss. A one-sided sink removes magnetization. Bidirectional transmission requires conserved spins and return. [`grebenkov_2023_encounter_escape` (preprint) EQ-02 EQ-03 QF-01, QF-02, QF-03, QF-04, QF-06 DO_NOT_CLAIM-01 DO_NOT_CLAIM-02 DO_NOT_CLAIM-03] [`mitra_sen_1992_prb_pore_surface_relaxation` QF-02, QF-03, QF-05, QF-06]

**Corpus-Grounded — design.** Optimal shells depend on target, constraints and noise. Weak parameter sensitivity can coexist with stable predictions. [`alexander_2008_dmri_experiment_design` QF-01, QF-02, QF-03, QF-04] [`brihuega_moreno_2003_crlb_diffusion` QF-01, QF-03, QF-04, QF-05] [`caan_2010_crossing_fibers_crlb` QF-01, QF-02, QF-03, QF-05] [`coelho_2019_oed_multidimensional_dmri` QF-01, QF-02, QF-03, QF-04] [`farooq_lenglet_2026_dmri_design` QF-07, QF-09] [`poot_2009_optimal_design_dki` QF-01, QF-02, QF-03, QF-04, QF-05, QF-07] [`quinn_2023_sloppy_information_geometry` QF-01, QF-02, QF-03, QF-04, QF-05] [`sethna_2024_sloppy_models_info_geometry` QF-02, QF-03, QF-04, QF-05]

**[Provisional Judgment]** Retain angular encoding as a rival to spectral designs because tensor encoding reveals covariance inaccessible to linear encoding, although neither labels a membrane. [`westin_nilsson_2016_qti` QF-01, QF-02, QF-03, QF-04, QF-05]

## 2. Consolidated structural diagnosis of the field

### Artifactual conflicts · Corpus-Grounded

**1. Protocol and reconstruction change together.** In five paired subjects, changing denoising and magnitude-noise treatment reduced Chan’s C1/C2 time ratio from 2.67 to 1.54. TE (68 versus 54 ms), pulse widths and timing also differed. CDMD’s voxel-first NEXI summaries (65.86 ms real, 29.39 ms magnitude) are unpaired. A Rician mean specifies an expectation, leaving reconstruction covariance unresolved. In two rodent tumor types fitted intracellular fraction rose with TE despite $T_{2i}<T_{2e}$ predicting a fall under fixed nonexchanging amplitudes. Separate fits cannot supply a cortical correction. [Chan §3 EQ-03 EQ-04 EQ-05 QF-02 QF-03 DO_NOT_CLAIM-04 DO_NOT_CLAIM-06] [Mezzano EQ-03 EQ-04 QF-01 QF-02 QF-03 DO_NOT_CLAIM-01 DO_NOT_CLAIM-04] [`jiang_2024_multite_impulsed` EQ-04 QF-01, QF-02, QF-03, QF-04, QF-05, QF-06 DO_NOT_CLAIM-01 DO_NOT_CLAIM-02 DO_NOT_CLAIM-04] [`huang_2022_cdmd_dataset` QF-01, QF-02, QF-03, QF-04]

**2. Support determines who can appear fast.** Dong’s real-data, two-separation, narrow-pulse SANDIX posterior means live within 15–150 ms. Jallais used magnitude data, four separations, finite pulses and 1–150 ms support. One excludes sub-15 ms estimates by construction. Precision filtering in the other preferentially removes slow solutions. Noise can merge peaks. [`dong_2025_sandix_high_gradient` EQ-04 QF-03, QF-06, QF-07, QF-08 DO_NOT_CLAIM-01 DO_NOT_CLAIM-02 DO_NOT_CLAIM-04] [Jallais EQ-01 EQ-04 QF-02 QF-06 DO_NOT_CLAIM-04 DO_NOT_CLAIM-05] [`jallais_palombo_2024_uguide` QF-01, QF-02, QF-03, QF-04, QF-05, QF-06]

**3. Spatial mixing precedes fitting.** Pooling static Gaussian voxels can create kurtosis. Fixed weights and static diffusivities alone cannot generate mixing-time decay. In FSE, echo pathways can change weighting across space. Vary echo order at a sealed interface against a single-echo reference before interpreting a rim. No attribution to cortical EPI follows. [`zhou_1993_fse_ringing_blurring` EQ-05 QF-01, QF-02, QF-03, QF-05 DO_NOT_CLAIM-01 DO_NOT_CLAIM-03] [Chan EQ-04 QF-03 DO_NOT_CLAIM-04] [`hennig_1991_echoes_part1` QF-02, QF-04, QF-06] [`hennig_1991_echoes_part2` QF-01, QF-02, QF-03, QF-06] [`weigel_2015_extended_phase_graphs` QF-02, QF-06, QF-07] [`lee_hargreaves_2022_dw_fse_phase` QF-01, QF-02, QF-03, QF-04, QF-05, QF-06, QF-08]

Liquid ADC agreement cannot validate high-weighting tissue recovery. Marrow evidence is sequence-specific. [`beaulieu_1993_dw_fse_microscopy` QF-02, QF-05, QF-06] [`brockstedt_stahlberg_1998_fse_adc` QF-01, QF-02, QF-03, QF-04, QF-05, QF-07] [`dietrich_2009_dwi_bone_marrow_fse` QF-02, QF-03, QF-04, QF-05]

### Physical and mathematical bottlenecks · Corpus-Grounded

**4. A sealed neuron has several clocks.** At 5, 10 and 20 ms, identical simulated filter exchange imaging (FEXI) data gave about 200 ms with fixed plateau versus 12–15 ms free (three parameters, three observations). Adding permeability **and changing the extracellular model** lengthened fixed-plateau times in two cells. This comparison cannot isolate permeability. Independently, sealed spiny branches plus external signal produced apparent single-encoding NEXI times of 10–100 ms with 3 ms pulses. Wider pulses attenuated the effect. [Kiselev–Li EQ-02 EQ-04 EQ-09 QF-03 QF-04 QF-08 DO_NOT_CLAIM-01 DO_NOT_CLAIM-02 DO_NOT_CLAIM-03 DO_NOT_CLAIM-05] [Spines — `chakwizira_2026_spines_dde_fwf` (preprint) EQ-03 EQ-04 QF-02 QF-03 DO_NOT_CLAIM-01 DO_NOT_CLAIM-03 DO_NOT_CLAIM-06] [Waveforms — `chakwizira_2023_fwf_human_brain_neuroimage` EQ-05 QF-02, QF-06, QF-07, QF-08 DO_NOT_CLAIM-06] [`simsek_2026_spines_sde` QF-01, QF-02, QF-03, QF-04, QF-05, QF-06, QF-08]

**5. Falsifying a model and identifying anatomy require different evidence.** At fixed $b$, SANDI fitted at 19 ms predicted a rise at 49 ms where signal fell. Joint fitting moved radius from 9.49 to 24.77 µm. Separately, half the eSANDIX cortical subregions supported competing soma/extracellular assignments with $\Delta\mathrm{BIC}<1$. A short-time approximation can still hold for selected cell geometries. [Mezzano EQ-01 EQ-02 QF-05 DO_NOT_CLAIM-05] [Olesen §3 EQ-02 EQ-05 QF-03 QF-04 DO_NOT_CLAIM-05 DO_NOT_CLAIM-06] [`palombo_2020_sandi` QF-01, QF-02, QF-03, QF-04, QF-05] [`novikov_2019_microstructure_theory` QF-03, QF-04, QF-05, QF-08, QF-09, QF-10, QF-11, QF-12] [`jelescu_budde_2017_wm_model_validation` QF-02, QF-03, QF-04, QF-07, QF-08, QF-09, QF-10]

## 3. Consolidated portfolio of needed next papers

**[Provisional Judgment]** Test one shared decay first because failure under a new preparation undermines scalar calibration before any membrane interpretation.

### 1. When does one exchange clock survive a change of filter? [Emergent Synthesis]

**Thesis.** The spatial modes discarded by a two-pool approximation predict which waveform changes first produce detectable departures from single-mode recovery.

**Anchor.** [Mezzano EQ-05 QF-07 DO_NOT_CLAIM-02] [Chan EQ-01 QF-05 DO_NOT_CLAIM-05] [Kiselev–Li EQ-04 QF-04 DO_NOT_CLAIM-02] [Williamson EQ-07 QF-06 DO_NOT_CLAIM-04]

**[Provisional Judgment]** Predict the direction of failure across filters because a long-lived mode with negligible excitation can leave the echo unchanged.

**Minimum proof.** Project Bloch–Torrey dynamics onto pool means. Bound echo error from discarded mode overlaps against a converged solver on sealed bends and permeable branches. With fixed preparation and detection blocks, linear signals and compensated relaxation, a single separable mode requires

$$B(t)=M(t)-M(t+h)=e^{-kt}(1-e^{-kh})uv^\top,\qquad B(t+h)=e^{-kh}B(t).$$

Here $M$ contains linear signals and $u,v$ are filter and detector loadings. Equal-rate modes may pass scaling but fail rank one. Parallel loadings can do the reverse. Model ADC ratios separately.

Acquire three filters by three detectors at four equally spaced delays plus late checks and matched unfiltered references. Calibrate offset and amplitude on two points of a withheld preparation. Predict the rest with the shared rate. Simulate shared-delay covariance, drift, relaxation and spatial mixtures through reconstruction. Calibrate rejection against the resulting null. Test the predicted first failure under changed pulse width.

**Impact.** Report the smallest detectable second mode. A vanishing transient supports only a contrast limit. Passing both tests with adequate power supports a shared clock over that window, compatible with sealed geometry.

### 2. Can neck geometry mimic a leaky wall under spectrally matched encoding? [Emergent Synthesis]

**Thesis.** After cancelling stationary second-order diffusion contrast, adding a paired waveform measurement to multi-delay double diffusion encoding (DDE) will distinguish calibrated efflux from neck opening where DDE alone confuses them.

**Anchor.** [Waveforms EQ-02 EQ-03 EQ-05 QF-08 DO_NOT_CLAIM-05 DO_NOT_CLAIM-06] [Spines EQ-04 EQ-06 QF-03 QF-04 QF-05 DO_NOT_CLAIM-01 DO_NOT_CLAIM-03 DO_NOT_CLAIM-05 DO_NOT_CLAIM-06] [Kiselev–Li EQ-02 EQ-09 QF-08 DO_NOT_CLAIM-05] [`chakwizira_2023_restriction_exchange_fwf` QF-01, QF-02, QF-03, QF-04, QF-05, QF-06] [`oliveira_2026_nexi_mc_validation` QF-02, QF-03, QF-04, QF-05, QF-06]

**[Provisional Judgment]** Exploit residual geometry sensitivity as a second measurement because two individually nonspecific contrasts can respond in independent directions.

**Minimum proof.** Scale five equally spaced, disjoint identical integrated-gradient lobes by $(6,5,-3,-1,-2)$ or $(-6,1,5,3,2)$. Autocorrelations match, yet adjacent squared-product sums are 1,138 and 322. Verify delivered spectra, matched TE and vanishing linear term in the low-$b$ log-signal difference. Reject quadratic contrast explainable by spectral mismatch.

Cross two neck widths with sealed and permeable walls at fixed extracellular fraction, volume and area. Measure isotope washout. Require improvement over equal-time DDE in blinded efflux prediction at a third width. Bound false membrane calls in sealed controls and demand sensitivity on permeable standards. Oliveira’s simulation recovered 23 ms from 20 ms noiselessly, 30 ms at SNR 50. Use both noise regimes. Vary spines on matched arbors. Predict FEXI and single-encoding curves jointly, reserving a third separation at matched $b$ and TE.

**Impact.** Specify where flux is recoverable and where even perfect spectral matching leaves geometry indistinguishable.

### 3. Does the same membrane explain area and recovery? [Emergent Synthesis]

**Thesis.** In barrier-limited two-pool phantoms, short-time accessible area and a validated two-way rate predict independently measured permeability across changes in packing.

**Anchor.** [`mitra_1992_prl_diffusion_propagator` QF-01, QF-02, QF-03, QF-06] [`mitra_1993_prb_short_time_diffusion` QF-01, QF-02, QF-03, QF-04, QF-05, QF-06, QF-07] [`latour_1993_time_dependent_diffusion_sv` QF-01, QF-02, QF-03, QF-04, QF-05, QF-06] [Kiselev–Li EQ-06 QF-07 DO_NOT_CLAIM-04]

**[Provisional Judgment]** Demand agreement across windows because one-way loss alone identifies only $PA/V_i$ under fast mixing.

**Minimum proof.** For equal intrinsic diffusivity and visibility, both sides reflecting to leading order, estimate $\mathcal S=2A/V_T$ from $D(t)/D_0\simeq1-4\mathcal S\sqrt{D_0t}/(9\sqrt\pi)$ in isotropic 3D. Both faces of area $A$ contribute in total volume $V_T$. For physical fraction $f$ and later well-mixed sum rate $k$, $P=2kf(1-f)/\mathcal S$. Vary permeability and area independently. Check shrinking-window stability, finite pulses, confinement contrast and blinded transport agreement. Deliberately add sealed internal area to break the prediction.

**Impact.** Limit absolute calibration to settings where both windows demonstrably sample the same interface.

### 4. Can the whole cortex support a regional ordering? [Merged]

**Thesis.** A regional difference in the fraction of voxels with model-defined $t_{ex}<15$ ms can have a defensible sign even when most voxel classifications remain uncertain.

**Anchor.** [Jallais EQ-01 EQ-04 QF-02 QF-06 DO_NOT_CLAIM-01 DO_NOT_CLAIM-04 DO_NOT_CLAIM-05 DO_NOT_CLAIM-06] [Mezzano EQ-04 QF-01 QF-02 DO_NOT_CLAIM-01] [Chan EQ-05 QF-02 QF-03 DO_NOT_CLAIM-04]

**[Provisional Judgment]** Use 15 ms as the primary stress test because it exposes exactly what a common support boundary precludes, with 30 ms prespecified for sensitivity.

**Minimum proof.** Freeze anatomy. For shell data $Y$, learn a bounded score satisfying $\mathbb E_\theta h(Y)\leq\mathbf1\{t_{ex}<15\,\mathrm{ms}\}$ across NEXI and SANDIX with expanded support. Certify between grid points by derivative bounds. On independent subjects use the spatial mean’s lower confidence limit, reverse the inequality for an upper bound and enforce simultaneous coverage across regions under spatial correlation. Region A outranks B if $L_A>U_B$. Retain disconnected solutions and give unmodelled voxels the full possible range.

For positive pooled deficits $\sum_i a_i e^{-k_i t}$, the instantaneous rate’s derivative is minus the time-weighted rate variance. With equal amplitudes, rates $(1,10,10)$ versus $(5,5,5)$ give median 10 versus 5 but late pooled rate approaching 1 versus 5. Test reversal after normalization and bounded fitting [Kiselev–Li EQ-02 QF-03 DO_NOT_CLAIM-05].

Test coverage on mixtures with swapped slow tails and partial volume. Compare voxel-first, pooled and selection-based estimates in paired CDMD reconstructions with common masks and shells. Score repeat ranks separately from absolute agreement. Require a replicated ordering or demonstrate indistinguishable opposite rankings. Reject both families if neither fits.

**Impact.** Report defensible population contrasts even when voxel maps would overstate precision.

### 5. Make rival anatomies predict different echoes [Merged]

**Thesis.** At equal scan time, an encoding chosen to separate entire competing likelihood regions can reject one of the roughly 7 and 13 µm soma branches more often than repeating the highest-$b$ measurement.

**Anchor.** [Olesen §3 EQ-01 EQ-02 EQ-05 QF-04 DO_NOT_CLAIM-04 DO_NOT_CLAIM-05 DO_NOT_CLAIM-06] [`mitra_halperin_1995_finite_pulse_com` QF-01, QF-02, QF-03, QF-04, QF-05]

**[Provisional Judgment]** Include directional memory of sticks because the rival assignments also change stick parameters, so a third compartment may distinguish them.

**Minimum proof.** Recover both acceptable regions. Compare rotation-averaged parallel-minus-orthogonal DDE against equal-TE, equal-$b$ spectral pairs designed to suppress changes in the nonspherical signal. For DDE verify that stick orientation persists after isotropic displacement correlations decay. For spectral pairs verify restricted-sphere predictions by random walks. Include finite-pulse exchange and radius dispersion.

Refit both branches. If they intersect exactly, report overlap and optimize lower-quantile separation elsewhere per minute. Lock the design before bead and independent fixed-cortex tests. Require just one branch to predict within repeat error and match blinded microscopy under prespecified radius weighting. Reject both if neither predicts.

**Impact.** Report both branches when separation is below the tested design’s resolution. A local precision estimate cannot settle the label.

### 6. Can extracellular volume predict an entire osmotic rescue? [Retained]

**Thesis.** At fixed temperature, redistribution alone in Williamson’s three-state model predicts both recovery amplitudes and decay rates across osmotic states during continued pump inhibition.

**Anchor.** [Williamson §3 EQ-04 EQ-07 QF-03 QF-04 QF-06 DO_NOT_CLAIM-01 DO_NOT_CLAIM-04 DO_NOT_CLAIM-06] [`williamson_2023_active_water_exchange` QF-01, QF-04, QF-05, QF-06, QF-07, QF-08]

**[Provisional Judgment]** Test amplitudes as well as rates because osmotic rescue restored apparent exchange during continued pump inhibition.

**Minimum proof.** Re-derive the proposed normalized plateau-subtracted recovery for extracellular fraction $a$, equal intracellular subfractions, indistinguishable mobile pools and fixed transmembrane and geometric rate parameters $k_t,k_g$.

$$C_a(t)=\frac{a e^{-k_t t}+e^{-[a k_t+(1-a)k_g]t}}{1+a}.$$

Require amplitude ratio $a:1$ for informative ideal filters. In neonatal mouse spinal cord at 25 °C measure $a$ independently, fit two extremes and predict intermediate volume, ionic substitution and washout. Monitor energetic state, viability, relaxation and finite-block effects. Unresolved modes leave the test inconclusive.

**Impact.** Recovery despite suppressed energetic transport defeats one-to-one metabolic calibration. A residual could still reflect passive permeability.

### 7. Wildcard · Can diffusion MRI count connected domains? [Retained]

**Thesis.** At finite observation time and fixed noise budget, doubling connected-domain count can produce arbitrarily small signal change uniformly over allowed waveforms.

**Anchor.** A Voronoi library links density to geometry. Rat glioma regional MRI medians versus histological field means gave slope 1.73 and $R^2=0.40$. [`springer_2023_madi_part1` §3 EQ-06 EQ-07 QF-01, QF-02, QF-03, QF-04, QF-05 DO_NOT_CLAIM-03] [`schlegel_2026_madi_rat_glioma` EQ-01 EQ-06 QF-02, QF-03, QF-04, QF-05, QF-06, QF-07 DO_NOT_CLAIM-04] [`springer_2023_madi_part2` QF-01, QF-03, QF-06, QF-07, QF-08, QF-09]

**[Provisional Judgment]** Test continuity of count before calibrating it because a vanishingly small barrier can change connectivity discontinuously.

**Minimum proof.** Bisect each thin neck between paired lobes with a zero-volume reflecting septum. Couple uniformly initialized walkers until first septum contact. For normalized complex echoes with unchanged local physics,

$$|S_{\rm open}-S_{\rm split}|\leq2\Pr(\text{septum hit by }T).$$

Prove uniform decay of this bound as neck radius shrinks at fixed length and finite $T$. Translate it into a testing-error floor under measured scan covariance. Validate practical scales in paired simulations and microcavities, with long-time detection as a positive control.

**Impact.** Validate links to nuclei independently. At fixed efflux $a$, rescaling density and cell volume inversely preserves tissue turnover $av_i$ while changing per-cell $aV$. Compute products jointly before aggregation.

### 8. Wildcard · Does reversing filter order reveal a current? [Merged]

**Thesis.** Reciprocal filter order can expose a stationary probability current even when scalar recovery is unchanged.

**Anchor and absence.** The drafts report no antisymmetric measurement of Williamson’s generator. [Williamson §3 EQ-07 QF-03 QF-04 DO_NOT_CLAIM-01 DO_NOT_CLAIM-04 DO_NOT_CLAIM-05]

**[Provisional Judgment]** Start with three distinguishable reservoirs because closed stationary two-state dynamics balance automatically and identical mobile responses can hide circulation.

**Minimum proof.** For stationary weights $\pi$, row transition matrix $P$ and response vectors $u,v$, show

$$S_{uv}-S_{vu}=u^\top[\mathrm{diag}(\pi)P-P^\top\mathrm{diag}(\pi)]v.$$

Detailed balance forces zero. For three states require linearly independent $\mathbf1,u,v$. Use orientation sensitivity if scalar diffusion weighting leaves two reservoirs indistinguishable. Interleave fully time-reversed waveform pairs in a circulating phantom. Match relaxation histories, cycle polarity and bound coherent velocity phase, eddy currents and drift. Demand a null at rest, sign reversal on flow reversal and quantitative agreement with measured circulation.

**Impact.** A controlled positive rejects the reversible observation model. Flow can explain it. A null constrains only visible currents. Neither identifies ATP use.

## 4. Consolidated overcrowded traps

1. **Faster fits and shorter scans judged by repeatability.** Chan’s speedup exceeded 100-fold, yet separate regional fits hit ceilings, reduced protocols repeatedly returned 3.5 µm²/ms and learned priors can shrink estimates [Chan EQ-05 QF-03 QF-06 DO_NOT_CLAIM-04 DO_NOT_CLAIM-07] [`uhl_2025_reduced_nexi_c2` EQ-04 QF-01, QF-02, QF-03, QF-04, QF-05, QF-06, QF-07, QF-08 DO_NOT_CLAIM-03 DO_NOT_CLAIM-05] [`coelho_2022_reproducibility_prior` QF-01, QF-02, QF-03, QF-04]. **[Provisional Judgment]** Require recovery of known off-bound changes and subject order because clipping can reproduce the same wrong value on every visit.

2. **Selecting biology by residuals or peak counts.** Lower residuals accompanied a cortical soma fraction shift from 0.42 to 0.16 across estimators, while noise could merge posterior peaks [Mezzano EQ-02 QF-06 DO_NOT_CLAIM-06] [Jallais EQ-01 EQ-04 QF-02 DO_NOT_CLAIM-02 DO_NOT_CLAIM-04]. Neither criterion establishes anatomical accuracy, even when a single minimum looks convincing.

3. **Another high-$b$ immobile fraction from magnitude data.** The dot fraction tracked the Rician floor across regions, and rat estimates changed with either a dot or floor correction [`uhl_2024_nexi_300mtm` EQ-02 EQ-03 QF-01, QF-02, QF-03, QF-04, QF-05, QF-06 DO_NOT_CLAIM-01] [Jelescu QF-06]. Without independently varying noise or reconstruction, improved fit cannot assign the offset to tissue.

4. **A membrane atlas from one recovery time.** Across runs, sealed geometries produce recovery even after scalar restriction matching and fitted times shift with window and asymptote [Spines EQ-04 QF-03 DO_NOT_CLAIM-01 DO_NOT_CLAIM-03 DO_NOT_CLAIM-06] [Kiselev–Li EQ-02 EQ-04 QF-03 QF-08 DO_NOT_CLAIM-03 DO_NOT_CLAIM-05]. More subjects can sharpen a protocol-specific estimate while leaving membrane specificity untested.
