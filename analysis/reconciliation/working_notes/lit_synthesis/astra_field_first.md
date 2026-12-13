# 1. Structural diagnosis of the field right now

**Apparent conflicts**

1. **The clock needs a denominator.** In a stationary, well-mixed two-pool model, with neurite pool fraction $f$, the two-way time is $t_{ex}=1/(r_n+r_e)=(1-f)/r_n$. Thus 13 ms at $f=0.35$ implies a one-way neurite residence time of 20 ms. Even the printed efflux bound needs conversion: $1\,\mathrm{ms}^{-1}=1000\,\mathrm{s}^{-1}$. Applying detailed balance to a separate culture lifetime gives $0.19\times750\approx143$ ms. Conversion removes one discrepancy while leaving a substantial difference across substrates and encodings. Identifying the fitted neurite signal fraction with total intracellular volume would invalidate the comparison. (`chan_2025_nexi_500mtm_c2`, EQ-01, QF-01, DO_NOT_CLAIM-01, DO_NOT_CLAIM-02, DO_NOT_CLAIM-03; `kiselev_li_2026_fexi_neurons`, EQ-06, QF-07, DO_NOT_CLAIM-02, DO_NOT_CLAIM-04.)

2. **The reported cortical value depends on which object was fitted.** On human CDMD data, voxelwise NEXI followed by regional medians gave 65.86 ms for phase-filtered real data and 29.39 ms for Rician-mean magnitude fits. The cohorts were unequal; this comparison cannot diagnose a Rician floor in real data. In Chan’s five-person protocol comparison, changing denoising and noise treatment reduced the C1/C2 ratio from 2.67 to 1.54. TE, pulse width and diffusion times also changed. Chan’s separate fits to regionally averaged signals hit the neurite diffusivity ceiling in all six ROIs. Agreement at a ceiling carries little biological information. Neither those regional fits nor CDMD’s summaries isolate an aggregation-order effect. (`mezzano_2026_cdmd_gm_benchmark`, EQ-03, EQ-04, QF-01–QF-03, DO_NOT_CLAIM-01, DO_NOT_CLAIM-04; `chan_2025_nexi_500mtm_c2`, EQ-05, QF-02, QF-03, DO_NOT_CLAIM-04, DO_NOT_CLAIM-06.)

**Genuine bottlenecks**

3. **Diffusional environments can exchange water inside one cell.** Impermeable branched neurons recover FEXI diffusivity. Impermeable spiny shafts also produce apparent exchange under SDE and restriction-nulled free waveforms. Changing the filter or timing selects different motions. These simulations establish counterexamples to membrane specificity; the contribution in living cortex remains unknown. (`kiselev_li_2026_fexi_neurons`, accepted postprint, EQ-02, EQ-04, QF-03, QF-04, DO_NOT_CLAIM-01–DO_NOT_CLAIM-03; `chakwizira_2026_spines_dde_fwf`, preprint, EQ-03, EQ-04, QF-02, QF-03, DO_NOT_CLAIM-01, DO_NOT_CLAIM-03.)

4. **A wrong time dependence is detectable even when its cause is ambiguous.** Cortical SANDI fitted at 19 ms predicted the wrong sign of signal change at 49 ms at fixed $b$. Fitting both times moved the magnitude-data radius from 9.49 to 24.77 µm. That sign test rejects the extrapolation. It cannot identify which omitted process generated the decay. Fixed TE also leaves compartmental relaxation weights unresolved. Rodent tumor multi-TE data demonstrate fraction sensitivity to those weights under an impermeable-sphere model; they supply no cortical correction factor. (`mezzano_2026_cdmd_gm_benchmark`, EQ-01, EQ-02, QF-05, DO_NOT_CLAIM-05; `jiang_2024_multite_impulsed`, EQ-04, QF-03, QF-05, DO_NOT_CLAIM-01, DO_NOT_CLAIM-02, DO_NOT_CLAIM-04.)

# 2. Four needed next papers

### Paper A · Physics — When does a membrane admit a single exchange time?

**Thesis.** A constant two-pool exchange matrix is a controlled approximation only when spatial modes excited inside each pool decay sufficiently before they affect the measured echo. Its validity should be predictable for a specified geometry, waveform and noise level.

**Corpus gap.** The finite-pulse cortical model propagates a constant exchange matrix throughout the waveform. By contrast, a sealed bent cylinder has an explicit spectrum of internal mixing modes. The missing calculation is when projecting those modes onto compartment averages preserves the diffusion signal. The FEXI work leaves single-encoding predictions open, and finite-pulse comparisons with sticks omit soma restriction. (`mezzano_2026_cdmd_gm_benchmark`, EQ-05, QF-07, DO_NOT_CLAIM-02; `kiselev_li_2026_fexi_neurons`, EQ-04, QF-04, UNRESOLVED_OR_LIMITATIONS, DO_NOT_CLAIM-02; `chan_2025_nexi_500mtm_c2`, EQ-01, QF-05, DO_NOT_CLAIM-05.)

**Minimum proof.** Project two-sided Bloch–Torrey diffusion onto pool means and derive the memory term left by discarded spatial modes. Recover detailed balance and the well-mixed limit. Bound the echo error using mode amplitudes as well as decay times: a slow mode invisible to the encoding need not spoil a fit. Validate the predicted crossover against a converged independent solver on a sealed bend and a permeable branched geometry. Lock geometry and permeability, then predict held-out pulse-width and filter-direction effects without refitting. A bound too loose to distinguish the regimes fails the practical test.

**Why now.** A waveform-specific error estimate would let researchers decide before acquisition where a scalar exchange time can carry a membrane interpretation.

### Paper B · Estimation — Can spatial pooling reverse a regional exchange contrast?

**Thesis.** A region with faster median voxel recovery can exhibit slower recovery after signal pooling. The reversal has a calculable dependence on heterogeneity, filter amplitude and sampling time.

**Corpus gap.** CDMD explicitly leaves `AVERAGE_SIGNAL_THEN_FIT` versus `FIT_VOXEL_THEN_SUMMARIZE` untested. Chan reports regional signal fits and voxel summaries, while simulated neuronal FEXI shows that fixing the asymptote can itself change the fitted timescale. These are distinct mechanisms requiring independent controls. (`mezzano_2026_cdmd_gm_benchmark`, EQ-04, QF-01, QF-02, UNRESOLVED_OR_LIMITATIONS, DO_NOT_CLAIM-01; `chan_2025_nexi_500mtm_c2`, EQ-05, QF-02, QF-03, DO_NOT_CLAIM-04; `kiselev_li_2026_fexi_neurons`, EQ-02, QF-03, DO_NOT_CLAIM-05.)

**Minimum proof.** Start with a linear recovery observable having positive deficits $R(t)=\sum_i a_i e^{-k_i t}$. Its instantaneous rate is an amplitude-weighted mean of $k_i$ whose derivative is minus their time-dependent weighted variance. Derive an explicit regional rank-reversal condition. Then propagate the actual filter and detection signals through normalization, logarithms and fitting; the deficit identity alone does not prove reversal for the MRI estimator. Construct blinded mixtures with known voxel rates and amplitudes. Cross pooling order, SNR and bounds on identical realizations. Predefine the biological target as the median voxel rate, estimate its uncertainty with a hierarchical likelihood, and test interval coverage against known mixtures, including clipped cases. Repeat both pipelines on paired human scans to measure the size of the effect without assigning human ground truth.

**Why now.** A regional disease contrast could then be reported with a test of whether its sign survives the choice of spatial summary.

### Paper C · Experimental crucible — A sealed branch and a leaky wall

**Thesis.** If multi-mixing-time double diffusion encoding separates geometric from membrane exchange, opening an internal neck and increasing outer-wall permeability must perturb distinguishable signal components in the same physical preparation.

**Corpus gap.** Simulated transient kurtosis tracked spine density independently of imposed permeation in some regimes, but separation became unstable at high exchange and spine density. Separately, adding permeability to a modeled neuron could *lengthen* a fitted FEXI time with a fixed asymptote. Neither result establishes experimental specificity. (`chakwizira_2026_spines_dde_fwf`, preprint, EQ-06, QF-04, QF-05, UNRESOLVED_OR_LIMITATIONS, DO_NOT_CLAIM-01, DO_NOT_CLAIM-05; `kiselev_li_2026_fexi_neurons`, accepted postprint, EQ-02, EQ-09, QF-08, UNRESOLVED_OR_LIMITATIONS, DO_NOT_CLAIM-05.)

**Minimum proof.** Fabricate replicated water-filled arrays crossing two neck widths with two outer-wall conditions, sealed and permeable. Match cavity volumes, packing and wall area; image the manufactured dimensions. Independently measure water efflux by isotope washout, including a detection limit for sealed controls. Acquire multi-mixing-time DDE and FEXI with unfiltered references, matched TE within comparisons, measured relaxation and repeat scans. Blind the MRI analysis to wall condition. Require the inferred permeative component to distinguish wall conditions at both neck widths, remain within a prespecified equivalence margin across neck widths at fixed calibrated efflux, and predict held-out mixing times. Power the equivalence test using repeat-scan variance. An apparent membrane component in sealed controls exceeding the detection margin falsifies specificity for that protocol.

**Why now.** Independent control of neck geometry and efflux supplies the causal test that a correlation with cell morphology cannot provide.

### Paper D · Wildcard — Can MRI count membrane encounters before asking whether water crossed?

**Thesis.** Tunable surface relaxation in a sealed pore can reveal whether trajectories selected by a diffusion waveform disproportionately visit the wall. This offers an independently testable measure of boundary contact even at zero permeability.

**Corpus gap.** Boundary local time $\ell$ has units of length. A one-sided reactive surface weights paths by $e^{-q\ell}$, with $q$ in inverse length. The theory quantifies encounters and escape but leaves two-sided transmission unsolved. Diffusion MRI adds a phase weight that the encounter distribution alone does not encode. (`grebenkov_2023_encounter_escape`, preprint, EQ-02, EQ-03, QF-01, QF-02, UNRESOLVED_OR_LIMITATIONS, DO_NOT_CLAIM-01–DO_NOT_CLAIM-03.)

**Minimum proof.** Derive the mixed observable $-\partial_q\log[S_g(q)/S_0(q)]$ at $q=0$ for sealed pores with calibrated surface relaxivity. It measures the difference between phase-weighted and unweighted mean boundary local time where the signal is nonzero. Predict its sign and magnitude for two finite waveforms with equal $b$ in a known pore. Test against independent trajectory simulations and matched sealed phantoms spanning weak surface relaxivities, controlling bulk relaxation, susceptibility gradients and diffusivity. Prespecify a null waveform and reject the interpretation if changing surface treatment also changes the pore geometry or leakage.

**Why now.** Measuring boundary contact would give exchange studies a control for a prerequisite of crossing that can itself generate contrast.

# 3. Overcrowded traps and diminishing-return directions

- **Faster optimization of the same cortical objective.** Chan’s GPU fit gained over 100-fold in speed while six regional fits pinned neurite diffusivity at the same upper bound. Another speed comparison leaves the missing independent contrast unresolved (`chan_2025_nexi_500mtm_c2`, EQ-05, QF-03, QF-06, DO_NOT_CLAIM-04, DO_NOT_CLAIM-07).
- **Choosing soma biology by residual ranking.** On identical short-time CDMD shells, NLS reduced residuals while moving cortical soma signal fraction from the random forest’s 0.42 to 0.16. A paper choosing either estimate on fit quality or anatomical appearance alone would leave the biological target unvalidated (`mezzano_2026_cdmd_gm_benchmark`, EQ-02, QF-06, DO_NOT_CLAIM-06).
- **One more monoexponential FEXI rate atlas.** In impermeable neuron simulations, changing the mixing window or freeing the asymptote moved the fitted time substantially. Additional subjects can narrow uncertainty around that protocol-specific quantity while leaving membrane specificity unresolved (`kiselev_li_2026_fexi_neurons`, EQ-02, EQ-04, QF-03, QF-08, DO_NOT_CLAIM-03, DO_NOT_CLAIM-05).
