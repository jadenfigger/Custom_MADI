[EVIDENCE] **Audit scope:** Only three reports exist in `.council\tier1_workers\`: `04_terra_code_audit.md`, `05_terra_skeptic.md`, and `06_terra_trajectory.md`. I read all three, directly inspected the HTML, traced its principal calculations into code and stored artifacts, and independently reproduced selected results. The three Haiku reports were absent on repeated checks. Consequently, a six-worker consensus or HaikuΓÇôTerra disagreement analysis remains unavailable; attributing positions to those missing reports would fabricate evidence.

## I. Core Verdict & Literature Value

[EXTRAPOLATION] **The strongest publishable contribution is a demonstration that acquisition can improve parameter identification within a model while exposing the modelΓÇÖs failure to provide transferable tissue parameters.** That is more consequential than another report of narrower posteriors. It connects acquisition design, model degeneracy, and biological interpretation through an experimentally testable distinction.

[EVIDENCE] The two central findings survive direct checking:

- **Conditional identification improves.** I independently aggregated the stored `8,400 ├ù 7 ├ù 135` voxel-statistics array. All 70 regional density/volume profile-span summaries agreed with the archived CSV to numerical precision.
- **Cross-acquisition fits prefer substantially different volumes.** Recomputing the cortical fits from the numerical libraries reproduced CDMDΓÇÖs \(V=0.8153\) pL and ConnectomeΓÇÖs \(V=0.4021\) pL, together with the nominal-node profile spans \(0.5957ΓÇô0.9546\) and \(0.2714ΓÇô0.5507\) pL. These reproduce [Figure 17](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/explainer_v3/madi_post_abstract_v3.html:277>).

[EXTRAPOLATION] The defensible biological conclusion is narrower: **these fitted parameters have not demonstrated acquisition invariance or anatomical specificity.** Different participants, tissue selections, scanners, pulse widths, echo times, and reconstructions prevent attributing the shift specifically to diffusion time.

[EXTRAPOLATION] The literature opportunity is therefore a rigorous account of *precision under misspecification*: complementary measurements can sharply locate an effective parameter even when its biological interpretation is wrong. Establishing that quantitatively would be valuable. Merely showing that two times improve fitting is less distinctive: multi-\(b\), multi-time acquisition already plays a central role in [NEXI](https://pubmed.ncbi.nlm.nih.gov/35523369/).

## II. Verified Consensus & Adjudicated Disagreements

### 1. The available workers converge; their principal differences concern emphasis

[EVIDENCE] All three Terra reports distinguish conditional precision from biological accuracy, recognize cross-dataset confounding, and favor paired acquisitions and competing-model predictions. There is no sharp scientific disagreement among these three on those points.

[EXTRAPOLATION] Their meaningful fault line is prioritization: Worker 04 emphasizes numerical provenance, Worker 05 emphasizes discrepancy and uncertainty, and Worker 06 emphasizes acquisition dependence and geometrical compensation. My adjudication is that provenance checks should first resolve historical concerns, after which **calibrated inference and controlled transfer** become the principal scientific priorities.

### 2. Worker 04 leaves a historical-library concern unresolved that the artifacts substantially resolve

[EVIDENCE] The August physics audit explicitly concerns `madi_dense_universal.npz`. The libraries actually loaded by the cohort analysis and cortical transfer figures identify **`madi_dense_universal_remediated.npz`** as their parent. Their embedded metadata records:

- v5 schema and exact full-facet classification;
- finite-lobe encoding;
- 40 ensembles ├ù **50,000** walkers;
- explicit geometry validation;
- subsequent interpolation in geometry coordinates.

The cohort loader names its library in [core.py:32](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/two_delta_hypotheses/core.py:32>); the transfer figure script names both waveform-specific libraries and checks their matching parameter grids in [make_figures_v2.py:46](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/cortical_decay_figures_v2/make_figures_v2.py:46>).

[EVIDENCE] Thus, the old clamped-geometry and approximate-classifier findings should **not** be presented as established defects of these figures. Worker 04 appropriately qualified its uncertainty, so this is an incomplete audit rather than an invented defect. The current artifacts supply important evidence the worker did not extract.

[EVIDENCE] A real remaining issue is that the parent stores Monte Carlo variance, while the fitting subsets omit those arrays. Their refinement metadata also records 55,845 interpolated entries and 1,173 entries using the RBF fallback. The separate stencil study used 40 ├ù 100,000 walkers; its quantitative derivative-noise results cannot simply be assigned to this 40 ├ù 50,000 production artifact.

[EXTRAPOLATION] The next numerical audit should focus on **posterior-relevant interpolation error and propagated simulation uncertainty**, supported by a hash-linked manifestΓÇönot assume the August defects persisted.

### 3. The identifiability result is real, but its causal interpretation needs tightening

[EVIDENCE] The [HTMLΓÇÖs identification section](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/explainer_v3/madi_post_abstract_v3.html:109>) correctly describes a best-fit projection with a nominal \(\Delta\chi^2=3.84\) cutoff. [s1_tier1.py:127](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/two_delta_hypotheses/s1_tier1.py:127>) implements that rule without prior weights. The archived density spans are:

| Protocol | [EVIDENCE] Regional density spans, decades |
|---|---:|
| Short-time, three shells | 1.208ΓÇô1.464 |
| Long-time, three shells | 1.709ΓÇô2.001 |
| Mixed A, three shells | 0.256ΓÇô0.512 |
| Mixed B, three shells | 0.262ΓÇô0.589 |
| Nine shells | 0.119ΓÇô0.232 |

[EVIDENCE] Worker 06 correctly observes that the matched comparisons change **both timing and the sampled \(b\)-values**. Matching volume counts excludes ΓÇ£more imagesΓÇ¥ as the explanation, but does not isolate the effect of time from the particular \(b\)-time allocation.

[EXTRAPOLATION] Describe the result as superiority of the **tested mixed-time protocols**, conditional on this library and likelihood. A causal claim about adding time requires a crossed design measuring the same \(b\)-set at both times.

[EVIDENCE] A small code-level error escaped the workers: after standardizing \(\log\rho\) and \(\log V\), [s1_tier1.py:93](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/two_delta_hypotheses/s1_tier1.py:93>) uses \((\sigma_{\log\rho},-\sigma_{\log V})\) as the constant-packing tangent. The correct direction is proportional to \((1/\sigma_{\log\rho},-1/\sigma_{\log V})\). The stored scales make the discrepancy only about \(0.47^\circ\); it affects the eigenvector-alignment diagnostic, not the verified profile narrowing.

### 4. Worker 05 overgeneralizes SMEXΓÇÖs transfer advantage

[EVIDENCE] The [HTML, ΓÇ£Where SMEX predicted betterΓÇ¥](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/explainer_v3/madi_post_abstract_v3.html:226>), explicitly separates cortical and whole-brain signal-class results. The [underlying scores](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/cortical_decay_figures/model_scores.csv>) give:

| Comparison | [EVIDENCE] Cell ΓåÆ SMEX raw score | [EVIDENCE] RMS improvement |
|---|---:|---:|
| Whole-brain, CDMD ΓåÆ C2 | 39.24 ΓåÆ 4.60 | 2.92-fold |
| Whole-brain, C2 ΓåÆ CDMD | 17.71 ΓåÆ 5.38 | 1.82-fold |
| Cortex, CDMD ΓåÆ C2 | 23.50 ΓåÆ 20.60 | 6.4% reduction |
| Cortex, C2 ΓåÆ CDMD | 26.59 ΓåÆ 24.34 | 4.3% reduction |

[EVIDENCE] Moreover, the **joint cortical score is slightly worse for SMEX:** 12.56 versus 12.19. Worker 06 preserves the modest cortical advantage; Worker 05ΓÇÖs broad ΓÇ£substantially worseΓÇ¥ characterization does not.

[EVIDENCE] These are raw squared-error sums divided by the shared tolerance squared. Figure 13 divides them by shell count for plotting. Neither presentation is a calibrated reduced-\(\chi^2\) model-selection test.

[EXTRAPOLATION] SMEX is a useful challenger with a substantial advantage in one signal-selection setting. The repository does not establish general cortical superiority, much less correct SMEX exchange parameters.

### 5. The volume shift passes one test; the original window-tracking hypothesis does not pass consistently

[EVIDENCE] The [original decision rule](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/work/WINDOW_TEST_PREREGISTRATION.md:16>) requires **both** \(V_{\mathrm{C2}}/V_{\mathrm{CDMD}}<0.65\) and \(k_{\mathrm{C2}}/k_{\mathrm{CDMD}}>1.3\). A primary archived class-median comparison gives 0.533 and 0.933, respectively. It therefore falls into the ruleΓÇÖs ambiguous category.

[EVIDENCE] The later preprocessing comparison addresses persistence of the volume difference. It does not retroactively satisfy the earlier joint hypothesis. The [HTML, Figure 15 discussion](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/explainer_v3/madi_post_abstract_v3.html:258>) already acknowledges this distinction and the replacement CSF mask.

[EXTRAPOLATION] ΓÇ£The volume difference survives tested preprocessing variantsΓÇ¥ is supported. ΓÇ£The data confirm pure window trackingΓÇ¥ is not.

### 6. Noise criticism is justified, but neither the workers nor the memo should overstate calibration

[EVIDENCE] Worker 05 correctly catches the memoΓÇÖs false universal rejection claim: \(\chi^2=4.4\) on two degrees of freedom gives \(p\approx0.111\). It also correctly distinguishes posterior width from sampling variability.

[EVIDENCE] However, Figure 9 itself displays **one subject**; the cohort RMS of approximately 0.0050 is supplied by the accompanying text and cohort analysis. The one-subject log has regional thermal scores reaching 43.7, whereas the cohort summary gives approximately 18ΓÇô37. These are different summaries, not contradictory measurements. See [the noise section](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/explainer_v3/madi_post_abstract_v3.html:161>).

[EXTRAPOLATION] The findings memoΓÇÖs stronger assertion that essentially all narrowing represents genuine information and that the published advantage is necessarily conservative goes beyond its controls. Correct-model simulations cannot establish robustness to missing physics. The one-subject amplitude/diffusivity analysis already demonstrates that the advantage can shrink materially.

### 7. Exchange compensation is verified; analytical-model failure has a narrower meaning

[EVIDENCE] The [cross-model output](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/cdmd_cohort/nexi_comparison/outputs/crossmodel.md>) confirms that a practically non-exchanging SMEX signal can yield a MADI posterior-mean rate of 44.7 s\(^{-1}\). Strictly, that example uses \(t_{\rm ex}=10^6\) ms rather than mathematical zero exchange. Its substantive implication survives: substantial apparent MADI exchange can arise from structural mismatch.

[EVIDENCE] Conversely, [Figure 14ΓÇÖs](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/explainer_v3/madi_post_abstract_v3.html:240>) median fitted/assigned rate ratio of 0.0025 is correctly archived. But [the tested formula](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/interp_to_equation_probe.py:124>) uses constant pool diffusivities and \(t=\Delta-\delta/3\), rather than propagating restricted magnetization through the full waveform.

[EXTRAPOLATION] This rejects that compact surrogate as a parameter-preserving replacement. It does not establish that analytical descriptions of permeable restricted geometry are impossible.

## III. Novel Extensions & Deeper Theoretical Critique

[EXTRAPOLATION] The following developments go beyond the three available reports. Their absence from the missing Haiku reports cannot be established.

### A. The \(t^{3/2}\) argument is a conditional similarity law

[EXTRAPOLATION] For a self-similar permeable geometry under rectangular PGSE, a useful dimensionless representation is

\[
S=F\!\left(v_i,\ qL,\ \frac{D_0\delta}{L^2},
                 \frac{D_0\Delta}{L^2},\ \frac{PL}{D_0}\right),
\]

where \(P\) is permeability and \(L\propto V^{1/3}\). Complete similarity requires simultaneous transformations

\[
(\delta,\Delta)\rightarrow c(\delta,\Delta),\quad
L\rightarrow\sqrt c\,L,\quad
q\rightarrow q/\sqrt c,\quad
P\rightarrow P/\sqrt c.
\]

These preserve \(b\), give \(V\rightarrow c^{3/2}V\), and give a permeability-derived rate \(k\rightarrow k/c\).

[EVIDENCE] The actual protocols do not satisfy one common \(c\): pulse-width ratio is 0.75, separation ratios are \(13/19\) and \(30/49\), and effective-time ratios are approximately 0.673 and 0.604. Individually, those effective-time ratios predict volume ratios of 0.553 and 0.470. The geometric-mean prediction of approximately 0.51 conceals that mismatch. Protocol values appear in [the window section](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/explainer_v3/madi_post_abstract_v3.html:252>).

[EXTRAPOLATION] **Decisive control:** first test exact scaled-waveform pairs in simulation, then separately perturb \(\delta/\Delta\). This distinguishes true similarity from a coincidental fit-volume ratio. A twofold volume change also corresponds to only about a 21% linear-size change; that is the appropriate scale for interpreting the underlying restriction length.

### B. MADIΓÇÖs rate label, physical flux, and residence time are distinct quantities

[EVIDENCE] The code assigns

\[
k_{\rm label}=p_p\sqrt{\frac{D_0}{6t_s}}\,
                 \langle A/V\rangle
\]

with the relevant unit conversion. It explicitly distinguishes this quantity from inverse intracellular lifetime. See [walker_gpu.py:50](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/madi/walker_gpu.py:50>). I also inspected the original SI text: its Figure S6 discussion distinguishes averages of \(A/V\), ratios of averages, and harmonic averaging. Thus, asking whether the nominal rate *is* an experimentally validated lifetime, as Worker 04 does, overlooks an intentional distinction.

[EXTRAPOLATION] Even under a well-mixed-cell approximation, water-volume-weighted survival is

\[
Q(t)=\frac{\sum_i V_i e^{-PA_i t/V_i}}{\sum_i V_i},
\]

whose initial hazard is \(P\sum_i A_i/\sum_i V_i\), generally different from \(P\langle A/V\rangle\). A heterogeneous population need not have a single exponential residence distribution.

[EXTRAPOLATION] There is also a specific numerical-physics check none of the available reports develops. For Gaussian normal increments with variance \(2D_0t_s\), the one-step crossing flux across a locally planar membrane is proportional to

\[
p_p\sqrt{\frac{D_0}{\pi t_s}}.
\]

Relative to the Eq. 5 coefficient, the ratio is \(\sqrt{6/\pi}\approx1.382\). This follows from integrating the Gaussian crossing probability; I independently checked that integral.

[EXTRAPOLATION] **This is not a demonstrated 38% error in the fitted human rate.** It is a precise reason to benchmark the label against flux in a planar or monodisperse test, with timestep convergence and explicit averaging conventions. Preserve the intended MADI label while measuring its relationship to physical transport. Such algorithm-specific permeability calibration is central to [Monte Carlo membrane modeling](https://pmc.ncbi.nlm.nih.gov/articles/PMC8026575/).

### C. A high-\(b\) signal exponent is not NovikovΓÇÖs disorder exponent

[EVIDENCE] The [HTMLΓÇÖs \(\nu\)](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/explainer_v3/madi_post_abstract_v3.html:269>) is a two-point slope of normalized signal versus time. The structural-disorder analysis of Lee, Papaioannou, Novikov, and Fieremans concerns asymptotic behavior of **diffusivity and kurtosis**, including an approximately \(t^{-1/2}\) dependence in their measured regime. These are different observables. [Primary study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7736473/).

[EXTRAPOLATION] In a valid cumulant regime,

\[
\ln S=-bD(t)+\frac{b^2D(t)^2K(t)}6+\cdots.
\]

Consequently, \(-d\ln S/d\ln t\) combines derivatives of both \(D\) and \(K\), depends on \(b\), and need not equal any structural exponent. A declining \(D(t)\) tends to raise fixed-\(b\) signal; declining kurtosis can push the other way. At \(b=4250\), truncating this expansion requires separate validation.

[EXTRAPOLATION] Measure low-\(b\) \(D(t)\), moderate-\(b\) \(K(t)\), and high-\(b\) signal jointly. Demand that a candidate mechanism explain their **combined timing and weighting dependence**. Neither the sign of the high-\(b\) change nor a two-point power-law fit uniquely identifies exchange.

### D. Global PCA rank cannot establish local parameter identifiability

[EVIDENCE] [Figures 8, A5, and A6](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/explainer_v3/madi_post_abstract_v3.html:154>) count principal components of centered signals across a broad library domain.

[EXTRAPOLATION] A curved one-parameter signal trajectory can occupy several PCA directions. Four above-threshold components from a three-parameter model therefore do not imply four independent physiological measurements, nor guarantee identification of all three parameters.

[EXTRAPOLATION] A stronger acquisition analysis would evaluate the noise-whitened local Jacobian **after removing directions explainable by amplitude, diffusivity, relaxation, and other nuisance parameters**:

\[
F_{\theta|\eta}=\widetilde J_\theta^\top
                 (I-P_{\widetilde J_\eta})
                 \widetilde J_\theta.
\]

Then use global profiles to detect separated solutions that local Fisher analysis misses. This directly tests whether the added timing distinguishes tissue parameters or merely distinguishes them under fixed nuisance assumptions.

### E. The discrepancy estimator has a calculable reuse bias

[EVIDENCE] [cdmd_one_subject.py:50](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/probes/cdmd_one_subject.py:50>) fits the full data, subtracts that same prediction from both halves, averages residual cross-products, and uses their absolute magnitude in the effective variance.

[EXTRAPOLATION] For a local linear least-squares approximation with projection matrix \(H\), independent equal-variance half-noises, and full-average noise variance \(\sigma_f^2\),

\[
E[r_{A,j}r_{B,j}]
   =d_{\perp,j}^2-\sigma_f^2H_{jj}.
\]

The shared fitted prediction induces anticorrelation. Taking the absolute value can turn a negative fitting artifact into a positive discrepancy contribution.

[EXTRAPOLATION] Therefore, ΓÇ£thermal plus discrepancyΓÇ¥ is a sensitivity model, not yet a calibrated uncertainty model. Quantify the estimatorΓÇÖs bias with repeated-data simulations or an appropriate cross-fitting scheme, and include shared-\(S_0\) covariance. Odd/even directions also require angular balancing before their difference can be interpreted as purely thermal.

### F. The transfer test changes the statistical object as well as the acquisition

[EVIDENCE] The [HTMLΓÇÖs curve construction](<C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI/analysis/post_abstract_strategy/explainer_v3/madi_post_abstract_v3.html:95>) takes a separate voxel median for each shell. Some target populations are selected using diffusion signals, including a high-\(b\) criterion.

[EXTRAPOLATION] A vector of shell-wise medians need not correspond to any single voxel or common tissue mixture. Moreover, applying the same signal threshold under different waveforms can select different microstructural populations. Parameter freezing alone does not remove this selection effect.

[EXTRAPOLATION] The decisive transfer analysis should use fixed anatomical selections, matched voxels where possible, and voxelwise predictions before aggregating residuals. Bootstrap subjects and spatial blocks rather than treating thousands of correlated voxels as independent biological replicates.

## IV. Peer Reception Matrix (Novikov, Springer, Jelescu) & Required Controls

[EXTRAPOLATION] These are forecasts grounded in published work, not attributed statements or endorsements. Novikov and Jelescu also coauthored NEXI; presenting them as opposing ΓÇ£disorderΓÇ¥ and ΓÇ£exchangeΓÇ¥ camps would misrepresent the literature.

| Peer | [EVIDENCE] Relevant published foundation | [EXTRAPOLATION] Likely reception and required control |
|---|---|---|
| **Novikov** | Time-dependent \(D\) and \(K\) can reveal structural disorder; exchange may coexist with it. [Lee et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7736473/) | Would likely value the transfer failure but demand a demonstrated physical regime. Require joint \(D(t)\), \(K(t)\), and high-\(b\) predictions, finite-waveform modeling, and a quantitative disorder alternative. |
| **Springer** | Diffusigraphic shutter speed depends on \(q^2|D_i-D_e|\); changing gradients changes exchange sensitivity without changing intrinsic kinetics. [LeeΓÇôSpringer](https://pubmed.ncbi.nlm.nih.gov/12594747/) | Would likely press hardest on faithful rate definitions and encoding physics. Require flux/lifetime/label reconciliation, original-protocol replication, TE dependence, and independent exchange perturbations. |
| **Jelescu** | Multicompartment fitting can have distinct plausible solutions; NEXI explicitly examines exchange alongside soma and disorder contributions. [Degeneracy study](https://pubmed.ncbi.nlm.nih.gov/26615981/), [NEXI](https://pubmed.ncbi.nlm.nih.gov/35523369/) | Would likely welcome the profile analysis but reject sharpness as validation. Require recovery of all plausible solutions, realistic noise and boundary behavior, independent substrates, and held-out predictions with uncertainty. |

[EXTRAPOLATION] All three perspectives favor a geometry-aware forward model over an arbitrary increase in fit flexibility. A promising analytical extension would propagate restricted diffusion modes with permeability and relaxation through the actual waveform. Its acceptance criteria should include conservation at zero gradient, detailed balance, impermeable and free-diffusion limits, and prediction of unseen timingsΓÇönot merely improved fit to the existing library.

## V. Prioritized Next Steps

1. **[EXTRAPOLATION] Reconcile the evidence package before expanding the claims.** Obtain the missing Haiku reports; link each figure to input hashes, library metadata, processing choices, and code. Correct the historical-library implication, cortical SMEX overstatement, universal rejection statement, and standardized-coordinate tangent.

2. **[EXTRAPOLATION] Validate the numerical regions that determine the conclusions.** Independently simulate off-grid points around the two volume minima and profile boundaries. Test timestep convergence and planar-membrane flux calibration. Preserve and propagate simulation/interpolation uncertainty. Dense interpolation alone does not supply independent forward-model validation.

3. **[EXTRAPOLATION] Calibrate inference across the cohort.** Extend nuisance analyses, correct or calibrate the residual cross-product estimator, model normalization covariance, and evaluate coverage under both matched and deliberately mismatched substrates. Report subject-level effects and boundary hits.

4. **[EXTRAPOLATION] Run a controlled acquisition-invariance experiment.** Use the same participants, scanner, anatomy, and matched \(b\)-sets across several times; control TE and vary pulse width deliberately. Prespecify bidirectional transfer and a genuinely held-out timing. Separate persistent parameter shifts from failure of the predicted signal.

5. **[EXTRAPOLATION] Optimize discrimination among plausible models.** Compare closed-cell, neurite-exchange, disorder, and restricted-plus-exchange models after nuisance adjustment and equal acquisition-cost accounting. Favor measurements where their predictive distributions separate, rather than where one model alone reports the smallest CRLB.

6. **[EXTRAPOLATION] Reserve cellular and metabolic claims for independent validation.** Use preparations with separately measured geometry and transport, then anatomically registered validation. Demonstrating passive water exchange would still not establish metabolic activity.

[EXTRAPOLATION] **My recommendation is to build the paper around conditional identification and the limits of parameter transfer.** The repository already contains credible evidence for that contribution. Demonstrating that the parameters follow tissue across controlled acquisitions is the next scientific threshold.
