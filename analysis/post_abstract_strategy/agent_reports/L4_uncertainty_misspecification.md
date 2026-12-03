# L4: Uncertainty, degeneracy, identifiability and model misspecification

Scope: literature on uncertainty quantification, degeneracy, identifiability and model misspecification in diffusion-MRI microstructure inference and adjacent fields. Web search hit rate limits several times, so several items were checked only via WebFetch of abstract pages or search snippets. Each source is tagged with how it was read:
[full text] / [HTML full text] / [abstract only] / [search snippet only] / [WebFetch summary, partial] / [unverified].

Several brief entries differ from the sources as found. Those corrections are listed first.

## 0. Corrections to the brief

- **arXiv 2508.19478** is titled "Bayesian Insights into Exchange and Restriction in Gray Matter Diffusion MRI" (Jallais, Uhl, Pavan, Molendowska, Jones, Jelescu, Palombo; first submitted 26 Aug 2025, v3 revised 11 Jun 2026). It tests two GM models with exchange, NEXI and SANDIX, against NLLS, using muGUIDE. The abstract reports no scan-rescan result and no misspecification analysis. The brief's "scan-rescan" detail is therefore unconfirmed. [abstract only]
- **Coelho et al. 2019** is in *Magnetic Resonance in Medicine* 82(1):395-410 (DOI 10.1002/mrm.27714), not IEEE. Title: "Resolving degeneracy in diffusion MRI biophysical model parameter estimation using double diffusion encoding." An arXiv preprint (1809.05059) is titled "Double Diffusion Encoding Prevents Degeneracy in Parameter Estimation of Biophysical Models in Diffusion MRI." [search snippet only]
- **Powell et al. 2026** is in *NMR in Biomedicine* 39:e70277, titled "Hierarchical Bayesian Modelling Improves Microstructural Parameter Mapping in Diffusion and Exchange MRI Data". The exchange application is the apparent exchange rate (AXR) model, not "BBB-FEXI" by name. Its bioRxiv preprint is 10.1101/2025.09.04.674046. [search snippet only]
- **Jallais et al. MELBA 2022** authors are Jallais, Rodrigues, Gramfort, Wassermann (not Palombo). arXiv 2111.08693. [search snippet only]
- **Lampinen et al. 2023** (NeuroImage 282:120338) has no Westin among its authors. The Westin link is to Lampinen et al. 2020, "Towards unconstrained compartment modeling in white matter using diffusion-relaxation MRI with tensor-valued diffusion encoding" (Westin is an author). [search snippet only]

## 1. Source-by-source findings

### 1a. Jallais and Palombo, muGUIDE

- Jallais M, Palombo M. "Introducing µGUIDE for quantitative imaging via generalized uncertainty-driven inference using deep learning." eLife 2024, RP101069 (VOR 26 Nov 2024). CC BY 4.0. arXiv 2312.17293 (earlier title "µGUIDE: a framework for microstructure imaging via generalized uncertainty-driven inference using deep learning"). [search snippet only; arXiv abs page WebFetch, abstract only]
- Method: simulation-based inference with a neural posterior estimator (NPE), an MLP-based density estimator. Gives full posteriors for any forward model. The eLife assessment reports better performance than conventional Bayesian approaches and generalisation across protocols and model complexity. [search snippet only]
- **Ambiguity measure**: defined as the FWHM of the posterior, expressed as a percentage of the prior range. It is a prior-relative width, so it measures how much the prior is narrowed by the data. It is not a prior-free identifiability measure. [search snippet only]
- The arXiv abstract says the posteriors "quantify the uncertainty and ambiguity of the estimated parameters." It says nothing about model mismatch, out-of-distribution inputs, or validation details. [abstract only]
- Inference: muGUIDE's uncertainty is conditional on the simulator being correct. The paper as summarised has no test for misspecified signals, so the posteriors can be narrow and confident when the forward model is wrong.

### 1b. Jallais et al. 2022, MELBA

- Jallais M, Rodrigues PLC, Gramfort A, Wassermann D. "Inverting brain grey matter models with likelihood-free inference: a tool for trustable cytoarchitecture measurements." MELBA 2022, pp. 1-27. arXiv 2111.08693 (v1 Nov 2021, v2 May 2022). [search snippet only]
- Three-compartment GM model (neurites, somas, ECS). Motivation: the Standard Model fails in GM because of cell bodies. Inference: normalising-flow density estimators (LFI). Full posterior, credible intervals, and "indeterminacies" are characterised. Validated on dmipy simulations and two public datasets. [search snippet only]
- A later µGUIDE description credits this paper with introducing LFI posterior/uncertainty quantification for a GM model. [search snippet only]

### 1c. "Trusting the inverse" (Villarreal Haro et al.)

- **Not found.** Three searches returned no paper by Villarreal Haro, and no "reliability index" for dictionary or NN microstructure estimates. Related items found: Ye et al. (residual-bootstrap uncertainty for deep-learning microstructure estimates, lacking uncertainty output in prior work); Lasso bootstrap (Ye et al. 2020, cited by Rensonnet et al.); Frontiers in Neuroscience 2024 (doi 10.3389/fnins.2024.1400499), dictionary/NN acceleration of Microstructure Fingerprinting. [unverified; search snippets only]
- Treat the title, author and reliability index as unverified until the user supplies a DOI.

### 1d. Jallais/Palombo/Jelescu 2025 (arXiv 2508.19478)

See Section 0. Reported findings (abstract): extracellular diffusivity and neurite signal fraction were estimated robustly. Exchange time and soma radius showed high uncertainty and estimation bias, especially at realistic noise and reduced protocols. Authors recommend reporting uncertainty and flagging unreliable estimates. [abstract only]

### 1e. Jelescu, Veraart, Fieremans, Novikov 2016 (degeneracy)

- "Degeneracy in model parameter estimation for multi-compartmental diffusion in neuronal tissue." NMR Biomed 29(1):33-47, 2016 (online 29 Nov 2015). DOI 10.1002/nbm.3450. PMC4920129. [WebFetch summary of PMC full text, partial: first 100k of 122k characters read]
- Model: two-compartment NODDIDA (intra- and extra-neurite) with Watson dispersion; six parameters including S0; five are fitted (f, Da, De,∥, De,⊥, κ).
- Two local minima of the objective are both biophysically plausible: one with Da < De,∥ and low dispersion, one with Da > De,∥ and higher dispersion. Quote: "choosing between the two minima based on the associated objective function values is essentially impossible" (at realistic SNR).
- Each minimum sits in a flat "pipe-like" valley. Noise moves the estimate far along the valley, producing bias, large uncertainty and spurious correlations (especially f, Da, κ).
- Remedies suggested: higher b-values up to 10 ms/µm², a priori biological knowledge for initialisation, histological validation. No diffusion-time or relaxation remedy is proposed.
- Relevance: this is the direct precedent that a fitted point estimate can sit on a degenerate valley and that goodness-of-fit cannot choose among branches.

### 1f. Novikov, Veraart, Jelescu, Fieremans 2018 (rotational invariants)

- "Rotationally-invariant mapping of scalar and orientational metrics of neuronal microstructure with diffusion MRI." NeuroImage 174:518-538 (2018). DOI 10.1016/j.neuroimage.2018.03.006. arXiv 1609.09144. [search snippet only]
- Scalar-tensor factorisation via spherical harmonics and rotational invariants. Finds scalar-parameter estimation generally degenerate: several branches fit almost equally well, and only one matches biophysics. Branch choice varies across the brain. Applied to a 21-shell human dataset. [search snippet only]

### 1g. Coelho et al. 2019 (double diffusion encoding)

- Coelho S, Pozo JM, Jespersen SN, Jones DK, Frangi AF. "Resolving degeneracy in diffusion MRI biophysical model parameter estimation using double diffusion encoding." MRM 82(1):395-410 (2019). DOI 10.1002/mrm.27714. arXiv 1809.05059. [search snippet only]
- Argues DDE adds information that SDE lacks, removing the NODDIDA degeneracy. Simulations: DDE reduces bias and MSE across the feasible 5D parameter space. Prior work (Novikov et al.) indicated the degeneracy is built into the Standard Model and needs high b-values. [search snippet only]

### 1h. Lampinen et al. (multidimensional encoding and relaxation)

- Lampinen B, Szczepankiewicz F, Lätt J, Knutsson H, Mårtensson J, Björkman-Burtscher I, van Westen D, Sundgren PC, Ståhlberg F, Nilsson M. "Probing brain tissue microstructure with MRI: principles, challenges, and the role of multidimensional diffusion-relaxation encoding." NeuroImage 282:120338 (2023). Published online 19 Aug 2023. [search snippet only]
- Argues that common diffusion and T2 model assumptions can produce wrong interpretations, and that multidimensional encoding removes many of them. Diffusion-relaxation estimation suffers from degeneracy and low precision. [search snippet only]
- Lampinen B, Szczepankiewicz F, Mårtensson J, van Westen D, Hansson O, Westin CF, Nilsson M. "Towards unconstrained compartment modeling in white matter using diffusion-relaxation MRI with tensor-valued diffusion encoding." MRM 2020. Cramér-Rao-based protocol optimisation; precise estimates need seven or more shells with unique b/TE combinations. [search snippet only]

### 1i. Rafipoor et al. 2022 (BENCH)

- Rafipoor H, Zheng H, Griffanti L, Jbabdi S, Cottaar M. "Identifying microstructural changes in diffusion MRI; How to circumvent parameter degeneracy." NeuroImage 260 (2022), article 119452. DOI 10.1016/j.neuroimage.2022.119452. [search snippet only; full text not read]
- Method: BENCH (Bayesian EstimatioN of CHange). Trains models on simulations to predict measurement shifts for hypothesised parameter changes. Estimates the likelihood of each change model given the difference between two datasets. Relies on an assumption of sparse change. Simulations with the standard model on multi-shell data recover changes; applied to a UK Biobank subset for WMH (increased extra-axonal signal reported). [search snippet only]
- The authors frame the target as differences between conditions, not absolute parameter values. Relevant to test-retest and two-condition designs.

### 1j. Powell et al. 2026 (hierarchical Bayesian exchange)

- Powell E et al. "Hierarchical Bayesian Modelling Improves Microstructural Parameter Mapping in Diffusion and Exchange MRI Data." NMR Biomed 39:e70277 (2026, open access). bioRxiv 10.1101/2025.09.04.674046. [search snippet only]
- Extends a general hierarchical Bayesian framework to mean-signal DKI and to AXR (BBB filter exchange) via MCMC. Compared with voxelwise least squares on synthetic data and ten test-retest volunteer datasets (ISMRM 2024 abstract, same group). Code: Matlab and Python on GitHub. [search snippet only]
- Precedent: Powell et al. 2023 MRM (doi 10.1002/mrm.29616) found that relaxation and partial volume can cause model-dependent biases in BBB-FEXI. [search snippet only]

### 1k. Orton et al. 2014 (IVIM shrinkage prior)

- Orton MR, Collins DJ, Koh DM, Leach MO. "Improved intravoxel incoherent motion analysis of diffusion weighted imaging by data driven Bayesian modeling." MRM 71:411-420 (2014). [search snippet only]
- Data-driven Bayesian shrinkage prior built from the ROI distribution. Outlying estimates are pulled toward the centre. Reported to reduce estimation uncertainty; later work (cardiac IVIM, breast lesions, AUC 0.83 to 0.92) uses it. [search snippet only; follow-up abstracts]
- Caveat: the prior is estimated from the same data it then regularises, so the posterior width is partly set by the sample. That is an empirical-Bayes issue for uncertainty reporting, and it is my inference, not stated in the snippets.

### 1l. Simulation-based inference under misspecification

- Cannon P, Ward D, Schmon SM. "Investigating the impact of model misspecification in neural simulation-based inference." arXiv 2209.01845 (Sep 2022). [search snippet only]
  - First broad study of neural SBI under several misspecification types. No tested mitigation prevents failure in all cases. Conclusion: new approaches are needed.
- Ward D et al. (author list partly verified; first author Ward, with Cannon and Schmon per snippet). "Robust neural posterior estimation and statistical model criticism." NeurIPS 2022 (arXiv 2210.06564). [search snippet only]
  - Proposes robust NPE (RNPE). Reports that naive NPE gives misleading, erratic posteriors under misspecification, and RNPE performs well across tasks. Includes a model-criticism component.
- Huang D, Bharti A, Souza A, Acerbi L, Kaski S. "Learning robust statistics for simulation-based inference under model misspecification." NeurIPS 2023 (arXiv 2305.15871). [search snippet only]
  - Adds a regularisation term to the training loss that penalises summary statistics whose simulated values drift from the observed data. Tested on misspecified high-dimensional time series and real radio propagation data. [search snippet only]
- Brynjarsdóttir J, O'Hagan A. "Learning about physical parameters: the importance of model discrepancy." Inverse Problems 30(11):114007 (2014). [abstract only, via author page and secondary citations]
  - Discrepancy is confounded with calibration parameters; resolving this needs meaningful prior information on the discrepancy. Ignoring discrepancy can severely mislead parameter inference.
- Kennedy MC, O'Hagan A. "Bayesian calibration of computer models." JRSS-B 63(3):425-464 (2001). DOI 10.1111/1467-9868.00294. [search snippet only]
  - Observation model y = m(θ,x) + δ(x) + ε, with a GP prior on the discrepancy δ. Tuo and Wu (2016) show cases where KOH calibration gives unreasonable parameter results, though prediction is more robust. [search snippet only]

### 1m. Tempering and coarsening

- Grünwald P, van Ommen T (2017, Bayesian Analysis; exact title not verified in this pass). SafeBayes: learning-rate η chosen from the data. Standard Bayes overfits under misspecification. [search snippet only; arXiv 1412.3730]
- Wu P-S, Martin R (2020), "A comparison of learning rate selection methods in generalized Bayesian inference" (arXiv 2012.11349). R-SafeBayes vs I-SafeBayes: R-SafeBayes performed better in their examples. Coverage of generalised Bayes credible regions depends on how η is chosen. [search snippet only]
- Miller JW, Dunson DB. "Robust Bayesian inference via coarsening." JASA 114(527):1113-1125 (2019). arXiv 1506.06101. Conditions on a neighbourhood of the empirical distribution. With relative-entropy neighbourhoods, the coarsened posterior is a tempered likelihood, so it works with standard samplers. [search snippet only]

### 1n. Identifiability and profile likelihood

- Raue A, Kreutz C, Maiwald T, Bachmann J, Schilling M, Klingmüller U, Timmer J. "Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood." Bioinformatics 25(15):1923-1929 (2009). DOI 10.1093/bioinformatics/btp358. [search snippet only]
  - Profile likelihood detects structural non-identifiability (functionally related parameters) and practical non-identifiability (limited data). Flat profile = non-identifiable; plateau = practical non-identifiability; sharp minimum = identifiable. Software: PLE (MATLAB), PottersWheel add-on.
- Conte et al. (structural and practical identifiability of nested compartment models for MRI; PLoS Comput Biol 2024, bioRxiv 2023). [search snippet only; method not confirmed as profile likelihood]
  - All models structurally identifiable; practical identifiability depends strongly on data quality. Relevant to DCE/MRI pharmacokinetic models. Not confirmed as using profile likelihood.
- Lopata and van Riel (EMBC 2004), generalised and extended Kety models: bias of 10-120% for sampling times >4 s, with low estimated variance. [search snippet only] Shows precision can look good while bias is large.
- Transtrum MK, Machta BB, Brown KS, Daniels BC, Myers CR, Sethna JP. "Perspective: Sloppiness and emergent theories in physics, biology, and beyond." J Chem Phys 143(1):010901 (2015). DOI 10.1063/1.4923066, arXiv 1501.07668. [search snippet only]
  - Sloppy-model argument: Fisher metric defines a model manifold with a hierarchy of widths. Quinn et al., "Information geometry for multiparameter models," Rep Prog Phys 86(3) (2023), arXiv 2111.07176. [search snippet only]
  - **No MRI-microstructure application was found.** Unverified: whether any diffusion-MRI paper uses sloppiness or manifold-boundary methods.

### 1o. MR fingerprinting

- Zhao B et al. (full author list not verified). "Optimal experiment design for magnetic resonance fingerprinting: Cramér-Rao bound meets spin dynamics." IEEE TMI 38(3):844-861 (2019). arXiv 1710.08062. [search snippet only]
  - Spin dynamics as a discrete-time dynamic system; CRB as an SNR-efficiency measure; sequence parameters optimised under physical constraints. Phantom and simulation gains (about 2x T2 accuracy). [search snippet only]
  - **Model error / partial volume in MRF dictionary matching: not searched. Unverified.** I found no source in this pass.

### 1p. Repeatability and prior dependence

- Free-water-elimination with a Bayesian shrinkage prior for DKI+CSF (ISMRM abstract, title approx. "Free water elimination using a bi-tensor model improves test-retest reproducibility of DTI indices"). Claims improved reproducibility; the abstract does not separate prior-driven from data-driven stability. [search snippet only; unverified]
- Connectom scan-rescan axon-diameter repeatability and DIVIDE MKi repeatability reports: reported high repeatability without an identifiability or prior-only control. [search snippet only]

## 2. Answers

### Q1. Best practice for reporting uncertainty when the forward model is rejected at the thermal-noise level

No single consensus recommendation was found in the sources. The literature offers the options below. Each is listed with its source and known pitfall.

1. **Inflated noise sigma** (what the researcher's sigma_m = 0.011 does, 2.2x thermal). Source: this is the common practice in the SBI and misspecification literature when a fitted noise variance absorbs misfit. Pitfall: it is a single global scale and cannot represent structured residuals (here, residuals structured in b). It can also hide misfit in the posterior width. Inflation tightens or widens intervals in an unprincipled way. I found no source that endorses this as principled.
2. **Learned discrepancy term** (KOH 2001; Brynjarsdottir and O'Hagan 2014). Pitfall: discrepancy is confounded with calibration parameters. Brynjarsdottir and O'Hagan state it is identified only with meaningful prior information on the discrepancy. Tuo and Wu (2016) report unreasonable calibration results for some cases. A GP discrepancy fitted to one protocol may not transfer to another.
3. **Tempered likelihood / learning rate** (Grünwald and van Ommen SafeBayes; Wu and Martin 2020 comparison). Pitfall: choosing η is itself a tuning step, and coverage depends on the chosen method. Tempering does not remove bias. It only changes the width. Applied to a grid posterior, this is a one-parameter fix that may widen intervals without any link to the misfit structure.
4. **Coarsened posterior** (Miller and Dunson 2019). Pitfall: the neighbourhood radius (relative-entropy tolerance) must be chosen. The result is a tempered posterior whose width depends on that tolerance, so the same tuning issue applies.
5. **Robust summary statistics / robust NPE** (Huang et al. 2023; Ward et al. 2022 RNPE, including model criticism). Pitfall: needs an SBI pipeline and simulations under the misspecified process. Cannon et al. (2022) report that no tested mitigation prevents failure in all cases. Robustness is a property of the chosen summaries and of the mismatch type anticipated in training.
6. **Posterior predictive / model criticism** (Ward et al. 2022). Not a fix but a required report: show the observed-versus-predicted residuals and a test statistic. Pitfall: a passing test does not show the model is correct, only that the chosen statistic is not violated.

Practical recommendation drawn from these sources (my inference, not a single paper's claim): report (a) the thermal-noise-level chi2 and structured residuals, (b) the posterior under the nominal noise, (c) at least one robustified posterior (tempered or discrepancy-based), and (d) a sensitivity band over those choices. State that the intervals are conditional on the model class.

### Q2. Has "test-retest repeatability is high because of the prior, not identifiability" been stated in print?

**No direct statement found.** Three closest items:
- Rafipoor et al. 2022 (BENCH): argues that many microstructure models are over-parameterised and not invertible from the data alone, so inference depends on injected prior assumptions. This is the nearest print statement about prior-driven inference, but it is not about test-retest. [search snippet only]
- Jelescu et al. 2016: shows that the fit can land on a degenerate valley, and that noise moves the estimate along it. This implies that a stable-looking repeat estimate can still be a valley artefact, but the paper does not discuss repeatability. [WebFetch summary, partial]
- Orton et al. 2014 and the free-water shrinkage abstract: prior-based shrinkage is presented as improving precision and reproducibility. Neither separates prior-driven from data-driven stability. [search snippet only]

Gap: I found no paper that runs a prior-only (no-data) control on repeatability. Recommend this as an analysis for the ISMRM abstract: compute test-retest wCV under the prior predictive, with the data replaced by noise, and compare to the observed wCV.

### Q3. Prior-free identifiability measures (profile likelihood, identified sets) for microstructure models

**Found none that uses profile likelihood or identified sets for a diffusion-MRI microstructure model.** Specifically:
- muGUIDE / Jallais et al. "ambiguity" is a posterior FWHM relative to the prior range. It is prior-dependent, not prior-free. [search snippet only]
- Jelescu et al. 2016 and Novikov et al. 2018 establish multiple-branch degeneracy by examining the objective function over local minima. This is a prior-free demonstration of non-uniqueness, but it is not a profile likelihood, and it does not give a set-valued identification result. [WebFetch summary; search snippet only]
- Conte et al. (PLoS Comput Biol 2024): structural and practical identifiability analysis for nested compartment models in MRI. Method not confirmed as profile-likelihood. [search snippet only, unverified method]
- Raue et al. 2009 is the reference method. No MRI application was found in these searches.

Recommendation: profile likelihood of the Bayesian forward model (profile over ln(rho/V) and v_i with the other parameters optimised) would be a prior-free check of the researcher's two-Delta claim. This matches audit point (1) in the brief. Sloppy-model analysis (Transtrum et al. 2015) gives the Fisher-metric analogue, but no MRI use was found.

## 3. Items not verified in this pass

- Villarreal Haro et al. "Trusting the inverse": not found. [unverified]
- Rafipoor 2022: title, authors, DOI and BENCH method confirmed; simulation details not read. [search snippet only]
- Coelho 2019 and Lampinen 2023: confirmed by snippet; no full text. Coelho's "IEEE" venue in the brief is incorrect.
- Powell et al. 2026: confirmed by snippet; no full text.
- MRF model error and partial volume in dictionary matching: no source found. [unverified]
- Sloppy models in MRI: none found. [unverified]
- Test-retest prior-only control: none found.
- Jallais 2022 MELBA: confirmed by snippet and arXiv record; no full text.
- Cannon 2022, Ward 2022, Huang 2023: confirmed by snippet; full text not read.
- Grünwald papers: snippet and arXiv only; Bayesian Analysis version not checked.
- Miller and Dunson 2019: confirmed by abstract-level snippet; JASA DOI 10.1080/01621459.2018.1469995 per snippet.

## 4. Suggested next steps

1. Read Rafipoor et al. 2022 full text for how BENCH handles prior dependence (directly relevant to Q2).
2. Read Jallais et al. arXiv 2508.19478 full text to check for scan-rescan and misspecification content, since the brief attributes these to it.
3. Read Ward et al. 2022 (RNPE) and Huang et al. 2023 for concrete misspecification diagnostics that could apply to the library's chi2 result.
4. Ask the user for a DOI for "Trusting the inverse" before citing it.
