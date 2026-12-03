# L5: Protocol optimisation for dMRI microstructure, diffusion-time choice, and model-discrimination design

Date of search: 2026-11-12. Scope: literature only. The repository was not touched.

## Method and limits of this search

- WebSearch hit a rate limit after 6 calls (4 returned "too_many_requests", 1 returned a snippet-only result, 1 returned a result list). Most verification was done with the Europe PMC REST API (`ebi.ac.uk/europepmc/webservices/rest/search`), which returned metadata and abstracts. PubMed web search pages and Google search pages were blocked or empty.
- Read-mode tags: **[abstract only]** = abstract text obtained via Europe PMC or arXiv abs page (summarised by a fetch model, so wording is paraphrase, not verbatim). **[metadata only]** = bibliographic record confirmed, content not read. **[snippet only]** = search-result snippet. **[not verified]** = named in the brief or from memory, not found online in this session.
- No full texts were read. Numbers below come from abstracts and should be checked against the full papers before use.

## 1. Verified sources and key content

### 1a. Design-theory and CRLB-based protocol design

| Source | Read mode | What it establishes |
|---|---|---|
| Alexander DC. "A general framework for experiment design in diffusion MRI and its application in measuring direct tissue-microstructure features." Magn Reson Med 2008;60(2):439-48. PMID 18666109. | [metadata only] | Title, journal, pages confirmed. The CRLB content (ActiveAx origin) is from memory and was not read. |
| Drobnjak I, Zhang H, Ianus A, Kaden E, Alexander DC. "PGSE, OGSE, and sensitivity to axon diameter in diffusion MRI: insight from a simulation study." Magn Reson Med 2016. DOI 10.1002/mrm.25631. PMID 25809657. | [abstract only] | Searched trapezoidal PGSE and OGSE waveforms to maximise dS/d(axon diameter) in a two-compartment non-permeable cylinder model. Idealised parallel fibres: PGSE always maximal. Practical dispersed fibres: low-frequency OGSE is more sensitive. At 60 mT/m, SNR 20, diameters below about 6 um are indistinguishable from zero. At 300 mT/m (MGH Connectom) the limit falls to roughly 2-3 um. The abstract does not state diffusion times or the diameter range simulated. |
| Drobnjak I, Siow B, Alexander DC. "Optimizing gradient waveforms for microstructure sensitivity in diffusion-weighted MR." J Magn Reson 2010. | [not verified] | Not found in this session. Cited from the brief only. |
| Lampinen B, Szczepankiewicz F, Mårtensson J, van Westen D, Hansson O, Westin CF, Nilsson M. "Towards unconstrained compartment modeling in white matter using diffusion-relaxation MRI with tensor-valued diffusion encoding." Magn Reson Med 2020;84(3):1605-1623. DOI 10.1002/mrm.28216. PMID 32141131. | [abstract only] | Sampling schemes varied b, b-tensor shape and TE. Optimised with CRLB. Precise estimates need at least 7 shells with unique (b, b-tensor shape, TE) combinations, about 15 min. Stick fraction about 0.5 in adult WM. |
| Coelho S, Baete SH, Lemberskiy G, Ades-Aaron B, Barrol G, Veraart J, Novikov DS, Fieremans E. "Reproducibility of the Standard Model of diffusion in white matter on clinical MRI systems." arXiv:2202.02399 (2022). | [abstract only] | This is a reproducibility study, not a CRLB design paper. Its 15-min protocols were chosen by minimising the MSE of ML-based SM parameter estimates (task-driven, not CRLB). Two 3T scanners (40 and 80 mT/m), 20 volunteers. CV at or below about 10% voxelwise for SM parameters except free-water fraction. |
| Morez J, Szczepankiewicz F, den Dekker AJ, Vanhevel F, Sijbers J, Jeurissen B. "Optimal experimental design and estimation for q-space trajectory imaging." Hum Brain Mapp 2023;44(4). DOI 10.1002/hbm.26175. | [abstract only] | Precision-optimal q-space trajectory schemes for DTD parameters. Explicitly not model discrimination. |
| Poot DH, den Dekker AJ, Achten E, Verhoye M, Sijbers J. "Optimal experimental design for diffusion kurtosis imaging." IEEE TMI 2010;29(3). DOI 10.1109/tmi.2009.2037915. PMID 20199917. | [metadata only] | Confirmed as the DKI optimal-design precedent (Poot 2010). Content not read. |
| Ciceri T, De Luca A, Agarwal N, Arrigoni F, Peruzzo D. "A framework for optimizing the acquisition protocol multishell diffusion-weighted imaging for multimodel assessment." NMR Biomed 2024;37(8):e5141. DOI 10.1002/nbm.5141. PMID 38520215. | [snippet only] | Multi-model (DTI, free water, IVIM, DKI, NODDI), 11 subjects, 15 candidate shells 10-3500 s/mm2. Objective: minimise squared error of model-estimated parameters. Optimised scheme 14 min vs 35 min for the joint recommended protocol. Confirmed as a multi-model protocol design, but the objective is estimation error, not discrimination. |
| Farooq H, Chen Y, Rasool G, Georgiou TT, Lenglet C. "Experimental design optimization for brain microstructure imaging via automatic differentiation" (bioRxiv 2024, DOI 10.1101/2024.12.09.627646) and the journal version Commun Biol 2026;9(1):1057. DOI 10.1038/s42003-026-10256-2. PMID 42156573. PMC13447819. | [abstract only] | Verified to exist. CRLB-based protocol design over a differentiable implementation of biophysical models ("diverse white and gray matter"), with gradients by automatic differentiation rather than finite differences. Claims better precision for axon-diameter indices, diffusivities and compartment water-exchange rates. Acquisition parameters and numbers not in the abstract. The objective is parameter precision, not model discrimination. Note: the brief's "Farooq et al. 2026 differentiable framework" is real; it is a CRLB design, not a new criterion. |
| Dai Y, Jia X, Aguilera T, Jiang K, Perez Rodriguez A, Vanhaezebrouck I, Deng J. "Optimizing IMPULSED acquisition protocols for clinical 3T scanners through Bayesian experimental design." MRM 2027 (online). DOI 10.1002/mrm.70579. PMID 42740416. | [abstract only] | Criterion: Expected Information Gain (not CRLB, not T-optimality). Gaussian-process Bayesian optimisation over PGSE, OGSEn1, OGSEn2 pulse types, diffusion times and b-values. Optimised protocol removed OGSEn2, concentrated b at high values (up to 2000 s/mm2 PGSE, 1220 OGSEn1), and optimised diffusion timing jointly. Beats a heuristic baseline in cell-population classification and parameter error across SNR 5-40. Canine tumour in vivo, qualitative. This is the closest verified Bayesian-design precedent in dMRI. |
| Eggl MF, De Santis S. "Simulation-based inference at the theoretical limit for fast, robust microstructural MRI with minimal diffusion data." Commun Med 2026. DOI 10.1038/s43856-026-01614-6. PMID 42062550. | [abstract only] | Neural posterior estimation trained on simulated data (DTI, DKI, biophysical axon density/size models). Claims up to 90% fewer measurements than conventional methods. Robustness across sampling schemes is tested, but the abstract does not describe protocol optimisation. |
| Planchuelo-Gómez Á, Descoteaux M, Larochelle H, Hutter J, Jones DK, Tax CMW. "Optimisation of quantitative brain diffusion-relaxation MRI acquisition protocols with physics-informed machine learning." Med Image Anal 2024;94:103134. DOI 10.1016/j.media.2024.103134. PMID 38471339. | [abstract only] | Compares one data-driven and two physics-informed ML subset selectors against two manual schemes and CRLB optimisation. Five-fold shorter protocols give error distributions with "very small effect sizes" versus the full protocol. Selected subsets sample short and long TI, short TE and high b more densely. No numerical error table in the abstract. |
| Grussu F, Blumberg SB, Battiston M, et al., Alexander DC. "Select and retrieve via direct upsampling network (SARDU-Net)..." bioRxiv 2020. DOI 10.1101/2020.05.26.116491. | [abstract only] | Model-free deep-learning qMRI protocol design. Journal version not identified in this session. |
| Uhl Q, Pavan T, Gerold J, ..., Huang SY, Bilgic B, Jelescu I. "Reduced NEXI protocol for the quantification of human gray matter microstructure on the Connectome 2.0 scanner." Imaging Neurosci 2026;4. DOI 10.1162/imag.a.1380. PMID 42866636. arXiv 2509.09513 (submitted 11 Sep 2025). | [abstract only] | Full NEXI protocol: 15 features. Explainable-AI pipeline (XGBoost + SHAP + recursive feature elimination) trained on synthetic signals selected an 8-feature subset. Scan time 27 to 14 min (about 48% less). Validated in vivo in 7 healthy participants. The XAI selection "converged to the CRLB optimum". "Mid-Range" sampling gave biased tex (too little temporal diversity). "Corner" sampling gave about 5x higher CV for intra-neurite diffusivity. The abstract does not state how many (b, Delta) points are in the full and reduced sets (it says "features"), nor the numerical error values. The full text is needed for these. |
| Zhang J, Lemberskiy G, Moy L, Fieremans E, Novikov DS, Kim SG. "Measurement of cellular-interstitial water exchange time in tumors based on diffusion-time-dependent diffusional kurtosis imaging." NMR Biomed 2021. DOI 10.1002/nbm.4496. PMID 33634508. | [metadata only] | Exchange time from diffusion-time-dependent DKI. Content not read. |
| Fieremans E, Novikov DS, Jensen JH, Helpern JA. "Monte Carlo study of a two-compartment exchange model of diffusion." NMR Biomed 2010. DOI 10.1002/nbm.1577. PMID 20882537. | [metadata only] | Confirmed as the Kärger MC precedent. Content not read. |
| Jensen JH, Coronado-Leija R, Fieremans E. "Monte Carlo assessment of accuracy for mean Kärger model water exchange rate estimates from diffusional kurtosis time dependence." NMR Biomed 2026. DOI 10.1002/nbm.70281. PMID 41937625. | [metadata only] | Relevant to Q1 (accuracy of exchange estimates from diffusion-time dependence). Content not read. |
| Ordinola A, Cai S, Lundberg P, Bai R, Özarslan E. "On the sampling strategies and models for measuring diffusion exchange with a double diffusion encoding sequence." Magn Reson Lett 2023. DOI 10.1016/j.mrl.2023.05.003. | [metadata only] | Sampling strategies for exchange with DDE. Content not read. |
| Ianus A, Alexander DC, Zhang H, Palombo M. "Mapping complex cell morphology in the grey matter with double diffusion encoding MR: a simulation study." NeuroImage 2021. DOI 10.1016/j.neuroimage.2021.118424. | [metadata only] | Simulation design study for GM cell morphology. Relevant to Q2 as a simulation-based design precedent. Content not read. |
| Lasič S, Oredsson S, Partridge SC, Saal LH, Topgaard D, Nilsson M, Bryskhe K. "Apparent exchange rate for breast cancer characterization." NMR Biomed 2016. DOI 10.1002/nbm.3504. | [metadata only] | Apparent exchange rate measured by FEXI-type approach. Content not read. |
| Powell E, Ohene Y, Battiston M, Dickie BR, Parkes LM, Parker GJM. "Blood-brain barrier water exchange measurements using FEXI: impact of modeling paradigm and relaxation time effects." MRM 2023. DOI 10.1002/mrm.29616. | [metadata only] | FEXI modelling choices affect the exchange estimate. Content not read. |
| Ohene Y, et al. "Filter exchange imaging with crusher gradient modelling..." Fluids Barriers CNS 2023. DOI 10.1186/s12987-023-00422-7. | [metadata only] | FEXI modelling. Content not read. |

### 1b. Items named in the brief that were NOT verified

- **Blumberg SB, PROSUB and TADRED (2022-2024):** no record found. Europe PMC "PROSUB OR TADRED diffusion" returned only unrelated results. Status: not verified. Blumberg is a co-author on Grussu's SARDU-Net and on a 2023 harmonisation/validation paper, so the task-driven line is plausible but unconfirmed.
- **Bai R et al. 2020, FEXI feasibility in human brain; Lasič et al. 2011 FEXI:** not found in this session. Only later FEXI papers were retrieved (above).
- **Drobnjak et al. 2010 JMR:** not found.
- **Chaloner K, Verdinelli I. "Bayesian experimental design: a review." Statistical Science 1995;10(3):273-304.** The DOI resolves to the Project Euclid page, but the fetch returned empty content. Metadata is from the DOI slug only. Content not read.
- **Atkinson AC, Fedorov VV. "The design of experiments for discriminating between two rival models." Biometrika 1975;62(1):57-70.** Verified metadata and abstract (Academic OUP page): it covers sequential and non-sequential designs for discriminating two rival regression models, which need not be linear in the parameters. The abstract does not say "T-optimum" explicitly. [abstract only]
- **Dette H et al. 2013 (robust T-optimal) and Box & Hill 1967:** not checked in this session. Treat as unverified from memory.
- **Fieremans 2010 Kärger MC, Lasič 2011, Jiang X / Gore JC protocols:** Fieremans 2010 verified as metadata. Jiang and Gore protocol-design papers were not found. Their 2025-2026 MR cytometry papers (for example DOI 10.1016/j.mri.2025.110428, MATI toolbox) are not protocol-optimisation studies.
- **Poot 2010:** verified as metadata (above).
- **Uhl 2026 "number of points":** the abstract says "features", not (b, Delta) points. Not verified.

## 2. Answers to the four questions

### Q1. Choosing diffusion times for exchange estimation: is there a rule of thumb?

**What the verified literature says:**

1. **Temporal diversity is necessary, and evenly spaced "mid-range" sampling is not enough.** Uhl et al. 2026 [abstract only] found that Mid-Range sampling gave biased exchange-time estimates "due to insufficient temporal diversity", while a CRLB-optimal or XAI-selected subset recovered the full-protocol performance. This is the clearest verified statement.
2. **Diffusion timing should be optimised jointly with b, not fixed.** Dai et al. 2027 [abstract only] optimised diffusion times and b together with EIG, and the optimum concentrated b at high values with timing adjusted at the same time.
3. **Exchange-time information comes from the diffusion-time dependence.** Zhang et al. 2021 and Jensen et al. 2026 [metadata only] both estimate exchange from diffusional-kurtosis time dependence. The titles confirm that the measurement depends on having several diffusion times, but I could not read the numerical recommendations.
4. **Planchuelo-Gómez et al. 2024 [abstract only]** found that optimal subsets sample the extremes of the varied parameter densely (short and long TI, low TE, high b). This is an analogue of "sample both ends of the range", not an exchange-specific result.
5. **No verified source gives "sample around t_ex", "log-spaced times" or a specific number of distinct times for exchange.** I did not find one in the abstracts. Treat any such rule as unverified.

**My inference (not from a source):**
- For a two-compartment exchange with efflux rate k, the exchange time is roughly tau_ex = 1/k. The repository's own GM values (k_io about 35-63 s^-1 from the audit) give tau_ex about 16-29 ms. The MADI II value (about 6.6 s^-1) gives tau_ex about 150 ms, which is longer than the 80 ms maximum Delta in the library.
- So the two Delta values used in the CDMD work (19 and 49 ms) straddle the exchange time implied by the audit's fitted values. The MADI II values would imply the Delta range is too short to see exchange at all. This discrepancy is worth raising, because it bears on whether the "exchange" in the two-Delta gain is real. It may also explain why the audit found that the gain lies along the size/count split rather than packing fraction.
- A defensible design rule (inference, to be checked against Uhl's full text and the Jensen 2026 paper) is: put Delta values on both sides of tau_ex, at least 3 distinct values if the time-dependence shape is to be tested, and avoid Delta values that are all in one regime.

### Q2. Has anyone optimised a protocol for a Monte-Carlo-simulation-library model (not an analytical model)?

**No verified precedent that does this directly.** The closest precedents:

- **Eggl & De Santis 2026 [abstract only]:** simulation-based inference (neural posterior estimation) trained on simulated signals, with robustness across sampling schemes. This is an estimator trained on simulations, not a protocol optimisation. The abstract does not say whether the simulator is Monte Carlo. Partial precedent for "simulator-as-likelihood" with protocol choice as a secondary variable.
- **Uhl et al. 2026 [abstract only]:** a data-driven subset selection (RFE on synthetic signals) that converged to the CRLB optimum. The abstract does not say whether the synthetic signals were from an analytical NEXI model or a Monte Carlo one. Method is transferable to a library: the selection needs only forward signals, not derivatives. This is the most useful method precedent for Q2.
- **Planchuelo-Gómez et al. 2024 [abstract only]:** data-driven subset selection on simulated diffusion-relaxation signals, compared with CRLB. Not MC-library, but method is transferable.
- **Ianus et al. 2021 [metadata only]:** simulation study of DDE for GM cell morphology. Uses MC simulation to design a sequence, but is not an optimisation of a model library.
- **Oliveira et al. 2026 [metadata only]** (NEXI validated against MC simulations in numerical substrates, Imaging Neurosci): MC is used for validation, not protocol design.

**Inference:** The obvious gap is that a Monte-Carlo library provides only a discrete, non-differentiable forward model. Gradient-based CRLB (Farooq 2026) cannot be used directly. What is possible is (a) EIG or T-optimality estimated by sampling the library, as Dai 2027 does for IMPULSED with an analytical model, or (b) subset selection by RFE/greedy on library signals, as Uhl did. I found no paper doing either on an MC library.

### Q3. Has anyone designed a dMRI protocol explicitly to discriminate between rival microstructure models (T-optimality or equivalent)?

**No verified dMRI precedent for T-optimality specifically.**

- Atkinson & Fedorov 1975 [abstract only] is the verified statistical origin of T-optimal discrimination for two rival regression models. I did not confirm that the paper uses the term "T-optimum" in the abstract.
- **Dai et al. 2027 [abstract only]** is the closest dMRI design precedent. It optimises expected information gain and reports "classification of cell populations" as a performance measure. Classification between cell populations is a discrimination task, but the objective is information gain over parameter priors, not discrimination between two named models. The abstract does not say that the models were compared as hypotheses.
- **Ciceri et al. 2024 [snippet only]** designs a protocol for five models but minimises parameter estimation error for each model. Not discrimination.
- **Farooq et al. 2026 [abstract only]** is CRLB-based precision design. Not discrimination.
- **Coelho et al. 2022 [abstract only]** and **Lampinen et al. 2020 [abstract only]** are estimation designs for the standard model and a two-compartment WM model.

**Inference:** A T-optimal or Bayesian-model-selection design for dMRI does not appear in the verified literature. Model-selection experiments (for example, a non-exchanging stick compartment versus exchange) are common as post-hoc comparisons, but I did not find one designed in advance from a discrimination criterion. Treat "no precedent" as moderate confidence, because the search was limited (see Method).

### Q4. What remains genuinely novel for a protocol-design contribution, given CRLB (b, Delta) allocation already exists for GM exchange?

Verified: CRLB-based allocation for exchange models exists (Uhl 2026 [abstract only], which says the XAI selection converged to the CRLB optimum; Lampinen 2020 for WM; Farooq 2026 for biophysical models including exchange rates). So "CRLB design of a GM exchange protocol" is not novel by itself.

Candidate gaps, with my confidence that each is genuinely unfilled in the verified literature:

1. **Model-discrimination design between rival GM models** (exchanging library versus a non-exchanging stick-plus-library, or versus a constrained library). The audit found the library rejected at thermal noise, and that a stick compartment helps in deep GM. A design criterion that asks which protocol best separates these models is not in the verified literature. Confidence of novelty: about 70%.
2. **Design for model misspecification.** CRLB-optimal designs are local and assume the model is right. The audit found misfit (chi2 18-37 on 9 shells) absorbed into a fixed sigma. A design that is robust to misspecification (minimax, or Bayesian expected loss over model error) is not in the verified papers I read. Confidence: about 60%.
3. **Design over a Monte-Carlo-simulated library** (EIG or T-optimality estimated by sampling the library, or subset selection by RFE on library signals). Not found (Q2). Confidence: about 60%. Risk: Uhl's RFE approach is a close methodological neighbour, so the novelty is the forward model and the criterion, not the selection algorithm.
4. **Joint design over Delta and the size/count (rho/V) split, using the audit's identifiability result.** The audit showed the Delta gain lies on ln(rho/V). A design criterion targeted at that direction (for example, a Delta choice that maximises information on that combination specifically) is not in the verified literature. Confidence: about 45%. It is a restricted form of CRLB design, so reviewers may view it as incremental.
5. **Exchange-regime check on the design.** Whether the chosen Delta values sit on both sides of the exchange time implied by the fitted k_io (see Q1 inference). This is a useful design constraint, but it is more a sanity check than a contribution. Confidence: about 35%.
6. **Fragility of locally optimal designs as a demonstration.** The problem is well known in statistics (Atkinson and Fedorov 1975; Chaloner and Verdinelli 1995). Demonstrating it for dMRI exchange is not novel by itself. Confidence: about 20%.

## 3. Things the repository work should be careful about

- The MRM 2027 Dai et al. paper and the Commun Biol 2026 Farooq paper both post-date the ISMRM abstract's submission window. If the abstract's framing says the two-Delta design is "unexplored", check it against Dai 2027 and Uhl 2026 before submission. Uhl 2026 already covers "which Delta/b points to keep" for GM NEXI on the Connectom 2.0 scanner.
- The Uhl et al. paper (NEXI, Connectome 2.0) and the audit's k_io values (35-63 s^-1) are for different models. Do not compare them directly without matching definitions of the exchange rate.

## 4. Unresolved items for follow-up (if wanted)

- Full text of Uhl et al. 2026 (arXiv 2509.09513): number of (b, Delta) points, error values, and the exchange-time results.
- Full text of Farooq et al. 2026 (PMC13447819): the models, parameter ranges, acquisition setups, and whether any discrimination objective is used.
- Blumberg PROSUB / TADRED: retry the search in a new session; if it does not turn up, treat as not located.
- Chaloner & Verdinelli 1995 and Dette et al. 2013: retrieve through a library or a fresh search.
- Jensen et al. 2026 and Zhang et al. 2021: check for the diffusion-time sampling they recommend for exchange.
