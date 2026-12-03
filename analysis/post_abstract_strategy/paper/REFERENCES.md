# References for the post-abstract paper draft

Compiled 13 Nov 2026 from the repository (`docs/post_abstract_strategy_2026-11-12.md` sections 6 and 12.4, `sources/abstract_downloads_modified_10-28.txt`, `agent_reports/L1`–`L12`, `D1`, `L10`, `data/subjects/connectome2_ds007739/dataset_description.json`, `data/subjects/connectome2_ds006181/dataset_description.json`). Nothing here is a claim that a reference supports a result beyond what the memo or the agent report recorded.

## How to read this list

- **Columns.** Each entry gives the full citation (authors as in the source; "et al." where the repository gives only the first author), the DOI, the **Reading level**, **Where used** (the claim or section it supports) and **Caution**.
- **Reading-level codes** (as the memo tags them): **L1** primary source fetched and checked by the lead; **L2** read by a subagent at full-text or HTML level; **L3** abstract or snippet level only, or quoted from an earlier project document; **U** unverified, do not rely on it. Where the memo gives no tag the entry says so, and the code "not read for this project (cited from abstract reference list)" is used for references that come only from the submitted abstract.
- **NOT READ IN FULL** is marked in bold for every reference at L3 or U, and for Dong 2025, Lee 2025 and Olesen 2022, as instructed.
- **DOI verification.** Entries marked "(Crossref)" were checked by a Crossref bibliographic query on 13 Nov 2026. All other DOIs come from the submitted abstract's reference list or from the agent reports, and have not been re-checked on the publisher site. Where a DOI or detail could not be confirmed it is written as "[DETAIL NOT VERIFIED]".
- Web lookups used: 11 Crossref queries (see the final section).

---

## 1. Datasets, scanner and standard tools

**R1. Tian Q, Fan Q, Witzel T, et al.** Comprehensive diffusion MRI dataset for in vivo human brain microstructure mapping using 300 mT/m gradients. *Sci Data* 2022;9(1):7.
- DOI: 10.1038/s41597-021-01092-6
- Reading level: not read for this project (cited from abstract reference list)
- Where used: source of the CDMD data (3 T Connectom, δ 8 ms, Δ 19/49 ms, TE 77 ms, 14 subjects, 7 rescanned).
- Caution: the agent report L10 notes that the paper does not say raw complex data are released; the data are CC BY 4.0. Cite the dataset as the paper requires.

**R2. Ramos-Llordén G, Lee H-H, Davids M, et al.** Ultra-high gradient connectomics and microstructure MRI scanner for imaging of human brain circuits across scales. *Nat Biomed Eng* 2026;10:309–324 (online 2025).
- DOI: 10.1038/s41551-025-01457-x
- Reading level: L2 (memo §12.4)
- Where used: Connectome 2.0 scanner; the reported apparent axon diameter and soma radius move between the Connectome 2.0 and 1.0 protocols (2.45 vs 4.04 µm; 8.52 vs 9.26 µm), used in the Discussion on window-dependent apparent size.
- Caution: the memo says "check which protocols before citing". The title differs between the two dataset descriptions (see R4); this is the title given in the ds007739 `HowToAcknowledge` field, which is the preferred form. The author list is abbreviated ("et al.") in the repository.

**R3. Bhatt A, Chan K-S, Martin O, Lee H, Lee H-H, Huang SY.** Connectome 2.0 Diffusion MRI Training Datasets (in vivo). OpenNeuro dataset ds007739, v1.0.0. doi:10.18112/openneuro.ds007739.v1.0.0
- DOI: 10.18112/openneuro.ds007739.v1.0.0
- Reading level: level not recorded (memo §6.8 gives L3 for the dataset, licence "unverified"; `dataset_description.json` read directly)
- Where used: short-window comparison (Δ 13/30 ms), sub-02 and sub-03 (raw images); the window-tracking and between-dataset results.
- Caution: `dataset_description.json` gives licence CC0, which resolves the licence question in memo §6.8. `HowToAcknowledge` asks users to cite the dataset DOI and R2. The data are raw (no eddy, distortion or motion correction beyond rigid b = 0 registration; memo §12.7).

**R4. Ramos-Llordén G, Lee H-H, Ma Y, Lee H, Huang SY.** Connectome 2.0 Diffusion MRI (in vivo). OpenNeuro dataset ds006181, v1.0.0. doi:10.18112/openneuro.ds006181.v1.0.0
- DOI: 10.18112/openneuro.ds006181.v1.0.0
- Reading level: level not recorded (memo §12.9 and agent reports P1, P2, P3, P5 used the data; the dataset description was read directly)
- Where used: sub-01, shipped raw and preprocessed; the raw-versus-preprocessed control (memo §12.9).
- Caution: `HowToAcknowledge` gives a different title for R2 ("Connectome 2.0: Next-Generation Connectomics and Microstructure MRI Scanner ... in press, 2025"). Use R2 with its published title and confirm the form the journal requires. Preprocessing pipeline is the group's (memo §12.9): Gibbs removal, topup, eddy and gradient-nonlinearity unwarping; which optional steps were applied to the shipped file is not stated.

**R5. McNabb et al.** WAND dataset. *Sci Data* 2025;12:220. (GIN repository CUBRIC/WAND; CC BY 4.0.)
- DOI: 10.1038/s41597-024-04154-7
- Reading level: L2 (memo §6.8, parameters from the paper; agent report L10 read the PDF text layer)
- Where used: four diffusion times (Δ 18/30/42/55 ms), intended for the window-tracking test and the held-out-Δ race.
- Caution: full author list is not in the repository [DETAIL NOT VERIFIED beyond "McNabb et al."]. The README names the first Δ "17p3" and this must be resolved before use (memo §6.8). Whether complex or real-valued data exist is unknown. Memo §12.6 says WAND is not a decisive test until denoised and corrected; it is not usable for fits at present.

**R6. Eichner C, Cauley SF, Cohen-Adad J, et al.** Real diffusion-weighted MRI enabling true signal averaging and increased diffusion contrast. *NeuroImage* 2015;122:373–384.
- DOI: 10.1016/j.neuroimage.2015.07.074
- Reading level: not read for this project (cited from abstract reference list)
- Where used: real-valued (phase-corrected) diffusion data in the CDMD Methods.
- Caution: DOI taken from the submitted abstract; not re-checked on Crossref.

**R7. Fischl B.** FreeSurfer. *NeuroImage* 2012;62(2):774–781.
- DOI: 10.1016/j.neuroimage.2012.01.021
- Reading level: not read for this project (cited from abstract reference list)
- Where used: region masks (cortex, caudate, putamen, hippocampus, cerebellar cortex) in the Methods.
- Caution: DOI taken from the submitted abstract; not re-checked. FreeSurfer version is not recorded in the repository.

**R8. [NEEDS A REFERENCE: Rician bias / second-moment correction]**
- Reading level: level not recorded
- Where used: the noise-floor correction sqrt(⟨M²⟩ − 2σ²) used in the one-subject reanalysis (memo §12.1, agent brief BRIEF3), and the Rician-mean model that Chan 2025 and Mezzano 2026 use.
- Caution: no reference for the second-moment or Rician-mean correction is recorded in the memo or the agent reports. A standard citation must be found and verified before the Methods can cite it.

---

## 2. Grey-matter exchange models and the diffusion-time window

**R9. Kärger J.** NMR self-diffusion studies in heterogeneous systems. *Adv Colloid Interface Sci* 1985;23:129–148.
- DOI: 10.1016/0001-8686(85)80018-X
- Reading level: not read for this project (cited from abstract reference list)
- Where used: origin of the exchange model (Introduction, analytical exchange models).
- Caution: DOI taken from the submitted abstract; not re-checked.

**R10. Lasič S, Nilsson M, Lätt J, Ståhlberg F, Topgaard D.** Apparent exchange rate mapping with diffusion MRI. *Magn Reson Med* 2011;66(2):356–365.
- DOI: 10.1002/mrm.22782
- Reading level: not read for this project (cited from abstract reference list); agent report L2 saw a search snippet only
- Where used: apparent exchange rate (AXR) as an analytical exchange measure (Introduction).
- Caution: full text not retrieved by any agent.

**R11. Jelescu IO, de Skowronski A, Geffroy F, Palombo M, Novikov DS.** Neurite Exchange Imaging (NEXI): a minimal model of diffusion in gray matter with inter-compartment water exchange. *NeuroImage* 2022;256:119277.
- DOI: 10.1016/j.neuroimage.2022.119277
- Reading level: L3. **NOT READ IN FULL.**
- Where used: NEXI; the statement that exchange cannot be estimated from a single diffusion time (Introduction; Discussion on identifiability).
- Caution: the agent report L1 records an HTML read, but the memo tags L3 and this list follows the memo. The rat cortical t_ex (15–60 ms) is from the abstract. Do not quote the numbers until the full text is read.

**R12. Olesen JL, Østergaard L, Shemesh N, Jespersen SN.** Diffusion time dependence, power-law scaling, and exchange in gray matter. *NeuroImage* 2022;251:118976.
- DOI: 10.1016/j.neuroimage.2022.118976
- Reading level: L3. **NOT READ IN FULL.**
- Where used: SMEX; the stated minimum of a second diffusion time for SMEX (Introduction; Discussion).
- Caution: the memo says "not read in full". Ex vivo rat, t_ex ≈ 4 ms; do not transfer this value to human grey matter without the full text.

**R13. Uhl Q, Pavan T, Molendowska M, Jones DK, Palombo M, Jelescu IO.** Quantifying human gray matter microstructure using neurite exchange imaging (NEXI) and 300 mT/m gradients. *Imaging Neuroscience* 2024;2:1–19 (article imag_a_00104).
- DOI: 10.1162/imag_a_00104
- Reading level: L3. **NOT READ IN FULL.**
- Where used: human cortex NEXI with the Rician-mean model (t_ex ≈ 42 ms; 104 ms without); a comparator in the Discussion on window-dependent exchange times.
- Caution: the agent report L1 could not read the journal PDF (HTTP 403) and records the cortical t_ex values as NOT verified. Do not quote 42 or 104 ms until the paper is read.

**R14. Chan K-S, Ma Y, Lee H, Marques JP, Olesen JL, Coelho S, Novikov DS, Jespersen SN, Huang SY, Lee H-H.** In vivo human neurite exchange time imaging at 500 mT/m diffusion gradients. *Imaging Neuroscience* 2025;3:imag_a_00544.
- DOI: 10.1162/imag_a_00544
- Reading level: L1 (primary source fetched and checked by the lead)
- Where used: the same-subject two-protocol comparison (Connectome 2.0 δ 6 ms, Δ 13/21/30 ms vs a Connectome 1.0-compatible protocol, Δ 21/30/40 ms). Nearest prior art for the window-tracking test (memo §6.1, §7.2). Basis for the request for same-subject data (memo §12.6, rank 1).
- Caution: the NEXI t_ex ratio is about 2.67 (ordinary NEXI on denoised magnitude data) and about 1.54 (Rician-mean model). The authors attribute the difference mainly to a residual noise floor but also name water exchange across a broad range of times and unmodelled geometry. The window geometric-mean ratio is about 1.47. Check which ratio is cited.

**R15. Mezzano S, Uhl Q, Pavan T, et al.** Comparative systematic analysis of gray matter biophysical models on a public dataset. *Magnetic Resonance in Medicine* 2026;96(5):2278–2291.
- DOI: 10.1002/mrm.70507
- Reading level: L3. **NOT READ IN FULL.**
- Where used: four analytical models on the CDMD real-valued subset; NEXI ranked best by AICc; two diffusion times as feasibility proof of concept (Introduction; Discussion).
- Caution: the agent report L1 could not confirm the MRM publication (it found the bioRxiv preprint 10.1101/2025.06.19.660512 and a news-aggregator claim of MRM July 2026). The DOI matches the submitted abstract's reference 12. The t_ex values (68.8 ms real-valued vs 29.3 ms Rician-corrected) come from a subagent's reading of the preprint. Confirm the publication details before citing.

**R16. Dong T, Lee H-H, Zang H, Lee H, Tian Q, Wan L, Fan Q, Huang SY.** In vivo cortical microstructure mapping using high-gradient diffusion MRI accounting for intercompartmental water exchange effects. *NeuroImage* 2025;314:121258.
- DOI: 10.1016/j.neuroimage.2025.121258
- Reading level: conflicting. Memo §6.1 tags U ("not read by anyone in this project"); memo §12.4 records a full HTML read by a subagent (L2). **NOT READ IN FULL** (as instructed for this list).
- Where used: SANDIX with voxelwise fitting on the CDMD data, 13 adults, Δ 19/49 ms; cortical t_ex ≈ 25 ms (§12.4); the authors say the protocol lacks sensitivity to estimate soma radius and exchange jointly.
- Caution: resolve the read status before citing any number. The agent report L1 could not access ScienceDirect or ORCA (HTTP 403) and did not confirm volume 314 from a snippet. The "MCMC" wording in the agent brief was not confirmed.

**R17. Lee H-H, Novikov DS, Fieremans E, Huang SY.** Revealing membrane integrity and cell size from diffusion kurtosis time dependence. *Magnetic Resonance in Medicine* 2025;93(3):1329–1347.
- DOI: 10.1002/mrm.30335
- Reading level: L2 (HTML-level subagent read only, memo §12.4). Memo §6.1 tags the abstract L1. **NOT READ IN FULL** (as instructed).
- Where used: kurtosis peak time t_peak = √((6/5)·t_c·t_r), with t_c = R²/D₀ and t_r the intracellular residence time; the rule for placing diffusion times (kurtosis peaks at about 14–18 ms; memo §3.2).
- Caution: the prefactor differs between project notes (√(1.2·t_c·t_r) in the 2 Nov memo; √(3f·t_ex·t_c) in a subagent's reading of an ISMRM abstract). Memo §12.4 adopts √((6/5)·t_c·t_r). Check against the PDF before quoting the constant. Validated for densely packed spheres only.

**R18. Şimşek K, Chakwizira A, Nilsson M, Palombo M.** The role of dendritic spines in water exchange measurements with diffusion MRI: time-dependent single diffusion encoding MRI. arXiv:2506.18229 (2025). Journal version as given in the memo: *NMR Biomedicine* 2026 [DETAIL NOT VERIFIED].
- DOI: 10.1002/nbm.70382 [U: from memo §6.1 only; the agent report L1 found only the arXiv record]
- Reading level: U (memo). Abstract only (agent report L1). **NOT READ IN FULL.**
- Where used: impermeable dendritic spines can mimic permeative exchange and bias NEXI/SMEX by up to about 80% (Discussion: geometry masquerading as exchange).
- Caution: the 80% figure is from the abstract only. The journal and DOI are unverified; cite the arXiv record until the journal version is checked.

**R19. Jallais M, Uhl Q, Pavan T, Molendowska M, Jones DK, Jelescu IO, Palombo M.** Bayesian insights into exchange and restriction in gray matter diffusion MRI. arXiv:2508.19478 (v3, June 2026).
- DOI: none assigned (arXiv 2508.19478)
- Reading level: L3 (memo §6.1). **NOT READ IN FULL.** (The agent report L1 records an HTML read of arXiv v2 that the memo does not tag.)
- Where used: the closest Bayesian-uncertainty neighbour; posterior uncertainty for t_ex in NEXI and SANDIX; t_ex and r_s "often associated with high uncertainty and estimation bias" (Introduction and Discussion).
- Caution: the Imaging Neuroscience version (IMAG.a.1317 per a search snippet) is unverified. Cite the arXiv version until the journal record is checked. The method uses µGUIDE deep-learning inference, not profile likelihood.

**R20. Lee HH, Papaioannou A, Novikov DS, Fieremans E.** In vivo observation and biophysical interpretation of time-dependent diffusion in human cortical gray matter. *NeuroImage* 2020;222:117054.
- DOI: 10.1016/j.neuroimage.2020.117054 (Crossref)
- Reading level: L2/L3 (memo §6.1 and §12.4 combined tag). **NOT READ IN FULL.**
- Where used: human cortex, t = 21–100 ms, b ≤ 1500 s/mm²; kurtosis power law with exponent about 0.56, read as structural disorder rather than exchange (Introduction on time dependence; Discussion on window effects).
- Caution: the memo says the sections of the paper disagree on the predicted exponent and the time range came from the abstract. Verify the exponent and range against the paper before citing.

**R21. Does MD, Parsons EC, Gore JC.** Oscillating gradient measurements of water diffusion in normal and globally ischemic rat brain. *Magnetic Resonance in Medicine* 2003;49(2):206–215.
- DOI: 10.1002/mrm.10385 (Crossref)
- Reading level: abstract only; the memo (§12.4) says the full text is needed; no tag recorded. **NOT READ IN FULL.**
- Where used: ADC rises as the diffusion time shortens from 9.75 ms to 375 µs (up to 24% in vivo, 50% post mortem); cited in the Discussion on time dependence.
- Caution: the direction of the ADC change is opposite to the usual picture and must be checked against the full text before use.

## 3. MADI papers and biological interpretation of k_io

**R22. Springer CS Jr, Baker EM, Li X, et al.** Metabolic activity diffusion imaging (MADI): I. Metabolic, cytometric modeling and simulations. *NMR in Biomedicine* 2023;36(1):e4781.
- DOI: 10.1002/nbm.4781
- Reading level: L3 (via project documents). **NOT READ IN FULL.**
- Where used: the MADI model; single diffusion time in published MADI applications (Introduction; Discussion; claim C6).
- Caution: DOI from the submitted abstract; PMID 35654608 recorded by agent report L3 from the PubMed index. The cortical point of MADI II (k_io 6.6 s⁻¹, ρ 0.11×10⁶/µL, V 6 pL) is rejected by the nine-shell data (memo §4.2); the gap is unresolved and needs the authors' decay curves.

**R23. Springer CS Jr, Baker EM, Li X, et al.** Metabolic activity diffusion imaging (MADI): II. Noninvasive, high-resolution human brain mapping of sodium pump flux and cell metrics. *NMR in Biomedicine* 2023;36(1):e4782.
- DOI: 10.1002/nbm.4782
- Reading level: L3 (via project documents). **NOT READ IN FULL.**
- Where used: human brain MADI application; the single-Δ protocol whose cortical values the Results compare with (Discussion; Springer gap).
- Caution: PMID 35654761 (agent report L3). His own precision test returned k_io 11 (3–15) for an input of 6.6. Do not describe his protocol as reproducing his own cortical point without his data.

**R24. Schlegel JW, Holland SM, Kelly FD, et al.** Non-invasive, high-resolution (1H2O) metabolic activity diffusion imaging [MADI] of rat glioma. *NMR in Biomedicine* 2026;39(3):e70232.
- DOI: 10.1002/nbm.70232 (also PMC12859530)
- Reading level: L2
- Where used: the only MADI application found outside the originating group (rat glioma, 11.75 T; contralateral k_io 34.9 ± 5.9 s⁻¹; histology validates ρ only).
- Caution: the contralateral medians give ρ·V ≈ 2.1, above the physical limit of 1; the memo reads this as medians of separate maps (its inference). No independent replication found. Use as a MADI example, not as validation.

**R25. Bai R, Springer CS Jr, Plenz D, Basser PJ.** Fast, Na⁺/K⁺ pump driven, steady-state transcytolemmal water exchange in neuronal tissue: a study of rat brain cortical cultures. *Magnetic Resonance in Medicine* 2018;79(6):3207–3217.
- DOI: 10.1002/mrm.26980 (from agent report L3; not checked on Crossref)
- Reading level: L2/L3 (memo combined tag). Agent report L3 read the abstract and snippet only. **NOT READ IN FULL.**
- Where used: relaxometric k_io in cortical cultures; the active pathway "may account for half" of basal flux (Discussion of active versus passive exchange).
- Caution: the memo's citation gives the volume and start page only. Confirm the DOI.

**R26. Bai R, Springer CS Jr, Plenz D, Basser PJ.** Brain active transmembrane water cycling measured by MR is associated with neuronal activity. *Magnetic Resonance in Medicine* 2019;81(2):1280–1295.
- DOI: 10.1002/mrm.27473 (from agent report L3; not checked on Crossref)
- Reading level: L2/L3 (memo combined tag; agent report L3 records an HTML full-text read)
- Where used: k_io falls with TTX and with AP5+DNQX (k_io −63% and −71%); organotypic cortex at 35 °C (Discussion).
- Caution: confirm the DOI before citing.

**R27. Williamson NH, Ravin R, Cai TX, Falgairolle M, O'Donovan MJ, Basser PJ.** Water exchange rates measure active transport and homeostasis in neural tissue. *PNAS Nexus* 2023;2(3):pgad056.
- DOI: 10.1093/pnasnexus/pgad056 (Crossref)
- Reading level: L2
- Where used: the active-transport reading of exchange in ex vivo neonatal mouse spinal cord (140 ± 16 s⁻¹, falling about 71% with ouabain); the active-camp side of the k_io debate (Discussion).
- Caution: ex vivo spinal cord at 25 °C, not brain in vivo. The same group later reads the ouabain effect as mediated by tonicity (R28). Present both.

**R28. Williamson NH, Ravin R, Cai TX, Rey JA, Basser PJ.** Hydrophysiology NMR reveals mechanisms of steady-state water exchange in neural tissue. bioRxiv 2024, doi:10.1101/2024.12.12.628254.
- DOI: 10.1101/2024.12.12.628254
- Reading level: L1 for preprint status (memo §6.3). Content: partial HTML (agent report L3). **NOT READ IN FULL.**
- Where used: the passive, tonicity-based reading (ouabain lowers k by reducing tonicity; sucrose restores it; "active water cycling is not a major component").
- Caution: still a preprint as of 12 Nov 2026 (memo). Cite as a preprint.

**R29. Williamson NH et al.** Three-site exchange model (companion preprint). bioRxiv, doi:10.1101/2025.05.27.655493. [DETAIL NOT VERIFIED: full title and author list]
- DOI: 10.1101/2025.05.27.655493 (from memo §12.4; title and author list not recorded in the repository)
- Reading level: L2 per memo §12.4 (theory; read from v1). Conflicting: agent report L3 records this preprint as "not retrieved".
- Where used: three-site model with a fast transmembrane rate of about 300 s⁻¹ and a slow geometric rate of about 30 s⁻¹; apparent rate 140 → 40 s⁻¹ under simulated pump inhibition (Discussion on the meaning of k_io).
- Caution: confirm the DOI and title before citing (memo §12.4 says so). The memo's citation has no author list.

## 4. Simulation-library and multi-diffusion-time estimators

**R30. Nedjati-Gilani GL, Schneider T, Hall MG, Cawley N, Hill I, Ciccarelli O, Drobnjak I, Wheeler-Kingshott CAM, Alexander DC.** Machine learning based compartment models with permeability for white matter microstructure imaging. *NeuroImage* 2017;150:119–135.
- DOI: 10.1016/j.neuroimage.2017.02.013 (Crossref)
- Reading level: L3. **NOT READ IN FULL.**
- Where used: the simulation-trained permeability estimator with several diffusion times (multi-Δ STEAM); claim C6 and the Introduction's novelty statement.
- Caution: the protocol details (Δ values, substrate, inference) are not verified (agent report L7). The paper's novelty claim must be restricted to published MADI-type library implementations.

**R31. Hill I, Palombo M, Santin M, et al.** Machine learning based white matter models with permeability: an experimental study in cuprizone treated in-vivo mouse model of axonal demyelination. *NeuroImage* 2021;224:117425 (arXiv:1907.02324).
- DOI: 10.1016/j.neuroimage.2020.117425 (Crossref)
- Reading level: L1 (abstract); L2 (full text, subagent). Not marked NOT READ IN FULL under the L2 reading.
- Where used: random forest trained on Monte Carlo signals of permeable cylinders; "a combination of short and long diffusion times" needed for sensitivity to the exchange time (claim C6; Discussion).
- Caution: the memo cites "et al."; the full author list is not in the repository [DETAIL NOT VERIFIED]. The Crossref title includes a subtitle the memo omits. Hill 2021 argues for multi-Δ on sensitivity grounds, not on posterior identifiability.

**R32. Rensonnet G, Scherrer B, Girard G, Jankovski A, Warfield SK, Macq B, Thiran JP, Taquet M.** Towards microstructure fingerprinting: estimation of tissue properties from a dictionary of Monte Carlo diffusion MRI simulations. *NeuroImage* 2019;184:964–980.
- DOI: 10.1016/j.neuroimage.2018.09.076 (Crossref)
- Reading level: L3. **NOT READ IN FULL.**
- Where used: Monte Carlo dictionary matching for microstructure (Introduction, simulation-library prior art).
- Caution: impermeable membranes and a single diffusion time per dataset (agent report L7); it cannot test permeability. Cite only for the dictionary approach.

## 5. Identifiability, uncertainty and misspecified simulators

**R33. Jallais M, Palombo M.** Introducing µGUIDE for quantitative imaging via generalized uncertainty-driven inference using deep learning. *eLife* 2024;13:RP101069.
- DOI: 10.7554/eLife.101069 (the submitted abstract gives 10.7554/eLife.101069.3; Crossref returned only the eLife reviewer-record DOIs. Suffix [DETAIL NOT VERIFIED])
- Reading level: L3 (memo §6.4). **NOT READ IN FULL.**
- Where used: prior-relative "ambiguity" of posteriors; the nearest published uncertainty approach for microstructure models (Section 6.4).
- Caution: the arXiv abstract says nothing about model mismatch or validation. Fix the DOI suffix before citing.

**R34. Raue A, Kreutz C, Maiwald T, Bachmann J, Schilling M, Klingmüller U, Timmer J.** Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood. *Bioinformatics* 2009;25(15):1923–1929.
- DOI: 10.1093/bioinformatics/btp358 (from agent report L4 search snippet; not checked on Crossref)
- Reading level: L3 (memo §6.4 bullet). **NOT READ IN FULL.**
- Where used: reference method for profile likelihood; the paper's prior-free identified sets are compared with it (Methods, identifiability).
- Caution: no MRI application found. The paper's sets are not themselves profile likelihood; say so.

**R35. Jelescu IO, Veraart J, Fieremans E, Novikov DS.** Degeneracy in model parameter estimation for multi-compartmental diffusion in neuronal tissue. *NMR in Biomedicine* 2016;29(1):33–47.
- DOI: 10.1002/nbm.3450 (from agent report L4)
- Reading level: L3 (memo §6.4 bullet). **NOT READ IN FULL.** (Agent report L4 read part of the PMC text by summary.)
- Where used: two-branch degeneracy of multi-compartment fits; noise moves the estimate along a degenerate valley (Discussion of repeatability).
- Caution: the memo cites this as "NMR Biomed 2016;29:33". The page range is 33–47 per the agent report.

**R36. Rafipoor H, Zheng H, Griffanti L, Jbabdi S, Cottaar M.** Identifying microstructural changes in diffusion MRI; how to circumvent parameter degeneracy (BENCH). *NeuroImage* 2022;260:119452.
- DOI: 10.1016/j.neuroimage.2022.119452 (from agent report L4 snippet)
- Reading level: L3 (memo §6.4). **NOT READ IN FULL.**
- Where used: "repeatable is not identifiable" (claim D; Discussion); the nearest published statement that inference depends on injected prior assumptions.
- Caution: simulation details not read. Article number 119452 is recorded by the agent; the memo gives the journal and year only.

**R37. Kennedy MC, O'Hagan A.** Bayesian calibration of computer models. *Journal of the Royal Statistical Society Series B* 2001;63(3):425–464.
- DOI: 10.1111/1467-9868.00294 (from agent report L4 search snippet)
- Reading level: L3 (memo §6.4). **NOT READ IN FULL.**
- Where used: learned discrepancy term for a simulator rejected at the noise level (Discussion; Methods on the error model).
- Caution: DOI from snippet only.

**R38. Brynjarsdóttir J, O'Hagan A.** Learning about physical parameters: the importance of model discrepancy. *Inverse Problems* 2014;30(11):114007.
- DOI: 10.1088/0266-5611/30/11/114007 (Crossref)
- Reading level: L3 (abstract only, memo §6.4). **NOT READ IN FULL.**
- Where used: a discrepancy term is confounded with the calibration parameters unless the discrepancy prior is informative (Discussion; the reason the paper uses measured discrepancy rather than a fitted term).
- Caution: abstract level only.

**R39. Miller JW, Dunson DB.** Robust Bayesian inference via coarsening. *Journal of the American Statistical Association* 2019;114(527):1113–1125. arXiv:1506.06101.
- DOI: 10.1080/01621459.2018.1469995 (from agent report L4 snippet)
- Reading level: L3 (memo §6.4). **NOT READ IN FULL.**
- Where used: coarsened or tempered posterior as an option for a misspecified simulator (Discussion, options considered and rejected).
- Caution: the tolerance is a tuning choice; the paper's measured error model is the alternative.

**R40. Cannon P, Ward D, Schmon SM.** Investigating the impact of model misspecification in neural simulation-based inference. arXiv:2209.01845 (2022).
- DOI: none (arXiv 2209.01845)
- Reading level: L3 (memo §6.4). **NOT READ IN FULL.**
- Where used: no tested robust simulation-based method works in all cases (Discussion).
- Caution: arXiv only; journal status not checked.

## 6. Exchange versus restriction; protocol design

**R41. Chakwizira A, Westin C-F, Szczepankiewicz F, Nilsson M, et al.** Diffusion MRI with pulsed and free gradient waveforms: effects of restricted diffusion and exchange. *NMR in Biomedicine* 2023;36(1):e4827.
- DOI: 10.1002/nbm.4827
- Reading level: L2
- Where used: any gradient waveform maps to a restriction weight and an exchange weight, so the two can be varied separately (Section 6.2; Design discussion).
- Caution: the author list is abbreviated in the repository ("et al."). Agent report L2 gives the full title.

**R42. Ning L, Nilsson M, Lasič S, Westin C-F, Rathi Y.** Cumulant expansions for measuring water exchange using diffusion MRI. *Journal of Chemical Physics* 2018;148(7):074109.
- DOI: 10.1063/1.5014044
- Reading level: L2
- Where used: exchange weight Γ = Δ/3 for single diffusion encoding; double encoding more exchange-sensitive at short times (Section 6.2).
- Caution: narrow-pulse approximation. Under that approximation varying Δ alone cannot separate restriction from exchange.

**R43. Khateri P, Reisert M, Sierra A, Tohka J, Kiselev VG.** What does FEXI measure? *NMR in Biomedicine* 2022;35(12):e4804 (arXiv:2202.00496).
- DOI: [DETAIL NOT VERIFIED]
- Reading level: L2
- Where used: filter-exchange AXR depends on geometry even without membranes (Section 6.2).
- Caution: DOI not found in the repository and not confirmed on Crossref; cite the arXiv number until it is checked.

**R44. Uhl Q, Pavan T, Gerold J, et al.** Reduced NEXI protocol for the quantification of human gray matter microstructure on the Connectome 2.0 scanner. *Imaging Neuroscience* 2026;4 (journal version as given in agent report L5). arXiv:2509.09513.
- DOI: 10.1162/imag.a.1380 [U]
- Reading level: U (memo §6.5). **NOT READ IN FULL.**
- Where used: CRLB and feature-elimination design of (b, Δ) protocols for NEXI; too little temporal diversity biased t_ex (Section 6.5, the precision-design precedent).
- Caution: one subagent found the journal version and another did not. The title differs between the repository sources: agent report L1 lists the arXiv title as "Explainable AI for Accelerated Microstructure Imaging: A SHAP-Guided Protocol on the Connectome 2.0 scanner". Confirm the title and DOI before citing.

**R45. Farooq H, Chen Y, Rasool G, Georgiou TT, Lenglet C.** Experimental design optimization for brain microstructure imaging via automatic differentiation. *Communications Biology* 2026;9(1):1057.
- DOI: 10.1038/s42003-026-10256-2
- Reading level: L3 (memo §6.5). **NOT READ IN FULL.**
- Where used: general differentiable CRLB design including exchange-rate models (precision design; Section 6.5).
- Caution: the title is from the 2024 bioRxiv record (DOI 10.1101/2024.12.09.627646); the journal title is not verified. CRLB design, not discrimination.

**R46. Ciceri T, De Luca A, Agarwal N, Arrigoni F, Peruzzo D.** A framework for optimizing the acquisition protocol multishell diffusion-weighted imaging for multimodel assessment. *NMR in Biomedicine* 2024;37(8):e5141.
- DOI: 10.1002/nbm.5141
- Reading level: L3 (memo §6.5). **NOT READ IN FULL.**
- Where used: multi-shell design for several models, minimising parameter estimation error for each (Section 6.5). Shows that design for estimation, not discrimination, is occupied ground.
- Caution: snippet level only.

**R47. Dai Y, Jia X, Aguilera T, Jiang K, Perez Rodriguez A, Vanhaezebrouck I, Deng J.** Optimizing IMPULSED acquisition protocols for clinical 3T scanners through Bayesian experimental design. *Magnetic Resonance in Medicine* (online; year given as 2027 in agent report L5).
- DOI: 10.1002/mrm.70579
- Reading level: L3 (memo §6.5). **NOT READ IN FULL.**
- Where used: expected-information-gain design of diffusion times and b jointly; closest design precedent for the "design for discrimination" idea (Section 6.5; Discussion).
- Caution: volume, issue and year not confirmed; the memo gives no year. Check the online date. The memo's "unexplored" claim must be checked against this paper before submission.

## 7. Cell size: definitions, methods and validation

**R48. Keller D, Ero C, Markram H.** Cell densities in the mouse brain: a systematic review. *Frontiers in Neuroanatomy* 2018;12:83.
- DOI: 10.3389/fnana.2018.00083 (from agent report L6, full text read)
- Reading level: L2 (memo §6.6)
- Where used: cortex holds roughly 10⁵ cells/mm³ (mouse cortical neurons about 9×10⁴/mm³) (Section 6.6, what a fitted cell is).
- Caution: this is mouse data; do not transfer to human cortex without a human source. Literature counts for one region vary by a median 1.8-fold and a mean 4.1-fold (agent report L6).

**R49. Jiang X, Li H, Xie J, Zhao P, Gore JC, Xu J.** Quantification of cell size using temporal diffusion spectroscopy. *Magnetic Resonance in Medicine* 2016;75(3):1076–1085.
- DOI: 10.1002/mrm.25684 (from agent report L6, full text)
- Reading level: level not recorded (not tagged in the memo; agent report L6 records a full-text read)
- Where used: IMPULSED, a short-time oscillating-gradient method for cell size. The memo names IMPULSED in Section 6.6 but does not cite this paper.
- Caution: add to the reference list only if the paper describes IMPULSED. Not cited in the memo.

**R50. Jiang X, Devan SP, Xie J, Gore JC, Xu J.** Improving MR cell size imaging by inclusion of transcytolemmal water exchange. *NMR in Biomedicine* 2022;35(12):e4799.
- DOI: 10.1002/nbm.4799 (Crossref)
- Reading level: L2 (memo §6.6 "Jiang et al., NMR Biomed 2022 [L2]")
- Where used: the JOINT model (IMPULSED plus exchange); ignoring exchange biases size by about +20% at 10 µm and −10% at 20 µm (Section 6.6).
- Caution: the bias figures come from the agent report L6 (simulation, τ_in = 50 ms). Check against the paper before quoting.

**R51. Palombo M, Ianus A, Guerreri M, Nunes D, Alexander DC, Shemesh N, Zhang H.** SANDI: a compartment-based model for non-invasive apparent soma and neurite imaging by diffusion MRI. *NeuroImage* 2020;215:116835.
- DOI: 10.1016/j.neuroimage.2020.116835 (from agent report L6, full text)
- Reading level: L2 (memo §6.6 "SANDI reports apparent soma radii of order 10 µm in human cortex [L2]")
- Where used: the apparent soma radius in human cortex, and the SANDI model in the analytical-model comparison (Section 6.6; Introduction).
- Caution: the "order 10 µm" figure is the memo's summary. Check the number against the paper before citing it.

**R52. McKinnon et al.** Magnetic Resonance Imaging 2017;36:121. [DETAIL NOT VERIFIED: full author list, title]
- DOI: [DETAIL NOT VERIFIED]
- Reading level: L3 (memo §6.6). **NOT READ IN FULL.**
- Where used: direction-averaged high-b signal decays as b^−0.56 in white matter and b^−0.88 in grey matter, steeper than a stick (Section 6.6).
- Caution: the repository records only the journal, volume and page. Do not cite the exponents until the paper is checked.

**R53. Syková E, Nicholson C.** (2008). [DETAIL NOT VERIFIED: title, journal, volume, pages, DOI]
- DOI: [DETAIL NOT VERIFIED]
- Reading level: L3 (memo §6.6). **NOT READ IN FULL.**
- Where used: extracellular space is about 20% of brain volume (Section 6.6; Discussion on packing fraction).
- Caution: the memo gives authors and year only. Two Crossref queries could not identify the record. Do not cite until the citation is confirmed.

---

## Missing or doubtful

1. **Rician bias / second-moment correction**: no reference in the repository. Placeholder in R8.
2. **Syková & Nicholson 2008** (R53): title, journal details and DOI not verified.
3. **McKinnon et al. 2017** (R52): author list, title and DOI not verified.
4. **Panagiotaki et al., VERDICT** (Investigative Radiology 2015;50(4):218–227 per one snippet; year conflicts across the literature; DOI not verified): cited in agent report L6 but not in memo §6.6. Add only if the paper uses VERDICT; the DOI must be checked first.
5. **Hill et al. 2021** (R31): full author list (memo gives "et al.").
6. **WAND** (R5): full author list not in the repository; the first Δ naming ("17p3") is unresolved.
7. **FSL topup, eddy; Gibbs removal; MP-PCA** (named in memo §12.9 as the Connectome 2.0 preprocessing pipeline, not cited): no references in the repository. Cite only if the Methods describe these steps, and verify the references first.
8. **Dong et al. 2025** (R16): read status conflicts (U in §6.1, L2 in §12.4); volume 314 unconfirmed.
9. **Lee et al. 2025** (R17): the prefactor of the kurtosis-peak formula differs between project notes; check against the PDF.
10. **Şimşek et al.** (R18): journal and DOI unverified; the 80% bias figure is from the abstract.
11. **Uhl et al. 2026** (R44): journal DOI and title conflict; the memo tags U.
12. **Jallais et al. 2025** (R19): journal version (IMAG.a.1317) unverified; cite arXiv.
13. **Mezzano et al. 2026** (R15): the MRM publication was not confirmed by agent report L1 (preprint DOI 10.1101/2025.06.19.660512 is the verified record); the MRM DOI from the abstract list is unconfirmed.
14. **Williamson three-site preprint** (R29): title and author list not in the repository; the agent report L3 could not retrieve it.
15. **µGUIDE** (R33): DOI suffix (.3 in the submitted abstract vs the Crossref records) unresolved.
16. **Khateri et al. 2022** (R43): DOI not verified.
17. **Dai et al.** (R47): volume, issue and year not confirmed.
18. **Farooq et al. 2026** (R45): journal title not verified against the bioRxiv title.
19. **Bai et al. 2018 and 2019** (R25, R26): DOIs from agent report L3, not checked on Crossref.
20. **Does et al. 2003** (R21): full text not read; direction of the ADC change to be confirmed.
21. **Cannon et al. 2022** (R40): arXiv only; journal status not checked.
22. **Ramos-Llordén et al. 2026** (R2, R4): dataset descriptions give two different titles; the protocol-specific diameter values need checking.
23. **Tian 2022, Eichner 2015, Fischl 2012, Kärger 1985, Lasič 2011**: DOIs taken from the submitted abstract's reference list, not re-checked on Crossref.
24. **Jelescu et al. 2022, Olesen et al. 2022, Uhl et al. 2024, Chan et al. 2025 (Imaging Neuroscience 2025;3:imag_a_00544), Lee et al. 2020**: Chan 2025 is L1 and is the only one of these checked by the lead; the others rely on the memo's tags.

## Web lookups used

Eleven Crossref bibliographic queries, one at a time, with title words only:
1. Williamson 2023 water exchange rates (DOI confirmed).
2. Hill 2021 machine learning white matter permeability (first query returned Nedjati-Gilani 2017 and not Hill; second query with the subtitle returned Hill; both confirmed).
3. Jiang 2022 improving MR cell size imaging (DOI confirmed).
4. Lee 2020 time-dependent diffusion cortical grey matter (DOI confirmed).
5. Does 2003 oscillating gradient ischaemic rat brain (DOI confirmed).
6. Rensonnet 2019 microstructure fingerprinting (DOI confirmed).
7. Sykova & Nicholson 2008 (two queries; not identified; left as [DETAIL NOT VERIFIED]).
8. µGUIDE eLife 2024 (returned only reviewer-record DOIs; suffix left unresolved).
9. Brynjarsdóttir & O'Hagan 2014 (DOI confirmed).
