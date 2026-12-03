# L7: Prior art for simulation-library diffusion-MRI microstructure inference

Scope: prior work that matches Monte Carlo (MC) simulated signals to data (dictionary matching, fingerprinting, ML regression trained on MC), with the diffusion times each used. Web tool quota ran out partway through; items marked "unverified" or "snippet only" were not read in full.

Reading key: [full text] = read from PDF or HTML; [HTML full text] = not used; [abstract only] = abstract page; [search snippet only] = search result text only; [secondary] = a statement in another paper, not checked against the source.

---

## 1. Works examined

### 1a. Permeability / exchange with MC-trained or MC-library estimation

**Hill I, Palombo M, Santin M, et al. / Drobnjak I, Alexander DC.** "Machine learning based white matter models with permeability: An experimental study in cuprizone treated in-vivo mouse model of axonal demyelination." NeuroImage 224 (2021) 117425. Preprint arXiv:1907.02324. [full text, arXiv PDF]
- Substrate: non-abutting parallel cylinders, gamma-distributed radii (mean R in [0.2, 1] um), intra-axonal fraction f in [0.4, 0.7], intra-axonal exchange time tau_i in [2, 1000] ms, intrinsic diffusivity d in [0.8, 2.2] um^2/ms. 100,000 cylinders, 100,000 spins, 2,000 steps (Sec. 2.2).
- Permeability: membranes permeable, via the Camino probability p; tau_i related to permeability k by k = R/(2 tau_i) (Sec. 2.2).
- Acquisition: one DW-PGSE protocol, 25 shells, delta = 5 ms, Delta in {10.8, 13.1, 15.4, 17.7, 20} ms (five values, Table 1), G_max = 500 mT/m, b up to ~7773 s/mm^2, TE 33.6 ms, 345 measurements, SNR 40 (Sec. 2.1). This is a multi-Delta protocol, though the Delta range is narrow.
- Inference: random forest regressor trained on MC signals, with rotationally invariant features.
- Key results: simulations R^2 = 0.99 (f), 0.84 (tau_i), 0.99 (d). In vivo mouse (CPZ n=8, WT n=8) tau_i lower in CPZ corpus callosum (310-350 ms vs 370-380 ms), rho = 0.82 with EM.
- Identifiability statements (verified in text):
  - Abstract: "it is necessary to include a combination of short and long diffusion times to maximise sensitivity to the exchange time" (lines 35-38; repeated Sec. 3.x, lines 752-760).
  - Sensitivity limit: tau_i up to ~400 ms only; R^2 = 0.07 for tau_i > 400 ms (lines 586, 798-799).
  - Limitation: the protocol is not optimised for tau_i and the sensitivity "is not ideal" (lines 883-890).
- Literature statements in this paper: Nilsson et al. 2010 used MC with permeability plus nearest neighbour; Nedjati-Gilani 2017 "outperform[s] the Karger analytical model" (lines 87-98).

**Nedjati-Gilani GL, Schneider T, Hall MG, Cawley N, Hill I, Ciccarelli O, Drobnjak I, Wheeler-Kingshott CAM, Alexander DC.** "Machine learning based compartment models with permeability for white matter microstructure imaging." NeuroImage 150 (2017) 119-135. DOI 10.1016/j.neuroimage.2017.02.013. [abstract only: Spiral record; full PDF URL https://spiral.imperial.ac.uk/bitstreams/cfd5fdad-5860-4c76-84dd-f2f68f045527/download was not retrievable (HTTP 405); Elsevier linkinghub redirect returned no content]
- From abstract: random forest on MC-simulated signals; tau_i as permeability measure; outperforms Karger in simulation; in vivo healthy reproducibility; two MS patients with lower tau_i in lesions.
- Protocol: NOT verified from the source. [secondary] Hill 2021 (lines 757-760) describes the Nedjati-Gilani optimised STEAM protocol as containing "two long and two short Delta" shells. Hill 2021 also says the Nedjati-Gilani protocol was optimised for tau_i "computational framework... prior to imaging". Exact Delta, delta and count: unverified.
- Substrate: [secondary] Hill 2021 describes the Nedjati-Gilani substrate as non-abutting parallel cylinders with gamma radii (same family as Hill 2021). Not checked.

**Nilsson M, Lätt J, van Westen D, Brockstedt S, Lasič S, Ståhlberg F, Söderman O.** "Evaluating the accuracy and precision of a two-compartment Kärger model using Monte Carlo simulations." J Magn Reson 206(1) (2010) 59-67. DOI 10.1016/j.jmr.2010.06.002. [search snippet only; full text not read]
- Snippet: a MC database of approximately 60,000 simulations (different parameter settings) was compared with the analytical two-compartment Kärger model. The simulation approach improved accuracy "except for the exchange time parameter."
- Diffusion times, sequence and inference details: unverified. Hill 2021 says Nilsson 2010 used a nearest-neighbour lookup and that libraries had to be regenerated per protocol and fibre orientation (lines 87-91; [secondary]).
- Nilsson 2013 review on exchange: not retrieved; unverified.

**Fieremans E, Novikov DS, Jensen JH, Helpern JA.** "Monte Carlo study of a two-compartment exchange model of diffusion." NMR Biomed 2010 (PMID 20882537). [full text via PMC copy PMC2997614 (titled "Monte Carlo study..."); note: the PMC URL was retrieved by the tool, and the article was not verified as Nilsson 2010]
- Substrate: infinitely long parallel permeable cylinders, random in-plane packing, diameter 1.25 um, packing 0.5, De/Di in {1,2,4}, kappa 0.0016-4 um/ms, tau_ex 0.075-100 ms (22 permeability values). 2e6 walkers per set.
- Protocol: no PGSE/STEAM acquisition. Analysis is over continuous diffusion time t (up to 50 tau_ex) with the Karger kurtosis formula fitted to simulated K(t) (Results, "Diffusional kurtosis").
- Result (verified): the fitted tau_ex overestimates the true value, more so for smaller tau_ex and larger theta; permeability is underestimated for high permeability. Errors about 20% perpendicular at tau_e/t_c ~ 2 (Fig. 5 caption).
- Relevance: analytical fitting, not a library. It shows the exchange estimate is biased when the model is misspecified, which is Q2-relevant.

**Rafael-Patino J, Romascano D, Ramirez-Manzanares A, Canales-Rodriguez EJ, Gabriel G, Thiran JP.** "Robust Monte-Carlo simulations in diffusion-MRI: Effect of the substrate complexity and parameter choice on the reproducibility of results." Front Neuroinform 14:8 (2020). DOI 10.3389/fninf.2020.00008; arXiv 1908.11203. [full text via PMC7076166]
- Substrates: 10,000 gamma-diameter cylinders (mean 1.8 um, SD 0.9 um; Sec. 3.1), helical undulations (Sec. 3.2), extra-axonal radial substrates (Sec. 3.3), crossing bundles (Sec. 3.4).
- Membranes: not explicitly stated; described as bouncing off barriers; no exchange model described.
- Protocols (simulated, for validation only): ActiveAx-like four-shell PGSE with Delta = 16, 45, 35 ms across shells (Sec. 3.1, 3.4); Dyrby-like three-shell PGSE (Sec. 3.2); radial sensitivity PGSE delta 10 ms, Delta 15-60 ms (Sec. 3.3). These are multi-Delta simulated protocols, but used to test simulator reproducibility, not for library inference.
- Dictionaries: not used. The paper cites Rensonnet 2019 as using fewer particles and steps than recommended (Sec. 6).
- Note: the name "MC/DC" does not appear in the text. The paper's simulator is not named in my reading.

### 1b. Dictionary / fingerprinting of MC simulations

**Rensonnet G, Scherrer B, Girard G, Jankovski A, Warfield SK, Macq B, Thiran JP, Taquet M.** "Towards microstructure fingerprinting: Estimation of tissue properties from a dictionary of Monte Carlo diffusion MRI simulations." NeuroImage 184 (2019) 964-980. DOI 10.1016/j.neuroimage.2018.09.006 (DOI not re-verified). [full text: NeuroImage PDF copy]
- Substrate: hexagonal packing of straight, impermeable cylinders (apparent axonal radius r, packing density f), plus a ball-and-sticks ensemble for crossing fascicles (Sec. 2.2, 2.4). Membranes: impermeable (verified: "straight, impermeable cylinders was selected").
- Protocol, validation/synthetic: 6-shell PGSE, b = 300, 700, 1500, 2800, 4500, 6000 s/mm^2, delta ~ 4.5 ms, Delta ~ 12 ms, TE ~ 23 ms (Sec. 3.1). Single Delta.
- Protocol, rat (11.7 T, in vivo): PGSE, single Delta (Sec. 4.1).
- Protocol, human HCP-type: 4 PGSE HARDI shells, delta/Delta = 12.9/21.8 ms, G up to 219 mT/m, TE 57 ms (Sec. 4.2). Single Delta.
- Inference: sparse convex combination of dictionary entries per voxel (fingerprinting).
- Results: radius/density maps match ex vivo; better agreement with histology than MMWMD, NODDI, DIAMOND, WMTI and MAPL in rat spinal cord injury (abstract snippet, search snippet only for the comparison list).
- Relevance: a dictionary method using a single Delta per dataset, with impermeable membranes. It does not address permeability.

**Rensonnet G et al. 2018.** "Assessing the validity of the approximation of diffusion-weighted-MRI signals from crossing fascicles by sums of signals from single fascicles." [not searched; unverified in this session]

**Christen T, Pannetier N, Ens K, et al.** "MR vascular fingerprinting: a new approach to compute cerebral blood volume, mean vessel radius, and oxygenation maps in the human brain." NeuroImage 89 (2014) 262-270. DOI 10.1016/j.neuroimage.2013.11.052. [search snippet only]
- Dictionary of simulated vessel geometries (CBV, vessel radius, oxygenation), GESFIDE pre/post contrast. Non-diffusion analogue. Single-sequence fingerprint; Delta not applicable. Vessel geometry is a known sensitivity (later ISMRM abstract, [secondary]).

### 1c. Realistic-substrate MC generators

**Palombo M, Alexander DC, Zhang H.** "A generative model of realistic brain cells with application to numerical simulation of the diffusion-weighted MR signal." NeuroImage 188 (2019) 391-402. DOI 10.1016/j.neuroimage.2018.12.025. arXiv 1806.07125. [abstract only: arXiv/UCL records]
- Generative neuron morphology (Purkinje, pyramidal, granule archetypes), intracellular signal only; claims <2% mean relative difference from real cells. Explicitly defers extracellular compartments and exchange. No protocol-inference use.

**Ginsburger K, Matuschke F, Poupon F, Mangin JF, Axer M, Poupon C.** "MEDUSA: A GPU-based tool to create realistic phantoms of the brain microstructure using tiny spheres." NeuroImage 193 (2019) 10-24. [search snippet only]
- Overlapping spheres forming axons, glia and simple stellate neurons; GPU; supports HPC-scale sample collections (ISMRM abstract, [secondary]). Membrane permeability and exchange: unverified.

**Villarreal-Haro JL et al.** "CACTUS: a computational framework for generating realistic white matter microstructure substrates." Front Neuroinform (2023), DOI 10.3389/fninf.2023.1208073. [search snippet only]
- Axon packing to ~95% intra-axonal fraction in voxels up to 500 um^3; bundles with dispersion, crossings and g-ratio variation. White matter only; no GM. Compute: not stated in snippet.

**Gardier / Villarreal-Haro et al. CEXI (Cellular Exchange Imaging).** [search snippet only; year and venue unverified]
- MC in numerical substrates of permeable spherical cells with inter-compartment exchange.

**Oliveira R, Nguyen-Duc J, Jelescu I.** "Evaluation of the NEXI model of gray matter using Monte Carlo simulations in realistic substrates." ISMRM 2026, abstract 464-02-002 (Cape Town). [abstract page only; body not retrieved; full text access restricted until 2028]
- Title and authors verified. Substrate, exchange values and protocol: not visible. The exact title in the brief ("grey-matter exchange validation in realistic numerical substrates") is not the published title; use the one above.
- Context: NEXI (Olesen/Jelescu; Jelescu et al. 2022 NeuroImage, PMID 35523369) reports exchange time 15-60 ms in rat cortex and hippocampus in vivo (search snippet).

**Palombo group, ConCeG.** Aird-Rossiter et al. 2026, arXiv 2607.03286. [search snippet only]
- Extends the Palombo 2019 generator to dense multicellular grey-matter substrates. Protocol and compute: unverified.

**Chakwizira A et al.** arXiv 2025 (synthetic dendrites, intracellular exchange in spines). [search snippet only]

**Olesen et al. NeuroImage 2022** (realistic neurons; stick power-law survives curvature and branching; soma signal can swamp neurite signal). [search snippet only; full citation unverified]

**Ianus A et al.** NeuroImage 2021, simulation of complex GM morphology with double diffusion encoding (search snippet only, title unverified).

**Buizza G, Fang C, Nguyen-Duc J et al. (SpinDoctor / NeuronModule)** [not searched; unverified]

**Lee HH et al. 2021 RMS; Callaghan R et al. 2020 ConFiG; Harkins KD 2009; Yeh CH 2013 DMS.** [not verified in this session]
- Yeh CH et al. 2013, "Diffusion Microscopist Simulator: a general Monte Carlo simulation system for diffusion MRI" (PMC3794953): confirmed as a title/PMC record only. Use for generic MC infrastructure.
- Harkins KD, Xu J, Does MD et al. 2009 (MC in packed cells with membranes): not verified here.

**Simulation-based inference with NPE on dMRI (not MC-trained on realistic substrates)** [search snippet only]
- Eggl and De Santis, bioRxiv 2024 (10.1101/2024.11.11.622925): NPE trained on simulated signals; up to 90% fewer acquisitions (claim as reported in snippet).
- Jallais and Palombo, eLife 2024, muGUIDE: NPE with normalizing flows for any biophysical model, demonstrated on dMRI. Substrate and whether MC or analytic: unverified.
- No hit pairing NPE with an exchange-capable MC simulator. This gap is real but based on one search.

---

## 2. Answers

### Q1. Is "previous simulation-library applications used a single diffusion time" defensible?

Defensible only in a narrow form.

Counter-examples found (diffusion times as reported):
1. Hill et al. 2021 (MC-trained random forest, permeability): PGSE, delta = 5 ms, five Delta values 10.8-20 ms, 25 shells (Sec. 2.1). Multi-Delta, though narrow. This is the closest counter-example, because it is a simulation-trained permeability method.
2. Nedjati-Gilani et al. 2017 (MC-trained random forest, permeability): [secondary] STEAM with two long and two short Delta. Not verified against the paper.
3. Rafael-Patino et al. 2020: simulated ActiveAx-like protocol with Delta = 16, 45, 35 ms. This is a simulator-validation study, not an inference library (weaker counter-example).
4. Fieremans et al. 2010: continuous t up to 50 tau_ex. Analytical fitting to MC, not a library and not an acquisition (weaker counter-example).

Cases that support single-Delta:
- Rensonnet et al. 2019 dictionary: single Delta per dataset (Delta ~ 12 ms rat; 21.8 ms human). Impermeable membranes, so it cannot test the permeability claim.
- MADI I/II (brief): single Delta, per the brief. Not re-verified here.

Inference: the sentence is defensible for MADI-family applications only, and only if MADI I/II are confirmed as single-Delta. It is not defensible as a general statement about "simulation-library" methods, because Hill 2021 and Nedjati-Gilani 2017 are simulation-trained permeability methods that used multiple Delta.

Narrowest truthful wording (suggested):
> "Published MADI applications used a single diffusion time. Simulation-trained permeability estimators (Nedjati-Gilani 2017; Hill 2021) used multiple diffusion times within a PGSE/STEAM protocol, but did not treat Delta as a library dimension in a Bayesian posterior. We are not aware of a prior posterior analysis that varies Delta across a Monte Carlo library in human grey matter."

Caveat on the last clause: this is a claim of absence from one search round and must be checked before use.

### Q2. Which prior works report that permeability/exchange is poorly identified without multiple diffusion times, in a simulation-trained framework?

- Hill et al. 2021 (verified, simulation-trained RF): "it is necessary to include a combination of short and long diffusion times to maximise sensitivity to the exchange time" (abstract; Sec. 3). Also: sensitivity limited to tau_i ~ 400 ms, R^2 = 0.07 above that (Sec. 3.x).
- Nilsson et al. 2010 (search snippet only, MC database of ~60,000 entries): simulation improved accuracy "except for the exchange time." Whether this is due to single Delta: unverified.
- Nedjati-Gilani et al. 2017 (secondary): protocol optimised for tau_i using simulations, which motivated the STEAM design. The precise identifiability conclusion: unverified.

Non-library but related (verified): Fieremans et al. 2010 show that fitted tau_ex overestimates the truth, underestimating permeability at higher permeability, when the Karger model is used across diffusion times. This is a misspecification finding, not a multi-Delta finding.

Does any simulation-trained framework show single-Delta non-identifiability of exchange explicitly? Not verified. Hill 2021 is the nearest, and it argues for multi-Delta on sensitivity grounds, not on posterior width.

### Q3. Realistic-substrate generators for GM, and compute

Candidates to replace or augment a Poisson-Voronoi isotropic-cell substrate:

| Generator | Substrate | Membranes | GM relevance | Compute (verified or unverified) |
|---|---|---|---|---|
| Palombo 2019 generative neurons | Single realistic neuron morphologies (intracellular) | Not in this paper | Intracellular neurite signal only; no packing | Single-cell mesh MC; modest. Unverified |
| MEDUSA (Ginsburger 2019) | Overlapping spheres: axons, glia, stellate neurons | Unverified | Yes, in principle (stellate cells) | GPU-based; "HPC campaigns" (secondary) |
| ConCeG (Aird-Rossiter, Palombo 2026) | Dense multicellular GM from realistic cells | Unverified | Directly targets GM | Unverified (arXiv 2607.03286) |
| Oliveira, Nguyen-Duc, Jelescu ISMRM 2026 | Realistic substrates for NEXI GM MC | Yes (NEXI exchange) | Directly targets GM exchange | Unverified; abstract only |
| CEXI (Gardier, Villarreal-Haro) | Permeable spherical cells | Yes, exchange | GM-relevant (spheres approximate soma) | Unverified |
| CACTUS (Villarreal-Haro 2023) | Packed axons to ~95% intra-axonal | Not stated in snippet | White matter; not GM | Unverified |
| Rafael-Patino 2020 | Cylinders, undulations, crossings | Not stated | White matter | Verified benchmark: gold standard 2e7 particles, 2e4 steps per substrate (Sec. 3.1); 5e4 particles/steps per substrate (Sec. 3.2) |
| Fieremans 2010 | Permeable cylinders | Yes | White matter | 2e6 walkers per set (verified) |

Practical notes:
- A Poisson-Voronoi isotropic-cell substrate is cheap to generate; a realistic GM substrate needs mesh-based neurons or dense sphere packings. Compute scales with particle count x time steps x substrates. Rafael-Patino 2020 is the only source here with explicit particle/step counts; use it as the cost floor for a dictionary.
- To augment rather than replace: sample a small set of realistic substrates to calibrate the library's systematic error (for example, the non-exchanging stick term the brief describes), and keep the Voronoi library for the posterior.
- Compute figures for ConCeG, CACTUS and MEDUSA: not retrieved. Do not quote them.

---

## 3. Items the brief asked for that I could not verify

- Nilsson 2010: sequence, Delta values, inference detail (abstract and snippet only).
- Nilsson 2013 review on exchange: not retrieved.
- Nedjati-Gilani 2017: exact protocol and substrate (abstract only; full text blocked).
- Rensonnet 2018 (crossing fascicles): not searched.
- Palombo 2019 / ConCeG 2026 / Oliveira 2026 / Olesen 2022 / Ianus 2021 / Chakwizira 2025: snippet or abstract only.
- Callaghan 2020 ConFiG, Lee 2021 RMS, Harkins 2009, Buizza/Fang SpinDoctor: not searched.
- Kaden E, Xu J (2007-2011): not searched.
- "Rafael-Patino MC/DC" name: not present in the paper I read.
- The exact title of the Oliveira 2026 work in the brief does not match the published title; use the one in Sec. 1c.

## 4. Sources

- Hill I et al., NeuroImage 224 (2021) 117425; arXiv:1907.02324, https://arxiv.org/pdf/1907.02324 [full text]
- Nedjati-Gilani GL et al., NeuroImage 150 (2017) 119-135; DOI 10.1016/j.neuroimage.2017.02.013; https://spiral.imperial.ac.uk/entities/publication/045f4b46-7f7a-47ac-af53-8b8eccff5120 [abstract only]
- Nilsson M et al., J Magn Reson 206(1) (2010) 59-67; DOI 10.1016/j.jmr.2010.06.002 [search snippet only]
- Fieremans E et al., NMR Biomed (2010); PMID 20882537; PMC2997614 [full text]
- Rensonnet G et al., NeuroImage 184 (2019) 964-980 [full text, NeuroImage PDF]
- Rafael-Patino J et al., Front Neuroinform 14:8 (2020); DOI 10.3389/fninf.2020.00008; PMC7076166 [full text]
- Palombo M, Alexander DC, Zhang H, NeuroImage 188 (2019) 391-402; arXiv:1806.07125 [abstract only]
- Ginsburger K et al., NeuroImage 193 (2019) 10-24 [search snippet only]
- Villarreal-Haro JL et al., Front Neuroinform (2023); DOI 10.3389/fninf.2023.1208073 [search snippet only]
- Christen T et al., NeuroImage 89 (2014) 262-270; DOI 10.1016/j.neuroimage.2013.11.052 [search snippet only]
- Oliveira R, Nguyen-Duc J, Jelescu I, ISMRM 2026 abstract 464-02-002, https://echo.ismrm.org/abstracts/view/c843798e-bdcf-4fef-acc0-d1c26236b81e [abstract page, title and authors only]
- Yeh CH et al. 2013, PMC3794953 [record only]
- Eggl & De Santis, bioRxiv 10.1101/2024.11.11.622925 [search snippet only]
- Jallais & Palombo, eLife 2024 (muGUIDE) [search snippet only]
