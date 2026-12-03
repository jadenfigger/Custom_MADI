# L6: Diffusion-MRI cell size / density / exchange methods, validation, and reference cytometry

Scope: literature only (web). No repository files were read or changed. Read-status tags: [full text] = full text fetched and read (via PMC/Frontiers HTML); [search snippet] = only the search summary was seen; [unverified] = not confirmed in this session.

Arithmetic used throughout (mine, not from sources): V (pL) = 1 um^3 / 1000; equivalent-sphere radius r = (3V/4pi)^(1/3); MADI relation v_i = 1e-6 * rho * V with rho in cells/uL and V in pL (1 uL = 1e6 pL, 1 mm^3 = 1 uL).

---

## 1. Methods and key results

### 1a. IMPULSED family (Gore / Xu group, Vanderbilt)

**Jiang X, Li H, Xie J, Zhao P, Gore JC, Xu J. "Quantification of cell size using temporal diffusion spectroscopy." Magn Reson Med 2016;75(3):1076-1085. DOI 10.1002/mrm.25684. PMC4592783.** [full text]
- Protocol: PGSE at one long time (delta 4 ms, Delta 52 ms) plus OGSE at 40, 80, 120 Hz (delta/Delta = 25/30 ms); combined window ~3.1-52 ms; gradients < 15 G/cm.
- Target 10-20 um. Simulations 2.5-25 um. OGSE alone accurate for cells below ~8 um in simulation.
- Validation: Kendall's coefficient for fin estimation 0.6 (OGSE only), 0.75 (OGSE + PGSE), 0.72 (4 OGSE frequencies). Cell pellets, K562 microscopy diameter 20.94 +/- 1.08 um; combined approach deviated 0.1-5.3% at three densities, OGSE-only 11-17%. MEL 11.74 +/- 1.30 um. MDA-MB-231 treated with Abraxane: fitted 22.24 +/- 0.36 vs microscopy 22.48 +/- 0.9 um; untreated 14.9 +/- 1.58 vs 15.72 +/- 1.84 um.
- No histology. Exchange assumed negligible; authors note the long-delta PGSE component may make the method more exchange-sensitive.

**Li H, Jiang X, Xie J, Gore JC, Xu J. "Impact of transcytolemmal water exchange on estimates of tissue microstructural properties derived from diffusion MRI." Magn Reson Med 2017;77(6):2239-2249. DOI 10.1002/mrm.26309. PMC5183568.** [full text; the search gave the 2017 volume/DOI, and the PMC text is labelled 2016 by the reader]
- Protocol: PGSE delta 4 ms with Delta 10, 25, 35, 50 ms; IMPULSED = PGSE (delta 4, Delta 52 ms) + cosine OGSE (delta/Delta 25/30 ms) at 40 and 80 Hz (effective t_D 6.25 and 3.125 ms).
- Simulations 5-20 um. Cell line MEL: histology-based mean diameter 11.34 +/- 1.68 um; volume-weighted 12.11 um used as ground truth.
- Findings: with SNR >= 50, cell diameter d is reliably fit; intracellular volume fraction f_in is intrinsically underestimated by transcytolemmal exchange. Simulated IMPULSED/PGSE_II gave d error < 5% for tau_in > 150 ms and d > 7 um; PGSE_I needed tau_in > 350 ms. At SNR 20, IMPULSED overestimated d.
- Measured tau_in in MEL (saponin 0, 0.01, 0.025, 0.05%): 161.8, 157.8, 106.6, 59.4 ms. D_in from IMPULSED stayed ~constant to tau_in ~107 ms, then fell to 0.69 um^2/ms at 59 ms.

**Jiang X, Devan SP, Xie J, Gore JC, Xu J. "Improving MR cell size imaging by inclusion of transcytolemmal water exchange." NMR Biomed 2022;35(12):e4799. PMC10124991.** [full text]
- "Joint" model = IMPULSED + modified Karger exchange; fits d, D_in, ADC_ex, v_in, tau_in (P_m derived from tau_in).
- Diffusion times: OGSE 50 Hz (t_D ~5 ms) treated as exchange-free; Karger term used for PGSE t_D >= 30 ms (simulated 30, 50, 70, 100 ms). In vitro t_D ~3.1-50.7 ms.
- **Bias when exchange is ignored (IMPULSED), simulation, tau_in = 50 ms:** about +20% at d = 10 um and about -10% at d = 20 um. Joint model: about +5% and -5%. For tau_in > 100 ms both give d within ~5%, but IMPULSED was reliable only for d > 15 um.
- IMPULSED underestimates v_in, and the bias grows with faster exchange. Joint model reduces this (most clearly for 10-15 um cells and tau_in > 200 ms), with larger variance.
- Reverse case (fitting exchange when none is present): not reported in the text I read [unverified].
- Lifetimes reported in the paper: MEL 161.8 to 59.4 ms (as above; joint-model tau_in correlated with constant-gradient STEAM values, r = 0.96, slope 0.17, but lower); HeLa 119 +/- 14 ms; human breast and rodent brain tumours ~226-353 ms (inferred from cellular-interstitial exchange times assuming v_in = 30%, not measured directly); cultured neurons and astrocytes ~100-150 ms.
- Limitations stated by authors: valid only for tau_in >> 30 ms; regular FCC packing; constant ADC_ex; equal T2 in both compartments; one cell line; no in vivo validation.

**Jiang X, Xu J, Gore JC. "Mapping hepatocyte size in vivo using temporal diffusion spectroscopy MRI." Magn Reson Med 2020;84(5):2671-2683. DOI 10.1002/mrm.28299.** [full text]
- Animals 4.7 T: PGSE Delta 10 and 40 ms (delta 4 ms); OGSE 66 and 100 Hz. Humans 3 T: PGSE delta 12, Delta 74 ms; OGSE 25 and 50 Hz (delta/Delta 40/52 ms). Overall t_D ~2.5-70 ms.
- Table 1, IMPULSED vs histology (um, mean +/- SD across the same ROI/slice): Rat1 19 +/- 5.2 vs 18 +/- 3.0; Rat2 18 +/- 4.8 vs 16 +/- 2.0; Rat3 16 +/- 3.8 vs 15 +/- 1.9; Mouse1 17 +/- 4.1 vs 18 +/- 2.6; Mouse2 16 +/- 3.5 vs 15 +/- 3.1; Mouse3 17 +/- 4.2 vs 16 +/- 2.2. Six animals, one histology section each.
- f_in underestimated (e.g. Rat1 48% vs 66% histology).
- Humans (n = 3 healthy volunteers): 17 +/- 4.6, 16 +/- 6.5, 14 +/- 6.1 um; scan 13-15 min.
- Precision: cell size lowest relative SD (~6% rat, 7-9% human); cell size RSD < 10% at b=0 SNR ~15-20.
- Authors assume exchange negligible over the times used; cite tau_in literature ~50-150 ms and state shorter lifetimes lower f_in while d stays accurate at SNR ~50.

**Xu J et al. "Magnetic resonance imaging of mean cell size in human breast tumors." Magn Reson Med 2020 (PMID 31765494; reported as 83(6):2002-2014, DOI 10.1002/mrm.28056). arXiv:1905.07818.** [abstract only, arXiv abs page; the arXiv PDF was unreadable]
- Claims: ~7 min acquisition, 1.3 mm in-plane on 3 T; validation by simulation, cell experiments, animal and pre-operative breast patients. The abstract gives no patient numbers, tumour subtypes, cell-size values or agreement statistics, and I could not confirm histology correlation numbers. **Breast histology validation numbers: unverified in this session.** A later breast-tumour comparison of IMPULSED, JOINT and EXCHANGE is reported in a search snippet only: AUC 0.840 (IMPULSED) vs 0.902 (JOINT) [search snippet only; source not fully read].

### 1b. Time-dependent diffusion and S/V in tumour and prostate

**Reynaud O et al. (first author confirmed; full author list unverified). "Pulsed and oscillating gradient MRI for assessment of cell size and extracellular space (POMACE) in mouse gliomas." NMR Biomed 2016;29(10):1350-1363. DOI 10.1002/nbm.3577. PMC5035213.** [search snippet + related text only; PMC full text not fetched]
- GL261 gliomas: cell radius 4.8 +/- 1.3 um in vivo and 4.3 +/- 1.4 um ex vivo, vs EM 4.7 +/- 1.8 um (same cell line, ~12 um mean diameter per EM). Extracellular fraction 44 +/- 7% in vivo, 54 +/- 11% ex vivo.
- Companion: Reynaud O et al. Magn Reson Med 2016;76:237-247 (OGSE S/V mapping) [search-snippet title only; contents unverified].

**Panagiotaki E et al. VERDICT.** Original prostate paper: Investigative Radiology 2015;50(4):218-227 (search snippet; the year in some references is 2014 and is unresolved). Glioma histology correlation: a 2019 Eur Radiol prospective study [search snippet only: "VERDICT parameters... correlated with those derived on histology"; r values not seen]. **rVERDICT (Palombo 2023) with exchange or relaxation: unverified; the search returned nothing on it.** VERDICT r_VERDICT was poorly estimated in necrotic tumour regions (low intracellular SNR) [search snippet].

**Lemberskiy G, Fieremans E, Veraart J, et al. (2018) Frontiers in Physics 6:91 (DOI 10.3389/fphy.2018.00091) [search snippet].** Short-time S/V limit applied to prostate: luminal diameter 217.7 +/- 188.7 um in three young healthy subjects. This is a lumen measurement, not a cell size. The tumour exponent theta = 1/2 is reported (38 prostate cancer cases, revisited). The 2017 time-dependent prostate paper itself was not found [unverified]. Lemberskiy et al. 2017 fibre-phantom S/V validation: [search snippet only].

**Novikov DS (2011) random walk with permeable barriers; Fieremans E et al. (2017) muscle.** Not searched in this session. [unverified; do not cite numbers from here without checking].

### 1c. SANDI

**Palombo M, Ianus A, Guerreri M, Nunes D, Alexander DC, Shemesh N, Zhang H. "SANDI: A compartment-based model for non-invasive apparent soma and neurite imaging by diffusion MRI." NeuroImage 2020;215:116835. DOI 10.1016/j.neuroimage.2020.116835. PMID 32289460.** [full text, HTML/PDF via PMC mirror; 173k characters, first 100k read]
- Model: soma (sphere) and neurite (stick) compartments; the output is apparent soma radius r_s and soma signal fraction f_is, not histological soma density or cell count.
- Ex vivo mouse (N = 1, 16.4 T, delta/Delta 3/11 ms, 30 b-values 1-40 ms/um^2, 40 directions): fis ~1-5% with r_s = 2 um in corpus callosum; fis ~60-65% with r_s = 6-10 um in cortical GM.
- In vivo human (25 subjects, 3 T Connectom, delta 13 ms, Delta 22 ms, b = 1, 3, 5, 10 ms/um^2, 64-128 directions): r_s 2-12 um across the brain, mean +/- SD 10 +/- 3 um; authors caution r_s maps need care. f_in in cortical GM ~0.1-0.2. Model stated valid for diffusion times ~20 ms or less.
- Comparison: NeuroMorpho (~3000 reconstructions) expected neuronal soma radius 11 +/- 7 um (authors' supplementary analysis, [full text]).
- Histology: qualitative only; no correlation coefficient. Authors say preliminary ex vivo mouse work showed "encouraging strong positive correlations" but give no values.

**Ianus A, Palombo M, et al. (author list not confirmed). "Soma and Neurite Density MRI (SANDI) of the in-vivo mouse brain and comparison with the Allen Brain Atlas." NeuroImage 2022;254:119135. DOI 10.1016/j.neuroimage.2022.119135. Open access, CC-BY.** [search snippet only; full text not fetched]
- 9.4 T, cryogenic coil, six mice. Sphere (soma) fraction has very good rank correlation with Allen Mouse Brain Atlas cellular-density contrast (rank correlation value not seen).
- Reproducibility CV: sphere fraction < 7%, stick fraction < 12%, sphere size < 3% [snippet].
- Preprint (bioRxiv 2021.08.11.455923) reported weaker DKI-SANDI correlations in some regions [snippet].

**Note:** author list for the 2022 paper in my search snippet was not fully confirmed; treat the first-author attribution as unverified.

### 1d. Other OGSE / temporal diffusion work in brain

- Aggarwal M, Mori S, Zhang J et al. (ISMRM 2011; NeuroImage 2012) and Aggarwal M et al. 2012: OGSE ADC dispersion rate maps show contrast in mouse hippocampus, cerebellum, cortex [search snippet].
- Li H, Jiang X, Wang Q, Xu J, Gore JC. Magn Reson Imaging 2015: ADC dispersion with frequency correlates with axon size in white matter; contrast in mouse hippocampus and cerebellum [search snippet].
- Wu D et al. ISMRM 2014 (abstract 2634, Zhang lab): in vivo OGSE gave tissue contrast in mouse cerebellum; death and fixation changed OGSE ADC and frequency dependence [snippet]. **Relevant for rat ex vivo design:** fixation alters OGSE dispersion.
- Wu D 2015 dissertation: edema changes OGSE frequency dependence (cell-size change) [snippet only].
- **Layer-resolved cell-size MRI in cortex/hippocampus with OGSE at 2-3 ms: no quantitative numbers found in this session [unverified].**

### 1e. Membrane S/V in brain grey matter in vivo

- No verified in vivo brain-GM membrane S/V mapping found. POMACE/OGSE S/V mapping has been applied to tumours; short-time S/V lumen work in prostate (see 1b). SANDI gives a soma radius, which implies S/V = 3/r_s if spherical, but this is an inference, not a reported S/V map.

---

## 2. Reference cytometry (cells per mm^3 = per uL; soma volumes)

Caveat: the Keller 2018 and Ero 2018 reviews note that literature counts of the same region vary by a **median 1.8-fold and mean 4.1-fold (up to 13.1-fold)**; the Keller review finds within-region SD often > 50% of the mean. Reference values are therefore uncertain at roughly the factor-2 level.

**Keller D, Ero C, Markram H. "Cell densities in the mouse brain: a systematic review." Front Neuroanat 2018;12:83. DOI 10.3389/fnana.2018.00083.** [full text, first 100k of 213k characters]
- Cortex (mouse, compiled across areas): neurons 92,616 +/- 25,000 cells/mm^3 (range 48,000 orbital to 155,000 visual cortex); astrocytes 20,000 +/- 13,000; microglia 8,500 +/- 3,900.
- Striatum: neurons 120,110 +/- 31,800; interneurons ~6,000 (~5%); astrocytes 9,867 +/- 5,547; microglia 12,100 +/- 1,900.
- Hippocampus: whole-region neurons 20,848 (text says "lower than in cortex," which the regional values do not clearly support); dorsal CA1 pyramidal ~307,000 +/- 200,000; dentate granule layer ~501,240 +/- 116,530; astrocytes median 24,400; microglia median 5,990.
- Cerebellum: Purkinje cells 1,120 +/- 160 per mm^2 (area, not volume); granule layer 500,000 to 6,562,500 per mm^3 (highly variable).

**Ero C, Gewaltig MO, Keller D, Markram H. "A cell atlas for the mouse brain." Front Neuroinform 2018;12:84. DOI 10.3389/fninf.2018.00084.** [full text, first fetch of the Frontiers HTML; the fetched text covered whole-brain and regional glia and neuron values, with the rest of the page not read]
- Whole-brain target 111,080,000 cells; cerebellum 49,170,000 (42% of cells); isocortex 23,378,142. Overall inhibitory share 7.94%. Glia:neuron ratio whole brain 35.4%.
- Frontal cortex neuron density 6.68e4 mm^-3 (Herculano-Houzel 2013) vs 12.3e4 mm^-3 (Schmid 2013).
- Cerebellar glia: oligodendrocytes ~13,750, astrocytes ~8,624 per mm^3 (literature means).
- Glia density tracks total cell density up to ~2.5e5 mm^-3; point-detection counting saturates ~3e5 mm^-3 because overlapping somata are missed.
- Soma size: model assumes a constant soma size; no numeric soma volume reported.

**Azevedo FA, Carvalho LR, Grinberg LT, et al. (Herculano-Houzel S). "Equal numbers of neuronal and nonneuronal cells make the human brain an isometrically scaled-up primate brain." J Comp Neurol 2009;513:532-541. [search snippet; PDF at Gwern mirror, not read]. PMID not verified.**
- Adult male human brain: 86.1 +/- 8.1 billion NeuN+ neurons and 84.6 +/- 9.8 billion NeuN- non-neuronal cells (isotropic fractionator).
- Only ~19% of neurons lie in the cortex, which is ~82% of brain mass.
- Glia:neuron ratio < 1:1 (not 10:1).
- **Human cortical cells per mm^3 and soma volumes: not obtained from this session's sources [unverified].** Regional tables are in the full text.

**Soma size (neuron):** SANDI supplementary (above) reports an expected neuronal soma radius 11 +/- 7 um, i.e. a sphere of ~5.6 pL (my calculation, V = 4/3 pi r^3, using the mean radius). Glial soma volumes: not verified.

**Extracellular volume fraction in vivo:** Syková E, Nicholson C. "Diffusion in brain extracellular space." Physiol Rev 2008;88(4):1277-1340. PMID 18923183. [abstract / catalogue snippet only] alpha = 0.20-0.25 in healthy adult brain; tortuosity lambda = sqrt(D0/ADC); severe ischaemia alpha ~0.04 and lambda ~2.2 (secondary report). Companion Vargova & Sykova 2008 says the same.

**Cell volume fraction implied by cytometry (my calculation):** cells per mm^3 x mean cell volume / 1e6 pL per mm^3. For cortex, ~1.3e5 cells/mm^3 (92.6k neurons + ~36k glia, mouse) with an assumed mean ~2 pL gives ~0.26 of tissue volume in somata; with neurons ~5-6 pL and glia smaller, the somatic fraction is plausibly 0.2-0.4. This is an estimate from assumed volumes, not a measured value. [unverified soma volumes]

---

## 3. Answers to the three questions

### Q1. How do MADI GM numbers compare with cytometry?

Inputs: V = 0.6-0.9 pL gives r = 5.2-6.0 um (V = 0.7 pL gives 5.5 um). v_i = 0.6-0.8 with rho = v_i x 1e6 / V gives rho = 0.67e6 to 1.33e6 cells/uL, matching the brief.

Comparisons:
- **Density.** Cortex cytometry gives ~1.3e5 cells/mm^3 total (neurons 92.6k + glia ~36k, mouse, Keller 2018 compilation). MADI's 0.7-1.3e6 cells/uL is about **5-10 times** the total cytometric density. Spacing of cells at 1e6/mm^3 is ~100 um, versus ~200 um at 1e5/mm^3 (my calculation). MADI's cell count therefore cannot be read as real somata.
- **Size.** MADI's V = 0.6-0.9 pL is smaller than the neuronal soma (SANDI-quoted mean radius 11 um, ~5.6 pL). MADI radius 5.5 um is about half the soma radius that SANDI reports for GM (r_s 10 +/- 3 um in human, but r_s is an apparent value; caution).
- **Packing.** MADI's v_i = 0.6-0.8 is the intracellular fraction at v_i >= 0.40. With ECS alpha ~0.20-0.25 (Syková & Nicholson), the non-ECS fraction is ~0.75-0.80, so v_i ~0.7 is essentially **all non-extracellular tissue**. SANDI's cortical GM f_in ~0.1-0.2 (human, apparent) describes a much smaller intracellular share, so the two models disagree on what the intracellular compartment is.
- **Neuropil.** Only ~19% of neurons are cortical (Azevedo 2009, human), and the cortex is ~82% of brain mass. Somata and glia occupy a minority of volume; the rest is dendrites, axons, synapses and glial processes (neuropil). This is a qualitative statement from my knowledge, confirmed only in outline by the sources read.

**Interpretation (inference):** A MADI "cell" is best read as a tortuosity-scale Voronoi domain that fills the non-extracellular tissue, and not as a soma. Its count and size are internally consistent with v_i ~0.7 and an ECS of ~0.2, but not with cytometry. The large k_io values (35-63 s^-1 per the brief) and V ~0.7 pL need to be framed as domain-scale parameters. This supports the brief's concern that the "size vs count" split is not a cell size.

### Q2. How were exchange and size separated, and which diffusion times were essential?

- **Separation mechanism.** Size is carried by the short-time OGSE/PGSE regime (t_D ~3-6 ms, where restricted diffusion dominates), while exchange acts on the long-time PGSE (Delta ~30-100 ms). Jiang 2022 (JOINT) fits both together with a Karger term added for t_D >= 30 ms and assumes no exchange for OGSE at 50 Hz (t_D ~5 ms). So the separation relies on having **both a short-time OGSE (40-80 Hz, t_D ~3-6 ms) and a long PGSE (Delta ~50 ms)**. Single-time protocols (e.g. original MADI) cannot separate them [inference from the JOINT model's structure].
- **Essentials as stated:** IMPULSED's gain over PGSE alone came from the OGSE frequencies (Jiang 2016: OGSE-only fails above ~8 um, PGSE alone is biased). Li 2017: d is reliable at SNR >= 50; f_in is the parameter that exchange biases.
- **Bias when exchange is ignored (IMPULSED, Jiang 2022 simulation, tau_in = 50 ms):** size biased ~+20% at 10 um and ~-10% at 20 um, i.e. the bias is size-dependent and sign-changing; with exchange modelled, +5% and -5%. v_in is underestimated, and the bias grows with faster exchange. Li 2017 found size bias modest compared with f_in bias.
- **Bias when exchange is modelled but absent:** not reported in what I read [unverified].
- **Reported intracellular lifetimes:** MEL 59-162 ms (saponin series); HeLa 119 ms; neurons and astrocytes in culture ~100-150 ms; tumours ~226-353 ms, inferred (not measured) with v_in assumed to be 30%. Brain-tissue tau_in in vivo: not found [unverified].
- **Key caveat:** the joint model is valid only for tau_in >> 30 ms and the MEL result underestimates tau_in relative to constant-gradient STEAM. Exchange lifetimes are not well-constrained in vivo.

### Q3. Most convincing histology validation designs, and what is feasible in rat brain

Most convincing found so far:
- **Jiang 2020 (liver, IMPULSED vs histology):** six animals (3 rat, 3 mouse), per-animal mean cell size agreeing within ~1-3 um and matching SDs; authors call the agreement "good." Weaknesses: one histology section per animal, no co-registration, small n, f_in underestimated 48% vs 66%.
- **Reynaud 2016 (POMACE, GL261):** in vivo and ex vivo cell radii vs EM (4.8 +/- 1.3 vs 4.7 +/- 1.8 um), a direct comparison to an accepted reference standard with the same cell line.
- **Ianus 2022 (SANDI vs Allen atlas):** 6 mice, rank correlation with a cellular-density atlas and reproducibility CVs. Strong for a mouse atlas, but the atlas is a cell-density proxy, not per-voxel counts.
- **Palombo 2020 (SANDI):** qualitative only, N = 1 ex vivo; weakest.
- **Keller/Erö reference atlas:** the literature validation standard itself varies 1.8-4.1-fold, so any MRI-to-cytometry agreement within ~2x is not informative on its own.

Feasible design in rat brain (my suggestion):
1. Ex vivo DWI on perfusion-fixed brain (two diffusion times, OGSE + PGSE, same protocol as in vivo), then serial sections through the same slices. Note fixation changes OGSE dispersion (Wu 2014 abstract), so compare fixed-to-fixed or correct for it.
2. Cell counts per mm^3 (NeuN/DAPI, optical fractionator or stereology) and soma size (2D to 3D correction) in the same ROIs; report shrinkage factor, error type and n, following the Keller 2018 recommendations.
3. Use 2-3 cortical/striatal/hippocampal ROIs across at least ~6 animals, with an in vivo test-retest arm, to give a correlation with sample size and CIs. In vivo to histology in rat requires per-animal co-registration.
4. Include a known-size reference (e.g. cell pellets or MEL-like phantoms with EM-checked size) to calibrate the model independently of the tissue.

---

## 4. Flags and unverified items
- Li 2017: the PMC full text is labelled 2016 by the fetch; the DOI and volume are from the snippet (2017, 77:2239-2249).
- Xu 2020 breast: histology correlation numbers not verified; the arXiv PDF was unreadable.
- SANDI 2022 (Ianus): full text not fetched; author ordering not confirmed.
- Ero 2018 atlas and Azevedo 2009: full text not read in full; human cortical per-mm^3 numbers not obtained.
- Novikov 2011, Fieremans 2017, Palombo rVERDICT 2023, Lemberskiy 2017, POMACE S/V (Reynaud 2016 MRM) and Wu 2014/2018 cerebellar/hippocampal layer numbers: not verified.
- Soma volumes (glia and neurons, pL) and cortical neuropil fraction: from my general knowledge, not from fetched sources; treat as approximate.
- Search budget was rate-limited once (Li 2017 search failed; retrieved from the PMC fetch instead).
