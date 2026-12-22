# Agent 3 report: independent physical measurements of water transport (beyond diffusion MRI)

Date: 2026-12-16. Scope: biophysics / physical chemistry / optics / membrane physiology / EM-ECS literature.

Verification labels. WebFetch returns a model summary of a page, not verbatim text, and I could not open PDFs.
VERIFIED-FULLTEXT* = the full-text page (PMC/publisher) was fetched and summarised, details cross-checked against the
summary only. LEAD = abstract, snippet or secondary citation only. VERIFIED-REPO was not reached for any repository
(no landing pages opened except where stated in section 3). Search budget ran out before the last three planned
queries (see section 1).

## 1. Queries and sources searched

About 45 web searches and 25 page fetches. Topics: Pd by NMR Mn-doping (Conlon-Outhred), red-cell Pd NMR vs THO tracer,
Pf/Pd single-file theory, oocyte Pf/Pd/unstirred layers, squid-axon THO, astrocyte Pf (calcein quenching, AQP4-KO),
slice/in-situ astrocyte and neuron swelling, CARS/SRS D2O exchange, 17O brain tracer, THO brain slice efflux,
relaxation-based (Gd/shutter-speed) exchange in cells, yeast and cell-line diffusion-exchange validations (FEXSY, DEXSY,
FEXI, INDIANA), AQP4-KO diffusion MRI/ASL, TMA/RTI ECS (alpha, lambda), EM ECS (Kinney, Korogod, Pallotto), H01/MICrONS,
SUSHI/shadow imaging.
Limits: Nature and eLife article pages redirect to cookie handshakes (Obata 2018 Sci Rep, Nat Commun 2023 shadow imaging, eLife
82232 not read); PubMed pages blocked; bioRxiv 2025 yeast-to-optic-nerve preprint too large to fetch; search budget exhausted
before: digital holographic microscopy (Marquet/Jourdain neuron water fluxes), a second pass for Obata 2018 numbers, and
shadow-imaging in vivo alpha. These three are open leads, not negatives.

## 2. Ranked candidates

Tier key: A direct independent validation; B controlled mechanistic discrimination; C independent structure; D predictive test; E context.

| # | Citation / URL | Type | Tier | Status | OA | Key facts | Can establish / cannot |
|---|---|---|---|---|---|---|---|
| 1 | Obata et al. 2018 Sci Rep 8:17954, "Comparison of diffusion-weighted MRI and anti-Stokes Raman scattering (CARS) measurements of the inter-compartmental exchange-time of water in expression-controlled aquaporin-4 cells", doi:10.1038/s41598-018-36264-9 | paper | A/B | LEAD (title/abstract via secondary snippets; page blocked) | OA (Sci Rep) | 7 T DWI, multi-b, multi-diffusion-time on CHO +/- AQP4 cell suspensions, compared to CARS H2O/D2O exchange from Ibata 2011. Imaizumi 2022 (same group, 7 T, Delta 25 ms, delta 7 ms, b to 8000, 6 sample pairs) says AQP4 was not quantified and gives no exchange time | The single closest published DWI-vs-optical-tracer test (different physical readouts, same membrane process). Cannot: CARS (HeLa) and DWI (CHO) used different cell lines; numbers not verified; AQP4 expression level not independently measured in 2022 follow-up |
| 2 | Ibata, Takimoto, Morisaku, Miyawaki, Yasui 2011 Biophys J 101:2277, doi:10.1016/j.bpj.2011.08.045 (PMC3207164) | paper | A (as the reference) | VERIFIED-FULLTEXT* | OA | Single HeLa S3 cells, CARS line scan, rapid H2O->D2O swap, 0.488 ms/line. Pd = 2.7 +/- 1.0e-3 cm/s (AQP4-EGFP) vs 8.3 +/- 2.6e-4 (control); intracellular exchange tau_CARS 43.1 vs 100.7 ms; per-cell S/V from z-stacks; empirical 1.46 factor; ~19-34 C; Ea 1.8 vs 14.7 kcal/mol | A genuinely independent, optical, single-cell, tracer-type Pd with per-cell S/V. Cannot: tissue; Pd only, no Pf; large cell-to-cell scatter; assumes single exponential and well-mixed cytoplasm |
| 3 | Potma, de Boeij, van Haastert, Wiersma 2001 PNAS 98:1577, doi:10.1073/pnas.031575698 (PMC29299) | paper | E/A | VERIFIED-FULLTEXT* | OA | CARS H2O/D2O: Dictyostelium Pd 2.2 +/- 0.7 um/s, COS 38 um/s, erythrocytes cited ~50 um/s; cytoplasm Dw >500 um2/s but ~5 um2/s in 10-20% rim near membrane; Pd detection ceiling ~50 um/s for 10 um cell | Method origin; shows intracellular diffusion is not uniform, which breaks the Pd = V/(A tau) well-mixed conversion |
| 4 | Sehy, Banks, Ackerman, Neil 2002 Biophys J 83:2856 (Xenopus oocyte MR) | paper | E | LEAD (abstract/profile page) | unknown | Apparent Pd from lifetime underestimates true Pd by 39 +/- 6% (true 2.7 +/- 0.4 um/s, n=8); gap grows with cell size and permeability | Directly shows lifetime-to-Pd conversion bias from finite intracellular diffusion (relevant to any "one-way residence time to permeability" step) |
| 5 | Yang, Huettner, Bretthorst, Neil, Garbow, Ackerman 2017 MRM 79:1616, doi:10.1002/mrm.26781 (PMC5754269) | paper | A/C (brain cells) | VERIFIED-FULLTEXT* | OA (PMC) | Neonatal rat cortical neurons and astrocytes on microbeads, fast perfusion + thin-slice IR spin-echo 1H MRS, 11.74 T, 36.5 C. tau_i = 0.75 +/- 0.05 s (neurons), 0.57 +/- 0.03 s (astrocytes); OGD 45 min: 0.6 vs 0.18 s. Pd ~2e-3 mm/s (their "very rough", ~10 um sphere ignoring processes). Residual extracellular signal ~3x intracellular | The only relaxation-based, diffusion-free residence time for isolated brain cells. Cannot: cultured neonatal cells, extracellular suppression incomplete, crude S/V, relaxation-model dependent |
| 6 | Quirk, Neil, Ackerman et al. 2003 MRM 50:493 (doi:10.1002/mrm.10565) | paper | A (tissue) | LEAD (abstract) | unknown | In vivo rat brain, extracellular relaxation agent, T1 resolution: intracellular fraction 81 +/- 8%, k_ie = 1.81 +/- 0.89 s^-1 (n=9), tau_i ~550 ms, imaged regionally | The best in-vivo-tissue residence-time estimate that does not use diffusion encoding. Caveats: depends on agent confined to ECS and T1 two-site assumptions; the agent changes tissue ADC/relaxation; full text not read |
| 7 | He, Raichle, Yablonskiy 2012 MRM, "Transmembrane dynamics of water exchange in human brain" (PMC6477684) | paper | A/D | VERIFIED-FULLTEXT* | OA | ASL + T2* in 8 humans, 3 T. Intraneuronal pre-exchange lifetime "several tens of seconds" (simulated 29 and 85 s); intraneuronal fraction 11 +/- 8% | Independent of dMRI but implies exchange 10-100x slower than DEXSY/NEXI-type values; ill-conditioned (authors say unstable), 2- vs 3-compartment not distinguishable. Shows the discrepancy among "independent" MRI-type references is itself an unresolved result |
| 8 | Bai, Springer, Plenz, Basser 2018 MRM (organotypic cortex, real-time fluorescence + NMR with gadoteridol), PMID 29106751 | paper | A/B | LEAD (search summaries only; PubMed blocked) | unknown | Perfused organotypic cultures; ouabain reduced steady-state exchange ~50% (active component) and raised intracellular volume | Mechanistic manipulation (pump block) with a non-diffusion readout; lineage continues to Williamson 2023/2025 (already in corpus). Pump block also changes cell volume, so it is a geometry+flux change, not a clean permeability change |
| 9 | Yao, Hrabetova, Nicholson, Manley 2008 J Neurosci 28:5460 (PMC2659334) | paper | C/B | VERIFIED-FULLTEXT* | OA | TMA+ in vivo cortex and slices: alpha 0.18 (WT) vs 0.23 (AQP4-/-) in vivo; 0.19 vs 0.23 slices; lambda 1.61 vs 1.62/1.64 (n=7/7 in vivo, 6/6 slices) | Key natural experiment: removing AQP4 (which lowers astrocyte Pf 2-3x in culture, Solenov 2004) simultaneously raises ECS volume fraction 21-28%. Permeability and geometry change together |
| 10 | Urushihata et al. 2021 Eur Radiol Exp 5:44, doi:10.1186/s41747-021-00244-y (PMC8494869) | paper | D | VERIFIED-FULLTEXT* | OA | 7 T, 6 WT vs 7 AQP4-KO mice, pMCAO, Delta 40/70/100 ms, delta 7 ms, b to 8000, exchange time ~2.5x longer in KO (p=0.006) | dMRI claims permeability change in KO. Authors admit no histology/ECS measurement; the KO ECS +28% (item 9) is a competing explanation; D_ex higher in WT unexpectedly |
| 11 | Wells/ASL AQP4 study, NeuroImage 2019 (multi-TE ASL exchange time, 452 +/- 90 vs 343 +/- 91 ms KO vs WT, +31%) | paper | A/D | LEAD (search snippet; URL discovery-pp.ucl.ac.uk/10065171) | OA (UCL) | Non-diffusion (ASL) exchange of labelled blood water | Independent of dMRI but measures blood-to-tissue water, not intra/extracellular exchange; author list not verified |
| 12 | Eriksson, Elbing, Soderman, Lindkvist-Petersson, Topgaard, Lasic 2017 PLoS ONE 12:e0177273, doi:10.1371/journal.pone.0177273 | paper | B | VERIFIED-FULLTEXT* | OA | Pichia, aqy1Δagp1Δ vs +hAQP1 at 0/20 C: tau_i 260 +/- 30 ms (20 C) vs 100 +/- 20 ms (0 C hAQP1); FEXSY + D-T2 | A clean genetic permeability switch with a diffusion+relaxation readout. No independent Pd, no A/V, no Pf reported; gradient/relaxation model not MC-validated |
| 13 | Breen-Norris et al. 2020 MRM, DEXSY yeast + MC, doi:10.1002/mrm.28207 (PMC7317745) | paper | B | LEAD (snippets) | OA (UCL) | 500 spheres, packing 0.62, crossing probability centred on 1 um/s; yeast phantom monotone with simulated index | Simulation-vs-phantom, no independent permeability |
| 14 | Tian, Li, Jiang, Xie, Gore, Xu, JMR 2016/17 (PMC5266627) | paper | A/B | VERIFIED-FULLTEXT* | OA | K562 fixed + saponin; CG kin 2.6 s^-1 untreated; FEXI AXR >> kin, ~40% overestimate in simulation; ~17 C; paper states no gold standard exists | Confirms that no independent reference is used even in the cell-phantom "validation" literature |
| 15 | Li, Fieremans, Novikov, Ge, Zhang 2022/23 MRM 89:1441 (PMC9892228) | paper | E | VERIFIED-FULLTEXT* | OA | FEXI vs DKI(t) ex vivo mouse brain, n=7: tau_ex 232 vs ~17 ms depending on fit; AXR not correlated with several 1/tau_ex variants | Cross-method inconsistency, no external truth |
| 16 | Lasic/Nilsson, "What Does FEXI Measure?" NMR Biomed 2022, arXiv:2202.00496 | paper | E | LEAD | OA | FEXI recovery pattern appears in substrates with no permeable membrane | Direct negative evidence for specificity of AXR |
| 17 | Zhang, Poirier-Quinot, Springer, Balschi 2011 Biophys J 101:2833 (PMC3297792) | paper | B | VERIFIED-FULLTEXT* | OA | Yeast, 9.4 T, Gd-DTPA T1 relaxography, 25 C: tau_i^-1 ~3.1 s^-1 aerobic; Pw ~9.2e-5 cm/s at ATP=0; V/A = r/3 with r=2.16 um from literature volume; ebselen, PMA1+/-; net water flux 4 orders below exchange | Shows exchange is partly active (H+-ATPase), so "passive membrane permeability" is the wrong reference quantity; Pd from tau needs external size |
| 18 | Aslund, Nowacka, Nilsson, Topgaard 2009 JMR 200:291, doi:10.1016/j.jmr.2009.07.015 | paper | B | LEAD | paywalled/unknown | Yeast FEXSY, +5 to +32 C | Temperature series for yeast |
| 19 | Pirkle, Ashley, Goldstein 1979 Biophys J 25:389, doi:10.1016/S0006-3495(79)85311-4 (PMC1328479) | paper | E | VERIFIED-FULLTEXT* (abstract only was returned) | OA | Erythrocytes, 1.7 mM Mn, CPMG: tau_a = 21.0 +/- 0.6 ms at 23 C, Ea 4.79 kcal; earlier high-Mn CPMG had 35-45% systematic error | Canonical Conlon-Outhred lesson: NMR-doping Pd depends on dopant concentration and fit model |
| 20 | Avilova & Volkov 2023 Membranes 13:567, doi:10.3390/membranes13060567 (PMC10304187) | review | E | VERIFIED-FULLTEXT* | OA | NMR water P: human RBC 3.3-4.7e-5 m/s (reanalysed, tau 9.8-14 ms) vs their 0.3-0.5e-5 m/s; yeast 1e-7 to 6e-6 m/s depending on strain/growth phase; says NMR and THO tracer agree after correcting rouleaux, model choice, storage | Range of "canonical" Pd across labs for one cell type spans ~10x |
| 21 | Nevis 1958 J Gen Physiol 41:927, doi:10.1085/jgp.41.5.927 | paper | E | LEAD (abstract) | OA | Squid axon THO Pd ~4e-4 cm/s (25 C), Pf/Pd 21 +/- 5; lobster nerve Pf/Pd ~20 +/- 7 | Nerve-fibre Pf/Pd >> 1 implies channel-mediated or unstirred-layer-confounded Pf/Pd |
| 22 | Kinney, Spacek, Bartol, Bajaj, Harris, Sejnowski 2013 J Comp Neurol 521:448 (PMC3540825) | paper+data | C | VERIFIED-FULLTEXT* | OA | Rat CA1 neuropil, 180 um3 serial EM; raw ECS 8%, ~11% after contour correction, set to 0.202 after 1.15x linear shrink correction; sheets 10-40 nm, tunnels 40-80 nm; geometric tortuosity 1.22-1.42; ECS split ~60% axons, 30% dendrites, 10% astrocytes; no S/V by cell type | The reconstructions embody an ECS fraction fixed by the physiology prior (0.20), i.e. circular for testing alpha. Data: mcell.cnl.salk.edu/models/hippocampusecs-2012-1 (named in paper; link not opened) |
| 23 | Sykova & Nicholson 2008 Physiol Rev, "Diffusion in brain extracellular space" (PMC2785730) | review | C | LEAD (snippets) | OA | Typical alpha ~0.2, lambda ~1.6 (TMA+); changes under osmotic challenge | Canonical ECS reference |
| 24 | Korogod, Petersen, Knott 2015 eLife 4:05793; Pallotto et al. 2015 eLife 4:08206 | papers | C | LEAD | OA | Chemical fixation loses ECS and shrinks neurites, enlarges glial fraction; cryo-fixation preserves larger ECS | Warns that EM S/V and glial fractions from standard datasets (H01, MICrONS) are fixation-biased |
| 25 | Tonnesen, Inavalli, Nagerl 2018 Cell (SUSHI); Nat Commun 2023 s41467-023-42055-2 (shadow imaging) | papers | C | LEAD (snippets; pages blocked) | OA | Live-tissue ECS imaging by STED/confocal/two-photon; in vivo volume fraction quantified in the 2023 paper (value not retrieved) | Optical, in-vivo ECS fraction independent of TMA and EM |
| 26 | Vorisek, Hajek, Tintera, Nicolay, Sykova 2002 MRM 48:994 | paper | C/D | LEAD | unknown | Stab-wound rat cortex: both TMA-ADC and MRI-ADC fell | Same-animal ECS iontophoresis vs ADC; no exchange readout |
| 27 | Solenov, Watanabe, Manley, Verkman 2004 Am J Physiol Cell 286:C426 | paper | E | LEAD | unknown | Primary astrocyte Pf by calcein quenching, AQP4-KO reduces Pf (title: sevenfold; later reviews say 2-3x at 37 C) | Numerical Pf not retrieved; the 7x vs 2-3x discrepancy itself needs checking |

Not found: any SRS (rather than CARS) measurement of H2O/D2O membrane exchange; any THO efflux half-time in brain slices
(only equilibration within ~2 min, Okamoto/Quastel-era, LEAD); any single-neuron Pd in tissue.

## 3. Dataset details

No candidate offers participant-level imaging-plus-independent-transport data. Verified (page opened) details only:
- Kinney 2013 data: paper states EM stack, contours and surfaces at mcell.cnl.salk.edu/models/hippocampusecs-2012-1 (not opened, LEAD).
- H01 (Shapson-Coe et al.): 1 mm3 human cortex, ~57,000 cells, 1.4 PB, Neuroglancer access; released segmentation is imperfect, ~100 cells proofread (LEAD, secondary).
- MICrONS cortical mm3: mouse, ~200,000 cells, 523 M synapses, meshes need CAVE access (LEAD). Neither reports ECS or per-cell S/V in a form I could verify; ECS is largely collapsed in aldehyde-fixed volumes (Korogod/Pallotto).
- Obata/Imaizumi CHO-AQP4 DWI data: availability unknown.

## 4. Critical assessment

Established (independent physical measurements exist for):
1. Pd and tau_i are the same quantity under a well-mixed, known-S/V assumption (Pd = V/(A tau), or r/3tau for a sphere). Both assumptions fail in practice: intracellular diffusion limits lifetime in large cells (Sehy: 39% bias), cytoplasm has a slow near-membrane layer (Potma), and V/A comes from literature volumes or sphere models in most papers (Zhang 2011, Yang 2017).
2. Pd (tracer, unidirectional) and Pf (osmotic, net flux) are different quantities; Pf/Pd = 1 for pure bilayer and >1 for channels (single-file theory gives about the pore water count, model-dependent, 4-12 in simulations; squid axon Pf/Pd ~21). Pd is unstirred-layer limited, Pf not (oocyte data). NMR/dMRI exchange, CARS and THO measure Pd-type quantities; calcein, stopped-flow, swelling measure Pf. AQP4-KO changes Pf 2-3x in cultured astrocytes (reported, LEAD), so any Pf-derived brain reference is not a one-way exchange rate.
3. Tracer water exchange across membranes is not always passive: yeast and neural tissue show an ATP-dependent component (Zhang 2011; Bai 2018 ~50% on ouabain). Exchange time is therefore state-dependent, which confounds "permeability" interpretation.
4. Brain-relevant numbers: tau_i ~0.57-0.75 s (cultured cells, 36.5 C), ~0.55 s (in vivo rat relaxography, sd 0.89 s^-1 on k, n=9), "tens of seconds" (human ASL-qBOLD, ill-conditioned). These span ~2 orders of magnitude and disagree with each other, so no consensus tissue reference exists.
5. ECS: alpha ~0.18-0.23, lambda ~1.6 by TMA, EM in aldehyde fixation 5-11%, EM after cryo or after shrink-correction ~20%; the "20%" in EM reconstructions is imposed, not measured.

Contested / missing:
- No brain-tissue one-way residence time independent of MRI and diffusion exists. Closest are relaxation-agent T1 methods (Quirk, Springer/Bai), which are themselves MRI, assume a confined agent and two-site fast mixing within compartments, and disagree with ASL.
- No published study measures, in the same tissue, MRI exchange, an optical/tracer exchange time and independent S/V/ECS together.
- The AQP4-KO literature already shows the confound in our central question: dMRI (and ASL) say exchange slows in KO; ECS fraction increases ~28% in KO; Pf drops 2-3x in culture; in slices KO barely changes swelling (reviewer-cited, LEAD). Urushihata 2021 did not measure ECS.
- Method-vs-method comparisons (Tian 2016/17, Li 2022, FEXI-measure paper) report cross-method disagreement and FEXI sensitivity to geometry without membranes; none has an external physical reference.

Already answered: the Obata/Ibata chain is the existing "DWI vs optical Pd" test, with the authors claiming agreement (LEAD); it needs full-text verification, especially whether the DWI exchange time was matched to CARS values on the same cells and whether geometry/size was controlled. "Does FEXI measure only membrane exchange?" is answered negatively in simulation.

Which references can legitimately anchor MRI k_io / AXR / t_ex, and assumptions:
- CARS H2O/D2O single-cell Pd: same physical quantity (one-way tracer flux), independent physics; requires per-cell S/V, well-mixed cytoplasm, temperature matching, and single cells or monolayers, not tissue. Best Tier A reference for cell phantoms.
- THO / D2O / isotope efflux: same quantity, requires stirring (unstirred layer), V/A, temperature; not available for intact brain at cell resolution.
- Relaxation (Gd/Mn T1 or T2) exchange: same compartment lifetime but still MRI; independent of diffusion encoding; requires agent confinement, fast intra-compartment mixing, known fractions.
- Stopped-flow / calcein Pf: different quantity (net osmotic flux); usable only with an independently measured Pf/Pd and unstirred-layer correction, and suffers from geometry (shape, S/V changes during swelling).
- ASL/17O: blood-to-tissue water, different compartment boundary.
- EM / SUSHI / TMA: constrain S/V, alpha, geometry, not transport, but they are the cleanest tests of forward-model geometry assumptions; EM must be corrected for fixation shrinkage and ECS loss.

Falsification handles: for the AQP4-CHO phantom, dMRI would be falsified if exchange time ratio (AQP4/control) differs from the CARS Pd ratio (here ~2.3x tau, 3.3x Pd) after per-cell size/S/V matching; for brain, a KO or inhibitor effect on dMRI exchange should disappear if ECS fraction (TMA/shadow) accounts for the signal change.

## 5. Download candidates (ranked by relevance)

1. Obata et al. 2018 Sci Rep, doi:10.1038/s41598-018-36264-9 (OA; Nature page cookie-redirects, try PMC or browser).
2. Ibata et al. 2011 Biophys J, doi:10.1016/j.bpj.2011.08.045, https://pmc.ncbi.nlm.nih.gov/articles/PMC3207164
3. Yao et al. 2008 J Neurosci, https://pmc.ncbi.nlm.nih.gov/articles/PMC2659334
4. Urushihata et al. 2021 Eur Radiol Exp, doi:10.1186/s41747-021-00244-y, https://pmc.ncbi.nlm.nih.gov/articles/PMC8494869/
5. Yang et al. 2017 MRM, doi:10.1002/mrm.26781, https://pmc.ncbi.nlm.nih.gov/articles/PMC5754269
6. Quirk et al. 2003 MRM 50:493, doi:10.1002/mrm.10565 (also bayes.wustl.edu/glb/Quirk2.pdf per search; not opened)
7. Bai, Springer, Plenz, Basser 2018 MRM (PMID 29106751)
8. Sehy et al. 2002 Biophys J 83:2856 (https://pmc.ncbi.nlm.nih.gov/articles/PMC1302369)
9. Potma et al. 2001 PNAS, https://pmc.ncbi.nlm.nih.gov/articles/PMC29299
10. Eriksson et al. 2017 PLoS ONE, https://pmc.ncbi.nlm.nih.gov/articles/PMC5426672
11. Zhang et al. 2011 Biophys J, https://pmc.ncbi.nlm.nih.gov/articles/PMC3297792
12. He, Raichle, Yablonskiy 2012 MRM, https://pmc.ncbi.nlm.nih.gov/articles/PMC6477684
13. Kinney et al. 2013 J Comp Neurol, https://pmc.ncbi.nlm.nih.gov/articles/PMC3540825
14. Korogod 2015 and Pallotto 2015 eLife (https://elifesciences.org/articles/05793, /08206)
15. Tonnesen 2018 Cell and Nat Commun 2023 shadow imaging (doi:10.1038/s41467-023-42055-2)
16. Tian et al. JMR (PMC5266627); Li et al. MRM (PMC9892228); What Does FEXI Measure (arXiv 2202.00496)
17. Avilova & Volkov 2023 (PMC10304187); Pirkle 1979 (PMC1328479); Nevis 1958; Solenov 2004; Imaizumi 2022 (PMC9017930)
18. Not found but worth a targeted search: Jourdain/Marquet digital holographic microscopy water fluxes in neurons; Breen-Norris 2019 thesis (UCL discovery) for yeast DEXSY.

## 6. Most important finding

The only existing study structure that pairs an MRI exchange estimate with an independent optical water-exchange measurement is the Obata/Ibata/Imaizumi AQP4-CHO/HeLa chain (DWI at 7 T vs CARS H2O/D2O single-cell Pd, per-cell S/V), and it is an in-vitro two-cell-line comparison I could not verify at full text. In brain, no measurement of one-way water residence time independent of MRI exists, and the one natural experiment (AQP4 knockout) changes astrocyte Pf, ECS volume fraction (+21-28% by TMA) and dMRI exchange time simultaneously, so the dMRI-claimed slowing in KO mice cannot be attributed to permeability. The most defensible independent anchors are therefore CARS/optical Pd in controlled cell phantoms with measured per-cell S/V, and TMA/shadow-imaging ECS and EM S/V as geometry constraints, with the Pd versus Pf versus active-cycling distinctions made explicit.
