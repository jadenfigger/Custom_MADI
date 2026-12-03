# L3: Biological meaning of k_io (active water cycling vs passive permeability) and the MADI literature

Prepared 2026-11-12 from web sources only. No repository files were read or modified.
Reading modes: [full text] = fetched main text; [HTML full text] = same; [abstract only] = abstract or landing page; [snippet] = search snippet only. Fetch limits are noted where the fetched page was truncated. Items marked UNVERIFIED could not be checked against a primary source.

Note on fetch artefacts: the WebFetch tool auto-saved one binary PDF (bioRxiv 2022.09.23.483116) into the repository's project-data folder under `C:\Users\jaden\.claude\projects\...\tool-results\`. It is outside the repository tree, but it should be deleted if unwanted.

---

## 1. MADI literature

### 1.1 Springer CS Jr et al., MADI I and II (NMR Biomed 2023;36(1))

| Item | Source detail | Reading mode |
|---|---|---|
| MADI I: "Metabolic activity diffusion imaging (MADI): I. Metabolic, cytometric modeling and simulations" | NMR Biomed 2023;36(1):e4781. DOI 10.1002/nbm.4781. PMID 35654608. Not in PMC. | [abstract only] (Europe PMC, PubMed index) |
| MADI II: "Metabolic activity diffusion imaging (MADI): II. Noninvasive, high-resolution human brain mapping of sodium pump flux and cell metrics" | NMR Biomed 2023;36(1):e4782. DOI 10.1002/nbm.4782. PMID 35654761. Authors "Springer CS, Baker EM, Li X, et al." Electronic publication July 2022, print January 2023. Not in PMC. | [abstract only]. Wiley full text returned HTTP 403. |
| Neil JJ, Ackerman JJH, "MADI: A new paradigm" (editorial) | NMR Biomed 2023. DOI 10.1002/nbm.4841. PMID 36324219. Not open access. | [abstract/index only]. Text not retrieved. |

**MADI II as reported in the abstract (via Europe PMC/PubMed):**
- Simulated diffusion decays are matched pixel by pixel to a library, to map cell volume, cell density and water efflux in the awake human brain.
- Grey matter has larger cells than white matter; white matter has higher cell density.
- Grey-matter metabolic maps correlate with resting FDG-PET glucose consumption, at higher resolution and without a tracer or pharmacokinetic model.
- Preliminary human prostate data are included.

**MADI II human numerical values and acquisition: UNVERIFIED.** The full text was not accessible. The values given in the assignment brief (cortex k_io ~6.6 s^-1, V ~5 pL) and the search-snippet claim of a white-matter median k_io of 22 s^-1 (from an AI-generated search summary, not the paper) could not be confirmed. The b-values, diffusion times, scanner and fit details for the human study are also unverified. Treat the brief's numbers as the researcher's own reading of the paper, to be checked against the PDF.

**MADI I and II as cited by the group:** the 2023 pair is the only peer-reviewed description of the human method that I could locate. I found no full text for MADI I.

### 1.2 Schlegel JW et al., rat glioma (NMR Biomed 2026;39(3):e70232) [full text, truncated at 100k of 136k characters]

Source: PMC12859530 (open access, CC BY). DOI 10.1002/nbm.70232. PMID 41618642. Online 30 January 2026. Authors include Springer and Pike (per search snippet).

**Acquisition**
- Bruker Biospec 11.75 T. 72 mm volume transmit, homebuilt surface receive coil.
- Spin-echo DWI (no EPI, "equipment limitations"). FOV 20 mm², 0.312 mm in-plane, 1.5 mm slices, 10 coronal slices. TR 2.5 s, TE 36.7 ms.
- Diffusion timing δ/Δ = 7/25 ms, one direction (Y).
- b-values 18, 113, 513, 1013, 2013, 3013, 4513, 6013 s/mm²; high b repeated (2013×2, 3013×4, 4513×8, 6013×12). Total 80 min.
- Fitting: in-house MADI software, voxel-wise match to a simulated library over k_io, V, ρ. Bounds: ρ 0.044×10⁵–580×10⁵ cells/µL; V 1.13×10⁻²–2.1×10² pL; k_io 0–130 s^-1; v_i 0.5–0.994. ADC from two-point at b = 1013.
- Model: Voronoi cells with three variables (V, ρ, k_io); the authors call this a simplification needed for robust matching.

**Reported values (Table 1, mean ± SE; untreated tumour n = 11; contralateral mirror ROI)**

| Parameter | Tumour | Contralateral |
|---|---|---|
| ρ (10⁵ cells/µL) | 27.5 ± 4.0 (p < 0.001 vs contralateral) | 10.4 ± 1.8 |
| V (pL/cell) | 0.46 ± 0.11 | 2.00 ± 0.71 |
| k_io (s^-1) | 40.7 ± 2.9 | 34.9 ± 5.9 (tumour not significantly different) |
| k_io·V (pL/s/cell) | 10.5 ± 0.6 (p < 0.001) | 21.7 ± 1.4 |
| k_io·V·ρ (pL/s/µL tissue, ×10⁶) | 36.0 ± 2.6 | 30.8 ± 5.2 |

Note: the rat contralateral k_io (~35 s^-1) is in the same range as the researcher's GM fits (35–63 s^-1), and well above MADI II's cortical value as reported in the brief (~6.6 s^-1). That discrepancy is a point the researcher should reconcile.

**Histology validation**
- Hoechst 34580 nuclear staining; 3D confocal stacks (20 µm Z, 0.19 µm steps, 40×/1.4 NA); Cellpose 2.0 and Arivis segmentation. Nuclear density corrected for 9% shrinkage.
- Sample: 5 rats (2 untreated, 3 treated), MADI ρ from the best-matched slice.
- Regression slope 1.73, intercept 6.1, R² = 0.40, p = 0.011. Pearson r not reported (R² = 0.40 implies |r| ≈ 0.63; this is my inference).
- Validation covers ρ only. No histological check of V or k_io was reported.
- The authors write: "A possible explanation is a method-related bias in MADI ρ calculation."

**Stated limitations (authors)**
- No EPI; long-averaged spin-echo DWI; low SNR at high b; motion artefacts.
- One diffusion direction only. Using three directions changed ADC by 18.1% and k_io·V by 16.9% (per authors' estimate).
- 0–10% of voxels outside the physiological range; medians used.
- Small n (11 untreated, 5 treated, 5 histology). Treatment did not change tumour MADI parameters, ADC or SUVmax.
- Regional heterogeneity and small ROIs affect histology comparison.
- Exclusions: one tumour rat (necrosis), one treated rat euthanised early.

**Inference:** the tumour result (V falls 4-fold, ρ rises 2.6-fold, k_io unchanged) is driven by the ρ–V trade-off. The researcher's finding that the two-Δ gain lies along ln(ρ/V) is therefore directly relevant to how this group's V and ρ should be read.

### 1.3 Other MADI papers and abstracts 2023–2026

- **Springer/Pike/Barbara 2024 bioRxiv "A Futile Cycle?"** [snippet only] argues that Na⁺/K⁺-pump-linked water cycling is regulated rather than waste, and uses a barochemical free-energy argument (literature intracellular pressure and stoichiometry). Journal publication not verified.
- **ISMRM 2023 abstract 3924 and 5177 (Springer et al.)**: MADI method and "Does MADI detect temporal brain metabolic activity changes?" [snippet; results not seen].
- **OHSU 2025 thesis, "Evaluation of Metabolic Activity Diffusion Imaging in Resected Human Gliomas"** (digitalcollections.ohsu.edu, record 44662). [Could not read: HTTP 403.] This is potentially the only human histology-type comparison. UNVERIFIED.
- No 2024–2026 peer-reviewed MADI paper other than Schlegel 2026 was found.

---

## 2. Active water cycling background (Springer/Basser/Plenz line)

- **Zhang Y, Poirier-Quinot M, Springer CS Jr, Balschi JA. "Active trans-plasma membrane water cycling in yeast is revealed by NMR." Biophys J 2011;101(11):2833–2842. doi 10.1016/j.bpj.2011.10.035.** [snippet] Concerns yeast plasma-membrane H⁺-ATPase (ebselen and reduced-ATPase strain reduce τi⁻¹), not Na⁺/K⁺-ATPase.
- **Springer CS et al. 2018 J Magn Reson 291:110–126. doi 10.1016/j.jmr.2018.02.018.** [abstract/index only] Proposes ¹H₂O MR with diffusion-weighted Monte Carlo analysis to estimate cell density, volume and NKA-linked efflux; initial work used Gd agents. This is the methodological precursor of MADI.
- **Bai R, Springer CS Jr, Plenz D, Basser PJ. "Fast, Na⁺/K⁺ pump driven, steady-state transcytolemmal water exchange in neuronal tissue: a study of rat brain cortical cultures." MRM 2018;79(6):3207–3217. doi 10.1002/mrm.26980.** [abstract/snippet] Perfused organotypic cortical cultures, gadoteridol. Abstract: pump-related and passive pathways both contribute; the active pathway "may account for half of the basal homeostatic water flux". Snippet reports ouabain at 1 mM in perfusate; not confirmed in full text.
- **Bai R, Springer CS Jr, Plenz D, Basser PJ. "Brain active transmembrane water cycling measured by MR is associated with neuronal activity." MRM 2019;81(2):1280–1295. doi 10.1002/mrm.27473.** [HTML full text, first 100k of 111k characters] Organotypic cortical cultures, 35 °C incubation; saturation recovery with 21 recovery times, gadoteridol 5 mM; two-site exchange gives k_io and p_i. No ouabain in this paper (cited from ref. 20). Results: basal k_io ≈ 2.05 s^-1 (TTX group) and 2.19 s^-1 (AP5/DNQX group); TTX cut k_io by 63% (to 0.75 s^-1, p = 0.03); AP5+DNQX cut it by 71% (to 0.64, p = 8×10⁻³); 30 mM K⁺ raised p_i 67%; kainate raised p_i 95%; picrotoxin had no significant k_io effect. Across 132 cultures, Pearson R = 0.23 (p = 0.007) between k_io and neuronal ΔF/F₀ (R = 0.43 when ΔF/F₀ < 3.2%). Michaelis–Menten fit gave k_io(a)max = 4.5 s^-1, K_M = 4.5 mM. The authors say the NKA component may be about half of basal exchange (citing earlier work). Stated limitations: low SNR and large error bars; no vasculature; gadolinium not usable in humans; the NKA-driven split depends on constant H₂O_i and stoichiometry assumptions; a nonlinear fluorescence-to-k_io mismatch that is unresolved.
- **Li X, Mangia S, Lee J-H, Bai R, Springer CS Jr. "NMR shutter-speed elucidates apparent population inversion of ¹H₂O signals due to active transmembrane water cycling." MRM 2019;82(1):411–424. doi 10.1002/mrm.27725.** [HTML full text, 99.5k of 101k characters] Theory only (Bloch–McConnell–Woessner two-site; r1o = 3.8 s^-1 mM^-1; 0–4 mM CA). Representative inputs: p_i = 0.8, k_io = 1 s^-1 (τ_i ≈ 1 s), 37 °C, from a murine breast-tumour xenograft. The paper says k_io falls with ouabain (no magnitude), and is non-monotonic in [K⁺]o (rises at low, falls at depolarising levels). Hypoxia raises k_io; O₂→N₂ switch lowers it in yeast (no values). Limitations: avascular model; k = 0 or ∞ assumptions both introduce error.
- **Rooney WD, Li X, Sammi MK, Bourdette DN, Neuwelt EA, Springer CS Jr. "Mapping human brain capillary water lifetime: high-resolution metabolic neuroimaging." NMR Biomed 2015;28(6):607–623. doi 10.1002/nbm.3294.** [HTML, 100k of 171k characters] Capillary water lifetime, not MADI. Cites rat ROI k_io 1.8 s^-1 (ICV CA); breast carcinoma k_io > 2.0 s^-1; prostate > 2.5 s^-1. Ouabain applied to striatum lowered ADC ~40% within 15 min. Hypothesis that k_io reflects P-type ATPase turnover, with ~10¹² water molecules per cell per second cycled (their estimate).
- **Shutter-speed DCE (Springer et al. 2014)** is cited by secondary sources as mapping τ_i in breast tumours; not fetched.

---

## 3. Opposing evidence: Williamson, Ravin, Cai, Rey, Basser (Basser group)

### 3.1 The three papers and how the position changed

| Paper | Status | System and conditions | Central claim | Quantitative results |
|---|---|---|---|---|
| Williamson NH et al. "Magnetic resonance measurements of cellular and sub-cellular membrane structures in live and fixed neural tissue." eLife 2019;8:e51101 | Published | Live and fixed ex vivo neonatal mouse spinal cord, low-field DEXSY-type | Membrane structure and exchange distinguish live from fixed | Snippet: fitted non-exchanging rates 110±100, 230±170, 130±100 s^-1 (not exchange rates) |
| Williamson NH, Ravin R, Cai TX, Falgairolle M, O'Donovan MJ, Basser PJ. "Water exchange rates measure active transport and homeostasis in neural tissue." PNAS Nexus 2023;2(3):pgad056 (27 Feb 2023). bioRxiv 10.1101/2022.09.23.483116 | Published; **argues active** | Ex vivo neonatal mouse spinal cord, 25 °C baseline; ouabain; fixation; temperature 7–35 °C; OGD | Normal k = 140±16 s^-1 (n = 27); fixed 87±10 (n = 6); ouabain 36±11 (n = 3), −71±8%; 70 min OGD 45±7 (n = 9); E_a live 36±7 kJ/mol vs fixed 21±8 kJ/mol (P = 0.005); highest value 228±72 s^-1 at 35 °C. **States "approximately 30% passive and 70% active"**, from untreated vs ouabain comparison assuming zero active exchange under ouabain. | [full text, first 100k of 247k characters] |
| Williamson NH, Ravin R, Cai TX, Rey JA, Basser PJ. "Hydrophysiology NMR reveals mechanisms of steady-state water exchange in neural tissue." bioRxiv 10.1101/2024.12.12.628254 (posted 13 Dec 2024) | Preprint; not journal-published as far as found | Viable ex vivo neonatal mouse spinal cord (gray matter keyword); temperature not stated in text fetched | **Exchange "is not active but is linked to tonicity maintained by active transport"**; "active water cycling is not a major component"; "passive water transport (i.e., diffusive permeability) can entirely explain" the indirect link. Multisite model. | Normal k = 131±19 s^-1 (Results, 25 °C); 140–170 in discussion. Ouabain: 2 µM 43.8±6.8; 10 µM 35.2±6.0; 100 µM 35.6±8.2 s^-1; average −72±7%. Ouabain + 100 mOsm sucrose: k +233±68% (vs ouabain alone); normal + sucrose +14±25% (NS). 0 NaCl / 257 mM sucrose: +27±24%. E_a: normal 42.6±6.4; ouabain 25.2±0.8; ouabain+sucrose 38.5±1.6 kJ/mol. Model: transmembrane E_a 52 kJ/mol, geometric 22 kJ/mol; transmembrane ~100 s^-1 ("fast"), geometric ≥40 s^-1. Ouabain-treated tissue predicted to need +90 mOsm to recover k. |
| Williamson NH, Ravin R, Cai TX, Rey JA, Basser PJ. "MR hydrophysiology reveals multiple exchange pathways in neural tissue." ISMRM 2025 abstract #0134 (archive.ismrm.org/2025/0134.html) | Abstract [abstract only] | Live ex vivo neural tissue | Same conclusion; three-site (multisite) model; "most transmembrane water exchange in gray matter appears to occur through lipid bilayers". No numbers. | — |
| Companion bioRxiv 10.1101/2025.05.27.655493 (three-site model) | **Not retrieved** | — | — | — |
| Magn Reson Lett 2026 publication of the three-site model | **Not found** (a Mendeley dataset, DOI 10.17632/rv3jmhb7wz.1, dated 14 April 2025, has the 2024 preprint's title; a NICHD-hosted "Williamson_hydro_2025" PDF exists) | — | — | — |

**Title discrepancy:** the brief gives the 2024 preprint title as "Steady-state water exchange in neural tissue is primarily passive and through the phospholipid bilayer." The bioRxiv v1 page I fetched carries the title "Hydrophysiology NMR reveals mechanisms of steady-state water exchange in neural tissue." The brief's title may belong to a later version or a different preprint. Check the bioRxiv version history before citing.

**How the group's position changed (verified in text):**
- 2023 (PNAS Nexus): exchange is majority active, "approximately 30% passive and 70% active", with live E_a > fixed E_a read as evidence of active exchange.
- 2024 preprint and 2025 abstract: the same ouabain effect (−71% in 2023; −72% in 2024) is now read as indirect, mediated by tonicity. The text states "Previous studies have used the strong effect of ouabain on exchange rate as evidence for active water cycling" and then argues against that reading, with "active water cycling is not a major component."
- The observed ouabain effect size did not change. The dispute is over interpretation, which the group's own osmolyte experiment was designed to test.
- Basser is a co-author on Bai 2018/2019 (active camp) and on Williamson 2023–2025 (passive camp). The change of position occurred within the same group.

### 3.2 Other opposing or adjacent work

- **Jelescu IO et al. "Neurite Exchange Imaging (NEXI)." NeuroImage 2022;256:119277. doi 10.1016/j.neuroimage.2022.119277.** [HTML, 100k of 189k characters] Rat in vivo cortex t_ex 21±4 ms, hippocampus 16±3 ms (K(t) fit); dataset estimates 30–60 ms (cortex), 25–65 ms (hippocampus); P ≈ 2.1–33×10⁻³ µm/ms. Ex vivo comparison values 3–5 ms (Olesen) and 4–6 ms (Jelescu/Uhl). Makes no claim about activity or pumps.
- **Yang DM et al. "Intracellular water preexchange lifetime in neurons and astrocytes." MRM 2018;79:1616–1627. doi 10.1002/mrm.26781.** [snippet] Neuronal τ_i 0.75±0.05 s, astrocytic 0.57±0.03 s (normal cultures). OGD lowers τ_i within 30 min, more in astrocytes. Uses thin-slice selection to suppress extracellular signal.
- **Quirk JD et al. "Equilibrium water exchange between the intra- and extracellular spaces of rat brain." MRM 2003;50:493–499. doi 10.1002/mrm.10565.** [snippet] τ_i ≈ 550 ms in vivo; intracellular fraction 81±8%; k_io 1.81±0.89 s^-1 (N = 9). Gd-DTPA infused intracerebroventricularly.
- **Shepherd TM et al. (ISMRM 2004 abstract, 002340).** [snippet] Rat cortical slices, Gd-based two-pool model: τ_i 47±2 ms (n = 7 slices); analytic model 46±4 ms.
- **Thelwall PE et al. (ISMRM 2006 abstract 1617).** [snippet] Alternative methods differ: ~505 ms vs 75±26 ms. Argues Gd-DTPA must exceed ~8 mM for the exchange regime to be determinable; concentrations below 5 mM were insufficient. Reports fixation (4% PFA) alters residence times.
- **Organotypic Gd measurement (Bai ISMRM 2017 abstract 0203).** [snippet] τ_i ≈ 465±276 ms, described as close to Quirk.
- **Brains-on-beads perfused preparation (ISMRM 2010, 2744).** [snippet] τ_i ~30–40 ms for neurons and astrocytes; authors could not explain the gap to 550 ms.
- **Fritz & Swift 1967 (frog sciatic nerve, cited by Williamson 2024):** k = 6.8 s^-1, E_a 46 kJ/mol.
- **FEXI axial exchange rate (AXR), human white matter.** NeuroImage 2022 [abstract]: mean AXR ≈ 0.77 s^-1 with gradients perpendicular to fibres vs ≈ 0.33 s^-1 parallel, at 3 T. ISMRM 2024 (2405) [abstract]: AXR correlates with DKI(t) 1/τ_ex only in axial WM. Johns Hopkins record [abstract]: trace-weighted AXR sits near or below water R1 at 3 T. **Grey-matter AXR values: UNVERIFIED** (only a 2014 test-retest abstract describes deep GM as lower than WM, AXR CoV ~10× ADC).
- **Low-field DEXSY, ex vivo mouse spinal cord (Cai et al., ISMRM 2023).** [snippet] Bimodal exchange-time distribution; only the faster peak reduced under ouabain. Numbers unverified.
- **"Springer 2018" group vs Williamson 2019 eLife.** These use different systems and observables; not directly comparable.

---

## 4. Q1: Intracellular residence time / exchange rate in brain grey matter across methods

Conversions: τ = 1/k (ms). Where a paper reports a residence time, that value is used directly and k derived. These are different observables; the table records what each paper defines, not a single quantity.

| Method and source | Definition reported | Tissue, species, temperature | Value | Derived k (s^-1) | Observation window / regime | Read |
|---|---|---|---|---|---|---|
| Low-field exchange NMR (DEXSY-type), Williamson 2023 PNAS Nexus | Exchange rate constant k (two-site / exchange-time) | Ex vivo neonatal mouse spinal cord, normal (25 °C baseline) | 140±16 s^-1 (τ ≈ 7 ms) | 140 | ms mixing times; no CA | [full text, partial] |
| Williamson 2024 bioRxiv | Same | Same | 131±19 s^-1 (τ ≈ 8 ms); 40 s^-1 with ouabain (τ ≈ 25 ms) | 131 / 40 | Same | [HTML, partial] |
| MADI, Springer 2023 I/II (human) | k_io, steady-state cellular efflux | Human brain, 3 T (acquisition unverified) | Cortex ~6.6 s^-1 (τ ≈ 150 ms); WM 22 s^-1 (τ ≈ 45 ms, snippet); researcher's GM fit 35–63 s^-1 (τ ≈ 16–29 ms) | 6.6–63 | Diffusion decay, Δ-dependent | [abstract]; values UNVERIFIED |
| MADI, Schlegel 2026 (rat, 11.75 T) | k_io, model-based | Rat RG2 glioma, contralateral brain; 37 °C in vivo (inferred) | Contralateral 34.9±5.9 s^-1 (τ ≈ 29 ms); tumour 40.7±2.9 (τ ≈ 25 ms) | 34.9 / 40.7 | δ/Δ = 7/25 ms; one direction | [full text] |
| Gd relaxometry, Bai 2019 (organotypic cortex, 35 °C) | Two-site k_io | Rat cortical culture | Basal 2.05–2.19 s^-1 (τ ≈ 0.46–0.49 s) | 2.1 | Saturation-recovery, gadoteridol 5 mM | [HTML full text] |
| Gd relaxometry, Bai ISMRM 2017 | τ_i | Organotypic culture | 465±276 ms | ~2.2 | Gd | [snippet] |
| Gd relaxometry, Quirk 2003 | τ_i (k_io 1.81±0.89) | Rat brain in vivo, 37 °C | ~550 ms | 1.8 | Gd-DTPA ICV; slow regime | [snippet] |
| Gd relaxometry, Rooney 2015 (review) | k_io from ROI | Rat brain, ICV CA | 1.8 s^-1 (τ ≈ 0.55 s) | 1.8 | ICV Gd | [HTML, partial] |
| Gd two-pool diffusion, Shepherd 2004 | τ_i | Rat cortical slices | 47±2 ms (analytic 46±4 ms) | ~21 | Gd-DTPA-BPA; slices | [snippet] |
| Gd-based alternative method, Thelwall 2006 | τ_i (two methods) | Rat brain | ~505 ms vs 75±26 ms | 2.0 / 13 | Gd; concentration-limited | [snippet] |
| Gd-free intracellular T1, Yang 2018 | τ_i | Rat neurons / astrocytes, cultures | 0.75±0.05 s (neurons); 0.57±0.03 s (astrocytes) | 1.3 / 1.8 | Thin-slice extracellular suppression | [snippet] |
| Perfused beads, ISMRM 2010 | τ_i | Rat neurons / astrocytes | 30–40 ms | 25–33 | Not verified | [snippet] |
| Theory (Li 2019 MRM) | Representative k_io input | Murine tumour model, 37 °C | k_io = 1 s^-1 (τ ≈ 1 s) | 1 | Model | [HTML full text] |
| NEXI, Jelescu 2022 | Exchange time t_ex (neurite↔extracellular); not the same observable | Rat in vivo cortex / hippocampus | 21±4 ms / 16±3 ms; dataset 30–60 ms | 16–60 (t_ex-based, not k_io) | Diffusion times 10–45 ms | [HTML, partial] |
| FEXI AXR, human WM (NeuroImage 2022) | Axial exchange rate | Human WM, 3 T | ~0.77 s^-1 (perpendicular); ~0.33 s^-1 (parallel) | 0.33–0.77 | Diffusion-exchange; myelin-dominated | [abstract] |
| FEXI AXR, human GM | — | — | UNVERIFIED | — | — | — |

**Spread:** about 2.5 decades in exchange rate, from ~0.3 s^-1 (FEXI white matter) and ~1–2 s^-1 (Gd relaxometry, Yang, Li) to ~130–140 s^-1 (ex vivo, low-field). In residence-time terms, from ~7 ms to ~3 s. The brain-grey-matter values alone span roughly 16 ms (researcher's fits) to ~1 s (Gd, Yang), i.e. about 1.5 decades, and the ex vivo spinal-cord values are about 1 decade faster again.

**Leading explanations for the spread (my synthesis; the sources support some but not all of these):**
1. **Observation window and exchange regime.** Relaxometry and shutter-speed methods are sensitive only when the exchange time is comparable to the relaxation time (Thelwall 2006: CA must exceed ~8 mM in vivo; Li 2019: LSSL conditions rarely reached clinically). Diffusion-exchange methods (DEXSY, FEXI, MADI) probe ms-to-tens-of-ms windows. Diffusion time dependence (MADI kurtosis change between Δ = 19 and 49 ms, per the researcher's audit) implies a Δ-dependent apparent k.
2. **Tissue state and temperature.** Ex vivo spinal cord at 25 °C vs in vivo at 37 °C; Williamson's E_a 36–43 kJ/mol predicts a substantial temperature effect; viability rundown is reported at 35 °C.
3. **Contrast-agent perturbation.** Gd-based methods change the extracellular relaxation and may change exchange (Bai 2019 used 5 mM; Quirk used ICV infusion).
4. **Model definitions.** Two-site k_io vs three-site or multisite models (transmembrane ~100 s^-1 plus geometric ~40 s^-1 in Williamson 2024). Geometric (ECS-geometry) exchange is absent from two-compartment models; this affects what "k_io" means.
5. **Myelin and white matter.** FEXI AXR and some DEXSY values are dominated by myelin water; grey-matter values should not be compared directly with WM.
6. **Fixation.** Fixed tissue shows lower k (87 vs 140 s^-1, Williamson 2023), and Thelwall reports PFA alters residence times.
7. **Estimator bias and identifiability.** Two-pool fits are "artificially indeterminate" when the fast component is poorly detected (Li 2019). The researcher's audit identifies a degenerate ridge in single-Δ MADI.
8. **Species, age and preparation.** Neonatal mouse, rat culture, adult rat, human; neonatal tissue may have different pump density.

---

## 5. Q2: State of the active-vs-passive dispute

**Active camp (Springer, Pike, Barbara; Bai/Li/Zhang; Basser in earlier papers).** k_io reflects Na⁺/K⁺-ATPase-driven water cycling. Evidence: ouabain and TTX/AP5+DNQX reduce k (−63% to −72%); k correlates weakly with neuronal activity (R = 0.23); K⁺ titration gives Michaelis–Menten behaviour; temperature and metabolic coupling (Ea higher in live than fixed tissue, per 2023); FDG-PET correlation (MADI II, abstract). Springer 2024 preprint argues the cycling is regulated.

**Passive camp (Williamson, Ravin, Cai, Rey, Basser, 2024–2025).** Exchange is governed by tonicity. Ouabain lowers k by reducing tonicity (the pump maintains osmolyte gradient); adding 100 mOsm sucrose restores k by +233% in ouabain-treated tissue but does nothing to normal tissue (+14%, NS). The transmembrane pathway has E_a 52 kJ/mol and does not require ions, so the lipid bilayer is the likely route.

**Decisive experiments each camp would accept (my inference; neither camp has published a joint protocol):**
- *Active camp:* an NKA inhibition that reduces k with tonicity independently clamped (e.g., osmolality measured and held, with ECS volume fraction measured), plus an independent measure of pump flux (⁸⁶Rb or ²²Na uptake, ATP turnover) that tracks k across conditions. Also a k–activity relation that survives tonicity matching.
- *Passive camp:* demonstrate that k varies with membrane permeability (aquaporin or lipid-composition manipulation, or temperature with ion-free pathway) with pump blocked and tonicity held; or show that the ouabain effect vanishes when ECS volume and osmolality are controlled across conditions.
- *Both:* a measurement of k that is independent of contrast agent and of the two-site assumption, reproduced in the same preparation, with the same ouabain protocol.

**Perturbations used so far (source; reported effect):**
- **Ouabain (Na⁺/K⁺-ATPase):** Bai 2018 (1 mM perfusion, snippet); Williamson 2023 (−71±8%, n = 3); Williamson 2024 (2–100 µM, −72±7%); Rooney 2015 (ADC −40% striatum); Li 2019 (qualitative decrease).
- **TTX and AP5+DNQX (activity):** Bai 2019 (k_io −63% and −71%).
- **Extracellular K⁺:** Bai 2019 titration 1–6.3 mM and 30 mM (p_i +67%); Li 2019 non-monotonic dependence.
- **Kainate, picrotoxin:** Bai 2019.
- **Temperature:** Williamson 2023 (7–35 °C; 228±72 s^-1 at 35 °C; E_a live 36 vs fixed 21 kJ/mol). Williamson 2024 (E_a with and without ouabain). Ouabain-treated E_a 25.2 kJ/mol.
- **Osmolarity / tonicity:** Williamson 2024 (100 mOsm sucrose; 257 mM sucrose in 0 NaCl; recovery model). Active camp has not, to my knowledge, published an osmolarity-matched ouabain control.
- **Fixation:** Williamson 2023 (fixed k 87±10). Thelwall 2006 (PFA alters τ_i).
- **Anoxia / OGD:** Williamson 2023 (70 min OGD, k 45±7 s^-1); Yang 2018 (τ_i falls within 30 min OGD). Li 2019 cites hypoxia raising k_io (no values).
- **KCl depolarisation:** Li 2019 (non-monotonic); Bai 2019 (30 mM K⁺).
- **Azide:** UNVERIFIED. Not found in any source I could read; the brief mentions it but I could not confirm an azide experiment.
- **Apoptosis:** Rooney 2015 cites increased k_io in apoptotic cells (no value).

---

## 6. Q3: Independent replication and histology validation of MADI

- **Independent replication outside Springer/OHSU:** none found. One search (MADI + sodium pump + validation + 2024–2026) returned only OHSU/Springer work and no critique. The Williamson group's 2024–2025 papers do not mention MADI (checked in the 2024 preprint text fetched). Springer 2024 "A Futile Cycle?" is by the same group. **Count: 0 independent replications found.** Absence in this search does not prove none exists.
- **Histology validation of MADI-derived cell density:** one study (Schlegel 2026): 5 rats, n = 5 histology samples, regression slope 1.73, R² = 0.40, p = 0.011 (MADI ρ vs confocal nuclear density after 9% shrinkage correction). The authors flag a possible method-related bias in MADI ρ. Authors are the same group (Springer, Pike co-authors).
- **Histology validation of V and k_io:** none found in the literature I could access. The Schlegel paper compares only ρ.
- **Clinical or human histology:** OHSU 2025 thesis on resected human gliomas (not accessible; 403). UNVERIFIED.
- **Correlation with FDG-PET (human brain, MADI II):** described qualitatively in the abstract ("correlation in gray matter"); coefficient and n not verified.
- **Summary:** 0 independent replications; 1 small histology comparison for ρ (R² 0.40, n = 5, rats, same group); 0 histology comparisons for V or k_io; human correlation with FDG-PET reported qualitatively.

---

## 7. Items not confirmed

- MADI II human numerical values (k_io, ρ, V by tissue type) and acquisition: not accessed.
- MADI I full text: not accessed.
- OHSU 2025 thesis on resected glioma: not accessed (403).
- Williamson 2025 three-site bioRxiv (10.1101/2025.05.27.655493): not retrieved.
- Magn Reson Lett 2026 publication: not found.
- Springer 2024 "A Futile Cycle?" journal status: not verified.
- Azide perturbation results: not found.
- FEXI gray-matter AXR values: not found.
- DEXSY human brain values: not found; ex vivo values unverified.
- Yang 2018, Springer 2018 JMR, Bai 2018, Zhang 2011, Shepherd 2004, Thelwall 2006, Quirk 2003: abstract or snippet only.
- Schlegel 2026 full text: read to 100k of 136k characters; the remaining section (discussion, possibly further limitations) was not read.
- Williamson 2023 PNAS Nexus: read to 100k of 247k characters; the limitations section lies in the unread portion.
- Williamson 2024 bioRxiv: read to 100k of 213k characters.
