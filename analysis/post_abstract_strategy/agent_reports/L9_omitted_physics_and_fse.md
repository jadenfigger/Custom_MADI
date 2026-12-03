# L9: Omitted physics (compartment diffusivities, neurites in GM, relaxation) and diffusion-weighted FSE

Assignment source: shared brief (scratchpad\BRIEF.md) and L9 assignment.

## 0. Method and limits (read first)

- WebSearch returned results for only one query before its per-turn limit was hit ("too_many_requests"). Most later lookups therefore used the Europe PMC REST API (`ebi.ac.uk/europepmc/webservices/rest/search`) through WebFetch. That returned bibliographic metadata and abstracts. PubMed and orca.cardiff.ac.uk pages were blocked (HTTP 403 / cookie wall).
- Read mode: every source below is **[abstract only]**. The abstract was read via Europe PMC and summarised by a small model in WebFetch, not read by me in full. No full text was read. Numbers are quoted only where the abstract or summary states them. Where a number is wanted but no abstract gives it, I say "unverified" or "full text needed".
- Where I quote a number, the field strength, species, and diffusion time are given when the source gives them. Several sources give none, and that is noted.
- Repository was not touched. This file is the only output.
- Nothing here has been checked against full text. Treat the table of values as a lead list.

Source tags used: [abstract only] = read via Europe PMC abstract. [search snippet only] = not used. "unverified" = I could not confirm it.

---

## PART A. Compartment diffusivities (intra vs extra; D_i/D_e in GM)

### A1. Established sources (verified metadata and abstract)

1. **Dhital B, Reisert M, Kellner E, Kiselev VG.** "Intra-axonal diffusivity in brain white matter." *NeuroImage* 189:543-550, 2019. DOI 10.1016/j.neuroimage.2019.01.015. PMID 30659959. [abstract only]
   - Establishes: intra-axonal diffusivity measured with a planar mobility filter (suppresses extra-axonal signal and off-axis processes), then linear and spherical encoding.
   - Numbers (abstract): D0 = 2.25 ± 0.03 µm²/ms for the gradient timing used; about 2.0 µm²/ms extrapolated to infinite diffusion time.
   - Field strength, species, and diffusion times: not given in the abstract (WM, human, per the title).

2. **Howard AF, Cottaar M, Drakesmith M, ..., Jbabdi S.** "Estimating axial diffusivity in the NODDI model." *NeuroImage* 262:119535, 2022. DOI 10.1016/j.neuroimage.2022.119535. PMID 35931306. [abstract only]
   - Establishes: NODDI fixes intra-neurite axial diffusivity at 1.7 µm²/ms, and the authors say this is "considerably" different from literature estimates.
   - Numbers (abstract): estimated intra-axonal axial diffusivity about 2-2.5 µm²/ms in real-valued human data. Changing the assumed value gives "considerably different" NDI/ODI. No NDI/ODI values in abstract.

3. **Kunz N, da Silva AR, Jelescu IO.** "Intra- and extra-axonal axial diffusivities in the white matter: Which one is faster?" *NeuroImage* 181:314-322, 2018. DOI 10.1016/j.neuroimage.2018.07.020. PMID 30005917. [abstract only]
   - Design: Gd-based contrast in rat brain to suppress extracellular water; compared genu diffusion metrics before and after injection.
   - Numbers: genu T1 and T2 dropped significantly post-Gd (p<0.001); radial kurtosis rose 48% (p<0.05); intra-axonal water fraction rose under both model branches.
   - Conclusion (abstract summary): Branch 1 is the biologically plausible solution, meaning **D_a,∥ > D_e,∥** (intra-axonal axial diffusivity exceeds extra-axonal) in rat genu WM.
   - Note: my first, search-snippet-only recollection of this paper said the opposite direction. I discard that recollection. The fetched abstract is the basis.

4. **Veraart J, Fieremans E, Novikov DS.** "On the scaling behavior of water diffusion in human brain white matter." *NeuroImage* 185:379-387, 2019 (online 2018-10-04). DOI 10.1016/j.neuroimage.2018.09.075. PMID 30292815 (PMC6388620). [abstract only]
   - Abstract gives no numbers. It describes a power-law signal scaling with diffusion weighting, used to estimate axonal water fraction and orientation dispersion in human WM in vivo. Diffusivity values need the full text (unverified).

5. **Jelescu IO, de Skowronski A, Geffroy F, Palombo M, Novikov DS.** "Neurite Exchange Imaging (NEXI): A minimal model of diffusion in gray matter with inter-compartment water exchange." *NeuroImage* 256:119277, 2022. DOI 10.1016/j.neuroimage.2022.119277. PMID 35523369. [abstract only]
   - Numbers (abstract): exchange time 15-60 ms in rat cortex and hippocampus (in vivo); diffusion-time window 20-45 ms; "minimal diffusivity time-dependence". No D_i or D_e values in the abstract. Field strength not stated. Human data not in the abstract.

6. **Olesen JL, Østergaard L, Shemesh N, ..., Jespersen SN.** "Diffusion time dependence, power-law scaling, and exchange in gray matter." *NeuroImage* 251:118976, 2022. DOI 10.1016/j.neuroimage.2022.118976. PMID 35168088. [abstract only]
   - Abstract: cites the b^-1/2 power law for 1D (stick) diffusion. Links exchange between neurites and ECS to observed diffusion-time dependence (kurtosis time dependence is "opposite to restricted diffusion"). **No GM exponent, D_i, D_e, or exchange time given in the abstract. Full text needed.**

7. **Uhl Q, Pavan T, Molendowska M, Jones DK, Palombo M, Jelescu IO.** "Quantifying human gray matter microstructure using neurite exchange imaging (NEXI) and 300 mT/m gradients." *Imaging Neuroscience* 2:imag_a_00104, 2024. DOI 10.1162/imag_a_00104. PMID 40800458. [abstract only]
   - Numbers: b up to 7.5 ms/µm²; diffusion times 20-49 ms; characteristic exchange times 10-50 ms. No diffusivity values. Human, Connectom (300 mT/m).

8. **Chan K, Ma Y, Lee H, ..., Lee H-H.** "In vivo human neurite exchange imaging (NEXI) at 500 mT/m diffusion gradients." bioRxiv 2024, DOI 10.1101/2024.12.13.628450. [abstract only, preprint]
   - Numbers: diffusion times 13-30 ms; b up to 17.5 ms/µm²; cortical exchange time median ± IQR 13 ± 8 ms on Connectome 2.0. No diffusivity values.

9. **Zhang J, Lemberskiy G, Moy L, ..., Kim SG.** "Measurement of cellular-interstitial water exchange time in tumors based on diffusion-time-dependent diffusional kurtosis imaging." *NMR Biomed* 2021, DOI 10.1002/nbm.4496, PMID 33634508. [abstract only]
   - Reports a cortical ribbon exchange time of about 30-41 ms (per the search summary). This is a tumour-focused paper and the cortical value is not a diffusivity. Low confidence; check full text.

10. **Oliveira R, Nguyen-Duc J, Brammerloh M, Jelescu I.** "Validating the neurite exchange imaging (NEXI) model of gray matter using Monte Carlo simulations in numerical substrates." *Imaging Neuroscience* 4, 2026, DOI 10.1162/imag.a.1381. [abstract only]
   - No numbers in the abstract. The largest exchange-time bias came from somas.

11. **Jallais M et al.** *Imaging Neuroscience* 4, 2026, DOI 10.1162/imag.a.1317, PMID 42524206. [abstract only, via a related summary]
   - Assesses the reliability of NEXI and SANDIX GM exchange models. Reports high uncertainty and bias for exchange time. No numbers verified.

### A2. Items I could not verify

- **Free-water D = 3.0 µm²/ms at 37 °C**: unverified. My one search for the value returned no source with a number. Treat the brief's value as the working assumption only.
- **Metabolite (NAA etc.) diffusion as intracellular probe**: Ligneul C et al. *eLife* 13:RP96625, 2025 (DOI 10.7554/eLife.96625, PMID 41066297) is about taurine and tCr in neonatal rat with a sphere (cell-body) fraction. Şimşek K et al. *Aging Cell* 24(5):e14477, 2025 (DOI 10.1111/acel.14477, PMID 39817637) gives NAA, tCho, tCr at 3 T in n=25, PCC and cerebellum, with no diffusivity numbers in the abstract. **No NAA intracellular D value verified.** The 2016-2018 Palombo/Ligneul sources named in the brief were not retrieved.
- **Cytoplasm viscosity estimates**: no numeric value found. Searches returned only reviews (e.g., Avilova & Volkov, *Membranes* 2023, DOI 10.3390/membranes13060567) with no stated value. Unverified.
- **D_i and D_e values for GM**: none verified from an abstract. Sources above give WM intra-axonal (≈2.0-2.25 µm²/ms, Dhital; 2-2.5, Howard) and the WM axial ordering (Kunz).

### A3. Plausible D_i/D_e range in GM (inference, labelled)

- Inference: in WM the intra-axonal axial D is ≈2.0-2.5 µm²/ms at long diffusion times, and Kunz 2018 places it above the extra-axonal axial value. The brief's free D0 = 3.0 µm²/ms for both compartments is therefore high for intra-axonal axial diffusion, and possibly fair for extracellular or free water.
- Inference: a plausible D_i/D_e for GM sits roughly in 0.5-1.0. The lower end follows from obstruction and from the intra-compartment being smaller-scaled. This range is not sourced from any verified value above and should be treated as a prior to test, not a fact.
- Inference: NEXI's "minimal diffusivity time-dependence" (Jelescu 2022) and the exchange times of 10-60 ms are consistent with a 1-compartment-diffusivity model at these diffusion times, so a D_i ≠ D_e split is not required by those data alone.

---

## PART B. Neurites and anisotropy in grey matter (stick power law, soma, curvature, spines)

### B1. Power-law exponent: WM vs GM

- **McKinnon ET, Jensen JH, Glenn GR, ..., Helpern JA.** "Dependence on b-value of the direction-averaged diffusion-weighted imaging signal in brain." *Magn Reson Imaging* 36:121-127, 2017. DOI 10.1016/j.mri.2016.10.026. PMID 27989904. [abstract only]
  - Design: direction-averaged signal, b 1000-6000 s/mm².
  - Numbers: power-law exponent **WM 0.56 ± 0.05**; **GM 0.88 ± 0.11**.
  - Interpretation: stick (impermeable 1D) predicts 0.5. WM is close to stick. GM decays faster than stick. This supports the brief's statement that the stick power law holds in WM and not cleanly in GM.
  - Field strength and species: not stated in the abstract (human, per the study's clinical context; unverified).

### B2. Geometry effects on the direction-averaged signal

- **Özarslan E, Yolcu C, Herberthson M, ..., Westin CF.** "Influence of the size and curvedness of neural projections on the orientationally averaged diffusion MR signal." *Front Phys* 6:17, 2018. DOI 10.3389/fphy.2018.00017. PMID 29675413. [abstract only]
  - Establishes: the q^-1 decay (stick-like) holds only over an intermediate q range. At large q the signal falls as q^-4 (Debye-Porod) for narrow pulses, faster for longer pulses.
  - Curvedness: for curvy projections, longer pulses remove the q^-1 decay; narrow pulses keep it. A missing q^-1 decay in data is described as "indicative of fibers that are curved."
  - Relevance: a GM steeper-than-stick exponent (0.88) is consistent with curvature and undulation, not with a clean stick compartment. Inference, not a claim from the source.

- **Lee HH, Yaros K, Veraart J, ..., Fieremans E.** "Along-axon diameter variation and axonal orientation dispersion revealed with 3D electron microscopy." *Brain Struct Funct* 224(4):1469-1488, 2019. DOI 10.1007/s00429-019-01844-6. PMID 30790073. [abstract only]
  - Numbers: apparent inner axon diameter decreases by about 17% with diffusion time because of coarse-graining over caliber variation. Orientation dispersion shows negligible diffusion-time dependence.
  - Relevance: beading/caliber variation gives a time-dependent signal that can mimic exchange.

- **Lee HH et al.** "A time-dependent diffusion MRI signature of axon caliber variations and beading." *Commun Biol* 3:354, 2020. DOI 10.1038/s42003-020-1050-x. PMID 32636463. [abstract only, from a citing summary]
  - Power-law diffusion-time dependence linked to caliber variation; reduced amplitude in MS lesions. No numbers in abstract.

- **Veraart J, Nunes D, Rudrapatna U, ..., Shemesh N.** "Noninvasive quantification of axon radii using diffusion MRI." *eLife* 9:e49855, 2020. DOI 10.7554/eLife.49855. PMID 32048987. [abstract only]
  - Abstract gives no numbers and no cortex result. Diffusion MRI yields one effective radius weighted towards larger axons.

- **Palombo M, Ianuş A, Guerreri M, ..., Zhang H.** "SANDI: A compartment-based model for non-invasive apparent soma and neurite imaging by diffusion MRI." *NeuroImage* 215:116835, 2020. DOI 10.1016/j.neuroimage.2020.116835. PMID 32289460. Erratum: *NeuroImage* 226:117612, 2021 (DOI 10.1016/j.neuroimage.2020.117612). [abstract only]
  - Establishes: the GM "extra-neurite" pool combines extracellular water with soma water.
  - Numbers: max b 40,000 s/mm² (mouse), 10,000 s/mm² (human); maps from 25 healthy subjects. **No soma, neurite, or ECS fraction values in the abstract.**

- **Şimşek K, Chakwizira A, Nilsson M, Palombo M.** "The role of dendritic spines in water exchange measurements with diffusion MRI: time-dependent single diffusion encoding MRI." *NMR Biomed* 39(10):e70382, 2026. DOI 10.1002/nbm.70382. PMID 42727943. [abstract only]
  - Impermeable spiny dendrites produce time-dependent single-encoding signals that resemble permeative exchange.
  - Spine-shaft exchange times roughly 1-50 ms.
  - Unmodeled spine exchange inflates NEXI exchange and permeability estimates in proportion to spine volume fraction.
  - Spines increase effective dendritic surface-to-volume ratio by about 24-60% at realistic densities.

- **Chakwizira A, Şimşek K, Szczepankiewicz F, Palombo M, Nilsson M.** "The role of dendritic spines in water exchange measurements with diffusion MRI: double diffusion encoding and free-waveform MRI." *NMR Biomed* 39(7):e70315, 2026. DOI 10.1002/nbm.70315. PMID 42240476. [abstract only]
  - Monte Carlo: spines give the same signal decrease with diffusion time as permeative exchange. Exchange estimate and microscopic kurtosis both rise with spine density. The tMGE model can separate geometric from permeative exchange.

- **Palombo "spines and leaflets" (2018)**: not retrieved. Unverified. The 2026 spine papers above are the nearest verified sources.

- **Lampinen B, Szczepankiewicz F, Novén M, ..., Nilsson M.** "Searching for the neurite density with diffusion MRI: Challenges for biophysical modeling." *Hum Brain Mapp* 40(8):2529-2545, 2019. DOI 10.1002/hbm.24542. PMID 30802367. [abstract only]
  - Uses b-tensor encoding and multiple TE in low-coherence regions (typical of GM) and in WM lesions.
  - Microscopic anisotropy is linked to myelinated axons, not to dendrites.
  - Stick fractions did not work as neurite-density indices across healthy brain and lesions. Results depend on constraints. Constraining T2 is ambiguous in healthy tissue.

### B3. Soma, neurite, ECS, glia fractions (EM-based)

- **Motta A, Berning M, Boergens KM, ..., Helmstaedter M.** "Dense connectomic reconstruction in layer 4 of the somatosensory cortex." *Science* 366(6469), 2019. DOI 10.1126/science.aay3134. PMID 31649140. [abstract only]
  - Volume about 500,000 µm³. Reports dendrite and axon lengths in the preprint (0.9 m dendrites, 1.8 m axons). **No volume fractions in the abstract.**

- **Kasthuri N, Hayworth KJ, Berger DR, ..., Lichtman JW.** "Saturated reconstruction of a volume of neocortex." *Cell* 162(3):648-661, 2015. DOI 10.1016/j.cell.2015.06.054. PMID 26232230. [abstract only]
  - No volume fractions in the abstract.

- **Shapson-Coe A, Januszewski M, Berger DR, ..., Lichtman JW.** "A connectomic study of a petascale fragment of human cerebral cortex." bioRxiv 2021, DOI 10.1101/2021.05.29.446289. [abstract only, preprint]
  - 1 mm³ human temporal cortex; 57,216 segmented cells; glia outnumber neurons about 2:1; oligodendrocytes most common cell type. "Hundreds of millions" of neurites; 133.7 million synapses; 76% excitatory; excitatory spiny neurons 69% of neurons. **No neurite, soma, or ECS volume fractions given.** (The 2024 H01 publication was not retrieved.)

- **Numbers for neurite / soma / glia / ECS volume fractions in cortex: unverified.** The ECS value commonly quoted for brain (roughly 20% of volume) is from memory and was not confirmed by any retrieved source.

### B4. Implications for the GM anisotropy question (inference, labelled)

- Inference: the 0.88 GM exponent (McKinnon 2017) is 0.38 above the stick value. A pure stick compartment cannot give that slope, so an extra mechanism (curvature, beading, exchange, or soma restriction) is needed.
- Inference: the spine papers (2026) show that spines can mimic exchange signal. An exchange-only model (no stick) could fit time-dependence that actually comes from spines. This is a direct threat to reading the second-Delta gain as exchange.
- Inference: the GM stick fraction is not reliably a neurite density (Lampinen 2019), so a non-exchanging stick compartment that improves fit in deep GM may be absorbing dendritic or spine geometry, not axons.

---

## PART C. Relaxation confounds (compartment T2, diffusion-relaxation coupling)

### C1. Sourced values

- **McKinnon ET, Jensen JH.** "Measuring intra-axonal T2 in white matter with direction-averaged diffusion MRI." *MRM* 81(5):2985-2994, 2019. DOI 10.1002/mrm.27617. PMID 30506959 (PMC6686904). [abstract only]
  - Method: b > ~4000 s/mm², multiple TE.
  - Numbers (3 T, WM, 3 subjects): intra-axonal T2 (T2a) about 50-110 ms, varying by region. T2e (extra-axonal) significantly shorter than T2a for several plausible D_a values.
  - T2a depends on tract angle to B0 for coherent tracts, attributed to susceptibility.

- **Veraart J, Novikov DS, Fieremans E, ... (TEdDI).** "TE dependent Diffusion Imaging (TEdDI) distinguishes between compartmental T2 relaxation times." *NeuroImage* 182:360-369, 2018 (online 2017-09-19). DOI 10.1016/j.neuroimage.2017.09.030. PMID 28935239. [abstract only]
  - Human WM in vivo. Diffusion signal depends non-trivially on TE, attributed to compartment T2. **No T2 values in abstract.** Full text needed.

- **Tax CMW, Kleban E, Chamberland M, ..., Rudrapatna U, Jones DK.** "Measuring compartmental T2-orientational dependence in human brain white matter using a tiltable RF coil and diffusion-T2 correlation MRI." *NeuroImage* 236:117967, 2021. DOI 10.1016/j.neuroimage.2021.117967. PMID 33845062 (PMC8270891). [abstract only]
  - Extra-axonal T2 shows stronger orientation dependence (attributed mainly to susceptibility from myelin). Intra-axonal T2 orientation dependence is weaker. Limited angle range; proof of concept. No numeric values in abstract.

- **Gong T, Tong Q, He H, ..., Zhang H.** "MTE-NODDI: Multi-TE NODDI for disentangling non-T2-weighted signal fractions from compartment-specific T2 relaxation times." *NeuroImage* 217:116906, 2020. DOI 10.1016/j.neuroimage.2020.116906. PMID 32387626. [abstract only]
  - No numeric T2 values in abstract. WM only; GM not mentioned.

- **Karamched SR, ..., Lythgoe MF.** MTE-NODDI in glioblastoma, *Imaging Neuroscience* 3, 2025. DOI 10.1162/imag_a_00472. [abstract only] Not GM data; no T2 values.

- **Lampinen et al. 2019** (see B2): T2 confounds neurite density. Compartment-specific T2 is required in lesions; constraining T2 changes healthy-tissue estimates.

- **GM-specific intra vs extra T2**: no source found. Unverified.

### C2. Size of the bias when comparing two Delta

- Not quantified in any verified source for GM. A worked estimate (inference, labelled), using T2a = 80 ms and T2e = 50 ms (WM-scale values from McKinnon & Jensen; GM values unknown):
  - Compartment weight ratio changes by exp(-ΔTE·(1/T2a − 1/T2e)).
  - ΔTE = 10 ms gives exp(-10·(0.0125 − 0.02)) = exp(0.075) ≈ 1.08, i.e. about an 8% shift in the intra/extra amplitude ratio.
  - If Delta 19 and Delta 49 are acquired at different TE, that shift is directly absorbed into the exchange, fraction, and kurtosis parameters.
  - At fixed TE (77 ms in CDMD) the T2 weighting is common to both Deltas. It then mainly biases the absolute fraction, not the Delta-dependence, unless T2 itself depends on Delta (not verified).
  - Inference: the bias is plausibly a few percent to around 10% in the amplitude ratio. It can be larger in GM if T2 contrast is larger than assumed. This needs measured GM T2 values.

---

## PART D. Diffusion-weighted FSE (non-CPMG problem, mitigation, stimulated echoes)

### D1. The phase problem and its sources

- **Alsop DC.** "Phase insensitive preparation of single-shot RARE: application to diffusion imaging in humans." *MRM* 38(4):527-533, 1997. DOI 10.1002/mrm.1910380404. PMID 9324317. [abstract only]
  - Establishes: prepared (diffusion-encoded) magnetization makes multi-spin-echo trains phase-sensitive, producing artifacts. Modification removes the first-echo signal that causes them.
  - SNR penalty: not stated in abstract.

- **Schick F.** "SPLICE: sub-second diffusion-sensitive MR imaging using a modified fast spin-echo acquisition mode." *MRM* 38(4):638-644, 1997. DOI 10.1002/mrm.1910380418. PMID 9324331. [abstract only]
  - Split-echo mode designed to be "insensitive to the phase of the magnetization." This avoids the CPMG condition violated by diffusion prep.

- **Sarlls JE, Pierpaoli C.** "Diffusion-weighted radial fast spin-echo for high-resolution diffusion tensor imaging at 3T." *MRM* 60(2):270-276, 2008. DOI 10.1002/mrm.21639. PMID 18666119. [abstract only]
  - Violating the CPMG condition causes problems that grow at higher field. Mitigation: mixed-CPMG phase cycling of refocusing pulses. Refocusing slice 300% wider than excitation. Displaced/split echo and crusher details not in abstract.

- **Le Roux P.** "Non-CPMG fast spin echo with full signal." *J Magn Reson* 155(2):278-292, 2002. DOI 10.1006/jmre.2002.2523. PMID 12036339. [abstract only]
  - Quadratic phase modulation of refocusing pulses gives a train of classical echoes with full signal. XY/MLEV-type schemes work only near π; other schemes discard half the signal.

- **Pipe JG, Farthing VG, Forbes KP.** "Multishot diffusion-weighted FSE using PROPELLER MRI." *MRM* 47(1):42-52, 2002. PMID 11754441. [abstract only]
  - Refocusing-pulse phase alternation reduces non-CPMG artifacts; self-navigated multishot. **DOI not confirmed** (retrieved records disagreed; 10.1002/mrm.10014 is the candidate). Verify before citing.

- **Chabert S, Molko N, Cointepas Y, ..., Le Bihan D.** "Diffusion tensor imaging of the human optic nerve using a non-CPMG fast spin echo sequence." *JMRI* 22(2):307-310, 2005. DOI 10.1002/jmri.20383. PMID 16028249. [abstract only]
  - Quadratic phase modulation gives full signal without geometric distortion. Reports MD about 1.1 × 10⁻³ mm²/s and FA 0.49 (optic nerve).

- **Lee PK, Hargreaves BA.** "A joint linear reconstruction for multishot diffusion weighted non-CPMG fast spin echo with full signal." *MRM* 88(5):2139-2156, 2022. DOI 10.1002/mrm.29393. PMID 35906924. [abstract only]
  - Quadratic phase increment preserves full non-CPMG signal. Joint linear reconstruction corrects shot-to-shot phase and intra-shot ghosting. g-factor and SNR maps generated. Abstract gives no numeric SNR penalty.

- **Gibbons EK, Le Roux P, Vasanawala SS, ..., Kerr AB.** "Body diffusion weighted imaging using non-CPMG fast spin echo." *IEEE TMI* 36(2):549-559, 2017. DOI 10.1109/TMI.2016.2622238. PMID 27810802. [abstract only]
  - Non-CPMG phase cycling for SS-FSE DWI, with reconstruction via parallel imaging. DIVERSE pulses improve echo stability. Abstract says SNR "similar to EPI."

- **Rahbek S, Schakel T, Mahmood F, ..., Hanson LG.** "Optimized flip angle schemes for the split acquisition of fast spin-echo signals (SPLICE) sequence and application to diffusion-weighted imaging." *MRM* 89(4):1469-1480, 2023. DOI 10.1002/mrm.29545. PMID 36420920. [abstract only]
  - Refocusing flip angles tuned (EPG simulation) to control PSF and SNR. SPLICE blurring attributed to "varying T2-weighting during k-space traversal." Improves ADC accuracy.

- **Lee PK, Yoon D, Sandberg JK, Vasanawala SS, Hargreaves BA.** *MRM* 87(6):2650-2666, 2022. DOI 10.1002/mrm.29153. PMID 35014729. [abstract only]
  - Stimulated-echo diffusion preparation removes random-phase effects on the refocusing train. Non-linear phase CPMG pulses reduce peak B1 by 46%.

### D2. Mitigation summary and SNR penalty (sourced where possible)

| Method | Source | What it does | SNR / cost noted in abstract |
|---|---|---|---|
| Phase-insensitive split echo (SPLICE) | Schick 1997; Rahbek 2023 | Split echo removes CPMG phase dependence | Blurring from T2-weighting across k-space; flip-angle optimisation needed |
| Mixed-CPMG / phase alternation of refocusing | Sarlls 2008; Pipe 2002 | Alternating phase reduces non-CPMG artifact | Wider refocusing slice (300%) in Sarlls 2008 |
| Quadratic phase modulation (non-CPMG full signal) | Le Roux 2002; Chabert 2005; Lee & Hargreaves 2022 | Full signal in a classical echo train | Needs joint linear reconstruction; g-factor/SNR maps given, no numeric penalty in abstract |
| Phase-insensitive first-echo removal | Alsop 1997 | Removes first-echo artifact signal | Not stated |
| Stimulated-echo prep (motion/phase-robust) | Lee 2022 (MRM 87) | Removes random phase effects | Non-linear CPMG reduces peak B1 by 46% |

- Standard SNR penalty for split echo or stimulated echo is not stated in any retrieved abstract. Textbook estimate: a stimulated echo carries at most about half the spin population (about 50% loss, as noted for conventional stimulated echoes in Larson et al. 2012, *IEEE TMI* 31(2):265-275, DOI 10.1109/tmi.2011.2168235, PMID 22027366, abstract only, hyperpolarised C-13 context). Treat this as a general figure, not a verified FSE number.

### D3. Stimulated echoes, crushers, and effective b in FSE trains

- **Stokes AM, Feng Y, Mitropoulos T, Warren WS.** "Enhanced refocusing of fat signals using optimized multipulse echo sequences." *MRM* 69(4):1044-1055, 2013. DOI from record (PMID 22627966). [abstract only]
  - Finds stimulated echoes play a pivotal role in fat refocusing in multipulse echo trains. Not diffusion; crushers and b not discussed.
- **Ben-Eliezer N, Sodickson DK, Block KT.** "Rapid and accurate T2 mapping from multi-spin-echo data using Bloch-simulation-based reconstruction." *MRM* 73(2):809-817, 2015. PMID 24648387. [abstract only]
  - Multi-echo protocols are contaminated by stimulated and indirect echoes; models echo modulation with Bloch simulation. Diffusion not treated.
- **Crusher gradients and effective b-value of FSE trains: no verified source.** The retrieved sources do not quantify the b-value added by imaging or crusher gradients, or whether this depends on Delta. Unverified.

### D4. Implications for the in-house FSE-DWI (inference, labelled)

- Inference: the per-echo CPMG artifact found in the researcher's own FSE data matches the known non-CPMG problem (Alsop 1997; Sarlls 2008). A standard fix (phase-insensitive split echo or quadratic phase modulation) would be expected to remove the Delta-dependent part of that artifact if it is the same mechanism.
- Inference: a stimulated-echo pathway in the train carries diffusion weighting over a longer effective time than the nominal Delta. The difference could be Delta-dependent. This is a textbook argument not checked against a source. A check would be to compare the fitted b-scale or Delta-scale of the DWI signal with an EPI or SE reference at matched Delta.

---

## Implications for a multi-diffusion-time isotropic-cell library fit (inference, labelled)

### Part A
- The brief's uniform D0 = 3.0 µm²/ms for inside and outside is above the WM intra-axonal axial values (2.0-2.5, Dhital 2019, Howard 2022). A single shared D0 may be too fast inside the cell, which could push fitted V and k_io in the way reported (V 0.6-0.9 pL, k_io 35-63 s^-1).
- The D_i/D_e question is not resolved by any verified GM value. The library should be tested with D_i ≠ D_e (for example a ratio in 0.5-1.0) before trusting the two-Delta gain, which is the claim at risk.
- Jelescu 2022 reports minimal diffusivity time-dependence with exchange times 15-60 ms. An isotropic-cell exchange model is therefore expected to show a small Delta effect from diffusivity alone, so a large Delta effect must come from exchange or geometry.

### Part B
- The GM exponent of 0.88 (McKinnon 2017) is steeper than stick (0.5). An isotropic-cell library has no stick, so it cannot reproduce that slope. This is a plausible source of the b-structured residuals already found.
- Spines and beads (Şimşek 2026; Chakwizira 2026; Lee 2019/2020) can mimic exchange in Delta-dependence. A Delta-dependent gain attributed to exchange may partly be spine or caliber geometry. A geometry-aware control (spine-free exchange vs spine exchange) is needed to separate them.
- Soma restriction (SANDI) contributes to the GM extra-neurite pool. A fitted "cell" in an isotropic-cell model may combine soma and neurite geometry, which would bias V (size) and rho (count), consistent with the ln(rho/V) axis found in the audit.

### Part C
- The T2 bias when Delta is compared at different TE is inferred to be around 8% per 10 ms ΔTE for WM-like T2 values. This is large relative to the posterior widths being reported for rho and V. The two Delta should be acquired at matched TE, or a TE correction should be fitted.
- GM compartment T2 values are not sourced. Until they are, a fixed-TE comparison is the safer design, and T2 should be a fit parameter or a prior with stated width.

### Part D
- If the rat in-house FSE-DWI shows a per-echo CPMG artifact that depends on Delta, the same artifact would bias any two-Delta comparison in that sequence. Check phase-insensitive (split or QPM) preparation before using the two-Delta rat data for library fitting.
- Stimulated-echo pathways may add a Delta-dependent effective diffusion time. Check against an EPI or SE reference at matched Delta before using the effective Delta from nominal timing.

---

## Verification queue (not yet done)

1. Full text of Olesen 2022 (GM exponent, D_i/D_e), Veraart 2019 (D values, WM only), Veraart 2018 (T2 values), Kunz 2018 (diffusivity values), Dhital 2019 (time dependence). Route: Europe PMC full text (PMC IDs where open access) or a retry of WebSearch in a fresh turn.
2. Pipe 2002 DOI (conflicting records).
3. Palombo 2018 spines and leaflets: not retrieved.
4. GM tissue volume fractions (neurite / soma / ECS / glia) from a quantitative source (EM review or diffusion-based estimate). None retrieved.
5. Free-water D at 37 °C (3.0 µm²/ms): source not found.
6. Crusher and stimulated-echo b-value in FSE: no source retrieved.
