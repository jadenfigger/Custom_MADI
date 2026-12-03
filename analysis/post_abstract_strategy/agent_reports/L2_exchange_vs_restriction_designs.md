# L2: Experimental designs that separate water exchange from restriction / structural disorder

Scope: literature only, web sources. No repository files touched. Read-mode tags: [full text] = PMC/arXiv PDF or HTML text was retrieved; [abstract/metadata] = only abstract or landing page retrieved; [snippet] = search snippet only; [unverified] = could not confirm from a retrieved source. Several fetches failed (PDF binary, 403/500, cookie walls) and the web search tool hit rate limits twice. Those gaps are marked where they matter.

---

## 1. Source-by-source

### 1a. Free-gradient-waveform restriction vs exchange (Chakwizira / Nilsson / Szczepankiewicz group)

**Chakwizira A, Westin C-F, Szczepankiewicz F, Nilsson M et al. "Diffusion MRI with pulsed and free gradient waveforms: effects of restricted diffusion and exchange." NMR Biomed 2023;36(1):e4827 (DOI 10.1002/nbm.4827; online 2022).** [full text, PMC10078514 via pmc.ncbi.nlm.nih.gov/articles/PMC10078514/]
- Method: second-order cumulant expansion of the signal for arbitrary waveforms, quadratic diffusion spectrum D(ω) ≈ β0 + β2 ω². Each waveform is reduced to two scalars: restriction weighting V_ω = (γ²/b)∫g²(t)dt (variance of the encoding spectrum) and exchange weighting Γ = 2∫₀ᵀ t·q̃4(t)dt. Signal ln(S/S0) ≈ −b(Eβ0 + V_ω·Eβ2) + ½b²(variance terms)(1 − kΓ), k = exchange rate.
- Discriminating feature: the two scalars can be varied independently by choosing waveforms. Exchange enters only through the (1 − kΓ) factor on the kurtosis-like b² term, so waveforms with high Γ but low V_ω isolate exchange. Standard SDE/DDE cannot decouple these in the same way.
- Simulations only (hexagonal and random parallel cylinders, gamma-distributed radii; diameters 1–20 µm; exchange 0–20 s⁻¹; D_in = D_ex = 2 µm²/ms; f_in = 0.5; Rice noise SNR 200 at b=0). Constraints: 80 mT/m, 70 T/m/s slew, 9 ms refocusing pause, total encoding <200 ms.
- Results: sensitive to sizes 4–12 µm; exchange estimates linear in true k up to 20 s⁻¹ for barrier-limited exchange. For size, free waveforms gave ~3× the precision of SDE at 8 µm; for exchange ~2× better precision; less size–exchange crosstalk than SDE. Optimal Tmax ≈ 120 ms (broad 100–150 ms).
- Stated limitations: ω² approximation fails in disordered media (overestimates restriction length); bias above ~12 µm; first-order exchange approximation underestimates k when kΓ is large; intracompartmental kurtosis set to zero; no microscopic anisotropy. No in vivo data in this paper.
- Note: the paper states its two-dimensional (V_ω, Γ) parametrisation corresponds to varying mixing time in FEXI-type protocols. [abstract, plus PMC text]

**Chakwizira A, Zhu A, Foo T, Westin C-F, Szczepankiewicz F, Nilsson M. "Diffusion MRI with free gradient waveforms on a high-performance gradient system: probing restriction and exchange in the human brain." arXiv:2304.02764 (5 Apr 2023); the NeuroImage 2023 version is cited by the thesis below.** [abstract/metadata only; the arXiv PDF body was not retrieved]
- Hardware: 80 mT/m whole-body, plus MAGNUS head gradient at 200 and 300 mT/m ("strong and ultra-strong"). n = 6 healthy volunteers. Scanner vendor not named on abstract page.
- Design: "discovery experiment" with 150 distinct waveforms, selected to vary restriction sensitivity and exchange sensitivity independently. Reported to be the broadest waveform set used for exchange in living tissue.
- Results (as reported on abstract page): grey matter shows both restriction and exchange; white matter mainly restriction. Grey-matter exchange "at least twice as fast as in white matter" across subjects and gradient strengths. Shortest exchange time in cerebellar cortex, 115 ms. A 4-min 300 mT/m protocol and a 10-min 80 mT/m protocol preserve the grey–white exchange contrast of a 25-min 300 mT/m protocol.
- Thesis summary (search snippet): Chakwizira A, "Time-dependent diffusion MRI with free gradient waveforms", Lund University, defended 23 May 2025, built around the ResEx framework. Reports effects of exchange dominate in cerebellar cortex while restriction dominates in internal capsule. [snippet, unverified beyond snippet]
- Gap: I could not confirm a standalone 2025 journal paper beyond the thesis. A 2026-ish preprint on ResEx in glioma (13 participants, 80 mT/m clinical scanner) appeared in search [snippet, unverified].
- Exact absolute exchange values in white matter and restriction sizes in human brain: not retrieved [unverified].

**Chakwizira et al., arXiv:2111.11094 "Probing restricted diffusion and exchange using free gradient waveforms: validation by numerical simulations" (preprint of the 2023 NMR Biomed simulation work).** [snippet only]

### 1b. Exchange-weighting time (cumulant expansion)

**Ning L, Nilsson M, Lasič S, Westin C-F, Rathi Y. "Cumulant expansions for measuring water exchange using diffusion MRI." J Chem Phys 2018;148(7):074109 (DOI 10.1063/1.5014044; PMC5821513).** [full text, PMC]
- Derives general nth-order cumulant expansion including exchange for arbitrary waveforms, generalising Kärger.
- Exchange-weighting time defined as Γ = 2∫₀ᵀ t·q̃4(t)dt (Eq. 25). Exchange enters as h ≈ 1 − kΓ, so ln S ≈ −D̄b + ½Var(D)(1 − kΓ)b².
- For SDE with narrow pulses, Γ_SDE = Δ/3. For symmetric DDE, Γ_DDE ≈ (2/3)Δ₁ + (1/2)t_m.
- DDE is more sensitive to exchange at short diffusion time; SDE attenuates more at long time (crossover, Fig. 2 and Fig. 7 Monte Carlo).
- Numbers in the paper's test setting: axon diameter 2.5 µm, D = 3 µm²/ms, f_intra 0.7, exchange times t12 = 322 ms and t21 = 139 ms, pulse width 0.45 ms, SDE diffusion time 120–240 ms, b_max 10–20 ms/µm². Optimal symmetric DDE Δ1 = 60 ms; signal difference e_DDE ≈ 0.042 at t_m = 120 ms (vs 0.037 non-optimal). Simulation-based.

**Moutal N, Nilsson M, Topgaard D, Grebenkov D. "The Kärger vs bi-exponential model: theoretical insights and experimental validations." J Magn Reson (arXiv:1911.05386).** [full text, ar5iv]
- Finite pulse-duration Kärger model. Narrow-pulse Kärger breaks when δ is a few ms and compartment size is a few µm. Proposes t_d = Δ − δ/3 as the total exchange time (first-order correct in δ/Δ). Yeast data: shortest δ = 3 ms gives ξ ≈ 1 (restricted, not motional narrowing). Fit τ_K = 3700 ± 100 ms, R = 2.7 ± 0.07 µm.
- Relevance: a time-variable of the form Δ − δ/3 is the natural "effective time" for SDE exchange weighting once finite pulses matter. This is the mechanism by which varying δ at fixed Δ changes the SDE exchange and restriction weights (see Q2).

### 1c. FEXI and its confounds

**Lasič S, Nilsson M, Lätt J, Ståhlberg F, Topgaard D. "Apparent exchange rate mapping with diffusion MRI." MRM 2011;66:356–365 (DOI 10.1002/mrm.22782).** [search snippet; full text not retrieved]
- Filter-exchange imaging (FEXI): model-free apparent exchange rate (AXR) from a mixing-time/filter-period protocol, by analogy with ADC.
- Nilsson et al. 2013 applied FEXI to human brain. A 2017 Lasič-group paper examined gradient-induced bias in AXR. [snippet]

**Khateri P, Reisert M, Sierra A, Tohka J, Kiselev VG. "What does FEXI measure?" NMR Biomed 2022;35(12):e4804 (arXiv:2202.00496).** [full text, ar5iv]
- Monte Carlo, impermeable boundaries (no membranes): crossing bars (segment ℓ 11–41 voxels), anisotropic and isotropic self-crossing "spaghetti" (volume fraction ~0.5, tube diameter 9 voxels), packed spheres (vf 0.57).
- Finding: FEXI "is not uniquely sensitive to the transcytolemmal exchange but also to the geometry". Spins that avoid the mobility filter in narrow regions later contribute to diffusivity recovery without crossing a membrane. Apparent exchange rate R scales as 1/ℓ² in the bar geometry. Effect is strong in isotropic and anisotropic spaghetti, weak or absent for packed spheres and orthogonal measurements.
- Authors' statement: FEXI "warns those who aim to use FEXI in complex media such as brain gray matter". Their rough grey-matter estimate was ~3 ms exchange time, which is speculative ("too loose models of biological cells"). The paper does not vary permeability.
- Follow-up: Kiselev & Li 2026 "What does FEXI measure in neurons?" (arXiv:2601.20657) with digitised neuron geometries [snippet, not read].
- Inference: this is direct evidence that a single FEXI AXR cannot be read as exchange in GM. It rules out using the AXR alone to separate the two.

### 1d. Pulse-duration / DEXSY / REXSE / DEXR exchange-restriction separation

**Cai TX, Williamson NH, Ravin R, Basser PJ. "Disentangling the effects of restriction and exchange with diffusion exchange spectroscopy." Front Phys 2022;10:805793 (DOI 10.3389/fphy.2022.805793).** [abstract/metadata; full-text HTML and PDF retrieval failed]
- Method (title/abstract): the abstract names the method REEDS-DE (Restriction and Exchange from Equally-weighted Double and Single Diffusion Encodings). It combines SDE and DDE with equal total b, uses a near-zero mixing-time DEXSY to characterise restriction, and proposes signal-domain features probing exchange without inverse Laplace transform.
- Motivation: ILT of DEXSY can create illusory exchanging peaks from restriction, and can "pearl into multiple peaks if not highly regularized".
- Validation: simulations; experiment on ex vivo neonatal mouse spinal cord ("primarily grey matter") at low-field static gradient. No quantitative accuracy in the abstract. The specific signal feature and mixing times are unverified because the full text was not retrieved.

**Williamson NH, Ravin R, Cai TX, Benjamini D, Falgairolle M, O'Donovan MJ, Basser PJ. "Real-time measurement of diffusion exchange rate in biological tissue." J Magn Reson 2020;317:106782 (arXiv:2012.12968).** [citation confirmed by snippet; abstract not retrieved]
- Related: Cai et al. 2024 J Magn Reson 366:107745, "The Diffusion Exchange Ratio (DEXR): a minimal sampling of DEXSY to probe exchange, restriction and time-dependence" [snippet]. A 2025 Basser-group paper applies DEXR to neural tissue with b1+b2 = 4.5 ms/µm² and t_m 0.2–300 ms [snippet].

**Williamson NH et al. (Basser group; full author list unverified) "Magnetic resonance measurements of cellular and sub-cellular membrane structures in live and fixed neural tissue." eLife 2019;8:e51101 (PMC6977971).** [abstract/metadata + peer-review snippet; full text not retrieved]
- Single-sided permanent-magnet DEXSY on isolated neonatal mouse spinal cord; delipidation control.
- Reported: DEXSY sensitive to exchange between membrane structures and free water at ~100 s⁻¹ and on ~10 ms timescale; resolution of subcellular membrane structures requires encoding times below 10 ms. [snippet]
- Peer review (as reported in the snippet) questioned whether restriction is really demonstrated, since DEXSY measures exchange of a water pool rather than restriction; and whether fibre signal was separated from organelle signal. Author list in my notes is partly unverified (I am not certain of the exact authorship; please check eLife).

**Pulse-duration dependence at fixed Δ (direct search).** Search for "varying δ at fixed diffusion time" returned no paper that does this specifically as an exchange discriminator. A 2023 arXiv snippet states that standard SDE with fixed finite pulse width and varied Δ can conflate restriction and exchange, attributing this to Chakwizira et al. 2022 [snippet, unverified]. This is the closest precedent found.

### 1e. Structural disorder

**Novikov DS, Fieremans E, Jensen JH, Helpern JA. "Characterizing microstructure of living tissues with time-dependent diffusion." PNAS 2014;111:5088–5093 (arXiv:1210.3014).** [abstract only, arXiv abstract page]
- Title in PNAS/arXiv: "Characterizing microstructure of living tissues with time-dependent diffusion". The task brief's title ("Revealing mesoscopic structural universality with diffusion") is a separate earlier-or-related paper title I could not confirm. The arXiv abstract page confirms the time-dependent-diffusion framework, with a long-time tail exponent of the velocity autocorrelation function (VACF) classifying structural complexity. The 1/√t dependence was not confirmed from the retrieved abstract [unverified in full text].
- Inference: for disordered tissue, D(t) has a power-law t^{-1/2}-type tail with no exchange; exchange gives a plateau/decay with a time scale set by k. Discrimination would come from fitting the tail exponent versus an exchange time. This is my inference, not verified against the paper.

### 1f. Kurtosis sources: DDE / correlation tensor imaging

**Henriques RN, Jespersen SN, Shemesh N. "Correlation tensor magnetic resonance imaging." NeuroImage 2020 (arXiv:1908.00122).** [snippet]
- CTI uses DDE to separate isotropic, anisotropic and intra-compartmental (microscopic) kurtosis without assuming multiple Gaussian components. Single diffusion encoding cannot separate these.

**Henriques RN et al. 2021 MRM (rat brain in vivo).** [snippet] Positive microscopic kurtosis (μK) in white and grey matter; μK is "the dominant kurtosis source in healthy gray matter."

**Novello L, Henriques RN, Ianuş A, Feiweier T, Shemesh N, Jovicich J. "In vivo Correlation Tensor MRI reveals microscopic kurtosis in the human brain on a clinical 3T scanner." NeuroImage 2022;254:119137 (DOI 10.1016/j.neuroimage.2022.119137).** [abstract; open PDF at iris.unitn.it not retrieved]
- First CTI on clinical 3T in healthy humans. μK "significantly contributes" to total kurtosis in grey and white matter, not in ventricles. Ignoring μK biases other kurtosis sources. Maps and group templates reported. Full numbers unverified.

**Alves et al. NeuroImage 2022 (ischemia CTI).** [snippet] μK a primary driver of total kurtosis after ischaemia.

### 1g. OGSE / frequency dependence in grey matter

**Baron CA, Beaulieu C. "Oscillating gradient spin-echo (OGSE) diffusion tensor imaging of the human brain." MRM 2014;72:726–736.** [not retrieved; ISMRM 2013 abstract (archive.ismrm.org/2013/0061) snippet only]
- 4.7 T, five subjects, diffusion times ~5–40 ms, demonstrated diffusion-tensor time dependence in human white matter. Mechanistic claim: short diffusion time sensitises to restriction at small length scales. Grey matter not reported in the abstract I saw.

**Michael ES, Hennel F, Pruessmann KP. "Evaluating diffusion dispersion across an extended range of b-values and frequencies." MRM 2022;87:2710–2723 (PMC9306807).** [search snippet; PDF link found, not read]
- Gap-filled OGSE shapes, strong gradients, spiral readout, multiple frequencies stitched to map D(f) in human brain. Grey-matter or surface-to-volume results not verified.

**Tan ET, Fiveland E, Foo TK et al. "Oscillating diffusion-encoding with a high gradient-amplitude and high slew-rate head-only gradient for human brain imaging." MRM 2020.** [citation only, via search; full text not retrieved]

**Dai E et al. NeuroImage 2023 (frequency-dependent DKI on MAGNUS head gradient, DOI not confirmed; DOAJ record b92124f868ac4c0d8c3d8b05ffe178a0, returned 403).** [search snippet only]
- Frequency dependence of diffusivity and kurtosis in global and local WM and GM regions. Gradient nonlinearity has prominent scaling effects on measured diffusivity; "6–8% difference in global cortex" appears in a snippet attributed to a related 2023 paper [unverified].

**Yang, Tan, Fiveland, Foo, McNab. ISMRM 2020 abstract 0962.** [snippet] Time-dependent kurtosis over wide b and frequency; strongest changes in white matter, especially corticospinal tracts.

**Lee, Papaioannou, Novikov, Fieremans. ISMRM abstract.** [snippet] Time dependence of MD and kurtosis in 25 deep and cortical GM regions of 10 subjects, comparing structural disorder and Kärger exchange models. Numbers not retrieved.

**Not found / unverified:** Arbabi A et al. 2020 (search returned nothing for this author), Hennel F et al. specific GM results, Wu D mouse OGSE.

---

## 2. Answers to the questions

### Q1. Which single added measurement most cheaply discriminates exchange from restriction/disorder without exchange? (ranked)

Ranking is my judgement from the evidence above, with the reasoning given. Confidence is moderate because most sources were abstracts or simulations.

1. **Free (non-pulsed) waveform with independently varied restriction weight V_ω and exchange weight Γ (Chakwizira 2023 / ResEx).** This is the only design I found that is explicitly built to decouple the two in the signal model, with a simulated precision and crosstalk advantage over SDE, and an in vivo demonstration (GM exchange ≥2× WM, 150 waveforms). Cost: needs waveform design and strong gradients for useful SNR (the 2023 work used 200–300 mT/m for the full protocol; a 10-min 80 mT/m protocol reproduced the GM–WM contrast). Compared with the project's CDMD data (Connectom 300 mT/m), the hardware is in range, but the existing data are pulsed and cannot be re-used for this.
2. **DDE with a mixing-time scan (t_m) at fixed b** (Ning 2018; CTI; REEDS-DE). Ning 2018 gives the physics: DDE is more exchange-sensitive at short diffusion time, SDE at long time. Adding one t_m dimension to a DDE acquisition separates exchange (t_m-dependent) from geometry-only restriction (t_m-independent in the limit of near-zero mixing). This is cheap if DDE is available (CTI on clinical 3T has been done, Novello 2022). I rank it second because it needs DDE hardware and the Cai 2022 paper warns that ILT-based DEXSY features can be artefacts; REEDS-DE avoids the ILT but I could not verify its feature.
3. **Extra Delta (diffusion-time) point, the design already in use.** Cheapest on any scanner, but ranks lower for this question: Δ changes both restriction and exchange weights (Γ_SDE ≈ Δ/3 in Ning 2018), and a 2023 snippet says SDE with varied Δ and fixed finite δ conflates them. Varying Δ alone cannot give a signal feature that is unique to exchange.
4. **Varying pulse duration δ at fixed Δ** (inference). Finite-pulse effects change the effective time (Moutal et al.'s Δ − δ/3), which affects restriction and exchange differently only through the finite-pulse terms. This is an untested idea in the sources found; it would be cheap (no hardware change) but the discriminating power is unverified and may be small. Rank 4, pending a simulation.
5. **OGSE at short effective time.** Sensitive to restriction at small length scales (Baron & Beaulieu 2014 mechanism), but the sources I retrieved do not show it separates exchange. I rank it below Δ variation for this specific question because it probes the restriction/S/V dimension, which is the thing we need to *separate out*. Inference: it is a good complement for the disorder side, not a discriminator for exchange.
6. **FEXI / AXR mixing time.** Lowest for this question. Khateri et al. 2022 show AXR depends on geometry as well as permeability, so an AXR number alone cannot be read as exchange in GM. Only useful combined with a geometry-aware model.

Honest summary: the strongest published discriminator is a waveform-design approach (1), with DDE t_m (2) as the cheapest hardware-existing option. Nothing I found shows that a single extra Δ point discriminates.

### Q2. Is "vary Δ at fixed effective diffusion time and fixed b" an established discriminator?

**No precedent found.** The closest items:
- Moutal et al. (arXiv:1911.05386) define an effective exchange time t_d = Δ − δ/3 for finite pulses. That is a definition of the time variable, not a discriminator.
- Chakwizira 2023 uses a 2D parametrisation (V_ω, Γ) that can be read as "fixed Γ, varied V_ω" by design. This is the precedent for the *idea* of holding one weight fixed and varying the other, but it uses waveforms, not Δ.
- A 2023 arXiv snippet says varying Δ at fixed pulse width conflates restriction and exchange, which argues against Δ-only designs for this purpose.

Inference for the project: under the narrow-pulse approximation, Ning's Γ_SDE = Δ/3 means exchange weight is fixed by Δ alone. So "vary δ at fixed Δ" would leave the narrow-pulse exchange weight unchanged while changing the restriction weight through finite-pulse terms. That is the mechanism that would make "fixed Δ, varied δ" a possible discriminator. I found no paper testing it. Treat this as an unverified hypothesis that a simulation can test quickly.

Also relevant: the CDMD protocol uses Δ 19 and 49 ms at fixed δ 8 ms. Under the inference above, the two-Δ gain the project reports is not separable from restriction without a δ variation or a waveform test. This is a critical caveat for the ISMRM claim, and I flag it for the lead rather than as a finding.

### Q3. What do OGSE data imply about kurtosis and diffusivity time dependence in GM below ~15 ms?

Evidence I could verify is thin, and I cannot give a quantitative GM answer from retrieved sources.
- Dai et al. (NeuroImage 2023) report frequency dependence of diffusivity and kurtosis in both WM and GM regions on the MAGNUS head gradient [abstract/snippet]. They also report gradient nonlinearity effects of a few percent on GM diffusivity (snippet). The 6–8% cortical figure is unverified.
- Michael, Hennel, Pruessmann 2022 (MRM 87:2710) map D(f) over an extended frequency range in human brain [snippet]. GM-specific values not retrieved.
- Yang et al. (ISMRM 2020) found strongest kurtosis time-dependence changes in WM (corticospinal tract), not GM [snippet].
- Lee, Papaioannou, Novikov, Fieremans (ISMRM) compare structural disorder and exchange models for MD and kurtosis in 25 GM regions [snippet, numbers not retrieved].

What this implies (inference, not verified against numbers): OGSE in GM is dominated by the kurtosis and diffusivity dispersion in the 5–20 ms range. The project's own claim (kurtosis decreases from Δ 19 to 49 ms, placing the peak at or below ~14–18 ms) is in the same range, so OGSE at matching effective times would be the direct test. If OGSE GM kurtosis is flat or rising at high frequency, that supports a disorder/exchange-independent kurtosis at short times; if it falls, that fits restriction-driven dispersion. I could not check either outcome against a number, so this must be read as a hypothesis to test with the lead's own data, not as a finding.

---

## 3. Gaps and things I could not verify

- Full texts not retrieved: Cai 2022 (Front Phys), Williamson 2019 eLife (only abstract/peer-review snippets), Lasič 2011, Baron & Beaulieu 2014, Dai 2023, Michael 2022, Novello 2022, Chakwizira 2023 human-brain arXiv PDF body. Numbers above from these are either from abstracts or snippets and are marked.
- Novikov 2014: the brief's title "Revealing mesoscopic structural universality with diffusion" did not match the retrieved PNAS/arXiv record, which is titled "Characterizing microstructure of living tissues with time-dependent diffusion". Check whether there are two papers.
- Arbabi 2020, Wu D mouse OGSE, and Hennel F GM results: not found.
- Chakwizira 2025: only the Lund thesis (defended 23 May 2025) was confirmed. No standalone 2025 journal paper was identified.
- Search rate limits: two Williamson/Novello queries returned too_many_requests in the first batch. Re-querying may fill gaps.

## 4. Priority reading list for the lead (in order)
1. Chakwizira 2023 NMR Biomed, PMC10078514 (full text, the framework)
2. Chakwizira 2023 arXiv:2304.02764 PDF (in vivo, 150 waveforms)
3. Ning 2018 J Chem Phys, PMC5821513 (Γ definition, SDE vs DDE)
4. Khateri 2022 NMR Biomed, arXiv:2202.00496 (FEXI confound)
5. Moutal et al. arXiv:1911.05386 (finite-δ Kärger; t_d = Δ − δ/3)
6. Cai 2022 Front Phys, DOI 10.3389/fphy.2022.805793 (REEDS-DE, full text needed)
7. Novello 2022 NeuroImage, DOI 10.1016/j.neuroimage.2022.119137 (μK in human 3T)
8. Michael, Hennel, Pruessmann 2022 MRM, PMC9306807 (OGSE GM, extended frequency)
