# L1: Grey-matter water-exchange models fitted to multi-diffusion-time data

Date of research: 2026-11-12. Read-only literature task. Read-status tags: [full text] = fetched body text; [HTML full text] = fetched arXiv/PMC HTML; [abstract only] = fetched abstract page; [search snippet only] = search result text only. "Unverified" = could not confirm from a primary source.

## 0. Summary

- Human GM exchange times from NEXI-family fits are not stable across protocols: cortex t_ex ranges from ~13 ms (Connectome 2.0, Δ 13–30 ms, Chan et al. 2025) to ~40–60 ms (Connectome 1.0, Δ 20–49 ms, Uhl et al. and Mezzano et al.), and to ~20–30 ms with Rician-corrected magnitude data (Mezzano et al.). Rodent in vivo NEXI cortex: 15–60 ms (Jelescu 2022). Rodent ex vivo SMEX: ~4 ms (Olesen 2022).
- Both Jelescu 2022 and Olesen 2022 say a single diffusion time cannot identify exchange (NEXI) or discriminate SANDI from SMEX. Multi-Δ is explicitly recommended. A controlled "second Δ vs more b" comparison was not found in any paper.
- The dominant unmodelled effects named across the literature are: Rician/noise floor (strongest, quantitatively large), soma restriction and soma–extracellular exchange, dendritic-spine/shaft diffusion-mediated exchange (can mimic permeative exchange, up to 80% bias in NEXI/SMEX per Şimşek et al. 2025), structural disorder along neurites, partial volume with WM, and unequal compartmental T2 (flagged by Chan et al. 2025; not in Jallais et al.).
- Mapping for Q1: NEXI-convention t_ex corresponds to an intracellular exit rate r_ie = (1−f)/t_ex (inference from the NEXI definition). Using f ≈ 0.36 (Uhl Connectome 2.0), t_ex = 13 ms gives r_ie ≈ 49 s^-1 (residence ≈ 20 ms), inside MADI's 35–63 s^-1. t_ex = 40–58 ms gives r_ie ≈ 11–16 s^-1 (residence ≈ 60–90 ms), outside it. The MADI range therefore sits between the two protocol-dependent regimes and depends on which estimate is taken as truth.

## 1. Papers

### 1.1 Jelescu IO, de Skowronski A, Geffroy F, Palombo M, Novikov DS. Neurite Exchange Imaging (NEXI): A minimal model of diffusion in gray matter with inter-compartment water exchange. NeuroImage 2022;256:119277. DOI 10.1016/j.neuroimage.2022.119277. arXiv 2108.06121. PMC10363376 (author manuscript).
- Read: [HTML full text] (PMC author manuscript, first 100k of ~189k chars read; results section and tables covered).
- Species/field: six Wistar rats in vivo, 14 T Bruker, gradients 1 T/m, PGSE-EPI. Ex vivo comparison data cited but not this study's.
- Diffusion times: Δ = 12, 20, 30, 40 ms (datasets 1–3); 11, 25, 45 ms (dataset 4); 10–40 ms (dataset 5); 10–45 ms (dataset 6). δ = 4–4.5 ms. b up to 10 ms/µm² (datasets 1–4), up to 2.5 (datasets 5–6). 24 directions per shell.
- Parameters: f (neurite fraction), D_i∥, D_e, t_ex.
- Definition: t_ex = 1/r, with r = r_ie + r_ei, detailed balance f·r_ie = (1−f)·r_ei. So t_ex is the inverse of the sum of both exchange rates (not a single-direction residence time).
- Reported t_ex: cortex 15–60 ms across abstract/discussion; Table 2 (rat cortex mean) NEXI 43 ± 8, NEXI_dot 21 ± 9, NEXI_rm 22 ± 6 ms; K(t) fit gives 21 ± 4 ms. Hippocampus K(t) 16 ± 3 ms, NEXI 25–65 ms. WM: >80 ms (~35% uncertainty). Ex vivo (other source, not this study): 3–5 ms.
- Precision/degeneracy: single Δ at SNR 100: "Di,∥ and tex could not be estimated, irrespective of the diffusion time." Joint multi-Δ fit "significantly improved the precision on f and tex." Di,∥ "remained the most challenging parameter." Multi-b multi-t "best suited to estimate NEXI model parameters reliably." b-range benefit "critical between 2.5 and 6 ms/µm², but only marginal beyond." Simulated t_ex plateaus for truths ≥80 ms because the 12–40 ms window is too short.
- Protocol comparison: yes, indirectly (datasets with 3–4 Δ vs 6 Δ; single-Δ simulation). No direct 2-Δ vs more-b controlled comparison.
- Unmodelled: pulse-width/NPA approximations (narrow pulse); soma not treated explicitly; Rician not corrected in NEXI (NEXI_rm variant added and performed better).

### 1.2 Olesen JL, Østergaard L, Shemesh N, Jespersen SN. Diffusion time dependence, power-law scaling, and exchange in gray matter. NeuroImage 2022;251:118976. DOI 10.1016/j.neuroimage.2022.118976. arXiv 2108.09983. PMC8961002.
- Read: [HTML full text] (first 100k of ~154k chars). The SMEX-specific parts were covered.
- Species/field: ex vivo rat brain, 16.4 T Bruker, Micro5 probe, gradients up to 3000 mT/m, 37 °C; N=4 specimens (main specimen 1). Simulations on NeuroMorpho human pyramidal neurons. Not in vivo.
- Diffusion times: Δ = 16, 11, 7.5 ms; δ = 4.5 ms; b = 0.1–5 ms/µm² then linearly spaced in b^-1/2 up to b_max = 100 ms/µm².
- Model SMEX: exchange between sticks and extracellular water (Kärger); soma not explicit (lumped with extracellular). Parameters: f_e, D_e, f_n, D_n, τ_n, f_im. Text does not give an explicit formula for τ_n; described as "mean neurite residence time." Implicit definition: exit rate from the neurite compartment, consistent with a two-site Kärger model (inference).
- Reported τ_n in GM (ex vivo): SMEX ≈ 4 ms (main), Table 1 range 3.8–4.5; SANDIX 3.8–5.1; eSANDIX 3.6–4.4; cortex sub-ROI 4.5; amygdala 3.5; specimen 2: 5.6–10.7; specimen 3: 2.7–4.5; specimen 4: 4.2–5.7 ms. Literature comparison: roughly 10 to >100 ms, closest "9 ± 2 ms (Williamson et al.)".
- Exchange signature: dominant exchange gives signal decreasing with Δ at fixed b; SANDI (no exchange) predicts increase. GM diffusivity changes ~5% from 7.5 to 16 ms, kurtosis ~32%.
- Identifiability: fitting at a single Δ is "problematic for model discrimination" (SANDI and SMEX both fit Δ=16 ms data). "Clinical implementation of SMEX requires at minimum a second SANDI-like measurement at another diffusion time." Many-Δ at single b suggested; soma radius degeneracy may need double diffusion encoding or b-tensor.
- Unmodelled: soma (signal dominated by neurite only at high b, soma attenuation); structural disorder (curvature/branching do not break the stick power law in impermeable neurites in simulation; structural effects expected to dominate at short t); Rician corrected (Koay–Basser) after MP-PCA; immobile f_im <1% in GM; soma–extracellular exchange neglected; soma radius likely overestimated (~11.1 vs 11.8 µm, simulated).
- Authors' caveat: "non-exchanging non-Gaussian compartments cannot be fully excluded."

### 1.3 Uhl Q, Pavan T, Molendowska M, Jones DK, Palombo M, Jelescu IO. Quantifying human gray matter microstructure using NEXI and 300 mT/m gradients. Imaging Neuroscience 2024;2:imag_a_00104 (DOI 10.1162/imag_a_00104). Preprint arXiv 2307.09492.
- Read: the journal PDF returned HTTP 403 [unavailable]; the arXiv abstract page [abstract only] and arXiv PDF [partial, not readable] were read. Journal-version numbers are [search snippet only].
- Species/field: human in vivo, 3T Connectom, 300 mT/m. b 0–7.5 ms/µm²; Δ 20–49 ms; expected cortical t_ex 10–50 ms.
- Model variants: NEXI, NEXI_dot, NEXI_RM and NEXI_dot,RM (Rician-corrected). Abstract: "The better performance of NEXI_RM highlights the importance of correcting for Rician bias." Abstract: "NEXI parameter estimation requires multi-shell multi-diffusion time data."
- Cortical t_ex values: NOT verified (arXiv PDF unreadable; journal PDF blocked). Do not quote numbers from this paper until read.
- Degeneracy/repeatability: scan-rescan vs between-subject variability compared; numbers not verified.

### 1.4 Uhl Q et al. (Connectome 2.0 reduced protocol; arXiv 2509.09513, "Explainable AI for Accelerated Microstructure Imaging: A SHAP-Guided Protocol on the Connectome 2.0 scanner"; journal status unverified).
- Read: [HTML full text] (arXiv v1 HTML, first 100k of ~189k chars).
- Species/field: human in vivo, MAGNETOM Connectom.X, 500 mT/m, 600 T/m/s. Single-shot SE-EPI, 2 mm iso, TR/TE 3300/66.
- Full protocol: 15 (b,Δ) features, b 1.0–12.5 ms/µm², Δ 12–45 ms, δ = 5 ms, 20–64 directions, ~27 min. Reduced protocol: 8 (b,Δ) features, 250 directions, five Δ values (12, 15, 20, 27, 45), 14 min.
- Cortical t_ex: text says "around 40 ms" (f ≈ 0.36, D_e ≈ 0.9 µm²/ms). Tables S1/S2 say 55.7 ms (mode) and 57.9 ms (mean of DKT medians; CI 23.2–150). Internal inconsistency; flag.
- Protocol comparison: a "naive" protocol with only two Δ (27, 45 ms) had t_ex RMSD 2.4× the reduced protocol ("lacks Δ diversity, reducing sensitivity to exchange"). This is the closest explicit two-Δ-vs-optimised test found, but it confounds Δ count with the choice of b and Δ values; it is not a fewer-Δ vs more-Δ comparison at matched b.
- Clinical scanners: "Siemens Prisma-class scanners (maximum 80 mT/m) require longer δ and Δ to reach high b-values, reducing sensitivity to short-time exchange processes and violating the NPA that underlies the NEXI model." Authors suggest SMEX (handles finite pulses) for clinical use.

### 1.5 Chan K-S, Ma Y, Lee H, Marques JP, Olesen JL, Coelho S, Novikov DS, Jespersen SN, Huang SY, Lee H-H. In vivo human neurite exchange time imaging at 500 mT/m diffusion gradients. Imaging Neuroscience 2025;3:imag_a_00544 (DOI 10.1162/imag_a_00544). bioRxiv 10.1101/2024.12.13.628450. PMC12302768.
- Read: [HTML full text] (first 100k of ~177k chars).
- Species/field: human in vivo, Connectome 2.0, 3T, 500 mT/m, 600 T/m/s.
- Protocols: Connectome 2.0: δ 6 ms, Δ = 13, 21, 30 ms, b up to 17.5 ms/µm²; Connectome 1.0-compatible: δ 10 ms, Δ = 21, 30, 40 ms. Full protocol 15 b-values × 64 directions × 3 Δ, >80 min.
- Models: NEXI (narrow-pulse analytic) and SMEX (numerical), NLLS and GPU "askAdam" solvers.
- Cortical t_ex (Connectome 2.0): median 13 ± 8 ms (IQR), ribbon-wide; solver-specific 13.1–13.3 ms. Motor, somatosensory, visual cortex longer. ROI range 14.9 ms (frontal) to 33.5 ms (occipital).
- Connectome 1.0-compatible protocol gave ~2.67× longer t_ex with ordinary NEXI on denoised data, and ~1.54× with Rician-mean model on non-denoised data. Quote: "more prone to residual noise floor biases due to the small time-dependent signal contrasts" when t_ex ≤ 20 ms. Conclusion: addressing the noise floor is "crucial to measure the short exchange time (≤20 ms)."
- Degeneracy: D_n least robust, often hitting the 3 µm²/ms upper bound.
- Unmodelled: soma not explicit ("does not explicitly account for water diffusion within the soma"); no transverse relaxation difference ("does not account for the potential transverse relaxation time differences between the two compartments"); myelinated fibres at high b; microscopic kurtosis; dendritic spines; partial volume at 2 mm.
- Note: the researcher's brief lists "Chan KS et al. 2025" as in vivo NEXI at Connectome 2.0; this is the matching paper. No separate SANDIX-on-Connectome-2.0 paper was found.

### 1.6 Jallais M, Uhl Q, Pavan T, Molendowska M, Jones DK, Jelescu I, Palombo M. Bayesian insights into exchange and restriction in gray matter diffusion MRI. arXiv 2508.19478 (v2 Dec 2025; v3 June 2026). Imaging Neuroscience 2026 vol 4 IMAG.a.1317 per search snippet (unverified in full text).
- Read: [HTML full text] (arXiv v2 HTML, first 100k of ~113k chars).
- Method: µGUIDE deep-learning Bayesian inference; posteriors; degeneracy = multimodal posteriors.
- Models: NEXI (4 parameters: t_ex, D_n∥, D_e, f_n); SANDIX (6 parameters: adds r_s, f_s; built on SMEX).
- Data: ex vivo 16.4 T, δ 4.5 ms, Δ = 16, 11, 7.5 ms, b 0.1–5 plus higher; "Connectom" protocol 3T, 300 mT/m, δ 9 ms, Δ = 20, 29, 39, 49 ms, b 1–7.5; in vivo 4 volunteers, 45 min.
- Results: t_ex and r_s "are often associated with high uncertainty and estimation bias" (abstract quote). Under realistic noise, t_ex is hard to estimate for t_ex > sampled Δ. Connectom protocol: 2.5× more t_ex degeneracies than the extensive protocol, ~3× higher NEXI t_ex uncertainty. In vivo: only 41% (NEXI) and 27% (SANDIX) voxels have t_ex uncertainty <10%; MAP means 5.51 ms (NEXI), 7.24 ms (SANDIX) among those voxels. High-t_ex tail (~125 ms) attributed to WM partial volume. r_s uncertain above 17 µm; f_s 15% of voxels <10%.
- Unmodelled: noise (median SNR 36 in simulation); soma–extracellular exchange neglected; soma–neurite exchange neglected <20 ms; partial volume; structural disorder cited but not modelled; PGSE only. Unequal T2 not discussed.
- Relevance: directly supports "two-Δ/four-Δ protocols give uncertain t_ex", at the level of posteriors. Degeneracy counts in vivo are low (1.76% NEXI t_ex) but the authors stress low counts do not imply low uncertainty.

### 1.7 Mezzano S, Uhl Q, Pavan T, Nguyen-Duc J, Lee H, Huang SY, Jelescu IO. Comparative systematic analysis of gray matter biophysical models on a public dataset. bioRxiv 10.1101/2025.06.19.660512 (v1, June 2025). Claimed MRM July 2026 in a news aggregator only: UNVERIFIED. The publication status must be confirmed before citing as MRM.
- Read: [HTML/PDF full text] (first 100k of ~113k chars, via bioRxiv full-text PDF).
- Dataset: CDMD, 3T Connectom, 300 mT/m; 26 subjects magnitude, 14 real-valued (phase available). Δ = 19 and 49 ms; δ = 8 ms; b 0.05–6 (Δ 19) and 0.2–17.8 (Δ 49); 32 or 64 directions plus 50 b=0; 55 min. Same dataset as our analysis.
- Models: NEXI and SMEX (f, D_i, D_e, t_ex); SANDI (f, F_s, D_i, D_e, R_s; no exchange); SANDIX (six parameters). Gray Matter Swiss Knife, NLLS grid search.
- Cortical t_ex: NEXI 68.8 ms (real-valued) vs 29.3 ms (magnitude, Rician mean-corrected); SMEX 41.4 vs 21.1; SANDIX 40.1 vs 25.9. Previous magnitude NEXI reports 36–42 ms. CIs in Table 1 not extracted.
- Fit: AICc ranking NEXI best, then SANDI≈SMEX, SANDIX worst. Quotes: "NEXI is better than SMEX, SANDI and SANDIX at fitting the measured signal"; "SANDIX was the hardest model to fit due to the increased number of parameters to estimate."
- Noise: "Removing or accounting for the Rician noise floor has been shown to be critical" (Sec 3.2); "It is therefore recommended to implement a Rician mean correction on magnitude data" (Sec 5). Real-valued data gave higher t_ex, wider CIs, poorer fit.
- Two-Δ: "establishes the feasibility of estimating exchange models from only two diffusion times" (abstract; authors present as proof of concept). For SANDI, two Δ caused predicted signals to overlap/swap, so authors recommend a single Δ = 19 ms for SANDI (F_s ≈ 16%, R_s ≈ 9.5 µm). D_i least robust (often at upper bound).
- Limitations: no in vivo ground truth (simulation only, SMEX-generated signals); acquisition "remains lengthy and limits feasibility in clinical environments"; young adults only.

### 1.8 Dong T, Lee H-H, Zang H, Lee H, Tian Q, Wan L, Fan Q, Huang SY. In vivo cortical microstructure mapping using high-gradient diffusion MRI accounting for intercompartmental water exchange effects. NeuroImage 2025 (July). DOI 10.1016/j.neuroimage.2025.121258 (per search record). ScienceDirect PII S1053811925002617.
- Read: [search snippet only]; ScienceDirect and ORCA PDF returned HTTP 403. Numbers not verified.
- Corrections to brief: the brief says "MCMC"; no snippet mentions MCMC, so this is unverified. The model is SANDIX (SANDI + anisotropic Kärger exchange); the brief's "SANDIX-type" matches. Volume 314 and article 121258 are not confirmed from the snippet, but the DOI with 121258 is from the record.
- Data: 13 healthy adults, 3T Connectome, 300 mT/m. Reports exchange times differing between GM and WM. Monte Carlo simulations suggest the framework separates exchange from soma and neurite fractions, "measured exchange times, however, need cautious interpretation" (snippet). No numeric t_ex values verified.

### 1.9 Lee H-H, Novikov DS, Fieremans E, Huang SY. Revealing membrane integrity and cell size from diffusion kurtosis time dependence. Magnetic Resonance in Medicine 2025;93(3):1329–1347. DOI 10.1002/mrm.30335. Epub 29 Oct 2024.
- Read: PubMed page blocked (cookie notice) [not read]. The formula below is from the ISMRM 2024 abstract (cds.ismrm.org proceedings 0932, 24MProceedings/PDFfiles/0932_3VPtd1Qb2) [abstract only]. The MRM text is unverified and may differ.
- Formula (ISMRM 2024 abstract): t_peak ∝ [f(1−f)]^α_f · κ^α_κ · d^α_d with fitted α_f = 0.54 ± 0.59, α_κ = −0.52 ± 0.04, α_d = 1.47 ± 0.06. Rounded: t_peak ≈ √(3f · t_ex · t_c) = [f(1−f)(d/2)³ / (κ D₀,in)]^½.
- Definitions: correlation time t_c = R²/D₀,in ("time to diffuse across the cell once"); exchange time t_ex = (1−f)/r_i→o, with r_i→o = κ(S/V)_in and (S/V)_in = 3/R for a sphere ("time to exchange between intra- and extra-cellular space"). The abstract/text does not define a separate residence time; the MADI-style "residence time" is 1/r_i→o = t_ex/(1−f) (inference).
- Substrate: randomly packed, densely packed identical spheres (999 per packing, periodic; 96 geometries), d = 5–15 µm, f = 0.3–0.6, κ = 0–0.05 µm/ms, D₀,in = 1, D₀,out = 2 µm²/ms. Not neurites; not GM directly.
- Numeric t_ex values in ms: not in the abstract.
- Note: a different convention exists (t_peak defined as time reaching 90% of max in another paper); check which applies before use.

### 1.10 Lee HH, Papaioannou A, Novikov DS, Fieremans E. In vivo observation and biophysical interpretation of time-dependent diffusion in human cortical gray matter. NeuroImage 2020;222:117054. PMC7736473. arXiv 2001.06529.
- Read: [HTML full text] (first 100k of ~155k chars).
- Species/field: human in vivo, 10 volunteers, Siemens Prisma 3T, monopolar PGSE, δ = 15 ms, TE 150 ms. Gradient hardware not specified in text.
- Diffusion times t = Δ 21.2–100 ms (10 values). b = 0.1, 0.4, 1.0, 1.5 ms/µm², 64 directions.
- Results: K(t) time dependence "distinct" and significant; D(t) "weak and noisy". Fit K(t) = K∞ + c_K t^(−ϑ): ϑ = 0.56, K∞ = 0.68. Conclusion: "structural disorder along neurites is mainly responsible." "Although we cannot exclude exchange as a contributing factor." Kärger model "less consistent with the data."
- Exchange times from Kärger fit: τ_ex ≈ 11 ms with K∞ (χ²/DOF 0.97); ≈250 ms without K∞ (χ²/DOF ≈3.2). Authors: both "out of the range of our measurements... hence their reliability cannot be high." Power-law forms (t^-1/2, t^-1, ln t / t) fit about equally; model selection "not statistically confident."
- Protocol: single-Δ-range only; no fewer-vs-more Δ comparison.
- Relevance: this is the most explicit statement that the time dependence in human GM can be explained by structural disorder, with exchange not excluded; the only human in vivo multi-t study in this set without an exchange model fit.

### 1.11 Şimşek K, Chakwizira A, Nilsson M, Palombo M. The role of dendritic spines in water exchange measurements with diffusion MRI: time-dependent single diffusion encoding MRI. arXiv 2506.18229 (June 2025). Journal status unverified.
- Read: [abstract only] (arXiv abstract page).
- Claim: impermeable spiny dendrites produce time-dependent SDE signals that mimic permeative exchange; spine–shaft exchange times 3–26 ms (Monte Carlo + narrow escape theory). "Unaccounted diffusion-mediated exchange introduces up to 80% bias in NEXI/SMEX model estimates." Also biases a modified two-compartment Kärger model; the extended three-compartment model "cannot uniquely separate membrane permeability from spine volume effects."
- Relevance: strongest counter-argument to reading exchange times as permeability; directly applicable to Q3.

### 1.12 Other leads
- Uhl Q et al. ISMRM 2024, Generalized Exchange Model (GEM): three compartments (soma, neurites, extracellular), each exchanging with extracellular; proposed to unify GM models. Search snippet only; the ISMRM 2024 abstract ID (3455) is inferred from the search result and is unverified.
- Connectome 2.0 TENEXI (ISMRM 2024 #3468; Chan KS et al. co-author): joint t_ex and compartmental T2 estimation with multiple Δ and TE. Search snippet only. This is the only source found that addresses unequal T2 explicitly.
- ISMRM 2024 #0644 (Connectome 2.0, 5 subjects, Δ 13–30 ms): t_ex ≈ 16 ms (abstract) / ≈10 ms (proceedings), predecessor of Chan 2025. Search snippet only.
- Olesen et al. ISMRM 2022 (in vivo rat cortex SMEX): τ_n ≈ 2 ms. Search snippet only; unverified.
- "Water exchange time between gray matter compartments in vivo?" (Jelescu/Novikov ISMRM abstract): not found; unverified.
- arXiv 2508.19478 and Imaging Neuroscience "IMAG.a.1317": see 1.6.
- "imag.a.1380" (brief's DOI): not found in any search. The closest verified Imaging Neuroscience article is Uhl 2024 (imag_a_00104). Treat the 2026 DOI as unverified.
- "Chan KS et al. 2025 SANDIX on Connectome 2.0": not found; only Chan 2025 NEXI (1.5).
- No 2025–2026 paper named "eSANDIX" or "GEM" as a stand-alone journal article was verified; eSANDIX appears in Olesen 2022 (1.2) as a variant (3.6–4.4 ms in GM). "Soma and neurite density with exchange": SANDIX (Dong 2025; Jallais 2026) is the closest.

## 2. Answers to the specific questions

### Q1. Range of GM exchange times and comparison with MADI k_io 35–63 s^-1

Reported values (definitions differ, see below):

| Study | Species / field | Δ (ms) | Model | Cortex / GM t_ex (ms) |
|---|---|---|---|---|
| Jelescu 2022 [1.1] | rat in vivo, 14 T | 10–45 | NEXI | cortex 15–60 (NEXI 43±8, NEXI_rm 22±6); hippocampus 16–28 |
| Olesen 2022 [1.2] | rat ex vivo, 16.4 T | 7.5–16 | SMEX/SANDIX | τ_n ≈ 4 (3.8–5.1) |
| Uhl 2024 [1.3] | human, 3T Connectom | 20–49 | NEXI variants | expected 10–50 (values not verified) |
| Uhl 2025 preprint [1.4] | human, C2.0 500 mT/m | 12–45 | NEXI | ~40 text; 55.7–57.9 tables |
| Chan 2025 [1.5] | human, C2.0 500 mT/m | 13, 21, 30 | NEXI/SMEX | 13 ± 8 (median, IQR); ROI 15–34 |
| Chan 2025 [1.5] | same, C1.0-compatible | 21, 30, 40 | NEXI | ~2.7× the C2.0 value |
| Jallais 2026 [1.6] | human, 3T Connectom | 20–49 | NEXI | voxel MAP ~5.5 (only the 41% with <10% uncertainty); ~125 tail |
| Mezzano 2025 [1.7] | human, CDMD 3T Connectom | 19, 49 | NEXI | 68.8 (real) / 29.3 (magnitude, Rician-corrected); SMEX 41.4 / 21.1; SANDIX 40.1 / 25.9 |
| Dong 2025 [1.8] | human, 3T Connectom, 13 subj | not verified | SANDIX | not verified |
| Lee 2020 [1.10] | human, 3T Prisma | 21–100 | Kärger | τ_ex 11 (with K∞) or 250 (without); both out of range |

Definitions (critical for comparison):
- NEXI t_ex = 1/(r_ie + r_ei), with f·r_ie = (1−f)·r_ei (Jelescu 2022, Methods). It is the inverse of the total two-way exchange rate. Its direct relation to a one-way intracellular residence time is r_ie = (1−f)/t_ex (inference from the definition and detailed balance). Here f is the neurite fraction, not the intracellular fraction.
- SMEX τ_n: "mean neurite residence time", no explicit formula given in Olesen 2022 (inference: exit-rate-based, one-way).
- Lee 2025 (MRM, via ISMRM abstract): t_ex = (1−f)/r_i→o (one-way intracellular exit rate, with f the intracellular fraction), and t_c = R²/D₀,in. This is the same physics as MADI's v_i-based picture, and the residence time is 1/r_i→o = t_ex/(1−f) (inference).
- MADI k_io (efflux rate constant, s^-1) and τ = 1/k_io: 35–63 s^-1 → 16–29 ms.

Conversion (inference, with NEXI f ≈ 0.36 from Uhl 2025; uses r_ie = (1−f)/t_ex):
- t_ex = 13 ms (Chan 2025 C2.0): r_ie ≈ 0.64/0.013 ≈ 49 s^-1 (residence ≈ 20 ms). Inside the MADI range.
- t_ex = 21–30 ms (Mezzano magnitude; Chan C1.0 protocol gives ~35): r_ie ≈ 21–30 s^-1 (residence 33–48 ms). Below the MADI range.
- t_ex = 40–58 ms (Uhl 2025; Mezzano real-valued): r_ie ≈ 11–16 s^-1 (residence 60–90 ms). Well below the MADI range.
- Rodent in vivo NEXI 15–60 ms (Jelescu): r_ie ≈ 11–43 s^-1 for f ≈ 0.36 (inference only; f differs by species).
- Rodent ex vivo SMEX ~4 ms: r_ie ≈ 160 s^-1 (residence ≈ 6 ms). Far faster than MADI.

Reading: the MADI 35–63 s^-1 range is reached by the human estimate only in the best-controlled, low-noise-bias protocol (Chan 2025 at 500 mT/m, t_ex ≈ 13 ms). It is not supported by the Connectom 1.0-class protocols, which give 40–60 ms, and those are the same protocols where the noise-floor and degeneracy problems are largest. Caveat: the mapping assumes that MADI's k_io and NEXI's r_ie are the same one-way intracellular exit rate. MADI's model is isotropic-cell Monte Carlo with v_i 0.4–0.99, not neurites with f ≈ 0.36; they are not the same compartment decomposition, so this comparison is order-of-magnitude only.

### Q2. Has anyone shown explicitly that a second Δ (not more b) makes exchange/size identifiable?

Closest statements (none is a controlled test of a second Δ vs more b at matched total measurements):
- Jelescu 2022 [1.1]: single-Δ simulations: "Di,∥ and tex could not be estimated, irrespective of the diffusion time." Multi-Δ "significantly improved the precision on f and tex"; "Benefit is critical between 2.5 and 6 ms/µm², but only marginal beyond" (b-range statement, not Δ).
- Olesen 2022 [1.2]: at single Δ, SANDI and SMEX cannot be discriminated; "Clinical implementation of SMEX requires at minimum a second SANDI-like measurement at another diffusion time."
- Mezzano 2025 [1.7]: "establishes the feasibility of estimating exchange models from only two diffusion times" (proof of concept, no comparison with a one-Δ protocol at matched b-count). For SANDI, two Δ gave overlapping/swapped predicted signals, so a single Δ was recommended for that model.
- Uhl 2025 [1.4]: naive protocol with only Δ = 27 and 45 ms had 2.4× t_ex RMSD vs optimised 5-Δ protocol: "lacks Δ diversity, reducing sensitivity to exchange." The authors also state Δ diversity alone does not explain the advantage (the FIM-optimised protocol with diverse Δ did worse than the XAI one).
- Chan 2025 [1.5]: protocol uses 3 Δ; limitation section states the protocol took >80 min; no 2-Δ arm.
- Jallais 2026 [1.6]: four-Δ Connectom protocol still gives 2.5× more t_ex degeneracies and ~3× uncertainty than the extensive protocol. Shows that more Δ does not remove the problem under realistic noise; no matched b-only control.
- Lee 2025 MRM / ISMRM 2024 [1.9]: t_peak as a function of kurtosis time-dependence over a range of Δ gives t_ex and t_c jointly, but this is a model-based simulation statement, not an identifiability test.

Gap: no paper found that holds total measurements fixed and compares "more b at one Δ" with "more b split over two Δ". The researcher's audit result would be the first such controlled comparison in GM as far as these sources show (inference).

### Q3. Dominant unmodelled effects named by these papers

1. Rician / noise floor. Strongest quantitative effect in this set. Mezzano: NEXI t_ex 68.8 ms (real) vs 29.3 (magnitude + Rician correction); "Removing or accounting for the Rician noise floor has been shown to be critical." Chan 2025: C1.0-compatible protocol ~2.7× longer t_ex; noise-floor bias for t_ex ≤ 20 ms. Uhl 2024: NEXI_RM best. Jallais: noise hides degeneracies by merging peaks. Olesen 2022: Koay–Basser correction. Jelescu 2022 did not model it (NEXI_rm added later).
2. Soma restriction and soma–extracellular exchange. Olesen: soma obscures neurite signal at ordinary b; soma exchange neglected in SANDIX; soma radius likely overestimated (~11.8 vs 11.1 µm simulated). Chan: NEXI does not model soma. Jallais: soma–extracellular exchange neglected; soma–neurite exchange negligible <20 ms (an assumption that conflicts with the fast-exchange regime of interest); soma radius uncertain above 17 µm. Dong 2025 (unverified): Monte Carlo suggests separation of exchange from soma fraction.
3. Dendritic spine / shaft diffusion-mediated exchange. Şimşek et al. 2025: impermeable spines mimic permeative exchange; up to 80% bias in NEXI/SMEX. Chan 2025 lists spines among possible contributors to the observed bias. This is an alternative explanation for the exchange signal itself.
4. Structural disorder along neurites. Lee 2020: time dependence "mainly" from structural disorder; exchange "less consistent" but not excluded. Olesen 2022: curvature/branching do not break the stick power law in impermeable neurites in simulation, but structural effects expected to dominate at short t, and non-exchanging non-Gaussian compartments cannot be fully excluded.
5. Partial volume. Jallais: high t_ex tail (~125 ms) attributed to WM partial volume; Chan: CSF/WM partial volume at 2 mm; cortical thickness did not correlate with t_ex.
6. Unequal compartmental T2. Chan 2025 explicitly lists it as not modelled. TENEXI (ISMRM 2024 abstract; search snippet) addresses it. Jallais 2026 does not discuss it (my reading). Mezzano does not discuss it.
7. Finite pulse width / NPA. Uhl 2025: Prisma-class gradients (80 mT/m) violate the narrow-pulse approximation underlying NEXI, reducing sensitivity to short-time exchange; SMEX suggested. Relevant to any clinical-scanner comparison.
8. Myelinated fibres at very high b (Chan 2025).

## 3. Source status and open items

- Verified with full or HTML text: Jelescu 2022, Olesen 2022, Lee 2020, Uhl 2025 (arXiv 2509.09513), Chan 2025, Jallais 2026 (arXiv v2), Mezzano 2025 (bioRxiv).
- Abstract only: Şimşek 2025 (arXiv 2506.18229); Lee 2025 MRM via ISMRM 2024 abstract (formula is from the abstract, not the MRM text).
- Blocked or unreadable: Uhl 2024 journal PDF (HTTP 403) and arXiv 2307.09492 PDF (unreadable binary); Dong 2025 (ScienceDirect and ORCA, HTTP 403); Lee 2025 PubMed (cookie wall); "Uhl 2026 imag.a.1380" not found (closest: imag_a_00104 and IMAG.a.1317).
- Unverified claims in the brief: "Dong 2025 MCMC" (not supported by any snippet); "Mezzano MRM 2026" (only a news aggregator; bioRxiv status confirmed); "Uhl 2026 imag.a.1380 reduced/optimised protocol on clinical scanners" (not found; the clinical-scanner NEXI work verified is the 2024 Uhl paper and the 2025 Connectome 2.0 preprint, which states clinical 80 mT/m scanners are unsuitable).
- Not found: a dedicated 2025–2026 "SANDIX on Connectome 2.0" paper with Chan as first author; "eSANDIX" as a stand-alone journal article; "water exchange time between GM compartments in vivo?" ISMRM abstract.
- Suggested follow-up if needed: read Mezzano Table 1 (CIs for t_ex) and the Uhl 2024 journal Results (cortical t_ex and CV); Dong 2025 full text for the 13-subject exchange values; the Lee 2025 MRM Methods for the exact t_peak convention.
