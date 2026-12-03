# L12 - Prior art for the window-dependence observation (12 Nov 2026)

Tags: [full text] = read in full (PMC/arXiv text fetched); [HTML full text] = PMC HTML; [abstract only]; [snippet only] = search-result text only.
Search budget: all 10 WebSearch calls used; further evidence came from WebFetch of named papers. Some full-text fetches failed (noted per item). No numbers below were taken from memory.

Observation under test (from BRIEF3): CDMD (Delta 19/49, delta 8) vs Connectome 2.0 (Delta 13/30, delta 6) at identical b-values: S at b 4250 nearly flat with t (exponent ~0.12-0.16); single-size permeable-cell fit returns V ~0.5x and k_io ~1.6x when t is 0.64x shorter.

---

## Q1. Lee HH, Papaioannou A, Novikov DS, Fieremans E (2020) - human cortex time dependence

**Bibliography.** Lee HH, Papaioannou A, Novikov DS, Fieremans E. "In vivo observation and biophysical interpretation of time-dependent diffusion in human cortical gray matter." NeuroImage 2020;222:117054. doi:10.1016/j.neuroimage.2020.117054. PMID 32585341; PMCID PMC7736473. arXiv:2001.06529.
- URLs: https://pmc.ncbi.nlm.nih.gov/articles/PMC7736473 ; https://arxiv.org/pdf/2001.06529 (PDF returned as binary, not read; arXiv abstract page and ar5iv exist).
- Read status: [HTML full text] (PMC, first 100k of 155k characters; the last 55k chars were not read, which includes the end of the discussion). Citation verified via Europe PMC metadata.

**Acquisition (Sec 3.1).** Siemens Prisma 3T; monopolar PGSE (Siemens WIP 511E); TE 150 ms, TR 5000 ms, 2 mm isotropic; diffusion times t = 21.2, 22, 24, 26, 28.6, 35, 40, 50, 75, 100 ms; delta = 15 ms; b = 0.1, 0.4, 1.0, 1.5 ms/um^2 (i.e. 100-1500 s/mm^2; NOT 2400-4250); 64 directions; 10 healthy volunteers (23-30 y). Phantom (ice water): D0 = 1.1 um^2/ms, K = 0.01, no artefactual time dependence.

**What they found.**
- D(t): "relatively weak time-dependence" (Fig. 3 caption: "a weak and noisy time-dependence"). No numerical D(t) exponent reported.
- K(t): three-parameter fit gave exponent theta = 0.56 (c_K = 0.70, K_inf = 0.68, chi2/DOF = 1.04). No standard error for theta is given in the text; per-subject values are only in Fig. 4.
- Abstract/Sec 4: "Significant diffusivity and kurtosis time-dependence is observed for t=21.2-100 ms" (quoted from search/abstract; verify).

**Interpretation.** Favoured: structural disorder along neurites. Conclusions: "The estimated dynamical exponent theta ~ 1/2 suggests that diffusion along neurites is affected by short-range disorder." Exchange considered, not excluded: human GM "may be in the crossover regime".
- Karger exchange fits: with a constant K_inf, tau_ex ~ 11 ms (chi2/DOF ~0.97); with K_inf = 0, tau_ex ~ 250 ms (chi2/DOF ~3.2 in Sec 4.3, stated as 3/2 in Sec 5 - internal inconsistency). The authors say both estimates are "out of the range of our measurements" (21.2-100 ms).
- Internal inconsistency: Sec 5 says the neurite scenario predicts theta = 1.2 and calls 0.56 "sufficiently close"; Sec 2 and Conclusions tie 1D short-range disorder to theta = 1/2. Verify in full text before citing.

**Inference (mine).** This is the closest direct human-cortex precedent for time-dependence over 21-100 ms, but at b <= 1500 s/mm^2 and with kurtosis, not signal at b 2400-4250. Its exchange estimate (11 ms) lies below the measured window, so it does not show whether a fitted exchange time tracks the window. The paper treats the exponent as a property of tissue, not of the window; the present observation is a fit result that depends on window. Interesting point: their exponent (0.56) is a kurtosis exponent, while the observation is a signal exponent at fixed b; the two are related but not identical.

---

## Q2. Structural-exponent theory: Novikov et al. 2014 (PNAS); Novikov et al. 2019 (NMR Biomed); Burcaw et al. 2015

**(a) Novikov DS, Jensen JH, Helpern JA, Fieremans E. "Revealing mesoscopic structural universality with diffusion." PNAS 2014;111(14):5088-5093. doi:10.1073/pnas.1316944111. arXiv:1210.3014 ("Characterizing microstructure of living tissues with time-dependent diffusion").**
- Read status: [snippet only] for the PNAS paper (search summary). arXiv abstract page fetched: [abstract only] (the page did not state the exponent relation or 1D value).
- Snippet-level claim: theta = (p + d)/2, p = structural exponent, d = dimension; exponent identifies mesoscopic structure. Verify.

**(b) Novikov DS, Fieremans E, Jespersen SN, Kiselev VG. "Quantifying brain microstructure with diffusion MRI: Theory and parameter estimation." NMR Biomed 2019;32(4):e3998. doi:10.1002/nbm.3998. PMCID PMC6481929. arXiv:1612.02059.**
- Read status: [HTML full text] (PMC, first 100k of 438k characters; relevant sections fetched). Verified passages:
  - Sec 2.4.1, Eq. 2.28: theta = (p + d)/2 (structural exponent p, dynamical exponent theta).
  - Eq. 2.29: for uncorrelated disorder (p = 0), theta = d/2; short-range disordered structures have D_inst(t) ~ D_inf + const*t^(-d/2).
  - Eq. 2.27: D_inst(t) ~ D_inf + const*t^(-theta), theta > 0; the exponent "manifests itself in the power law tail of the molecular velocity autocorrelation function" (Eq. 2.30).
  - "The latter exponent is universal, i.e., is independent of microscopic details" (Sec 2.4.1).
  - Sec 1.9: "usually cell size is well defined (for a given tissue type)"; fractal self-similarity mentioned as a contrast case.
- Not found: an explicit statement "d = 1, p = 0 gives theta = 1/2" (follows by substitution, not quoted); a statement that scale-free behaviour makes a characteristic size ill-defined. The review's stance is that cell size is well-defined for a tissue type.

**(c) Burcaw LM, Fieremans E, Novikov DS. "Mesoscopic structure of neuronal tracts from time-dependent diffusion." NeuroImage 2015;114:532-543 (volume/pages from memory of the record - verify). PMCID PMC4446209 (author manuscript).**
- Read status: [HTML full text] (author manuscript, first 100k of 169k characters).
- Verified: "in d spatial dimensions, generalizing earlier approaches" for theta = (p+d)/2; for non-parallel fibres, intra-neurite water may dominate the time dependence because of "the d = 1-dimensional short range disorder (p = 0) along the neurites, leading to theta = 1/2"; long-time power-law tails; "the time dependent diffusion coefficient approaches its macroscopic limit slowly" (abstract).
- Rejected alternative: fractal/anomalous diffusion ("contradicts the models of the 'anomalous', or 'fractal' diffusion in the brain"). The paper relies on a well-defined disorder correlation length l_c ~ <r_ext>. No statement that power-law scaling removes a characteristic size.

**Inference (mine).** These papers give the theory that a power-law approach with exponent 1/2 corresponds to 1D short-range disorder, and they treat the correlation length as well defined. A single-size model fitted across diffusion times is then a finite-window approximation to a power law, so the fitted size would be expected to depend on the window. The papers do not state this for cell size; that is my extrapolation.

---

## Q3. Apparent size depends on diffusion time / pulse timing

**(a) De Santis S, Jones DK, Roebroeck A. "Including diffusion time dependence in the extra-axonal space improves in vivo estimates of axonal diameter and density in human white matter." NeuroImage 2016;130:91-103. doi:10.1016/j.neuroimage.2016.01.047. PMCID PMC4819719.**
- Read status: [HTML full text] (first 100k of 120k characters).
- Verified: "We show that axonal density and diameter estimates strongly depend on diffusion time"; "these biases are reduced when the model accounts for diffusion time dependency in the extra-axonal space". Without extra-axonal time dependence, simulations: "axon diameter estimates ... consistently overestimate the true value"; in vivo the corrected range is "between 0.5 and 1.5 um". STEAM at 7T, mixing times 14.4-161.4 ms, Delta 48-195 ms, delta 17 ms, b 500-4000 s/mm^2; 9 volunteers (snippet). The paper does NOT state that apparent diameter tracks diffusion time; the length-scale link is via coefficient A ~ correlation length squared.

**(b) Ramos-Llordén G et al. (2025) Connectome 2.0 paper (see Q5). Verified cross-scanner comparison in the same paper:**
- Axonal diameter estimates "2.45 +- 0.15 and 4.04 +- 0.48 um" (Connectome 2.0 vs Connectome 1.0 protocol, in vivo, AxCaliber-type model); authors: Connectome 2.0 "accesses shorter diffusion length scales that capture a greater proportion of small-diameter axons".
- Soma radius: 8.52 um (C2) vs 9.26 um (C1). Intrasoma fraction "less pronounced on Connectome 1.0".
- This is the clearest published statement that a fitted size changes with the acquisition's length scale, and it comes from a different scanner with different diffusion times. Confirm the protocols' Delta/delta from the paper's Methods before relying on it.

**(c) Nilsson M, Lasic S, Drobnjak I, Topgaard D, Westin CF. "Resolution limit of cylinder diameter estimation by diffusion MRI: The impact of gradient waveform and orientation dispersion." NMR Biomed 2017;30(7):e3711. doi:10.1002/nbm.3711.**
- Read status: [snippet only]. Impermeable cylinders, intra-axonal only; resolution limit 4-8 um at 60-80 mT/m, 2-5 um at 300 mT/m. Not about diffusion-time dependence of size; marginal relevance (it says a size below the limit cannot be resolved, which is a length-scale statement).

**(d) Burcaw 2015 and Novikov 2019 (Q2) support the theoretical basis.** SANDI/soma-radius time dependence (Ianus 2022; Olesen 2022): not searched within budget; unverified.

**Not checked:** AxCaliber original (Assaf 2008), ActiveAx; Ianus et al. 2022 and Palombo et al. SANDI time-dependence statements.

---

## Q4. Exchange time depends on the diffusion-time range

**Chan KS, Ma Y, Lee H, Marques JP, Olesen JL, Coelho S, Novikov DS, Jespersen SN, Huang SY, Lee HH. "In vivo human neurite exchange time imaging at 500 mT/m diffusion gradients." Imaging Neuroscience 2025;3:imag_a_00544. doi:10.1162/imag_a_00544. PMID 40726825; PMCID PMC12302768.**
- Read status: [HTML full text] (first 100k of 177k characters). Citation verified.
- Verified: 15 volunteers; Connectome 2.0 diffusion times 13, 21, 30 ms (b up to 17.5 ms/um^2, 5-7 shells); Connectome 1.0-compatible 21, 30, 40 ms; TE and TR 3600/68/54 ms for comparison. Cortical exchange time on Connectome 2.0 "around (median +- IQR) 13 +- 8 ms", ROI means 14.9 (frontal) to 33.5 (occipital); "substantially faster" than the C1.0-compatible value on the same subjects. Abstract: study "highlighted the importance of the chosen diffusion times" for apparent exchange time. The C1.0-compatible estimate "more prone to residual noise floor biases due to the small time-dependent signal contrasts across diffusion times"; advantage of short diffusion times when exchange is <= 20 ms.
- "A recent report" (Sec 5.1): "water exchange occurs across a broad range of times, as suggested in a recent report" -> [Cai et al., 2023]. Identified below.

**Cai T. et al. (2023) ISMRM abstract 5017, "Multiexponential analysis of diffusion exchange times reveals a distinct exchange process associated with metabolic activity."** https://archive.ismrm.org/2023/5017.html ; https://cds.ismrm.org/protected/23MProceedings/PDFfiles/5017_XVMIONQqx.html
- Read status: [snippet only]. DEXSY-based, bimodal exchange-time distribution in live neural tissue; the faster peak is reduced by ouabain (Na+/K+ pump). Full author list not verified. Oxford DPhil thesis (Cai, 2023) cited in the search summary (unverified).
- Note: this is an exchange-time distribution, not a statement about the diffusion-time window per se. Its relevance is that exchange can be multi-timescale.

**Other items:**
- Jelescu IO, de Skowronski A, Geffroy F, Palombo M, Novikov DS. "Neurite Exchange Imaging (NEXI): A minimal model of diffusion in gray matter with inter-compartment water exchange." NeuroImage 2022;256:119277. doi:10.1016/j.neuroimage.2022.119277. PMCID PMC10363376. PMID 35523369 (PubMed listing).
  - [HTML full text] (first 100k of 189k chars). Diffusion times 10-45 ms, abstract focuses 20-45 ms; b up to 10 ms/um^2 (datasets 1-4), 2.5 ms/um^2 (5-6). Verified: "No significant time-dependence of diffusivities could be measured over the 10-45 ms range"; "Mean kurtosis ... showed marked time dependence over the 10-45 ms range"; apparent neurite fraction decreases at (2-3) x 10^-3 ms^-1. Kurtosis power-law fit exponent between 0.5 and 1 (large uncertainty); dominant apparent exponent 0.3 for most datasets; simulated exchange also gives 0.3. Authors conclude the long-time limit was not reached.
  - Exchange times: the snippet-level "15-60 ms in rat cortex and hippocampus" (search summary) was not verified in the text read. Unverified.
- Olesen JL, Ostergaard L, Shemesh N, Jespersen SN. "Diffusion time dependence, power-law scaling, and exchange in gray matter." NeuroImage 2022;251:118976 (journal reference from arXiv:2108.09983). Read status: [abstract only] (arXiv abstract page). Abstract excerpts verbatim: "exchange-driven time dependence produces a behavior opposite to that expected from restricted diffusion"; "observe a time dependence consistent with substantial exchange and a GM stick power-law". Ex vivo rat brain. Full text not obtained (ORCA PDF returned HTTP 403; arXiv PDF returned binary).
- Not checked in full: Williamson/Basser bioRxiv 10.1101/2024.12.12.628254 (cited in brief; not verified here).

**Answer to Q4 (scope):** Yes, the authors of Chan 2025 explicitly report that the chosen diffusion times change the estimated cortical exchange time, and that the two scanners' protocols give different values on the same subjects. This is the closest published statement that a fitted exchange time depends on the time window. It is a protocol/scanner comparison, not a controlled sweep of diffusion times on one scanner.

---

## Q5. Connectome 2.0 paper and dataset

**Ramos-Llordén G, Lee H-H, Davids M, Dietz P, Krug A, Kirsch JE, Mahmutovic M, Muller A, Ma Y, Lee H, Maffei C, Yendiki A, Bilgic B, Park DJ, Tian Q, Clifford B, Lo W-C, Stocker S, Fischer J, Ruyters G, Roesler M, Potthast A, Benner T, Rummert E, Schuster R, Basser PJ, Witzel T, Wald LL, Rosen BR, Keil B, Huang SY. "Ultra-high gradient connectomics and microstructure MRI scanner for imaging of human brain circuits across scales." Nat Biomed Eng 2025;10(2):309-324. doi:10.1038/s41551-025-01457-x. PMCID PMC12920100; PMID 40670720.**
- Read status: [HTML full text] (first 100k of 158k characters).
- **Correction to brief:** published online 16 July 2025 (the PMC page lists "Issue date 2026" for volume 10 issue 2). The article notes a correction (Nat Biomed Eng 2025 Jul 22;10(2):406). So the 2026 year in the assignment is the issue date, not the online date.
- Comparisons of Connectome 2.0 vs 1.0 found in the text: Delta and delta reduced for the same b (SNR section); axon diameter 2.45 +- 0.15 vs 4.04 +- 0.48 um; soma radius 8.52 vs 9.26 um; intrasoma fraction less pronounced on C1.0. In vivo microstructure section: "diffusion times Delta = 19 ms and Delta = 49 ms, respectively" (appears to describe the C1.0 protocol; wording ambiguous) and "to avoid the effects of intercompartmental water exchange at longer time scales" (applies to both scanners).
- **Not reported:** kurtosis comparison between the two protocols; diffusivity comparison; no explicit time-dependence comparison of fixed-b signal between C1.0 and C2.0.
- Dataset OpenNeuro ds007739: the OpenNeuro page did not render (HTTP 404 on the API path). Its DOI, version, subject count and parameters are NOT verified here; the brief's parameters (delta 6, Delta 13/30, TE 53) are taken from the brief, not from the dataset page.

---

## Q6. Fixed-b signal versus diffusion time in grey matter

Direct evidence on signal at fixed high b vs t in cortex is thin in the sources read:
- Jelescu 2022 (NEXI, above) [HTML full text]: signal at high b is LOWER at longer diffusion time ("lower signal for longer diffusion times at high b", abstract; Fig. 6 caption: "increasingly reduced signal with longer diffusion time"). Rat in vivo, 10-45 ms. No power-law exponent for the signal itself is reported in the text read; the kurtosis exponent is 0.5-1 (fit) / 0.3 (apparent).
- Lee 2020 (Q1) [HTML full text]: K(t) exponent 0.56; D(t) weak. Human, b <= 1500.
- Olesen 2022 [abstract only]: time dependence consistent with substantial exchange; exchange-driven time dependence is opposite to restricted diffusion. No numbers verified.
- Pyatigorskaya N, Le Bihan D, Reynaud O, Ciobanu L. "Relationship between the diffusion time and the diffusion MRI signal observed at 17.2 Tesla in the healthy rat brain cortex." Magn Reson Med 2014;72(2):492-500 (PubMed 24022863; the zendy record uses DOI 10.1002/mrm.24921). Read status: [snippet only]. Snippet: OGSE+PGSE, diffusion times ~1.9-29.2 ms, signal not at steady state at the longest time, interpreted as partial segregation. Snippet secondary claims (kurtosis peak ~0.6 near 10 ms; non-monotonic kurtosis) are NOT verified. The PubMed page itself returned a cookie notice (no abstract).
- Search-result claim: "ex vivo gray matter ... decaying as t^-0.1" (12-35 ms). Source not identified; unverified; do not use.

**Inference (mine).** The closest published cortex data (Jelescu 2022, Lee 2020) describe time dependence mostly in kurtosis at b <= 1500 and in rat. I found no published dS/dln(t) at fixed b in human cortex at b 2400-4250 over 11-46 ms. The observation's weak exponent (0.03 at b 2400, 0.12-0.16 at b 4250) is therefore not directly comparable with any source read.

---

## Summary

**Closest prior art**
1. Chan et al. 2025 (Imaging Neurosci, [HTML full text]): the fitted cortical exchange time depends on the diffusion times and scanner protocol (13 +- 8 ms on C2 vs slower on C1.0-compatible). Closest to the "exchange depends on window" point.
2. Ramos-Llorden et al. 2025 (Nat Biomed Eng, [HTML full text]): fitted axonal diameter 2.45 vs 4.04 um and soma radius 8.52 vs 9.26 um across the two Connectome protocols. Closest to "fitted size depends on acquisition length/time scale".
3. Lee et al. 2020 (NeuroImage, [HTML full text]): human cortex time dependence over 21-100 ms, K(t) exponent 0.56 read as structural disorder (theta ~ 1/2), Karger exchange times 11 ms or 250 ms, both outside the window.
4. De Santis et al. 2016 (NeuroImage, [HTML full text]): axon diameter overestimated without extra-axonal time dependence; estimates change strongly with diffusion time (Delta 48-195 ms).
5. Jelescu et al. 2022 (NEXI, [HTML full text]): signal at high b falls with diffusion time in rat cortex; diffusivity flat; kurtosis time dependence over 10-45 ms.
6. Novikov et al. 2019 and Burcaw et al. 2015 (theory, [HTML full text]): theta = (p+d)/2; theta = 1/2 for 1D short-range disorder; cell size treated as well defined.

**What appears not to have been reported (confidence about 0.6 given the limited search)**
- A fixed-b signal exponent in human cortex over 11-46 ms at b 2400-4250 (the observation itself).
- A controlled demonstration that a single-size permeable-cell fit returns a volume scaling with the window and exchange scaling inversely, on the same tissue (the two-time contrast). Chan 2025 is the nearest, but on different scanners and time windows, and without a single-size model of volume.
- An explicit statement that a power-law (scale-free) time dependence makes the fitted cell size window-dependent. Confidence ~0.5: the Novikov/Burcaw texts I read take cell size as well defined, which is the opposite stance.

**Papers that must be read in full before any novelty claim**
1. Chan et al. 2025, Imaging Neurosci, PMC12302768 (remaining 77k chars; Discussion; check whether any statement treats the window-dependence of exchange as a general effect).
2. Ramos-Llorden et al. 2025, Nat Biomed Eng, PMC12920100 (remaining 57k chars; verify which protocol used Delta 19/49 and the axon-diameter model).
3. Lee et al. 2020, PMC7736473 (remaining 55k chars; Sec 5 theta = 1.2 vs 1/2 inconsistency; K(t) fit details).
4. Olesen et al. 2022, NeuroImage 251:118976 (full text NOT obtained; publisher and ORCA PDFs returned 403).
5. Cai et al. 2023, ISMRM 5017 (full text not obtained; check the claim "broad range of times").
6. Novikov et al. 2014 PNAS (full text not obtained; snippet only).
7. Pyatigorskaya et al. 2014 MRM (full text not obtained; snippet only; check fixed-b signal vs diffusion time at 17.2 T).
8. Jelescu et al. 2022 (remaining 89k chars; exchange times and the 0.3 apparent exponent).
9. De Santis 2016 Results (check whether the extra-axonal time dependence is quantified as a function of Delta).
10. OpenNeuro ds007739 (not reachable; DOI and parameters unverified).
11. Williamson/Basser bioRxiv 10.1101/2024.12.12.628254 (from the brief; not checked here).
12. Not searched: SANDI soma-radius time dependence (Ianus et al. 2022; Palombo et al.), AxCaliber (Assaf et al. 2008), Uhl et al. 2026, Dai et al. (MRM, in press), Hill et al. 2021, Nedjati-Gilani et al. 2017 (the last three are in BRIEF2 and not re-verified here).

**Unverified items in this report:** Pyatigorskaya kurtosis claims; "t^-0.1 ex vivo" exponent; "15-60 ms" NEXI exchange times in rat cortex and hippocampus; Burcaw 2015 volume/pages (from memory, flagged in-text); Novikov 2014 PNAS statements; Cai 2023 author list.
