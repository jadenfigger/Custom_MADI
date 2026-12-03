# Literature expected values for MADI-type parameters by brain region

Compiled 2026-10-16. Purpose: reference ranges for k_io, rho, V and v_i = rho*V in human (and, separately, rodent) brain regions, for the ISMRM abstract on CDMD MADI fits. Cohort results are not included here.

## Conventions and evidence tags

* k_io = water efflux rate constant (s^-1); intracellular water residence time tau_i = 1/k_io. rho = cell density (cells/uL); V = mean cell volume (pL); v_i = rho*V. Unit identity: 1 uL = 1 mm^3, so 10^5 cells/mm^3 = 10^5 cells/uL = 0.1 x 10^6 cells/uL; 1 pL x 10^6 cells/uL = 1.
* **MADI II Table 2 gives rho in units of 10^5 cells/uL.** Below, "converted" columns give rho in 10^6 cells/uL.
* Evidence tags used in the tables:
  * **[V]** number read by me in a full text / PDF page (page given).
  * **[A]** number read only in an abstract or database record (Europe PMC / PubMed text), full text not opened.
  * **[S]** number I only saw quoted inside another paper (secondary); original not opened.
  * **[D]** derived by me from other listed numbers (arithmetic shown in the Notes).
  * **unverified**: could not be confirmed.
* MADI pages refer to the PDF page numbers of the files in `docs/papers/` (the journal header "N of 22" matches the PDF page). Short quotes are under 15 words; everything else is paraphrased.
* "Single subject" matters: all human MADI numbers in the literature (Springer et al. 2023) come from one 54-year-old healthy male, one axial slice, 3 T, medians over voxels with ranges that are histogram FWHM (about the 70% interval), not SDs.

---

## 1. MADI papers (primary source for the human values)

### 1.1 MADI II, Table 2 (verified against the PDF, page 10)

Springer CS Jr, Baker EM, Li X, et al. NMR Biomed 2023;36:e4782, doi:10.1002/nbm.4782. Table 2 title: "Figure 4 segmented tissue voxel distribution histogram median, voxel-averaged MADI parameter values." Footnote a: median of voxel-averaged values; footnote b: range is about the FWHM of the (discontinuous) distribution, roughly the 70% interval; footnote c: <0.042 kio V> is not 0.042 <kio><V>; footnote d: right caudate only. 54-year-old healthy male, awake, resting, N = 1 subject (p. 8; a second subject was only examined "preliminarily"); no SDs and no between-subject statistics.

| Tissue | voxels | rho (10^5 /uL), range | rho (10^6 /uL) | V (pL), range | k_io (s^-1), range | tau_i = 1/k_io | 0.042*kio*V (nmol H2Oi/s/cell), range | v_i = rho*V from medians [D] |
|---|---|---|---|---|---|---|---|---|
| cortex (cGM) | 7205 | 1.1 (1-16) | 0.11 | 6.0 (0.5-10) | 6.6 (3-72) | 152 ms | 1.0 (0.21-2.5) | 0.66 |
| thalamus | 1518 | 6.2 (2-16) | 0.62 | 1.2 (0.5-9) | 22.0 (3-72) | 45 ms | 0.95 (0.21-1.9) | 0.74 |
| putamen | 907 | 2.9 (2-26) | 0.29 | 2.6 (0.5-9) | 17 (3-72) | 59 ms | 0.89 (0.21-1.9) | 0.75 |
| caudate (right only) | 193 | 1.1 (1-24) | 0.11 | 0.72 (0.5-9) | 40 (3-96) | 25 ms | 0.89 (0.21-1.5) | **0.079** (see 1.2) |
| WM | 8450 | 6.9 (2-16) | 0.69 | 0.91 (0.5-4) | 22.0 (12-42) | 45 ms | 0.83 (0.42-1.5) | 0.63 |

All five rows in the previous extraction (k_io, rho, V) match the PDF exactly. [V, p. 10]

Other facts in the same paper (all [V]):
* The text says the v_i (= rho*V) map "is relatively uniform near 0.8" (p. 9, section 3.3), and that fits were constrained to v_i <= 0.95; the library has no entries with v_i below 0.5 (pp. 7-9).
* Section 4.2.2 (p. 15) states cGM median rho = 1.1 x 10^5 and WM = 6.9 x 10^5 cells/uL, so the units are as printed.
* Precision tests (Table 2, bottom; p. 10-11): a cGM library entry (rho 1.1-1.3 x 10^5, V 6.0, k_io 6.6) with S/N 50 noise returns V median 4.7 pL (range 4-9), k_io 11 (3-15) and rho 1.6 (1-3); a WM entry (6.9, 0.91, 22) returns 5.2, 1.2, 22 (18-24). The cGM test is very broad because of library granularity; WM is well recovered.
* Table 1 (p. 7): a library curve matched to the brain GM voxel in Fig. 3 has rho = 74,000 cells/uL, V = 8.5 pL, k_io = 0.6 s^-1 (this is a single-voxel curve; its k_io differs strongly from the region median 6.6, showing the k_io non-uniqueness).
* Section 4.1 (p. 11): 0.042*V*k_io is 1.0 (cGM) and 0.83 (WM) nmol H2Oi/s/cell; section 4.3 (p. 16): tMR_glc = 7.9 (cGM) / 3.6 (WM) pmol glucose/s/uL, tMR_ATP 160 / 50, tMR_ATPases 170 / 110 pmol ATP/s/uL; cellular ATP use 1.5 fmol/s/cell (cGM) and 0.16 fmol/s/cell (WM). These are rates the paper compares with 18F-FDG PET (Fig. 6); no cMR_glc per cell is given.
* Capillary water efflux k_po 3.2 (WM) and 2.9 (cGM) s^-1, blood volume fraction v_b 0.014 (WM) and 0.031 (cGM) (section 4.2.4, p. 16; k_po also in Rooney 2015 abstract, section 3). These are vascular, not cellular.

### 1.2 The caudate row (rho*V = 0.08) is internally inconsistent in the paper

* From Table 2 as printed, median rho x median V = 0.11 x 0.72 = 0.079. All other regions give 0.63-0.75 (matching the "near 0.8" statement); the library cannot contain v_i < 0.5, and fits were limited to v_i <= 0.95.
* Median-of-parts argument: if more than half of the 193 voxels have rho <= 1.1e5 and more than half have V <= 0.72 pL, at least one voxel has both, giving v_i <= 0.079 < 0.5, which is impossible for a library match. So the printed pair (1.1 x 10^5, 0.72 pL) cannot both be true medians of library-matched voxels.
* Which number is wrong? 0.042*kio*V (0.89 as printed) is consistent in order of magnitude with k_io 40 and V 0.72 (product of medians = 1.2, within the printed range 0.21-1.5), so V is probably right. A rho of about 11 x 10^5 (= 1.1 x 10^6 cells/uL) would give v_i of about 0.79 and sits comfortably inside the printed range 1-24 x 10^5 (for the printed 1.1 the median would sit at the extreme low edge of the range). The cGM value (1.1) is also printed immediately above, so a copy error is plausible.
* Verdict: most likely a typo or transcription error in the caudate rho entry (probably 11 rather than 1.1 in units of 10^5/uL), but this cannot be proved from the paper, and the paper does not discuss it. The SI (nbm4782-sup-0001) and text contain no caudate rho value. **Recommendation: do not use the caudate rho (0.11 x 10^6) as a reference; use the caudate V (0.72 pL) and k_io (40 s^-1) only with caution, or ask the authors.** A previous extraction that flagged "rho*V = 0.08" was therefore correct about the paper, and this is not an extraction error.
* Also note the caudate is a single right nucleus on one slice, 193 voxels, with ventricular partial volume (p. 10).

### 1.3 Other MADI literature found

| paper | content | notes |
|---|---|---|
| MADI I, Springer et al., NMR Biomed 2023;36:e4781, doi:10.1002/nbm.4781 [V] | model/library description; no brain region table. Its SI states "practical" tissue ranges V 0.02-10 pL and rho 50,000-5,000,000 cells/uL, and uses 5 x 10^5 cells/uL as a "typical tissue value" in an illustration | SI (nbm4781-sup-0001) |
| Schlegel JW, et al., NMR Biomed 2026;39:e70232, doi:10.1002/nbm.70232 (open access, PMC12859530) [V, full text via PMC] | rat, 11.75 T, RG2 glioma, MADI vs FDG-PET and 3D histology | see section 7 |
| Neil JJ, Ackerman JJH, NMR Biomed 2023;36:e4841, doi:10.1002/nbm.4841 | commentary "MADI: a new paradigm" | title and DOI only [A]; content not read |
| Pike M, et al., ISMRM 2023 #5177 "Does MADI detect temporal brain metabolic activity changes?" | repeated scans of healthy human brain | abstract page opened; **no numbers on the page** |
| Schlegel J, et al., ISMRM 2025 #1933 (glioma, MADI cell density, PET) | conference version of the rat glioma work | abstract page opened; no numbers |

I found no other published human MADI region values (searched Europe PMC titles, PubMed, ISMRM archive). Human MADI numbers therefore all rest on the single subject of MADI II.

---

## 2. Region tables

Column "converted": k_io in s^-1 (tau_i in ms where useful), rho in 10^6 cells/uL, V in pL, v_i dimensionless. "Method" and "what it measures" are explicit because the exchange numbers come from very different quantities (see Notes, section 5).

### 2.1 Cortical gray matter (human)

| quantity | value as reported | converted | method | species | what it actually measures | citation |
|---|---|---|---|---|---|---|
| k_io, rho, V | k_io 6.6 (3-72) s^-1; rho 1.1 x 10^5/uL (1-16); V 6.0 pL (0.5-10); v_i map about 0.8 [V, p. 9-10] | k_io 6.6 (tau_i 152 ms); rho 0.11; V 6.0; v_i 0.66 from medians [D] | MADI (3 T SDE diffusion decays, library match), awake, N = 1 | human | whole-cell efflux per cell under the MADI model; V is the voxel-average over all cell types and processes | Springer 2023 II, Table 2 p. 10, doi:10.1002/nbm.4782 |
| k_io (FEXI-converted) | 0.21 s^-1 [V, Table 3 p. 15; the AXR input itself is **unverified**] | 0.21 | FEXI apparent exchange rate converted by Springer with k_io = AXR(1 - rho V)/(1 - f_M), rho V = 0.8 (footnote d) | human | slow exchange component; conversion done by MADI authors, not in the source paper | Springer 2023 II Table 3, from Lampinen 2017 (below) |
| AXR | WM 0.3-1.8 s^-1 in the 6-region test-retest; GM values not in abstract [A] | n/a (no GM number verified) | FEXI, 3 T, 18 volunteers | human | apparent exchange between fast- and slow-diffusing water (see Notes) | Lampinen 2017, doi:10.1002/mrm.26195 |
| NEXI t_ex | NEXI_RM (preferred): 42.3 ms [40.0-44.7] with f = 0.38; other variants 103.9 (NEXI), 14.3 (NEXIdot), 2.9 ms (NEXIdot,RM); cortex maps "20-50 ms"; summary "30-40 ms" [V, Uhl arXiv p. 10, 12, 19] | 1/t_ex = 23.6 s^-1 (sum of both directions); neurite->extracellular rate (1-f)/t_ex = 14.7 s^-1 [D, assumes detailed balance with f as the neurite signal fraction, see Notes] | NEXI (Karger two-compartment, multi-b, Delta 20-49 ms), 3 T Connectom 300 mT/m, 4 healthy adults (mean age 30.5 +/- 3.8 y; scan-rescan) | human | neurite <-> extra-neurite (including soma) exchange; **not** whole-cell membrane exchange | Uhl et al., Imaging Neurosci 2024, doi:10.1162/imag_a_00104 (arXiv:2307.09492) |
| Karger t_ex from K(t) | 11 ms (K_inf free) or 250 ms (K_inf = 0), both outside the 21-100 ms measured; authors argue structural disorder dominates [V, Lee arXiv Sec. 4.3] | 91 s^-1 or 4 s^-1 | diffusion-time-dependent kurtosis, 3 T, 10 subjects | human | neurite <-> extra-neurite exchange, not well constrained | Lee et al., NeuroImage 2020;222:117054, doi:10.1016/j.neuroimage.2020.117054 |
| ECS exchange, other | 2-7 ms residence time, human GM (Lee et al. ISMRM 2022) [S, via Jensen 2024; abstract not opened]; 0.4 s^-1 FEXI human brain [S, via Jensen 2024; GM/WM not specified, **unverified**] | 143-500 s^-1 | high-b dMRI | human | ambiguous | Jensen 2024, doi:10.1162/imag_a_00335 |
| Free-waveform exchange | GM exchange "at least twice as fast" as WM; cerebellar cortex tau_ex 115 ms [A] | cerebellar cortex 8.7 s^-1 [D] | free gradient waveform (restriction + exchange), 80-300 mT/m, 6 volunteers | human | water exchange between restricted and free-diffusing water, interpreted as membrane exchange | Chakwizira 2023, doi:10.1016/j.neuroimage.2023.120409 |
| rho (stereology/IF) | primate GM neuron density 30,000-80,000 neurons/mg [S, via Herculano-Houzel 2009, Table 3 footnote]; GM roughly 100,000 cells/mm^3 (Blinkov & Ivanitskii 1965), 40,000-90,000 (Schlote 1959), 48,000 (Blinkov & Glezer 1968) [S via von Bartheld 2016] | neurons 0.03-0.08; all cells 0.04-0.10 x 10^6/uL (1 mg ~ 1 mm^3) | isotropic fractionator (neurons by NeuN) / older histology | human/primate | neurons only (HH) or neurons + glia (older counts), fixed tissue | HH 2009 doi:10.3389/neuro.09.031.2009; von Bartheld 2016 doi:10.1002/cne.24040 |
| rho (derived) | cerebral cortex incl. WM: 16.3 B neurons + non-neuronal at 3.72 x neurons in forebrain = about 77 B cells in 1233 g [S counts, D result] | 0.0625 x 10^6/uL (mass-based, GM + WM) | IF counts / mass | human male | total nuclei in whole cerebral cortex incl. subcortical WM; not GM-specific | Azevedo 2009 doi:10.1002/cne.21974 via HH 2009 Table 2 and von Bartheld text |
| neuron fraction | 42% of cortical nuclei are neuronal [V, MADI II p. 14 citing Azevedo]; non-neuronal : neuronal in cortical GM 1.05-1.64 [S, von Bartheld Table 2: Azevedo 1.48 to 1.05, Andrade-Moraes 1.64 to 1.15] | | IF | human | | as above; Andrade-Moraes 2013 doi:10.1093/brain/awt273 |
| neocortical totals | 19 B (F) / 23 B (M) neurons [A]; neurons + glia 49.3 B (F), 65.2 B (M) [A] | no density (volume not in abstract) | stereology, 94 / 31 brains | human | | Pakkenberg & Gundersen 1997 doi:10.1002/(sici)1096-9861(19970728)384:2<312::aid-cne10>3.0.co;2-k; Pelvig 2008 doi:10.1016/j.neurobiolaging.2007.04.013 |
| V (cell/soma) | whole cell <= 5 pL, soma <= 0.5 pL (author estimate from images of a human astrocyte and an oligodendrocyte); cultured cell lines 0.8-4 pL [V, MADI II p. 14-15] | 0.5-5 pL | fluorescence image geometry | human | estimate by the MADI authors, not a measured population mean | MADI II section 4.2.1 |
| v_i | ECS fraction alpha about 20% (tortuosity about 1.6) [A, Syková 2008 abstract] | 1 - alpha = 0.8; minus blood v_b 0.031 (cGM, [V] p. 16) gives about 0.77 [D] | real-time iontophoresis tracer (TMA) | mainly rodent brain, some human | extracellular volume fraction; the complement also contains vessels and CSF | Syková & Nicholson 2008, doi:10.1152/physrev.00027.2007 |
| intracellular water | intracellular water content fraction 81 +/- 8% [A] | 0.81 | T1 relaxation with extracellular agent, rat brain in vivo | **rat** | water-content (not volume) fraction | Quirk 2003 (rat; listed here for v_i context), doi:10.1002/mrm.10565 |

### 2.2 Cerebral white matter (human)

| quantity | value as reported | converted | method | species | what it actually measures | citation |
|---|---|---|---|---|---|---|
| k_io, rho, V | k_io 22.0 (12-42) s^-1; rho 6.9 x 10^5/uL (2-16); V 0.91 pL (0.5-4) [V] | k_io 22 (tau_i 45 ms); rho 0.69; V 0.91; v_i 0.63 [D] | MADI, N = 1 | human | whole-cell efflux; the authors argue much of it is exchange across myelin wraps/oligodendrocyte processes, not axolemma alone [V, abstract p. 1; section 4.2.3 p. 15-16] | Springer 2023 II Table 2 |
| k_io (FEXI-converted) | 0.26 s^-1 [V, Table 3; AXR input **unverified**] | 0.26 | FEXI converted by Springer | human | slow exchange | Springer 2023 II Table 3 |
| AXR | 0.8 +/- 0.08 (internal capsule) to 1.6 +/- 0.11 s^-1 (frontal WM) [A]; 0.3 +/- 0.2 (corpus callosum) to 1.8 +/- 0.3 (frontal WM) [A]; perpendicular 0.77 +/- 0.13, parallel 0.33 +/- 0.14 s^-1 [A] | | FEXI, 3 T (n = 5, 18 and a smaller group respectively) | human | apparent exchange between ADC-defined pools; intra-axonal exchange times of seconds (authors); the perpendicular AXR is suggested to track intra-axonal <-> extracellular exchange | Nilsson 2013 doi:10.1002/mrm.24395; Lampinen 2017 doi:10.1002/mrm.26195; Li 2022 doi:10.1016/j.neuroimage.2021.118831 |
| exchange speed relative to GM | GM at least 2x faster than WM [A] | | free waveforms | human | | Chakwizira 2023 |
| NEXI | WM t_ex not reliably estimable at Delta 20-49 ms (much longer than cortex) [V, Uhl arXiv p. 12] | | NEXI | human | | Uhl 2024 |
| rho (histology) | WM glia about 200,000/mm^3 (Blinkov & Ivanitskii 1965), 108,000/mm^3 (Hess 1961); glia 20,000-200,000/mm^3 and neurons 250-1,000/mm^3 (Garcia-Marin 2010) [S, von Bartheld 2016 text] | 0.02-0.2 x 10^6/uL (all cells, from these ranges) | histology / older counts | human | mostly glia (oligodendrocytes), fixed tissue | von Bartheld 2016 |
| rho (IF qualitative) | all IF studies find cGM less cellular than WM, "tens to hundreds of thousands" per uL [V, MADI II p. 15, authors' characterization] | | IF | human/primate | nuclei | MADI II section 4.2.2 |
| V | oligodendrocytes and WM cells small; an intra-axon volume up to about 20 pL for 10-cm axons (author inference), with the intra-axonal volume fraction of WM "very small" [V, MADI II p. 14] | | inference | human | | MADI II section 4.2.1 |
| v_i | alpha about 20% in tissue [A]; v_b 0.014 (WM) [V] | about 0.8 minus 0.014 | RTI | rodent mainly | | Syková 2008; MADI II p. 16 |

### 2.3 Thalamus (human unless labelled)

| quantity | value as reported | converted | method | species | what it measures | citation |
|---|---|---|---|---|---|---|
| k_io, rho, V | k_io 22.0 (3-72); rho 6.2 x 10^5 (2-16); V 1.2 pL (0.5-9); 0.042 kio V = 0.95 [V] | k_io 22 (tau_i 45 ms); rho 0.62; V 1.2; v_i 0.74 [D] | MADI, N = 1 (1518 voxels, one slice; no thalamic substructure) | human | as for GM/WM | Springer 2023 II Table 2 |
| rho | glial cells outnumber neurons about 17:1 in the dorsomedial thalamus [S, via HH 2009 and von Bartheld] ; dorsomedial neurons about 1.8 x 10^6 [S, von Bartheld] | no density verified | stereology (disector/fractionator) | human | | Pakkenberg & Gundersen 1988 (not opened) |
| rho, mouse (labelled) | LGN neurons 141,000 +/- 24,000; VPM 83,100 +/- 7,900; total glia 80,966 /mm^3; total cells (CUBIC-X) 122,450 [S via Keller 2018 Table 5] | 0.08-0.14 neurons; about 0.12 total | stereology / clearing | **mouse** | | Keller 2018 doi:10.3389/fnana.2018.00083 |
| rodent MADI | see section 7 | | | **rat** | | Schlegel 2026 |

### 2.4 Caudate (human unless labelled)

| quantity | value as reported | converted | method | species | what it measures | citation |
|---|---|---|---|---|---|---|
| k_io, rho, V | k_io 40 (3-96); rho 1.1 x 10^5 (1-24) **(inconsistent, see 1.2)**; V 0.72 pL (0.5-9); 0.042 kio V = 0.89 [V] | k_io 40 (tau_i 25 ms); rho printed 0.11; V 0.72; v_i printed 0.079, expected about 0.8 | MADI, right caudate only, 193 voxels | human | | Springer 2023 II Table 2 |
| striatum counts | glia 380-408 x 10^6 and neurons 100.7-105.6 x 10^6 (Schroder 1975, GNR 3.7) [S via von Bartheld] | no density verified (volume not given) | stereology | human | | von Bartheld 2016 |
| rho, mouse | striatal neurons 120,110 +/- 31,800 /mm^3 (8 reports); total cells 127,080 (CUBIC-X) to 220,000-292,000 [S via Keller Table 5] | neurons 0.12; total 0.13-0.29 | stereology / clearing | **mouse** | | Keller 2018 |

### 2.5 Putamen (human unless labelled)

| quantity | value as reported | converted | method | species | what it measures | citation |
|---|---|---|---|---|---|---|
| k_io, rho, V | k_io 17 (3-72); rho 2.9 x 10^5 (2-26); V 2.6 pL (0.5-9); 0.042 kio V = 0.89 [V] | k_io 17 (tau_i 59 ms); rho 0.29; V 2.6; v_i 0.75 [D] | MADI, N = 1 (907 voxels) | human | | Springer 2023 II Table 2 |
| rho, histology | design-based stereology of neuron density/total number in caudate, putamen, accumbens, MD thalamus exists (Kreczmanski 2007, doi:10.1093/brain/awl386) | **unverified** (paywalled; abstract has no densities) | stereology | human | | |
| rho, mouse | striatum, see 2.4 | | | mouse | | |

### 2.6 Hippocampus

| quantity | value as reported | converted | method | species | what it measures | citation |
|---|---|---|---|---|---|---|
| MADI | no published value found | | | | | |
| NEXI t_ex | 16 +/- 3 ms (hippocampus ROI, K_inf = 0 fits); 15-60 ms rat cortex + hippocampus range [V arXiv text; abstract]; 28 +/- 15 ms in the final paper [S via Jensen 2024] | 1/t_ex about 17-67 s^-1 | NEXI, in vivo, 14 T (Bruker), Datasets 1-4 | **rat** | neurite <-> extracellular | Jelescu et al., NeuroImage 2022;256:119277, doi:10.1016/j.neuroimage.2022.119277 |
| mean Karger exchange rate | >= 46.1 +/- 11.0 s^-1 dorsal hippocampus (lower bound, in vivo DKI 7 T) [A] | | DKI(t) | **mouse** | lower bound on the mean exchange rate | Jensen 2024 doi:10.1162/imag_a_00335 |
| rho, mouse | CA1 pyramidal 65,000-447,500 /mm^3 (dorsal CA1 mean 307,000 +/- 200,000), CA3 140,000 +/- 27,000, dentate granule layer 501,240 +/- 116,530, CA1 astrocytes 41,200 +/- 23,800 [S via Keller Table 3] | 0.07-0.50 x 10^6 (subfield-dependent) | stereology | **mouse** | neurons or glia only per entry | Keller 2018 |
| rho, human | **unverified**: no human hippocampal density opened (Andrade-Moraes 2013 IF hippocampus data is paywalled; von Bartheld text excerpts opened did not include hippocampus) | | | | | |

### 2.7 Cerebellum

| quantity | value as reported | converted | method | species | what it measures | citation |
|---|---|---|---|---|---|---|
| MADI | no published value found | | | | | |
| Exchange | cerebellar cortex tau_ex 115 ms (short relative to other regions) [A] | 8.7 s^-1 [D] | free gradient waveforms | human | | Chakwizira 2023 |
| rho (IF counts) | 69 B neurons ([S] HH 2009 Table 2) and about 16 B non-neuronal cells ([S] von Bartheld text) in 154 g (whole cerebellum incl. WM) | neurons 0.45; all cells 0.55 x 10^6/uL [D, mass-based; 1 g ~ 1 mL] | isotropic fractionator | human male | neurons are mostly granule cells; whole cerebellum incl. WM | Azevedo 2009 / HH 2009 |
| rho, mouse granule layer | 6,562,500 (Zanjani) vs 500,000 (Steen), mean "4,000,000 +/- 4,000,000" cells/mm^3 [S via Keller Table 4]; astrocytes 7,200 +/- 2,546 | 0.5-6.6 x 10^6/uL granule layer | stereology | **mouse** | | Keller 2018 |

Note: a granule-layer rho of 1-6 x 10^6 cells/uL with V of a few hundred fL (small cells) is far from the MADI library's typical GM region (rho 0.1-0.7 x 10^6); the library does extend to 58 x 10^6 cells/uL and V from 0.01 pL (MADI II p. 7).

### 2.8 General / whole brain

| quantity | value | converted | method | species | notes | citation |
|---|---|---|---|---|---|---|
| total cells, whole brain | 86.1 +/- 8.1 B neurons + 84.6 +/- 9.8 B non-neuronal [A] | 171 B / 1508 g = 0.113 x 10^6/uL [D] | isotropic fractionator, adult male brains | human | whole-brain average incl. WM, CSF-free tissue mass | Azevedo 2009 |
| glia:neuron | below 1:1 overall; range of glial totals 40-130 B across histology [A] | | review | human | | von Bartheld 2016 |
| tissue ranges used by MADI | V 0.02-10 pL, rho 0.05-5 x 10^6 cells/uL ("practical"); typical rho 5 x 10^5 cells/uL (illustration) [V, MADI I SI] | | library design | | design range, not a measurement | MADI I SI |
| ECS | alpha about 0.2, tortuosity about 1.6 [A] | v_i about 0.8 | RTI | rodent mainly | | Syková & Nicholson 2008 |
| v_i, MADI | map about 0.8 [V, p. 9] | | MADI | human | | MADI II |
| intracellular water residence | tau_i about 550 ms = k_io 1.81 +/- 0.89 s^-1 (rat, in vivo) [A]; tau_i neurons 0.75 +/- 0.05 s, astrocytes 0.57 +/- 0.03 s (cultured, microbead-adherent) [A] | 1.8 s^-1; 1.33 and 1.75 s^-1 [D] | T1 relaxation with extracellular agent; flow-suppressed T1 | rat in vivo; rat cultured cells | **true whole-cell efflux, but the results are an order of magnitude below MADI** | Quirk 2003 doi:10.1002/mrm.10565; Yang 2018 doi:10.1002/mrm.26781 |
| diffusion-based residence time | 622 +/- 29 ms in vivo (k_io 1.6 s^-1), 578 +/- 20 ms postmortem (1.7 s^-1) [A] | | very-high-b, long-Delta DWI spectroscopy | rat | | Meier 2003 doi:10.1002/mrm.10558 |
| capillary water efflux | k_po 3.2 (WM), 2.9 (GM) s^-1 (shutter-speed DCE-MRI) [A] | | DCE-MRI, n = 6 | human | blood <-> tissue (vascular) | Rooney 2015 doi:10.1002/nbm.3294 |

---

## 3. Exchange-rate methods: what each one measures

| method | typical reported quantity | compartments | Brain numbers verified here |
|---|---|---|---|
| MADI (Springer) | k_io, cell efflux per cell, via library of random-walk simulations of whole cells | whole-cell intra <-> extracellular (plus myelin-wrap exchange in WM, per authors) | human cGM 6.6, WM 22, thalamus 22, putamen 17, caudate 40 s^-1 (N = 1) |
| NEXI (Jelescu 2022; Uhl 2024) | t_ex = 1/(r_ie + r_ei), neurite fraction f, D_i, D_e | neurite (dendrites/axons) <-> extra-neurite space; soma lumped with the extracellular space | rat cortex 15-60 ms (abstract); human cortex 42.3 ms (NEXI_RM), highly model-variant dependent |
| SMEX / SANDIX / eSANDIX (Olesen 2022) | neurite residence time tau_n; soma impermeable in SANDIX | neurite <-> extracellular; soma assumed non-exchanging or lumped | ex vivo (fixed) rat GM: tau_n about 4 ms (3.8-4.5), permeability about 125 um/s [V, via PMC8961002]; single-Delta fit 8.1 ms |
| FEXI / AXR (Lasic 2011; Nilsson 2013; Lampinen 2017; Bai 2020; Li 2022) | AXR (model-free), the rate of filter-efficiency recovery with mixing time | exchange between fast- and slow-ADC pools; in WM the slow pool is intra-axonal, vascular water contributes in GM (low-filter FEXI) | human WM 0.3-1.8 s^-1 (abstracts); GM values not verified; Bai 2020 low-filter protocol (b_f = 250) AXR larger than high-filter (b_f = 900), tied to vascular water |
| Time-dependent kurtosis (Lee, Novikov, Fieremans 2020; Li 2023; Jensen 2024) | Karger tau_ex from K(t); lower bound on mean exchange rate | neurites <-> extra-neurite (Gaussian compartments assumed) | human cortex 11 or 250 ms, outside the measured t range; mouse cortex >= 20.5 +/- 8.5 s^-1, hippocampus >= 46.1 +/- 11.0 s^-1 |
| Free gradient waveforms (Chakwizira 2022, 2023) | exchange time separated from restricted diffusion | restricted <-> free water; membrane exchange | GM at least 2x faster than WM; cerebellar cortex 115 ms |
| CEXI (Gardier 2023) | exchange time for permeable spheres (cells) | cell <-> extracellular, spherical-cell model | simulation study; tumour/lymph-node orientation; **no brain values** |
| "JOINT" and "KDE" | | | **I could not identify these models** with the search tools; no values given (unverified). |
| DCE-MRI shutter-speed (Springer/Li/Rooney) | tau_b (capillary), tau_i (cell) via steady-state or pharmacokinetic analyses | capillary <-> tissue (k_po); cellular k_io only where accessible (<10 s^-1); MADI II argues brain k_io is mostly above this reach | k_po 3.2 / 2.9 s^-1 (WM / GM); cellular k_io not measured with CA in brain |
| T1-relaxation filter / agent methods (Quirk 2003; Yang 2018) | intracellular pre-exchange lifetime tau_i | whole-cell (rat brain; cultured neurons and astrocytes) | tau_i 0.55 s (rat brain), 0.75 / 0.57 s (neurons / astrocytes) |
| Diffusion-exchange spectroscopy (Williamson 2019) | exchange between membrane structures and free water | **sub-cellular/membrane water** vs free water, neonatal mouse spinal cord (live and fixed) | about 100 s^-1 [A] |
| Bai 2019 (organotypic rat cortical cultures, contrast agent) | AWC, k_io changes with NKA / neuronal activity | whole-cell | [A] abstract has no numbers; AWC fell up to 71% with sodium-channel inhibition |

---

## 4. Rodent rows (labelled; not human reference values)

All from Schlegel 2026, Table 1 (doi:10.1002/nbm.70232; PMC12859530) [V, PMC full text]. Rat, 11.75 T, anaesthetised with dexmedetomidine/ketamine, 37 C; medians, +/- as printed (the legend does not define it). "Control" = healthy rats, n = 2.

| region (rat) | rho (10^5/uL) | rho (10^6/uL) | V (pL) | v_i | k_io (s^-1) | tau_i | k_io V (pL/s/cell) |
|---|---|---|---|---|---|---|---|
| neocortex (n = 2) | 4.02 +/- 2.60 | 0.40 | 3.89 +/- 2.7 | 0.923 | 12.8 +/- 9.18 | 78 ms | 19.7 |
| thalamus (n = 2) | 13.5 +/- 2.36 | 1.35 | 0.667 +/- 0.097 | 0.873 | 43.6 +/- 3.96 | 23 ms | 18.3 |
| corpus callosum (n = 2) | 17.3 +/- 1.69 | 1.73 | 0.528 +/- 0.059 | 0.922 | 39.6 +/- 0.0 | 25 ms | 13.2 |
| striatum (n = 2) | 4.09 +/- 2.08 | 0.41 | 3.13 +/- 1.8 | 0.898 | 22.9 +/- 10.8 | 44 ms | 19.6 |
| contralateral (RG2 study, n = 11) | 10.4 +/- 1.8 | 1.04 | 2.00 +/- 0.71 | 0.889 | 34.9 +/- 5.9 | 29 ms | 21.7 |
| RG2 tumour (n = 11) | 27.5 +/- 4.0 | 2.75 | 0.46 +/- 0.11 | 0.885 | 40.7 +/- 2.9 | 25 ms | 10.5 |

* MADI vs 3D confocal histology (Cellpose) in the same rats (Fig. 9, n = 5): MADI rho is above histology; regression slope 1.73, intercept 6.1, R^2 0.40, p = 0.011; the authors suspect a method-related bias. Tissue shrinkage in fixed tissue estimated as 3% linear (9% volume) and accounted for.
* The authors state that the low neocortical rho is consistent with their human MADI and with IF results in rat brain, and that their v_i agrees with "the brain literature (~0.85)" citing Syková & Nicholson 2008 (their ref. 60) [V].
* Rat IF reference (Herculano-Houzel, Mota, Lent, PNAS 2006, doi:10.1073/pnas.0604911103) [V, via PMC]: whole brain 331.65 x 10^6 cells (200.13 x 10^6 neurons) in 1.802 g, i.e. 0.18 x 10^6 cells/uL [D]; mouse 108.69 x 10^6 cells in 0.416 g, 0.26 x 10^6 cells/uL [D]. Region-specific rat/mouse IF densities were not available in the text I could open.
* Mouse stereology/clearing reference (Keller 2018): cortical neurons 92,616 +/- 25,000 /mm^3 (0.09 x 10^6), astrocytes 20,000 +/- 13,000, microglia 8,500 +/- 3,900 [S via PMC6205984]; striatum, thalamus and hippocampus values in sections 2.3-2.6.
* Rat soma size: rat pyramidal cell soma radius 7.1 +/- 3.6 um (NeuroMorpho distribution, quoted by Olesen 2022 [V via PMC8961002]) gives a sphere of about 1.5 pL [D]; SANDIX fitted soma radii 12-13.5 um (MR radius, overestimated vs histology according to the authors) would be 7-10 pL.
* Rodent exchange: rat in vivo k_io 1.81 +/- 0.89 s^-1 (Quirk 2003 [A]), 1.6 (Meier 2003 [A]), 8.6 (Pfeuffer 1999, [S] value from MADI II Table 3; abstract has no number), R_KM 26 +/- 1 s^-1 in rat cortex (Pyatigorskaya 2014, [S] via Jensen 2024), NEXI cortex 15-60 ms; ex vivo fixed rat SMEX tau_n about 4 ms; neonatal mouse spinal cord about 100 s^-1; ex vivo mouse DKI(t) (Li 2023, [A], no numbers in abstract).

---

## 5. Notes: what to keep in mind when comparing numbers

1. **MADI k_io is a whole-cell efflux rate constant per intracellular water molecule**, defined within a random-walk, finite-permeability cell model; values from FEXI, NEXI and relaxation methods are different quantities.
   * NEXI t_ex is the exchange time between the neurite compartment and everything else (the extra-neurite space, which contains soma and glia). Its rate constant is 1/t_ex = r_ie + r_ei. Detailed balance (f r_ie = (1-f) r_ei) gives the neurite efflux rate r_ie = (1-f)/t_ex. For the human cortex values above, f = 0.38 gives 14.7 s^-1, but f is the neurite **signal** fraction from the model (NEXI also treats myelin as MR-invisible), not the cellular volume fraction. NEXI t_ex is also strongly model-variant dependent (2.9 to 103.9 ms in the same data).
   * FEXI's AXR is a model-free apparent rate that mixes sub-compartments. The MADI authors convert AXR to k_io with AXR*(1-rho V)/(1-f_M); under that conversion typical human FEXI values (0.2-0.3 s^-1) are about 30x and 80x below the MADI cGM and WM medians. Raw AXR values are 0.3-1.8 s^-1 in WM. The 0.21 and 0.26 numbers are from the Springer Table 3 conversion and I could not verify their AXR inputs.
   * SMEX/SANDIX values come from **fixed, ex vivo** rat tissue at 37 C and a high field strength; the authors say fixation may raise permeability.
   * Relaxation-based tau_i (Quirk, Yang) are true whole-cell residence times and are near 0.5-0.75 s (k_io about 1.3-1.8 s^-1) in rat brain/culture, i.e. 4 to 17 times slower than MADI cGM (6.6 s^-1), under anaesthesia (rat) or in culture.
2. **WM k_io**: the MADI authors attribute the high WM value (22 s^-1) mostly to exchange across/within myelin wraps (abstract p. 1; section 4.2.3). FEXI and NEXI do not see this; they report slow intra-axonal exchange (seconds) or very long t_ex (> 80 ms in rat internal capsule/corpus callosum).
3. **Histology**: counts may be neurons only (IF NeuN+ nuclei) or neurons + glia; IF cannot separate GM from WM except by dissection and reports per-mass counts, not density in tissue volume (conversion by 1 g ~ 1 mL here is approximate, about 4% error). Stereology (disector/fractionator) gives numbers per volume but depends on section thickness and shrinkage; von Bartheld 2016 reports that side-by-side IF and stereology studies suggest equivalence. Both are on fixed tissue: shrinkage inflates density relative to in vivo, and nuclear staining can under-count (MADI II p. 15). Pakkenberg/Pelvig give totals for the neocortex without volumes in the abstracts, so densities from those papers were not computed.
4. **Cell volumes**: MADI V is the voxel-average volume of all cells **including processes**, because MADI sees cells as a single well-mixed intracellular pool (MADI II p. 14). Soma-only volumes (histology, SANDI soma radius) are not equivalent; the MADI authors estimate a human cortical cell body at <= 0.5 pL and the whole cell at <= 5 pL (p. 14), versus the MADI cGM median of 6.0 pL, which is a bit larger than their own ceiling. Cultured mammalian cells are 0.8-4 pL (p. 15).
5. **v_i = rho*V** is bounded between 0.5 and 0.95 in the MADI library. Independent expectation: 1 - alpha with alpha about 0.2 gives about 0.8; subtract capillary volume (0.03 cGM, 0.014 WM, from MADI II p. 16) and any CSF partial volume. MADI II reports about 0.8 (map); rat MADI reports 0.87-0.92 (above 0.8).
6. **Median vs mean**: MADI medians of rho, V, k_io are separate voxel medians; the product of medians is not the median of the product (Table 2 footnote c). Ranges are FWHM, not SD.
7. **Library granularity**: MADI II says the cGM V histogram is largely set by library granularity (V spacing about 0.2 pL above 8-9 pL), and a test input of k_io 6.6 returned 11 s^-1 (p. 10-11); single-subject medians carry considerable uncertainty.
8. **Fixed-tissue shrinkage and death effects**: fixation can shrink rat brain volume by about 33% (MADI II p. 13, citing Pallotto et al., eLife) and strongly change cell volumes by tonicity; histology density is therefore an upper estimate for in vivo (MADI II p. 14-15).
9. **Species**: human cortical astrocytes are 2.6-fold larger in diameter than rodent ones (Oberheim 2009 [A]); rat cell densities from MADI (0.4-1.7 x 10^6) and rodent histology (mouse cortex neurons 0.09 x 10^6, whole-brain rat IF 0.18 x 10^6) should not be mixed with human references.

---

## 6. Cross-check of `docs/Literature_Parameter_Values.xlsx`

Sheet1 (A1:I85) has columns Springer Sim., **My Sim.** (the user's own simulation values, not literature), Independent, Method, Source, Comments, Species. All sheets read (one sheet).

| check | outcome |
|---|---|
| Springer Sim. cGM V 6.0, rho 1.1e5, k_io 6.6, 0.042 kio V 1.0, v_i 0.8 (map) | match MADI II Table 2 / p. 9 [V] |
| Springer Sim. WM (0.91, 6.9e5, 22, 0.83) | match [V] |
| Thalamus, putamen, caudate rows | match Table 2 [V]; **caudate rho 1.1e5 is internally inconsistent (section 1.2)** and the sheet's "n = 193 voxels (small)" note is correct |
| Rat rows (Schlegel Table 1) | spot-checked neocortex, CC, thalamus, striatum, RG2 and contralateral against the PMC full text: match |
| E4/E13 v_i "~0.85, ex-vivo diffusion literature" | the number is Schlegel's sentence citing Syková & Nicholson 2008; that paper reports ECS fraction about 0.2 from **tracer iontophoresis, a living-tissue method**, so "ex-vivo" is not an accurate label. 1 - alpha = 0.8, not 0.85; also species are mainly rodent |
| E5 FEXI 0.21 / E14 0.26 | are Springer's converted values (Table 3 footnote d), not raw AXR; raw WM AXR is 0.3-1.8 s^-1 (Lampinen 2017 [A]) |
| E5 rat 1.6-8.6 | 1.6 (Meier) and 1.8 (Quirk 1.81) verified from abstracts [A]; 8.6 (Pfeuffer) not verifiable from its abstract |
| E3/E12 rho "1e4-1e5 IF" | MADI II's own characterization (p. 15); my sources give cortex about 0.04-0.10 and WM about 0.02-0.2 x 10^6/uL, i.e. 4-10 x 10^4 (GM) and 2-20 x 10^4 (WM) per uL, so MADI WM 6.9e5 is about 3-30x above and cGM matches |
| E2 V "<=5 geometric; 0.8-4 separated cells" | matches MADI II p. 14-15 [V] |
| E8-E10, E16-E18 PET/MRS rates | match MADI II section 4.3 (p. 16) [V] |
| E74/E80 prostate and colorectal V 0.70 "mouse tumour line (TDS)" | MADI II Table 1 p. 7 [V] cites ref 23 for these; species label is the user's, not re-checked |
| E55 "MADI ~1.7x histology" | matches Schlegel Fig. 9 slope 1.73 (R^2 0.40) [V] |
| H41 "+/- 0.0 across n = 2 (verify)" | printed in Schlegel Table 1 as 39.6 +/- 0.0; the n = 2 SD of exactly 0.0 is suspicious but is as printed |

My Sim. column (user's own): cGM V 2.5 +/- 2.0, rho 7e5 +/- 6e5, k_io 31 +/- 14; WM V 0.8 +/- 0.7, rho 1.1e6 +/- 7e5, k_io 15 +/- 4.5. Not literature; not checked here.

---

## 7. Numbers I could not verify (flagged)

* Human **hippocampus** densities (any source), human **thalamus/striatum** densities (only counts without volumes, and the Kreczmanski 2007 stereology densities are paywalled), human **cerebellum non-neuronal count** (16 B is quoted in von Bartheld's text; original Azevedo table not opened), Andrade-Moraes 2013 regional IF densities.
* AXR inputs behind the FEXI-converted k_io 0.21 (GM) and 0.26 (WM) in MADI II Table 3; human GM AXR values from Bai 2020 / Lampinen 2017 (abstracts contain WM numbers only).
* Pfeuffer 1999 k_io 8.6 s^-1 (only seen in MADI II Table 3); Lee 2022 ISMRM human cortex 2-7 ms; Nilsson-attributed 0.4 s^-1 in Jensen 2024; Pyatigorskaya 2014 R_KM 26 +/- 1 s^-1 (all via Jensen 2024).
* "JOINT" and "KDE" exchange models: not identified.
* Pakkenberg & Gundersen 1988 thalamic ratio (17:1) and the older WM/GM densities (Blinkov, Hess, Schlote, Garcia-Marin) are second-hand through reviews.
* Soma-only human neuron volumes: no verified source (only the MADI authors' <= 0.5 pL estimate and rat soma radii).
* Whether MADI II's caudate rho is a typo (section 1.2): inferred, not confirmed.
* The Jelescu 2022 NEXI t_ex values: I read 21 +/- 4 ms (cortex) and 16 +/- 3 ms (hippocampus) in the arXiv text and "15-60 ms" in the abstract; Jensen 2024 quotes 41 +/- 18 ms and 28 +/- 15 ms (secondary). The published version's tables were not opened, so the "primary" published values are uncertain.

## 8. DOIs checked (Europe PMC / Crossref / PDF)

MADI I 10.1002/nbm.4781; MADI II 10.1002/nbm.4782; Schlegel 10.1002/nbm.70232; Neil & Ackerman 10.1002/nbm.4841; NEXI 10.1016/j.neuroimage.2022.119277; Uhl 10.1162/imag_a_00104 (Crossref confirmed); Olesen 10.1016/j.neuroimage.2022.118976; Lasic 10.1002/mrm.22782; Nilsson 10.1002/mrm.24395; Lampinen 10.1002/mrm.26195; Bai 2020 10.1016/j.neuroimage.2020.117039; Bai 2019 10.1002/mrm.27473; Li 2022 10.1016/j.neuroimage.2021.118831; Li 2023 10.1002/mrm.29536; Lee 2020 10.1016/j.neuroimage.2020.117054; Chakwizira 2022 10.1002/nbm.4827 and 2023 10.1016/j.neuroimage.2023.120409; Jensen 2024 10.1162/imag_a_00335; Gardier 10.1002/mrm.29720; Williamson 10.7554/elife.51101; Quirk 10.1002/mrm.10565; Meier 10.1002/mrm.10558; Pfeuffer 10.1007/bf02590526; Yang 10.1002/mrm.26781; Rooney 10.1002/nbm.3294; Syková 10.1152/physrev.00027.2007; Azevedo 10.1002/cne.21974; HH 2009 10.3389/neuro.09.031.2009; HH 2006 10.1073/pnas.0604911103; von Bartheld 10.1002/cne.24040; Pakkenberg & Gundersen 1997 and Pelvig 2008 as above; Pakkenberg 2003 10.1016/s0531-5565(02)00151-1; Andrade-Moraes 10.1093/brain/awt273; Kreczmanski 10.1093/brain/awl386; Keller 10.3389/fnana.2018.00083; Oberheim 10.1523/jneurosci.4707-08.2009; Palombo (SANDI) 10.1016/j.neuroimage.2020.116835; Ianus 2021 10.1016/j.neuroimage.2021.118424 (DDE simulation of soma size/branching, no exchange rates); Tian 2022 10.1038/s41597-021-01092-6 (Crossref: Sci Data 9:7).

## Comparison with the CDMD cohort (A8)

Written by the coordinator; kept in `literature_comparison.md` (also included in `report.md`). Summary: cerebral WM k_io (22 s⁻¹) and v_i match MADI II; caudate V matches (and ρ too if the printed value is a typo); cortical GM disagrees by about 10× in k_io and ρ and about 8× in V; cohort ρ is 1.0–1.5 ×10⁶/µL in every region, a much narrower tissue range than MADI II or histology.

<!-- previous placeholder text follows -->


to be filled by coordinator
