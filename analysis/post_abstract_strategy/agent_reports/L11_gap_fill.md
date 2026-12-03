# L11 literature gap-fill

Reading-status key: [full text] = full text read; [HTML full text] = PMC/bioRxiv HTML read; [abstract only] = abstract or record read; [snippet only] = search snippet only. Equation text from PMC was extracted by a fetch model; where noted it was checked against a second extraction.

## Q1. Lee H-H, Novikov DS, Fieremans E, Huang SY. Magn Reson Med 2025;93(3):1329-1347

- Title: "Revealing membrane integrity and cell size from diffusion kurtosis time dependence."
- DOI 10.1002/mrm.30335; PMID 39473219; PMCID PMC11955223 (epub 2024-10-29). No arXiv or bioRxiv preprint found in the record.
- Read: [HTML full text] PMC11955223 (Section 2, Eqs. 12a-c; Appendix A) and [abstract only] Europe PMC.
- Peak-time result (Eq. 12a): t_peak = sqrt((6/5) * t_c * t_r). Eq. 12b rewrites this with t_ex = (1-f) * t_r: t_peak = sqrt((6/5) * t_c * t_ex / (1-f)). Eq. 12c: t_peak = sqrt((2/5) * R^3 / (kappa * D0,ec)). The second extraction gave "tpeak = 6/5 tc tr" directly, which confirms the 6/5 prefactor.
- Symbols:
  - t_c = R^2 / D0,ec: extracellular correlation time. R is the sphere radius, not the diameter. D0,ec is the extracellular intrinsic diffusivity. The t_c formula is derived in Appendix A, not quoted as a definition.
  - t_r = 1 / r_(i->e) = R / (3 kappa) for spheres: intracellular residence time, with r_(i->e) = kappa * (S/V)_ic.
  - t_ex = (1-f) * t_r: exchange time. f is the intracellular volume fraction, and f enters only through t_ex (Eq. 12b), not through Eq. 12a.
  - kappa: membrane permeability.
- Regime: adiabatic Karger-model extension, valid for t_c, t_D << t_peak << t_ex (barrier-limited exchange), narrow-pulse limit. Eq. 12 holds with high accuracy when t_r >= t_c. Appendix A gives a correction, t~peak = sqrt(6/5 t_c t_r) * (1 + t_c/(...t_r)).
- Substrate: Monte Carlo simulations only, densely packed permeable spheres (999 spheres, periodic boundaries). No in vivo validation.
- Numbers quoted in the paper (not all are measurements):
  - Rat cortex, 17.2 T (Pyatigorskaya et al.): t_peak ~ 10 ms.
  - Cuprizone mouse brain ex vivo (Aggarwal et al.): t_peak ~ 20 ms (cerebellar granule layer), ~ 10 ms (cortex).
  - Fixed porcine spinal cord ex vivo (Jespersen et al.): t_peak ~ 70 ms.
  - Mouse GL261 and 4T1 tumours (Zhang et al.): t_peak ~ 100 ms.
  - Worked example only: 15 um cells, D_ic ~ 1.5 um^2/ms give t_D ~ 38 ms.
- Verdict on project notes:
  - Note A, t_peak = sqrt(1.2 * t_c * t_r): matches Eq. 12a exactly (6/5 = 1.2), with t_r the intracellular residence time.
  - Note B, t_peak ~ sqrt(3 f t_ex t_c): not in the paper. The paper's form is sqrt((6/5) t_c t_ex / (1-f)). These differ in both prefactor and f-dependence and should not be used.

## Q2. Dong T et al. NeuroImage 2025;314:121258

- Title: "In vivo cortical microstructure mapping using high-gradient diffusion MRI accounting for intercompartmental water exchange effects."
- Authors: Tanxin Dong, Hong-Hsi Lee, Han Zang, Hansol Lee, Qiyuan Tian, Liang Wan, Qiuyun Fan, Susie Y. Huang.
- PMID 40349743; PMCID PMC12270005. No preprint DOI listed.
- Read: [HTML full text] PMC12270005 (methods and discussion, first ~100k of ~139k characters), [abstract only] Europe PMC.
- Dataset: MGH Connectome Diffusion Microstructure Dataset (CDMD). 13 healthy adults, 3T Connectome scanner, 300 mT/m. Diffusion times Delta = 19 and 49 ms, delta = 8 ms. 16 b-shells, 8 gradient amplitudes (30-290 mT/m) per diffusion time. 2 mm isotropic voxels. No explicit b-value range given in the text read.
- Model: SANDIX. Soma as impermeable sphere (SANDI), with exchange between neurite and extracellular space via anisotropic Karger model.
- Inference: voxel-wise MCMC, 200,000 samples, 20,000 burn-in, thinning 100. Priors: R_sphere 0-20 um, D_in and D_ex 0-3 um^2/ms, t_ex 15-150 ms. D_sphere fixed at 3 um^2/ms.
- Exchange times: cortex (GM) ~ 25 ms; white matter ~ 150 ms (at the upper bound). The Discussion compares the cortical value with NEXI ~ 30 ms.
- Soma radius in cortex: no numeric value in the text read; f_sphere maps are higher in cortex than WM, but numbers are not given in the text (may be in figures).
- Identifiability (from the paper): exchange times were "the most difficult to obtain." The protocol "lacks optimal sensitivity for simultaneous estimation of soma radius R_sphere and water exchange time t_ex." Signal variation is minimal for t_ex above the sampled diffusion times, so the two Deltas constrain t_ex mainly in about 19-49 ms. Cortical estimates show a boundary peak near the upper bound. Authors say exchange times "need to be interpreted with caution."

## Q3. Williamson NH, Ravin R, Cai TX, Rey JA, Basser PJ. bioRxiv 10.1101/2025.05.27.655493 (v1)

- Title: "Passive water exchange between multiple sites can explain why apparent exchange rate constants depend on ionic and osmotic conditions in gray matter."
- Read: [HTML full text] bioRxiv v1 (first ~100k of ~234k characters). Journal version (Magn Reson Lett, doi 10.1016/j.mrl.2025.200225) not checked: not reachable in this session, and not mentioned in the text read.
- Main claim: apparent exchange rate (AXR, DEXSY-type) changes with osmotic/ionic conditions via passive exchange in a three-site model, with no active water cycling. The mechanism is a shift in extracellular volume fraction.
- Rates (simulated, not fitted): fast transmembrane exchange k_t = 300 s^-1 (ECS-ICS); slow geometric exchange between intracellular compartments k_g = 30 s^-1.
- AXR ~ 140 s^-1 at V = -48 mV, falling to ~ 40 s^-1 at V = -10 mV (simulated pump inhibition). ADC falls ~ 23% in the same comparison. Experimental comparator cited: ouabain, 140 to 40 s^-1 in neonatal mouse spinal cord.
- Tissue: gray matter, modelled on neonatal mouse spinal cord. Theoretical only.
- Mixing time: the paper does not state that AXR depends on the mixing-time window. Simulations span 0.2-300 ms, and a single first-order rate is fitted. The authors note first-order exchange holds for barrier-limited transmembrane exchange but not geometric exchange.

## Q4. Ischaemia / post-mortem diffusion time course

Verified from abstracts only ([abstract only]):

- Does MD, Parsons EC, Gore JC. "Oscillating gradient measurements of water diffusion in normal and globally ischemic rat brain." MRM 2003;49(2):206-215. PMID 12541239; DOI 10.1002/mrm.10385. Diffusion times 9.75 ms down to 375 us. ADC rose by up to 24% in vivo and up to 50% post mortem. Post-mortem differences are interpreted as more restriction and/or less flow, tentatively on a ~2 um scale. Note: this is an ADC increase, which contradicts the usual ADC-fall picture. The direction must be checked against the full text before use. No kurtosis or exchange measurement in the abstract.
- Pfeuffer J, Provencher SW, Gruetter R. "Water diffusion in rat brain in vivo as detected at very large b values is multicompartmental." MAGMA 1999;8(2):98-108. PMID 10456372; DOI 10.1007/bf02590526. Includes global ischaemia. Four-exponential fit explains ischaemic changes by volume fraction alone, with ADC unchanged. No ADC percent, extracellular volume number, or post-mortem data in the abstract.
- de Crespigny AJ, Rother J, Beaulieu C, Moseley ME, Hoehn M. "Rapid monitoring of diffusion, DC potential, and blood oxygenation changes during global ischemia. Effects of hypoglycemia, hyperglycemia, and TTX." Stroke 1999;30(10):2212-2222. PMID 10512931; DOI 10.1161/01.str.30.10.2212. Rapid ADC drop coincides with anoxic depolarisation; hypoglycaemia accelerates it. No numeric ADC percent or time-to-plateau in the abstract.
- Benveniste H, Hedlund LW, Johnson GA. "Mechanism of detection of acute cerebral ischemia in rats by diffusion-weighted magnetic resonance microscopy." Stroke 1992;23(5):746-754. PMID 1374575; DOI 10.1161/01.str.23.5.746. ADC reduced by 33% at 3 h of focal ischaemia (striatum, olfactory cortex). Glutamate -35%, NMDA -40%. Authors attribute the ADC drop to extracellular-to-intracellular water shift. Time to plateau not reported.

Not accessed in this session (no verified numbers):
- Moseley 1990; Busza 1992; Hossmann and Hoehn-Berlage; Davis 1994; Van der Toorn 1996.
- Sykova / Nicholson extracellular volume fraction (~0.20 to ~0.05): not verified.
- Post-mortem brain temperature drop in the scanner: not verified.
- Any NEXI, SMEX, FEXI, or kurtosis time-dependence study before and after death or during ischaemia (Jelescu, Shemesh, Lampinen 2021): not searched in this session.

## Search and access status

- Rate limit hit once; resumed after reset.
- About 8 fetch or search calls were used, within the ~10 budget.
- Not read in full: Dong et al. methods beyond ~100k characters; Williamson et al. beyond ~100k characters; Does 2003 full text.
