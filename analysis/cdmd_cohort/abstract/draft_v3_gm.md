##TITLE
A second diffusion time, not more b-values, constrains simulation-library cell metrics in human grey matter

##IMPACT
Simulation-library diffusion models fitted at one diffusion time give repeatable but largely prior-driven cell estimates, even with more b-values. Acquiring two diffusion times, at no extra shell cost, should become standard for these methods.

##SYNOPSIS
Motivation: Simulation-library methods infer water exchange, cell size and cell density from diffusion MRI, but have used a single diffusion time.
Goal(s): To test whether one diffusion time constrains these parameters, and whether a second helps at a fixed shell budget.
Approach: In 14 healthy adults, we compared Bayesian library fits from single- and two-diffusion-time protocols in grey matter, using posterior widths and test-retest data.
Results: With one diffusion time, cell-density and cell-volume posteriors stayed broad even with all shells; three shells over two diffusion times narrowed them 2-4-fold.

##BODY
Introduction
Analytical models of water exchange, based on the Kärger two-compartment equations[1], are fitted to data at multiple diffusion times[2-5]. Simulation-library methods instead match the signal to a library of Monte Carlo signals from virtual cell geometries, inferring an exchange rate (kio) together with cell volume (V) and density (ρ)[6,7]. These methods have so far used a single diffusion time (Δ)[6-8], and MADI II identified non-unique library matching as the main remaining challenge, suggesting richer acquisitions as a remedy[7]. With one Δ, a decay could be explained by small cells with fast exchange or larger cells with slow exchange. Using the full Bayesian posterior, we tested in grey matter (GM) whether one Δ constrains these parameters, and whether a second Δ helps more than additional b-values.

Methods
We used the MGH Connectome Diffusion Microstructure Dataset[9] (3 T Connectom, Gmax = 300 mT/m, δ = 8 ms, Δ = 19 and 49 ms, TE = 77 ms for both Δs, 2 mm isotropic): 14 subjects with phase-corrected real-valued data[10], 7 rescanned the same day. Direction-averaged shells with b = 1500-9850 s/mm² were used (Δ19: 5 shells, b ≤ 6000; Δ49: 4 shells, b ≥ 2300).
We compared four three-shell protocols (Fig. 1A): Δ19-only (b = 2400, 4750, 6000), Δ49-only (2300, 4250, 6750), Mixed A (Δ19 2400, 6000 + Δ49 4250) and Mixed B (Δ49 2300, 6750 + Δ19 4750); the two single-Δ protocols using all shells of their Δ (5 and 4 shells); and all nine shells as reference.
Signals were fitted with an independent implementation of the contracted-Voronoi cell library[6] (18,819 entries; kio 0-130 s⁻¹, ρ 10⁴-10⁷ cells/µL, V 0.04-92 pL, intracellular fraction vi 0.4-0.99, D0 = 3 µm²/ms, finite pulses). The Bayesian posterior used a prior uniform in kio, ρ and V and a Gaussian likelihood (σ = 0.011, the tissue fit residual).
Regional medians were taken in FreeSurfer[11] cortex, caudate, putamen, hippocampus and cerebellar cortex. White matter was excluded because the library's isotropic cells cannot represent fibres. Posterior precision was the 90% credible-interval width divided by the prior's (log scale for ρ and V, linear for kio; 1 = no information), recomputed for 400 voxels per region and subject. We also report test-retest within-subject coefficients of variation (wCV, 7 pairs) and projected posterior means onto a segmentation-derived cortical surface. As a model-free check, we computed S(Δ49)/S(Δ19) at b = 2300 and 4250 s/mm², interpolating the Δ19 signal in log space between neighbouring shells.

Results
The GM signal was lower at the longer Δ, increasingly so at higher b: S(Δ49)/S(Δ19) was 0.96-0.97 at b = 2300 and 0.88-0.92 at b = 4250 s/mm², against ≈0.99 in white matter (Fig. 1), consistent with the exchange signature reported for this dataset[12].
With one Δ, cell density and volume were poorly constrained: the posterior interval spanned 0.35-0.61 of the prior's for ρ and 0.34-0.62 for V (Fig. 2, Table 1). All shells of one Δ barely changed this (ρ 0.32-0.60, V 0.31-0.60), whereas three shells over two Δs gave 0.09-0.19 and 0.07-0.17, and nine shells 0.04-0.07 and 0.05-0.07. Single-Δ ρ estimates were also shifted, at 1.0-2.9 times the nine-shell value (mixed: 0.93-1.28; Table 1). On the cortical surface, single-Δ ρ or V maps departed from the nine-shell maps across the cortex (Fig. 3).
For kio, the interval spanned 0.71-0.98 of the prior's with Δ19, 0.32-0.86 with Δ49, 0.26-0.66 mixed and 0.08-0.42 with nine shells. Δ19 fits gave 1.6-2.0 times the nine-shell kio in putamen, hippocampus and cerebellar cortex even with five shells; Δ49 and mixed fits were within 0.86-1.38 times everywhere.
The three-shell single-Δ fits were nevertheless the most repeatable: median wCV of kio, ρ and V across regions was 1.7-2.1%, against 2.8-3.5% for mixed protocols and 3.5% for nine shells (Table 1). With all shells, Δ49 stayed at 1.8% but Δ19 went up to 3.8%. Δ49-only ρ had a wCV of 0.7-1.4% while its posterior interval spanned 0.52-0.61 of the prior's.

Discussion
Our results suggest that with a single Δ, the GM signal mostly constrains a combination of cell density and volume rather than each one on its own. Because of this the posterior spreads out along the ρ-V trade-off, and the estimates end up reflecting the prior and whichever Δ was used. Adding more b-values at the same Δ did not fix this, but adding a second Δ did, without needing any extra shells. This is in line with why analytical exchange models are fit to data at multiple diffusion times[2-5,13]. It also means that high repeatability is not evidence that a parameter is identifiable, since an estimate that is mostly driven by the prior will be reproducible either way. The exchange rate behaved differently and mainly depended on whether the long Δ was included, which is where the exchange-like signal decrease shows up. So single-Δ library maps[7,8] should be interpreted with caution. Limitations include the use of only two diffusion times, a single site and only looking at GM. The cell geometry is also idealised, so the values are apparent, and the posterior widths depend on the assumed noise level (although this was the same for every protocol).

Conclusion
In grey matter, simulation-library fits at one diffusion time leave cell density and volume largely unconstrained, even with more b-values, while remaining highly repeatable. Acquiring two diffusion times at the same shell budget narrows their posteriors 2-4-fold.

##CAPTIONS
Fig 1. (A) The seven protocols (shell count in brackets). (B) Model-free ratio S(Δ49)/S(Δ19) at b = 2300 and 4250 s/mm² on the left cortical surface of a representative subject. (C) The same ratio from region-mean signals in five GM regions and white matter (14 subjects; points are subjects, bars medians). Values below 1 mean less signal at the longer diffusion time, consistent with exchange.
Fig 2. Marginal posteriors of kio, ρ and V for one subject's region-averaged cortex and putamen signal, for each protocol, with the prior (grey). Bars: posterior median and 90% interval. With one Δ, ρ and V stay close to the prior even with all shells; two Δs narrow them.
Fig 3. Posterior means of kio, ρ and V on the left cortical surface (lateral and medial views) of a representative subject, for the single-Δ protocols using all shells of their Δ, the two mixed protocols and all nine shells. Under each protocol: cohort median of the cortical posterior mean (14 subjects).
Table 1. Regional posterior means (mean ± SD over 14 subjects) in cortex, putamen and hippocampus; posterior 90% credible-interval width as a fraction of the prior's (log scale for ρ and V, linear for kio; 1 = no information); and test-retest wCV (7 pairs). Width and wCV are medians over five GM regions. Columns: protocols, shell count in brackets.

##REFERENCES
1. Kärger J. NMR self-diffusion studies in heterogeneous systems. Adv Colloid Interface Sci. 1985;23:129-148. doi:10.1016/0001-8686(85)80018-X
2. Jelescu IO, de Skowronski A, Geffroy F, Palombo M, Novikov DS. Neurite Exchange Imaging (NEXI): a minimal model of diffusion in gray matter with inter-compartment water exchange. NeuroImage. 2022;256:119277. doi:10.1016/j.neuroimage.2022.119277
3. Uhl Q, Pavan T, Molendowska M, Jones DK, Palombo M, Jelescu IO. Quantifying human gray matter microstructure using neurite exchange imaging (NEXI) and 300 mT/m gradients. Imaging Neurosci. 2024;2:1-19. doi:10.1162/imag_a_00104
4. Olesen JL, Østergaard L, Shemesh N, Jespersen SN. Diffusion time dependence, power-law scaling, and exchange in gray matter. NeuroImage. 2022;251:118976. doi:10.1016/j.neuroimage.2022.118976
5. Lasič S, Nilsson M, Lätt J, Ståhlberg F, Topgaard D. Apparent exchange rate mapping with diffusion MRI. Magn Reson Med. 2011;66(2):356-365. doi:10.1002/mrm.22782
6. Springer CS Jr, Baker EM, Li X, et al. Metabolic activity diffusion imaging (MADI): I. Metabolic, cytometric modeling and simulations. NMR Biomed. 2023;36(1):e4781. doi:10.1002/nbm.4781
7. Springer CS Jr, Baker EM, Li X, et al. Metabolic activity diffusion imaging (MADI): II. Noninvasive, high-resolution human brain mapping of sodium pump flux and cell metrics. NMR Biomed. 2023;36(1):e4782. doi:10.1002/nbm.4782
8. Schlegel JW, Holland SM, Kelly FD, et al. Non-invasive, high-resolution (¹H₂O) metabolic activity diffusion imaging [MADI] of rat glioma. NMR Biomed. 2026;39(3):e70232. doi:10.1002/nbm.70232
9. Tian Q, Fan Q, Witzel T, et al. Comprehensive diffusion MRI dataset for in vivo human brain microstructure mapping using 300 mT/m gradients. Sci Data. 2022;9(1):7. doi:10.1038/s41597-021-01092-6
10. Eichner C, Cauley SF, Cohen-Adad J, et al. Real diffusion-weighted MRI enabling true signal averaging and increased diffusion contrast. NeuroImage. 2015;122:373-384. doi:10.1016/j.neuroimage.2015.07.074
11. Fischl B. FreeSurfer. NeuroImage. 2012;62(2):774-781. doi:10.1016/j.neuroimage.2012.01.021
12. Mezzano S, Uhl Q, Pavan T, et al. Comparative systematic analysis of gray matter biophysical models on a public dataset. Magn Reson Med. 2026;96(5):2278-2291. doi:10.1002/mrm.70507
13. Jallais M, Uhl Q, Pavan T, et al. Bayesian insights into exchange and restriction in gray matter diffusion MRI. Imaging Neurosci. 2026. doi:10.1162/IMAG.a.1317
