# TITLE
Mixing diffusion times at a fixed shell budget resolves the restriction–exchange trade-off in simulation-based diffusion MRI

# IMPACT
Water-exchange estimates from simulation-library diffusion models depended on which diffusion time was acquired. Spreading the same number of shells over two diffusion times removed this dependence, suggesting that future exchange-imaging protocols should always include more than one diffusion time.

# SYNOPSIS
## Motivation
Simulation-library methods estimate water exchange, cell size and density from diffusion MRI, but have only been used with one diffusion time, although exchange is time-dependent.
## Goal(s)
To test whether single-diffusion-time exchange estimates depend on the diffusion time chosen.
## Approach
In 14 healthy adults (7 rescanned), we compared single-Δ and mixed-Δ protocols with the same three shells, fitted with a Monte Carlo cell library.
## Results
Single-Δ fits traded cell size against exchange, so white-matter exchange rates differed two-fold between Δ = 19 and 49 ms. Mixed-Δ protocols agreed with each other and with the full nine-shell fit.

# BODY
## Introduction
Diffusion MRI models of water exchange roughly fall into two groups. Analytical models, based on the Kärger two-compartment equations¹, describe exchange between explicit compartments and rely on data at multiple diffusion times to estimate it²⁻⁵. Simulation-library methods, such as MADI⁶˒⁷, take a different approach, comparing the measured signal to a precomputed library of Monte Carlo signals from virtual cell geometries and inferring an exchange rate (k_io) together with cell size and cell density. These methods have so far used a single diffusion time (Δ)⁶⁻⁸, implicitly assuming that the b-value dependence at one Δ is sufficient to separate restriction from exchange. However, with one Δ, a decay curve could in principle be explained either by small cells with fast exchange or by larger cells with slow exchange. The aim of this study was to test whether single-Δ exchange estimates depend on the Δ chosen, and whether combining two Δs resolves this without increasing the number of acquired shells.

## Methods
*Data.* We used the public MGH Connectome Diffusion Microstructure Dataset⁹ (3T Connectom, G_max = 300 mT/m, δ = 8 ms, Δ = 19 and 49 ms, TE = 77 ms, 2 mm isotropic), including the 14 subjects with phase-corrected real-valued data (no Rician noise floor), 7 of whom were rescanned. Directions were averaged per shell (Δ19: b = 1500–6000 s/mm², 5 shells; Δ49: b = 2300–9850 s/mm², 4 shells).

*Protocols.* Four three-shell protocols were compared (Fig. 1A): Δ19-only (b = 2400, 4750, 6000), Δ49-only (b = 2300, 4250, 6750), and two mixed-Δ protocols (Mixed A: Δ19 b = 2400, 6000 + Δ49 b = 4250; Mixed B: Δ49 b = 2300, 6750 + Δ19 b = 4750). A fit to all nine shells served as the reference.

*Model fitting.* Signals were fitted with a Monte Carlo library of contracted-Voronoi cell ensembles (18,819 entries; k_io 0–130 s⁻¹, V 0.04–92 pL; D₀ = 3 µm²/ms, finite gradient pulses) using the Bayesian posterior mean, with S₀ fixed to the b = 0 signal.

*Analysis.* Regional medians were taken in FreeSurfer white matter (WM), thalamus and cortical grey matter (GM), excluding CSF. As a model-free check, we computed S(Δ49)/S(Δ19) at matched b = 4250 s/mm². Protocols were compared using ratios of regional estimates (mean ± SD over subjects), the GM–WM k_io contrast relative to the nine-shell fit, and test-retest within-subject coefficient of variation (wCV).

## Results
The signal depended on Δ in a tissue-specific way (Fig. 1B): at matched b, S(Δ49)/S(Δ19) was 0.90 in cortex, 0.94 in thalamus and 0.99 in WM, consistent with exchange in grey matter.

The two single-Δ protocols gave clearly different answers (Fig. 2). In WM, k_io was 57.0 ± 1.9 s⁻¹ with Δ19-only but 27.2 ± 1.3 s⁻¹ with Δ49-only (ratio 0.48 ± 0.01), while the fitted cell volume increased from 0.25 to 0.44 pL. Thalamus showed the same pattern (71.2 vs 36.1 s⁻¹; 0.31 vs 0.59 pL). In cortex, k_io was similar (60 vs 62 s⁻¹) but cell density differed two-fold (ratio 1.99 ± 0.20). The mixed protocols agreed with each other (WM k_io 23.1 ± 1.8 vs 23.4 ± 1.0 s⁻¹) and with the nine-shell fit (22.3 ± 1.3 s⁻¹), with WM k_io ratios to the nine-shell fit of 1.04–1.05, compared to 2.56 (Δ19-only) and 1.22 (Δ49-only) (Fig. 3A).

Single-Δ fits also lost tissue contrast: Δ19-only recovered only 7% of the nine-shell GM–WM k_io difference, Δ49-only 76%, and the mixed protocols 84–99% (Fig. 3B). All protocols were repeatable, with median wCV between 1.7% and 3.0% (Fig. 4).

## Discussion
With a single Δ, the library fits moved along a trade-off between cell size and exchange: Δ19 favoured small cells with fast exchange, Δ49 larger cells with slower exchange. Since test-retest variability was only 2–3% for every protocol, these differences are systematic rather than noise, so a single-Δ protocol can give repeatable but Δ-dependent exchange estimates. Adding a second Δ, without adding shells, constrained the trade-off and gave estimates consistent between protocols and close to the full acquisition. This agrees with the reasoning behind analytical exchange models²⁻⁵, and the model-free ratio shows the Δ-dependence is present in the data before any model is applied. Limitations include only two diffusion times, a single site, healthy subjects, the nine-shell fit being a reference rather than ground truth, and fit residuals about 1.6 times the noise level.

## Conclusion
Exchange estimates from simulation-library diffusion models depend on the diffusion time when only one is acquired. Distributing the same number of shells across two diffusion times removes this dependence.

# FIGURE CAPTIONS
**Figure 1.** (A) The four three-shell protocols compared, and the nine-shell reference. (B) Model-free signal ratio S(Δ49)/S(Δ19) at b = 4250 s/mm² by region (14 subjects; points are subjects, bars are medians). Values below 1 indicate less signal at the longer diffusion time, consistent with exchange.

**Figure 2.** Cell-size–exchange trade-off with a single Δ. Regional k_io (top) and model cell volume V (bottom) in white matter and thalamus for each protocol (points are subjects, bars are medians). Δ19-only selects small cells with fast exchange, Δ49-only larger cells with slower exchange; the mixed protocols lie close to the nine-shell fit.

**Figure 3.** (A) Ratio of each three-shell protocol's regional k_io to the nine-shell fit (mean ± SD over 14 subjects). (B) Grey–white matter k_io contrast for each protocol, relative to the nine-shell contrast (1 = same contrast).

**Figure 4.** (A) Representative k_io maps for each protocol (one subject, axial slice through the thalamus). (B) Test-retest wCV of regional estimates for each protocol (7 rescanned subjects; points are region × parameter combinations, bars and labels are medians).

# ACKNOWLEDGEMENTS
Data were provided by the MGH Connectome Diffusion Microstructure Dataset (Tian et al., 2022). [Funding.] [Code/data links.]

# REFERENCES
1. Kärger J. NMR self-diffusion studies in heterogeneous systems. Adv Colloid Interface Sci. 1985;23:129-148.
2. Jelescu IO, de Skowronski A, Geffroy F, Palombo M, Novikov DS. Neurite Exchange Imaging (NEXI): a minimal model of diffusion in gray matter with inter-compartment water exchange. NeuroImage. 2022;256:119277. doi:10.1016/j.neuroimage.2022.119277
3. Uhl Q, Pavan T, Molendowska M, Jones DK, Palombo M, Jelescu IO. Quantifying human gray matter microstructure using neurite exchange imaging (NEXI) and 300 mT/m gradients. Imaging Neurosci. 2024;2:1-19. doi:10.1162/imag_a_00104
4. Olesen JL, Østergaard L, Shemesh N, Jespersen SN. Diffusion time dependence, power-law scaling, and exchange in gray matter. NeuroImage. 2022;251:118976. doi:10.1016/j.neuroimage.2022.118976
5. Lasič S, Nilsson M, Lätt J, Ståhlberg F, Topgaard D. Apparent exchange rate mapping with diffusion MRI. Magn Reson Med. 2011;66(2):356-365. doi:10.1002/mrm.22782
6. Springer CS Jr, Baker EM, Li X, et al. Metabolic activity diffusion imaging (MADI): I. Metabolic, cytometric modeling and simulations. NMR Biomed. 2023;36(1):e4781. doi:10.1002/nbm.4781
7. Springer CS Jr, Baker EM, Li X, et al. Metabolic activity diffusion imaging (MADI): II. Noninvasive, high-resolution human brain mapping of sodium pump flux and cell metrics. NMR Biomed. 2023;36(1):e4782. doi:10.1002/nbm.4782
8. Schlegel J, et al. NMR Biomed. 2026;39:e70232. doi:10.1002/nbm.70232
9. Tian Q, Fan Q, Witzel T, et al. Comprehensive diffusion MRI dataset for in vivo human brain microstructure mapping using 300 mT/m gradients. Sci Data. 2022;9:7. doi:10.1038/s41597-021-01092-6
