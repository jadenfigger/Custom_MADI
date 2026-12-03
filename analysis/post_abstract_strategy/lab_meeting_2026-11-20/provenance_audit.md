# Provenance audit for the 20 November 2026 lab meeting

Read-only source audit. Existing figures and scientific outputs were not regenerated or changed. `validate_sources.py` in this folder re-computes the archived cortical marginal/profile summaries directly from the existing libraries and shell-signal CSV, and checks per-volume acquisition tables. It passed on 20 November 2026. Masks were traced to source code, not re-extracted from 4D images in this lightweight check.

## Acquisition facts and source hierarchy

| Item | CDMD, sub-002 ses-01 | Connectome 2.0, ds006181 sub-01 |
|---|---|---|
| Scanner | MGH-USC 3 T Siemens MAGNETOM CONNECTOM | Siemens MAGNETOM Connectom.X, Connectome 2.0 |
| Gradient hardware capability | 300 mT/m amplitude, 200 T/m/s slew | 500 mT/m amplitude, 600 T/m/s slew |
| Actual sequence information | Gradient amplitudes 31,68,105,142,179,216,253,290 mT/m; slew de-rated to 62.5 T/m/s during diffusion encoding | Exact applied slew/waveforms not established by the local dataset README; hardware ceiling is not the sequence waveform |
| Nominal acquired voxel | 2 mm isotropic | 2 mm isotropic |
| Local image grid | real image shape 70 x 108 x 108 x 850; header spacing 2.0 x 2.0370371 x 2.0370371 mm | raw/preprocessed shape 110 x 110 x 66; header spacing 2 x 2 x 2 mm |
| Pulse duration delta | 8 ms | 6 ms |
| Pulse separation Delta | 19 and 49 ms | 13 and 30 ms |
| Echo time | 77 ms | 53 ms |
| TR | Primary paper 3.8 s; local real image header 3.8 s | Raw header 3.6 s; merged derivative header 1 s is not an acquisition TR |
| Total shared DWI series | 800 nonzero-b + 50 interspersed b0 = 850 | 800 nonzero-b + 86 AP b0 + 10 PA b0 = 896 merged volumes |
| Reverse phase b0 | Primary paper says five additional PA b0, acquired for distortion correction; these are not additional volumes in the shared 850-volume DWI file | Ten PA b0 are first 10 volumes of merged derivative, excluded from local per-run signal normalisation |
| In-plane / SMS acceleration | GRAPPA 2 / SMS 2 | GRAPPA 2 / SMS 2 |

Primary source: Tian et al. *Scientific Data* 9,7 (2022), [full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC8766594/), DOI 10.1038/s41597-021-01092-6. Scanner capability cross-check supplied by parent: [Connectome 2.0 hardware paper](https://www.nature.com/articles/s41551-025-01457-x). The local C2 README's `600 mT/m/s` is a units typo: the scanner paper gives 600 **T/m/s**. Do not propagate the README units. Original Connectom 200 mT/m/ms = 200 T/m/s; actual CDMD diffusion-encoding limit 62.5 mT/m/ms = 62.5 T/m/s.

Local acquisition sources: `data/subjects/connectome2_ds006181/README.md`; derivative `.bval`, `.diffusionTime`, `.pulseWidth`, `.phaseEncoding`; raw `.bval` files; `data/subjects/cdmd/sub-002/ses-01/dwi/sub-002_ses-01_part-real_dwi.{bval,delta,nii.gz}`. CDMD `.json` sidecars were generated during local conversion and copied across sessions, rather than being original per-scan DICOM sidecars; use the primary paper for acquisition specifications. The nominal-vs-header spacing discrepancy is a fact, not a diagnosed correction issue.

## Complete acquired protocol versus fitted subsets

Both acquisitions have the same sixteen nominal nonzero-b shells, but different delta/Delta. Values below are s/mm2.

| Time block | Nominal b-values | Direction count per shell |
|---|---|---|
| Short (CDMD 19 ms; C2 13 ms) | 50,350,800,1500 | 32 each |
| Short | 2400,3450,4750,6000 | 64 each |
| Long (CDMD 49 ms; C2 30 ms) | 200,950,2300 | 32 each |
| Long | 4250,6750,9850,13500,17800 | 64 each |

The nine fitted shells are short **1500,2400,3450,4750,6000** and long **2300,4250,6750,9850**. They comprise 512 DWI volumes per acquisition (288 short + 224 long) before shell averaging. They are not the complete acquisition. Local raw C2 b-values jitter about nominal shells; the author derivative snaps them and encodes the 2400 shell as 2401 (64 volumes), which `c2_sub01_prep.py` relabels 2400 for modelling. Derivative b0 count by time sidecar is 42 at Delta13 and 54 at Delta30, the latter including ten PA volumes.

The existing cortical marginal/profile figure uses the abstract's **three-shell** single-time controls, rather than all available shells at each time:

| Figure row | Shells | Number |
|---|---|---:|
| short | short 2400,4750,6000 | 3 |
| long | long 2300,4250,6750 | 3 |
| mixed | short 2400,6000 + long 4250 | 3 |
| all9 | the five short + four long fitted shells above | 9 |

## Preprocessing and measured signals

CDMD author processing: gradient-nonlinearity, TOPUP susceptibility correction, EDDY eddy-current/motion correction, b-vector rotation. Real-valued images are derived from complex images after nuisance background-phase removal. Magnitude and real series have separate corrected b-vectors. Source: primary paper and `data/subjects/cdmd/README`.

C2 ships a merged author-preprocessed image, rotated b-vectors and snapped b-values. The supplied/referenced pipeline implements optional MP-PCA denoising, Gibbs unringing, TOPUP/EDDY, gradient nonlinearity correction, composed warps and Jacobian intensity modulation. **Which optional and default steps were actually run is not recorded in the derivative.** No noise/sigma map, segmentation or per-voxel gradient-deviation map is shipped. P1, P2, P3 reports distinguish pipeline capabilities from confirmed applied steps. Do not say denoising or Rician bias correction was certainly applied to the author image.

Local extraction adds the following operations, independently of author processing:

| Population | Extraction and signal handling |
|---|---|
| CDMD cortical figure | Anatomical cortical_GM selection from author DWI-space aparc+aseg plus inclusion criteria, 60,786 voxels, **real** signal. Average directions in each shell at each voxel, divide by mean of all 50 b0, then take the median across included voxels per shell. No local magnitude noise-floor correction. |
| C2 cortical figure | Author-preprocessed **magnitude** data. Normalize each AP run block by that block's own b0 mean; do not use PA b0. Average squared direction signals, subtract twice local per-volume sigma squared, clip negative to zero, square-root, then voxel median. Brain selection: b0 > 0.3 * whole-image 98th percentile, fill holes, erode two voxels. Rule: d=-ln(S1500)/1.5 in [0.55,0.95], 0.04<S4750<0.115; cortex-like tail further 0.04<=S4750<0.085. Result 15,901 voxels. This is not anatomical cortex. |
| Deep-grey figure | CDMD and C2 both corrected-magnitude signal-selected striatum-like tails: same brain mask/rule, 0.085<=S4750<0.115. Counts CDMD 14,426 and C2 17,480. Not an anatomical putamen ROI. |

CDMD anatomical inclusion details: labels 1000..1035 and 2000..2035, author brain mask, b0>0, S1500>0, finite ADC=ln(b0/S1500)/1500, ADC<=1.5e-3 mm2/s. No lower ADC cutoff. Source `analysis/cdmd_cohort/scripts/common.py`, `Geom` and `REGIONS`; orientation is explicitly transformed to native and affine-checked in `cortical_decay_figures/make_figures.py:load_roi`.

C2 local sigma: short Delta b50 odd/even ordinal shell halves; uniform_filter(halfdiff^2,size=5), sigma=sqrt(local variance*n50)/2, with n50=32. This is a voxel-level per-volume correction scale, distinct from sigma_m below. Parent should avoid describing this as a supplied thermal-noise map.

Generating sources: `probes/cdmd_maps_prep.py`, `probes/c2_sub01_prep.py`, `probes/window_test.py:class_rule`, `probes/window_test_matched.py`, and `cortical_decay_figures/make_figures.py:load_roi`. Source maps are `work/cdmdreal_sub-002_maps.npz`, `work/c2pre_sub-01_maps.npz`. The anatomical C2 segmentation explored in P6 was judged unreliable and **is not the C2 selection used here**.

## Estimator, prior, normalisation and nuisances

Existing figures: `prior_free_figures/fig1_cortex.pdf` and `.png`; `fig2_deepgrey.pdf` and `.png`. Complete curves: `prior_free_curves.csv`; numeric summaries: `prior_free_summary.csv`. Generator: `prior_free_figures/make_prior_free_figures.py`. Nine-shell measured signal source: `cortical_decay_figures/shell_signals_and_residuals.csv`, `observed` column.

Likelihood: chi2=sum_shells((median signal - entry prediction)/0.010934)^2, L=exp[-(chi2-min chi2)/2]. This is an ROI-level median curve fit, not a product over individual voxels. Amplitude fixed to one; D0 fixed 3 um2/ms. Sigma_m=0.010934 is a common fit tolerance, **not fitted**, not divided by sqrt(voxel count), and not the local sigma used in the magnitude correction. No amplitude or D0 nuisance marginalisation in these figures. The libraries retain 74,613 cellular entries, 51 kio nodes, support 0.40<=realised vi<=0.99, no free-water atom. kio actually spans **0..130 s-1**; README says midpoint cells close at 125, which is stale prose. The code and output include 130.

| Curve | Definition and measure |
|---|---|
| Equal-weight marginal | Entry posterior proportional to L * kio node width; uniform prior in (kio, log10 rho, log10 V) on library support. This is not literally prior-free. kio is plotted per s-1, rho/V per decade. Curves have unit area in their displayed coordinate measure. |
| Physical-prior q marginal | Entry posterior proportional to L*q; saved as a check, not plotted as primary. q recomputed by LogGridDefinition for a prior uniform in physical (kio,rho,V), conditional on support. |
| Grey prior reference | q alone, marginalised and normalised; it is the physical-coordinate prior, not the prior used by the equal-weight coloured curves. |
| Profile likelihood | exp[-(best chi2 at parameter grid bin-global min)/2], optimises all other entry parameters. No prior multiplication; plotted height rescaled to that dataset's equal-weight density peak, so its integral/height cannot be compared to a probability density. |
| Posterior interval | Weighted realised-entry 2.5th and 97.5th percentiles; median likewise. |
| Profile range | Parameter bin centres with delta chi2<=3.84, summarized by min/max; grid limited, conditional on fixed assumptions. A min/max range can hide disconnected accepted nodes. |

rho and V use 127 nominal log bins. Equal-weight modes are the highest-mass bin centres (and density modes per decade), not the joint maximum-likelihood entry. q implementation provenance: `analysis/cdmd_cohort/finegrid/build_interp_library.py`, `madi/library.py:LogGridDefinition`. Library predictions interpolate log S in b with PCHIP (`probes/pas.py`). The rho/V refinement interpolates existing simulations; it does not run new Monte Carlo.

## Optional figures and population differences

`explainer_v3/madi_post_abstract_v3.html` embeds the following reusable sources:

| Purpose | Image/PDF source | Caveat |
|---|---|---|
| Matched signal decay | `cortical_decay_figures_v2/01_matched_decay_v2` | Anatomical real CDMD vs signal-selected corrected-magnitude C2 |
| Separate fits | `cortical_decay_figures_v2/02_separate_fits_v2` | Prediction intervals use physical q posterior, unlike equal-weight marginal plot |
| Transfer prediction | `cortical_decay_figures_v2/03_transfer_predictions_v2` | Parameters fitted to the other subject, evaluated at target timings, fixed amplitude; up to ~3 sigma_m residual |
| Across-protocol predictions | `cortical_decay_figures_v2/05_signal_vs_diffusion_time` | Four timing curves at each fitted cell entry; interpolation shown between shells |
| Volume profile | `cortical_decay_figures_v2/06_cell_volume_profile` | Nine-shell min chi2 per nominal V; same cortical populations |
| Size versus count rotation | `degeneracy_figures/FIG3B_rotated_posterior` | Uses **magnitude cortex-like tails for both**, not the anatomical real CDMD cortex of fig1_cortex |
| Nine-shell rotated comparison | `degeneracy_figures/FIG3D_rotated_CDMD_vs_C2_nine_shell` | Same both-magnitude tail populations; CDMD best chi2 2.1229 versus 1.2522 for anatomical real cortex |

The rotated coordinates x=ln(rho/V), y=ln(rho*V)=ln vi use rho in 1e6 cells/uL. They distinguish a size/count trade-off from packing. `degeneracy_figures/make_fig3_degeneracy.py` uses q for main posterior and **equal per-entry** weights for its no-q comparison, unlike the kio-width-weighted prior_free_figures curves. Do not mix those curves' measures silently. Parent must visually inspect any reused image and check displayed numeric claims before including it.

## Numeric cortical summaries

The following are archived equal-coordinate posterior modes, medians and 95% intervals, independently recomputed by `validate_sources.py`. rho is in 1e6 cells/uL, V in pL, kio in s-1. Width is q975-q025; rho/V log width is log10(q975/q025), where useful. Single-time rows each use **three** shells. These widths quantify conditional curve concentration under the chosen coordinate prior and sigma_m; they are not empirical subject variation.

| Dataset | Row | Parameter | Equal-coordinate mode | Median | 95% posterior interval | Width | Log width (decades) | Profile range |
|---|---|---|---:|---:|---|---:|---:|---|
| CDMD | short | kio | 35 | 45 | [2, 125] | 123 | - | [0, 130] |
| CDMD | short | rho | 0.644947 | 0.848663 | [0.37267, 5.17904] | 4.80637 | 1.143 | [0.316228, 9.46652] |
| CDMD | short | V | 1.0327 | 0.882665 | [0.133861, 2.0967] | 1.96284 | 1.195 | [0.0659544, 3.10361] |
| CDMD | long | kio | 70 | 70 | [3, 120] | 117 | - | [0, 130] |
| CDMD | long | rho | 2.0395 | 1.93052 | [0.131412, 9.4656] | 9.33419 | 1.858 | [0.1, 10] |
| CDMD | long | V | 0.343623 | 0.434864 | [0.0713167, 5.3885] | 5.31718 | 1.878 | [0.0563603, 9.32736] |
| CDMD | all9 | kio | 65 | 70 | [50, 110] | 60 | - | [50, 130] |
| CDMD | all9 | rho | 1.17877 | 1.17913 | [0.896238, 1.7308] | 0.834562 | 0.286 | [0.896151, 1.55052] |
| CDMD | all9 | V | 0.815772 | 0.753873 | [0.550409, 1.0322] | 0.481791 | 0.273 | [0.595701, 0.954639] |
| C2 | short | kio | 35 | 55 | [2, 125] | 123 | - | [0, 130] |
| C2 | short | rho | 1.3895 | 1.31571 | [0.610397, 3.16176] | 2.55136 | 0.714 | [0.517947, 3.93766] |
| C2 | short | V | 0.550672 | 0.550409 | [0.231802, 1.20851] | 0.976708 | 0.717 | [0.183232, 1.79028] |
| C2 | long | kio | 110 | 80 | [2, 125] | 123 | - | [0, 130] |
| C2 | long | rho | 0.372759 | 1.24593 | [0.215386, 8.96136] | 8.74597 | 1.619 | [0.163789, 10] |
| C2 | long | V | 1.52985 | 0.644175 | [0.0713167, 3.35934] | 3.28802 | 1.673 | [0.0563603, 5.38038] |
| C2 | all9 | kio | 110 | 105 | [75, 130] | 55 | - | [75, 130] |
| C2 | all9 | rho | 2.15443 | 2.1545 | [1.55087, 2.83453] | 1.28366 | 0.262 | [1.63789, 2.99358] |
| C2 | all9 | V | 0.402117 | 0.402101 | [0.293509, 0.550409] | 0.2569 | 0.273 | [0.271442, 0.550672] |

Joint best nine-shell entries are distinct from marginal modes: CDMD kio=85, rho=1.179315688, V=0.815287019, vi=0.961480771, chi2=1.252205179; C2 kio=110, rho=2.154496380, V=0.402100911, vi=0.866324957, chi2=1.043037915. Source: `cortical_decay_figures/fit_parameters.csv` M1 rows.
