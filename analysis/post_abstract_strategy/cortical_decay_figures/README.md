# Cortical diffusion decay at matched b-values

| Figure | Contents |
|---|---|
| `01_matched_decay.png` | Median normalised signal at the five short-Δ and four long-Δ shells shared by the protocols. |
| `02_separate_fits.png` | Best cell-library entry and finite-pulse SMEX curve for each subject, with residuals and pointwise 95% credible intervals for the cell-library signal. |
| `03_transfer_predictions.png` | Cell-library and SMEX predictions in both directions. Each source fit is evaluated at the target subject’s diffusion timings with all fit parameters held fixed. |
| `04_model_comparison.png` | Separate, joint and transfer errors for three models. The right panel reproduces the archived whole-brain signal-class comparison for the same subject pair. |

## Data and fitting

- **CDMD sub-002, ses-01.** Phase-corrected real-valued data at Δ = 19/49 ms, δ = 8 ms and TE = 77 ms. The cortical ROI uses 60,786 voxels from the dataset’s diffusion-space aparc+aseg, with the cohort brain-mask, positive-b0 and ADC inclusion rules. The local second-moment correction of the magnitude series yielded a zero cortical median at Δ = 49 ms and b = 9850 s/mm². The real-valued shell median there was 0.0283.
- **Connectome 2.0 sub-01, ds006181.** Dataset-author-preprocessed magnitude data at Δ = 13/30 ms, δ = 6 ms and TE = 53 ms. The second-moment-corrected cortex-like subset contains 15,901 voxels. It uses the archived signal rule and the lower S/S₀ tail at b = 4750 s/mm². The T1-based mask failed cortical segmentation QC. The signal selection can affect the decay comparison, particularly at shells used to define it.
- **Shared fit settings.** Each fit uses nine shell medians, amplitude fixed at one, and the project’s common residual scale σₘ = 0.010934. Cell-library lines use the refined ρ/V libraries with log-signal PCHIP interpolation along b. The Bayesian intervals are equal-tail quantiles of the model signal per shell using the library quadrature weights and Gaussian likelihood. They are conditional on the fixed amplitude, library, prior and residual scale. The intervals quantify uncertainty in the fitted signal. Across-voxel and across-subject variation are outside that calculation.
- **Model comparison.** M1 selects a permeable-cell library entry with kᵢₒ, ρ and V. M2 adds a non-exchanging stick with fixed axial diffusivity and a fitted signal fraction. M3 (SMEX) uses exchanging neurite sticks and an isotropic extra-neurite compartment. The four parameters are the stick fraction, two diffusivities and an exchange time. The forward model evolves the two exchanging signals through the finite gradient pulses and averages over stick orientations. Separate fits use one parameter set per subject. Joint fits share one set across both subjects. Transfer errors use only the nine shells of the target. Scores are sums of squared residuals in σₘ units.

The original whole-brain comparison used signal-selected classes and second-moment-corrected magnitude data on both sides. In the cortical comparison SMEX reduced transfer χ² from 23.50 to 20.60 from CDMD to Connectome and from 26.59 to 24.34 in reverse. The original whole-brain values were 39.24 to 4.60 and 17.71 to 5.38. Both voxel selection and CDMD signal treatment differ between the analyses, so their individual effects are undetermined here. Subject, scanner, pulse width and echo time also differ between datasets. The Connectome SMEX fit reached the 1 ms exchange-time bound and the CDMD SMEX fit reached the 3.5 µm²/ms intra-neurite diffusivity bound.

## Reproduce

From the repository root run `python -B analysis/post_abstract_strategy/cortical_decay_figures/make_figures.py`. The script uses the existing maps and refined libraries in `../work`, the CDMD cohort ROI definitions, the matched-model probe and the existing SMEX forward model. It also exports the plotted shell values and residuals, all three models’ fit parameters and both sets of comparison scores as CSVs.
