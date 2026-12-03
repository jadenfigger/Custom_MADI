# Model parameters by voxel selection

All rows are separate fits to the nine matched shell medians with amplitude fixed at one. χ² is the sum of squared residuals after dividing by σₘ = 0.010934.

## Voxel selections in figures 2 and 3

CDMD uses the anatomical cortical ROI (60,786 voxels, phase-corrected real-valued data). Connectome 2.0 uses the preprocessed, signal-selected cortex-like subset (15,901 voxels, second-moment-corrected magnitude data).

| Dataset | Model | kᵢₒ (s⁻¹) | ρ (10⁶ cells/µL) | V (pL) | vᵢ | Stick fraction | tₑₓ (ms) | Dᵢ (µm²/ms) | Dₑ (µm²/ms) | χ² | Fit bound |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CDMD sub-002 | Cell library | 85 | 1.179 | 0.815 | 0.961 | — | — | — | — | 1.252 | — |
| CDMD sub-002 | Cell + stick | 85 | 1.179 | 0.815 | 0.961 | 0.000 | — | — | — | 1.252 | — |
| CDMD sub-002 | SMEX | — | — | — | — | 0.288 | 46.45 | 3.500 | 0.801 | 0.311 | Dᵢ at upper bound |
| Connectome 2.0 sub-01 | Cell library | 110 | 2.154 | 0.402 | 0.866 | — | — | — | — | 1.043 | — |
| Connectome 2.0 sub-01 | Cell + stick | 110 | 2.154 | 0.402 | 0.866 | 0.000 | — | — | — | 1.043 | — |
| Connectome 2.0 sub-01 | SMEX | — | — | — | — | 0.758 | 1.00 | 2.700 | 1.656 | 0.262 | tₑₓ at lower bound |

## Archived striatum-like subsets

Signal-selected subsets contain 14,426 CDMD and 17,480 Connectome 2.0 voxels. Both datasets use second-moment-corrected magnitude data.

| Dataset | Model | kᵢₒ (s⁻¹) | ρ (10⁶ cells/µL) | V (pL) | vᵢ | Stick fraction | tₑₓ (ms) | Dᵢ (µm²/ms) | Dₑ (µm²/ms) | χ² | Fit bound |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CDMD sub-002 | Cell library | 45 | 1.116 | 0.754 | 0.841 | — | — | — | — | 1.026 | — |
| CDMD sub-002 | Cell + stick | 80 | 1.179 | 0.815 | 0.961 | 0.100 | — | — | — | 0.838 | — |
| CDMD sub-002 | SMEX | — | — | — | — | 0.397 | 70.11 | 3.500 | 0.736 | 0.128 | Dᵢ at upper bound |
| Connectome 2.0 sub-01 | Cell library | 75 | 2.276 | 0.344 | 0.782 | — | — | — | — | 0.979 | — |
| Connectome 2.0 sub-01 | Cell + stick | 90 | 2.276 | 0.372 | 0.846 | 0.050 | — | — | — | 0.125 | — |
| Connectome 2.0 sub-01 | SMEX | — | — | — | — | 0.488 | 13.17 | 3.500 | 0.776 | 0.199 | Dᵢ at upper bound |

## Archived whole-brain classes

Signal-selected classes contain 36,743 CDMD and 33,381 Connectome 2.0 voxels. Both datasets use second-moment-corrected magnitude data.

| Dataset | Model | kᵢₒ (s⁻¹) | ρ (10⁶ cells/µL) | V (pL) | vᵢ | Stick fraction | tₑₓ (ms) | Dᵢ (µm²/ms) | Dₑ (µm²/ms) | χ² | Fit bound |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CDMD sub-002 | Cell library | 75 | 1.246 | 0.754 | 0.939 | — | — | — | — | 0.384 | — |
| CDMD sub-002 | Cell + stick | 75 | 1.246 | 0.754 | 0.939 | 0.000 | — | — | — | 0.384 | — |
| CDMD sub-002 | SMEX | — | — | — | — | 0.323 | 34.20 | 3.500 | 0.771 | 0.655 | Dᵢ at upper bound |
| Connectome 2.0 sub-01 | Cell library | 95 | 2.276 | 0.372 | 0.846 | — | — | — | — | 0.710 | — |
| Connectome 2.0 sub-01 | Cell + stick | 115 | 2.404 | 0.372 | 0.894 | 0.050 | — | — | — | 0.564 | — |
| Connectome 2.0 sub-01 | SMEX | — | — | — | — | 0.513 | 6.53 | 3.500 | 0.825 | 0.435 | Dᵢ at upper bound |

## Parameter definitions

kᵢₒ is the cell-library exchange-out rate, ρ is cell density, V is cell volume, and vᵢ is the derived intracellular volume fraction of the cell entry. The non-exchanging stick uses a fixed axial diffusivity of 2 µm²/ms. SMEX fits the neurite signal fraction, exchange time tₑₓ and intra- and extra-neurite diffusivities Dᵢ and Dₑ. A dash denotes a parameter outside the model or an unflagged fit bound.
