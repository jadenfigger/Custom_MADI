# Magnitude-matched axial MADI maps

CDMD sub-002 ses-01 now uses the magnitude acquisition, with the same second-moment correction as C2. The original real-signal maps and every original source file are preserved.

The existing normalized magnitude moment cache is reused; no 4D source re-extraction was needed. The preparation code explicitly maps `mag` to `sub-002_ses-01_dwi.nii.gz`. Its 850-volume header, affine, 16 shell pairs, direction counts and 50 b0 volumes agree with magnitude metadata. The cohort status verifies the published source archive MD5. The legacy moment cache has no embedded source hash, so this verifies preparation-path and metadata consistency rather than claiming an independent bitwise regeneration of its moments.

Both datasets use `sigma_map = sqrt(uniform_filter(halfdiff_b50**2, size=5) * n_dirs_b50) / 2` in normalized per-volume signal units. The filter is applied in 3D with SciPy's default reflect boundary mode. The fitting signal is `sqrt(max(msq - 2*sigma_map**2, 0))`, where msq is the mean of squared normalized magnitude directions; this is not the square of the directional mean. The same b=50 short-time estimate is used for all nine shells.

Normalization still differs by acquisition organization: CDMD divides by its own run's mean of 50 magnitude b0 volumes; C2 divides by each of four AP blocks' own b0 mean and excludes PA b0. No shared numerical S0 is imposed. The correction and likelihood sigma are dimensionless after b0 normalization; the local per-volume noise estimate is distinct from fixed shell-mean likelihood sigma_m=0.010934.

CDMD slice 75 keeps exactly the original real-derived 3,703-voxel mask to isolate the signal treatment. C2 slice 43 keeps all original cache arrays exactly (3,543 voxels), including corrected signals, mask, maps, sigma map and affine. The original cache signature is checked against the current original inputs. C2 is not refitted.

Fit: 74,613 eligible non-free-water entries with realized 0.40<=vis<=0.99, protocol-matched rho/V 2x libraries, fixed amplitude one, D0=3 um^2/ms, nine original shells, stored physical quadrature weights normalized over eligible entries. The maps are posterior means of nominal kios, Vs and rhos labels. Units are s^-1, pL and million cells/uL respectively. These are descriptive model-conditional maps for different people, not an isolated diffusion-time effect.

Display duplicates the original two subject rows and three parameter columns using the edema render_panel/style_dark_figure helpers: black background, grayscale, common physical FOV derived from unchanged masks, native spacing, LAS-affine checks, R-left/L-right/A-top/P-bottom, nearest interpolation. Shared limits: k_io 0-130 s^-1; V 0-2 pL; rho 0-3 million cells/uL. Full unclipped values remain cached.

## Slice medians in the identical masks

| Dataset | Parameter | Original | Magnitude matched | Change | Unit |
|---|---|---:|---:|---:|---|
| CDMD | nominal_kios | 34.53142 | 33.965289 | -0.56613102 | s^-1 |
| CDMD | nominal_Vs | 0.64411257 | 0.6090486 | -0.035063969 | pL |
| CDMD | nominal_rhos | 1.1630814 | 1.2214925 | +0.058411079 | million cells/uL |
| C2 | nominal_kios | 48.451189 | 48.451189 | +0 | s^-1 |
| C2 | nominal_Vs | 0.30840332 | 0.30840332 | +0 | pL |
| C2 | nominal_rhos | 2.3062565 | 2.3062565 | +0 | million cells/uL |

## Checks and reproduction

Explicit squared-residual likelihoods at five evenly spaced fitted CDMD voxels reproduce pas.loglik to max absolute log-likelihood error 1.09139e-11; nominal posterior-mean absolute errors: [6.394884621840902e-13, 5.662137425588298e-15, 1.199040866595169e-14]. Maximum posterior mass error: 6.66134e-16. The plotted masked arrays equal the cached transposed arrays exactly. C2 array equality and cache reload checks are exact, including NaNs.

Run `python analysis/post_abstract_strategy/lab_meeting_2026-11-20/review/make_magnitude_maps.py`. Use `--refit` to recompute CDMD. Cache signatures include all source hashes and processing choices, including this script. The new cache stores corrected full-slice signals and fitted signals, original mask, parameter maps, local sigma map, normalized moments, shells and provenance JSON. A repeat run validates and reloads it.

## SHA-256 inputs

| Path relative to repository | SHA-256 |
|---|---|
| `analysis\post_abstract_strategy\lab_meeting_2026-11-20\map_cache.npz` | `ec4eba073a37adffa8336b6ea8615c783f4cb8533e538d1aa82704cef8b49e87` |
| `analysis\post_abstract_strategy\lab_meeting_2026-11-20\make_maps.py` | `ada1e3e32af5cd8fb56f5185cdaa27c4ed864ef0d91191eab85a9a590c4cd9b7` |
| `analysis\post_abstract_strategy\lab_meeting_2026-11-20\review\make_magnitude_maps.py` | `69f4bc702f7fb95dc583a630546630e8d0aac4301d2fce6c4e843c4b16e041d6` |
| `analysis\post_abstract_strategy\work\cdmdmag_sub-002_maps.npz` | `6a1c754423c531f2b13af1c5e437fa7ac69bbe8241ac31f1394ab256971d1bc4` |
| `analysis\post_abstract_strategy\work\c2pre_sub-01_maps.npz` | `460a57b1bdf18759ba57a44528102e1d3bf2360f1740eef97274e3718487377b` |
| `analysis\post_abstract_strategy\work\lib_d8_D19-49_allb_rhoV2x.npz` | `c40585c570265047a927afa02459f11d8085bddb08e61d21d7137135b79e0d19` |
| `analysis\post_abstract_strategy\work\lib_d6_D13-30_allb_rhoV2x.npz` | `09ea807e932b630e78fa79766b160fe0ddf5de892055ec99312d5abad4f9eb47` |
| `analysis\post_abstract_strategy\probes\cdmd_maps_prep.py` | `bc689950cfc92bd4f48fb8a35cd989b13df9ae55b3f1536070dc2597cede4509` |
| `analysis\post_abstract_strategy\probes\c2_sub01_prep.py` | `aec9c4964c85a63894fce2aa69392df02766bcc44cb0c83521c0c4d19a8daf31` |
| `analysis\post_abstract_strategy\probes\pas.py` | `e6a8542e581342c91129ed7ea4cf99027dd9d9b0d96dc8a8779282d045faa0c2` |
| `scripts\edema_figures\windowing.py` | `0ba693819ec5f42ab04c5497e8929cc024f9d5c331786bbcf9d134e2f094a116` |
| `analysis\cdmd_cohort\data_prep\status\sub-002_ses-01.json` | `7f25700c5918a77add71bef04fc164ae853b7cc13b5c6da196bff8c207b706ef` |
| `data\subjects\cdmd\sub-002\ses-01\dwi\sub-002_ses-01_dwi.nii.gz` | `aabe4d75c7f0adb04c527188a875c28b0cf98d3f2c9544eebf0259aeba4f6aad` |
| `data\subjects\cdmd\sub-002\ses-01\dwi\sub-002_ses-01_dwi.bval` | `026c9ad01755c80900e56aa17ce5737cd783fd9c86cd1609623aab22d781b52b` |
| `data\subjects\cdmd\sub-002\ses-01\dwi\sub-002_ses-01_dwi.bvec` | `aff1d180abe6edb4bb3e3ade03bc0e171bbd91e273d247a907acd896c536b088` |
| `data\subjects\cdmd\sub-002\ses-01\dwi\sub-002_ses-01_dwi.delta` | `2dc973db6da8dbd1869d32d359174211d29ab49006f4beb91ed6627eccc08670` |
| `data\subjects\cdmd\sub-002\ses-01\dwi\sub-002_ses-01_dwi.json` | `769461fcf74cfcd4a9079283db099172aa43d25cab27724b5f69c903acceb2bf` |
