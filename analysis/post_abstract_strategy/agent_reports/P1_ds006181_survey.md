# P1: Survey of OpenNeuro ds006181 (Connectome 2.0, sub-01)

Scope: metadata survey only. No .nii or .nii.gz file was downloaded. Sizes below are from the S3 listing. MiB = 1,048,576 bytes.

Scratch folder: `C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\data\subjects\connectome2_ds006181\_survey\`
- `listing.tsv` (27 keys, IsTruncated = false), `page1.xml` (raw S3 response)
- Downloaded text files: `README.md`, `dataset_description.json`, `CHANGES`, `.datalad/config`, `.gitattributes`, the 3 derivative per-volume sidecars, the derivative `.bval`/`.bvec`, and the 10 raw `.bval`/`.bvec` files.
- `pipeline/`: pipeline README, `diff_preproc_c2.py`, helper scripts, and the gradient-unwarp script.

## Dataset contents (all 27 keys)

ds006181 has **no `.json` and no `.tsv` files at all**. There is no `participants.tsv`, no per-run JSON sidecar, no brain mask, no sigma/noise map, no field map, no gradient-nonlinearity file and no segmentation.

| key | size (bytes) | MiB |
|---|---|---|
| derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed_dwi.nii.gz | 605,569,347 | 577.52 |
| derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed_dwi.bvec | 35,720 | 0.03 |
| derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed_dwi.bval | 4,127 | <0.01 |
| derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed.diffusionTime | 2,687 | <0.01 |
| derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed.phaseEncoding | 1,801 | <0.01 |
| derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed.pulseWidth | 1,791 | <0.01 |
| sub-01/anat/sub-01_T1w.nii.gz | 2,280,650 | 2.17 |
| sub-01/dwi/sub-01_acq-D13d6highb64dirs_dir-AP_dwi.nii.gz | 75,588,653 | 72.09 |
| sub-01/dwi/sub-01_acq-D13d6lowb32dirs_dir-AP_dwi.nii.gz | 48,498,725 | 46.25 |
| sub-01/dwi/sub-01_acq-D30d6b0_dir-PA_dwi.nii.gz | 3,502,296 | 3.34 |
| sub-01/dwi/sub-01_acq-D30d6highb64dirs_dir-AP_dwi.nii.gz | 84,377,985 | 80.47 |
| sub-01/dwi/sub-01_acq-D30d6lowb32dirs_dir-AP_dwi.nii.gz | 36,199,367 | 34.52 |
| (raw .bval/.bvec, 5 runs x 2) | 1,320 + 7,455 + 556 + 3,760 + 20 + 60 + 1,778 + 9,312 + 454 + 2,836 | <0.03 total |
| README.md / dataset_description.json / CHANGES / .datalad/config / .gitattributes | 1,279 / 830 / 60 / 63 / 427 | <0.01 |

## a. Licence

- `dataset_description.json`: `"License": "CC0"`. This is the only licence statement. README.md has no licence text, and there is no LICENSE file in the listing.
- `DatasetDOI`: `"doi:10.18112/openneuro.ds006181.v1.0.0"`.
- The pipeline repository is Apache 2.0 according to its README (`## License ... licensed under the Apache License 2.0`). That covers the code, not the data.

## b. Is sub-01 a different person from ds007739 sub-02 / sub-03?

**Not determinable from the metadata.**
- Neither dataset has age, sex, or acquisition dates. ds007739 JSONs have no `AcquisitionDateTime`, `PatientAge` or `PatientSex`. ds006181 has no JSON at all for sub-01.
- ds007739 `sub-02/dwi/sub-02_run-01_dwi.json` and `sub-03/dwi/sub-03_run-01_dwi.json` differ in scanner settings: `RepetitionTime` 3.8 vs 3.7; `TxRefAmp` 150.5 vs 137.1; `ShimSetting` `[-3,10,17,-308,59,-290,52,-33]` vs `[-3,9,10,-234,-4,-93,57,-51]`. So sub-02 and sub-03 are at least two distinct scans.
- The `.bval` and `.bvec` files are **byte-identical** across all three subjects for matching runs (sub-01 vs sub-02 for all 5 runs, sub-02 vs sub-03 for run-01 and run-04). They encode the shared nominal gradient table, so they carry no subject identity.
- ds007739 README: "Our first sample in vivo dataset (sub-01) includes raw and pre-processed files for reference". This describes ds006181 as a separate "first sample" but does not say whether the subjects are the same person.

## c. Raw diffusion runs (sub-01)

No JSON exists for sub-01, so TR, TE and PE direction are taken from the README and filenames. Diffusion time (`D`) and pulse width (`d`) are encoded in the `acq-` entity (`D13d6` = D 13 ms, d 6 ms) and in the derivative sidecars.

| file key (sub-01_acq-...) | MiB | nvols | diffusion time D (Δ-type) | pulse width (δ) | TE | b-values (exact raw values, counts) |
|---|---|---|---|---|---|---|
| D13d6highb64dirs_dir-AP | 72.09 | 276 | 13 ms | 6 ms | 53 ms | b0: 20; 2400: 64; 3400: 1, 3450: 59, 3500: 4; 4700: 5, 4750: 51, 4800: 8; 5950: 8, 6000: 43, 6050: 13 |
| D13d6lowb32dirs_dir-AP | 46.25 | 150 | 13 ms | 6 ms | 53 ms | b0: 22; 50: 32; 350: 32; 800: 32; 1500: 32 |
| D30d6b0_dir-PA | 3.34 | 10 | 30 ms | 6 ms | 53 ms | b0: 10 (reverse PE) |
| D30d6highb64dirs_dir-AP | 80.47 | 345 | 30 ms | 6 ms | 53 ms | b0: 25; 4250: 64; 6750: 64; 9800: 3, 9850: 55, 9900: 6; 13450: 6, 13500: 49, 13550: 9; 17750: 8, 17800: 41, 17850: 15 |
| D30d6lowb32dirs_dir-AP | 34.52 | 115 | 30 ms | 6 ms | 53 ms | b0: 19; 200: 32; 950: 32; 2300: 32 |

- Totals: 896 volumes = 96 b0 + 800 DWI (256 + 128 + 320 + 96). Directions: 64 per high shell, 32 per low shell.
- Raw b-values are jittered around nominal (e.g. 3400/3450/3500). After rounding to the nearest 50, each shell has exactly 64 or 32 volumes.
- Sources: the README gives TE 53 ms, voxel 2 mm isotropic, GRAPPA 2, SMS 2, pulse width 6 ms, and the two diffusion times. The README calls the 13/30 ms value "diffusion time (D)". I did not confirm whether this equals the conventional Δ.
- Phase encoding: AP is the filename `dir-AP`, and the derivative `phaseEncoding` file assigns +1 to AP and -1 to PA. The raw PA reverse-PE b0 run exists (10 volumes, `D30d6b0_dir-PA`).
- Not stated or not verifiable from the metadata: TR, voxel dimensions in a header, bandwidth, and the PE direction in JSON terms. Only the README values are available.

## d. Preprocessed (derivatives) files

- One merged 4D file: `sub-01_preprocessed_dwi.nii.gz`, 896 volumes, 577.52 MiB. Not split per diffusion time.
- Per-volume sidecars, all 896 entries: `diffusionTime` = 30 for the first 470 volumes, then 13 for 426; `phaseEncoding` = -1 for the first 10 (the PA b0s), +1 for 886; `pulseWidth` = 6 for all 896.
- The bval and bvec in the derivative folder go with this merged file.
- **Bvals are modified, not nominal-raw.** The derivative bvals contain exactly 0 (96), 50/200/350/800/950/1500/2300 (32 each), 2401 (64), and 3450/4250/4750/6000/6750/9850/13500/17800 (64 each). There is no 2400 and no jitter. Raw shell counts match the derivative shell counts exactly. The pipeline's `modify_bvals` (`helpers/concat_dwis.py`) snaps each bval to the nearest key from `[0,50,350,800,1500,2400,3450,4750,6000,200,950,2300,4250,6750,9850,13500,17800]` and then sets 2400 to 2401 (verified in code, matches data).
- **Bvecs are rotated, not identical to raw.** I paired each derivative DWI vector with the nearest raw vector in the same shell (800 DWI volumes): mean angle 0.33 deg, maximum 1.04 deg; 284 volumes are within cos > 0.999999 (about 0.08 deg) of their raw vector; no sign flips; within-shell order preserved. Per-shell sums of squared pairwise dot products agree between raw and derivative, consistent with a small per-volume rotation. This matches eddy's `*rotated_bvecs` output, which the pipeline copies to `.bvec`. Unit norm is preserved.
- Not shipped in the derivative folder: masks (none), T1w (only the raw anat), segmentations, grad_dev or gradient-coefficient files, noise/sigma map, field maps, eddy displacement fields. The pipeline's write-output step would copy `_sigma.nii.gz` if it had been generated, and that file is absent.
- Whether the shipped images are magnitude or complex, and whether they are rescaled: **not stated** in the dataset README.

## e. Corrections applied

Sources: ds006181 README (only says "Preprocessed DWIs" with a link), the pipeline README and `diff_preproc_c2.py`, and the helper scripts. The GitHub link in the ds006181 README points to `github.com/connectome20/diffusion_preproc_C2` (repository `Connectome20/diffusion_preproc_C2`, which resolves with HTTP 200 and no license). The repo named in the task, `Connectome20/Diffusion-PreProcessing-Pipeline-for-Distribution`, has a `README.md` (7,351 bytes), `diff_preproc_c2.py` (86,491 bytes), `LICENSE`, `NOTICE`, `helpers/` and `gradnonlinunwarp/`.

The pipeline's step list is the code path; I cannot confirm from the shipped files which steps ran for sub-01.

- **MP-PCA denoising**: Pipeline step 4, optional. GUI default is `no_denoise`. The README states "Not recommended for Connectome 2.0 data". Whether it was applied to ds006181: **unknown**. The code has a magnitude option (`rician_correct_mppca.sh`, dwidenoise-based, 3 iterations) and a real option (`dwidenoise`). The GUI step checkbox defaults to off.
- **Gibbs unringing**: Yes in code, `mrdegibbs`, default flow `concat_denoise_degibbs`. Whether applied to the shipped file: **unknown** from the data, though the default code path runs it.
- **Rician bias correction**: Only in the magnitude-denoise option (`rician_correct_mppca.sh`). Whether applied: **unknown**.
- **topup/eddy**: Yes in code. topup uses AP and PA b0 volumes. eddy: `--data_is_shelled --flm=cubic --interp=spline --niter=8 --dfields`, with the `.bval_mod` file, producing `*rotated_bvecs`. Whether applied to the shipped file: consistent with the rotated bvecs and snapped bvals, but not directly verified.
- **Gradient nonlinearity**: Yes in code (`gncunwarp.sh`, Connectome 2.0 coefficient file, spline interpolation), applied to the eddy output. Then `interpolation_eddy_gnc_helper.py` builds one warp per volume (eddy displacement + GNC field), applies it with spline interpolation, and **multiplies each volume by the Jacobian determinant** (clipped at 10). Bvecs and bvals are **not** corrected per voxel. Note that `coeff.grad` (109 bytes) is in the repo despite the README saying the coefficient file cannot be shared.
- **Motion correction / registration between runs**: Motion and eddy correction are performed by eddy (`*rotated_bvecs`). Inter-run registration is not a separate step in the code (runs are concatenated with `mrcat`). **Not stated** in the README beyond this.
- **Magnitude vs complex, rescaling/normalisation**: **Not stated.**

## f. Total sizes

| category | bytes | MiB |
|---|---|---|
| (i) preprocessed diffusion (nii + sidecars) | 605,615,473 | 577.56 (nii alone 577.52) |
| (ii) raw sub-01 diffusion (nii + bval/bvec) | 248,194,577 | 236.70 (nii alone 236.67) |
| (iii) anatomical (T1w) | 2,280,650 | 2.17 |
| (iv) whole dataset (27 keys) | 856,093,359 | 816.4 (0.856 GB) |

## g. Minimal download list

No masks, JSON or TSV exist, so the list reduces to:
1. `derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed_dwi.nii.gz`, 605,569,347 bytes
2. `derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed_dwi.bval`, 4,127
3. `derivatives/preprocessed_dwi/sub-01/sub-01_preprocessed_dwi.bvec`, 35,720
4. `.../sub-01_preprocessed.diffusionTime`, 2,687; `.phaseEncoding`, 1,801; `.pulseWidth`, 1,791
5. Raw sub-01 DWI (all 5 runs, including the PA b0):
   - `sub-01/dwi/sub-01_acq-D13d6highb64dirs_dir-AP_dwi.nii.gz`, 75,588,653 (+ .bval 1,320, .bvec 7,455)
   - `sub-01/dwi/sub-01_acq-D13d6lowb32dirs_dir-AP_dwi.nii.gz`, 48,498,725 (+ .bval 556, .bvec 3,760)
   - `sub-01/dwi/sub-01_acq-D30d6b0_dir-PA_dwi.nii.gz`, 3,502,296 (+ .bval 20, .bvec 60)
   - `sub-01/dwi/sub-01_acq-D30d6highb64dirs_dir-AP_dwi.nii.gz`, 84,377,985 (+ .bval 1,778, .bvec 9,312)
   - `sub-01/dwi/sub-01_acq-D30d6lowb32dirs_dir-AP_dwi.nii.gz`, 36,199,367 (+ .bval 454, .bvec 2,836)
6. `sub-01/anat/sub-01_T1w.nii.gz`, 2,280,650

Total of the list: about 816 MiB, which is the whole dataset. Disk on C: has about 39 GB free.

## Comparison with ds007739 (on-disk copy)

| subject / run | D (diffusion time) | nvols (b0 + DWI) | b-values (nominal shells, 32 or 64 dirs) | MiB |
|---|---|---|---|---|
| sub-02 run-01 | 30 ms | 345 (25 + 320) | 4250, 6750, 9850, 13500, 17800 (64 each) | 219.0 |
| sub-02 run-03 | 30 ms | 115 (19 + 96) | 200, 950, 2300 (32 each) | 89.4 |
| sub-02 run-04 | 13 ms | 276 (20 + 256) | 2400, 3450, 4750, 6000 (64 each) | 187.3 |
| sub-02 run-05 | 13 ms | 150 (22 + 128) | 50, 350, 800, 1500 (32 each) | 120.5 |
| sub-03 run-01 | 30 ms | 345 | same as sub-02 run-01 | 204.9 |
| sub-03 run-03 | 30 ms | 115 | same as sub-02 run-03 | 82.6 |
| sub-03 run-04 | 13 ms | 276 | same as sub-02 run-04 | 174.0 |
| sub-03 run-05 | 13 ms | 150 | same as sub-02 run-05 | 111.1 |

- Pulse width: 6 ms (README, both datasets). TE: 0.053 s in the JSON for both sub-02 and sub-03 (`EchoTime`), matching the ds006181 README (53 ms). Slice thickness 2 mm (`SliceThickness`), MB factor 2, GRAPPA 2, `PhaseEncodingDirection` "j-". Bvals and bvecs are byte-identical to ds006181 for matching runs.
- Differences:
  - ds007739 on disk has no reverse-PE b0 run (`run-02` absent) and no sub-03 anat folder. The sub-02 `anat/` folder is present but empty.
  - TR 3.8 s (sub-02) vs 3.7 s (sub-03); ds006181 TR is not available.
  - ds007739 README wording: "32 for b < 2400; 64 for b >= 2400". ds006181 README wording: "32 for b < 2300; 64 for b > 2300". The data are the same.

## Not determined / could not verify
- Whether sub-01 is one of the ds007739 subjects, or a different person.
- Raw TR, voxel header values, bandwidth, PE direction in JSON form, and the mapping of AP/PA to BIDS `j-`/`j` beyond what the derivative sidecar implies.
- Which pipeline steps were actually applied to the shipped preprocessed file (denoise, Gibbs, Rician, GNC intensity scaling), and whether it is magnitude or complex and rescaled. These are inferred from the code only; no image header was read.
- The exact per-volume mapping of the derivative file back to the raw runs. Shell counts and within-shell bvec order match, but I did not verify the full volume order.
- Whether the ds007739 on-disk copy is complete compared with its online version (I did not list its S3 bucket).
