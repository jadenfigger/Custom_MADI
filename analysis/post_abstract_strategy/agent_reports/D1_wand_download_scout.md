# WAND (CUBRIC/WAND on GIN) download scout: AxCaliber / variable-Delta diffusion

Scope: text, JSON, bval/bvec, listings and HTTP headers only. No image bodies were downloaded.
Verified 2026-11-12 with anonymous requests (no login).

## 1. Repository layout

- One single git repository, not submodules. Root listing (`https://gin.g-node.org/CUBRIC/WAND/src/master`) shows `sub-XXXXX/` folders directly, plus `derivatives/`, `phenotype/`, `README.md`, `LICENSE`, `dataset_description.json`, `participants.tsv`, `datacite.yml`, `.bidsignore`. No `.gitmodules` (`https://gin.g-node.org/CUBRIC/WAND/raw/master/.gitmodules` returns 404).
- Repo metadata (`https://gin.g-node.org/api/v1/repos/CUBRIC/WAND`): public, default branch `master`, reported size about 2.33 GB (this is the git-annex metadata plus pointers; the figure is not a full-dataset download size).
- Subject: `sub-00395`. Session 2 diffusion folder:
  `https://gin.g-node.org/CUBRIC/WAND/src/master/sub-00395/ses-02/dwi`
- The dwi folder contains (no sizes in the HTML listing; sizes below come from headers):
  - `sub-00395_ses-02_acq-AxCaliber1_dir-AP_part-mag_dwi.{nii.gz,bval,bvec,json}`
  - `sub-00395_ses-02_acq-AxCaliber2_dir-AP_part-mag_dwi.{nii.gz,bval,bvec,json}`
  - `sub-00395_ses-02_acq-AxCaliber3_dir-AP_part-mag_dwi.{nii.gz,bval,bvec,json}`
  - `sub-00395_ses-02_acq-AxCaliber4_dir-AP_part-mag_dwi.{nii.gz,bval,bvec,json}`
  - `sub-00395_ses-02_acq-AxCaliberRef_dir-PA_part-mag_dwi.{nii.gz,bval,bvec,json}` (single b=0 volume, reverse PE)
  - `sub-00395_ses-02_acq-CHARMED_dir-AP_part-mag_dwi.{nii.gz,bval,bvec,json}`
  - `sub-00395_ses-02_acq-CHARMED_dir-PA_part-mag_dwi.{nii.gz,bval,bvec,json}`
- Session 2 anat (`.../sub-00395/ses-02/anat`) includes `sub-00395_ses-02_T1w.nii.gz` (+ json), plus MP2RAGE/VFA/QMT files.
- Sizes (Content-Length, verified):
  - AxCaliber1 NIfTI: 42,476,444 B
  - AxCaliber2 NIfTI: 40,155,488 B
  - AxCaliber3 NIfTI: 39,019,341 B
  - AxCaliber4 NIfTI: 38,413,033 B
  - CHARMED AP NIfTI: 186,453,418 B
  - T1w NIfTI (ses-02): 223,113,100 B
  - AxCaliberRef NIfTI: no Content-Length returned (not verified)
  - Small text files (bval, bvec, json): a few KB each.

## 2. AxCaliber sidecars and bvals (sub-00395, ses-02)

Common to all AxCaliber series (JSON): Siemens Connectom 3T (ConnectomA, 300 mT/m), `MagneticFieldStrength` 3 T, `ManufacturersModelName` ConnectomA, `EchoTime` 0.08 s (80 ms), `RepetitionTime` 3.9 s, `SliceThickness` 2 mm, `SpacingBetweenSlices` 2 mm, `BaseResolution` 110, `AcquisitionMatrixPE` 110, `PhaseEncodingSteps` 83, `PartialFourier` 0.75, `ParallelReductionFactorInPlane` 2 (GRAPPA), `PhaseEncodingDirection` j- (Ref: j), `DiffusionScheme` Monopolar, `MRAcquisitionType` 2D, `ScanningSequence` EP, `ImageType` ORIGINAL/PRIMARY/DIFFUSION/NONE/ND/MOSAIC (magnitude-type reconstruction, consistent with `part-mag`). `ConversionSoftware` dcm2niix v1.0.20211006, `Dcm2bidsVersion` 2.1.6. No preprocessing note in the JSON. Coil: Head_32, `CoilCombinationMethod` Adaptive Combine.

NIfTI header (read from the first 2 KB of the gzip stream, header only): dims 110 x 110 x 66 spatial, 66 volumes, voxel 2.0 x 2.0 x 2.0 mm.

| Series | ProtocolName | t_bdel (ms) | bval values (count) | Volumes | Reported SAR, etc. |
|---|---|---|---|---|---|
| AxCaliber1 (AP) | AX_delta17p3_30xb2200_30xb4400 | 18 | 0 (x6), 2200 (x30), 4400 (x30) | 66 | SAR 0.164705 |
| AxCaliber2 (AP) | AX_delta30_30xb4000_30xb8000 | 30 | 0 (x6), 4000 (x30), 8000 (x30) | 66 | SAR 0.164705 |
| AxCaliber3 (AP) | AX_delta42_30xb5800_30xb11600 | 42 | 0 (x6), 5800 (x30), 11600 (x30) | 66 | SAR 0.164705 |
| AxCaliber4 (AP) | AX_delta55_30xb7750_30xb15500 | 55 | 0 (x6), 7750 (x30), 15500 (x30) | 66 | SAR 0.164705 |
| AxCaliberRef (PA) | AX_b0_ref_PA | absent | 0 (x1) | 1 | SAR 0.13335; PhaseEncodingDirection j |

- All bvec files have 3 rows x 66 columns (AxCaliber1-4); the Ref bvec has 3 x 1.
- Per series: 6 b=0, 30 directions at each of two b-values. The AxCaliber1 table shows the b0 count as 6 with 60 DW volumes in total.
- Non-zero b-value per series is not strictly "one shell"; each Delta has two b-values (each 30 directions).

### Delta discrepancy (paper 18 ms vs README "delta17p3")
- The README (https://gin.g-node.org/CUBRIC/WAND/raw/master/README.md, lines 49-51) states: "Big delta values for the AxCaliber scans are added to the .json file as `t_bdel`", and that `acq-AxCaliber1` refers to "AX_delta17p3_30xb2200_30xb4400".
- AxCaliber2/3/4 names match their `t_bdel` exactly (30, 42, 55). AxCaliber1's `t_bdel` is 18, which matches the paper's Delta = 18 ms. So the "17p3" in the name is most likely a nominal gradient/timing label (17.3 ms, presumably small delta, delta < Delta), and `t_bdel` = 18 ms is the big Delta used for analysis.
- Interpretation: use `t_bdel` as Delta (ms). The small-delta value 17.3 ms is inferred from the name only and is NOT confirmed by any JSON field. Verify with the original protocol or the paper before fitting.

## 3. Storage: git-annex vs direct

- `.nii.gz` files are served directly from the raw endpoint (not annex pointers). `curl -sIL` on
  `https://gin.g-node.org/CUBRIC/WAND/raw/master/sub-00395/ses-02/dwi/sub-00395_ses-02_acq-AxCaliber1_dir-AP_part-mag_dwi.nii.gz` returns HTTP 200, Content-Type application/x-gzip, Content-Length 42476444 (similarly for AxCaliber2-4, CHARMED, and T1w).
- JSON and bval are returned as text directly from the same URL pattern.
- README mentions git-annex install instructions for cloning (line 70), so the repo is annexed on the server side; the raw endpoint still returns the content anonymously. Confirmed for the files tested; not confirmed for every file.
- Unverified: AxCaliberRef NIfTI returned no Content-Length header (size and availability not confirmed).

## 4. Derivatives

- `derivatives/` contains `eddy_qc/`, `hd-bet/`, `mriqc/` (each with `preprocessed/` and some `analysis/`).
- Subject-level for sub-00395:
  - `derivatives/eddy_qc/preprocessed/sub-00395/`: `sub-00395_b0_AP.nii.gz`, `sub-00395_b0_PA.nii.gz`, `sub-00395_b0_brain.nii.gz`, `sub-00395_b0_brain_mask.nii.gz`, `sub-00395_b0_merged.nii.gz`, topup logs and coefficients, `sub-00395_eddy_corrected_data.nii.gz`, `sub-00395_eddy_corrected_data.eddy_rotated_bvecs`, eddy movement/outlier/QC files, `sub-00395_fieldmap.nii.gz`.
  - It is not confirmed which acquisition(s) the eddy run covers (likely CHARMED, which has AP and PA; AxCaliber not verified). The eddy-corrected output has not been checked against the AxCaliber series.
  - `derivatives/hd-bet/preprocessed/`: `sub-00395_ses-02_T1w_brain.nii.gz` and `sub-00395_ses-02_T1w_mask.nii.gz` (also ses-03). Header sizes were fetched, but the mapping of 2.2 MB / 9.0 MB to brain vs mask was not verified.
- No AxCaliber-specific derivatives were found (no per-AxCaliber eddy output seen; not exhaustively checked).

## 5. Licence and data-use

- `LICENSE` (https://gin.g-node.org/CUBRIC/WAND/raw/master/LICENSE): Creative Commons Attribution 4.0 International (CC BY 4.0). Note: `dataset_description.json` states "License": "CC-BY-SA", a discrepancy with the LICENSE file. Treat as unresolved; cite both and check with the authors.
- Anonymous access works; no registration check was observed for raw downloads. README gives a citation request ("Please cite this dataset: McNabb ...").

## 6. Recommended subjects and download commands

- Both sub-00395 and sub-01187 have the complete AxCaliber1-4 + AxCaliberRef set in ses-02 (checked via listing: 4 files per type for sub-01187: nii, json, bval, bvec for each acquisition).
- Minimum set per subject (AxCaliber1-4 + Ref): 4 NIfTIs (~160 MB) + 5 bval + 5 bvec + 5 json (a few KB each). Add T1w for registration (~223 MB), or the hd-bet brain/mask pair (~a few MB).

```
# subject sub-00395, ses-02 (anonymous, HTTPS)
R="https://gin.g-node.org/CUBRIC/WAND/raw/master/sub-00395/ses-02/dwi"
S="sub-00395_ses-02"
for a in AxCaliber1:AP AxCaliber2:AP AxCaliber3:AP AxCaliber4:AP AxCaliberRef:PA; do
  acq=${a%%:*}; dir=${a##*:}; f="${S}_acq-${acq}_dir-${dir}_part-mag_dwi"
  curl -L -o "${f}.nii.gz" "$R/${f}.nii.gz"
  curl -L -o "${f}.bval"   "$R/${f}.bval"
  curl -L -o "${f}.bvec"   "$R/${f}.bvec"
  curl -L -o "${f}.json"   "$R/${f}.json"
done
# optional anatomy for registration
curl -L -o sub-00395_ses-02_T1w.nii.gz "https://gin.g-node.org/CUBRIC/WAND/raw/master/sub-00395/ses-02/anat/sub-00395_ses-02_T1w.nii.gz"
curl -L -o sub-00395_ses-02_T1w_brain.nii.gz "https://gin.g-node.org/CUBRIC/WAND/raw/master/derivatives/hd-bet/preprocessed/sub-00395_ses-02_T1w_brain.nii.gz"
curl -L -o sub-00395_ses-02_T1w_mask.nii.gz  "https://gin.g-node.org/CUBRIC/WAND/raw/master/derivatives/hd-bet/preprocessed/sub-00395_ses-02_T1w_mask.nii.gz"
```

Same pattern for sub-01187 by replacing `sub-00395` with `sub-01187` (its ses-02 folder was listed with the full AxCaliber set; T1w/hd-bet ses-02 paths also exist).

Total: about 160 MB for the four AxCaliber NIfTIs plus AxCaliberRef (size unknown) and small text files; about 384 MB if T1w is included.

## Not verified
- AxCaliberRef NIfTI size and whether its download returns content.
- Exact voxel/slice mapping of hd-bet brain vs mask sizes.
- Whether eddy-corrected data covers the AxCaliber series.
- Actual small-delta (17.3 ms) value, beyond the name.
- License conflict (CC BY 4.0 in LICENSE vs CC-BY-SA in dataset_description.json).
- curl was not used to check the first full NIfTI download end-to-end; only headers were fetched (plus a 2 KB range for the header).
