# ds008771 metadata audit · 2026-12-14

Authorised by the RDR ruling "PI rulings · 2026-12-14 · ds008771 metadata audit". No image intensities
were read, no signals extracted, no models fitted.

## Bottom line

- The local copy is version **1.0.5**, the latest public tag. Every local file matches the public listing in
  size. **12 small derivative files are missing** (segmentations and transforms for sub-01 and sub-02).
- Raw diffusion data are **complete for all 15 visits**: seven people × two sessions, plus sub-08 once.
- TE 66 ms is confirmed. δ = 5 ms is **not stored in the data**; it comes from the paper and the authors' code.
- **XAI-reduced, Corner and Mid-Range can each be built exactly from all 14 test–retest visits.** The paper's
  prose and figure disagree about Corner.
- A prediction locked now **cannot be blind to published results** for these subsets (see §6).

## 1. Version

| Check | Result |
|---|---|
| `dataset_description.json` DOI | `10.18112/openneuro.ds008771.v1.0.5` |
| `CHANGES`, latest entry | 1.0.5, 2026-10-19 (adds missing reverse phase-encoding b0 files) |
| Public tags | 1.0.0 to 1.0.5 |
| Public listing vs local | 927 vs 915 files; 0 local-only; 0 size differences; 12 missing locally |

The 12 missing files are all under `derivatives/preproc` (about 1.9 MB): four T1w-space segmentations
(sub-01 and sub-02, both sessions), three dwi-space segmentations (sub-01 both, sub-02 ses-01) and five
transforms. They are listed in `compare_public_listing_output.json`. Nothing was downloaded.

The README is out of date (651 files, ~18.1 GB). It predates at least the 1.0.5 additions.

## 2. Visit completeness

- sub-01 to sub-07 each have ses-01 and ses-02; sub-08 has ses-01 only (1.6 mm, not part of test–retest).
- Each of the 15 visits has 48 raw diffusion files: D12, D15, D20, D27, D45 and `revpeb0`, each with
  magnitude and phase, each with NIfTI, bval, bvec and JSON. None missing, none extra.
- Every NIfTI header's volume count equals its bval and bvec counts (and `.delta` count for derivatives).
- Preprocessed DWI, bval, bvec and `.delta` exist for all 15 visits.
- "Back-to-back" rests on the paper (§2.1, "one after the other"). Sidecars carry no acquisition time.
- b0 count differs: sub-01, 03, 04, 05 have 13 per visit (513 volumes); sub-02, 06, 07 have 11 (511),
  because their D15 and D20 series have one b0 instead of two. The paper states 13. All 500 DWIs are present.

## 3. Acquisition parameters (seven test–retest participants)

| Δ (ms) | b, s/mm² (directions) | DWIs | b0 |
|---|---|---|---|
| 12 | 1000 (20), 2500 (30) | 50 | 3 |
| 15 | 5000 (32) | 32 | 1 or 2 |
| 20 | 7350 (34) | 34 | 1 or 2 |
| 27 | 1000 (20), 2500 (30), 5000 (32), 7500 (34), 10000 (44) | 160 | 3 |
| 45 | 1000 (20), 2500 (30), 5000 (32), 7500 (34), 10000 (44), 12500 (64) | 224 | 3 |
| **Total** | 15 (b, Δ) points | **500** | 11 or 13 |

| Parameter | Value in sidecars and headers | Paper |
|---|---|---|
| TE | 66 ms, every diffusion series | 66 ms |
| TR | 3.2 s; **sub-05 ses-01 diffusion series 3.3 s**; sub-08 4.1 s | 3.3 s (4.1 s for sub-08) |
| δ | **absent** | 5 ms (authors' code: `small_delta = 5`) |
| Δ | not a sidecar field; in file names and derivative `.delta` | 12, 15, 20, 27, 45 ms |
| Voxel / matrix | 2 mm, **110 × 110 × 66** (sub-08: 1.6 mm, 138 × 138 × 82) | 2 mm, **96 × 96 × 72** |
| Other | Connectom.X, XA61, monopolar, multiband 2, in-plane 2, partial Fourier 6/8, PE `j` (`j-` for revpeb0) | consistent |

- **Raw b-values jitter** by up to 50 s/mm² around nominal (D20 spans 7300–7400). Cluster shells; do not
  match b exactly. In sub-06 ses-01 (D15–D45) magnitude tables are nominal and phase tables jittered.
- **Directions:** unit norm, no repeated axis within a shell. Across visits of the same matrix size the
  diffusion-weighted tables agree up to a rotation (largest pairwise dot-product difference 0.0022).

## 4. Subset definitions

Points are (b in s/mm², Δ in ms). Machine-readable copy: `subsets.json`. Per-visit counts:
`check_subsets_output.txt`.

| Subset | (b, Δ) points | DWIs | Source |
|---|---|---|---|
| Full | all 15 | 500 | Table 1 |
| **XAI-reduced** | (1000,12) (2500,12) (5000,15) (7350,20) (1000,27) (1000,45) (2500,45) (12500,45) | 250 | §2.2 text, Fig. 5E |
| **Corner** | (1000,12) (2500,12); all six b at Δ = 45 | 274 | Fig. 5C |
| **Mid-Range** | all five b at Δ = 27; (1000,45) (2500,45) (12500,45) | 274 | Fig. 5D, §2.6 |
| Weighted CRLB (not requested) | (1000,12) (2500,12) (5000,15) (7350,20) (2500,27) (1000,45) (2500,45) (12500,45) | 260 | Fig. 5B |

- **XAI-reduced has an independent check:** sub-08's 1000 DWIs are exactly these eight points at four times
  the direction count, as the paper describes.
- **Corner is ambiguous in the publication.** §2.6 says it takes "the lowest and highest b-values at the
  shortest and longest Δ". Fig. 5C shows all six b-values at Δ = 45. The figure's stated count (274) matches
  its dots. The preprint repeats the prose. The authors' XAI repository defines only the full protocol.
  **PI choice, 2026-12-14 (in session): use the figure's version** (Fig. 5C, 274 DWIs), as in `subsets.json`.
- **Mid-Range:** the Fig. 5D title says "Shortest Δ", but its points and §2.6 say Δ = 27. The preprint's
  "b = 1, 2, 12.5" at Δ = 45 names a shell that was not acquired; the figure shows 2500.
- sub-08 cannot form Corner or Mid-Range.

## 5. Other items in the public dataset

- `derivatives/preproc/sub-03/ses-02/dwi/tmpg69h6s3h` (22.9 MB) is a stray temporary file, also in public
  1.0.5. Not opened; exclude it from any pipeline.
- Noise-map NIfTIs exist only for sub-03 (both sessions), locally and publicly; their bval/bvec exist for all 15.

## 6. Exposure to published results

§5 asks for a locked prediction before outcomes are inspected. Uhl et al. report bias and repeatability for
all three subsets on this same cohort, and RDR §5 already quotes the Corner versus Full repeatability figures.
While locating the definitions, search output also displayed sentences about subset performance from the
paper's abstract, results and discussion, and from the preprint. No local derivative was opened for outcomes
and nothing was fitted, but a future prediction can be blind only to this project's own refit.

## Access log and limits

- Opened: dataset-level text files; `participants.tsv` (header and IDs); diffusion JSON, bval, bvec, `.delta`;
  the first 348 decompressed bytes of each diffusion NIfTI (header only, capped in zlib).
- Not opened: any voxel data, `.mat` transforms, the temporary file, anatomical images.
- Network (read only, nothing downloaded to disk): OpenNeuro's public S3 listing, the dataset's GitHub tags,
  and the authors' two public code repositories.
- Not verified: file integrity beyond size (testing gzip streams or hashes of images was out of scope);
  δ and TE against scanner DICOM.

## Reproduce

```powershell
python -I -B analysis/2026-12-14_ds008771_metadata_audit/audit_metadata.py data/subjects/connectome2_ds008771
```

```powershell
python -I -B analysis/2026-12-14_ds008771_metadata_audit/compare_public_listing.py data/subjects/connectome2_ds008771
```

```powershell
python -I -B analysis/2026-12-14_ds008771_metadata_audit/check_subsets.py
```
