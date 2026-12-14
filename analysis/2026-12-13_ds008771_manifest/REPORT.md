# ds008771 metadata manifest · 2026-12-13

**Scope (RDR §5, "Independent human target").** This report covers download and metadata checks only: version, visit completeness, shell and direction tables, and the published subsets. **No fits were run. No signal values were loaded** (only NIfTI headers were read, via `nib.load` without `get_fdata`). **No exchange or NEXI outcomes, figures or result tables were inspected.** The cohort stays untouched for the locked transfer prediction.

Data location: `data/subjects/connectome2_ds008771/` (38 GB on disk; not tracked in git).

## 1. Version and download
- OpenNeuro **ds008771 v1.0.5**, snapshot dated 2026-10-19. The 1.0.5 entry in CHANGES reads "Add missing reverse phase-encoding (revpe) b0 files". Releases 1.0.0 to 1.0.4, dated 2026-09-03 to 2026-10-03, changed only README, ORCID and acknowledgement text.
- The snapshot lists 927 files, about 40.5 GB. Each file was checked against its snapshot hash: SHA256 from the git-annex key for annexed files, and the git blob SHA1 for the others.
- **915 files verified. 12 failed**, all with S3 403 AccessDenied (the OpenNeuro CRN endpoint also returned 403). All 12 are **derivatives** from sub-01 and sub-02:
  - `desc-dktaparcaseg_dseg` in T1w and dwi space for sub-01 ses-01/02, sub-02 ses-01, and T1w space only for sub-02 ses-02.
  - `from-T1w_to-dwi` / `from-dwi_to-T1w` `xfm.mat` for sub-01 ses-01/02 and sub-02 ses-01.
  - **Every raw file and every `desc-preproc_dwi` file is present and verified.** The missing files are parcellations and transforms, which can be regenerated.
- Provenance is in `provenance/`: `download_ds008771.py` and `download_manifest.tsv` (path, bytes, status for each file).

## 2. Visit completeness (`visit_completeness.csv`)
- sub-01 to sub-07: **2 sessions each**, at 2.0 mm isotropic.
- sub-08: **1 session**, at 1.594×1.594×1.6 mm (high-resolution XAI protocol; see §3).
- All 15 visits contain everything for each session: T1w; acq-D12, D15, D20, D27 and D45 dwi as `part-mag` and `part-phase`; and revpeb0 as mag and phase. For every file, bval, bvec and NIfTI volume counts agree.
- Derivatives (`derivatives/preproc`):
  - `desc-preproc_dwi` and `.delta` exist for all 15 visits.
  - Preprocessed volumes: 513 (13 b0) for sub-01, 03, 04 and 05; **511 (11 b0)** for sub-02, 06 and 07; 1015 (15 b0) for sub-08. All visits keep the full DWI shell count.
  - **Noisemap only for sub-03** (both sessions).
  - dwi-space dseg is missing for sub-01 (both sessions) and sub-02 ses-01, because of the 403 failures above.
- Stray file: `derivatives/preproc/sub-03/ses-02/dwi/tmpg69h6s3h`, 22.9 MB, part of the release. Left untouched.

## 3. Shell and direction tables (`shell_table.csv`)
- **sub-01 to sub-07, all 14 visits:** the raw (Δ, b) shell counts match **paper Table 1 exactly** (Uhl et al., arXiv 2509.09513v3 §2.2).

  | Δ (ms) | b (s/mm²) : directions |
  |---|---|
  | 12 | 1000:20, 2500:30 |
  | 15 | 5000:32 |
  | 20 | 7350:34 |
  | 27 | 1000:20, 2500:30, 5000:32, 7500:34, 10000:44 |
  | 45 | 1000:20, 2500:30, 5000:32, 7500:34, 10000:44, 12500:64 |

  That gives 500 DWIs plus 13 b0. Raw b0 per Δ: 3/2/2/3/3 in most visits. Some visits have 1 b0 in D15/D20, which matches the 511-volume derivatives.
  - Within each shell, every direction is unique (antipodal, 1° tolerance).
  - The bvec norm deviation is 0.
  - The scanner jitters b by up to ±50 s/mm² (for example D15 runs 4950–5050).
- **sub-08** uses the XAI-reduced set of features with **4× the directions** (80/120/128/136/80/80/120/256): 1000 DWIs plus 15 b0. It has no D27 at b≥2500 and no D45 at b5000–10000. It therefore cannot form Corner, Mid-Range or wCRLB. Treat it as a separate high-resolution visit, not a 15th replicate.
- **Sequence parameters, from the sidecars:**
  - TE 66 ms for every visit.
  - Monopolar diffusion scheme.
  - PE j, with revpe j-.
  - TotalReadoutTime 0.0202 s (0.0260 s for sub-08).
  - TR is **3.2 s** in the JSON for all 2 mm visits except **sub-05 ses-01, which is 3.3 s**; the paper says 3300 ms. sub-08 is 4.1 s.
- **δ is not in any sidecar.** δ = 5 ms comes from the paper only, and Δ comes from the acq label (also the `.delta` file in derivatives). Confirm δ against the authors' code before building a library.
- **Raw data has no gradient-nonlinearity correction** (`NonlinearGradientCorrection: False`). The paper applies it in preprocessing, and the raw-data b and g are nominal.
- Minor: in sub-06 ses-01 the phase-file bvals differ from the magnitude bvals by up to 50 s/mm² (D15, D20, D27, D45). This is jitter rounding, and the volume counts and ordering match.

## 4. Published Uhl subsets (`subset_availability.csv`)
The subsets come from **paper Figure 5** (protocol-design panels, filled markers). Each panel's DWI total matches the Table 1 sums.

| Subset | (Δ, b) features | DWIs |
|---|---|---|
| **XAI-reduced** | (12,1000) (12,2500) (15,5000) (20,7350) (27,1000) (45,1000) (45,2500) (45,12500) | 250 (~14 min) |
| wCRLB | as XAI, with (27,2500) in place of (27,1000) | 260 |
| **Corner** | (12,1000) (12,2500) + all six Δ45 shells | 274 (~15 min) |
| **Mid-Range** ("shortest Δ for dense multi-shell") | Δ27 at 1000/2500/5000/7500/10000 + Δ45 at 1000/2500/12500 | 274 |

- In **all 14 two-session visits**, every subset is fully present, with DWI counts equal to the stated totals.
- The XAI list matches the §2.2 text. §3.2 mentions "b=11", which conflicts with it; we follow Figure 5 and §2.2.
- **Library constraint:** b12500 lies above the universal library grid (0–12000), and `prepare_protocol_library.py` does not extrapolate. **XAI-reduced, Corner and Mid-Range all include (45,12500).** A prediction for the exact published subsets therefore needs a library extended to b≥12500. If it cannot be extended, the subsets used must be declared in advance as "minus b12500". Decide this before the RDR §5 prediction is locked.

## 5. Open items before any outcome work
1. Lock the RDR §5 prediction (Corner / Mid-Range / XAI-reduced) **before** fitting, including how b12500 is handled.
2. Confirm δ = 5 ms from the authors' code (graymatter_swissknife / XAI-dMRI-protocol-optimization).
3. Decide the input stream: raw `part-mag`+`part-phase` (our own real-valued reconstruction) or the released `desc-preproc_dwi` (whose real-part / magnitude status still needs confirming). Also decide whether noise σ comes from our own estimate, since only sub-03 has a noisemap.
4. Regenerate parcellations for sub-01 and sub-02 if regional analyses are planned. Or retry the download later in case OpenNeuro fixes the S3 permissions.
