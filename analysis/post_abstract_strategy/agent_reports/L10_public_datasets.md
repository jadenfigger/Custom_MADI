# L10: Publicly downloadable diffusion-MRI datasets for multi-diffusion-time testing

Scope: datasets with more than two diffusion times, varied pulse duration, OGSE, FEXI/DDE, multi-TE x multi-b, or long-Delta stimulated echo. Searches ran through WebSearch and WebFetch. Several publisher pages (Nature, Springer) redirect to a login, and OpenNeuro pages are JavaScript-only, so for those I used the README text mirrored on GitHub (OpenNeuroDatasets) or PMC full text. Where a number came from a PDF text layer, I say so.

Notation: delta = gradient pulse duration (small delta), Delta = separation (big Delta), diffusion time t = Delta - delta/3 for PGSE. Read "D" in the Connectome 2.0 README as Delta; the README does not say so explicitly.

---

## 1. Verification of the known datasets

### 1a. MGH CDMD (Tian et al., Sci Data 2022) [PMC full text, read]
- Paper: "Comprehensive diffusion MRI dataset for in vivo human brain microstructure mapping using 300 mT/m gradients", Sci Data 9:7 (2022), DOI 10.1038/s41597-021-01092-6. CC BY 4.0 (article).
- 26 healthy adults (22-72 y); 7 scanned twice on the same day.
- 3 T Connectom (Magnetom CONNECTOM), 300 mT/m, 200 mT/m/ms (de-rated to 62.5 mT/m/ms during encoding); 64-ch head coil.
- PGSE-SE-EPI, AP phase encode. delta = 8 ms; Delta = 19 and 49 ms; 8 gradient strengths per Delta (31 to 290 mT/m).
- b: 50 to 6000 s/mm2 at Delta 19; 200 to 17800 s/mm2 at Delta 49. 32 directions for b < 2400, 64 for b >= 2400. Same directions across Delta.
- TE 77 ms, TR 3800 ms, 2 mm isotropic, 108x108 matrix, 66-70 slices, GRAPPA 2, SMS 2, 855 volumes, 55 min.
- Data: figshare (metadata DOI 10.6084/m9.figshare.16910290; collection 10.6084/m9.figshare.c.5315474). Magnitude preprocessed data for all 26. Real-valued data for sub_001 to sub_014 (21 sessions). Rescans sub_001 to sub_007. The paper does not say raw complex data are released.
- Licence: CC0 on metadata files; the licence for the figshare data files is not stated. File sizes not checked.
- Status: VERIFIED against paper. The brief's numbers are correct, with one addition: real-valued data cover 14 subjects only.

### 1b. WAND (McNabb et al., Sci Data 12:220, 2025) [PDF text layer read via local copy; GIN README read]
- Paper DOI 10.1038/s41597-024-04154-7. CC BY 4.0. 170 healthy volunteers, aged 18-63 (median 25). Local data at CUBRIC, 3 T Connectom (300 mT/m) for ses-02. Access: GIN, gin.g-node.org/CUBRIC/WAND, CC BY 4.0 (README).
- The GIN README warns: "PLEASE BE AWARE THAT THE DATASET IS HUGE." It gives no size in GB.
- Every diffusion acquisition in ses-02, from the paper:

  **(i) Multi-shell MICRA-protocol DWI** (Koller et al. MICRA; "Data were acquired using protocols described by Koller et al."):
  - Single-shot SE-EPI, TR 3000 ms, TE 59 ms, 2 mm isotropic, FOV 220x220x132 mm, 2x in-plane undersampling.
  - delta = 7 ms, Delta = 24 ms (the paper: "Diffusion gradient duration (delta) and separation (Delta) were 7 ms and 24 ms").
  - AP: b = 200 (20 dirs), 500 (20 dirs), 1200 (30 dirs), 2400 / 4000 / 6000 (61 dirs each); b=0 at 2 leading + 11 interspersed volumes.
  - PA: b = 0 (2 leading), 1200 (30 dirs), b = 0 (1 trailing).
  - Scan time 18 min.

  **(ii) Variable-diffusion-time (AxCaliber-type) DWI** (paper's own description: "Diffusion-weighted imaging with variable diffusion time"):
  - EPI, TR 3900 ms, TE 80 ms, 2 mm isotropic, FOV 220x220x132 mm, 2x in-plane undersampling.
  - delta = 7 ms (stated "Diffusion gradient duration ... was 7 ms").
  - Four Delta values with 30 directions each at two b-values per Delta, AP phase encoding. In the PDF text layer the Delta symbols were dropped, so the values below are read from the surrounding text: "= 18 ms with 30 directions each at b = 2200 and 4400 s/mm2; = 30 ms ... b = 4000 and 8000; = 42 ms ... b = 5800 and 11600; = 55 ms ... b = 7750 and 15500". Two non-DW volumes lead, four more interspersed (18th then every 16th). One b=0 image in PA.
  - Effective PGSE diffusion times (inference, Delta - delta/3): 15.7, 27.7, 39.7, 52.7 ms.
  - Number of subjects with ses-02 variable-Delta data: NOT VERIFIED (170 volunteers in total; the paper gives 40 subjects for the extra TMS/metabolic sessions, not for ses-02).

  **Discrepancy to flag.** The GIN README names the first AxCaliber scan "AX_delta17p3_30xb2200_30xb4400" and the second "AX_delta30_30xb4000_30xb8000", and gives big-delta values only in the JSON (field t_bdel). The paper says 18 ms, not 17.3 ms. Check the JSON sidecar before using the Delta values. The GIN README also says "AxCaliberRef" is the P>A reference scan.

  **Other diffusion acquisitions:** The paper and README mention CHARMED (BIDS label acq-CHARMED, no parameters given). OGSE, FEXI, and multi-TE diffusion are not mentioned. The paper also describes a multi-TE relaxometry set (TRUST, TE 0/40/80/160), which is not diffusion.

  **Parameters not checked:** Repeat-session count for diffusion; full CHARMED parameters; whether complex data are released.

- Status: VERIFIED in part. The variable-Delta set (four Delta, two b each) is confirmed from the paper. The brief's "18/30/42/55" is confirmed. Its "only 2 b-values per Delta" is confirmed. The 17.3 ms label in GIN is a discrepancy.

### 1c. Connectome 2.0 (OpenNeuro ds007739) [GitHub mirror README read]
- Title: "OpenNeuro dataset - Connectome 2.0 Diffusion MRI Training Datasets (in vivo)". Two defaced subjects (sub-02, sub-03). Siemens MAGNETOM Connectom.X, MGH/HST, 72-ch head coil.
- README: pulse width 6 ms; "Diffusion times (D): 13 ms and 30 ms" (the big Delta is not stated).
- D = 13 ms: b = 50, 350, 800, 1500, 2400, 3450, 4750, 6000 s/mm2 (8 shells).
- D = 30 ms: b = 200, 950, 2300, 4250, 6750, 9850, 13500, 17800 s/mm2 (8 shells).
- Directions: 32 for b < 2300 (or 2400, the README gives both), 64 above.
- TE 53 ms, 2 mm isotropic, GRAPPA 2, SMS 2. Raw DWIs, b0, metadata, T1w, and preprocessed DWIs.
- Licence: not stated on the README mirror (OpenNeuro page did not render). Unverified.
- Sample subject ds006181 (sub-01, "Connectome 2.0 Diffusion MRI (in vivo)") has the same protocol per its README; licence and subject count not verified.
- Status: parameters VERIFIED from README; the brief's "13/30 ms, 2 subjects" is correct if D = Delta; the Delta interpretation is inferred.

### 1d. OpenNeuro ds004441 (rat STZ longitudinal DKI) [GitHub mirror README read]
- Rat, streptozotocin vs sham, 12 + 12 animals (24 folders counted), 4 time points (2, 6, 13, 21 weeks). In vivo (inferred from longitudinal design).
- "Diffusion MRI data include 3 b-values up to b=2000 s/mm^2 and are suitable for DKI analysis."
- No delta, Delta, or TE in the README. One diffusion time.
- Licence: not stated on the mirror.
- Status: VERIFIED as single-time, rodent, low-b. Not useful for multi-time, except as a rat cohort.

---

## 2. Additional datasets found

### 2a. NYU time-dependent ex vivo rat TBI (Abdollahzadeh et al. lineage; paper PMC12592534) [PMC full text read; Etsin page JS-only]
- Ex vivo, Sprague-Dawley rats: 5 adult males (3 mild lateral fluid-percussion TBI, 2 sham). Fixed at 28 days.
- Bruker Avance-III HD 11.7 T, MIC-5 probe, 3 T/m gradients, 37 C, Galden-immersed.
- 3D segmented PGSE, TR 1000 ms, TE 51.26 ms, delta = 2.5 ms.
- Five Delta: 7, 15, 20, 30, 40 ms (the paper gives Delta = 7, 15, 20, 30, 40 ms).
- b = 1000, 2000, 3000 s/mm2, 28 directions each; 140 DW + 10 b0 volumes.
- Resolution 90x90 µm in-plane, 333 µm slice, 100x100x12 matrix, 9x9x4 mm FOV, 3 segments.
- Data: Etsin/Fairdata "Axonal morphology and time-dependent diffusion MRI data", https://etsin.fairdata.fi/dataset/0e2bc207-0a5a-42f4-b563-1359be9ddf11. NYU data catalog marks access "Free to All" (catalog 10763). The Etsin page did not render (JS). Licence and size NOT verified.
- Fit to criteria: >= 5 Delta incl. 7 ms (diffusion time roughly 6.2 ms at delta 2.5 ms); only 3 b-values per Delta; rodent; ex vivo; complex data not stated.

### 2b. Research.fi ex vivo rat TBI and sham (DOI 10.23729/0f41bbec-78cc-43f0-b95a-9e9657cbd2c1) [landing page read]
- Five adult male SD rats (3 TBI, 2 sham), 9.4 T vertical magnet, CC BY 4.0, year 2024. Creators Coronado-Leija, Sierra, Salo; NYU publisher; UEF affiliate.
- 3D segmented SE-EPI, 4 segments, TE/TR 35/1000 ms, 0.150 mm isotropic, 128x96x96 matrix.
- 3 shells of 43 directions each at b = 2, 3, 4 ms/µm2. Pulse length 6 ms, inter-pulse 11.5 ms; diffusion time not stated.
- Raw and processed volumes, b-values and vectors, masks, noise maps, ROIs.
- Status: same animal count as 2a but a different field (9.4 T vs 11.7 T) and protocol. Whether it is the same animals is UNVERIFIED. Appears single-time, but the page does not give Delta. Not strictly multi-time.

### 2c. Longitudinal C57Bl/6 mouse, OGSE and micro-anisotropy dMRI (Rahman et al., Sci Data 2023) [PMC full text read]
- Paper DOI 10.1038/s41597-023-01942-5; data DOI 10.20383/103.0594 (FRDR), CC BY 4.0 with non-commercial clauses on one script and the atlas.
- 12 mice (6 M, 6 F), 6 time points (3-8 months), 72 in vivo sessions. Ex vivo: 4 mice (after week 20).
- Bruker 9.4 T, 1 T/m gradient set, ParaVision 6.0.1. SE-EPI.
- In vivo OGSE: TE/TR 39.2/10000 ms; 175x200 µm in-plane, 500 µm slice; 5 averages; b = 0 (10) and b = 800 (10 per frequency).
- PGSE reference: delta 11 ms, diffusion time 13.8 ms.
- OGSE frequencies: 50 (frequency-tuned bipolar), 100, 145, 190 Hz.
- Ex vivo OGSE: TE/TR 36.4/15000 ms; 130x150 µm; b = 0 (10) and b = 1600 (10 per frequency); OGSE 50, 80, 115, 150 Hz (FTB at 50 Hz). Perfused with 4% PFA, skull on or off.
- Inference: OGSE effective times ~ 1/(2f) (about 10, 5, 3.4, 2.6 ms in vivo). The authors give no Delta or diffusion time for each OGSE, so these are approximate and not from the paper.
- Access: FRDR page says "Files for this dataset are currently being backed up so it cannot be approved at this time." Access via Globus or zip; NOT downloadable at the time of the page snapshot. Re-check.
- Fit: 5 diffusion times (1 PGSE + 4 OGSE) but only one b per frequency; rodent; in vivo and ex vivo; longitudinal (not test-retest). The OGSE sequence binaries are on OSF (10.17605/OSF.IO/5EUSW), on request.

### 2d. Relaxation-diffusion neurosurgical dataset (Wu, Liu, Huang, Zhou, Zhang; Sci Data 2024; DOI 10.1038/s41597-024-03013-9) [search snippet and abstract only; Nature page not accessible]
- 18 neurosurgical patients and 2 controls, 3 T Philips, 7 TEs, 4 b-values 400-3200 s/mm2, TR 4000 ms.
- Raw and preprocessed data, open access. Repository and licence NOT verified.
- Not multi-diffusion-time (single delta/Delta not stated). Relevant only as a multi-TE x multi-b in vivo human set.

### 2e. Connectome 2.0 NEXI (arXiv 2509.09513) [search snippet]
- Human GM NEXI on Connectome 2.0. Data "currently available only from the corresponding author on request, with a plan to deposit them in OpenNeuro on publication", with CC BY 4.0 stated. Not public at the time of search. Not verified further.
- Code: github.com/Mic-map/graymatter_swissknife (paper); a copy is at github.com/QuentinUhl/graymatter_swissknife (Apache 2.0 per search snippet). Ownership discrepancy noted.

### 2f. MICRA (Koller et al., NeuroImage 2021; PMC7779421) [search snippet]
- 6 healthy adults, 5 repeated sessions over 2 weeks, Connectom 3 T, CHARMED + QMT + McDESPOT. Raw data and derived maps.
- Public release location NOT verified. Diffusion parameters NOT verified beyond the WAND reuse (delta 7, Delta 24 ms, b up to 6000).

### 2g. Digital Brain Bank (Tendler et al., eLife 2022; DOI in eLife 73153)
- 21 whole-brain ex vivo dMRI datasets; access at open.win.ox.ac.uk/DigitalBrainBank; CC BY 4.0 (article). Per-dataset diffusion times NOT verified; likely single-time. Not evaluated further.

### 2h. Diff5T (Sci Data, Aug 2025)
- Human 5 T dMRI with raw k-space; varies b and directions, not diffusion time. Not a candidate.

---

## 3. What I searched but found nothing usable
- Generic OGSE open-data search: returned only the Rahman mouse dataset.
- Generic 2025 Sci Data descriptors with >= 3 diffusion times: none found.
- SANDI mouse/rat data (Palombo, Ianus, Shemesh): no public deposit found in snippets; not verified.
- Jespersen/Olesen rat data, Duke CIVM, Champalimaud, SUDMEX, MUSHAC, Penthera, Allen/BigBrain, HCP "MGH-USC" multi-Delta release: NOT searched (search tool rate-limited after 4 queries in one batch). Treat as open leads.
- FEXI and double-diffusion encoding public data: not found in this session.

---

## 4. Ranking for our purposes

Criteria: >= 3 diffusion times with one < ~15 ms; >= 3 b per time up to b >= 4000 in vivo; GM coverage; rodent; scan-rescan.

1. **WAND (CUBRIC, GIN, CC BY 4.0)**. Four Delta (18/30/42/55 ms, paper), delta 7 ms, 2 b per Delta up to b 15500 (strongest high-b). Human, 170 subjects, GM coverage yes. Shortest effective time ~15.7 ms (borderline). Only 2 b per Delta, so per-time fits are limited, but the tall b range is useful. Has MICRA repeated-acquisition subset. Caveats: the 17.3 vs 18 ms discrepancy; ses-02 subject count and file size not verified; the diffusion data may be on the same subjects as CHARMED.
2. **NYU time-dependent ex vivo rat TBI (Fairdata/Etsin, PMC12592534)**. Five Delta (7-40 ms) with delta 2.5 ms, which gives the short-time coverage the criteria need. Rodent, 11.7 T. Only 3 b-values (1000-3000) and 5 animals, with ex vivo fixation effects. Licence and file access not verified.
3. **Rahman mouse OGSE/PGSE longitudinal (FRDR, CC BY 4.0)**. Five diffusion times (PGSE 13.8 ms + four OGSE), rodent, in vivo and ex vivo, 12 mice. Single b per frequency (800 in vivo, 1600 ex vivo) rules out per-time multi-b fits. Currently not downloadable ("being backed up"). Non-commercial clauses on some code.
4. **Connectome 2.0 ds007739 (OpenNeuro)**. Two diffusion times (13, 30 ms), 8 b-values each up to 17800, 2 mm, TE 53, human in vivo. Strong b coverage, but only 2 subjects, and the licence is not verified.
5. **Relaxation-diffusion neurosurgical set (Wu et al., Sci Data 2024)**. In vivo human, 4 b x 7 TE, open, 20 subjects; does not test multi-Delta, so it is a secondary option. An alternative in this slot is the 9.4 T rat TBI set (2b), which is rodent but ambiguous on Delta and possibly the same animals as 2a.

Not ranked above but worth a look: MICRA (if public), NEXI Connectome 2.0 (not yet released), CDMD (already in use).

---

## 5. Could not verify
- Figshare file sizes, file licence, and raw complex availability for CDMD.
- WAND: ses-02 subject count; full CHARMED parameters; the 17.3 ms vs 18 ms Delta; the JSON t_bdel values; GIN size; repeat-session availability for the variable-Delta set.
- ds007739 licence and sub-count; ds006181 sub-count and licence; ds004441 licence.
- Etsin/Fairdata NYU rat dataset: licence, file size, number of files, and complex data (landing page is JS-only).
- Rahman FRDR mouse: access (blocked by backup status at snapshot), file sizes, complex data.
- Wu et al. 2024 repository and licence (Nature page redirects to login).
- Digital Brain Bank per-dataset diffusion times.
- Any dataset with FEXI, DDE, or stimulated-echo long Delta: none found.
- All search and fetch results come from one session; re-check URLs before relying on them.
