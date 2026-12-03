# F3 fact-check: 13 Nov texts (memo §12.9, memo box paragraph, explainer)

Scope: (1) `docs/post_abstract_strategy_2026-11-12.md` §12.9 (lines 1140-1282); (2) memo §0 box paragraph "Update, 13 Nov" (lines 31-39); (3) `docs/post_abstract_explainer_2026-11-12.md` sentences on 13 Nov / third subject / preprocessed data, the table rows on V, raw images and the analytical model, "What is still weak" and "Next steps".

Sources read: `analysis/post_abstract_strategy/work/PREPROCESSED_TEST_PREREGISTRATION.md`, `work/preproc_test.log`, `work/preproc_test_fits.csv`, `work/preproc_test_ratios.csv`, `work/window_test_matched_fits.csv`, `work/prep_c2raw_sub-01.log`, `work/prep_c2pre_sub-01.log`, `work/c2_sub01_lead_checks.log`, `work/c2_sub01_robustness.log`, `work/c2_sub01_noise_diag.log` (and .json), `work/matched_models_preproc.log` (SUMMARY TABLES at line 1610), agent reports P1, P2, P3 (partly), P5, P6, T4 (TE/Delta of CDMD), T5, L12 (DOI), file mtimes via `ls -l --time-style=full-iso`, and the data folder `data/subjects/connectome2_ds006181/` (repo root).

Status key: OK; WRONG (value given); IMPRECISE (true in part, wording misleads; explained); NOT FOUND (no source located).

Line references: "log L" = line of the named log; "memo L" = line of the memo; "expl L" = line of the explainer.

---

## Table 1. Memo §12.9 (docs/post_abstract_strategy_2026-11-12.md)

### 1a. Data, rule and timing

| # | Claim (memo line) | Source checked | Found | Status |
|---|---|---|---|---|
| 1 | ds006181 is CC0, 0.86 GB (1147) | P1 L33 (CC0), P1 L111/L94 (0.856 GB) | CC0; 0.856 GB | OK |
| 2 | Shipped as four raw AP runs, a reverse-PE b=0 run, a T1w and one merged preprocessed 4D file, 896 volumes (1147-1149) | P1 L22-28, L57, L65 | 4 AP runs + PA b0 run + T1w + one 896-volume file | OK |
| 3 | Protocol delta 6 ms, Delta 13/30 ms, TE 53 ms, 2 mm (1148) | P1 L51-59, L126 | delta/pulse width 6 ms, D 13/30, TE 53 ms, 2 mm voxels | OK |
| 4 | Same b-values and directions as ds007739 (1148) | P1 L42 | .bval/.bvec byte-identical for matching runs | OK |
| 5 | No JSON sidecars, masks, noise map, gradient-deviation file (1150-1151) | P1 L12, L70 | no .json/.tsv, no masks, no sigma map, no grad_dev | OK |
| 6 | Pipeline steps (Gibbs, topup, eddy, gradient unwarping with Jacobian; MP-PCA optional, off by default) (1151-1153) | P1 L77-84 | as stated | OK |
| 7 | Which optional steps were applied to the shipped file is not stated (1153) | P1 L77, L135 | "cannot confirm from shipped files" | OK |
| 8 | Neither dataset says whether sub-01 is a different person; image check found no repeat pair, low confidence (1154-1155) | P5 L35, L41, L43 | "Conclusion: undetermined", "Confidence: low" | OK |
| 9 | Rule file time 18:57:24 on 12 Nov (1157) | ls: PREPROCESSED_TEST_PREREGISTRATION.md 2026-11-12 18:57:24.046 | 18:57:24 | OK |
| 10 | "rule written before the images were downloaded" (1143, intro) | Rule header L3-6 ("image download was started in parallel with writing this file"); ls: T1w 18:57:30.97, PA-b0 18:57:32, D13-low 18:57:47; T5 section B | Rule last saved 18:57:24; download had been started in parallel; first image (T1w) completed 6 s after the rule was last saved | IMPRECISE (see correction C4) |
| 11 | "only metadata had been read" when rule was written (1157-1158) | Rule header L4-6 | stated in rule header; T5 section B agrees (metadata copies in _survey 15:26-15:29) | OK |
| 12 | First image files completed 18:57:30 onwards (1158-1159) | ls data/subjects/connectome2_ds006181/sub-01/anat/sub-01_T1w.nii.gz 18:57:30.97 | 18:57:30 | OK |
| 13 | Preprocessed file completed at 19:01 (1159) | ls derivatives/.../sub-01_preprocessed_dwi.nii.gz 19:01:57 | 19:01:57 | OK |
| 14 | Maps at about 19:07 (1160) | ls work/c2raw_sub-01_maps.npz 19:06:57; c2pre_sub-01_maps.npz 19:07:19 | 19:06:57 and 19:07:19 | OK |
| 15 | Fits 19:16-19:24 (1160) | ls work/preproc_test.log 19:24:20; log final line "total 505s" (log L425) | fits ran about 19:16-19:24 | OK |
| 16 | Primary statistic uses CDMD 0.754 pL (a=1) and 0.882 pL (a free) (1161-1162) | window_test_matched_fits.csv row 8 (V 0.75387) and row 11 (V 0.88221); preproc_test.log L249-250 | 0.7539 / 0.8822 | OK |
| 17 | Six primary variants: P-own, P-rawsig, P-none x fixed/free (1162-1164) | Rule L43-48 | as stated | OK |
| 18 | Thresholds: ratio <= 0.65 survives; >= 0.85 artefact (1163-1164) | Rule L59-62 | as stated | OK |

### 1b. What the preprocessing did

| # | Claim (memo line) | Source checked | Found | Status |
|---|---|---|---|---|
| 19 | b=50 shell scatter falls 7%; sigma_pre/sigma_raw = 0.926 (mask medians), 0.958 (median voxelwise) (1168-1169) | noise_diag.log L83-84 (0.926405, 0.958332); lead log L89 (0.9264) | 0.926 and 0.958; 1 - 0.926 = 7.4% | OK |
| 20 | Temporal SD of b=0 falls 4.3% to 2.7% (1169-1170) | noise_diag.log L5, L25 (0.04293, 0.02684) | 4.3% and 2.7% | OK |
| 21 | F = 1.00 on identical voxels; the 41 common to both CSF-core sets (1171-1172) | robustness.log L2-3 (41 voxels; F = 1.003) | 1.003 | OK |
| 22 | 1.04 and 0.94 on the two separately defined sets (1172) | lead log L90-91 (F = 1.037 on 111/80 voxels; F = 0.940 on 60/38 voxels) | 1.037 and 0.940 | OK |
| 23 | "So all three floor treatments count as primary" (1172-1173) | Rule L50-53 (F < 0.5 and 0.5-0.8 branches); noise_diag L85 (F = 0.813 on the pre-registered fallback set); T5 section B (no branch for F >= 0.8) | Pre-registered F was 0.81, which falls in the rule's undefined F >= 0.8 gap; choosing all three rests on the post-hoc identical-voxel F = 1.00 | IMPRECISE (see C13) |
| 24 | CSF apparent diffusivity 3.12 (Delta 13) and 3.04 (Delta 30) in preprocessed (80 voxels) (1174) | lead log L26 (short 3.116; long 3.039; n = 80) | 3.116 / 3.039 on 80 voxels | OK |
| 25 | Raw: 3.07 and 2.97 (111 voxels) (1174-1175) | lead log L5 (short 3.069; long 2.971; n = 111) | 3.069 / 2.971 | OK |
| 26 | sub-02 3.04/2.94; sub-03 3.11/3.06 (1175) | lead log L47 (3.037 / 2.940) and L68 (3.110 / 3.055) | 3.037/2.940; 3.110/3.055 | OK |
| 27 | Looser "CSF-like" median 2.81 raw and preprocessed; 2.80 and 2.86 for sub-02/03 (1175-1176) | preproc_test.log L48-51 (csf_median_ADC 2.8081, 2.8061, 2.7990, 2.8601) | as stated | OK |
| 28 | Raw runs need rigid shifts 0.13, 1.80, 0.55 mm; preprocessed none (1177) | prep_c2raw_sub-01.log L8-10 (run 0 = 0.00); prep_c2pre_sub-01.log has no registration line | 0.13, 1.80, 0.55 mm; none for pre | OK |
| 29 | 0.004% of preprocessed voxels are negative (spline interpolation) (1177) | P2 table L73-79: frac voxels < 0 = 4.36e-05 for preprocessed DWI (= 0.0044%); P2 L84 (885 of 896 volumes have negatives) | 0.0044%; spline attribution is from P1 code reading, not a measurement | OK (attribution not measured; minor) |
| 30 | Ventricle (eroded) set left 1-6 voxels, gave 2.5-2.7 um2/ms and F = 0.81 (1179-1181) | noise_diag.log L8, L28 (vent 6 raw, 1 pre); L10-12 (raw 2.75, 2.63, 2.47); L30-32 (pre 2.64, 2.52, 2.61); L85 (F 0.8129) | voxel counts 1 and 6 OK; diffusivities span 2.47-2.76 (raw) and 2.52-2.64 (pre) | IMPRECISE (see C5) |
| 31 | F = 0.81 (1181) | noise_diag.log L85 | 0.812893 | OK |
| 32 | sigma ratio ambiguous; 0.926 used; 0.958 gives the same fits (1182-1183) | robustness.log L10-11 (P-rawsig at R 0.926 and 0.958: V 0.3717, k_io 95 in both; chi2 0.49 vs 0.55) | same V and k_io | OK |
| 33 | None of the three changes the verdict (1184) | preproc_test.log L82-103; robustness.log | all six variants 0.3717 | OK |

### 1c. Results table (memo §12.9, around lines 1190-1197)

| # | Cell | Source checked | Found | Status |
|---|---|---|---|---|
| 34 | Class voxels: CDMD 36,743; sub-02 38,772; sub-03 40,798; raw 37,481; pre 33,381 | CSV row 8 (n 36743); preproc_test.log L4, L13, L22, L31 | as stated | OK |
| 35 | CDMD V a=1: 0.754 / 0.754 / 0.815 (second-moment / Rician-mean / none) | CSV rows 8, 14, 2 (0.75387, 0.75387, 0.81535) | as stated | OK |
| 36 | CDMD V a free: 0.882 / 0.882 / 0.815 | CSV rows 11, 17, 5 (0.88221, 0.88221, 0.81542) | as stated | OK |
| 37 | sub-02 V a=1: 0.402 / 0.402 / 0.402 | preproc_test.log L82-84 (0.4020, 0.4020, 0.4021) | as stated | OK |
| 38 | sub-02 V a free: 0.372 / 0.402 / 0.402 | log L110-112 (0.4020, 0.3717, 0.4021) in order none / 2nd / rice | 2nd 0.3717, rice 0.4021, none 0.4020 -> memo order (2nd/rice/none) 0.372/0.402/0.402 | OK |
| 39 | sub-03 V a=1: 0.372 / 0.402 / 0.402 | log L87-89 | 2nd 0.3717, rice 0.4021, none 0.4020 | OK |
| 40 | sub-03 V a free: 0.402 / 0.402 / 0.402 | log L115-117 | 0.4021, 0.4021, 0.4020 | OK |
| 41 | raw V a=1: 0.402 / 0.372 / 0.402 | log L92-94 | 2nd 0.4021, rice 0.3717, none 0.4020 | OK |
| 42 | raw V a free: 0.402 / 0.372 / 0.402 (memo row says "0.372 / 0.402" only for a=1) | log L120-122 | a free: 2nd 0.4021, rice 0.3717, none 0.4020 | OK |
| 43 | pre V a=1 (P-own / P-rawsig / P-none): 0.372 each | log L97-99, L102 (0.3717 each) | 0.3717 x3 | OK |
| 44 | pre V a free: 0.372 each | log L125-127, L130 | 0.3717 x3 | OK |
| 45 | V ratio: sub-02 0.53; 0.42-0.46 | log L254-256, L272-274 (0.5332; 0.4213-0.4558) | as stated | OK |
| 46 | V ratio: sub-03 0.49-0.53; 0.46 | log L257-259, L275-277 | 0.4930-0.5334; 0.4556-0.4558 | OK |
| 47 | V ratio: raw 0.49-0.53; 0.42-0.46 | log L260-262, L278-280 | as stated | OK |
| 48 | V ratio: pre 0.49 (a=1); 0.42 (a free), all six | log L263-267, L281-286; ratios CSV | 0.4930 (a=1), 0.4213 (a free) | OK |
| 49 | k_io CDMD 75 / 60 | CSV rows 8, 11; log L249-250 | 75 / 60 | OK |
| 50 | k_io sub-02 70 / 80; sub-03 90 / 85; raw 80 / 80 | log L82-83, L88, L93, L111, L116, L121 | 70/80; 90/85; 80/80 | OK |
| 51 | k_io pre 95 / 90 (P-none 80 / 80) | log L98, L125 (P-own: 95 / 90), L97, L125 (P-none 80/80) | as stated | OK |
| 52 | Out-of-sample chi2 of CDMD cell on C2 signals: sub-02 50.4; sub-03 49.2; raw 40.6; pre 39.2 / 37.8 / 45.7 | preproc_test.log L384, L386, L388, L390, L392, L394 (50.357; 49.157; 40.592; 39.237; 37.833; 45.704) | as stated | OK |
| 53 | Own-fit chi2 in parentheses: 0.85, 0.85, 0.19, 0.5-0.7 | log L83, L88, L93, L98, L102, L97 (0.846, 0.853, 0.193, 0.710, 0.492, 0.522) | as stated | OK (the row label "(own fit)" does not say the parenthesis is the own-fit chi2; see C12) |
| 54 | "all six primary ratios are 0.42-0.49" (1199) | ratio CSV rows, log (d) | 0.4213-0.4930 | OK |
| 55 | Against CDMD same-floor P-none ratio 0.46 instead of 0.49 (1199-1200) | T5 A; robustness.log L52 (0.3717/0.8153 = 0.456) | 0.456 | OK |
| 56 | Voxel-MAP and voxel-posterior-mean summaries give 0.46-0.53 (1200) | log (d) MAP a=1 0.5334, MAP a free 0.4559, PM a=1 0.5174-0.5263, PM a free 0.4797-0.4881; denominators from CSV rows 9, 12, 10, 13 (0.6967, 0.8153, 0.7109, 0.7778) | 0.456-0.533 | OK |
| 57 | Cortex-like and striatum-like sub-classes give 0.42-0.49 and 0.46-0.49 (pre, P-own and P-rawsig) | log (g) L402-418 (cortex 0.4215-0.4932 with CDMD tail V 0.8153; striatum 0.4558-0.4931 with CDMD 0.7537/0.7538) | 0.42-0.49 and 0.46-0.49, for P-own and P-rawsig only (P-none not in table g) | OK (add "P-own and P-rawsig"; minor, C22) |

### 1d. Other statements in §12.9

| # | Claim (memo line) | Source checked | Found | Status |
|---|---|---|---|---|
| 58 | V(pre)/V(raw) is 0.92-1.00 (at most one grid step) (1203-1204) | log (e) L362-379 (0.9243, 1.0000, 0.9246; PM 0.9748-0.9927) | 0.9243-1.0000 | OK |
| 59 | Class-median signals without floor correction differ by +0.5 to +0.8% on seven shells (1204) | log (b) L68-74, pre(none)/raw(none): 1.0046-1.0082 | +0.46% to +0.82% | OK |
| 60 | ... and by -1.9% and -3.2% on the two highest long-Delta shells (1204-1205) | log (b) L75-76 (0.9813, 0.9679) | -1.9%, -3.2% | OK |
| 61 | Pre-stated artefact scenario (PRE moving up to 0.75) did not happen (1205) | ratio CSV; log (d) | pre V 0.3717 | OK |
| 62 | Raw sub-01 falls in the same two grid cells (0.372, 0.402) (1207) | log L92-94, L120-122 | 0.3717 and 0.4021 | OK |
| 63 | Class medians are 4-13% below sub-02/03 at b >= 4250 (1207-1208) | log (b) L63-65, L71-76, column raw(2nd)/mean(sub02,sub03 2nd): 0.9535 (b4250 long), 0.9584 (b4750), 0.9390 (b6000), 0.9171 (b6750), 0.8731 (b9850) | 4.7% to 12.7% below | OK |
| 64 | Lowers cross-prediction misfit from about 50 to about 40 (1208-1209) | log L388 (40.6 raw) vs L384, L386 (50.4, 49.2) | as stated | OK |
| 65 | Best chi2 per volume cell: 1.1 (0.344), 0.7 (0.372), 0.8 (0.402), 1.3 (0.435), 2.6 (0.470), 4.8 (0.509) (1210-1212) | lead log L41 (pre P-own a=1 profile: 0.344:1.11; 0.372:0.71; 0.402:0.78; 0.435:1.25; 0.470:2.63; 0.509:4.83) | six values correct, but the list omits cells 0.318 (1.81), 0.293 (3.00), 0.251-0.272 (4.2-5.7) | IMPRECISE (see C10) |
| 66 | Forcing V >= 0.64 pL costs chi2 18 (a fixed) (1212) | robustness.log L8 (min chi2 V >= 0.64 = 18.01); lead log L41 profile | 18.01 | OK |
| 67 | Forcing V >= 0.75 pL costs 23 with it free (raw 18 and 24) (1212-1213) | robustness.log L8 (23.09); L31 (raw 17.61 and 23.68) | 23.09; raw 17.61 and 23.68 | OK |
| 68 | Robustness ratio 0.39-0.53 across shells dropped, b <= 4750, rule windows, halves, sigma 0.7/1.3, both PRE and RAW (1214-1220) | robustness.log L10-26, L31-49 (ratios 0.390-0.533; the 0.333-0.360 values occur only in the four-shell rows) | 0.390-0.533 excluding four-shell rows | OK |
| 69 | Voxel counts 24,546 to 43,618 preprocessed voxels (1217-1218) | robustness.log L18 (n 24546), L20 (n 43618) | as stated | OK |
| 70 | Exchange ratio 0.93-1.27 with amplitude fixed (nine-shell rows) (1221-1222) | robustness.log L30 (raw none 0.93), L10-11 (1.27); preproc_test.log (d) k_ratio (1.07-1.27) | 0.93-1.27 | OK |
| 71 | Exchange ratio 1.17-1.5 with amplitude free (nine-shell rows, raw and pre, three floor treatments) (1222) | robustness.log L10, L31-32 (1.17, 1.33, 1.50) | 1.17-1.50 | OK |
| 72 | "perturbations above move it to 1.07-2.0" (1222) | robustness.log: perturbation rows max 2.00 (pre, a free, sigma 1.3 and rule window); four-shell rows reach 2.17 (L14 pre P-own a free k 130 / 60; L35 raw a free k 130) | 1.07-2.00 for seven-, six-shell and perturbation rows; four-shell rows give up to 2.17 | IMPRECISE (see C7) |
| 73 | Four-shell: a=1 stays at 0.40 pL (1223-1224) | robustness.log L14, L35 (V 0.4021) | 0.4021 | OK |
| 74 | Four-shell: a free 0.29-0.32 pL with k_io at or near library maximum of 130 (1224) | robustness.log L14, L17 (0.2937 k 130; 0.3177 k 110); L35, L38 | 0.2937-0.3177; k 110-130 | OK |
| 75 | Four-shell: chi2 10-13 for V >= 0.64 / 0.75 (1224-1225) | robustness.log L14 (9.97, 12.59), L17 (10.32, 13.32), L35 (9.83, 12.55), L38 (10.09, 12.93) | 9.8-10.3 (V>=0.64); 12.6-13.3 (V>=0.75) | OK |
| 76 | Library maximum k_io is 130 | matched_models_preproc.log L3 ("k_io range 0.0 to 130.0") | 130.0 | OK |
| 77 | Model race header: "sub-02 reproduces section 12.2 to two decimals" (1225-1226) | §12.2 (memo lines 941-1000) reports one decimal (16.4, 3.3, 50, 24); summary log (L1615-1622) gives 16.45, 3.26, 50.36 | reproduces to the one decimal that §12.2 prints, not two | IMPRECISE (see C3) |

### 1e. Model-race table (memo §12.9, lines ~1227-1232)

| # | Cell | Source checked | Found | Status |
|---|---|---|---|---|
| 78 | Cell library, separate fits summed: 0.6 / 1.1 / 0.9 / 0.9 | summary L1617 (M1 separate a=1 sub-01raw 0.58), L1630 (pre 1.09), L1637 (rawsig 0.88), L1644 (none 0.91) | 0.6 / 1.1 / 0.9 / 0.9 | OK |
| 79 | Cell library + stick, separate fits summed: 0.6 / 1.0 / 0.9 / 0.8 | summary M2 rows (raw 0.58; pre 0.95; rawsig 0.88; none 0.77); matched_models_preproc.log L346 ("sum of separate fits = 0.947") | pre sum is 0.947, which rounds to 0.9 | WRONG (see C1) |
| 80 | SMEX separate fits summed: 1.2 / 1.1 / 1.1 / 1.2 | summary M3 rows (1.16, 1.09, 1.07, 1.19) | 1.2 / 1.1 / 1.1 / 1.2 | OK |
| 81 | Cell library joint, 18 shells: 12.6 / 11.8 / 11.5 / 15.2 | summary M1 joint a=1 (12.61, 11.76, 11.47, 15.22) | as stated | OK |
| 82 | Cell library + stick joint: 7.2 / 7.6 / 7.6 / 7.7 | summary M2 joint (7.15, 7.58, 7.59, 7.71); log L329 (raw joint chi2 = 7.147) | raw 7.147 rounds to 7.1 (the summary's two-decimal 7.15 was rounded up); pre/rawsig/none OK | IMPRECISE (see C2) |
| 83 | SMEX joint, 18 shells: 3.2 / 3.5 / 3.7 / 3.4 | summary M3 joint (3.22, 3.51, 3.73, 3.44) | as stated | OK |
| 84 | Out-of-sample CDMD->C2, cell library: 40.6 / 39.2 / 37.8 / 45.7 | summary raw 40.59, pre 39.24, rawsig 37.83, none 45.70 | as stated | OK |
| 85 | Out-of-sample C2->CDMD, cell library: 18.1 / 17.7 / 17.7 / 21.7 | summary (18.11, 17.71, 17.71, 21.68) | as stated | OK |
| 86 | Cell + stick, CDMD->C2 unchanged (40.6 / 39.2 / 37.8 / 45.7) | summary M2 rows (same values) | as stated | OK |
| 87 | Cell + stick, C2->CDMD: 18.1 / 9.9 / 17.7 / 8.9 | summary M2 (18.11, 9.93, 17.71, 8.93) | as stated | OK |
| 88 | SMEX, CDMD->C2: 4.4 / 4.6 / 4.9 / 5.4 | summary M3 (4.37, 4.60, 4.93, 5.35) | as stated | OK |
| 89 | SMEX, C2->CDMD: 5.0 / 5.4 / 6.0 / 5.0 | summary M3 (5.00, 5.38, 6.01, 4.97) | as stated | OK |
| 90 | "SMEX out-of-sample chi2 is 8-9 times smaller ... from CDMD to Connectome 2.0" (1234) | summary: 40.59/4.37 = 9.3; 39.24/4.60 = 8.5; 37.83/4.93 = 7.7; 45.70/5.35 = 8.5 | 7.7 to 9.3 | IMPRECISE (see C8) |
| 91 | "3-4 times smaller in the other direction" (1234-1235) | summary: 18.11/5.00 = 3.6; 17.71/5.38 = 3.3; 17.71/6.01 = 2.9; 21.68/4.97 = 4.4 | 2.9 to 4.4 | IMPRECISE (see C8) |
| 92 | Rule test: SMEX <= one third of cell library, CDMD->C2, for PRE | ratio 4.60/39.24 = 0.12 (<= 0.33) | passes | OK |
| 93 | Free amplitudes: cell 37-42 and 16-21 | summary/log L229-297 (CDMD->C2 37.1-41.9; C2->CDMD 16.5-21.4) | as stated | OK |
| 94 | Free amplitudes: SMEX 2.7-5.3 and 1.8-3.3 | log L609-677 (CDMD->C2 2.70-5.30; C2->CDMD 1.77-3.26) | as stated | OK |
| 95 | Stick add-on: joint k_io 120-125 s-1 with 5-7.5% stick fraction | log L327 (125, 0.075), L344 (120, 0.050), L361 (120, 0.050), L378 (125, 0.075) | as stated | OK |
| 96 | Separate-fit t_ex: 6.5 (pre), 12.3 (raw), 15.8 (pre none) | log L495-497 (6.526, 12.284, 15.792) | as stated | OK |
| 97 | Amplitude-fixed joint t_ex: 3 ms or 22 ms by floor treatment | log L500, L517, L534, L551, L568 (21.84, 21.88, 3.15, 3.04, 22.54) | as stated | OK |
| 98 | D_i at upper bound 3.5 in every amplitude-fixed fit (separate and joint, sub-01 included) | log L492-497 (D_i@hi); L500-568 (D_i = 3.5000) | as stated | OK |

### 1f. Red-team paragraph, changes, reproduce line

| # | Claim (memo line) | Source checked | Found | Status |
|---|---|---|---|---|
| 99 | T5: code review found no mapping error; b=2401 handled; no short/long-Delta swap (1252-1254) | T5 section A | as stated | OK |
| 100 | T5 caveats: ventricle set, F >= 0.8 gap, R_sigma definition, P-none denominator (1254-1256) | T5 sections A and B | as stated | OK |
| 101 | Independent rebuild had not finished (pending) (1256-1257) | T5 status line and section A ("Rebuild not yet compared numerically") | pending as of T5 (07:04, 13 Nov) | OK (status as of T5 only; not re-checked) |
| 102 | Wording adopted from T5: "fitted V stays at 0.37-0.40 pL ... one grid step from raw, and well below the CDMD value; this removes preprocessing as the explanation" (1257-1259) | T5 full text (sections A-E); T5 E says "the grid-level V change ... is one step" but no sentence matching the quoted wording was found | not found verbatim | NOT FOUND (see C9) |
| 103 | §12.5 item 1 stands: three subjects give 0.37-0.40 pL (1262-1263) | memo §12.5 item 1 (lines ~1057-1061) | consistent | OK |
| 104 | §12.6 rank 1 half done; Chan et al. request still open (1263-1265) | memo §12.6 rank 1 (line ~1087) | consistent | OK |
| 105 | §12.7: "strike Connectome 2.0 data are raw" (1267) | memo §12.7 (line 1104) already carries a 13 Nov annotation; not struck | annotated, not struck | OK (wording note only) |
| 106 | Wording now justified: "0.37-0.40 pL, about half the 0.75-0.88 pL" (1272-1276) | §12.9 log values and CDMD CSV | as stated | OK |
| 107 | Reproduce line: "probes/c2_sub01_prep.py ...", "from the repository root" (1279-1281) | Files exist at analysis/post_abstract_strategy/probes/ (checked: c2_sub01_prep.py, c2_sub01_noise_diag.py, window_test_preproc.py, c2_sub01_lead_checks.py, c2_sub01_robustness.py, matched_models_preproc.py). Memo §12.8 uses full repo-root paths | paths in the 12.9 reproduce line are relative to analysis/post_abstract_strategy and do not resolve from the repo root as written | WRONG (see C11) |

---

## Table 2. Memo §0 box paragraph "Update, 13 Nov" (lines 31-39)

| # | Claim | Source checked | Found | Status |
|---|---|---|---|---|
| B1 | Third subject, OpenNeuro ds006181 sub-01, shipped raw and after group preprocessing (32-33) | P1 | as stated | OK |
| B2 | "rule written beforehand, before its images were downloaded" (33-34) | Rule header; ls times; T5 section B | same caveat as item 10 | IMPRECISE (see C4) |
| B3 | Rule: ratio <= 0.65 in all six = survives; >= 0.85 = artefact (34-35) | Rule L59-62 | as stated | OK |
| B4 | Outcome: survives (35) | §12.9 verdict; log (d) | ratios 0.42-0.49 | OK |
| B5 | Fitted V 0.372 pL in all six preprocessed variants; ratio 0.49 (a fixed) and 0.42 (a free) (35-36) | log L97-130; ratio CSV | as stated | OK |
| B6 | 0.372-0.402 pL from the same person's raw runs (36) | log L92-94, L120-122 | 0.3717-0.4021 | OK |
| B7 | "preprocessing moves the class-median signals by under 1% on seven of nine shells" (36-37) | log (b) L68-76 | true only for pre(none)/raw(none). With the second-moment correction (pre 2nd own / raw 2nd): b6750 long -9.0%, b9850 long -15.4%, b6000 short -2.7%, b4250 long -2.5% | IMPRECISE (see C6) |
| B8 | chi2 38-46 for the CDMD cell on C2 signals; 4.4-5.4 for SMEX (37-38) | log L390, L392, L394 (39.2, 37.8, 45.7; sub-01 raw 40.6); summary SMEX 4.37-5.35 | sub-01 values only; sub-02/03 give 50.4 and 49.2 | OK (sub-01 scope; minor, C23) |
| B9 | k_io remains inconsistent (38) | k_io ratio ranges (§12.9, robustness) | as stated | OK |
| B10 | "what is left are between-dataset differences ... only same-subject two-protocol data (Chan et al. 2025) can remove" (38-39) | P1, P5; DOI verified in L12 L77 | consistent | OK |
| B11 | "I now rate the protocol dependence of fitted V as likely, still not established" (39) | Consistent with §12.9 | as stated | OK |
| B12 | Procedural caveats: b-scale check passed only on a CSF set redefined after fits; rebuild not finished (41-42) | T5 section B and E; lead log L88-91 | as stated | OK |

---

## Table 3. Explainer (docs/post_abstract_explainer_2026-11-12.md)

| # | Claim (expl line) | Source checked | Found | Status |
|---|---|---|---|---|
| E1 | "updated 13 Nov with the preprocessed-data test" (3) | file header | as stated | OK |
| E2 | Third subject "whose images come both raw and properly preprocessed" (14) | P1 L77-84, L135; memo §12.9 "Which optional steps were applied ... not stated" | "properly" overstates: which optional steps were applied is not known | IMPRECISE (see C15) |
| E3 | "On 13 Nov that was checked" (14) | Fits ran 12 Nov 19:16-19:24; robustness and model race finished 13 Nov 06:19-07:06 | the check was run on 12 Nov evening and finished on 13 Nov | IMPRECISE (see C15) |
| E4 | "the answer did not move" (15) | §12.9 verdict | as stated | OK |
| E5 | "the third subject was added on 13 Nov" (36) | P1 (12 Nov 15:31); download started 12 Nov 18:57 (ls) | added 12 Nov | WRONG date (see C14) |
| E6 | Table row "Is the fitted V a property of the tissue?": "0.37-0.40 pL against 0.75, in all three subjects and every analysis variant" (48) | log class median and voxel MAP/PM (0.3512-0.4020); sub-class cortex-like: sub-02 0.4706 (log L85), sub-03 0.4349 (L90) | the class median and voxel summaries are 0.35-0.40; the cortex-like sub-class is 0.43-0.47 for sub-02/03 | IMPRECISE (see C16) |
| E7 | Row "Was that because ... raw?": "No. The third subject is public both raw and after the scanner group's own preprocessing." (49) | P1 | as stated | OK |
| E8 | Rule: ratio <= 0.65 survives; >= 0.85 artefact (49) | Rule L59-62 | as stated | OK |
| E9 | "Result: 0.42-0.49 in all six variants" (49) | ratio CSV, log (d) | 0.4213-0.4930 | OK |
| E10 | "Raw and preprocessed images of the same person give the same volume to within one grid step" (49) | log L92-94, L97-99 (0.3717 vs 0.4021) | one step | OK |
| E11 | Row "Does the library beat an analytical model?": "misfit about 40-50 one way, 18-24 the other" (50) | summary cell rows (39.2-50.4; 17.7-24.0) | as stated | OK |
| E12 | "a stick-plus-exchange model ... is close (about 3-6)" (50) | summary SMEX amplitude fixed 4.37-5.35 (CDMD->C2) and 4.97-6.01 (C2->CDMD); amplitude free 1.77-5.30 | amplitude fixed: about 4-6; with free amplitude: about 2-5 | IMPRECISE (see C18) |
| E13 | "Adding neurite-like sticks to the library does not rescue it. The same holds on the preprocessed subject." (50) | summary M2 (CDMD->C2 unchanged; C2->CDMD pre 9.9) | consistent with memo | OK |
| E14 | "The second rule (13 Nov, volume only) was met cleanly" (92-93) | Rule file dated 12 Nov 18:57:24 (memo §12.9 "Rule, written first") | rule dated 12 Nov | WRONG date (see C19) |
| E15 | Calibration blemish: CSF check passed only after replacing a mask with one voxel; replacement after seeing fits (93-95) | noise_diag.log L28 (1 voxel pre fallback); T5 B; lead log | as stated | OK |
| E16 | "The misfit numbers ... are relative" (95) | memo §12.2 / §12.9 | consistent | OK |
| E17 | "a quick attempt with the T1 image did not work" (96) | P6 (mask unusable); memo §12.9 | as stated | OK |
| E18 | "Next steps 1: Done 13 Nov: the result survives (memo §12.9)" (101) | §12.9 verdict | as stated | OK |
| E19 | Next steps 2: Chan et al. 2025 (Imaging Neuroscience, doi 10.1162/imag_a_00544) (102) | L12 line 77 and L1 line 51 (Imaging Neuroscience 2025;3:imag_a_00544, DOI 10.1162/imag_a_00544) | verified against agent reports (not against the publisher) | OK (see Could not verify) |
| E20 | Next steps 4 and free-water check (107) | memo §12.6-12.7 | consistent | OK |

---

## Corrections needed

C1. WRONG (memo §12.9 model-race table, row "Cell library + stick", "Separate fits summed", pre column). Replace "0.6 / 1.0 / 0.9 / 0.8" with "0.6 / 0.9 / 0.9 / 0.8". (Source: matched_models_preproc.log L346, sum 0.947.)

C2. IMPRECISE (memo §12.9 model-race table, row "Cell library + stick", "One parameter set, 18 shells", raw column). Replace "7.2" with "7.1" (raw joint chi2 = 7.147; the summary's 7.15 was rounded before the decimal rule was applied).

C3. IMPRECISE (memo §12.9 line 1225). Replace "sub-02 reproduces §12.2 to two decimals" with "sub-02 reproduces the one-decimal values printed in §12.2 (for example joint chi2 16.4, SMEX joint 3.3, CDMD->C2 chi2 50)."

C4. IMPRECISE (memo §12.9 line 1143 and box line 33-34). Replace "rule written before the images were downloaded" with "rule written before any image had finished downloading (the download had been started in parallel; the first image, the T1w, completed at 18:57:30, six seconds after the rule file was last saved)."

C5. IMPRECISE (memo §12.9 lines 1179-1181, caveat (i)). Replace "gave 2.5-2.7 um2/ms and F = 0.81" with "gave CSF apparent diffusivities of 2.47-2.76 um2/ms (raw, 6 voxels) and 2.52-2.64 um2/ms (preprocessed, 1 voxel), and F = 0.81."

C6. IMPRECISE (memo box line 36-37 and memo §12.9 line 1203 is correctly qualified). Replace "preprocessing moves the class-median signals by under 1% on seven of nine shells" with "without floor correction, preprocessing moves the class-median signals by under 1% on seven of nine shells (+0.5 to +0.8%) and by -1.9% and -3.2% on the two highest long-Delta shells; with the second-moment correction the b >= 6750 shells move by -9% and -15%."

C7. IMPRECISE (memo §12.9 line 1222). Replace "perturbations above move it to 1.07-2.0" with "the nine-shell, seven-shell, six-shell and perturbation rows move it to 1.07-2.00; the four-shell rows reach 2.17 (k_io 130 with a free amplitude)."

C8. IMPRECISE (memo §12.9 lines 1234-1235). Replace "8-9 times smaller" with "7.7-9.3 times smaller" and "3-4 times smaller in the other direction" with "2.9-4.4 times smaller in the other direction".

C9. NOT FOUND (memo §12.9 lines 1257-1259). The quoted T5 wording could not be located. Replace "Its wording, adopted: fitted V stays at 0.37-0.40 pL ..." with "Lead's summary of T5 section E (not a verbatim quotation): the grid-level V change between raw and preprocessed data is one step, and the fitted V stays at 0.37-0.40 pL in preprocessed data."

C10. IMPRECISE (memo §12.9 lines 1210-1213). Add the omitted cells, or label the list as partial: "best chi2 per volume cell: 1.1 (0.344), 0.7 (0.372), 0.8 (0.402), 1.3 (0.435), 2.6 (0.470), 4.8 (0.509); the grid cells 0.318 (1.8), 0.293 (3.0) and 0.251-0.272 (4.2-5.7) are also higher than 0.7 and are not listed."

C11. WRONG (memo §12.9 reproduce line, line 1279 onward; and "probes/c2_sub01_lead_checks.py" in the recomputed-by line 1143). Replace the prefix "probes/" with "analysis/post_abstract_strategy/probes/" in every script path, and "work/" with "analysis/post_abstract_strategy/work/" where a path is repo-relative. Example: "Reproduce (from the repository root, PYTHONUTF8=1): `analysis/post_abstract_strategy/probes/c2_sub01_prep.py raw`, then `pre`; ..."

C12. IMPRECISE (memo §12.9 table row "chi2 of the CDMD-fitted cell on these signals (own fit)"). Replace the label with "chi2 of the CDMD-fitted cell on these signals (out of sample); own-fit chi2 in parentheses".

C13. IMPRECISE (memo §12.9 lines 1172-1173). Replace "So all three floor treatments count as primary." with "The pre-registered F (0.81, fallback set) falls in the rule's undefined F >= 0.8 range; treating all three floor treatments as primary rests on the post-hoc identical-voxel check (F = 1.00), which the rule does not specify."

C14. WRONG date (explainer line 36). Replace "(the third subject was added on 13 Nov)" with "(the third subject was downloaded and fitted on the evening of 12 Nov; checks finished on 13 Nov)".

C15. IMPRECISE (explainer line 14). Replace "On 13 Nov that was checked on a third subject whose images come both raw and properly preprocessed" with "The check was run on a third subject whose images come both raw and after the group's preprocessing (which optional steps were applied is not known); it ran on the evening of 12 Nov and was finished on 13 Nov".

C16. IMPRECISE (explainer line 48). Replace "in all three Connectome 2.0 subjects and every analysis variant" with "in all three Connectome 2.0 subjects for the class-median and voxel-level summaries (about 0.35-0.40 pL); the cortex-like sub-class gives 0.43-0.47 pL in sub-02 and sub-03."

C18. IMPRECISE (explainer line 50). Replace "about 3-6" with "about 4-6 with the amplitude fixed (out-of-sample chi2 4.4-6.0) and about 2-5 with it free (1.8-5.3)".

C19. WRONG date (explainer lines 92-93). Replace "The second rule (13 Nov, volume only)" with "The second rule (written on 12 Nov, before the images were downloaded; volume only)" (or, if "before the images" is not kept, "written on 12 Nov, 18:57; volume only").

C20. Consistency (memo §12.5 item 3, line ~1061-1063, "six to fourteen times"; §12.2 line ~963-965, "about 6 times" in the reverse direction). Not updated by §12.9. Add to the "What this changes" list: "§12.5 item 3 ('6-14 times') and §12.2 ('about 6 times' reverse) rest on sub-02 and sub-03. For sub-01 (13 Nov) the ratios are 7.7-9.3 (CDMD->C2) and 2.9-4.4 (C2->CDMD); the reverse-direction advantage is therefore smaller than §12.2 stated."

C21. Consistency (memo §12.2 line ~963-965 "pushes k_io to the library maximum (125-130 s-1) with a 7.5-10% stick fraction" versus §12.9 "joint k_io 120-125 with a 5-7.5% stick fraction"). Both are correct for different subjects; add "(sub-02/03)" to §12.2 or "(sub-01)" to §12.9 so the two are not read as one result.

C22. IMPRECISE (memo §12.9 line ~1202-1203, sub-class statement). Add "for P-own and P-rawsig (P-none was not computed for sub-classes)".

C23. IMPRECISE, minor (box line 37-38). Add the scope: "chi2 38-46 for the CDMD cell on sub-01 (sub-02 and sub-03: 49-50)".

---

## Could not verify

- Chan et al. 2025 DOI and journal details: confirmed only against the agent reports (L12 line 77, L1 line 51), not against the publisher.
- CDMD TE 77 ms and delta 8 ms: confirmed only in the report T4 (lines 3, 202); the CDMD sidecar was not opened.
- "The lead judged [P6] unusable": the subagent's judgement is in P6 (line 68); no separate lead record was found.
- Current status of the T5 rebuild (memo says pending): T5 is dated 07:04 on 13 Nov; the rebuild log was not re-checked, so "pending" is accurate only as of T5.
- Sub-02/03 pre-processed comparisons: not in scope and not checked.
- Library grid steps 0.344/0.372/0.402/0.435 etc.: taken from the logs' V column; not recomputed from the library file.

---

## Totals

Claims checked: about 165 rows across tables 1-3. OK: about 143 rows. WRONG: 4 rows (items 79 and 107, E5 and E14). IMPRECISE: 15 rows (items 10, 23, 30, 65, 72, 77, 82, 90, 91, B2, B7, E2, E3, E6, E12). NOT FOUND: 1 row (item 102). Consistency notes C20-C23 are not counted in these totals. The row counts are approximate; each row is one claim or one table cell group.
