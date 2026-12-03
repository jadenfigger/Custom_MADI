# R2: In-house FSE-DWI / rat-brain strand after abstract submission (28 Oct - 6 Nov 2026)

Scope: transcripts in `scratchpad\transcripts\` (condensed dumps; timestamps are the UTC `Z` stamps in the files), plus read-only repo files `Custom_MADI\analysis\fse_v184_testE\README.md`, `...\data\outputs\FSE-DWI_11-03-2026_v184_testE\eddy_corrected\NOT_USED.md`, and the directory listing of `analysis\fse_v184_testE\`. Repo reports that the transcripts only name (e.g. `docs/physical_scanner_experiments_2026-10-29.md`, `docs/physical_scanner_experiments_2026-11-03.md`, `experiments/FSE-DWI_11-03-2026_v184_testE/qc/`) were NOT opened, so numbers below come from transcript text. Abbreviations: `[T]` = transcript file, `L` = line number in that file.

File key (short names used below):
- `FSE_10-28` = `FSE_2026-10-28_35c0a2ab.txt` (planning; runs to 10-29 17:46)
- `FSE_10-29` = `FSE_2026-10-29_7f89c356.txt` (scan session 29 Oct, continues to 6 Nov; the main thread)
- `MADI_10-29` = `MADI_2026-10-29_98ac423f.txt`
- `MADI_11-04` = `MADI_2026-11-04_054c1a48.txt`
- `FSE_11-03` = `FSE_2026-11-03_e8d2c91c.txt` (side session "Analyse 3 November scans"; fork `FSE_2026-11-03_21ce2231.txt` shares the prefix and diverges at 6 Nov)
- `FSE_11-06` = `FSE_2026-11-06_307fcbe8.txt` (a search for the SNR-extrapolation conversation; it names the 3 Nov session)

---

## 1. Scanner and sequence facts (as stated in transcripts)

- **Scanner:** MR Solutions 9.4 T preclinical (`FSE_11-03` L6 background; `FSE_10-29` L1018 "MRSolutions 94T small-animal scanner"). Gradient full scale "roughly 600 mT/m" is an assistant statement in `FSE_11-03` L284, not verified against a manual.
- **Sequence:** v1.84 PPL `FSE_dwi_CPMG_non_CPMG_twoTE-1.84.ppl` (FSE-DWI, CPMG/non-CPMG two-TE). Earlier in-vivo days used v1.83/v1.84 variants; `_newrf` PPL is still present (removal on hold, `FSE_10-29` L973-1013).
- **Coil:** surface coil for all 29 Oct and 3 Nov scans (`FSE_10-29` L5; `FSE_11-03` L12-14 and the 3 Nov user line in `FSE_10-29` L1094). A volume-transmit/surface-receive cross-coil setup was discussed but not used (`FSE_10-29` L1016-1091).
- **Geometry, 29 Oct tm4 (in vivo rat):** 128x128, FOV 40 mm, ETL 16, TE 54 ms, TR 2500 ms, nav_on 2 (153 views per volume, 17 per shot; `FSE_10-29` L186-188). Planned slices were 3 x 1.5 mm at +/-3.5 mm (`FSE_10-28` L242-253), but the slice count actually played for tm4 is NOT confirmed in the transcripts. Bandwidth/ESP for tm4 are also unconfirmed: the 25 kHz / ESP 13 plan is in `FSE_10-28`, and `FSE_10-29` L210 says the two PPL copies differed in ESP (11 vs 13 ms), a claim the user contradicted at L225 (copies identical). Treat ESP for tm4 as UNVERIFIED.
- **Geometry, 3 Nov testD/testE (in vivo rat), testDa (phantom):** single 1.5-mm slice, 128x128, FOV 40 mm, 0.3125 mm in plane (`MADI_11-04` L5-6; `FSE_11-03` L17-19 for the file list). TR 2500, TE 54, nav_on 1, ETL 16 (16 navigator + 128 imaging = 144 readouts per volume, 9 TRs = 22.5 s per volume), 50 kHz, ESP 11 ms (`experiments/2026-11-03_scan_plan` as described `FSE_10-29` L856-897). Delta 5 ms (delta) and Delta 15/40 ms in testE (`MADI_11-04` L14, `FSE_11-03` L13).
- **Diffusion tables:**
  - tm4 (29 Oct): 300 volumes = 12 b0 + 3 Delta (15/25/40) x 4 shells (b 1000/2500/4000/6000) x 24 directions (inferred from the per-shell n=24 in `FSE_10-29` L323-339). delta not confirmed; the MADI fit was run at delta 5 ms because the user said so (`MADI_10-29` L5). Nominal planned protocol had delta 4.6 ms for the Delta15/25/40 PPR (`FSE_10-28` L735-745). Treat delta for tm4 as UNVERIFIED.
  - testD (3 Nov): 2 volumes, b0 + b6000 at Delta 40, direction (-0.774, -0.191, 0.604), delta 5 ms (`FSE_10-29` L1094 plan; `FSE_11-03` L23).
  - testE (3 Nov): Delta 15 and 40 x b 1000/2500/4000/6000 x 6 directions + 4 b0 = 52 volumes (`MADI_11-04` L14; `FSE_11-03` L13).
  - testDa (3 Nov): water phantom, same PPR as the testD plan (`FSE_11-03` L181).
- **Planned durations (3 Nov plan, `FSE_10-29` L873-879):** testA 8:02 (21 vols), testB 5:25 (14), testC 5:25 (14), testD 0:55 (2), testE 19:40 (52). Actual durations are not in the transcripts. Catalog start times: testDa, FID +44.8 min, T2 +45.3, testD +48.6, testE +53.1 (`FSE_11-03` L180).
- **tm4 duration:** nominal 1:52:40, console timed out at experiment 282, view 54 (`FSE_10-29` L186-188). The sequence itself finished.
- **Receiver/transmit gains recorded:**
  - Phantom test0 (29 Oct): RX 180.
  - tm4 in vivo (29 Oct): RX 0, TX -161 (`FSE_10-29` L30, L196).
  - Earlier in vivo days: TX -197 (Oct 12) and -202 (Oct 20) (`FSE_10-29` L196-197).
  - testDa phantom (3 Nov): RX 180, TX -197 (`FSE_11-03` L181).
  - testD/testE in vivo (3 Nov): RX 0 (plan said 180), TX -206 (`FSE_11-03` L183, L188).
- **Anatomicals and FID (3 Nov):**
  - Vendor T2 84837 is `fse3d_2711.ppl`, TR 2000, TE 39, ETL 7, 238x256x5 at 3 mm; header says T2, not T1 (user said "t1"). Brain SNR 112 (Oct 20 T2 116, Oct 29 T2 12) (`FSE_11-03` L51, L175-176).
  - FID 84835: pulse-acquire over 150 mm slab, water peak at -3 Hz, FWHM 128 Hz (0.32 ppm), T2* about 1.2 ms (`FSE_11-03` L85, L177).
  - Oct 20 T1 SNR 136 (3 mm); Oct 29 T1 13 and T2 12 at 1.1 mm (`FSE_11-03` L17).

## 2. Analyses and numbers

### 2a. 29 Oct tm4 (in vivo rat, surface coil; recovered)
- Recovery: the console stored the 16-per-TR stream as 17-view shots; the data were re-parsed as 16 readouts per TR (figures `tm4_raw_view_alignment.png`, `tm4_filed_vs_recovered.png`). All 300 volumes recovered; only the 8 outermost phase-encode lines per volume are missing (120 of 128 PE lines acquired; each shot had 15 PE echoes plus 1 navigator) (`FSE_10-29` L186-190, L409-417).
- Cortex ROI: dorsal right cortex, rows 49-53 x cols 67-76 (50 px, 1.56 x 3.13 mm); noise box same size at rows 49-53, cols 113-122 (`FSE_10-29` L321, L369-370). Whole-brain ROI used earlier (919 px, rows 47-73, cols 45-83) (`FSE_10-29` L289).
- SNR, cortex box (per direction mean +/- SD; powder over directions) (`FSE_10-29` L372-388):

  | b | Delta | n | per-direction SNR | powder SNR |
  |---|---|---|---|---|
  | 0 | - | 12 | 27.1 +/- 2.5 | 93.1 |
  | 1000 | 15 / 25 / 40 | 24 each | 12.4 / 12.9 / 13.2 | 60.8 / 63.2 / 64.4 |
  | 2500 | 15 / 25 / 40 | 24 each | 5.2 / 5.6 / 5.9 | 25.6 / 27.8 / 28.9 |
  | 4000 | 15 / 25 / 40 | 24 each | 2.9 / 3.0 / 3.1 | 14.3 / 15.0 / 15.3 |
  | 6000 | 15 / 25 / 40 | 24 each | 1.8 / 1.8 / 1.8 | 9.2 / 8.9 / 8.8 |

  Whole-brain b0 SNR 18.0; expected about 100 (Oct 20 analogue) or about 125 with the cortex box at 1.5-mm. b6000/b0 about 0.07 (Oct 20: 0.077-0.081). Pooled-Delta powder SNR: 108.9 / 47.5 / 25.8 / 15.5 at b1000/2500/4000/6000 (`FSE_10-29` L390).
- ADC b0 to b6000: 0.43-0.44 x 10^-3 mm2/s, matching Oct 20 (`FSE_10-29` L428-429). Nominal b in the scanner recon is wrong (`BMatrixSource: nominal-fallback`); effective b was computed locally (`FSE_10-29` L125-126, `FSE_11-03` L190).
- Per-echo: echo 3 at b2500 is 0.45 of echo 1 at Delta 15 vs 0.55 at Delta 40 (`FSE_10-29` L205, L586).
- Phantom test0 (29 Oct): ADC 1.87-1.92 x 10^-3 mm2/s (room-temperature-like but low, "cool phantom" is an assistant inference); direction-dependent ADC 1.64-1.95 at b1000; echo 2 is 1.03 x echo 1 at b0 and 0.72 x at every b>0 (`FSE_10-29` L204-207). Direction-dependent ADC is not explained (gradient calibration vs convection open, `FSE_10-29` L496).

### 2b. MADI on tm4 (10-29 evening; experimental, in scratch, nothing in repo)
- Input: `runs/oct29_recovered/FSE-DWI_tm4_recovered.nii.gz`; delta 5 ms (user); all 3 Delta x 4 shells; direction-averaged; Rician correction (primary) with sigma_m = 0.013922 (residual 1.27 x noise, below 1.5 x threshold, so noise branch); 2x rho/V refined library; 919 brain voxels (`MADI_10-29` L93-106, L108-116).
- Bayes (Rice-corrected, primary): k_io 70.8 s^-1 (SD/mean 16%), rho 1.97 x 10^6/uL, V 0.43 pL. Uncertainty (IQR/prior range) k_io/rho/V 0.11/0.03/0.03. Ambiguity 0.14/0.05/0.04. Uncorrected: k_io 46.4, rho 2.05, V 0.36 (`MADI_10-29` L110-116).
- S(Delta40)/S(Delta15), voxel median (brain-mean in brackets): b1019 1.02 (1.01); b2527 1.01 (0.98); b4031 0.96 (0.95); b6035 0.92 (0.89). Uncorrected drop is smaller (0.97) (`MADI_10-29` L118-127).
- Maps show a vertical recon streak left of midline and a dorsal/ventral split (dorsal rho above 4 x 10^6/uL, ratio below 1 at b1000) which the agent could not attribute (`MADI_10-29` L130-133). This is the same artefact family as the 11-03 testE problem, but tm4 was not analysed for it.

### 2c. 3 Nov testD (phantom-like plan PPR in vivo), testDa, testE
- Vendor/anatomy: see section 1. testD and testE cortex b0 SNR: testD 131; testE 115-138 (mean about 125, SD 9.8). One statement in the transcript says "testE b0 mean 133" (`FSE_11-03` L100) versus 124.5 in the final summary (L173). Flag: the two numbers are not reconciled in the transcript.
- Whole-brain b0 SNR 96.7 / 94.4 (quoted as "93-97" elsewhere) versus 18.0 on tm4. Compared row by row with tm4, signal is 4.6-5.5 x higher at every b, with equal noise (`FSE_11-03` L187). The 29 Oct deficit is therefore gone in these data.
- testD vs past (b6000/b0): 0.066 (cortex), 0.072 (brain); tm4 exact row 0.067 / 0.070; Oct 20 0.066-0.081 (`FSE_11-03` L189). testD Delta40 b6000 volume matches tm4 volume 160 (0-based 159) exactly (`FSE_11-03` L111).
- testE ADC, effective b (`FSE_11-03` L190): cortex b1000 ADC 0.759 +/- 0.043 (Delta 15) vs 0.694 +/- 0.016 (Delta 40) x 10^-3 mm2/s; whole brain 0.718 vs 0.706. No Delta dependence resolved beyond about 2 SEM. Per-direction SNR tables for testE are in a repo report that was not opened.
- testE per-volume SNR ratio: MADI on the 3 Nov testE data (below) uses different masks and gives different ratios (see 2d).
- Phantom testDa: b6000 volume is noise; ADC only bounded at >= 1.04 x 10^-3 mm2/s; echo 2 is 0.75 x echo 1 at b0 (vs 1.03 on 29 Oct) (`FSE_11-03` L195).
- Raw-view contract: every file equals volumes x 144; all in-vivo volumes pass the 16-readout layout check (52/52 testE, 2/2 testD). The 16-vs-17 slip did not recur (`FSE_11-03` L184, L70-75).
- CPMG-phase analysis (`FSE_11-03` L148, L192-194): echo-2 phase of each volume's navigator correlates with the echo 3+ amplitude loss (correlation with cosine of echo-2 phase 0.985, stated). Same-row cross-day phase agreement: median |delta phi2| = 17 deg (b <= 2500) vs 45 deg for shuffled pairing (p = 0.0015 in one place, 0.002 in the summary). Median ghost fraction 0.157 vs 0.059.

### 2d. MADI on testE (4 Nov; the 3 Nov data)
Sequence of events in `MADI_11-04`: mask and sigma decisions, then three arms (D15, D40, all) with adaptive sigma_m, then a ratio figure, then a registration attempt, then the recon fix (per-volume echo phase, in `FSE_10-29` L1131-1187), then a refit (`MADI_11-04` L748-971).

- Library: delta 5, Delta 15 and 40, b 0/1000/2500/4000/6000, 2x rho/V refined, 74,665 entries; LOO median 0.17 sigma (`MADI_11-04` L240-283).
- Noise: sigma_(a) = 3.326e-3 (background, pooled Rayleigh) (`MADI_11-04` L72). Mask: first Otsu mask (695 voxels) excluded dimmer dorsal brain; bounded recipe gives 1154 voxels, x 37-80, y 43-73 (`MADI_11-04` L84, L175).
- Mask changes the ratio: Otsu mask gave S40/S15 of 1.07 / 1.09 / 0.95 / 0.88 at b1000/2500/4000/6000 (ratio above 1 at low b); bounded mask gave 0.98 / 0.96 / 0.89 / 0.86 (`MADI_11-04` L109-116, L187-194). Unresolved which is physical.
- Per-class (as-acquired) S40/S15 (corrected): GM-like (n=265) 1.058 / 1.049 / 0.929 / 0.861; intermediate (n=380) 1.117 / 1.160 / 0.960 / 0.902; WM-like (n=508) 0.821 / 0.726 / 0.795 / 0.804 (`MADI_11-04` L334-337).
- Fits (as-acquired), medians per class (k_io s^-1, rho 10^6/uL, V pL, relsd k/rho/V, unc k/rho/V, amb k/rho/V) (`MADI_11-04` L437-448):

  | Arm | Class | k_io | rho | V | relsd k/rho/V | unc k/rho/V | amb k/rho/V |
  |---|---|---|---|---|---|---|---|
  | D15 | all tissue | 71.1 | 2.41 | 0.446 | .52/.56/.51 | .39/.11/.10 | .45/.18/.17 |
  | D40 | all tissue | 57.1 | 3.10 | 0.643 | .37/.82/.97 | .22/.20/.20 | .28/.39/.39 |
  | all | all tissue | 72.3 | 2.28 | 0.369 | .24/.23/.22 | .16/.04/.04 | .21/.06/.06 |
  | all | GM-like | 71.3 | 1.83 | 0.490 | .27/.25/.22 | .22/.04/.04 | .27/.06/.06 |

  sigma_m: D15 0.016004 (2.99 x noise), D40 0.010752 (2.01 x), all 0.019496 (3.64 x). Noise = 0.0053522. Branch: all residual (`MADI_11-04` L397-403). Bayes matches fit_data to 6e-8 (`MADI_11-04` L423-427).
- Edge/railing: D15 MAP k_io 11% at lower edge, 8.7% upper; all 17.8% upper; D40 5.7% lower (`MADI_11-04` L461-466).

- Recon artefact (established in the MADI work and then fixed in recon): S40/S15 dorsal (y>64)/ventral (y<58) medians at b1000 and their sign follow g_y (`MADI_11-04` L1; `FSE_10-29` L1131-1145). Ghost floor RMS 2.6-2.8 for Delta15 b1000 with g_y ~ +0.9 (vs 1.4-1.6 for low g_y).
- Registration (per-volume PE-affine, c0 + cx y + cy x, high-pass correlation cost): recovered a synthetic shift to 0.001 px, but on real data dorsal ratio moved only 0.56 -> 0.59; several volumes hit bounds; vol 25 failed (`MADI_11-04` L560-656). Output marked NOT USED (`eddy_corrected/NOT_USED.md`); README agrees.
- Per-volume echo-phase correction (recon, opt-in `--echo-phase-mode per-volume`, new `_pvecho` NIfTI; by the 3 Nov side session, `FSE_10-29` L1187-1199):
  - RMS log(dorsal/ventral), b1000-2500: 0.525 -> 0.097 (b1000 0.455 -> 0.082; b2500 0.587 -> 0.110; b4000 0.334 -> 0.160; b6000 0.358 -> 0.213). Worst direction (0.36, 0.93, 0.02) at b1000: 0.56/1.23 -> 0.85/1.02 (one direction keeps a residual).
  - Ghost floor, Delta15 |g_y|>0.8: 1.77 -> 1.26; mean-b0 unchanged (1.93 vs 1.92).
  - Refit (`MADI_11-04` L813-820, the pvecho agent report): whole-mask S40/S15 1.011 / 0.967 / 0.899 / 0.870 (b1000/2500/4000/6000) vs as-acquired 0.981 / 0.955 / 0.894 / 0.860.
  - Posterior (pvecho, `MADI_11-04` L837-855 and L903-907): relsd k/rho/V: D15 .47/.46/.43 (was .52/.56/.51); D40 .38/.81/.98 (unchanged); all .15/.12/.11 (was .24/.23/.22). Unc all arm .101/.023/.019 (was .163/.040/.036). Ambiguity all arm .114/.036/.031 (was .212/.062/.057). Median n_eff: D15 128.9 (was 370.8), D40 243.2 (215.9), all 13.7 (72.9).
  - sigma_m pvecho: D15 0.009831 (1.84 x), D40 0.011381 (2.13 x), all 0.009825 (1.84 x). Edge railing reduced (D15 MAP 1.8%/6.4%; all 0.0%/3.2%).
  - Class sizes change: WM-like 508 -> 120 voxels; GM-like 265 -> 734; the old WM-like was mostly artefact (`MADI_11-04` L807-808, L986).
  - Dorsal minus ventral k_io (all arm): +46 -> -6.9 s^-1; D40 keeps a real -15 s^-1 difference (`MADI_11-04` L916-922).
  - Residual problems the agent reported: at b4000 and b6000 the split is only partly gone (0.33 -> 0.16 and 0.36 -> 0.21), one direction flips sign at b4000 (+0.36, +0.93) from -0.33 to +0.43; low-SNR echo-phase hold (SNRMin 5) and an uncorrected ~20% echo-amplitude loss in echo 3+ (`MADI_11-04` L763, L984; `FSE_10-29` L1266-1267).

### 2e. SNR and acquisition projections (3 and 6 Nov)
- Anchor: cortex b0 125 per volume at FOV 40 / 128 / 1.5 mm; b6000 about 0.073 x b0 = about 9 per direction (`FSE_11-03` L220-224).
- Option B (readout window held at 2.56 ms, bandwidth = N/2.56 ms; SNR ~ FOV^2 x thickness / N^1.5), recommended by assistant, and option A (50 kHz fixed; SNR ~ FOV^2 x thickness / N), which the user asked for on 6 Nov (`FSE_11-06` / `FSE_11-03` L304-305: "output the option A version (aka keep the bandwidth the same)").
- Option A, cortex b0 at 1.5 mm (FOV 40, 128^2 = 125; FOV 30, 96^2 = 94; FOV 30, 128^2 = 70; FOV 40, 64^2 = 250) (`FSE_11-03_21ce2231` L312-325; option B table from `FSE_11-03` L241-249).
- b6000 per direction, option B: FOV 30, 96^2, 1.5 mm = 7.9; FOV 30, 128^2 = 5.1; FOV 40, 64^2 = 26 at 1.5 mm (`FSE_11-03` L290-295).
- Limits claimed: phase-encode FOV below about 14 mm wraps ventral brain; readout FOV below about 26 mm wraps (readout oversampling untested). Point-spread about 1.95 px at every matrix (effective in-plane about 0.6 mm). 96x96 accepted with ETL 16 (6 shots) (`FSE_11-03` L270-276). All claims are assistant estimates, not tested on the scanner.

### 2f. Tm4 earlier protocol checks (28-29 Oct planning)
- Bandwidth/ESP: 25 kHz / ESP 13 chosen over 40 kHz / ESP 11 (+26% SNR per the assistant's model; `FSE_10-28` L123-140). Minimum ESP at 25 kHz = 13 ms, 20 kHz rejected for TE 54.
- Projected b6000 per direction 8.9 (range 7.6-10.0) for the baseline; powder at 24 directions 44 (`FSE_10-29` L556-612). None of these were checked against measured Oct 28 data (none on disk, `FSE_10-29` L442-451).

## 3. Artefacts and problems

| Problem | How diagnosed | Fix | Status |
|---|---|---|---|
| 29 Oct in-vivo "garbled" images, strange non-first-echo amplitudes, timeout | Compared PPL event simulation with the console stream; interpreter reproduces 16 readouts per TR and an all-navigator first TR | Re-parse stream as 16 readouts per TR (tm4 recovered, 300 vols) | Recovered; console-side trigger NOT identified |
| nav_on 2 header adjustment applied twice (views_per_seg 17->16 then ->15; no_views 153->144; gp_init_var scaled by 144/153) | Repo PPL interpreter reproduces tm4 exactly; echo timing of last navigator at echo 16 (0.97 +/- 0.03 vs 1.14 +/- 0.04 for echo 17) | Not fixed in PPL. Advice: reload protocol before nav_on 2 runs; readout-count check added to recon? (proposed, not done) | Open. Cause of the second application (restart/setup pass?) unknown; user asked, answer unknown (`FSE_10-29` L284) |
| Low SNR on 29 Oct (about 5x) | Ruled out: receiver gain 0 (Oct 12: gain 120 vs 0 -> SNR 88.3 vs 89.7); sequence (vendor T1/T2 also 3.6-3.8x low); signal fading (b0 flat over 2 h, 3%); echo-train shape same as Oct 20 | Not identified. Suspects: coil detuning/mismatch, cable, RF calibration, centre frequency, animal/slice position | Did not recur on 3 Nov (cortex b0 124-131 with different settings: nav_on 1, 50 kHz, RX 0, TX -206); cause not recorded (`FSE_11-03` L187-188) |
| Phantom echo 2 at b0 is 1.03 x echo 1, 0.72 x at b>0; b0 about 10% off fit | Phantom echo envelopes | b10/b50 reference proposed; testC designed to test (not run) | Open |
| Δ15 echo-train loss and dorsal/ventral split in testE (g_y dependence) | Raw-view analysis; per-volume b0-vs-imaging echo phase | Recon option `--echo-phase-mode per-volume` (opt-in, default OFF) producing `_pvecho` NIfTI | Largely fixed at b <= 2500; residual at b >= 4000 |
| Δ15 extra phase error hypothesised to be eddy current | Same rows give same phase on 29 Oct and 3 Nov to within 17 deg (inferred) | testB phantom (Δ15 vs Δ40 along x, y, z) designed to test | Not run (user said "Not now" to testB on 3 Nov, `FSE_11-03` L206) |
| 3 Nov recon writes nominal b ("nominal-fallback") when PPL is not found | Sidecar `BMatrixSource` | effective b computed locally | Open in recon |
| v1.84 PPL printf error codes uninformative | 34 print lines rewritten in each PPL (stock and _newrf) via `examples/build_v184_ppl.py`; interpreter events unchanged; longest message 48 chars | Not yet copied to G:\ or recompiled | Open; old PPL hashes kept in validation records (user said "Keep old records", `FSE_10-29` L834) |
| Navigator auto-policy test stale | Policy reads PPL name (`navigator_policy` in `effective_b.py`); test expects ("off","off") | Not changed | Open; newrf cleanup on hold (`FSE_10-29` L1016) |
| MADI on testE: mask too tight (Otsu, 695 voxels) and ratio above 1 at low b | Image inspection | Bounded mask, 1154 voxels | Ratio sensitivity to mask still unresolved |
| Dorsal/ventral split in tm4 maps (29 Oct) | Not analysed | None | Open; likely same family |

What "remains unfixed" (as of 6 Nov): (a) the 29 Oct setup cause; (b) the nav_on 2 double-application trigger (nav_on 1 now used, which avoids the rewrite per assistant statement `FSE_10-29` L449, not independently verified here); (c) residual b >= 4000 split and uncorrected echo-3+ amplitude loss; (d) the Δ15 hardware-vs-sequence question (testB); (e) the new PPL messages not yet on the scanner; (f) effective-b in the scanner recon; (g) the mask sensitivity of the ratio.

## 4. Researcher's goals, frustrations and plans (verbatim, with location)

- 28 Oct, planning: "Today we are going in to do another in-vivo test before the full 'actual' scans start tomorrow." (`FSE_10-28` L5, 2026-10-28T17:15:36.7Z). So the scan schedule was daily; no 28 Oct data are in the transcripts.
- 28 Oct: "I'd just like an update on how robust the post-phase correction is, how multi-slice is looking atm (how much signal do we lose in central slice for a given slice thickness/offset)..." (`FSE_10-28` L5). "ok use 24 directions at a Delta of 40ms, delta 4ms, bandwidth 25khz, esp 13ms" (`FSE_10-28` L163, 17:39:42Z).
- 29 Oct, frustration with SNR: "The SNR is very low and it seems like there is strange amplitudes on none first-echos which i am not sure of why. i'd like you to investigate this issue and any others you spot." (`FSE_10-29` L5, 22:12:42Z). The in-vivo scan "aborted near the end" (same line).
- 29 Oct, cortex only: "i don't wnat to use the full brain SNR as the signal drops too quickly w/ the surface coil" (`FSE_10-29` L299, 22:57:47Z).
- 29 Oct, nav_on 2 question: "Am i understanding correct that the offset issue was caused purly by nav_mode 2 being on and the PPL not properly implementing that mode?" (`FSE_10-29` L225, 22:49:16Z). Follow-up: "does the 2x rewrites mean that the 17th echo was never acquired, and essentially nav_mode 1 was run?" (`FSE_10-29` L397, 23:04:53Z).
- 3 Nov, plan decision: "I would like to stick with etl 16 so maybe not using nav_mode 2 at all and relying entirely on post-phase-correction is a better method." (`FSE_10-29` L446, 2026-11-03T15:01:38Z). Next-scan request: "I can do a water phantom or another test in-vivo scan." Asked for a write-up of eliminated causes and suspects (same line).
- 3 Nov, planning: "the first three scans will be on a water phantom, the rest will be in-vivo... for the final in-vivo scan, use the same TR, slice thickness, single-slice, TE, ect of the main scan from 10-29." "ask questions if you have them" (`FSE_10-29` L847, 16:17:13Z).
- 3 Nov, tooling: "does the recon script have an option to print out the navigator echos? if not can you add this. also remove the t2 plotting..." (`FSE_10-29` L900, 16:27:04Z).
- 3 Nov, park: "oh the newrf PPL files are outdated and can be removed." then "for now, just don't do anything. ill come back to this at a later time." (`FSE_10-29` L973 and L1016, 16:36:26Z and 16:57:13Z).
- 3 Nov, coil: "I'm curious how the MRSolutions 94T small-animal scanner can be used in a dual volume coil, surface coil setup." (`FSE_10-29` L1018). Assistant answer: cross-coil is supported; PIN-diode detune needs checking with MR Solutions (`FSE_10-29` L1064-1066). Not tested.
- 3 Nov, analysis run: "start another agent ... Da is on a water phantom. D and E are both in-vivo rat brains. surface coil for all tests." (`FSE_10-29` L1094, 21:41:08Z).
- 3 Nov, testB: the assistant recommended running phantom testB first; the user replied "Not now" (`FSE_11-03` L205-206, 22:01:53Z).
- 3 Nov, FOV question: "I'd like you to hypothesize on SNRs for different FOVs, resolution, and slice thickness." (`FSE_11-03` L211, 22:01:57Z).
- 4 Nov: "Use subagents of a lower tier for implementation but review its actions and leave major decisions to yourself." (`MADI_11-04` L5, 17:06:37Z). Earlier (29 Oct): "Use subagents of a lower tier when relevent, but try and keep the main investigation or major decisions to this primary model" (`FSE_10-29` L7).
- 4 Nov, recon fix: "don't launch the investigation into the recon but output a prompt for me to manually launch a separate model do this." (`MADI_11-04` L686, 17:32:58Z). Later: "i'd like you to refit this data with MADI and also produce the signal at high Delta over low comparison figure as well. see if you think the new fix worked" (`MADI_11-04` L748, 17:49:41Z).
- 6 Nov, frustration with bookkeeping: "Ok, all the post-processing changes to the acquisitions are getting a bit hard to keep track of. So there is the per-volume nav_mode 1 corrections. there are the readout constant+linear phase offset corrections, and now there is a low Delta correction of some sort." (`FSE_10-29` L1205, 14:26:06Z). Question: "Why do the lower Deltas require some sort of additional correction? would this be resolved by an alternative encoding scheme (bipolar for example)?" (`FSE_10-29` L1208).
- 6 Nov, cross-check: "so correction 2 does not use the navigators but in the test you did where it did, was that essentially the same as correction 1 but with volumes where b>0?" (`FSE_10-29` L1292, 14:42:34Z).
- 6 Nov, SNR table: "output the option A version (aka keep the bandwidth the same)." (`FSE_11-03` L304 in fork `FSE_11-03_21ce2231`, 16:43:22Z).

Scan-planning constraints found:
- Time: no PI or scanner-access constraint appears in these transcripts. The only time figures are the planned durations (1:48-1:52 for the multi-Delta scans; 37:40 for the 100-volume scan; 19:40 for testE) and the assistant's note that 4 hours is a long anaesthesia session (`FSE_10-28` L675, assistant; the user did not comment).
- SNR gate the user accepted: "proceed only if TX is within about 2 dB of -200 and the testD pilot gives cortex SNR >= 100" (`FSE_11-03` L198, assistant recommendation). The 29 Oct recommendation was a 30-s b0 pilot with cortex SNR 80-100 before a 2-h run (`FSE_10-29` L211).
- Next-session checklist (assistant recommendation; the user did not reply to it in the transcript): record centre frequency, TX gain, coil tune/match, coil position; RX 180 was planned but RX 0 was used on 3 Nov (`FSE_10-29` L477-486; `FSE_11-03` L183).

## 5. Rat vs human CDMD abstract (two diffusion times narrowing posteriors)

Abstract (CDMD, 3 T Connectom, human grey matter, as stated in the brief): one Delta relative SD of rho and V 69-101% / 57-130%; three shells over two Delta 21-48% / 16-34%; nine shells 8-17% / 9-15%. Fitted GM values V 0.6-0.9 pL, k_io 35-63 s^-1.

Rat (in-house, FSE-DWI, testE, 3 Nov, MADI as above):

| Arm (testE, relative SD posterior / mean) | rho | V | k_io |
|---|---|---|---|
| D15 only, as-acquired / pvecho | 0.56 / 0.46 | 0.51 / 0.43 | 0.52 / 0.47 |
| D40 only, as-acquired / pvecho | 0.82 / 0.81 | 0.97 / 0.98 | 0.37 / 0.38 |
| Both Delta, as-acquired / pvecho | 0.23 / 0.12 | 0.22 / 0.11 | 0.24 / 0.15 |

Single-Delta rat posteriors are of the same order as the single-Delta human result (rho 69-101%, V 57-130%). The two-Delta rat posterior narrows about 4-8x relative to single Delta (pvecho) and is narrower than the human 3-shell two-Delta result (rho 21-48%, V 16-34%). So the direction of the abstract finding (two diffusion times narrow rho and V) is reproduced; the magnitude is larger in the rat, with three caveats the transcripts raise:
1. The pvecho "both Delta" arm has median n_eff 13.7 and sigma_m 0.0098 (just above the 1.5 x noise threshold, 0.00803), so the posterior sits on very few library entries. The abstract's 2x library was meant to avoid this (`MADI_11-04` L985).
2. The as-acquired "both Delta" arm (which contained the Delta15 artefact) also narrowed (rho .23, V .22), so narrowing is not proof of information: the all-arm fit is strongly prior-shaped where the two arms disagree.
3. Rat mask and class choice changed the medians materially (Otsu mask ratio above 1 at low b; WM-like class 508 -> 120 voxels after the fix). The abstract's audit found that the human gain lies along ln(rho/V); not tested in rat.

Other comparisons:
- Rat k_io (GM-like, as-acquired): 74.6 (D15), 64.2 (D40), 71.3 (all). Human GM k_io 35-63 s^-1. Rat values are of similar magnitude to, or slightly above, the human GM range, and both are far above the MADI II cortical k_io (about 6.6 s^-1, as the abstract states). Agree on magnitude order, disagree slightly on the upper end.
- Rat V (GM-like, as-acquired, D40): 0.681 pL; all-arm pvecho whole-tissue 0.406 pL. Human GM V 0.6-0.9 pL. The rat D40 V agrees; the pooled all-Delta V is lower.
- tm4 (29 Oct, 3 Delta x 4 shells, Rice-corrected): k_io 70.8, rho 1.97, V 0.43 pL, with ratio S40/S15 1.02 -> 0.92 (b1000 -> b6000). Ratio decreasing with b agrees with the abstract's exchange sign; absolute values fall in the same range as testE.
- Ratio direction: abstract's model-free S(Delta long)/S(Delta short) decreases at high b. Rat testE pvecho whole mask: 1.011 -> 0.870; tm4 1.02 -> 0.92. Both decrease with b, with ratios above 1 at low b that the transcripts do not explain.

## 6. Open questions the transcripts leave unresolved

1. What changed between 29 Oct (TX -161, signal 5x low) and 3 Nov (TX -206, signal normal)? No record of coil, tune, match, frequency or cable changes is in the transcripts.
2. Did the 28 Oct in-vivo pilot happen? Its data are not in the transcripts ("The Oct 28 scans aren't on this machine", `FSE_10-28` L442-451).
3. What triggered the second nav_on 2 header adjustment on 29 Oct (restart, setup pass, queued run)? The user asked and the answer is not in the transcripts (`FSE_10-29` L284).
4. Was the tm4 protocol delta 4.6 ms, 5 ms, or other? The MADI fit used 5 ms as the user specified.
5. Is the Δ15 phase error hardware (eddy/pre-emphasis) or sequence (CPMG phase per row)? Requires testB (not run). Consistency across days (17 deg median) is suggestive, not proof.
6. Are the PPL error-message rewrites accepted on the console? Not copied or recompiled.
7. Does the 29 Oct tm4 dorsal/ventral split have the same origin as the 3 Nov testE split? tm4 was not analysed with the per-volume echo-phase correction.
8. Is the residual split at b >= 4000 (0.16 / 0.21 RMS) noise, real Delta dependence, or the uncorrected ~20% echo-3+ amplitude loss?
9. The S40/S15 ratio above 1 at low b with the Otsu mask (1.07-1.09) falls below 1 with the bounded mask (0.98-0.96): which mask is correct for the dim dorsal brain?
10. Effective b: the scanner recon writes nominal b ("nominal-fallback") when it cannot find the PPL. Is the event-model `_pvecho_beff.bval` the right primary, and was it validated? MADI used nominal b throughout.
11. Discrepancy in testE cortex SNR: "b0 mean 133" (`FSE_11-03` L100) vs 124.5 +/- 9.8 (L173). Not reconciled.
12. The 3 Nov plan (phantom testA-C) was not executed; only testDa (a testD copy) was run as the phantom. Why, and whether testA-C remain planned, is not recorded.
13. Cross-coil (volume transmit + surface receive) feasibility and whether `use_pdd` is needed are open; the user has not decided.
14. FOV/matrix SNR projections (6 Nov option A) are unvalidated. The aliasing limits and the 96x96 ETL 16 claim have not been tested on the console.
15. Gradient full scale (600 mT/m) and the claim that 4 h is too long an anaesthesia are assistant statements, not user statements.

## Notes on reliability

- All numbers above are from transcript text. Where the transcript quotes a repo report that I did not open, the number is marked as such or omitted.
- Several sub-agent hand-back summaries are the only source for some pvecho numbers; I did not recompute them.
- Timestamps: the transcript stamps are UTC (`Z`); user local time is not given.
