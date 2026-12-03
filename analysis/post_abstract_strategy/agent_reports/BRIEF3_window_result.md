# Brief 3 (12 Nov 2026, afternoon): the window-tracking result. Read BRIEF.md and BRIEF2_state_of_evidence.md first.

Repository root: C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI
Probe scripts: analysis\post_abstract_strategy\probes\   (pas.py = shared helpers: class Lib, profile_chi2, posterior_moments)
Working outputs: analysis\post_abstract_strategy\work\   (logs, CSVs, extracted libraries `lib_*_allb_rhoV2x.npz`, prepared maps)
Run scripts from the repository root with `PYTHONUTF8=1 python <script> ...`. Python has numpy, scipy, pandas, nibabel, dipy.
Rules: never modify anything outside analysis\post_abstract_strategy\ ; never delete data; report numbers exactly as printed;
say plainly when something failed or could not be checked; do not interpret beyond what is asked.

## What was done
- Public Connectome 2.0 data (OpenNeuro ds007739, CC0; 2 subjects; magnitude, raw; delta 6 ms, Delta 13 and 30 ms; TE 53 ms)
  use EXACTLY the same b-values as CDMD (delta 8 ms, Delta 19 and 49 ms; TE 77 ms). Effective diffusion times t = Delta - delta/3:
  C2 11.0 and 28.0 ms; CDMD 16.3 and 46.3 ms.
- Both datasets were put through one magnitude pipeline (per-volume noise from the odd/even split of the b = 50 shell,
  second-moment noise-floor correction sqrt(<M^2> - 2 sigma^2), and one grey-matter-like voxel rule:
  0.55 <= -ln S(short Delta, b1500)/1.5 <= 0.95 and 0.04 < S(short Delta, b4750) < 0.115), then fitted with a protocol-matched
  permeable-cell library on nine shells (short Delta: b 1500, 2400, 3450, 4750, 6000; long Delta: b 2300, 4250, 6750, 9850).
- A decision rule was written BEFORE fitting (work\WINDOW_TEST_PREREGISTRATION.md): "tissue property" predicts
  V(C2)/V(CDMD) = 1 and k_io ratio = 1; "pure window tracking" predicts V ratio 0.51 and k_io ratio 1.57; simulated
  contaminants (10-20% non-exchanging sticks, 2% dot, amplitude error, wrong D0, size mixture) give V ratio 0.73-1.17 and
  k_io ratio 0.75-1.18. Rule: V ratio < 0.65 AND k_io ratio > 1.3 => tracking beyond the contaminants.

## Results (work\window_test.log, work\time_dependence.log, work\cdmd_between_subject_spread.log)
- CDMD sub-002, class median, magnitude pipeline: k_io 45 s^-1, rho 1.06e6/uL, V 0.754 pL, v_i 0.80 (real-valued data, same
  voxels: 45, 1.00, 0.815, 0.82). Across all 14 CDMD subjects (real-valued): V 0.754 +- 0.033 pL (range 0.70-0.82),
  k_io 50 +- 5 (45-60); class-median signals vary 2-5% between subjects.
- C2 sub-02: k_io 70, rho 1.93, V 0.402, v_i 0.78. C2 sub-03: k_io 90, rho 2.28, V 0.372, v_i 0.85.
- Ratios C2/CDMD across both subjects, three noise corrections, amplitude fixed or free, class-median / voxel-MAP /
  voxel-posterior-mean summaries: V 0.46-0.58, k_io 1.46-2.25, rho 1.73-2.54, v_i about equal.
- Model-free (class medians, same b): signal at b = 4250 is 0.106 (t = 11 ms, C2), 0.103 (16.3, CDMD), 0.091 (28, C2),
  0.090 (46.3, CDMD); at b = 2400: 0.2025, 0.2016, 0.1951, 0.1958. Power-law exponent nu in S ~ t^-nu: ~0.03 at b 2400,
  0.12-0.16 at b 4250, 0.06-0.17 at b 6000.
- The permeable-cell library at the CDMD-fitted cell predicts, at b = 4250, S = 0.074 / 0.106 / 0.105 / 0.094 at
  t = 11 / 16.3 / 28 / 46.3 ms (a 44% rise from 11 to 16.3 ms, from restriction), and misses the measured C2 short-Delta
  shells by about +3 sigma_m at every b (chi2 47 versus 0.8 for C2's own fit).
- One library entry for all 18 shells (four diffusion times): chi2 19-20 in sigma_m units versus 2.6 for separate fits; the
  compromise entry is k_io 60, V 0.51 pL; residuals are structured (+-1 to 1.7 sigma_m).
- b-value scale check: CSF apparent diffusivity is 3.18-3.20 um^2/ms in CDMD and 3.12-3.18 in eroded C2 ventricles.
- Known confounds not removed: different scanner and subjects, TE 53 vs 77 ms, C2 data are raw (no eddy-current or
  distortion correction) and magnitude, CDMD data are preprocessed.
