# Sources for RESULTS_A_draft.md

Repository root: `C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI`. All paths below are relative to that root. Abbreviations: `abs` = `analysis/post_abstract_strategy/sources/abstract_downloads_modified_10-28.txt` (submitted abstract text); `FIND` = `analysis/two_delta_hypotheses/FINDINGS.md`; `memo` = `docs/post_abstract_strategy_2026-11-12.md`; `X2` = `analysis/post_abstract_strategy/agent_reports/X2_one_subject_digest.md`; `log` = `analysis/post_abstract_strategy/work/one_subject/run_sub-002.log`; `audit` = `analysis/cdmd_cohort/abstract/audit/`.

Match types: exact (same value and rounding as source); rounded (source rounds to the number shown); derived (arithmetic shown in the row); reworded (the audit's approved wording).

| Tag | Number as written | File | Line or locator | n and summary | Match |
|---|---|---|---|---|---|
| A1 | GM S(Δ49)/S(Δ19) at b 2300: 0.96–0.97 | abs | line 23 | 14 subjects; summary not stated in abstract. Audit: PCHIP region-mean 0.956–0.969 (`audit/AUDIT_REPORT.md` line 199) | rounded; RE-AUDIT |
| A2 | GM S(Δ49)/S(Δ19) at b 4250: 0.88–0.92 | abs | line 23 | as A1. Audit: 0.876–0.917 (`audit/AUDIT_REPORT.md` line 200) | rounded; RE-AUDIT |
| A3 | WM ratio: 0.99–1.00 | abs | line 23 | as A1. Audit: 0.999 (b 2300), 0.994 (b 4250) (`audit/AUDIT_REPORT.md` line 57) | reworded per audit; RE-AUDIT |
| A4 | Posterior SD/mean of ρ (%): Δ19(3) 81, Δ19(5) 73, Δ49(3) 96, Δ49(4) 86, Mixed A 41, Mixed B 41, All 9 13 | `analysis/cdmd_cohort/abstract/table1_relsd_rhoV2x.csv` | line 12 (section B, ρ) | median over 5 GM regions × 14 subjects | exact; RE-AUDIT |
| A5 | Posterior SD/mean of V (%): 62, 62, 115, 110, 29, 26, 13 | same file | line 13 (section B, V) | as A4 | exact; RE-AUDIT |
| A6 | Posterior SD/mean of k_io (%): 50, 44, 43, 30, 36, 38, 20 | same file | line 11 (section B, k_io) | as A4 | exact; RE-AUDIT |
| A7 | wCV of ρ (%): 2.4, 3.8, 1.0, 1.5, 4.8, 2.9, 4.6 | same file | line 15 (section C, ρ) | median over 5 GM regions; 7 test–retest pairs | exact; RE-AUDIT |
| A8 | wCV of V (%): 3.0, 4.2, 1.7, 5.7, 3.1, 2.5, 3.4 | same file | line 16 (section C, V) | as A7 | exact; RE-AUDIT |
| A9 | wCV of k_io (%): 1.0, 3.0, 2.4, 1.7, 4.2, 2.8, 5.1 | same file | line 14 (section C, k_io) | as A7 | exact; RE-AUDIT |
| A10 | Single-Δ SD/mean: ρ 69–101% across regions; V 57–130%. Mixed ρ 21–48%, V 16–34%; nine shells ρ 8–17%, V 9–15% | abs | line 23 | range over regions (abstract); 14 subjects | rounded (FIND line 10 gives ρ 68–102%; see draft disagreement 1); RE-AUDIT |
| A12 | Δ19 k_io 1.6–2.0 × nine-shell value (putamen, hippocampus, cerebellar cortex) | abs | line 23 | 14 subjects; abstract summary not stated. Estimator-bias reading: FIND lines 29, 166–168 | rounded; RE-AUDIT |
| A14 | Single-Δ ρ 1.0–2.9 × nine-shell value | `analysis/cdmd_cohort/abstract/audit/audit_values.csv` | line 170 (D1_ratiomed: ratio of cohort medians, 5 regions) | 14 subjects; median over subjects of regional medians | rounded (audit gives 0.9904–2.89); RE-AUDIT |
| A16 | Profile-likelihood 95% ρ sets (decades), lo–hi over 5 GM regions. Δ19(3) 1.21–1.46; Δ19(5) 1.15–1.40; Δ49(3) 1.71–2.00; Δ49(4) 1.45–1.98; Mixed A 0.26–0.51; Mixed B 0.26–0.59; All 9 0.12–0.23 | `analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv` | rows 3, 24, 45, 66, 87, 108, 129; lo/hi columns (cols 8–9) | per region; σ_m; χ² 3.84 (FIND line 73–75) | rounded (CSV lo/hi); the regional n not stated in CSV; pre-refit |
| A17 | V sets (decades): Δ19(3) 1.19–1.55; Δ19(5) 1.11–1.43; Δ49(3) 1.67–2.22; Δ49(4) 1.45–2.19; Mixed A 0.27–0.53; Mixed B 0.24–0.51; All 9 0.10–0.21 | same file | rows 4, 25, 46, 67, 88, 109, 130; lo/hi | as A16 | rounded; pre-refit |
| A18 | Posterior/prior SD of ln(ρ/V): Δ19(3) 0.34–0.37; Δ19(5) 0.31–0.35; Δ49(3) 0.50–0.61; Δ49(4) 0.44–0.58; Mixed A 0.09–0.16; Mixed B 0.09–0.18; All 9 0.04–0.08 | `analysis/two_delta_hypotheses/outputs/a1_coordinates.csv` | rows 12, 53, 94, 135, 176, 217, 258; lo/hi | per region; 14 subjects per memo | rounded (FIND line 110 gives mixed 0.09–0.19: draft disagreement 4); pre-refit |
| A19 | Posterior/prior SD of ln v_i: single-Δ 0.32–0.69; mixed 0.30–0.76 | a1_coordinates.csv | rows 11, 52, 93, 134 (single); 175, 216 (mixed); lo/hi | per region | rounded; FIND line 27 gives the same range |
| A20 | Relative SD of v_i: single-Δ 8–17%; nine shells 5–8% | a1_coordinates.csv | rows 5, 46, 87, 128 (single); 251 (A8_all) | per region | rounded; FIND lines 112–113 |
| A21 | 90% interval of log10 ρ, single-Δ: 0.9–1.7 decades | a1_coordinates.csv | rows 16, 57, 98, 139 (`ci90_log10_rho`) | per region; computed min/max 0.88–1.69 | rounded (FIND line 116); prior 2.7 decades not located (see draft) |
| A22 | Calibrated mixed/single advantage ~6–9× | FIND | lines 26 and 98–100, 145 | 40 on-grid truths × 150 replicates; simulation | exact as stated in FIND; simulation output not rechecked |
| A23 | Short-TE Δ19 bonus leaves mixed advantage 3.6–4.3× (assumed TE gain σ ÷ 1.26–1.43) | FIND | lines 30 and 176–177 | simulation; equal-volume ranking unchanged | exact as stated in FIND; `analysis/two_delta_hypotheses/outputs/c1_cost_summary.csv` not rechecked |
| A24 | Posterior SD/mean of ρ, sub-002, σ_m: Δ19(3) 0.804/0.806/0.892; Δ49(3) 0.961/0.963/1.164; Mixed A 0.371/0.507/0.697; Mixed B 0.372/0.415/0.626; Δ19(5) 0.721/0.725/0.844; Δ49(4) 0.845/0.849/1.023; Mixed(4) 0.194/0.245/0.344; Mixed(5a) 0.193/0.242/0.338; Mixed(5b) 0.171/0.221/0.284; All 9 0.126/0.182/0.238 (T0/T1/T2) | `log` section D; `X2` | X2 lines 63–72; memo lines 900–908 | 600 GM voxels, one subject, median over voxels | rounded to 2 dp (draft Table 3); X2 states all 240 log values match the CSV medians |
| A25 | Posterior SD/mean of V, sub-002, σ_m: Δ19(3) 0.628/0.632/0.788; Δ49(3) 1.104/1.112/1.235; Mixed A 0.266/0.297/0.458; Mixed B 0.236/0.241/0.391; Δ19(5) 0.630/0.637/0.786; Δ49(4) 1.048/1.057/1.171; Mixed(4) 0.222/0.236/0.339; Mixed(5a) 0.190/0.192/0.334; Mixed(5b) 0.151/0.166/0.313; All 9 0.122/0.131/0.304 | same | X2 lines 63–72; memo lines 900–908 | as A24 | rounded to 2 dp; memo table matches on checked cells |
| A26 | Single/mixed ratio at 3 shells, ρ: 2.38 / 1.92 / 1.55 (T0/T1/T2); V: 3.44 / 3.24 / 2.38; smallest 1.55. Thermal+disc ρ 2.79–7.78; V 2.45–6.92 | X2 | lines 93–104 (ratio table), line 106 | 600 voxels, sub-002 | exact (X2 computed from unrounded CSV medians); memo's 1.6 is rounding of 1.55 |
| A27 | Diffusivity scale α posterior mean: 0.752–0.823 (σ_m, T2) and 0.740–0.816 (thermal+disc, T2); posterior SD: 0.173–0.193 (σ_m), 0.165–0.191 (thermal+disc) | `log` | lines 164–168 (σ_m, T2); lines 179–183 (thermal+disc, T2) | 600 voxels, sub-002; region-level values | derived range over both likelihoods; memo §12.1 lines 915–917 gives 0.74–0.82 and 0.17–0.19 |
| A29 | CSF apparent diffusivity 3.18 (Δ19) and 3.20 µm²/ms (Δ49) | `log` | lines 4–5 (section A); X2 line 17 | 186 CSF voxels per Δ (log) | exact |
| A30 | Fixed misfit tolerance σ_m = 0.0109 (0.010934 in the code value) | FIND | line 28 (σ_m = 0.0109); X2 line 37 (0.010934) | model fixed for all protocols | exact (X2); abstract gives 0.011 (rounded) |
| A31 | Measured full-average noise: 0.0039–0.0048 (64 directions), 0.0065–0.0071 (32 directions), RMS 0.0050 | FIND | lines 123–124 | odd/even splits, per session; n subjects not stated in FIND [TO VERIFY] | rounded (FIND) |
| A32 | σ_m is 2.2 × measured noise | FIND; derived | line 28, 124–125; derived: 0.010934 ÷ 0.0050 = 2.19 | as A31 | rounded (derived 2.19) |
| A33 | Nine-shell χ²_min 18–37 (σ_m); cortex 23.6 | FIND | line 33 | n not stated in FIND [TO VERIFY]. Cortex 23.6 also appears in memo §4.3 table (probe a, 3 subjects, 600 voxels each), which may be a different run [TO VERIFY] | exact as stated in FIND |
| A34 | Thermal SD of shell average 0.0038–0.0062; replicable residual SD 0.0031–0.0138 (0.74–2.97 × thermal); largest at Δ19 b 1500 (0.0138, 2.23 ×) and Δ49 b 9850 (0.0113, 2.97 ×) | X2 | lines 24, 33–34 (log values), 39–51 (table), 51 (range) | sub-002, 600 GM voxels | exact for the per-shell values (X2 table); the 0.74–2.97 ratio is discrepancy SD ÷ thermal SD, computed by X2 and matches the log's per-shell values |
| A35 | Median nine-shell χ² at thermal noise 30.8; regional 19.8–43.7 (cortex 20.0, caudate 41.1, putamen 43.7, hippocampus 35.6, cerebellar 19.8) | `log` | line 11 (section C) | sub-002, 600 voxels; median over voxels | exact |
| A36 | Δ19 five-shell χ² 4.4 on 2 dof; Δ49 four-shell χ² 6.6 on 1 dof (both "rejected") | FIND | line 34 | scope: χ² at measured noise; per-region not stated | exact as stated; p-values derived (≈0.11 and ≈0.01); the Δ19 call is disputed (draft disagreement 5) |
| A38 | Δ19 block below Δ49 block in 14/14 subjects, 0.08–0.30 σ_m; difference driven by Δ49 b 9850 | FIND | lines 155–157 | 14 subjects, 5 GM regions | exact as stated in FIND |
| A39 | Library S(Δ49)/S(Δ19) at b 4250 with k_io = 0 is 2.01 (node ρ 1.12, V 0.82; memo writes 2.0) | `agent_reports/R3_cdmd_side_analyses.md` | line 35 (cites `outputs/crossmodel.md` lines 9–41, not opened) | fixed GM library node; no data | exact as in R3; memo §0 line 85 gives 2.0 (rounded) |
| A40 | Predicted ratio 1.0 at k_io ≈ 50 s⁻¹ and 0.90 at k_io ≈ 62 s⁻¹ (GM node) | R3 | line 35 | model curve; no data | exact as in R3 |
| A41 | Remaining rate 12 s⁻¹ | derived | 62 − 50 from A40; memo §0 line 86 says "about 12" | model | derived |
| A42 | About 80% of fitted k_io offsets restriction | derived; memo §0 line 87 | 50 ÷ 62 = 0.81 | model | derived (memo says "about 80%") |
| A43 | Δ19-only and Δ49-only k_io conditional on nine-shell geometry: ratio 1.002–1.011 and 0.993–1.001 | FIND | line 149 (and lines 150–151) | 14 subjects, 5 regions (per FIND); computed | exact as stated in FIND; "within 0.2–1.1% and 0.1–0.7%" derived from it |
| A44 | Simulated Δ19 posterior-mean overshoot of true k_io +20–24 s⁻¹; Δ49 +0.6–1.0 | FIND | lines 165–166 | model-generated data; number of replicates not stated in FIND | exact as stated in FIND |

## Tags defined but not used in the draft

A11, A13, A15, A28 and A37 were not used and are omitted. A13 would be the Δ49/mixed k_io range 0.85–1.38 in the abstract (audit gives 0.88–1.35 as ratio of means; `audit/AUDIT_REPORT.md` line 67).

## Notes on the RE-AUDIT count

The draft contains 17 `[RE-AUDIT]` tags. The Table 1 cells in section 3.2 (42 numbers from A4–A9) carry one tag in the caption, not one per cell. Abstract-text numbers in the prose carry an individual tag (A1, A2, A3, A10, A12, A14, and the repeated uses of A2 in section 3.6).
