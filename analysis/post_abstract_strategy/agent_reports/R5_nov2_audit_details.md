# R5: supporting detail from the 2 Nov 2026 post-submission audit

Read-only. Repository root: `C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI`.
Audit directory: `analysis\two_delta_hypotheses\` (abbreviated TDH below). Derived numbers are marked "computed here" and come from re-reading the CSVs with pandas; they are not stored in the repository.

---

## 1. LOG.md as a table

"Expected" was written before each analysis ran (LOG header). "Right?" is my reading of the LOG's own Got column.

| ID | Analysis (script) | Expectation written beforehand | Result (LOG "Got") | Was the expectation right? |
|---|---|---|---|---|
| 0a | Prior moments (`s0_spec.py`) | CVs k_io 57.7%, rho ~157%, V ~163-164%; v_i CV 24-25%, mean 0.70; 164 vs 162.9 gap from masked-midpoint quadrature | Matches. Implemented prior k_io 57.80%, rho 156.96%, V 163.57%, v_i 24.48% (mean 0.695). Continuous uniform 156.87 / 163.36 / 24.51%. The 162.9% in the blind report assumed an explicit V <= 92 pL bound that the code does not have (implicit bound 99 pL) | Right |
| 0b | Jacobian weights (`s0_spec.py`) | Weights rho*V*dlnrho*dlnV*dk; 2x interpolation preserves measure (~0.2%) | Matches. Counting measure would give k_io mean 41 vs 65. Fine-library total weight within 0.02% of coarse | Right |
| 0c | Units of v_i (`s0_spec.py`) | 1e-6 applied once in stored `vis`; filter uses realised v_i | Matches (4e-16). 51 interpolated entries drop out by realised v_i | Right |
| 0d | Protocol pairs (`s0_spec.py`) | Pairs (8,19) and (8,49); 7 of 9 b-values interpolated | Matches. (8,19) = universal pair 382, (8,49) = pair 412; b 1500, 6000 on-grid, rest PCHIP in log b | Right |
| 0e | Error budget (`s0_spec.py`) | 2e6 walkers per entry (not 1.2e7); MC SE ~1-3e-4; interpolation error median ~0.07 sigma_m, heavy tail | Walkers as expected. MC SE median 3.1e-4 = 0.03 sigma_m. b-interp p99 <= 0.16 sigma_m. Rho/V interpolation LOO at 2x spacing: median 0.07 sigma_m, 99th pct 4.6 sigma_m in GM box. Refinement made posteriors wider | Right (interpolation tail as stated; production-spacing error still unmeasured) |
| A1 | Single-Delta shape (`s1_tier1.py`, `s1b_summarize.py`) | Single-Delta tight in v_i (SD/mean <= 5%), loose along hyperbola; tightest eigvector perpendicular to hyperbola; S_V better constrained than rho or V | Partly. Tightest direction ln(rho V) (cos 0.97-0.99). v_i not tight at single Delta (SD/mean 8-17%); 3-shell mixing does not improve it. Entire 3-shell gain along ln(rho/V): posterior/prior SD 0.31-0.61 -> 0.09-0.19. Single-Delta not prior-like (rho 90% CI 0.9-1.7 decades vs prior 2.7). S_V SD/mean 22-33% single, 9-18% mixed, 4-7% nine | Partly wrong: v_i expectation failed; hyperbola/eigvector and S_V parts held |
| A2 | Prior-free sets (same) | Prior-free rho/V sets span >= 1 decade single, shrink several-fold at two Delta | Matches. Profile-likelihood 95% rho sets: 1.15-2.0 decades single, 0.26-0.59 mixed, 0.12-0.23 nine | Right |
| A5 | Conditioning on nine-shell k_io (same) | Narrows rho, V substantially, not fully to two-Delta widths | Delta-dependent. Delta19: rho SD/mean 68-86% -> 10-18% (at or below mixed). Delta49: 94-102% -> 41-65%. k_io given v_i barely narrows | Partly: held for Delta49, not for Delta19 (it beat mixed) |
| A4 | Delta consistency (`s4_delta_consistency.py`, `s4b_geometry_compat.py`) | Non-overlapping k_io sets for Delta19-only and Delta49-only in putamen/hippocampus/cerebellar cortex; residuals of opposite sign by Delta block | Not as expected. Conditional k_io equal to nine-shell within 0.5-2%. 90% sets overlap 97-99% of voxels, 100% of region means. Residuals structured in b (positive at 1500 and 9850, negative 3450-4750); Delta19 block < Delta49 block in 14/14 subjects per region | Wrong. Times agree on rate; misfit is b-shaped |
| A3 | Retest calibration (`s3_calibration.py`) | Retest spread of posterior mean << posterior SD; sigma_m ~1.6x thermal noise | Stronger than expected. Measured full-average noise 0.0039-0.0048 (64-dir), 0.0065-0.0071 (32-dir), RMS 0.0050, so sigma_m = 2.2x noise; uniform sigma_m misweights 32- vs 64-dir shells by 2x in variance. Split-retest / posterior variance 0.005-0.20 vs identity 0.67-0.996 | Partly. Direction of expectation right; magnitude (1.6x) wrong (2.2x) |
| B1-lite | Scaling collapse (`s8_scaling_collapse.py`) | Collapse within MC | Holds in GM range: median abs(dS) 0.05 sigma_m (~MC SE). Fails only at V ~0.1 pL, v_i ~0.9 (up to 3 sigma_m). Wrong-scaling controls 1.5-2.5 sigma_m | Right |
| B2 | Cumulants (`s5_cumulants.py`) | 2-3 cumulant-like numbers per Delta over b >= 1500; K differs by <= 10% between Delta | Library: 2 components > sigma_m, third 0.5-0.7 sigma_m; nine shells 4 > sigma_m. Data: D49/D19 0.94-0.99, K49/K19 0.80-0.92 (one variant 0.96); K falls in 13-14/14 subjects. K falling implies t_peak < sqrt(16.3*46.3) ~ 27 ms | Partly. Counting of components right; K-difference bound (<= 10%) wrong in the 3-of-4 variants that drop 8-21% (see section 3 for subject-count check) |
| C2 | Collisions (`s6_collisions.py`) | Collisions common at single Delta; rarer at two | Matches. Every arm's largest component spans the whole library (chaining). Direct-neighbour rho span (GM box): single 1.4-1.9 decades, mixed 0.38-0.62, nine 0.33. Voxel rho width tracks local collision span | Right |
| B6 (new) | Stick probe (`s9_stick_probe.py`, 3 subjects) | Not pre-registered (added after A4) | Stick f 5-15% lowers nine-shell chi2 by 5-12 in deep GM / cerebellum, 0 in cortex; Delta49 b 9850 excess persists (+2 sigma). Single-Delta V shifts 1.3-23x; nine-shell rho, V <= 1.2x | Not applicable (no prior expectation) |
| C3 (MADI) | Held-out Delta (`s10_heldout_delta.py`) | Not pre-registered | Held-out-Delta chi2 115-354 vs own-fit 2-9 vs nine-shell-on-these 6-23 | Not applicable. Read as degeneracy, not inconsistency |
| C1 | Cost re-costing (`s7_cost.py`, 40 truths x 150) | Advantage shrinks under honest cost | Opposite. Calibrated likelihood + measured noise: rho SD/mean single 62-94%, mixed 10-12%, nine 5.7%. Equal volume: no change. Short-TE Delta19 (sigma / 1.26-1.43): Delta19-5 43-52%, mixed unchanged | Wrong (advantage did not shrink) |


---

## 2. SPEC_FROZEN.md (exact values)

Source: `analysis\two_delta_hypotheses\SPEC_FROZEN.md`, lines 8-63. Tags as in that file.

**Acquired shells (b s/mm^2, directions) [data]**
- Delta 19 ms: 50 (32), 350 (32), 800 (32), 1500 (32), 2400 (64), 3450 (64), 4750 (64), 6000 (64).
- Delta 49 ms: 200 (32), 950 (32), 2300 (32), 4250 (64), 6750 (64), 9850 (64), 13500 (64), 17800 (64).
- Volumes: 384 Delta19 volumes, 416 Delta49, 50 b0 (SPEC line 30).
- Shells that are b0 = 50 are the b0 set, all of which normalise both Deltas (TE identical, 77 ms).

**Fitted shells (nine) [data]**
- Delta 19: 1500, 2400, 3450, 4750, 6000.
- Delta 49: 2300, 4250, 6750, 9850.
- Excluded: 50, 350, 800 (Delta19), 200, 950 (Delta49), 13500 and 17800 (Delta49; library b <= 12,000).

**Gradient amplitude [computed]** (for the fitted shells): Delta19 142, 179, 215, 252, 283 mT/m; Delta49 104, 142, 178, 216 mT/m; excluded 13500 / 17800 need 252 / 290 mT/m.

**Protocols [code]**
- A1 Delta19 {2400, 4750, 6000}; A6 Delta19 all five; A2 Delta49 {2300, 4250, 6750}; A7 Delta49 all four; A3 mixed {Delta19 2400, 6000; Delta49 4250}; A4 mixed {Delta49 2300, 6750; Delta19 4750}; A8 all nine.
- Volumes: A1 192, A2 160 (2300 has 32 directions), A3 192, A4 160.

**Direction counts per shell**: as in the acquired-shell list above (32 or 64).

**Likelihood form [code]**: Gaussian, i.i.d. across shells, fixed sigma_m = 0.010934 for every shell, protocol, region and subject. Residual on linear normalised signal. S0 is the mean of all 50 b0 volumes. Shell averaging: arithmetic mean over directions per (Delta, b), divided by the all-b0 mean (`scripts/prepare_cdmd_inputs.py`).

**sigma_m derivation [data]**: sub-001 part-real median tissue MAP residual of the nine-shell fit, sqrt(RSS/6). Source: `analysis\cdmd_cohort\...\cdmd_delta_comparison\outputs\sigma_m_decision.json` (path as cited in SPEC_FROZEN line 47). Measured thermal noise for comparison (LOG A3, [data]): 0.0039-0.0048 (64-dir shells), 0.0065-0.0071 (32-dir), RMS over nine shells 0.0050.

**Prior bounds and grid [data, code]**
- rho: 64 log-spaced nodes, 1e4 to 1e7 cells/uL (coarse). Fine library: 127 log nodes.
- V: 64 log-spaced nodes, 0.01 to 200 pL (coarse). Fine library: 127 nodes.
- k_io: 0 to 30 s^-1 in steps of 1, then 35 to 130 in steps of 5 (51 nodes). Unchanged in the fine library.
- v_i constraint: 0.40 <= v_i <= 0.99, with v_i = 1e-6 * rho[cells/uL] * V[pL], applied to realised v_i of each entry. Implicit V range 0.04-99 pL.
- Grid spacing (computed here from the node counts above): coarse rho step 0.048 decades (x1.12); coarse V step 0.068 decades (x1.17); fine rho step 0.024 decades (x1.06); fine V step 0.034 decades (x1.08).
- Prior: per-entry midpoint quadrature weight rho*V*dlnrho*dlnV*dk (endpoint cells half-width). Uniform in physical (k_io, rho, V) on the support. Nodes are kept or dropped whole at the v_i band edge.

**Prior moments (implemented, fine library) [computed]**: k_io mean 65.0, CV 57.80%; rho mean 1.443e6/uL, CV 156.96%; V mean 10.10 pL, CV 163.57%; v_i mean 0.695, CV 24.48%.

**Library build [data]**
- Fitted library: `data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz`, 74,664 cellular entries (+1 free-water atom, unused), 74,613 pass the candidate filter.
- Parent: `madi_cdmd_d8_D19-49.npz`, 18,819 cellular entries, extracted from `madi_dense_universal_remediated.npz` (15.2 GB, 1,245 (delta, Delta) pairs x 25 b).
- Walkers: 40 ensembles x 50,000 = 2e6 walkers per entry; 6e6 axis-walks.
- Monte Carlo SE: median 3.1e-4 (0.028 sigma_m), max 1.06e-3 (Delta49, b 1500).
- Physics: contracted shifted-Voronoi cells, D0 = 3 um^2/ms inside and outside, finite-pulse phase, T_max 128 ms, t_s = 1 us.
- Waveform: monopolar PGSE, b = (gamma G delta)^2 (Delta - delta/3), gamma = 2.675222e8 rad s^-1 T^-1 (`madi/signal.py`).
- Simulated b columns: SPEC says only b = 0, 1500 and 6000 are simulated columns; other fitted b-values are PCHIP in log S (SPEC line 34 says "from the 500-spaced grid"). The SPEC does not state the full simulated b grid; this is flagged as unclear.
- b-interpolation error: LOO at a 1000 gap, p99 0.16 sigma_m at b 2000 (Delta19); <= 0.06 sigma_m for b >= 2500. b 2300 and 2400 lie below the validated window.

**Interpolation (the 2x fine library) [data]**: per-k_io Clough-Tocher C1 cubic of log S in (log V, log(1 - v_i)); thin-plate RBF for 1,173 entries outside the hull. Weights recomputed at the finer spacing. LOO at twice production spacing, GM box: median 0.068 sigma_m, 95th 0.55, 99th 4.6, 2.9% > 1 sigma_m. Not measured at production spacing (expected ~4x smaller per SPEC; unverified).

**Posterior [code]**: exact enumeration over all candidate entries; log-weights stabilised by row max; per-voxel posterior mean and SD. Derived v_i = posterior mean of rho*V. Reproduction matches stored abstract fits to <= 2e-15 relative.

**Voxel sample and aggregation [code]**: 14 subjects x 5 GM regions x 120 voxels = 8,400 voxels x 7 protocols. Abstract aggregation: per subject x region median, then median over 14 subjects.

**Inclusion mask [code]**: brain mask AND b0 > 0 AND ADC(b 0-1500, Delta19) <= 1.5 um^2/ms. Regions from FreeSurfer aparc+aseg in DWI space.

**Subjects [data]**: sub-001..014 ses-01 part-real; rescans sub-001..007 ses-02.

---

## 3. Cumulant results (B2)

Files: `analysis\two_delta_hypotheses\outputs\b2_cumulants.csv` (561 lines; columns `sub, region, Delta, variant, order, n_shells, exactly_determined, D, K, c3, D_bootsd, K_bootsd, c3_bootsd, n_vox, n_vox_valid, vox_D_median, vox_K_median, vox_K_q25, vox_K_q75, vox_c3_median`). Also `b2_cumulant_ratios.csv`, `b2_cumulant_fit_residuals.csv`, `b2_library_pca.csv`. Script: `analysis\two_delta_hypotheses\s5_cumulants.py`.

Variant definitions (from `s5_cumulants.py` lines 5-10, 35-38):
- dki2500: ln S = -bD + (bD)^2 K/6, 300 <= b <= 2500. Delta19 shells 350, 800, 1500, 2400; Delta49 shells 950, 2300.
- dki3500: same model, 300 <= b <= 3500. Adds Delta19 b 3450.
- cum3: ln S = -c1 b + c2 b^2/2 - c3 b^3/6, 300 <= b <= 6750. Delta19 7 shells (350 to 6000); Delta49 4 shells (950, 2300, 4250, 6750).
- abs2: two-term model on the abstract's own shells. Delta19 1500 to 6000; Delta49 2300 to 9850.

Important caveat: under dki2500 and dki3500 the Delta49 fit has 2 shells for 2 parameters (exactly determined, `exactly_determined = True`), so its D and K carry no residual degrees of freedom. The CSV stores `n_shells` and `exactly_determined` but not the shell list per row; the list above is taken from the script.

**Apparent diffusivity D and kurtosis K, Delta 19 vs 49, variant dki2500 (medians over 14 subjects of subject-level fits; computed here with pandas from the CSV, labelled as such):**

| Region | D19 | D49 | K19 | K49 |
|---|---|---|---|---|
| caudate | 0.870 | 0.874 | 0.637 | 0.599 |
| cerebellar_cortex | 0.927 | 0.880 | 1.064 | 0.948 |
| cortical_GM | 0.944 | 0.920 | 0.702 | 0.616 |
| hippocampus | 1.112 | 1.040 | 0.767 | 0.647 |
| putamen | 0.870 | 0.830 | 0.735 | 0.655 |

Units: D in um^2/ms, K dimensionless. Bootstrap SDs per subject are in `D_bootsd`/`K_bootsd` (e.g. cortex Delta19 K_bootsd 0.027, Delta49 0.021).

**Per-subject ratios D49/D19 and K49/K19 [computed here]**

| Variant | Region | n | D49/D19 median | K49/K19 median | Subjects with K49 < K19 |
|---|---|---|---|---|---|
| dki2500 | caudate | 14 | 1.005 | 0.920 | 9/14 |
| dki2500 | cerebellar_cortex | 14 | 0.946 | 0.896 | 14/14 |
| dki2500 | cortical_GM | 14 | 0.969 | 0.866 | 13/14 |
| dki2500 | hippocampus | 14 | 0.936 | 0.838 | 14/14 |
| dki2500 | putamen | 14 | 0.973 | 0.914 | 12/14 |
| dki3500 | caudate | 14 | 1.010 | 0.986 | 7/14 |
| dki3500 | cerebellar_cortex | 14 | 0.999 | 1.040 | 1/14 |
| dki3500 | cortical_GM | 14 | 0.990 | 0.955 | 12/14 |
| dki3500 | hippocampus | 14 | 0.959 | 0.931 | 14/14 |
| dki3500 | putamen | 14 | 0.994 | 0.960 | 10/14 |
| cum3 | caudate | 14 | 0.999 | 0.859 | 12/14 |
| cum3 | cerebellar_cortex | 14 | 0.939 | 0.852 | 14/14 |
| cum3 | cortical_GM | 14 | 0.959 | 0.806 | 13/14 |
| cum3 | hippocampus | 14 | 0.929 | 0.792 | 14/14 |
| cum3 | putamen | 14 | 0.964 | 0.841 | 12/14 |
| abs2 | caudate | 14 | 0.971 | 0.834 | 14/14 |
| abs2 | cerebellar_cortex | 14 | 0.898 | 0.791 | 14/14 |
| abs2 | cortical_GM | 14 | 0.956 | 0.834 | 14/14 |
| abs2 | hippocampus | 14 | 0.916 | 0.813 | 14/14 |
| abs2 | putamen | 14 | 0.945 | 0.833 | 14/14 |

Cubic-model cumulant c3 values are in `c3` and `vox_c3_median` columns for cum3 rows (not summarised here).

---

## 4. Fitted GM parameters, nine-shell fit

**Source 1: `analysis\cdmd_cohort\abstract\table1_relsd_rhoV2x.csv` and `table1_retest_medians_rhoV2x.csv`** (the rhoV2x fits, which the memory and LOG say are the numbers used). Section A is mean +/- SD over 14 subjects (per `make_table1.py` lines 46-48, 93, 122: `x.std(ddof=1)`, so the "+/-" is an SD, not an SE). Only the three regions that appear in the table are present: cortex, putamen, hippocampus. Caudate and cerebellar cortex are not in this table.

Nine-shell ("All 9") column, rhoV2x:

| Region | k_io (s^-1) | rho (10^6/uL) | V (pL) |
|---|---|---|---|
| Cortex | 69 +/- 5 | 1.14 +/- 0.05 | 0.76 +/- 0.02 |
| Putamen | 45 +/- 6 | 1.17 +/- 0.06 | 0.69 +/- 0.03 |
| Hippocampus | 44 +/- 3 | 0.96 +/- 0.05 | 0.76 +/- 0.03 |

Other columns of the same file (for context): cortex Delta19 (3) k_io 60, rho 1.29, V 0.96; Delta49 (3) k_io 62, rho 2.54, V 1.11. The non-rhoV2x `table1.csv` gives cortex all-9 rho 1.15, V 0.76, k_io 69, and putamen all-9 k_io 45, rho 1.17, V 0.69; differences are small.

Section B (posterior SD / mean, %, median over 14 subjects x 5 GM regions) for the all-9 column, rhoV2x: k_io 20, rho 13, V 13 (`table1_relsd_rhoV2x.csv`). Section C (row label as in the CSV; meaning not defined in the CSV or in `make_table1.py` as read here): k_io 5.1, rho 4.6, V 3.4.

**Source 2: `outputs\b6_stick_probe_summary.csv`** (nine-shell arm A8_all, no-stick fit, measured noise, median per region; 3 subjects per LOG B6). Columns `kio_ns_med, rho_ns_med, V_ns_med, vi_ns_med` (no-stick) and `*_st_med` (stick). The `vi_ns_med` column is the only v_i median found in the repository outputs. Values are the `measured`-noise A8_all rows (no-stick columns):

| Region | k_io (s^-1) | rho (10^6/uL) | V (pL) | v_i |
|---|---|---|---|---|
| cortical_GM | 70 | 1.116 | 0.754 | 0.920 |
| caudate | 50 | 1.116 | 0.754 | 0.824 |
| putamen | 40 | 1.117 | 0.697 | 0.778 |
| hippocampus | 40 | 0.922 | 0.754 | 0.692 |
| cerebellar_cortex | 35 | 1.390 | 0.550 | 0.783 |

Caveat: these b6 medians are over 3 subjects per the LOG; the table1 values are over 14. Also, caudate and cerebellar values come only from this file (no table1 counterpart). The v_i column is not the product of the rho and V medians in the same row (e.g. cortex 1.116 x 0.754 = 0.84, reported v_i 0.92). Several b6 cells for the nine-shell fit (for example cortex rho 1.116 vs table1 1.14) differ from table1 because of the different subject set. Interpret with care.

Also in `b6_stick_probe_summary.csv` (nine-shell, measured noise, stick columns): cortex k_io 85 s^-1, rho 1.18, V 0.82, v_i 0.95; caudate k_io 80, rho 1.18, V 0.78, v_i 0.95. The stick values are not used in the LOG headline.

I did not find a per-region v_i median in `table1*.csv`. v_i for table1 regions would be ~ 1e-6 * rho * V = 0.87 (cortex), 0.81 (putamen), 0.73 (hippocampus), computed here as products of the table medians (not medians of v_i).

---

## 5. Literature facts (verbatim in substance, with source-reading labels)

Source: subagent hand-back `abbc870b7c1ae2603`, in `scratchpad\transcripts\MADI_2026-11-02_14897f3a.txt`, a `===== USER [2026-11-02T16:48:54.950Z] =====` turn headed "Another Claude session sent a message" containing the report indented under `<agent-message>`. The block is at transcript lines ~219-296. The hand-back itself warns that the subagent's "HTML full text" labels mean the page was read through WebFetch, which returns a model summary rather than raw text. The main session's next line (transcript ~296) records the key correction: Lee et al. 2025 give t_peak = sqrt(1.2 t_c t_r) with t_c = R^2/D0, not the MADI I proxy V^(2/3)/(17 D0).

**1. Lee HH, Novikov DS, Fieremans E, Huang SY. Magn Reson Med 2025;93(3):1329-1347, doi 10.1002/mrm.30335** (PMID 39473219, PMC11955223). Label: [HTML full text], first ~100k of ~105k characters, read via WebFetch (model summary). The PMC page dropped radical signs; square roots restored from context.
- (a) Eq. 12a: t_peak = sqrt[(6/5) t_c t_r], with t_r = intracellular residence time = 1/r(i->e) and r(i->e) = kappa (S/V)_ic. Eq. 12b: t_peak = sqrt[(6/5) t_c t_ex/(1-f)], with t_ex = (1-f) t_r. Eq. 12c: t_peak = sqrt[(2/5) R^3/(kappa D0,ec)]. The abstract describes t_peak as proportional to the geometric mean of the two time scales.
- (b) t_c = R^2/D_ec(t_c) (Eq. 2), approximated as R^2/D0,ec, so the constant is 1. Intracellular time t_D = R^2/D0,ic. The page printed "(S/V) = 3/4" for a sphere, which the subagent judged a rendering error for 3/R; "verify against the PDF" (unverified).
- (c) Theory covers randomly packed identical permeable spheres. Simulations were Monte Carlo (RMS package, 999 spheres, periodic boundaries, 120 and 48 packings). Parameter ranges: diameter 5-20 um, f 0.1-0.6, kappa 0-0.05 um/ms. Cylinders only mentioned for the 2D case; Voronoi not mentioned.
- (c, cont.) Universal scaling form claimed: Eq. 13, K/K0 ~ 1 - c(1/tau + tau), tau = t/t_peak. Curves collapse to O(c) when exchange is barrier-limited (t_c, t_D << t_peak << t_ex). Fitted exponents (alpha_f 0.11, alpha_kappa -0.52, alpha_R 1.47, alpha_Dec -0.52) are close to predicted 0, -1/2, 3/2, -1/2.
- (d) Authors: Hong-Hsi Lee, Dmitry S. Novikov, Els Fieremans, Susie Y. Huang. URLs: https://pmc.ncbi.nlm.nih.gov/articles/PMC11955223/ ; https://pubmed.ncbi.nlm.nih.gov/39473219/

**2. Dong T, Lee HH, Zang H, Lee H, Tian Q, Wan L, Fan Q, Huang SY. NeuroImage 2025;314:121258, doi 10.1016/j.neuroimage.2025.121258** (PMC12270005). Title: "In vivo cortical microstructure mapping using high-gradient diffusion MRI accounting for intercompartmental water exchange effects". Label: [HTML full text] from PMC, first ~100k of ~139k characters, via WebFetch (model summary); Discussion tail not read.
- Data: 13 healthy adults (35 +/- 15 y, 3 male) from CDMD. Delta = 19 and 49 ms, delta = 8 ms, 16 shells (eight gradient amplitudes 30-290 mT/m per Delta). Explicit b-values and a low-b vs high-b breakdown not given in the part read.
- Noise: real-valued images (magnitude and phase combined), Gaussian assumed. Simulations tested Gaussian and Rician noise at SNR 30.
- Fit: voxel-wise MCMC, 200k samples, 20k burn-in, thinned every 100, 1,800 kept, posterior mean reported. Six parameters: R_sphere, f_sphere, t_ex, f_n, D_in, D_ex. D_sphere fixed at 3 um^2/ms. t_ex bounded 15-150 ms.
- Exchange time: cortex about 25 ms, with histograms peaking near the lower bound plus a smaller peak near the upper bound. White matter about 150 ms (upper bound). No subcortical values reported. Authors compare cortical value with NEXI values of about 30 ms.
- Identifiability: t_ex hardest parameter. Rician noise biased t_ex upward. Accuracy best within sampled Delta range 19-49 ms; 45-60 ms slightly underestimated. Protocol has limited sensitivity to t_ex, so values "to be interpreted with caution". Standard SANDI fractions depended on Delta; SANDIX fractions did not.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC12270005/

**3. Mezzano S, Uhl Q, Pavan T, Nguyen-Duc J, Lee H, Huang S, Jelescu I. Magn Reson Med 2026;96(5):2278-2291, doi 10.1002/mrm.70507** (PMC13527255, CC BY). Labels: full text read for the bioRxiv preprint (doi 10.1101/2025.06.19.660512) as a PDF [full text]; for the journal version, the first ~100k of ~181k characters of the Europe PMC XML [full text, partial]. Journal-only changes in the unread rest not accessible.
- Models: NEXI, SMEX, SANDI, SANDIX, fitted with Gray Matter Swiss Knife (NLS with grid-search start).
- Data: CDMD, 26 subjects with magnitude data; subset of 14 with real-valued data; both reported. Delta = 19 ms with b 0.05-6 ms/um^2 and Delta = 49 ms with b 0.2-17.8 ms/um^2; 16 b-values; delta = 8 ms. SANDI also fitted at Delta 19 only. Magnitude fits used a Rician-mean correction.
- Ranking by corrected AIC (AICc): NEXI best (-122.2 +/- 16), then SMEX (-114.8 +/- 15), then SANDIX (-99.3 +/- 22). SANDI at Delta 19 only (-28.8 +/- 9) not comparable (fewer data points). Preprint gave different AICc values (NEXI -76.5).
- Cortical t_ex, real-valued vs magnitude: NEXI 68.8 vs 29.3 ms; SMEX 41.4 vs 21.1 ms; SANDIX 40.1 vs 25.9 ms. Preprint 95% intervals wide (e.g. NEXI-RM 29.3, 3.96-125.4). Authors say t_ex is the parameter most affected by noise treatment.
- Delta dependence and residuals: exchange models show lower signal at longer Delta at fixed b, whereas SANDI's soma restriction predicts higher signal. Joint-Delta SANDI predictions overlap or invert in order. SANDI at Delta 19 gives Rs 9.5 um, vs 24.3 um in the joint fit. Fits checked visually (signal vs b) and AICc reported; the portion read has no residual statistics. Real-valued fits had worse AICc than magnitude with Rician-mean correction, attributed to incomplete noise-bias removal. SANDIX worst exchange-model fit, noisiest maps.
- URLs: https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13527255/fullTextXML ; https://www.biorxiv.org/content/10.1101/2025.06.19.660512.full.pdf

**4. Williamson, Ravin, Cai, Rey, Basser.** Steady-state paper, bioRxiv 10.1101/2024.12.12.628254. Label: [full text] read from the PDF of the bioRxiv version dated July 21, 2026 (PNAS-style template; subagent infers it may be a journal submission, unverified). Europe PMC lists no journal version. Published replies/comments: none found in 2 searches.
- Ouabain reduced AXR to about 44 +/- 7 s^-1 in one condition (numeric baseline not captured). AXR drop within minutes.
- AXR restored by adding osmolytes: +100 mOsm gave +14 +/- 25% in normal samples.
- 0 NaCl with sucrose raised AXR, so the effect is tonicity rather than ion transport.
- Ea: 42.6 +/- 6.4 kJ/mol (normal), 43.2 +/- 2.8 (normal + 100 mOsm), 25.2 +/- 0.8 (ouabain), 38.5 +/- 1.6 (ouabain + 100 mOsm).
- Faster path (Ea ~40 kJ/mol) = passive transmembrane exchange through the lipid bilayer, more visible with larger extracellular-space fraction. Slower path (Ea ~25 kJ/mol) = geometric exchange between intracellular compartments.
- Authors conclude there is no significant active water cycling.
- Three-site model: published as Magn Reson Lett 2026;6(2):200225, doi 10.1016/j.mrl.2025.200225 (preprint 10.1101/2025.05.27.655493). Label: [abstract only] via Europe PMC. Model predicts Na/K-ATPase inhibition (depolarisation) reduces AXR more than ADC, and adding osmolytes reverses this.
- URLs: https://www.biorxiv.org/content/10.1101/2024.12.12.628254.full.pdf ; Europe PMC search endpoint.

**5. Uhl Q, Pavan T, Gerold J, Chan KS, Jun Y, Fujita S, Bhatt A, Ma Y, Wang Q, Lee HH, Huang SY, Bilgic B, Jelescu I.** "Reduced NEXI protocol for the quantification of human gray matter microstructure on the Connectome 2.0 scanner", Imaging Neuroscience 2026, doi 10.1162/imag.a.1380. The arXiv preprint 2509.09513v1 was titled "Explainable AI for Accelerated Microstructure Imaging: A SHAP-Guided Protocol on the Connectome 2.0 scanner". Label: [HTML full text] of arXiv v1 via WebFetch (model summary); journal version not read.
- Method: recursive feature elimination guided by SHAP values on XGBoost regressors trained on synthetic NEXI signals.
- Full protocol: 15 (b, Delta) combinations, b 1-12.5 ms/um^2, Delta 12-45 ms, delta = 5 ms, ~27 min.
- Reduced protocol: 8 combinations, 250 diffusion-weighted volumes, 14 min. Same 8 chosen across 15 seeds.
- (b, Delta) in ms/um^2 and ms: (1.0, 12), (2.5, 12), (5.0, 15), (7.3, 20), (1.0, 27), (1.0, 45), (2.5, 45), (12.5, 45). Diffusion times retained: 12, 15, 20, 27, 45 ms. The page also mentions a b = 11 short-Delta acquisition that does not match this list.
- URL: https://arxiv.org/html/2509.09513v1

**6. Calibration, identifiability and substrate searches** (5 searches total). Label: [search snippet only] unless stated.
- Repeated-scan calibration of Bayesian posterior widths: no formal calibration found. Closest: Jallais et al., arXiv 2508.19478 ("Bayesian Insights into Exchange and Restriction in Gray Matter Diffusion MRI"). It is a muGUIDE neural posterior estimator, not MCMC; scan-rescan analysis (4 subjects, 2 rescanned); keeps voxels with posterior uncertainty below 10%. Its t_ex poorly identifiable: mean MAP 5.51 ms (NEXI) and 7.24 ms (SANDIX), with 41% and 27% of voxels passing the 10% threshold. Label: [HTML full text], first 100k of ~113k characters, via WebFetch.
- Profile likelihood / partial identification in diffusion microstructure: none found. Adjacent only: Mozumder 2019 on NODDIDA degeneracy (PMC6771666), arXiv 2405.13655, and non-dMRI Hock 2013 and Simpson 2020 (abstract-level only).
- Kurtosis-peak constants for Voronoi or histology-derived substrates: none found.
- Queries (paraphrased): "scan-rescan calibrate Bayesian posterior widths dMRI"; "profile likelihood / partial identification diffusion MRI identifiability"; "kurtosis time dependence peak Voronoi / histology substrate".

**7. Forward citations (OpenAlex only, incomplete).** MADI I (10.1002/nbm.4781, W4281815415) 19 citers; MADI II (10.1002/nbm.4782, W4281721238) 13 citers. Only one 2026 citer found: "Trans-cytolemmal water exchange in prostate manifest via DCE-MRI", MAGMA 2026-04-15, doi 10.1007/s10334-026-01345-8. Adjacent 2025 citers: Williamson et al. (Magn Reson Lett, doi 10.1016/j.mrl.2025.200225) and Uhl-group NEXI-adjacent work (Imaging Neurosci, doi 10.1162/imag_a_00544). The hand-back notes an unrelated API-key notice in OpenAlex responses, which it ignored. Caveat from the subagent: WebSearch summaries sometimes disagreed with primary text; used only to locate sources.

---

## 6. Unreported details (in LOG.md or outputs, not in FINDINGS.md)

Checked against `analysis\two_delta_hypotheses\FINDINGS.md`.

1. **Stick probe, caudate.** `b6_stick_probe_summary.csv` nine-shell (A8_all, measured noise): delta chi2 for caudate = 5.02 (chi2_min_nostick 27.56, chi2_min_stick 20.50 for A8 caudate, `measured` rows). FINDINGS (Explanation 4 text and status row E4) says the stick removes misfit "in hippocampus and cerebellar cortex but not in cortex or caudate". The CSV shows a caudate drop of 5.0, similar in size to the putamen drop (11.1) and about half the hippocampus drop (11.8). LOG B6 row says "5-12 in deep GM / cerebellum". Discrepancy to resolve.
   Also: nine-shell stick f median for cortex is 0.0 with frac_f_gt0 0.43 (`best_f_median`, `frac_f_gt0` columns), i.e. most cortical voxels reject a stick.
2. **Collision chaining, numbers.** `c2_collisions.csv`: largest connected component spans the full library in every arm (rho log10 span 3.00, V 3.35, k_io 130 s^-1 for all arms). The number of components, top-5 sizes and fraction of entries with a neighbour are in that file (e.g. A8_all at sigma: 6395 components, fraction with neighbour 0.67; at sigma*sqrt(n): 628 components, 0.97). FINDINGS mentions the census but not the chaining or these component counts.
3. **Cumulant variant spread for K.** LOG B2 says "K falls in 13-14/14 subjects". Computed here from `b2_cumulants.csv` (section 3): for dki2500 caudate only 9/14 subjects and putamen 12/14 have K49 < K19; dki3500 cerebellar 1/14. FINDINGS (status table B2 and Explanation 2 text) says "in 64-100% of subjects per region", which matches the dki2500 values. The LOG's "13-14/14" overstates.
4. **Cumulant D ratio range.** LOG B2 says D49/D19 0.94-0.99; computed D49/D19 for dki2500 ranges 0.936-1.005 (caudate 1.005). The FINDINGS status row gives 0.92-1.01 for a different variant set; minor.
5. **Delta49 exact determination.** Under dki2500 and dki3500 the Delta49 fit has 2 shells for 2 parameters (`exactly_determined = True` in `b2_cumulants.csv`; script comment at `s5_cumulants.py` line 206). No residual check exists for Delta49 D and K. Not in FINDINGS.
6. **Residual block test statistics.** `a4_residual_block_test.csv`: Delta19 block below Delta49 block in 14/14 subjects for all three residual versions (exp, draw, exp_voxelblock) in every region; Wilcoxon exact p = 1.22e-4 (minimum possible at n = 14) in all 15 rows; median differences (Delta19 minus Delta49): cortex -0.19, caudate -0.26, putamen -0.24, hippocampus -0.30, cerebellar cortex -0.08 (exp version, in sigma_m units). FINDINGS gives only the 14/14 count and a 0.08-0.30 sigma_m range; the p-values and the three-version agreement are not reported.
7. **Cost scenarios.** `c1_cost_summary.csv` includes T2 70, 90 and 110 ms short-TE scenarios and equal-volume scenarios for calibrated and published likelihoods. Calibrated, measured noise, A6 (Delta19 all five) rho relsd 0.62 and A8 0.057; under te_short_T2_110, A6 rho relsd 0.52 and A1 0.61. FINDINGS reports only the T2 70 case (43-52% and 10-12%). The T2 110 and 90 cases are in the CSV only.
8. **Published-likelihood rows.** `c1_cost_summary.csv` also reports a "published" likelihood (sigma_m, no calibration): single-Delta A2 rho relsd 0.99, V relsd 1.18; A3 0.36; A8 0.15. Not in FINDINGS.
9. **Single-Delta V bias under the stick (nine shells not used).** `b6_stick_probe_summary.csv` gives A6 (Delta19 all five) V_ratio medians of 2.29 (caudate), 9.40 (hippocampus), 3.99 (putamen), 2.19 (cerebellar) and 1.27 (cortex) between stick and no-stick. FINDINGS reports only "1.3-23x" range.
10. **Table1 "+/-" definition.** The "+/-" in `table1*.csv` is SD over 14 subjects (`make_table1.py` line 93, `ddof=1`). Not stated in FINDINGS or LOG.
11. **Delta49 b 9850 excess.** LOG B6 says the Delta49 b 9850 excess persists at +2 sigma under the stick. FINDINGS gives the b-structured misfit in general but not the +2 sigma stick-persistence number.

No FINDINGS-level claims were contradicted by the CSVs, apart from the discrepancies flagged in items 1 and 3.
