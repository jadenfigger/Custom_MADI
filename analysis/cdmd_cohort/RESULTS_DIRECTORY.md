# CDMD multi-Δ MADI: results directory

A map of every result produced since the MGH CDMD human dataset was downloaded (2026-10-16 to 2026-10-19): where each file is, what it describes, and how the underlying data were acquired and processed. All paths are relative to the repository root. Nothing here is committed to git.

---

## 0. Quick start: what to show first

| Point | Figure | Numbers behind it |
|---|---|---|
| The data contain a model-free diffusion-time effect: GM loses signal at long Δ, WM does not | `analysis/cdmd_cohort/pi_update/figure_7.png` | `analysis/cdmd_cohort/nexi_comparison/outputs/delta_ratio.csv` |
| Single-Δ MADI is prior-dominated; mixed-Δ is identifiable | `analysis/cdmd_cohort/pi_update/figure_6.png`, `analysis/cdmd_cohort/figures/multidelta_information.png` | `analysis/cdmd_cohort/outputs/prior_shrinkage_summary.md`, `analysis/cdmd_cohort/outputs/agreement_with_A8.md` |
| Parameter maps for all arms in one subject | `analysis/cdmd_cohort/figures/map_grid_representative.png` (sub-002) | — |
| Cohort k_io by region and arm, against MADI II and NEXI | `analysis/cdmd_cohort/pi_update/figure_1.png` (ρ, V, v_i: `figure_4`, `figure_3`, `figure_2`) | `analysis/cdmd_cohort/outputs/intersubject.csv` |
| Test-retest (7 pairs) | `analysis/cdmd_cohort/pi_update/figure_5.png`, `analysis/cdmd_cohort/figures/test_retest_scatter.png` | `analysis/cdmd_cohort/outputs/test_retest_regional.csv` |
| What k_io means: four models on the same data | `analysis/cdmd_cohort/sphere_exchange_comparison/figures/kio_models_paired.png` | `analysis/cdmd_cohort/sphere_exchange_comparison/outputs/summary_medians.csv` |
| Why we disagree with Springer's GM values | (tables) | `analysis/cdmd_cohort/springer_discrepancy/README.md`, `analysis/cdmd_cohort/springer_protocol_sim/README.md` |
| Full written report and interpretation | — | `analysis/cdmd_cohort/report.md`, `analysis/cdmd_cohort/interpretation.md` |

---

## 1. The data: how they were acquired

**Source.** MGH Connectome Diffusion Microstructure Dataset (CDMD); Tian Q et al., *Sci Data* 9:7 (2022), doi:10.1038/s41597-021-01092-6; figshare collection 5315474 (CC0 on figshare). Healthy adults: 26 subjects aged 22–72 y (mean 36.8 ± 14.6), 17 F / 9 M. Per-subject age and sex are not public. sub-001..007 also have a same-day rescan after repositioning, giving 33 sessions.

**Scanner and sequence** (from the dataset paper and the image headers):

| Item | Value |
|---|---|
| Scanner | 3 T MAGNETOM CONNECTOM, G_max 300 mT/m |
| Sequence | Spin-echo EPI, PGSE |
| δ | 8 ms |
| Δ | 19 ms and 49 ms |
| TE | 77 ms, the same for both Δs, so no T2 difference between them |
| TR | 3.8 s |
| Voxel | 2.0 × 2.04 × 2.04 mm; the slice axis is left-right, with 66 slices (132–156 mm). This left-right FOV clips the lateral brain |
| Volumes per session | 850 |

**Shells**, as (b in s/mm², number of directions):

| Δ | Shells |
|---|---|
| 19 ms | 50 (32), 350 (32), 800 (32), 1500 (32), 2400 (64), 3450 (64), 4750 (64), 6000 (64) |
| 49 ms | 200 (32), 950 (32), 2300 (32), 4250 (64), 6750 (64), 9850 (64), 13 500 (64), 17 800 (64) |
| — | 50 interleaved b = 0 volumes |

**Preprocessing by the dataset authors:** gradient-nonlinearity correction, TOPUP/EDDY distortion and motion correction, and rotated b-vectors. They also supply a brain mask and FreeSurfer aparc+aseg in DWI space.

**Two data types:**
- **Magnitude** (standard): all 33 sessions.
- **Part-real**: the real channel after background-phase removal. Its noise is Gaussian, with no Rician noise floor. Available for sub-001..014 ses-01 and all 7 ses-02 rescans, i.e. 21 sessions.

All cohort absolute values and between-subject statistics use part-real data (n = 14). Magnitude data are a separate, labelled set.

**One irregularity.** sub-002 ses-02 has 846 volumes: Δ19 b = 6000 has 60 instead of 64 directions. It was accepted and recorded in `analysis/cdmd_cohort/outputs/shell_deviations.csv`.

### Where the data are

| Path | Content |
|---|---|
| `data/subjects/cdmd/sub-NNN/ses-SS/dwi/` | Raw BIDS DWI (`*_dwi.*` magnitude, `*_part-real_dwi.*`), with `.bval`, `.bvec`, `.delta` (Δ per volume) and `.json` |
| `data/subjects/cdmd/sub-NNN/ses-SS/anat/` | T1w |
| `data/subjects/cdmd/derivatives/cdmd/` | The authors' brain masks, aparc+aseg (T1 and DWI space) and bias-corrected T1 |
| `data/subjects/cdmd/sourcedata/` | Original figshare zips (33 + sub_001) |
| `data/subjects/cdmd/README`, `participants.tsv` | Dataset description |
| `analysis/cdmd_cohort/data_prep/session_table.csv` | Download and verification status per session: MD5, gzip, volume counts, cross-tab against sub-001, part-real availability |
| `analysis/cdmd_cohort/data_prep/figshare_manifest.json`, `fetch.log`, `status/` | Download provenance |
| `analysis/cdmd_cohort/demographics.md` | What demographic data exist |

---

## 2. Processing: shells, arms, fits

**Shell averaging.** `scripts/prepare_cdmd_inputs.py` splits the data by Δ. Per Δ it writes one mean-b0 volume plus one direction-averaged volume per shell, and per-shell noise estimates in a JSON.
- Main prep keeps 1000 ≤ b ≤ 12000: `data/subjects/cdmd/derivatives/madi-prep/sub-NNN/ses-SS/dwi/*_acq-delta{19,49}_desc-shellavg_dwi.*`.
- Variants:
  - `madi-prep-lowb/`: adds b < 1500. sub-001 only, used in the Springer tests.
  - `madi-prep-highb/`: adds b = 13 500 and 17 800. 14 part-real sessions, used in the sphere/SANDIX comparison.

**Library.** `data/libraries/madi_cdmd_d8_D19-49.npz`. It is the remediated Monte Carlo library sub-sampled to (δ, Δ) = (8, 19) and (8, 49), with 18,819 cellular entries (v_i 0.40–0.99) plus a free-water atom. The physics is contracted Voronoi cells, D0 = 3 µm²/ms, finite-pulse phase, and k_io from ⟨A/V⟩ and permeability. b = 2300 and 2400 are interpolated just below the validated window.

**Arms.** Each arm is a set of shells fitted together; the arm subset volumes are in `.../madi-prep/.../dwi/arms/`.

| Arm | Shells (b, s/mm²) | Type |
|---|---|---|
| A1_D19 | Δ19: 2400, 4750, 6000 | single Δ, 3 shells |
| A2_D49 | Δ49: 2300, 4250, 6750 | single Δ, 3 shells |
| A3_mixA | Δ19: 2400, 6000 + Δ49: 4250 | mixed Δ, 3 shells |
| A4_mixB | Δ49: 2300, 6750 + Δ19: 4750 | mixed Δ, 3 shells |
| A8_all | all 9 shells (Δ19 1500–6000, Δ49 2300–9850) | reference |

**Fit settings.** `scripts/fit_data.py --fit` with:
- `--device cpu --direction-scheme prescanner_averaged`;
- fixed S0 (the b0 mean), linear residual, no free water, no Rician correction;
- Bayes fits with one global σ_m = 0.010934 for every session and data type;
- MAP fits of A8 for residuals.

324 fits in total: 54 session-parts × (5 Bayes + 1 MAP). The σ_m choice is explained in `analysis/cdmd_cohort/README.md` (section "sigma_m decision").

**Fit outputs.** `data/subjects/cdmd/derivatives/madi-fits/sub-NNN/ses-SS/`:
- Folder names: part-real `A8_all_map/`, `<arm>_bayes_sigopt/`; magnitude `mag_A8_all_map/`, `mag_<arm>_bayes_sigopt/`.
- Each folder holds NIfTI maps (`kio_mean`, `kio_std`, `rho_mean`, `rho_std`, `V_mean`, `V_std`, `vi_map`, `residual`, `n_eff`; MAP: `*_map`, `residual_map`), plus `command.txt`, `timing.json` and the logs.
- Folders named `*.interrupted-*` are leftovers from restarts. They are superseded, ignored by the analysis, and can be deleted.

**Voxel inclusion** (all analyses): brain mask, b0 > 0, and ADC = ln(S0/S1500)/1500 ≤ 1.5 µm²/ms. The ADC criterion removes CSF.

**Regions** (FreeSurfer labels): cortical GM 1000–1035 / 2000–2035; cerebral WM 2/41; thalamus 10/49; caudate 11/50; putamen 12/51; hippocampus 17/53; cerebellar cortex 8/47; cerebellar WM 7/46; brainstem 16.

**Code:**
- `analysis/cdmd_cohort/run_cohort.py`: resumable fit driver.
- `analysis/cdmd_cohort/scripts/`: the analysis. `run_analysis.py` is the entry point; `common.py` holds the regions and masks.
- `analysis/cdmd_delta_comparison/{run_arms,run_sigopt,sigma_check}.py`: generalized per session.

---

## 3. Main cohort analysis: `analysis/cdmd_cohort/`

### 3a. Written summaries

| File | What it is |
|---|---|
| `report.md` | The full generated report: methods, all tables (cohort, test-retest, multi-Δ, information metrics, real vs magnitude, Δ-consistency, voxelwise, QC), caveats, literature comparison and interpretation. Regenerated by `scripts/run_analysis.py` |
| `interpretation.md` | Coordinator interpretation of the multi-Δ result |
| `literature_comparison.md` | Cohort A8 values against MADI II, histology and exchange literature |
| `literature_expected_values.md` | Literature review: per-region reference values of k_io, ρ, V and v_i with methods, species and DOIs (MADI I/II, NEXI, SMEX, FEXI, stereology, ECS fraction). Includes the check of `docs/Literature_Parameter_Values.xlsx` |
| `README.md` | Pipeline description, folder naming, σ_m decision, choice of primary data set |

### 3b. Tables: `analysis/cdmd_cohort/outputs/`

| File | Unit of analysis | What it contains |
|---|---|---|
| `region_medians.csv` | session × part × arm × method × region | **The base table.** Regional median of the posterior means (k_io, ρ, V, v_i), median relative posterior SD, median Bayes residual, median A8 MAP residual, voxel count and exclusion counts. Every other table is derived from it |
| `session_region_arm_table.csv` | session × part × region | The same numbers in wide form, one column per arm × parameter |
| `intersubject.csv` | set × arm × region × parameter | **Between-subject statistics** of the regional medians (ses-01, one value per subject): N, mean, SD, **CV**, median, IQR, min/max. Sets: `real_only` (n = 14, **primary**), `mag_all` (n = 26), `main` (pooled real + magnitude; not recommended) |
| `test_retest_regional.csv` | part × arm × region × parameter | **Test-retest** from the 7 ses-01/ses-02 pairs: within-subject CV (wCV) with bootstrap 95% CI, ICC(3,1) with CI (cross-checked against pingouin), mean relative difference, Bland–Altman limits |
| `test_retest_voxelwise.csv` | pair × arm × region × parameter | Voxelwise test-retest after rigid registration of ses-02 to ses-01 (dipy, mutual information): Pearson r, voxel wCV, ICC, and the same with ses-01 smoothed to match the interpolation |
| `registration_qc.csv`, `registration/` | pair | Registration quality (NCC before and after, translation, rotation) and the transforms |
| `multidelta_summary.csv` / `.md` | metric × parameter | **The central single- vs mixed-Δ comparison**: medians over regions of wCV, ICC, between-subject CV and relative posterior SD per arm, with counts of region × parameter cells where mixed beats single (descriptive sign test) |
| `multidelta_cells.csv` | metric × region × parameter | The per-cell values behind the summary |
| `prior_shrinkage.csv`, `prior_shrinkage_summary.csv` / `.md`, `prior_info.json` | session/arm × region × parameter | **Information content**: posterior SD / prior SD (1 = the data added nothing) and the distance of the posterior mean from the prior mean. `prior_info.json` gives the library prior's moments |
| `agreement_with_A8.csv` / `.md` | arm × region × parameter | Agreement of each 3-shell arm with the 9-shell fit: arm/A8 ratio of regional medians, across-subject r, voxelwise r, median absolute relative difference |
| `agreement_voxelwise_by_session.csv` | session × arm × region × parameter | The per-session voxelwise agreement behind it |
| `discriminability.csv` / `.md` | arm × parameter × region pair | **Tissue contrast**: GM−WM, thalamus−WM, putamen−WM and GM−thalamus differences relative to test-retest noise, to between-subject SD, and to the A8 contrast |
| `delta_consistency.csv` | set × arm pair × region × parameter | Protocol consistency: A2/A1 (single-Δ pair) and A4/A3 (mixed pair) ratios across subjects |
| `real_vs_mag.csv` | arm × region × parameter | **Noise-floor effect**: paired relative difference (magnitude − part-real)/part-real over the 14 sessions with both, with Bland–Altman statistics |
| `qc_fov.csv` | session × part | FOV clipping per face, and edge-versus-interior medians of GM v_i, ρ and k_io (the lateral-edge artifact check) |
| `sigma/sigma_summary.csv`, `sigma/*.json` | session × part | The per-session σ_m rule (noise, median tissue MAP residual, their ratio, branch). Reported, **not used** in the fits |
| `shell_deviations.csv` | session | Shells with fewer directions than the reference |
| `representative_subject.json` | — | Why sub-002 was chosen for the map grid (closest to the cohort A8 medians) |
| `validation_slide_table_v2.txt` | — | The pipeline reproduces the sub-001 reference table (180/180 cells) |

### 3c. Figures: `analysis/cdmd_cohort/figures/`

| File | Shows |
|---|---|
| `map_grid_representative.png` | sub-002 ses-01, part-real: rows k_io, ρ, V, v_i; columns A1, A2, A3, A4, A8. Grayscale with fixed limits, CSF masked, thalamic slice |
| `map_grid_test_sub-001.png` | The same layout for sub-001 (reproduces the earlier slide figure) |
| `cohort_boxstrip_{kio,rho,V,vi}.png` | Per region, regional medians by arm. Boxes are the 14 part-real subjects; magnitude-only subjects appear as grey triangles |
| `multidelta_information.png` | Per parameter and arm: posterior/prior SD, distance from the prior mean, test-retest wCV, and the error relative to A8. The main "repeatable ≠ informative" figure |
| `multidelta_reproducibility.png` | wCV, ICC and between-subject CV by arm, with regions as points |
| `test_retest_scatter.png` | Session 1 vs session 2 regional medians: rows are parameters, columns are arms |
| `test_retest_bland_altman.png` | Relative difference vs mean, same layout |
| `qc_edge_artifact_montage.png`, `qc_edge_artifact_montage_mag.png` | A8 v_i and ρ at the thalamic slice for every part-real or magnitude-only session; the lateral-edge artifact check |
| `qc_registration_sub-00N.png` | Registration overlays for the 7 test-retest pairs |

### 3d. Figures prepared for the PI meeting: `analysis/cdmd_cohort/pi_update/`

All part-real data. The files were renamed by hand, so the scripts' default names differ.

| File | Shows |
|---|---|
| `figure_1.png` | **k_io** by region (9 panels) and arm (box + subjects, n = 14), with MADI II (Springer 2023) and NEXI reference markers |
| `figure_2.png` | The same for **v_i** |
| `figure_3.png` | The same for **V** (log axis) |
| `figure_4.png` | The same for **ρ** (log axis) |
| `figure_5.png` | Test-retest: A8 regional medians, scan 1 vs scan 2, per parameter |
| `figure_6.png` | Identifiability: posterior/prior SD (top) and ratio to the 9-shell fit (bottom) for ρ and k_io, by arm |
| `figure_7.png` | **Model-free** S(Δ49)/S(Δ19) at b = 4250 by region, 14 subjects |
| `figure_1_models.png` … `figure_4_models.png` | **Extensions of figure_1–4** (k_io, v_i, V, ρ, same order) that add the other exchange models next to the MADI arms and MADI II, all from the same 14 part-real sessions (region-mean fits):<br>• **Sphere + exchange:** k_io, v_in, cell V, ρ = v_in/V.<br>• **NEXI:** neurite efflux rate (1−f)/t_ex and neurite fraction f; no V or ρ.<br>• **SANDIX:** (1−f)/t_ex, non-extracellular fraction f_s + f_n, soma volume, apparent soma density.<br>Open triangles are sessions at a fit bound (▽ upper limit, △ lower limit). k_io uses a log axis. Data: `sphere_exchange_comparison/outputs/regional_fits.csv` |
| `make_model_boxstrips.py` | Script for the `*_models` figures |
| `prior_explainer_marginals.png` | **What the Bayes prior looks like.** Top: marginals of k_io, ρ, V and v_i over the library, as raw grid counts vs the quadrature-weighted prior the fit uses. Bottom: the posteriors of one sub-001 cortical-GM voxel for the Δ19, Δ49, mixed and all-9 arms |
| `prior_explainer_ratios.csv` / `.md` | Posterior/prior spread three ways (linear SD, SD of log, linear IQR), median over 3000 GM and 3000 WM voxels of sub-001, per arm. Script: `prior_explainer.py` |
| `kio_nexi_A_scatter.png` | NEXI efflux rate vs MADI k_io, per subject and region |
| `kio_nexi_B_paired.png` | MADI k_io and NEXI rates per region on one log axis |
| `kio_nexi_C_profile.png` | Regional profiles normalized to cortex: MADI k_io, NEXI rate, model-free deficit |
| `make_pi_figures.py`, `make_kio_nexi_figures.py` | Scripts. They write `fig1_maps`, `fig2_delta_effect`, `fig3_identifiability`, `fig4_test_retest` and the `kio_nexi_*` files |

---

## 4. Follow-up analyses

Each folder has a `README.md` with the question, methods, results and limitations.

### 4a. `analysis/cdmd_cohort/springer_discrepancy/`: why cortical GM disagrees with MADI II

sub-001 ses-01, part-real.

| Test | Question | Key output |
|---|---|---|
| A: likelihood | Is Springer's GM point (k_io 6.6, ρ 0.11e6, V 6.0) compatible with our data under our library? Δχ² per voxel, per arm | `outputs/test_a_summary.csv` (and `_lowb`), `test_a_boxes.csv`, `test_a_validation.csv` |
| B: refits | Does `--fit-s0` or `--include-free-water` move GM toward his values? | `outputs/test_b_region_medians.csv`, `test_b_table.md`. The `--fit-s0` refits used the buggy weighting; the corrected comparison is `outputs/test_a_fits0_weighting.csv` |
| C: low b | Do b < 1500 (CSF, perfusion) explain it? | `outputs/lowb_region_medians.csv`, `lowb_table.md`, `test_a_summary_lowb*.csv` |
| Signal check | Measured vs library S/S0 at his point and at ours | `outputs/signal_comparison_A8_all.csv`, `signal_comparison_L8_all.csv` |

New fit folders (sub-001 ses-01): `A8_all_bayes_sigopt_{fits0,fw,fits0fw}`, `A2_D49_bayes_sigopt_{...}`, and `L8_*`, `L2_*`.

**Result.** His GM point is rejected in every arm containing Δ19: median Δχ² 389 for A8. Fitted S0, free water, CSF and low b do not explain the gap.

### 4b. `analysis/cdmd_cohort/springer_protocol_sim/`: does his protocol turn our tissue into his values?

**Method.** We simulate his acquisition: single Δ_ap = 36 ms, 16 b-values from 0 to 5000, magnitude noise at SNR 6–48, three-direction trace, and nearest-match (MAP) plus Bayes fitting. The libraries are built from the universal library at his timing (`libraries/`).

| File | Content |
|---|---|
| `outputs/sim_summary.csv`, `sim_tables.md` | Every scenario: truth, protocol, SNR, fit library, recovered parameters, fraction landing in his GM box |
| `outputs/degeneracy.csv` | Noiseless Δχ² between our tissue and his point, per protocol |
| `outputs/csf_pv_summary.csv` | The CSF partial-volume scenario |
| `outputs/ground_truth_A8_posterior_draws.csv` | The ground-truth draws (our sub-001 A8 posterior) |

**Result.** Our GM tissue is never mapped to his values (≤ 3.8% of voxels land in his box). His protocol cannot recover his own GM point at realistic SNR, while our 9-shell protocol can. The only mechanism that reproduces his values is 20–30% CSF signal at SNR ≥ 48.

### 4c. `analysis/cdmd_cohort/nexi_comparison/`: what does k_io measure? (NEXI/SMEX)

Fits use 14 part-real ses-01 sessions plus 7 rescans, with the same 9 shells and normalization as MADI A8.

| File | Content |
|---|---|
| `outputs/regional_fits.csv` | Region-mean NEXI/SMEX fits per session and variant: t_ex, D_i, D_e, f, rates r_ie = (1−f)/t_ex and 1/t_ex, plus the MADI k_io alongside |
| `outputs/delta_ratio.csv` | **Model-free** S(Δ49)/S(Δ19) at matched b (2300, 4250, 6000) per session and region |
| `outputs/regional_voxelwise.csv`, `fits/<session>_real_smex/*.nii.gz` | Voxelwise NEXI maps (t_ex, f, D_i, D_e, posterior rates and SDs) and their regional summaries |
| `outputs/voxel_correlations.csv`, `noise_null.csv` | Voxelwise k_io vs NEXI correlations, and the correlation expected from shared noise alone |
| `outputs/crossmodel_*.csv`, `crossmodel.md` | Each model fitted to the other's signals (MADI on NEXI with no exchange: k_io 27–45 s⁻¹) |
| `outputs/comparison.md` | All comparison tables |
| `figures/fig1_regional.png`, `fig2_crossmodel.png`, `fig3_maps_sub001.png` | Regional comparison, cross-model, sub-001 maps |

**Result.** k_io ranks regions like NEXI (Spearman 0.87; GM > WM 14/14), but it is 5–7× higher and carries an offset of about 20–45 s⁻¹ at zero exchange.

### 4d. `analysis/cdmd_cohort/sphere_exchange_comparison/`: sphere+exchange and SANDIX

14 part-real ses-01 sessions, region-mean fits.

| File | Content |
|---|---|
| `outputs/regional_fits.csv` | All model variants per session and region: sphere+exchange (`sx`, plus `sx_Din`, `sx_narrow`, `sx_k0`, `sx_highb`, `sx_madivi`, `sx_madigeom`), SMEX/NEXI and SANDIX, with fitted parameters, rates and rms |
| `outputs/summary_medians.csv`, `summary.md` | Cohort medians per region for every model and variant (tables T1–T6) |
| `outputs/profiles.csv` | Cost profiles: fit rms vs a fixed k_io or t_ex |
| `outputs/regional_fits_mc.csv`, `mc_sphere_table.npz` | Refits using a Monte Carlo sphere signal instead of the analytic (GPD) approximation |
| `outputs/validation.md` | Limit and accuracy checks of the analytic models |
| `figures/kio_models_paired.png` | **MADI, sphere+exchange, NEXI and SANDIX rates per region on one log axis** |
| `figures/profiles.png` | Cost profiles in k_io / t_ex |

**Result.**
- **Offset:** the sphere model reproduces MADI's offset (WM 22 vs 22 s⁻¹), so the offset follows from defining the inside as restricted cells without neurites.
- **Grey matter:** cortex comes out at 39 against MADI's 71 s⁻¹. The rest of MADI's excess goes with its large v_i, about 0.9.
- **SANDIX:** drives exchange to its 1 ms bound, which is unidentifiable on this protocol.
- **Shared ordering:** every model gives cortex > WM in 14/14 sessions.

### 4e. Earlier single-subject analysis: `analysis/cdmd_delta_comparison/`

sub-001 only, from before the cohort work.
- `outputs/slide_table_v2.md`: the reference regional table.
- `outputs/sigma_m_decision.json`: the origin of the global σ_m.
- `outputs/oldlib_vs_newlib.md`: old vs remediated library.
- `figures/fig_maps_bayes_grid.png`: the original map grid; its limits are reused everywhere.

### 4f. Code fix: PR #9 (not merged)

[jadenfigger/Custom_MADI#9](https://github.com/jadenfigger/Custom_MADI/pull/9), branch `claude/gallant-sutherland-55f39f`. It fixes the free-S0 Bayes weighting in `madi/fitters.py` and `madi/fitters_gpu.py`; the old weighting favoured large-cell entries. Every existing `--fit-s0` Bayes output should be regenerated after merging.

---

## 5. Headline numbers and where each comes from

| Claim | Number | Source file |
|---|---|---|
| Cortical GM A8, part-real (mean ± SD, n = 14) | k_io 69 ± 5 s⁻¹, ρ 1.15 ± 0.05 ×10⁶/µL, V 0.76 ± 0.02 pL, v_i 0.89 ± 0.02 | `outputs/intersubject.csv` (set `real_only`, arm `A8_all`) |
| Between-subject CV, median over regions × parameters (part-real) | A1 3.3%, A2 3.2%, A3 4.6%, A4 3.8%, A8 4.4% | `outputs/multidelta_summary.csv` |
| Test-retest wCV, median (part-real, 7 pairs) | A1 1.9%, A2 1.7%, A3 2.7%, A4 2.4%, A8 3.0% | `outputs/multidelta_summary.csv`, `outputs/test_retest_regional.csv` |
| ρ posterior SD / prior SD | A1 1.06, A2 1.10, A3 0.13, A4 0.14, A8 0.05 | `outputs/prior_shrinkage_summary.md` |
| Single-Δ pair disagreement | GM ρ A2/A1 = 1.99 ± 0.20; mixed pair within 0.8–1.25 | `outputs/delta_consistency.csv` |
| Voxelwise r with A8 | A1 0.53, A2 0.70, A3 0.81, A4 0.76 | `outputs/agreement_with_A8.md` |
| Magnitude bias in k_io | GM −21%, caudate −35%, putamen −31%, WM −7% | `outputs/real_vs_mag.csv` |
| Model-free S(Δ49)/S(Δ19) at b = 4250 | cortex 0.90, caudate 0.88, hippocampus 0.88, WM 0.99 | `nexi_comparison/outputs/delta_ratio.csv` |
| MADI k_io vs NEXI efflux rate, cortex | 71 vs 10 s⁻¹; regional Spearman 0.87 | `nexi_comparison/outputs/regional_fits.csv` |
| Sphere+exchange k_io | cortex 39, WM 22 s⁻¹ | `sphere_exchange_comparison/outputs/summary_medians.csv` |
| Springer GM point rejected by A8 | 0% of GM voxels with Δχ² < 4, median Δχ² 389 | `springer_discrepancy/outputs/test_a_summary.csv` |
| Fit residual vs noise | median 1.61× (range 1.11–1.85) | `outputs/sigma/sigma_summary.csv` |

---

## 6. Regenerating

From the repo root, `export PYTHONUTF8=1`, then:

1. **Fits** (resumable, skips finished ones): `python analysis/cdmd_cohort/run_cohort.py --phase all --sigma-mode global --sigma-m 0.010934`. Add `--status` for progress.
2. **Cohort analysis, report and figures** (about 10–15 min): `python analysis/cdmd_cohort/scripts/run_analysis.py --force`.
3. **Follow-up analyses:** each folder's README lists its scripts in order.
