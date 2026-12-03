# Figures and tables: plan, source, and what still has to be made

Lead's plan, 13 Nov 2026. "Exists" means a file in the repository already shows this content (possibly in abstract
styling); "data exist" means the numbers are in a log or CSV but no figure has been drawn; "to compute" means new
analysis is needed. Paths are relative to the repository root. No figure has been redrawn for the paper yet.

## Figures

| # | Content | Status | Source |
|---|---|---|---|
| 1 | (A) The seven CDMD protocols; the two Connectome 2.0 diffusion-time pairs on the same b-axis. (B) Model-free ratio S(Δ49)/S(Δ19) on the cortical surface and by region | Exists for CDMD (abstract Fig. 1); needs a second panel adding the Connectome 2.0 shells | `analysis/cdmd_cohort/abstract/figures_v3/` (made by `make_abstract_v3_figures.py`); shell lists in `analysis/post_abstract_strategy/probes/window_test.py` |
| 2 | Marginal posteriors of k_io, ρ, V per protocol with the prior, cortex and putamen, one subject | Exists (abstract Fig. 2) | same folder; **needs the `_rhoV2x` re-audit before reuse** |
| 3 | Prior-free 95% sets: width in decades of ρ and V for one Δ, mixed three shells, nine shells, by region (14 subjects), next to posterior SD/mean | Data exist; a decomposition figure exists | `analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv`; `analysis/two_delta_hypotheses/figures/a1_a5_decomposition.png` |
| 4 | Where the information is: joint posterior in (ln ρ, ln V) for one voxel under Δ19, Δ49, mixed; ridge along constant ρV | Exists as an example | `analysis/two_delta_hypotheses/figures/a1_joint_example.png`; `outputs/a1_coordinates.csv` |
| 5 | Nuisance tiers (one subject): single-Δ over mixed width ratio for ρ and V under T0/T1/T2 and under the measured error model | Data exist; no figure | `analysis/post_abstract_strategy/work/one_subject/D_tiers_arms_sub-002.csv`, `run_sub-002.log` |
| 6 | Residuals by shell at thermal noise; thermal and discrepancy SD per shell | Exists for the 14-subject audit; one-subject error model has data only | `analysis/two_delta_hypotheses/figures/a4_residuals_by_shell.png`; `work/one_subject/run_sub-002.log` |
| 7 | **Key figure.** Class-median signals on the nine shells for CDMD and the three Connectome 2.0 subjects (sub-01 raw and preprocessed overlaid), with the best library fit of each and the CDMD-fitted cell evaluated at the Connectome 2.0 timings | Data exist; no figure | `work/window_test_matched_signals.csv`, `work/preproc_test_signals.csv`; predictions from `work/preproc_test.log` section (f) |
| 8 | Fitted V (and k_io) per dataset and analysis variant: CDMD (with the 14-subject spread), sub-02, sub-03, sub-01 raw, sub-01 preprocessed; χ² profile over the V grid for CDMD and for preprocessed sub-01 | Data exist; no figure; **χ² profile for CDMD to compute** (one call of the lead-check script on the CDMD maps) | `work/window_test_matched_fits.csv`, `work/preproc_test_fits.csv`, `work/cdmd_between_subject_spread.csv`, `work/c2_sub01_lead_checks.log` |
| 9 | Model race: χ² for separate, joint and out-of-sample fits, three models, four Connectome 2.0 datasets; residuals of the out-of-sample predictions by shell | Data exist; no figure | `work/matched_models.csv`, `work/matched_models_preproc.csv` |
| 10 | Model-free time dependence: class-median signal at b ≈ 4250 against diffusion time for the four windows, with the closed-cell prediction and the SMEX joint fit | Data exist for the measured points; **model curves to compute** | `work/time_dependence_modelfree.csv`, memo §12.2; WAND points from `work/wand_modelfree.csv` (supplement only) |

Supplementary figures: cortical-surface maps of posterior mean and SD/mean (abstract Figs 3 and 4; exist, re-audit
needed); raw versus preprocessed class-median signal ratios by shell (data in `work/preproc_test.log` section (b));
robustness panel for sub-01 (`work/c2_sub01_robustness.log`); scaling-law collapse
(`analysis/two_delta_hypotheses/figures/b1_collapse.png`); stick-probe residuals
(`analysis/two_delta_hypotheses/figures/b6_residuals_stick.png`).

## Tables

| # | Content | Status | Source |
|---|---|---|---|
| 1 | Acquisition parameters of the four datasets (CDMD; Connectome 2.0 `ds007739`, `ds006181`; WAND in the supplement) | Facts exist | abstract text; dataset READMEs; `agent_reports/P1_ds006181_survey.md` |
| 2 | Posterior SD/mean, posterior means and test–retest wCV by protocol (abstract Table 1) | Exists; **re-audit needed** | `analysis/cdmd_cohort/abstract/table1_relsd_rhoV2x.csv`, `table1_relsd_unc_amb_rhoV2x.csv`, `table1_retest_medians_rhoV2x.csv` |
| 3 | Nuisance tiers T0/T1/T2: SD/mean per protocol (one subject) | Exists as memo table | memo §12.1; `work/one_subject/D_tiers_arms_sub-002.csv` |
| 4 | Cross-protocol fits: class voxels, V, k_io, ρ, v_i per dataset, amplitude fixed and free, three floor treatments; ratios | Data exist | `work/window_test_matched_fits.csv`, `work/preproc_test_fits.csv`, `work/preproc_test_ratios.csv` |
| 5 | Model race χ² (separate, joint, out of sample both ways) | Data exist | `work/matched_models.log`, `work/matched_models_preproc.log` |
| S1 | The two pre-written rules, what each asked, what was met | Exists | `work/WINDOW_TEST_PREREGISTRATION.md`, `work/PREPROCESSED_TEST_PREREGISTRATION.md`; memo §12.2, §12.9 |
| S2 | Null simulations of the window test | Exists | `work/window_null_sims.csv` |
| S3 | Robustness of the sub-01 fit | Exists | `work/c2_sub01_robustness.log` |

## Not available from existing outputs

- A 14-subject version of Figure 5 / Table 3 (needs the owner's go-ahead; see `TODO_ANALYSES.md`).
- CDMD whole-brain class for more than one subject (the matched comparison uses sub-002 only).
- Any figure with an anatomically defined grey-matter class for the Connectome 2.0 subjects (the T1-based attempt
  failed; report `agent_reports/P6_anat_gm.md`).
