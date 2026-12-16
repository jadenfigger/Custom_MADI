# Documentation Index

**Start here (governance, 2026-12-13).** Decisions and current plan: [`research_decision_record.md`](../research_decision_record.md) (repo root). PI summaries: dated briefings in [`pi_briefs/`](../pi_briefs/); PI cheat sheet with trigger phrases: [`PI_WORKFLOW_GUIDE.md`](../PI_WORKFLOW_GUIDE.md). Agent routing: [`AGENTS.md`](../AGENTS.md). Reusable agent workflows and the `STATUS.md` template: [`agent_workflows/`](agent_workflows/README.md), including [`run_next_experiment.md`](agent_workflows/run_next_experiment.md) (`start the next test`), [`pi_signoff_and_sync.md`](agent_workflows/pi_signoff_and_sync.md) (`record PI ruling` / `accept RDR update`), [`exploratory_sprint.md`](agent_workflows/exploratory_sprint.md) (`start exploratory sprint` / `summarize sprint`; Track 0 sandboxes in `analysis/sandbox/`, never folded into the RDR) and [`blind_audit_toggle.ps1`](agent_workflows/blind_audit_toggle.ps1). Earlier root reorg log: [`provenance/reorg_log_2026-12.md`](provenance/reorg_log_2026-12.md).

Read this file first. It separates live specifications from immutable provenance evidence, active study analyses, and archived plans. “Current” means the document is an active reference, not that every historical statement inside it is timeless.

**Analysis-domain convention (adopted 2026-09-06).** Fisher/CRLB work separates a **reusable model-derived substrate** from **conditional acquisition analyses**. A hardware, noise, averaging, or trust assumption may annotate, stratify, report, and mask a declared analysis; it may never decide which stored library columns are extracted or cached. See [`fisher_phases/fisher_domain_audit.md`](fisher_phases/fisher_domain_audit.md) and `madi.fisher_crlb.ColumnDomain`.

**Amendment-log convention (adopted 2026-09-05).** A CURRENT document is never edited by silently replacing its content; each carries a dated **Amendment log**. Records of completed runs or validations move to `provenance/` unchanged; superseded plans move to `archive/` with a note naming what replaced them.

---

## 1. Core Living References (`docs/`)

| Document | Classification | Purpose | Status / Notes | Date |
|---|---|---|---|---|
| `deviations_from_paper.md` | CURRENT | Authoritative ledger of deliberate source-method departures and SI corrections from Springer et al. | Current; records the complete 369-group remediated v5 artifact. | 2026-09-05 |
| `fitting_methods.md` | CURRENT | Supported MAP, Bayesian, AMICO, `--fit-s0`, `--s0-posterior`, `--include-free-water`, `--trust-floor`, and `--voxel-chunk` method reference. | Current; amended 2026-12-03 for `s0_ref`-anchored `--fit-s0` likelihood, Bretthorst Student-t mode, and full GPU parity for derived product moments & `--include-free-water`. | 2026-12-03 |
| `universal_library.md` | CURRENT | Universal `(delta, Delta, b)` library design and limitations. | Current design reference (seed wording / old identifiability notes await a future doc pass). | — |
| `sol_package_guide.md` | CURRENT | General ASU Sol HPC environment and batch-job rules. | Current general guidance (64-shard appendix is historical). | — |
| `Literature_Parameter_Values.xlsx` | CURRENT | Curated literature parameter reference workbook. | Supporting reference (gitignored local binary). | — |
| `papers/` | CURRENT | Primary MADI I & II papers and Supporting Information (`nbm4781`, `nbm4782`). | Source references (gitignored local binaries). | 2022 |

---

## 2. Fisher / CRLB Phase Records (`docs/fisher_phases/`)

| Document | Classification | Purpose | Status / Notes | Date |
|---|---|---|---|---|
| `fisher_phases/fisher_crlb_analysis_plan.md` | CURRENT | Phased specification for Fisher/CRLB work. | Amended 2026-09-05, 09-06, 09-09, and 09-10 (S0 marginalization, reusable-substrate boundary, Phase-3 domain choice, Phase-4 H3/H4 & geometric null). | 2026-09-10 |
| `fisher_phases/fisher_domain_audit.md` | CURRENT | Audit of every domain restriction in Phases 0–6 and the 2026-09-06 remediation. | Current record. | 2026-09-06 |
| `fisher_phases/fisher_phase01_framework.md` | CURRENT | Executed Phase 0/1 framework, validation results, and rerun instructions. | Current record (corrected 2026-09-06 for full 31,125-column basis). | 2026-09-06 |
| `fisher_phases/fisher_phase2.md` | CURRENT | Executed Phase-2 record: debiased Fisher matrices, CRLB & `kappa` maps, single- vs multi-`Delta` sweep, `n0_eff` sweep. | Current record; conditional on declared gradient scenarios. | 2026-09-05 |
| `fisher_phases/fisher_phase3.md` | CURRENT | Executed Phase-3 record: degeneracy map, constant-`v_i` hyperbola test (median 2.95°), nine declared domains, structural figures. | Current record; figures preserved in `provenance/figures/fisher_phase3/`. | 2026-09-09 |
| `fisher_phases/fisher_phase4.md` | CURRENT | Executed Phase-4 record: unrealistic-cell-volume pathology on Mayo_Glioma sub-125 (H1–H4), Fisher geometry, §4.5 reporting rule. | Current record; figures preserved in `provenance/figures/fisher_phase4/`. | 2026-09-10 |
| `fisher_phases/marginal_s0_fisher_crlb_implementation_plan.md` | CURRENT (mixed) | Nuisance-amplitude (`S0`) specification and deferred marginal-`S0` fitting handoff. | Fisher half LIVE in `madi/fisher_crlb.py`; `--s0-mode` fitting half still a plan. | 2026-09-05 |

---

## 3. Method Reviews, Nov 2026 Strategy & Council Review

| Document | Classification | Purpose | Status / Notes | Date |
|---|---|---|---|---|
| `method_reviews/interpolation_to_equation_review.md` | CURRENT | Feasibility review of replacing library interpolation with an analytic/surrogate equation. | Paired with `analysis/method_probes/interp_to_equation_probe.py`. | 2026-10 |
| `method_reviews/option1_bretthorst_posterior_feasibility.md` | CURRENT | Feasibility study of Bretthorst analytic `S0` marginalization in Bayesian fitting. | Paired with `analysis/method_probes/option1_bretthorst_check.py`. | 2026-10 |
| `method_reviews/tumorsynth_install.md` | CURRENT | TumorSynth installation and edema-segmentation workflow guide (`scripts/edema/nnUNet_v1.7_path.sh`). | Current operational reference. | — |
| `strategy_2026-11/post_abstract_explainer_2026-11-12.md` | CURRENT | Technical explainer of MADI identifiability, exchange ambiguity, and post-abstract findings. | Active Nov 2026 strategy series. | 2026-11-12 |
| `strategy_2026-11/post_abstract_strategy_2026-11-12.md` | CURRENT | Post-abstract research roadmap and prioritization memo. | Active Nov 2026 strategy series. | 2026-11-12 |
| `strategy_2026-11/post_abstract_catchup_2026-11-13.md` | CURRENT | Catch-up summary of post-abstract probe and cohort findings. | Active Nov 2026 strategy series. | 2026-11-13 |
| `council_review_2026-11/HUMAN_READABLE_SYNTHESIS.md` | CURRENT | Human-readable synthesis of the tiered multi-agent council review of Custom_MADI physics, numerics, acquisition design, and paper strategy. | Full tiered reports in `council_review_2026-11/` (`FINAL_MASTER_REPORT_v2.md`, `tier1_workers/`, `tier2_frontier/`). | 2026-11 |

---

## 4. Active Study Directories (`analysis/`)

| Directory | Purpose | Key Outputs / Status | Era |
|---|---|---|---|
| `analysis/cdmd_cohort/` | Human CDMD cohort fitting, FreeSurfer ROI extraction, fine-grid analysis, NEXI/Mezzano comparison, sphere-exchange comparison, and Springer discrepancy tests. | Active cohort pipeline. | Oct–Nov 2026 |
| `analysis/cdmd_delta_comparison/` | Old v4 (`madi_cdmd_d8_D19-49_oldlib.npz`) vs remediated v5 library and delta-subset comparisons on CDMD. | Active comparison study. | Oct 2026 |
| `analysis/two_delta_hypotheses/` | Systematic testing of two-`Delta` identifiability hypotheses. | Active study. | Oct–Nov 2026 |
| `analysis/adaptive_protocol/` | A-optimal / minimax adaptive PGSE protocol optimizer (`core.py`, `aopt.py`, `run.py`, `validate.py`). | Active protocol-design tool. | Oct–Nov 2026 |
| `analysis/fse_v184_testE/` | Preclinical FSE-DWI (`FSE-DWI_11-03-2026_v184_testE*`) analysis. | Active preclinical study. | Nov 2026 |
| `analysis/post_abstract_strategy/` | Post-abstract deep dives: `probes/` (incl. harmonized `c2_sub01_prep_harmonized.py`), `work/`, `paper/`, `explainer_v3/`, `alternative_substrate_comparison/` (Nov 18–20), `lab_meeting_2026-11-20/review/magnitude_cortical_provenance.md`, and figure suites. | See `analysis/post_abstract_strategy/README.md`. | Nov–Dec 2026 |
| `analysis/exploratory_notebooks/` | Interactive Phase-2 Fisher notebooks (`phase2_single_delta_explorer.ipynb` [CURRENT], `phase2_barebones.ipynb` [CURRENT], `phase2_multi_delta_*.ipynb`, `shard_viewer.ipynb`, `prod_inter_fisher_analysis.ipynb` [SCRATCH]). | See notebook classifications in Section 7 below. | Sep 2026 |
| `analysis/sandbox/` | Track 0 exploratory sprints, one `<YYYY-MM-DD_slug>/` folder each (`STATUS.md` with `Track: exploratory`, `LAB_NOTES.md`, `TRIAGE_MEMO.md`); see [`exploratory_sprint.md`](agent_workflows/exploratory_sprint.md). | Un-audited, Class 2 only; never sealed or folded into the RDR. Archive-eligible once `complete`/`abandoned`. | Dec 2026 → |
| `analysis/outputs/` | Derived diagnostic outputs (`edema_refit_rhoV2x/`, `crlb_vs_b/`, `interp_to_equation/`, `option1_bretthorst/`). | Separate from primary NIfTI maps in `data/outputs/`. | Sep–Nov 2026 |

---

## 5. Immutable Provenance (`docs/provenance/`)

| Document | Purpose | Status / Notes | Date |
|---|---|---|---|
| `provenance/golden_v1_schema_sync_2026-12-03.md` | Bitwise verification & `GeometryStats` schema sync record for `tests/physics_audit/data/cpu_gpu_golden_v1.npz`. | Executed 2026-12-03. | 2026-12-03 |
| `provenance/reorg_2026-12_manifest.md` | Full deletion, duplicate-scan, and archive manifest for the Dec 2026 repository reorganization. | Executed 2026-12-03. | 2026-12-03 |
| `provenance/bookkeeping_2026-09-26/` | September 2026 project state report and cleanup recommendations. | Historical snapshot. | 2026-09-26 |
| `provenance/finite_geometry_acceptance.md` | Incident, diagnosis, and restart scope for finite-geometry packing rejection. | Retained audit trail. | — |
| `provenance/p0_pilot_validation.md` | Original restricted pilot validation. | Superseded for schema precision by `p0_v5_pilot_validation.md`. | 2026-08-03 |
| `provenance/p0_sol_execution.md` | P0 Sol execution record, including historic v4 commands. | Retained execution audit. | 2026-08-11 |
| `provenance/p0_v5_pilot_validation.md` | v5 schema/storage/provenance pilot result. | Accepted v5 pilot evidence. | — |
| `provenance/p0a_full_facet_validation.md` | Full-facet SI geometry certification. | Production-geometry evidence. | — |
| `provenance/p0b_si_geometry_reference_validation.md` | Five-million-cell SI geometry-reference validation. | Production-geometry evidence. | 2026-08-03 |
| `provenance/physics_fidelity_audit.md` | Pre-SI audit of the old universal artifact and implementation. | Superseded operationally by SI remediation. | 2026-08-02 |
| `provenance/reorg_plan.md` | Earlier executed documentation/code reorganization record. | Executed; superseded by `reorg_2026-12_manifest.md`. | — |
| `provenance/si_interim_update.md` | Interim SI remediation status and decisions. | Historical milestone. | — |
| `provenance/v5_crn_diagnostic.md` | Pilot CRN correlation measurement and limitations. | Figures in `provenance/figures/v5_crn_diagnostic/`. | 2026-08-12 |
| `provenance/v5_fast_classifier_launch_readiness.md` | Exact-cache validation and production launch-readiness result. | Retained launch evidence. | — |
| `provenance/v5_stencil_probe.md` | Restricted production-grid derivative-noise/CRN probe. | Figures in `provenance/figures/v5_stencil_probe/`. | — |
| `provenance/figures/{fisher_phase3,fisher_phase4,v5_crn_diagnostic,v5_stencil_probe}/` | Retained provenance figures, CSVs, and JSON tables. | Tracked in git as surviving evidence. | Aug–Sep 2026 |

---

## 6. Archive (`docs/archive/`)

| Document | Classification | Purpose | Superseded By |
|---|---|---|---|
| `archive/identifiability.md` | STALE PLAN | Pre-v5 Fisher/identifiability user guide. | `fisher_phases/fisher_crlb_analysis_plan.md` & `madi/fisher_crlb.py` |
| `archive/joint_bayesian_fitting_plan.md` | STALE PLAN | Deferred `bayes-joint` fitter proposal. | `fisher_phases/marginal_s0_fisher_crlb_implementation_plan.md` |
| `archive/madi_checklist.txt` | STALE PLAN | Historical project checklist. | SI/v5 completion records |
| `archive/p0_full_rebuild_plan.md` | STALE PLAN | Pre-submission 369-shard production plan. | Executed v5 production build |
| `archive/v5_pilot_runbook.md` | STALE PLAN | Pre-run v5 pilot procedure. | `provenance/p0_v5_pilot_validation.md` |
| `archive/v5_schema_prebuild_note.md` | STALE PLAN | Pre-build v5 schema/storage specification. | Built v5 schema & pilot validation |
| `archive/v5_stencil_probe-instructions.md` | STALE PLAN | Pre-launch stencil-probe instructions. | `provenance/v5_stencil_probe.md` |
| `archive/shard_viewer.ipynb` | SCRATCH | Historical shard-inspection notebook. | `analysis/exploratory_notebooks/shard_viewer.ipynb` |
| `archive/terminal_command_history.txt` | SCRATCH | Personal command log. | Historical scratch only |

---

## 7. Classified Notebooks & Governance Notes

- `madi/fisher_crlb_preregistration.json` is the authoritative pre-registration for Fisher/CRLB work and carries its own `amendment_log`.
- `analysis/exploratory_notebooks/phase2_single_delta_explorer.ipynb` (**CURRENT**): interactive read-out of Phase-2 Fisher quantities at a single node; imports `madi.fisher_crlb` and `scripts.fisher.run_fisher_phase2`.
- `analysis/exploratory_notebooks/phase2_barebones.ipynb` (**CURRENT**): minimal single-node read-out with all acquisition limits off (`G_MAX`, `TRUST_FLOOR`, `RICIAN_MIN`, `AVERAGES`).
- `analysis/exploratory_notebooks/prod_inter_fisher_analysis.ipynb` (**SCRATCH**): predates `madi/fisher_crlb.py` and reimplements gradient/Fisher math; retained unedited with a warning header. Do not compare its numbers with Phase-1/Phase-2 outputs.

---

## Amendment Log

- **2026-12-16:** Added the Track 0 exploratory sprint workflow ([`agent_workflows/exploratory_sprint.md`](agent_workflows/exploratory_sprint.md)) and the `analysis/sandbox/` zone to the governance summary and Section 4.
- **2026-12-03 (P0 Hygiene):** Recorded `s0_ref`-anchored `--fit-s0` & GPU parity update in `fitting_methods.md`, harmonized Connectome 2.0 `sub-01` `mag none` + `T1w` cortical mask prep (`c2_sub01_prep_harmonized.py`), and `provenance/golden_v1_schema_sync_2026-12-03.md`.
- **2026-12-03:** Updated paths after the December 2026 repository reorganization (`fisher_phases/`, `method_reviews/`, `strategy_2026-11/`, `council_review_2026-11/`, `provenance/bookkeeping_2026-09-26/`, `analysis/exploratory_notebooks/`), added `provenance/reorg_2026-12_manifest.md`, and indexed all October–November 2026 studies (`cdmd_cohort`, `cdmd_delta_comparison`, `two_delta_hypotheses`, `adaptive_protocol`, `fse_v184_testE`, `post_abstract_strategy`, and `council_review_2026-11`).
