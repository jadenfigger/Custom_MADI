# Preprocessed-data test: running status (updated by the lead as steps finish)

Last update: 2026-11-13, end of session.

## Done
- `ds006181` surveyed (report `agent_reports/P1_ds006181_survey.md`): CC0; one subject (sub-01); same protocol and
  b-values as `ds007739`; raw runs plus one merged preprocessed 4D file; no JSON, masks, noise map or gradient-deviation
  file. Pipeline code path: optional MP-PCA (default off), Gibbs, topup, eddy, gradient-nonlinearity unwarp with
  Jacobian scaling. Whether MP-PCA / Rician correction were applied is not stated.
- Whole dataset downloaded to `data/subjects/connectome2_ds006181/` and verified (sizes, `gzip -t`; report
  `agent_reports/P2_ds006181_download_headers.md`). Volume order of the preprocessed file: PA b0 [0,10), D30 low b
  [10,125), D30 high b [125,470), D13 high b [470,746), D13 low b [746,896).
- Decision rule written before any image was on disk: `work/PREPROCESSED_TEST_PREREGISTRATION.md` (18:57:24).
- Shell maps prepared with `probes/c2_sub01_prep.py`: `work/c2raw_sub-01_maps.npz` (raw, run shifts 0.13/1.80/0.55 mm)
  and `work/c2pre_sub-01_maps.npz` (preprocessed).

- Fits done (P3; `work/preproc_test.log`, `preproc_test_fits.csv`, `preproc_test_ratios.csv`, `preproc_test_signals.csv`;
  report `agent_reports/P3_preproc_fits.md`). Class-median V for preprocessed sub-01 = 0.3717 pL in all six primary
  variants: ratio 0.493 (a = 1) and 0.421 (a free) against CDMD. Raw sub-01: 0.372-0.402 pL. Rule threshold for
  "survives" was <= 0.65. Out-of-sample chi2 of the CDMD cell on sub-01: 38-46 (pre), 40.6 (raw).
- Lead's own checks (`probes/c2_sub01_lead_checks.py`, `work/c2_sub01_lead_checks.log`): independent refit reproduces
  the numbers; CSF-core diffusivity 3.12 / 3.04 (pre), 3.07 / 2.97 (raw); sigma(pre)/sigma(raw) = 0.926; floor ratio
  F = 0.94-1.04. The subagent's first ventricle mask had only 1-6 voxels and is not usable.
- P5 same-person check: no evidence sub-01 is sub-02 or sub-03 (low confidence; registrations not robust).
- P6 T1 grey-matter mask: not usable (intensity-only segmentation without bias correction).

- P4 model race done (`work/matched_models_preproc.log`): cell library out-of-sample chi2 38-46 (CDMD -> sub-01) against
  4.4-5.4 for SMEX; sub-02 reproduces the earlier race.
- T5 red-team: PARTIAL report (`agent_reports/T5_redteam_preproc.md`): code review clean; three procedural caveats;
  its independent map rebuild and refit were not finished. The lead ran the planned robustness checks instead
  (`probes/c2_sub01_robustness.py`, `work/c2_sub01_robustness.log`): ratio 0.39-0.53 under all perturbations.
- VERDICT: survives preprocessing (all six primary ratios 0.42-0.49; threshold 0.65).
- Documents updated 13 Nov ~07:30: memo section 12.9 (new), section 0 box (new first paragraph), notes in 12.6 rank 1
  and 12.7; explainer (short version, table rows, What is still weak, Next steps).

- F3 fact-check done (`agent_reports/F3_factcheck_section12_9.md`): about 165 claims, 4 wrong and 15 imprecise;
  all corrections applied to memo section 12.9, the section 0 box, the explainer and the paper outline (13 Nov ~08:00).

TASK 1 IS COMPLETE except: the red team's independent rebuild of the maps from the NIfTI files and its own refit
(`probes/redteam_preproc_maps.py`, `redteam_preproc_fit.py`) did not finish; recorded as pending in memo 12.9.

## Task 2 (paper draft) in `analysis/post_abstract_strategy/paper/` -- FIRST DRAFT COMPLETE (13 Nov)
- `README.md` lists the files. Outline, figure/table plan, Methods, Results A (CDMD), Results B (cross-protocol),
  Introduction, Discussion, Conclusion, abstract draft, 53 references with reading levels, merged `SOURCES.md`,
  `TODO_ANALYSES.md` (missing analyses, reading owed, file disagreements).
- Consistency check F4 (`agent_reports/F4_paper_consistency.md`): about 280 items, 8 wrong and about 14 imprecise;
  corrections applied to the drafts, and a correction paragraph added at the end of memo section 12.9 (the "1.55x" of
  section 12.1 is a ratio of arm means; worst single pairing 1.28x).
- `RESULTS_B_draft.md` was written by the lead from the subagent's sources table (the drafting subagent was stopped by
  the usage limit; a partial draft of its own may have been overwritten).

## Still open
- Red team's independent rebuild of the sub-01 maps and refit (T5 partial).
- Everything in `paper/TODO_ANALYSES.md`; in particular nothing involving all 14 subjects was run.
- Needs Jaden or the PI: email to the authors of Chan et al. 2025 (doi 10.1162/imag_a_00544); go-ahead for cohort runs.
- Nothing committed; `docs/INDEX.md` not updated.
