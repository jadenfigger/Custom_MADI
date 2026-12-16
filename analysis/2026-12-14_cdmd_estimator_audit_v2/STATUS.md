# CDMD voxel-level estimator audit v2 (RDR §4.1 steps 1–4) · 2026-12-14
- **Status:** `complete`. Stages A and B have both run; the study is stopped for PI review (RDR line 369).
  - The Stage A gate first returned STOP-T. After the PI approved deviation 1 it reads CONTINUE. Deviation 2 left it
    byte-identical.
  - The PI replied `approved, run` on 2026-12-14, and Stage A ran from commit 6531f8f (3.06 h of the 4.5 h cap).
  - Locked read-only: `prereg.md` SHA-256 ed0fe97accc8ca523588c844aa0b56af4636c9519364d385f13dfeecb4e84823.
  - Locked read-only: `config/audit_config.json` SHA-256 47f8ba623964541197c6cf9cee5c8abf1e9da8df19516428d02bf32918584018.
- **Stage B finished on 2026-12-15.**
  - It ran from 80df01a and was paused on PI request after 126 jobs (12,281 s).
  - The resume finished the remaining 22 jobs in 2,276 s (`run_log_stageB_resume.txt`). The total, 4.04 h, is within
    the 8 h cap.
  - `verify --stage B` gives **INTEGRITY: FAIL (16)**: NaN `V4_magnitude_rician` values at zero-magnitude voxels.
    V4 is Class 2; no Class 1 array is affected. See `REPORT.md` and `diagnose_v4_nonfinite_output.txt`.
  - **PI rulings 2026-12-15** (RDR "PI rulings · 2026-12-15 · CDMD estimator audit v2"): Stage B accepted as
    executed; the 16 failures are Class 2 only (V4 invalid as computed; no verifier change, no refit; deviation 3 not
    authorized). Deviations 1–2 and the Stage B pause and resume are entered as rulings.
  - PI briefing: `pi_briefs/2026-12-15_PI_BRIEFING_2.md`. The PI ruled the outcome a milestone: Stage 1 blind audit,
    then Stage 2 reconciliation; no RDR change before `accept RDR update`.
- **Milestone review complete; RDR entry accepted 2026-12-16.**
  - Stage 1 blind audit: `analysis/reconciliation/audits/cdmd_estimator_audit_v2_blind_2026-12/`. Stage 2
    reconciliation: `analysis/reconciliation/audits/cdmd_estimator_audit_v2_reconciliation_2026-12/`.
  - RDR "2026-12-15 | CDMD estimator audit v2 | Section 4.1 steps 1–4" is `status: accepted` with
    "PI rulings · 2026-12-16": scoped retraction and **Hold**; no follow-up authorized.
- **Scientific question:** Does the regional-proxy mechanism (the high-b response with opposite sign in A1 and A2,
  carried by geometry redistribution) survive voxelwise estimation and regional-median aggregation? Is nuisance
  attribution defensible? Do one-factor estimation changes improve known-change recovery without adding false
  differences? This feeds the RDR §4.1 decision at line 170.
- **Key inputs / code / dependencies:**
  - Data and fits (read-only): `data/subjects/cdmd/` (madi-prep arms and per-direction real-part source),
    `data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz` (and the original library for the RDR §2 check),
    `analysis/cdmd_cohort/finegrid/fits`, `analysis/cdmd_cohort/outputs/sigma/sigma_summary.csv`.
  - Code reused: `scripts/fit_data.py`, `madi.fitters`.
  - Authority: ruling `research_decision_record.md:357-369`.
  - Supersedes the v1 scaffold `analysis/2026-12-14_cdmd_estimator_audit/` (6150cfd).
- **Current outcome / takeaway:** Preregistered (Class 1), citations in `REPORT.md`:
  - **Stage A:** gate CONTINUE; mechanism SURVIVES (M1 on full masks, M2 in 6/6 schemes).
  - **Step 3:** attribution **UNSTABLE**. The cortical cross-arm-reference opposite count ranges 0–79/91 across
    schemes × cutoffs × treatments; the primary value is 17/91 with 0.4 % unsupported mass. The A8-weight check gives
    2/91.
  - **Step 4:** no Class 1 variant (V1–V3) removes the inversion or improves recovery, so line-170 branch 1 is not
    flagged. The acquisition comparison is not justified for any Class 1 estimator.
  - The verifier records line 170 "retract that mechanism": True.

  Exploratory (Class 2), reported apart:
  - V4 is invalid as computed (NaN at zero-magnitude voxels).
  - V1s, V2s, V4u, V4s, the SNR association and low-retention erosion levels.
- **Folded into `research_decision_record.md`?** `yes` (accepted 2026-12-16; RDR "PI rulings · 2026-12-16")
- **Safe to archive?** `no` (not yet assessed; needs an approved housekeeping sweep)
- **Owner / last updated:** Claude Code · 2026-12-16
