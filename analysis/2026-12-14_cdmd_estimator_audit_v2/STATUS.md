# CDMD voxel-level estimator audit v2 (RDR §4.1 steps 1–4) · 2026-12-14
- **Status:** `active`, with Stage B paused (see below).
  - The Stage A gate first returned STOP-T. After the PI approved deviations 1–2 it reads CONTINUE.
  - The PI replied `approved, run` on 2026-12-14, and Stage A ran from commit 6531f8f (3.06 h of the 4.5 h cap).
  - Locked read-only: `prereg.md` SHA-256 ed0fe97accc8ca523588c844aa0b56af4636c9519364d385f13dfeecb4e84823.
  - Locked read-only: `config/audit_config.json` SHA-256 47f8ba623964541197c6cf9cee5c8abf1e9da8df19516428d02bf32918584018.
- **PAUSED 2026-12-15 (PI request), Stage B partly done.**
  - Stage B was launched at 80df01a under deviation 1. It was stopped cleanly by the session at 12,281 s (3.41 h),
    after 126 finished jobs; the per-part counts are in `run_log_stageB.txt`. The variants part was in progress.
  - No process is left running. Every `raw/B` job has both its `.npz` and its `.json` completion marker, so there are
    no partial outputs.
  - **To resume:** run `PYTHONDONTWRITEBYTECODE=1 python run_stage.py --stage B > run_log_stageB_resume.txt`.
    - Write to a new log; the old one must not be overwritten.
    - Finished jobs are skipped by the provenance check.
  - **Cap:** the runner's 8 h wall cap counts from each launch, but the prereg cap is 8 h in total. The resumed run
    must finish within the 4.59 h that remains; stop it by hand if it would exceed that.
  - **Then:** run `verify --stage B`, write REPORT.md, commit and send the briefing.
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
- **Current outcome / takeaway:** Preregistered (Stage A):
  - **Gate:** STOP-T. All 12 integrity failures come from one verifier check that applies an absolute 1e-9 to the ρ
    column (~10⁶). The relative differences are ≤ 4e-15, and all 28 jobs meet the prereg §3 replay tolerances; see
    `REPORT.md`.
  - **Other gate criteria:** all pass.
  - **Step 1:** the replay reproduces 76/91 and the RDR margins.
  - **Step 2:** the mechanism SURVIVES (M1 14/14, M2 6/6 schemes). Its geometry share is within-v_i-band (π), not
    between-band packing (P).
  - **V4:** Class 2, because its Rician bound is 0.251 against the 0.25 limit.
  - **Steps 3–4:** unanswered.

  Exploratory: none.
- **Folded into `research_decision_record.md`?** `no`
- **Safe to archive?** `no` (active study)
- **Owner / last updated:** Claude Code · 2026-12-15
