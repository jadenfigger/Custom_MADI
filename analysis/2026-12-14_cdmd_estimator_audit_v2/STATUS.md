# CDMD voxel-level estimator audit v2 (RDR §4.1 steps 1–4) · 2026-12-14
- **Status:** `active`. The revised staged scaffold is implemented and smoke-tested; the study is waiting for the
  PI's `approved, run` at the launch gate.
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
- **Current outcome / takeaway:** Preregistered: none yet. Exploratory: none.
- **Folded into `research_decision_record.md`?** `no`
- **Safe to archive?** `no` (active study)
- **Owner / last updated:** Claude Code · 2026-12-14
