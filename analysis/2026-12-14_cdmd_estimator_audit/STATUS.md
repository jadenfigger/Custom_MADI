# CDMD voxel-level estimator audit (RDR §4.1 steps 1–4) · 2026-12-14
- **Status:** `abandoned` (2026-12-14, before launch; superseded by `analysis/2026-12-14_cdmd_estimator_audit_v2/` after a pre-launch review. That review found that the v1 bands contradicted RDR §3 line 151, and that the config (full masks) disagreed with the prereg (4,096 voxels) for Step 2. The v1 scaffold never ran beyond its smoke test and produced no Class 1 output. Its files are kept unchanged as provenance.)
- **Scientific question:** Does the stored estimator reproduce, and which shell, baseline, nuisance or estimation choices move the A1/A2 cortical k_io ordering? Feeds the RDR §4.1 decision (processing change vs retract mechanism vs keep acquisition comparison).
- **Key inputs / code / dependencies:** `data/subjects/cdmd/derivatives/madi-prep` arms (read-only), `data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz`, `analysis/cdmd_cohort/finegrid/fits`, `scripts/fit_data.py`, `madi.fitters`; ruling `research_decision_record.md:357-369`.
- **Current outcome / takeaway:** Preregistered: none yet. Exploratory: none.
- **Folded into `research_decision_record.md`?** `no`
- **Safe to archive?** `no` (keep it beside v2 until the v2 audit is folded into the RDR)
- **Owner / last updated:** Claude Code · 2026-12-14
