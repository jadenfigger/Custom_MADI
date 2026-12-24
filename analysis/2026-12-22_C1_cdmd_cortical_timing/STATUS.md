# C1 · CDMD cortical diffusion-time organization · 2026-12-22
- **Status:** `complete`
- **Track:** `operational` (campaign experiment C1, Class 2)
- **Scientific question:** Does the diffusion signal's change with diffusion time have reproducible anatomical organization across human cortex, and is S1 closer to V1 or to M1? Feeds C3 and the campaign synthesis.
- **Key inputs / code / dependencies:** `data/subjects/cdmd/` (read-only; real-valued and matched magnitude, 14 people + 7 rescans), `scripts/prepare_cdmd_inputs.py` (volume reader only), frozen `ANALYSIS_PLAN.md` (hash in `PLAN_FREEZE.json`).
- **Current outcome / takeaway:** Frozen: S1 vs V1/M1 is **unresolved** (within-scan D = -3.63, p = 0.0006, but D = +0.15 across rescans, so the reading rule fails); a group map of timing exists (leave-one-person-out r 0.64 and 0.63) and closely follows cortical thickness. Exploratory: scan error is spatially smooth and shared with white matter; a uniform-cortex null reproduces the map's pattern but at most a third of its size.
- **Folded into `research_decision_record.md`?** `no`
- **Safe to archive?** `no`: C3 reads `tables/`
- **Owner / last updated:** Claude Code · 2026-12-22
