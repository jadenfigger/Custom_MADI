# P1 · No-learning head-position check (CDMD rescans) · 2026-12-23
- **Status:** `complete` (Stage B run once after the PI's `approved, run`)
- **Track:** `exploratory`
- **Scientific question:** When people are repositioned and rescanned the same day without learning, does apparent mean diffusivity change with head position as a gradient error predicts? Feeds the decision on the learning/head-position paper.
- **Key inputs / code / dependencies:** `data/subjects/cdmd/` (read-only); saved C1 anatomy (`work/anat_*.npz`) and L1 outputs; `ANALYSIS_PLAN.md`, `GATES.md`, `REPORT.md`, `FREEZE.json`, `scripts/`
- **Current outcome / takeaway:** Preregistered: inconclusive. Slope 0.73 (95% CI -0.26 to 1.72; expected 0.72); near-isocentre check failed. Exploratory: excess scatter looks like signal offsets between runs; a fit without b = 0 leans toward a position effect but cannot change the outcome.
- **Folded into `research_decision_record.md`?** `no`
- **Safe to archive?** `no` — awaiting PI review
- **Owner / last updated:** Claude Code agent · 2026-12-23
