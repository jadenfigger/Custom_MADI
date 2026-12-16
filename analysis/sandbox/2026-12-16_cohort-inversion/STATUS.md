# Cohort-inversion (E-COH): can repeatable rankings both be wrong? · 2026-12-16
- **Status:** `complete`
- **Track:** `exploratory`
- **Scientific question:** Can a simple synthetic population with persistent per-person voxel distributions yield stable within-arm rankings, opposing A1/A2 rankings across visits and appreciable between-person spread at once under the V0 CDMD posterior-mean rule, and how does each arm's ranking relate to known truth? Feeds which explanation class (geometry, rate, normalization/offset) merits a structural, estimator or measurement follow-up.
- **Key inputs / code / dependencies:** cap: 90 min total local wall time, 1 process, up to 6 CPU threads, 6 GB RAM, 200 MB new disk (launch 2026-12-16 15:58 local). Inputs: `data/libraries/madi_cdmd_d8_D19-49.npz` (original), `data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz` (grid sensitivity only), read-only `analysis/2026-12-14_cdmd_estimator_audit_v2/{config/audit_config.json,src/core.py}`. Code: `coh.py`, `p0_verify.py`, `p1_cohort.py`, `p2_conditional.py`, `p3_summarize.py`, `p4_structure.py`, `p4b_local_map.py`; outputs in `out/` (`*.npz` local only). Wall used ≈ 15:58–16:27 (~30 min of 90).
- **Current outcome / takeaway:** Preregistered: none. Exploratory (Class 2): constant-rate cell-size heterogeneity (L2) gives human-scale, repeatable, opposing and wholly spurious A1/A2 rankings via A1's U-shaped K(V) map (sign flips with size centre as predicted); conditioning on true geometry restores rate ordering but not bias. See `TRIAGE_MEMO.md`.
- **Folded into `research_decision_record.md`?** `no (exploratory; never folded)`
- **Safe to archive?** `yes` — sprint closed; nothing imports from here
- **Owner / last updated:** Claude (Opus 5.5) · 2026-12-16
