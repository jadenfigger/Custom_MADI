# Inversion directions (E-DIR) · 2026-12-16
- **Status:** `complete`
- **Track:** `exploratory`
- **Scientific question:** Which single tissue or measurement changes move the A1 (Δ19) and A2 (Δ49) V0 estimates in opposite directions by an appreciable amount, and does a raw 60→70 s⁻¹ rate contrast stay distinct from geometry/nuisance directions in noise units? Feeds the choice between estimator comparisons and additional measurements (Class 2 only).
- **Key inputs / code / dependencies:** cap 60 min local wall (incl. closeout), 1 process, ≤6 CPU threads, ≤6 GB RAM, ≤150 MB new disk; `data/libraries/madi_cdmd_d8_D19-49.npz` (original, read-only); read-only import of `analysis/2026-12-14_cdmd_estimator_audit_v2/src/core.py` + `config/audit_config.json` for a cross-check; sandbox script `edir.py`.
- **Current outcome / takeaway:** Preregistered: none. Exploratory (Class 2): the 60→70 six-shell change is nearly collinear with a ~6% packing decrease, and the opposite A1/A2 rate responses come from posterior geometry-mass shifts (within-geometry rate ≈ +10 in both arms); see `TRIAGE_MEMO.md`.
- **Folded into `research_decision_record.md`?** `no (exploratory; never folded)`
- **Safe to archive?** `yes` — sprint complete; nothing imports from here
- **Owner / last updated:** Claude (agent) · 2026-12-16
