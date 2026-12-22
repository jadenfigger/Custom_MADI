# Williamson 2019 DEXSY dataset feasibility audit · 2026-12-16
- **Status:** `complete` (stopped for PI review)
- **Track:** `operational`
- **Scientific question:** Can the public eLife 51101 fixed-cord DEXSY files support the PI briefing 2026-12-16 §5/§8 shared-recovery (rank ≤ 2) test, and is that test physically interpretable? This feeds the PI's decision on whether to authorize the analysis.
- **Key inputs / code / dependencies:** `data/external/williamson_2019_dexsy/` (gitignored; CC0 source data plus MIT author repos; hashes in `data_manifest.json`); `inspect_dataset.py` → `inspection_output.txt`. No experimental analysis, fitting, rank or SVD was run on the signals.
- **Current outcome / takeaway:** Preregistered: none. Feasibility verdict **REVISE**. Linear, unnormalized real-channel 21×21 grids are present per repeat for 6 fixed cords, plus 4 delipidated controls. The test needs a symmetric subspace formulation, a bath mask, delipidated-control calibration and a synthetic power and null study before unblinding. Acquisition order is the key unknown. See `FEASIBILITY_REPORT.md`.
- **Folded into `research_decision_record.md`?** `no`
- **Safe to archive?** `no` — awaiting PI review
- **Owner / last updated:** Claude Code (Opus 5.5) · 2026-12-16
