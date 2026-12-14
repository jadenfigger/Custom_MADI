# ds008771 download + metadata manifest · 2026-12-13
- **Status:** `complete`
- **Scientific question:** Is OpenNeuro ds008771 (Uhl Connectome 2.0 NEXI cohort) complete and protocol-exact enough to act as the untouched independent human transfer target (RDR §5)? Can the published Corner / Mid-Range / XAI-reduced subsets be formed exactly? This feeds the locked transfer prediction.
- **Key inputs / code / dependencies:** `data/subjects/connectome2_ds008771/` (v1.0.5, not in git); `verify_metadata.py` (headers/bval/bvec/JSON only); `provenance/download_ds008771.py` + `download_manifest.tsv`; Uhl et al. arXiv 2509.09513v3 Table 1 and Fig. 5 (protocol design only).
- **Current outcome / takeaway:** Preregistered: none (metadata only; no fits, no outcomes inspected). Exploratory: v1.0.5 has 915 of 927 files verified. The 12 failures are sub-01 and sub-02 dseg/xfm derivatives (S3 403). All 15 visits are complete. The 14 two-session visits match Table 1 exactly and contain all four published subsets at the stated DWI counts. sub-08 is a 4×-direction XAI-only high-res visit. δ is not in the sidecars, and b12500 lies above the library grid. Details in REPORT.md.
- **Folded into `research_decision_record.md`?** `no`
- **Safe to archive?** `no` — it holds the provenance manifest, and the RDR §5 prediction still has to be locked from it.
- **Owner / last updated:** Claude (Opus 5.5) for Jaden · 2026-12-13
