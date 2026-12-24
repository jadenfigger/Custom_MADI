# C2: matched-b cortical diffusion-time dependence (ds008771) · 2026-12-22
- **Status:** `complete`
- **Track:** `exploratory` (formal campaign study, Class 2; outside the Track 0 sandbox)
- **Scientific question:** Does the diffusion-time response of human cortex show reproducible anatomical organization at matched b, and does S1 resemble V1 or M1? Feeds C3 and the campaign synthesis.
- **Key inputs / code / dependencies:** `data/subjects/connectome2_ds008771/`, `data/external/ds008771_labels_regen/`, `ANALYSIS_PLAN.md` (locked), `config.json`, `scripts/`
- **Current outcome / takeaway:** Locked analysis: the regional pattern is shared across people (p = 0.0001 at both b), but the frozen reproducibility rule is **not met** (visit-to-visit map r 0.58 and 0.61, needed 0.70). S1 is nearer M1 than V1 at b = 5000; unresolved at 2500. Exploratory: the 12 to 27 ms response is larger and far more repeatable (visit r 0.98).
- **Folded into `research_decision_record.md`?** `no`
- **Safe to archive?** `no`: C3 reads `outputs/`. `work/` (5.6 GB) can be regenerated
- **Owner / last updated:** Claude (Opus 5.6) for the PI · 2026-12-22
