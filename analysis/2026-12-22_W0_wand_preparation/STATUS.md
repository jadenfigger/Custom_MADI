# W0 shared WAND preparation — 2026-12-22
- **Status:** `complete` (released 2026-12-23)
- **Track:** `operational` (campaign Class 2)
- **Scientific question:** Establish independently QC-reviewed common cortical predictors for W1–W3 without testing their hypotheses.
- **Key inputs / code / dependencies:** WAND inventory, official GIN data (commit `ec6aee8`), official eddy derivatives, FastSurfer, ANTs, DIPY. See HANDOFF.md.
- **Current outcome / takeaway:** Eligible: W1 125, W2 128, W3 rest 32, W3 visual 31. Warning: `H` correlates with the noise level (median r = 0.75 between people); use it only with `H_rc` and `sigma_rel`. A stable variant `H_b0w` is supplied; which one is primary awaits the PI.
- **Folded into `research_decision_record.md`?** `no`
- **Safe to archive?** `no` — W1–W3 read its tables.
- **Owner / last updated:** W0 preparation agent — 2026-12-23
