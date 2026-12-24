> **Done 2026-12-23.** Stage B was run following these steps; see `REPORT.md`. Kept as the record of the stop.

# Resuming C3 at Stage B

**Why it stopped (2026-12-22 11:26):** C1 had no STATUS.md or REPORT.md. C2's STATUS said `active` and it had no REPORT.md. Only file names and C2's STATUS header lines were read; no plan, log, table or result.

**Start when**, for both studies: STATUS says `complete`, REPORT.md exists, its verification passed, and a parcel x participant table exists.

1. `python scripts/09_freeze.py check` must print `OK`. If not, stop and find out what changed.
2. Read each study's plan and STATUS *before* its results. Note the declared primary timing metric, its sign, the conventional diffusion columns, exclusions, and whether C1 considers its b/time coupling resolved.
3. Write `stageB/adapter.json` (format in the header of `scripts/08_stageB.py`), quoting the sentence that defines each metric. Set `sign` so positive = signal falls with longer diffusion time at matched b. Confirm C1 = DK and C2 = DKT from their outputs; **if C2 regenerated labels with another atlas, record an amendment.**
4. From the repo root: `PYTHONDONTWRITEBYTECODE=1 python analysis/2026-12-22_C3_cortical_biology/scripts/08_stageB.py analysis/2026-12-22_C3_cortical_biology/stageB/adapter.json`
5. Check that hemisphere and region names matched: `n_parcels` should be 68 (DK) and 62 (DKT) unless a study excluded parcels.
6. Answer the six questions with the plan's rules, make the cortical and counterexample figures, and only then run the four listed secondary maps.
7. Update REPORT.md and STATUS.md. Anything decided after seeing outcomes goes in `AMENDMENTS.md`.

Rebuilding from scratch: scripts 01, 02, 03, then 04-06 (04 and 05 take arguments; see headers), then 07. Tests: `python -m pytest -q -p no:cacheprovider analysis/2026-12-22_C3_cortical_biology/tests` (7).
