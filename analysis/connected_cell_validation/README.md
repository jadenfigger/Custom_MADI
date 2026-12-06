# Connected-cell validation of Voronoi MADI V_app

This folder holds a self-contained Monte Carlo study. The question: does MADI's fitted cell volume track the whole-cell volume of a soma connected to processes through open junctions, with no membrane crossings (κ = 0)? Or does it track the soma, or local confinement? The study also asks whether apparent exchange appears at κ = 0, and whether the two acquisition timings agree.

**Where to start:**
- `DESIGN.md`: the preregistration.
- `INTERFACES.md`: the code contract.
- `docs/AMENDMENTS.md`: every change since freezing.
- `sol/SOL_RUNBOOK.md`: how to run on ASU Sol.
- `STAGE2_HANDOFF.md`: how to resume and analyse.
- `RC_GUIDE_INDEX.md`: the RC guide sources for every cluster decision.

**Layout:**
- `ccv/`: simulator, runner, merger and checks. Runs on Sol.
- `manifest/`: run lists and identity hashes.
- `sol/`: Slurm scripts, archive builder and runbook.
- `stage2/`: fitting and validation. Local only.
- `tests/`: the test suite.
- `local_cache/`: local smoke outputs. **These are not data.**

**Tests:** run `python -m pytest -q tests` from this folder.
