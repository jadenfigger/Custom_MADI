# Study C

Use PowerShell in this directory. See [current status](status.md), [preregistration](prereg.md), [implementation details](config/numerics.md), [site requirements](sol/guide-map.md) and [handoff](sol/HANDOFF.md). Local dependencies are locked under environment. Thread limits are set before numerical imports.

```powershell
python study.py verify logs/replay01
python study.py profile logs/profile01.json
```

Choose unused names on every rerun. Verification revalidates signed cache files for unchanged refinement kernels. For a completely cold rerun use a clean copy with empty logs. Optional parallel precomputation uses three worker processes with OPENBLAS_NUM_THREADS and OMP_NUM_THREADS set to 1 and python -m tests.refine. Never run concurrent writers for the same key. Inspect all CSV rows and evidence before signing the receipt. Changes to sources, tests, environment records or config invalidate release. No production on this computer.

The only estimator interface is Library.fit(y,sd) with a training library. design.py defines shot ordering and errors. physics.py supplies uniform controls, graded.py the finite volumes, reference.py the independent solver. tests/weak.py implements a separate slit discretization. production.py handles signals, calibration, blind fits and integrity. outcomes.py joins physical labels after fitting. return_driver.py runs check, analyze and report, refusing an existing report folder. The default report destination is reports/<return ID>/final.md.

Logs include uniform probes and graded pilot runs, followed by hash-prefixed unmodified refinement results. Verification seconds measure elapsed time since the preceding assertion in that block, including shared setup at the first check. Cached propagation costs are in the individual JSON receipts. In verification, zero is the expected absolute discrepancy or violation count, except resource ceilings. Noisy recovery and optimizer agreement are software checks only.
