# C | Local GO, BLOCKED-SOL

No production data, canary, jobs or scientific verdict. The next local command is `python sol/control.py verify` from this directory. Then follow [the handoff](sol/HANDOFF.md). The missing inputs are authorized site access, approved storage and transfer/retrieval procedures, CPU environment availability and allocation limits. All 7,620 keys in [jobs.json](sol/jobs.json) remain pending.

## Verification sign-off

I reviewed [83 passing checks](logs/gate01/verification.csv) and [raw numerical evidence](logs/gate01/evidence.json). Release hash [ee912bf432dcd7542f6754fde9bdc2e12c81e56f2d35b2d70ec50c29549a61ca](logs/gate01/receipt.json) covers the [manifest](logs/gate01/manifest.json), verification JSON and CSV, evidence and corruption fixture. Configuration and local environment are locked. This sign-off allows site validation only. Production requires the separate canary and numerical audit.

|Maximum discrepancy|Observed|Limit|
|---|---:|---:|
|Relative spectrum|3.39e-16|1e-10|
|Mass|1.49e-12|1e-9|
|Sealed rectangle against cosine basis|1.51e-5|5e-5|
|Permeable x slit against lumped weak form|5.75e-5|1e-4|
|Spatial change, signed echo|5.85e-5|1.25e-4|
|Time change, signed echo|6.02e-5|1.25e-4|
|A minus B change|3.89e-6|5e-5|
|Additional h=1/64 corner|2.61e-5|1.25e-4|
|Independent profile minimum, chi squared|5.77e-12|1e-4|

The uniform-grid pilot missed the spatial threshold. [Sealed](logs/probe0.txt) and [permeable](logs/probe1.txt) runs are retained. Grading near crack tips fixed this without changing thresholds. The cache initially failed to publish a hard link. A dense-grid transcription error included w=2, corrected before production. The final run used the corrected configuration and 35 checksummed propagation records prefixed 753a948f5fe06b6c. [Implementation history](config/numerics.md).

The tiny coarse interpolation test showed maximum absolute bias 0.00186, about 75% of primary noise SD. This is separate from PDE convergence and does not estimate full-panel bias. Retain the dense decoder. Synthetic noisy median error was 0.00156. The Python report path was smoke-tested with synthetic arrays in temporary storage. The site scripts have not run. Production limits and refit sensitivity are pending.

## Measured local cost and provisional sizing

One thread per worker, at most three concurrent refinement workers. Final cached propagation times sum to 410.5 worker seconds. The verification process peaked at 253,759,488 bytes, excluding separate refinement workers. Three timed repeats after warmup follow. The x benchmark uses w=3, P=.04, D=1.5, gap 2, b=3, h=.125, dt=.05.

|Unit|Median seconds|Worst seconds|Raw result bytes|
|---|---:|---:|---:|
|Training echo|0.629|0.703|8|
|Reference echo|2.263|2.385|16|
|Factorization, L only|0.0292|0.0405|1323128|
|Reused solve|0.00140|0.00164|75392|
|16 one-arm fits|2.031|2.042|73728|

A single finer x A training-style solve at h=1/64 took 132.4 seconds. A conservative serial planning scenario allows twice that time for halved dt, a factor of four for reference stepping and twofold contingency, about 2,120 seconds per fine x shard. For 760 reference x shards that is about 448 core-hours. Allowing 160 seconds each for 1,260 training x shards adds 56 hours. About 753,000 coarse-equivalent arm fits at twice 2.042/16 seconds add 53 hours. Budget roughly 600 core-hours before site measurement, excluding queue delays and retries. This is an estimate. No fine reference peak RSS was measured. Require site seff on the first expensive shard before release of the rest.

[Replay](README.md) · [Protocol](prereg.md) · [Site evidence](sol/guide-map.md) · [State](state.json)
