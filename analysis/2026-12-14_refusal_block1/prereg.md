# Block 1 preregistration | 2026-12-14

Pending PI approval. RDR 298, 329-335 supersedes dossier section 6 on scope.
Hard cap 18 nine-shell batches, one layout per node, one local GPU, no retries.
One separate one-microstep dry check at 177/60/fine cannot produce a signal vector.
Stop on execution failure. Never expand, fit human data or recommend acquisition.

## Design

Use config/design.json in list order. Resolve nominal density from the unique
60/s bank entry matching both nominal pL and recorded packing in the pair CSV.
Regenerate at nominal density and volume. Recorded packing is a check, not a
new density. One layout per node using 26121400 + node, 4096 three-axis
walkers using 36121400 + node. Reuse layout and seed at every rate and
resolution. Common random numbers do not imply Brownian path matching across
resolutions. This small allocation probes local cost, not attainable precision.
Use certified untrimmed A/V, Eq 5, D0 3 um2/ms, exact_cached, fatal escape,
57 ms total (last lobe end), 1 ms storage, rectangular 8 ms lobes, ideal b0.
Mean cosine over axes and walkers of (Y[D+8]-Y[D]-Y[8])*sqrt(.001*b/(D-8/3))/8.

U = .85 node 177 + .15 node 236, V substitutes 227. Save pure vectors,
U-V at 60/65/70, U70-U60, U70-V60 and pure 177 step. Reverse by negation,
identical entries cancel. No ADC exclusion. Later directional target at n16
is at least 80% each way (refusals miss), at most 5% either sign per null.
No scoring, protocol selection or inference here.

## Operational decisions

Require exact schedule, finite integrals, zero initial integral, no escapes,
bank-scaled pp and A/V within 1e-12 and reconstructed rate within 1e-9/s.
Require simulator packing tolerance max(.005,4 point SE,5 spatial SE) and
within .02 absolute of bank to flag material layout differences. Fail closed
on any such violation. Flag maximum occupancy shift over .03 or absolute
coarse-fine difference over .025 on any shell for review. These are rough
screens around several sampling SDs at 4096 walkers, not confidence limits.
Any flag means investigate before reuse. Otherwise return costs for PI review.
Both branches stop. A single block cannot separate discretization from MC
noise or estimate across-block covariance. Occupancy is only a flux proxy.
Analytic free diffusion and sealed transition checks are unit controls only.
No extra control batches. No convergence or scientific verdict.

Smoke projection scales kernel event time by total microsteps plus 18 cold
starts. Initialization and compilation overhead make this a rough scenario.
Record process peak working set and device-wide usage at kernel launch,
which includes other processes and is not a GPU high-water measurement.

## Deviations
