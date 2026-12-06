# Connected-cell validation — interface contract (v1, frozen 2026-12-06 by lead)

Every owner codes against this file. Changes require the lead's edit here first and a line in
`docs/AMENDMENTS.md`. Nothing outside `analysis/connected_cell_validation/` may be written. Existing repository
files are read-only. The `ccv` package must run on Sol with **numpy 1.26 + numba (CUDA) only**
(no scipy, pandas, madi imports inside `ccv/`; scipy is allowed only in `ccv/theory.py`, tests and `stage2/`).
Python 3.11. Code must also run with the local numpy 2.1 / numba 0.63.

## 0. Units (see `ccv/units.py`, lead-owned, authoritative)
um, ms, um^2/ms, um^3 (1 pL = 1000 um^3), kappa um/ms, rates ms^-1 internally, b in s/mm^2 in
metadata and ms/um^2 in arithmetic. Phase = K * (n . dM), dM = Y(delta) + Y(Delta) - Y(Delta+delta),
`K = units.K_TABLE[pair, bcol]`. Snapshot times `units.SNAP_TIMES_MS` (13 values, 6..57 ms).
Step: isotropic Gaussian proposal, component s.d. `sigma = sqrt(2 D ts)` (MADI SI §S.IV.b.1 convention).

## 1. Ownership
| Path | Owner | Content |
|---|---|---|
| `ccv/units.py`, `INTERFACES.md`, `DESIGN.md`, `manifest/*`, `RC_GUIDE_INDEX.md`, `STAGE2_HANDOFF.md`, `stage2/*` | Lead | constants, design, manifest builder, handoff, fitting |
| `ccv/geometry.py`, `ccv/morphologies.py`, `ccv/theory.py`, `tests/test_geometry.py`, `tests/test_theory.py` | Role 1 (geometry, ground truth, transport theory) | primitives, union tests, sampling, volume/area, builders, analytic references |
| `ccv/rng.py`, `ccv/engine.py`, `ccv/signals.py`, `tests/test_engine.py`, `tests/test_physics.py` | Role 2 (simulation engine, waveform/physics validation) | kernels, launchers, reductions, physics gates |
| `ccv/runner.py`, `ccv/merge.py`, `sol/*`, `tests/test_runner_merge.py` | Role 3 (Sol packaging, docs, operational tests) | task runner, atomic shards, strict merger, Slurm, archive |
| `docs/AUDIT_STAGE1.md`, `tests/test_audit_*.py` | Role 4 (adversarial auditor) | independent recomputation, review |

## 2. Geometry data layout (Role 1 produces, Role 2 consumes)
A geometry is a `ccv.geometry.Geometry` dataclass with numpy arrays (C-contiguous):
- `prims: float64 (n_prim, 12)` columns `[type, ax, ay, az, bx, by, bz, r, ux, uy, uz, L]`.
  `type 0` = sphere (center a, radius r; b = a, u = 0, L = 0). `type 1` = capsule = set of points within
  distance r of segment a->b (hemispherical ends), u = unit(b - a), L = |b - a| > 0.
- `nbr_ptr: int64 (n_prim+1)`, `nbr_idx: int64` — CSR list of primitives that **overlap** primitive i
  (min distance between the two solids < 0, i.e. they share interior volume), excluding i.
- `cell_id: int64 (n_prim,)` — connected component of the overlap graph.
- `soma_idx: int64 (n_prim,)` — for each primitive, the index of the soma sphere of its cell, or -1. A point is
  in the **soma region** iff it lies inside its cell's soma sphere; otherwise (inside the union) it is
  **process region**.
- `flag: int8 (n_prim,)` — 1 = locality "flagged" primitive (§5), else 0.
- `meta: dict` — morphology id/params, exact or estimated union volume `V_um3` (+ SE), union surface
  area `A_um2` (+ SE) excluding internal junction surfaces, soma volume, process volume, process radius,
  total process length, number of primary processes, topology string, count of cells, per-cell volumes,
  minimum gap between non-overlapping primitives, sha256 of `prims`.
Validation (`geometry.validate`) must raise if any pair of **non-overlapping** primitives has a gap
`< GAP_MIN = 0.5 um`, if a capsule has L <= 0 or r <= 0, or if a capsule radius exceeds the radius of a
sphere it overlaps.

Required functions in `ccv/geometry.py` (all njit-compatible ones marked *):
- `inside_prim(P, i, x, y, z) -> bool` * : point in primitive (closed).
- `seg_interval(P, i, px,py,pz, dx,dy,dz) -> (has, t0, t1)` * : parameter interval of segment
  p + t d, t in [0,1], inside primitive i (convex, so one interval), clipped to [0,1].
- `inside_union_brute(prims, x) -> bool` (numpy, vectorized over points): reference membership.
- `sample_uniform_in_union(geom, n, rng) -> (xyz (n,3), prim (n,) int64)` — exactly uniform by primitive
  ownership (choose primitive ∝ volume, uniform point inside it, accept with prob 1/m(x), m = number
  of primitives containing x); returned prim = a containing primitive.
- `sample_uniform_in_region(geom, region, n, rng)` — region = dict(kind="capsule_window", prim chain axis
  a, unit u, s0, s1, r): uniform in the union restricted to axial window [s0, s1] along a process axis.
- `union_volume(geom, n, rng) -> (V, SE)` and `union_area(geom, n, rng) -> (A, SE)` — ownership
  estimators (volume: Σ V_i E[1/m]; area: Σ A_i P(surface point not strictly inside another primitive)).
- `exact_volume_area(geom) -> (V, A) or None` — closed forms where available (sphere; soma + straight radial
  capsule chains that do not overlap each other; isolated capsules; capped twins).

`ccv/morphologies.py` builders return `Geometry`: `sphere(R)`, `radial(R_s, n_p, r_p, ell_p, seg_len)`,
`branched(...)`, `capped_twin(geom_connected, gap=0.5)` (same soma, same process radius, process chains
detached by `gap` from the soma surface, process length adjusted so total union volume matches the
connected cell to < 1e-6 relative), `isolated_capsules(r, ell)`, `locality_pair(variant, d_enc, D, ...)`
-> (geom_A, geom_B, start_region). Process directions: octahedral (6), tetrahedral (4), icosahedral (12)
unit vectors. Radial processes start at axial distance `d0` from the soma centre with their start ball
inside the soma and no process-process overlap (|d0| chosen by builder, recorded in meta).

## 3. Engine (Role 2)
`ccv.engine.run_batch(prims, nbr_ptr, nbr_idx, cell_id, soma_idx, flag, x0 (n,3) f8, prim0 (n,) i8, D, ts_ms,
                      seed, batch, device, mode="cell"|"free"|"lattice", lattice=(R, a) | None, p_cross=0.0,
                      record_tau=False, max_steps_per_launch=20000, debug_incr=0) -> BatchResult`
  (as implemented; the geometry is passed as its six arrays, and the arrays may be None for "free" and "lattice"; AMENDMENTS A12)
- Walk length: `n_steps = round(T_MAX_MS / ts_ms)` (57 ms). Snapshot Y at step counts
  `round(SNAP_TIMES_MS / ts)`; Y accumulated by the trapezoid rule over unwrapped positions relative to
  the start: `Y += 0.5 * (r_prev + r_new) * ts`, r measured from x0 (so Y is translation invariant).
- **Step rule (mode "cell", kappa must be 0):** proposal x' = x + sigma*N(0, I3). Fast path: x' inside current
  primitive -> accept (convexity => segment inside). Else find j in nbr(cur) with x' inside j. None -> reject
  (wall hit). Found -> accept iff the segment [x, x'] is covered by the union of intervals of cur and
  nbr(cur) (iterative reach sweep, eps 1e-12, no arrays); else reject (count `tunnel_block`). On accept with
  a new primitive set cur = j. Rejected steps leave x unchanged and still advance time (Y accumulates).
- **Mode "lattice" (positive control):** one sphere radius R centred in a periodic cube of side a; walkers
  anywhere; m = number of membrane crossings of the segment w.r.t. the nearest sphere image (0, 1 or 2);
  accept with probability p^m (p = calibrated transmission, same both directions because D_i = D_e);
  tallies of accepted in->out, out->in, rejected attempts by side, steps inside/outside, first-exit step of
  walkers that start inside.
- **RNG:** per walker xoshiro256** seeded through splitmix64 from (seed, batch, walker); every step consumes
  exactly the same number of draws in mode "cell" (3 normals by Box–Muller with the spare cached; no extra
  draw on rejection), so two geometries with the same (seed, batch, walker) see identical increments
  (locality coupling). Mode "lattice" draws one extra uniform only on a crossing attempt.
- CPU (numba prange) and GPU (numba.cuda, one thread per walker, 128 threads/block) share one `@njit`
  physics core (the pattern proven on Sol by `neuropil_waveform_pilot/sim/walker_neuropil.py`). The GPU
  launcher runs the walk in time chunks (kernel(step_lo, step_hi)) so local WDDM watchdogs are respected.
  CPU and GPU must produce bit-identical Y for the same inputs where FMA contraction allows, else agree to
  1e-12 relative (test).
- `BatchResult` fields (numpy): `Y (n, 13, 3) f8`, `prim_final (n,) i8`, `x_final (n,3) f8`,
  `tau_step (n,) i8` (first step at which the walker's current primitive or accepted/proposed endpoint
  primitive is flagged; -1 if never; only if record_tau), `soma_occ (14,) i8` (walkers in soma region at t=0
  and at each snapshot), `counters` dict of int64: `proposals, accepts_fast, accepts_neighbor, wall_rejects,
  tunnel_blocks, soma_to_process, process_to_soma, cell_violations` (final cell_id != initial),
  `outside_violations` (final point not inside its primitive), plus lattice tallies.
`ccv.signals.reduce(Y, mode) -> dict` (numpy): per timing pair p: dM (n,3); `S_powder (8, 32)` = mean of
`sinc(K |dM|)` (exact continuous powder average, sinc(x) = sin x / x, sinc(0) = 1); `S_dir_cos, S_dir_sin
(8, 32, 64)` = mean of cos / sin of `K (n_d . dM)` for `units.DIRS`; `M2 (8, 3, 3)` = mean dM dM^T;
also per-walker functions needed for pair differences (`ccv.signals.pair_stats(Y_A, Y_B, tau, ...)`).

## 4. Runner / shards / merge (Role 3)
- Manifest: `manifest/manifest_v1.json` (lead builds with `manifest/build_manifest.py`): list of runs with
  `run_id` (string), `task` (int array index), `kind` (voxel | locality_pair | lattice | convergence | preflight),
  `morphology` (builder name + kwargs), `D`, `ts_us`, `n_batches`, `walkers_per_batch`, `seed`, `pair_id`.
- `python -m ccv.runner --manifest M --task K --out-dir DIR --device gpu|cpu [--runs id1,id2] [--scale f]`.
  For each run of task K: skip if a valid shard exists (sha256 sidecar matches and `meta.run_id`/manifest
  sha agree), else build geometry, simulate all batches, write `DIR/<run_id>.npz` via temp file +
  `os.replace` (atomic), then `DIR/<run_id>.json` sidecar (sha256 of npz, timings, host, GPU name,
  versions, code sha256 = hash of all `ccv/*.py`, manifest sha256). Exit code 0 only if every run of the
  task is valid; nonzero otherwise. A crashed run leaves no `.npz` (temp files `*.tmp.*` are ignored and
  deleted on restart).
- `python -m ccv.merge --manifest M --shard-dir DIR --out FILE` — strict: rejects missing run ids, extra or
  duplicate run ids, sha mismatch, manifest-sha mismatch, code-sha inconsistency across shards, wrong
  shapes, non-finite values, nonzero `cell_violations`/`outside_violations`, nonzero locality
  `identity_violations` (walkers that never met the flagged region but whose A/B paths differ), batch
  seeds that repeat. Writes merged npz + QC json (sha256 of merged file). Exit 1 on any failure.
- Slurm scripts in `sol/`: LF line endings, `#!/bin/bash`, `#SBATCH --export=NONE`, `module load
  mamba/latest`, `source activate madiEnv` (overridable via env var `CCV_ENV` set inside the script, not
  inherited), no `set -u`, no `sleep`.

## 5. Locality pairs (Role 1 builds, Role 2 simulates, lead analyses)
`morphologies.locality_pair(variant, d_enc, ...)` returns `(geom_A, geom_B, region)` such that:
- A and B share a prefix of identical primitives (same row values, same order, same indices) that contains
  the start region; all differing primitives come after the shared prefix.
- A shared primitive is **flagged** (flag = 1, identical in A and B) iff its overlap-neighbour set differs
  between A and B. Differing primitives are flagged too. Hence a walker started in unflagged shared
  primitives makes identical decisions in A and B until the first step whose current primitive or
  proposal-endpoint primitive is flagged; `tau_step` records that step. Paths may diverge only at or after
  tau (paths of walkers with tau = -1 must be bitwise identical: `identity_violations` = 0).
- `d_enc` = axial distance from the far edge of the 2-um start window to the start of the flagged region's
  ball (the first axial coordinate at which a point on the axis is inside a flagged primitive).
- variants: `"extent"` (A: probe process capped at the flagged capsule; B: probe continues 100 um then
  bifurcates twice: extra arbor volume recorded) and `"connectivity"` (A: probe joined to the soma;
  B: probe detached by a 0.5-um gap and capped).
