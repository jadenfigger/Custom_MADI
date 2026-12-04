# Exchanging-Neuropil × Clinical-Waveform Pilot — Stage 1 physics & interface spec

Authoritative design for everything under `analysis/neuropil_waveform_pilot/`. Lead-reviewed. Implementations must follow
it exactly; any deviation must be written into `DEVIATIONS.md` in this folder with the reason.

Isolation: never write outside `analysis/neuropil_waveform_pilot/`. `madi/` and other `analysis/` folders are read-only imports.

## 0. Units and constants
- Length µm, time ms, diffusivity µm²/ms, permeability κ in µm/ms, rates in ms⁻¹ internally (×1000 → s⁻¹ in metadata).
- Gradients stored in T/m, b in s/mm² in metadata (b[ms/µm²] = b[s/mm²]/1000).
- `GAMMA = 2.6752218744e8` rad s⁻¹ T⁻¹. Phase = GAMMA · G[T/m] · W[µm·ms] · 1e-9.
- Time step `ts = 1e-3` ms (1 µs) default; `ts = 5e-4` ms sensitivity option. Stride `h = 0.5` ms. `T_max = 340` ms →
  `N_STRIDES = 680`, `steps_per_stride = round(h/ts)`. (Raised from the brief's 320 ms: with the feasible FEXI
  blocks (δ,Δ)=(16,24.5) the t_m = 250 ms columns end at 333 ms. Logged in DEVIATIONS.md.)

## 1. Tissue model (state vector θ = (v_i, phi_soma, R_s, kappa_m, D_i))
- `f_s = v_i·phi`, `f_n = v_i·(1−phi)`, `f_e = 1 − v_i`. `r_n = 0.5` µm fixed. `D_0 = 3.0`, `D_e = D_0/(1+0.8 v_i)`.
- Nominal rates: `k_se = κ·3/R_s`, `k_ne = κ·2/r_n = 4κ` (ms⁻¹). Influx: `k_es = (f_s/f_e)k_se`, `k_en = (f_n/f_e)k_ne`.
- Ranges: v_i∈[0.45,0.88], phi∈[0,1], R_s∈[3,10], κ∈[0,0.06], D_i∈[1.5,3.0]. Benchmarks may go outside (free water v_i=0).

## 2. Boundary-hit geometric-exchange walker (`sim/walker_neuropil.py`)
Per walker state: `comp ∈ {0=ECS,1=SOMA,2=NEURITE}`, global unwrapped position `r` (float64 ×3), local position `u`
(float64 ×3; soma: offset from sphere centre; neurite: transverse offset ⊥ axis), neurite axis `a` (unit 3-vector),
`home_axis` (unit 3-vector, Fibonacci axis of walker index; used only in `axis_mode="memory"`).

Per step (Δ = σ_c·N(0,I₃), σ_c = sqrt(2 D_c ts), D_c = D_i in soma/neurite, D_e in ECS):
- **SOMA**: if |u+Δ| ≤ R_s: u+=Δ, r+=Δ. Else with prob `p_s`: exit → comp=ECS, r+=Δ. Else reject (no move).
- **NEURITE**: Δ_ax = (Δ·a)a, Δ_⊥ = Δ − Δ_ax. If |u+Δ_⊥| ≤ r_n: u+=Δ_⊥, r+=Δ. Else with prob `p_n`: exit → ECS, r+=Δ.
  Else reject the transverse part only: r += Δ_ax (axial motion is always free).
- **ECS**: draw U; if U < h_s → enter SOMA; elif U < h_s+h_n → enter NEURITE; else r+=Δ. Entry consumes the step with
  zero displacement. `h_s = k_es,real·ts`, `h_n = k_en,real·ts` (see §2.1 — use realised outflux rates).
- Entry placement (exact detailed balance, replaces "place at R−eps"): sample the entry local position from the
  **exit-propensity density** ∝ P(step from x leaves compartment). Rejection sampler: draw x uniform in the boundary
  layer (soma: spherical shell [R_s−L, R_s]; neurite: transverse annulus [r_n−L, r_n] in the plane ⊥ new axis), L =
  min(6σ_i, R) ; draw Δ ~ N(0,σ_i²I) (neurite: its ⊥ part); accept x if x+Δ is outside. Because injection density equals
  the local exit density and total influx equals total outflux, the uniform interior density is exactly stationary.
- Neurite entry axis: `axis_mode="fresh"` (production): new isotropic random unit axis. `axis_mode="memory"` (SMEX
  validation): `a = home_axis`. Initial neurite walkers use `home_axis`.
- Initialisation: comp drawn i.i.d. with probabilities (f_s, f_n, f_e) from the walker's RNG; soma u uniform in ball;
  neurite u uniform in disc ⊥ home_axis; r = 0.

### 2.1 Membrane calibration (exact Gaussian-step flux factor)
Discrete outflux rate from a uniformly filled compartment: `k_real = p · I / ts`, `I = (1/V)∫_V P_out(x) dx`.
- Sphere: `P_out(ρ) = ncx2.sf(R²/σ², df=3, nc=ρ²/σ²)`, `I = (3/R³)∫₀^R ρ² P_out dρ`.
- Cylinder (transverse): `P_out(ρ) = ncx2.sf(r_n²/σ², df=2, nc=ρ²/σ²)`, `I = (2/r_n²)∫₀^{r_n} ρ P_out dρ`.
- Choose `p = κ·(A/V)·ts / I` so `k_real = κ·A/V` exactly (A/V = 3/R_s, 2/r_n). Planar limit: `p = κ·sqrt(π ts/D_i)`.
  MADI Eq. 5 (`p = κ·sqrt(6 ts/D_i)`, detailed_balance_walk.py) would give a realised rate sqrt(6/π) = 1.382× higher
  with Gaussian steps; record both in metadata (`p_eq5`, `p_exact`, ratio). Raise if p ≥ 1.
- Influx hazards use the same realised rates: `h_s = (f_s/f_e)·κ(3/R_s)·ts`, `h_n = (f_n/f_e)·κ(2/r_n)·ts`. Raise if
  h_s+h_n ≥ 0.05. If f_e = 0 → error. If f_c = 0 the compartment is absent.
- Diagnostics per ensemble: exits/entries per compartment and walker-time per compartment → realised k_se, k_ne.

### 2.2 Encoding accumulation (on the fly, no trajectory storage)
At each stride m: ΔY_m = Σ_steps ½(r_prev + r_new)·ts (float64). For every unique shape s: `W_s += f_s[m]·ΔY_m`.
Occupancy counts of each compartment (order ECS, SOMA, NEURITE) are recorded at strides 0,20,…,680 (35 time
points, t = 0..340 ms). Production simulates the full 680 strides (`full_duration=True`).
Normals: Box–Muller with the spare normal cached (1.5 pairs per 3-D step).

### 2.3 Signal evaluation
Per walker: Haar-random base rotation Q_w (from its RNG) composed with a fixed 32-rotation set `ROT32` (Sobol 3-D
points mapped to unit quaternions by Shoemake's method, seed-free, deterministic). For rotation R = ROT32[j]·Q_w and
column c with phase groups g (1 or 2) and terms t: `φ_g = Σ_t GAMMA·G_{c,g,t}·1e-9·((R W_{s_t})·n_{c,g,t})`.
Signal contribution: single group `cos φ_1`; two groups (stimulated-echo FEXI/DDE) `cos φ_1 · cos φ_2` (one stored
quadrature; the crushed anti-echo half is a constant factor handled in the Stage-2 noise model). Average over 32
rotations and walkers. Ensemble outputs: mean signal per column (float64). 16 ensembles → mean (float64) and SE
(float32, std ddof=1 / sqrt(16)).

### 2.4 RNG, CPU/GPU
One physics core written as `numba.njit` functions (verified: numba-cuda 0.63 can call njit functions from cuda.jit
kernels). Counter-based integer RNG (e.g. splitmix64-seeded xoshiro256** or Philox-like) in pure uint64 ops so CPU and
GPU produce the same stream for the same (seed, ensemble, walker). CPU launcher: `prange` over walkers. GPU launcher:
one thread per walker, 128 threads/block, outputs per-walker partial sums reduced on host or by a reduction kernel.
All phase/position/Y arithmetic in float64.

## 3. Encodings (`sim/waveforms.py`)
Grid: 680 cells of 0.5 ms; each cell holds the **cell-average** effective gradient (sign of post-180° lobes already
folded in). Trapezoid lobe "duration δ" starting at cell t0: cell values [0.5, 1×(δ/h−1), 0.5] (ramp 0.5 ms,
0th moment = δ, slew = G/0.5 ms). b computed exactly from the piecewise-constant cell waveform (q piecewise linear,
b = γ²∫|q|²dt, Simpson exact per cell); G scaled to hit nominal b. B-tensor = γ²∫ q qᵀ dt.
Spin-echo timing model (record per column): gradients off within [0, 3] ms after excitation, within ±4 ms of TE/2
(refocusing pulse + crushers), and after TE − 13 ms (EPI time-to-k-centre). Min TE on a 0.5-ms grid. Simulated
waveforms start at t = 1.0 ms on the simulation clock (stationary process; absolute RF timing irrelevant).

Unique shapes: one per distinct unit time-function. Columns reference shapes via terms (shape, G, n). Required output
object `EncodingSet` (also saved as `encodings.npz` + `encodings.json`): `shapes (n_shapes,680) float64`,
`col_ngroups (C,) int`, `term_shape (C,2,3) int (−1 unused)`, `term_G (C,2,3) float64 [T/m]`, `term_n (C,2,3,3)`,
plus per-column metadata table: family, label, b_nominal [s/mm²], b_total realised, delta, Delta, TE_min/TE, t_m,
b_f, b_r, config (par/orth), shape type (LTE/STE/PGSE), G_peak [mT/m], slew [T/m/s], B eigenvalues, feasible flag.

Families (only columns with feasible=True enter the EncodingSet; infeasible ones are listed in metadata):
1. `PGSE_Connectome` (G ≤ 300 mT/m): δ=8, Δ∈{19,49}, b∈{350,800,1500,2400,3450,4750,6000,6750,9850}; flag the true
   CDMD A8 shells (Δ19: 1500,2400,3450,4750,6000; Δ49: 2300,4250,6750,9850 — add 2300 and 4250 at Δ49).
   C2: δ=6, Δ∈{13,30}, same b list. One b=0 column total for the whole set.
2. `PGSE_Clinical80` (G ≤ 80, slew ≤ 180): (δ,Δ)∈{(18,28),(18,50),(18,75),(24,36),(24,65)}, b∈{300,700,1200,1800,2500,3000}.
3. `BTensor_Clinical80`: TE∈{88,104}. LTE: trapezoid pair, lobe 1 ends at TE/2−4, lobe 2 (negated) starts at TE/2+4,
   δ = (length of the shorter window) − 0.5 ms. STE: three zero-moment q-trajectories confined to the windows, made exactly
   isotropic by whitening (g' = B^{-1/2} g, then scaled), with shape optimised to maximise b_max under |g(t)|₂ ≤ 80 mT/m and
   per-axis cell-to-cell jumps ≤ 90 mT/m (180 T/m/s × 0.5 ms). b∈{400,800,1200,1600,2000,2500}; keep STE b ≤ b_max(TE),
   report b_max. Eigenvalues: LTE (b,0,0), STE (b/3,b/3,b/3) to < 1e-6 relative.
4. `FEXI_DDE_Clinical80`: filter (δ_f,Δ_f) and readout (δ_r,Δ_r) blocks are spin-echo trapezoid pairs. Try (13,19); if
   b=2000 needs G > 76 mT/m (it does, ≈106), test (15,22) (≈85 mT/m, expected to fail) and then take the (δ,Δ) with
   δ∈{13,13.5,…,20}, Δ∈[δ+8.5, 30] on the 0.5-ms grid minimising δ+Δ subject to G(b=2000) ≤ 76 mT/m (Δ ≥ δ+8.5 = room
   for the ±4 ms refocusing gap + ramp). Same (δ,Δ) for filter and readout. Record the search table and the choice.
   Connectome PGSE columns are checked for G only (timing model is metadata there). t_m = gradient-free gap from end of filter
   block to start of readout block, t_m∈{15,50,120,250}. b_f∈{0,1500,2000}, b_r∈{500,1000,1500,2000}, n₂∥n₁ (x,x) and
   n₂⊥n₁ (x,y). b_f=0 columns: single readout group (dedupe par/orth duplicates). Total length must be ≤ 340 ms.
   Metadata: transverse times T_trans,f and T_trans,r (spin-echo min TE of each block, readout block includes the 13 ms
   EPI term, filter block does not) and t_m.

## 4. Manifest (`sim/manifest.py`)
Seed 20261204. 1024 scrambled Sobol points (scipy.stats.qmc.Sobol(d=5, scramble=True, seed)) mapped to the ranges, plus
64 benchmark points (see manifest.py docstring), 1088 total, `point_id` 0..1087. 16 shards: shard k gets point ids
{k, k+16, k+32, …} (68 points) plus explicit-3D cross-check point k and its boundary-hit twin (§5).
Per point: 16 ensembles × 12,500 walkers (configurable for tests).

## 5. Explicit-3D cross-check (`sim/explicit_3d_crosscheck.py`)
Periodic box; spheres R_s by random sequential addition (no overlap, min gap 0.2 µm); 3-axis rod lattice r_n = 0.5
(x-rods at (y,z)=(0,0), y-rods at (x,z)=(0,a/2), z-rods at (x,y)=(a/2,a/2), period a ≥ 2.2 µm) clipped by spheres
(rods cut where within 0.2 µm of a sphere, flat caps). ECS free diffusivity D_0 = 3.0 (tortuosity emerges). Intra→ECS
transmission p_ie as §2.1 (same κ); ECS→intra p_ei = p_ie·sqrt(D_i/D_0) (Fieremans). Rejection at membranes. Same
encoding accumulation & signal code. 16 points with v_i ≤ 0.72, f_s ≤ 0.30. Its boundary-hit twin is run at the
*realised* geometric (v_i, phi) with the §1 D_e formula. Record realised fractions, box size, sphere count, a, realised k.

## 6. Shard runner & outputs
`python -m analysis.neuropil_waveform_pilot.sim.run_shard --shard K --n-shards 16 --out-dir DIR [--n-ens 16
--n-walkers 12500 --ts-us 1.0 --device gpu|cpu --points-limit N]` writes `DIR/shard_KK.npz` + `shard_KK.json`
(timings, git hash, θ, metadata, SHA-256 of npz). Arrays: `point_id`, `theta (n,5)`, `S_mean (n,C) f8`, `S_se (n,C) f4`,
`occ_mean (n,3,35) f4`, `occ_se (n,3,35) f4`, `k_real (n,2)`, plus `x3d_*` arrays for the cross-check pair.
Merge (`sol/merge_neuropil_pilot.py`) → `neuropil_pilot_merged.npz` (< 30 MB) + `neuropil_pilot_sol_qc.json`.

### 6.1 Implementation notes (added by lead after integration)
- Every point is checkpointed to `shard_KK_parts/` keyed by a hash of (n_ens, n_walkers, ts, axis_mode, encoding SHA,
  seed, N_STRIDES); resubmitting a timed-out array task resumes. Seeds: point `SEED·10⁶ + pid`, x3d `+100000+k`,
  twin `+200000+k`.
- GPU batches ensembles into one launch up to `max_threads = 200,000` walkers (all 16 × 12,500 on an A30).
- Merge equilibrium gate: z = (occ(t) − f_target(θ)) / SE(t) over all 3 classes × 35 times; reported per point
  (diagnostic; > 4 flagged). Cross-check arrays are concatenated to (16, …).

### 6.2 Amendment 2026-12-04 — surrogate-training outputs (`OUTPUT_VERSION = 2`)
- **Seeds.** Every point already has an independent stream: `base_seed = SEED·10⁶ + pid` is hashed through splitmix64
  before the ensemble and walker indices are mixed in (`_seed_state`), so no common random numbers exist across θ.
  The only θ-shared structure is the fixed ROT32 powder set and the per-walker start axis, both under a per-walker Haar
  rotation (randomised, unbiased).
- **Per-ensemble means.** `S_ens (n,16,C) f4` is stored for every point (noise covariance for whitened PCA; one
  point's covariance has rank ≤ 15, so Stage 2 must pool across points or shrink).
- **κ likelihood-ratio derivative.** All κ-dependent transition probabilities are linear in κ (p_s = κ·c_s,
  p_n = κ·c_n, h_s + h_n = κ·a_h; c and a from the calibration), and nothing else depends on κ, so the path score is
  `score = N_accepted/κ − N_rej,s·c_s/(1−p_s) − N_rej,n·c_n/(1−p_n) − N_ECS,no-entry·a_h/(1−h_s−h_n)` (ms/µm).
  The kernel counts rejected wall hits and snapshots the score after the last gradient stride of each column (later
  events add only variance). Per ensemble, `dS/dκ = Cov_walkers(cos φ, score)`; stored as `dSdk_mean`, `dSdk_se`
  (n,C) f4 in S per µm/ms, plus `score_absz_max` (max |E[score]|/SE over snapshot slots; must be O(1)). No random
  draws are added: S, occupancies and counters are bit-identical to v1 for the same seed.
- **Replicates.** Per shard, Sobol points at shard positions 0, 16, 32, 48 (ids k, k+256, k+512, k+768; 64 total) are
  re-simulated with seed `SEED·10⁶ + 300000 + pid`: `rep_point_id, rep_S_mean, rep_S_se, rep_S_ens, rep_dSdk_*`.
- **CRN κ stencil.** Per shard, the first Sobol points at/after shard positions 8 and 40 with κ ∈ [2Δκ, 0.06 − 2Δκ]
  (32 total) are re-run at κ ± Δκ, Δκ = 0.005 µm/ms, with the base point's own seed:
  `sten_point_id, sten_dkappa, sten_S_plus_ens, sten_S_minus_ens (s,16,C) f8`.
- Stage 2 must report: replicate- and ensemble-based noise variance per PC, the truncation rank chosen by that
  criterion, and surrogate-Jacobian vs score-function vs CRN-stencil ∂S/∂κ agreement in σ units.
