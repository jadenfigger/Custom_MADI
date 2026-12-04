# Stage 1 verification — exchanging neuropil × clinical waveform pilot

Date: 2026-12-04. Local hardware: RTX 2060 Max-Q (cc 7.5, FP64 at 1/32 rate) + CPU, numba 0.63.1 / numba-cuda.
Full suite: `python -m pytest analysis/neuropil_waveform_pilot/tests -v -s` → **47 passed, 1 skipped** (the skipped test is
an opt-in benchmark, `X3D_BENCH=1`), 17 min. Log: `outputs/stage1_pytest_full.log`, JUnit: `outputs/stage1_pytest_junit.xml`,
gate numbers: `outputs/stage1_physics_gates.json`, `outputs/diag_highstat_*.json`, `outputs/diag_timestep.json`.
Design: `SPEC.md`. Every departure from the brief: `DEVIATIONS.md`.

## Encoding set (152 feasible columns, 22 unique shapes, `sim/encodings/`)
| family | feasible / infeasible | notes |
|---|---|---|
| b=0 | 1 / 0 | |
| PGSE_Connectome (≤ 300 mT/m) | 29 / 9 | all 9 dropped for G > 300 mT/m (A8 Δ19 b 6750, 9850; C2 Δ13 b ≥ 3450; C2 Δ30 b 6750, 9850) |
| PGSE_Clinical80 | 30 / 0 | TE_min (13 ms EPI term): (18,28) 71, (18,50) 84.5, (18,75) 109.5, (24,36) 83, (24,65) 105.5 ms |
| BTensor_Clinical80 | 24 / 0 | STE b_max 2616 (TE 88) and 5101 s/mm² (TE 104), peak 80 mT/m; LTE (δ,Δ) = (26.5,35) / (34.5,43) ms |
| FEXI_DDE_Clinical80 | 68 / 0 | (13,19) needs 106 mT/m and (15,22) 85.5 mT/m → chosen (δ,Δ) = (16, 24.5) ms, 75.5 mT/m at b=2000; t_m 15/50/120/250 |
Every column: trace(B) = b (rel < 1e-9), zero moment, LTE (b,0,0) / STE (b/3,b/3,b/3) to < 1e-6, |g| and slew within limits.
Spectral centroid of |q(f)|²: LTE 6.7 / 5.3 Hz, STE 13.4 / 10.8 Hz (TE 88 / 104) — a 2× mismatch that matters for restricted spheres (gate 2c).

## Gates
| gate | result |
|---|---|
| 1 Free water, all 152 columns (16 × 2500 walkers) | max\|z\| 2.45, 0 columns > 3 SE, max\|ΔS\| 0.0024. High-stat (16 × 12,500): max\|ΔS\| 0.0012 (shrinks as 1/√N), mean z 0.17, 5/152 > 3 SE, max 4.13 < Bonferroni t₁₅ bound 4.2 → noise, no bias |
| 1 STE isotropy / G | eigenvalues (b/3,b/3,b/3) < 1e-6, peak 80.0 mT/m |
| Calibration | exact p equals planar κ√(πts/D) at R=10; MADI Eq. 5 would realise 1.382× (=√(6/π)) the nominal rate |
| Realised exchange | k_ne 199.75 ± 0.44 vs 200; k_se 37.61 ± 0.14 vs 37.5 s⁻¹ (z −0.6, +0.8) |
| 2a SMEX limit (φ=0, κ=0.01, 59 PGSE columns, axis memory) | max\|ΔS\| 0.0026, max\|z\| 1.97 vs nexi_model.smex_signal. Production 'fresh' re-entry: mean ΔS −0.0037, max 0.013 (reported, not gated) |
| 2b sticks LTE−STE (μFA > 0) | S_LTE − S_STE = +0.052…+0.064 at b 2000–2500, z 26–38 |
| 2c closed spheres vs exact GPA (sim/gpa_sphere.py) | R=3: LTE/STE MC within 3 SE + 0.003 of GPA+ECS; split MC 0.0273 vs GPA 0.0261 (TE88 b2500). R=10: split 0.185 vs 0.192 (GPA approximate at strong attenuation). The non-zero split is the expected spectral (time-dependent B-tensor) dispersion |
| 2c FEXI | κ=0: ADC′ flat across t_m (R3 z −0.87, R10 z 1.29); positive control κ=0.01 (exchange time 25 ms): ADC′ 0.132→0.150, z 8.6 |
| 2 Equilibrium b=0, 340 ms (binomial SE, 16 × 2500) | GM / WM / tumour max\|z\| 2.21 / 2.25 / 1.92, 0 values > 2.5 SE; ensemble/binomial SE 0.96–1.02. High-stat 100k walkers: max\|z\| 2.30, 0/105 > 2.5 |
| 3 CPU vs GPU | deterministic replay: 0/1000 walkers diverged, max\|ΔS\| 3.4e-15, counters identical; explicit-3D 512/512 identical, 1.9e-15 |
| 4 Mini-shards → merge | 2 shards × 4 points × 2000 walkers + x3d pair + twin; checkpoint resume reproduces bit-for-bit; merge SHA OK, 0 NaN/Inf, `PASS_INCOMPLETE_ALLOWED` (expected: 8 of 1088 points) |
| 5 LF / sbatch lint | 0 CRLF; `--export=NONE`, htc/public, a30:1, array 0-15; no sleep / set -e/-u / pipefail / conda activate |
| Time step 0.5 vs 1.0 µs (cortical GM, 152 columns, 16 × 2500) | max\|z\| 1.41, 0 columns > 3 SE, max\|ΔS\| 0.0036, mean ΔS 9e-5; realised k identical (10.10 / 80.1 s⁻¹) → 1 µs adequate |
| Explicit-3D geometry | no overlaps; rod–sphere clearance ≥ 0.2018 µm; equilibrium max\|z\| 3.13 (ts 2 µs, small N); k_real 45.2 / 242.9 vs 45 / 240 |

## Throughput and Sol projection
Laptop GPU (production settings): cortical GM 122–138, deep WM 127, glioma 84, free water 363, explicit-3D ≈ 50 Msteps/s.
One run stalled once at 7.5 Msteps/s; re-timing the same call twice gave 100–112 s (122–136 Msteps/s), so this was a
transient slowdown on the display-sharing laptop GPU, not the code. One Sol task ≈ 4.9e12 walker-steps; the A30
speed-up is bracketed at 5–30× (full-rate FP64, ~2× on 64-bit integer RNG) → 0.35–2.1 h per task. The smoke test's
Msteps/s decides `-t` (rule in `sol/SOL_RUNBOOK.md` step 3); timed-out tasks resume from per-point checkpoints.

## Known limitations carried into Stage 2
- Explicit-3D square rod lattice caps f_n at ≈ 0.37–0.49: 7/16 cross-check entries realise a lower f_n than targeted
  (x3d 0, cortical GM: v_i 0.70 → 0.54). Each twin runs at the realised θ, so the comparison is like-for-like.
- Explicit-3D free-ECS check is noisy (one b with z = 4.0, D_app 2.91/3.05); re-check on the full Sol cross-check data.
- Initial compartments are drawn i.i.d., so the walker-fraction fluctuation adds a common-mode signal error
  (≈ 0.001 at 200k walkers) shared by all columns of a point; it is inside S_se and cancels in LTE−STE contrasts.
- Production uses `axis_mode='fresh'` (new random neurite axis on re-entry), which differs from SMEX by up to 0.013.

## Amendment 2026-12-04: surrogate-training outputs (OUTPUT_VERSION 2; SPEC 6.2)
| check | result |
|---|---|
| Score adds no random draws | S_ens and occupancies bit-identical to the pre-change kernel (GPU and CPU, GM point, 152 columns) |
| CPU vs GPU incl. score snapshots | 0/1000 walkers diverged; snapshots identical |
| E[score] = 0 (18 snapshot slots) | max\|z\| 2.34 / 2.31 / 1.03 (GM-like / soma-rich / SMEX point) |
| b = 0 column | dS/dκ = 1e-16 (exact zero by construction) |
| Score vs CRN central FD (Δκ 0.005, 16 × 2500) | GM-like (0.70,0.25,6,0.02,2.0): max\|z\| 1.91 over 151 columns, 0 > 3; soma-rich (0.80,0.80,4,0.03,2.0): max\|z\| 2.14, 0 > 3 (Bonferroni bound 3.4) |
| Score vs analytic SMEX ∂S/∂κ (φ=0, κ 0.01, axis memory, 59 PGSE columns) | max\|z\| 2.50 (bound 3.19), median relative difference 5% (noise level) |
| Precision | median SE of ∂S/∂κ 0.14–0.24 per µm/ms at 40k walkers → ≈ 0.07–0.11 at the production 200k |
| Mini shard v2 → merge | S_ens, dSdk_*, rep_*, sten_* written and merged; resume bit-for-bit; v1 shards rejected; Sol package tests 14/14 |
Numbers: `outputs/diag_score_kappa.json` (`python -m analysis.neuropil_waveform_pilot.sim.diag_score_kappa`; the same
computation backs `tests/test_score_kappa.py`).
