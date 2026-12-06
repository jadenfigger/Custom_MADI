# Stage 1 independent audit (Role 4)

Audited state: files as of 2026-12-06 ~11:41 (latest mtime: `ccv/preflight_check.py`). `manifest_v1.json` sha256 `f676f208...b385` (equals the sha in `local_cache/production_dryrun.json`). No production data exist. All "smoke" numbers below come from the PREFLIGHT merge (`local_cache/smoke/pre_merged.npz`, 8192-16384 walkers, 2 batches) and are not production results.

## 1. Scope and method

Read: DESIGN, INTERFACES, AMENDMENTS, every `ccv/*.py`, `stage2/fitlib.py`, `stage2/validate_merged.py`, `manifest/build_manifest.py`, `sol/*.sbatch`, `sol/make_archive.py`, SOL_RUNBOOK (partly), and the bank files' contents (`pas.py`, bank arrays, universal-bank pair metadata).

Method: reference quantities were re-derived in new code (numpy/scipy only) that does not call `ccv.theory`, the `ccv.geometry` volume functions or `ccv.signals` on the reference side. The engine, builders and merger were exercised only as systems under test. Local compute: CPU only (16 cores), about 75 s for the whole suite.

Deliverables: this file and `tests/test_audit_*.py` (6 files, 30 tests: 29 pass, 1 `xfail` that documents a merger gap). Run: `python -m pytest -q tests/test_audit_*.py` from the study root.

| Test file | Content |
|---|---|
| `test_audit_geometry.py` | closed-form and brute-force V, A of `radial(6,6,1,40)`; manifest seeds, tasks, design sha; matched volumes |
| `test_audit_engine.py` | own sphere eigen-expansion; engine M2 vs it; free powder = exp(-bD) |
| `test_audit_signals.py` | `units` tables, `K`, snapshot index, `reduce`, `pair_stats`, sinc branch, G4 drift (own code) |
| `test_audit_continuity.py` | crafted tunnelling cases, 17k-step junction stress with own ground truth, locality coupling, walk invariants |
| `test_audit_smoke_merge.py` | locality bound and lattice rates recomputed from raw smoke arrays |
| `test_audit_merge_rng.py` | merger probe, RNG moments/independence, free M2, rerun reproducibility, batch-seed uniqueness |

## 2. Independent recomputations

| Quantity | Team value | Auditor value | Method | Agreement |
|---|---|---|---|---|
| V of radial(6,6,1,40) | 1672.116 um^3 (1672.11636439) | 1672.11636439 um^3 | Closed form by axial slicing: only the part of each capsule outside the soma adds volume. V = 4/3 pi R^3 + 6[ pi int_{z1}^{R}(r^2-R^2+z^2)dz + pi r^2 (tip-R) + 2/3 pi r^3 ], z1 = sqrt(R^2-r^2), tip = R+ell = 46 | 1e-12 relative |
| V, brute force | - | 1672.78 +- 0.77 (3.3e6 pts) | Soma box [-6,6]^3 plus six disjoint arm boxes, own point-to-segment distance | +0.86 SE |
| A of the same cell | 1982.23 um^2 | 1982.234 (closed form); 1982.63 +- 0.35 (2e6 surface pts) | Sphere minus 6 caps (2 pi R (R-z1)) + lateral 2 pi r (tip-z1) + end hemisphere 2 pi r^2; MC by surface-point ownership | closed form 2e-6 relative; MC +1.1 SE |
| sph_match R | 7.363076 | V = 1672.1163643866 | 4/3 pi R^3 | 1e-15 |
| rad_thin (12 x r 0.5, ell 81.0733) | V = 1672.116 | 1672.1163643866 | same closed form (independent of d0) | 1e-15 |
| small_soma (R 4, ell 73.7565) | V = 1672.116 | 1672.1163643866 | same closed form | 1e-15 |
| branched (matched) | 1671.905 +- 0.337 | 1671.899 +- 0.602 | own ownership estimator (per-primitive sampling, 1/m weights) on the builder's primitives | -0.01 SE; -1.3e-4 of anchor |
| Sphere M2 (R6, D3, pair 8/19) | 423.72903171 (`theory.sphere_M2`) | 423.72903171 | Own eigen-expansion: j1' roots, own Gauss-Legendre projections, own time kernel Q; sum rules R^2/5 and sum b alpha^2 = 1 | 5e-12 |
| Engine M2 vs exact, R=6, D=3, ts=1 us, CPU, 131,072 walkers (8 x 16,384) | lead: +0.4 to +1.1% (GPU) | +0.72, +0.69, +0.54, +0.79, +0.53, +0.92, +0.66, +0.65% for pairs 0-7 (per-pair SE 0.14-0.26%; mean +0.69%) | own dM from returned Y, own snapshot index | consistent with the lead; all 8 pairs positive, inside the G3 1.5% + 5 SE band |
| Free powder = exp(-bD), D=3, 40,000 walkers, ts 2 us | exp(-bD) | pairs (8,19), (6,30), (8,30) at b = 500/1000/2000/3450: all within 1.3 SE | own K from own b derivation; sinc(K\|dM\|) | pass (the CI test in the suite uses 4 SE + 1e-4) |
| Free M2 | 2 D d^2 (Delta - d/3) | within 4 SE for 3 pairs | own dM | pass |
| Locality bound (smoke `pre_loc_extent_d7p5_D3`) | G10 pass | P_enc per pair = 0.414, 0.568, 0.334, 0.479, 0.357, 0.491, 0.396, 0.562 (SE 0.004); max abs dS = 0.142; max abs dS / (2 P_enc) = 0.126; violations 0; identity violations 0 | enc_count / n_walkers from raw arrays, mean over batches of dS_powder | holds; the bound is loose by ~8x |
| Lattice k_phys (smoke `pre_lat_k30_D3`) | k_true 30 | 12748 / (418,626,925 x 1e-3 ms) = 30.45 +- 0.27 s^-1 | recomputed from tallies | +1.7 SE, +1.5% |
| Eq. 5 label | 21.71 s^-1 | p x sqrt(D/(6 ts)) x 3/R = 0.0016182 x 22.361 x 0.6 = 21.710 s^-1 | from `p_cross` in meta_json | exact; k_phys / label = 1.403 +- 0.013 (consistent with sqrt(6/pi) = 1.382) |
| Exit attempts per inside step (lattice) | - | 0.018520 vs planar (3/R) sigma / sqrt(2 pi) = 0.018542 | tallies vs analytic | -0.1% (curvature order) |
| Manifest seeds | DESIGN §6 | all 64 equal int(sha256("ccv-v1:"+run_id)[:16],16) & (2^63-1); run_ids and seeds unique; tasks cover 0..11; 1024 batch-seed identifiers (64 runs x 16 batches) unique | own hashlib | pass |
| design_sha256 | in manifest | equals sha256(DESIGN.md) now | own | pass |
| P_enc vs 1-D first passage (smoke extent d_enc = 7.5) | - | measured vs erfc model with first-touch point at d_enc + 2 r_p: max deviation 1.9 SE; with nominal d_enc: 0.09 off (23 SE) | own erfc average over window [26, 28] | see finding m1 |

## 3. Findings

No blocker and no major defect was found. All items below are minor or notes.

### Minor

**m1. Nominal `d_enc` understates the effective first-touch distance by 2 r_p (documentation).**
- Evidence: `ccv/engine.py:296-298` records tau when the current primitive is flagged or the accepted/proposed target `j` is flagged. A walker leaves the unflagged capsule only after passing its end ball, so the first flagged touch is 2 r_p = 2 um beyond the extreme of the flagged set (`morphologies._axial_extent`, `meta.locality.d_enc`).
- Repro: `tests/test_audit_smoke_merge.py::test_locality_Penc_matches_first_passage_with_overlap_offset` (smoke P_enc matches the 1-D first-passage model with d_enc + 2, not with d_enc).
- Effect: tau is not late (verified), so the bound is valid. But "distance at which dS falls below sigma_m/5" and the d_enc = 1 power check refer to a nominal distance; the effective distance is 3 um. Report P_enc against measured tau, or state the offset.
- Related wording: DESIGN §2.7 says d_enc is measured "from the window's far edge"; for the `connectivity` variant the code measures from the window's near edge (`morphologies.py:419`, `s0 = xf_hi + d_enc`). For `extent` the two readings coincide only if "far" means far from the soma.

**m2. The merger accepts a physically empty shard.**
- Evidence: `ccv/merge.py:_check_run` never compares `n_walkers` with `walkers_per_batch x scale`, never checks `counters.proposals == n_walkers x n_steps`, never checks `batch_seed` against `simulate.batch_seed(seed, b)`, and lattice tallies have no invariants (`steps_inside + steps_outside == proposals`).
- Repro: `tests/test_audit_merge_rng.py::test_merger_rejects_empty_shard` (xfail): an all-zero shard with correct dtypes/shapes, a manifest-equal run dict and a matching sidecar merges with exit 0.
- Mitigation downstream: G1 (S(b=0) == 1) fails for all-zero S_powder, but a shard with Y = 0 (S == 1 everywhere) passes G1. Suggested fix: add `counters[proposals] == n_walkers.sum_per_batch * round(57/ts)` for cell kinds, `n_walkers == round(wpb*scale)`, and the lattice identity above.

**m3. `branched` is re-solved on Sol by a stochastic solver, contradicting `build_manifest.py:4-5`.**
- Evidence: the manifest stores only `target_process_volume_um3` for `branched_matched`. Each run calls `morphologies.branched_matched`, which iterates `branched(...)` with an MC volume estimator (`np.random.default_rng(20261206)`, n_est = 1e6, about 3 s). Local result: lam = 16.4429, residual -2.7e-4. Generator streams are not guaranteed identical between numpy 1.26 (Sol) and 2.1 (local), so lam and `prims_sha256` could differ in the 4th digit. The match tolerance is 0.2%, so V_cell stays inside it, but geometry hashes recorded locally and on Sol may differ.
- Suggested fix: freeze `lengths=(16.4429...,)*3` into the manifest as plain `branched` kwargs, or record lam in the manifest and assert it on Sol.

**m4. DESIGN §7 over-claims recorded descriptors.**
- Evidence: the shard `meta.info.geometry` contains V, A, A/V, V_soma, V_process, process length, d0, tip, n_primary, gap_min, prims sha, per-cell volumes. It does not contain radius of gyration, maximum extent, branch-point count, junction count/cross-section, or the l_p^2/(6 D t) and R_s^2/(D delta) ratios. They are recoverable by rebuilding the geometry from the manifest, but the shard alone is not self-describing as DESIGN states.

**m5. Several DESIGN §3 gates have no implementation in the merged-file validator.**
- `stage2/validate_merged.py` covers G1, G3, G6, G7, G8, G9 (partly), G10. Not covered: G2, G4, G5, G11, G12 (they live in tests or `selfcheck_fitter`), and G9's "soma->process transfer rate within 5%" and Richardson term. G9 compares two runs with independent seeds, so MC noise (about 7e-4 per shell) is counted as bias against a 2.2e-3 threshold (about 3 sigma per shell, nine shells x 4 comparisons; roughly 3% chance of a false failure).
- G8 `cell_violations` is zero by construction (the target primitive is always in `nbr(cur)`), and `outside_violations` is evaluated at the final step only (`engine.py:378-380`). I compensated with own tests (see §4), but the gate itself is weak evidence.

**m6. E2 secondary slope (l <= 40) cannot be conclusive; E1 budget ignores known fitter shrinkage.**
- E2 secondary uses 3 points: ln V_cell = 7.009, 7.166, 7.422, S_xx = 0.087. With SE_num(ln V_app) = 0.045 the slope SE is 0.153; with a 1-df t the 90% half-width is 0.96 (1.645 x 0.153 = 0.25 even with a normal quantile), far wider than the [-0.2, 0.2] and [0.8, 1.2] classes. The primary 5-point slope (S_xx = 1.04) gives SE 0.044 and a 3-df half-width 0.10, workable but tight for the "tracks whole cell" class.
- E1/TOST: the CI is built from SE_num alone, but A0 documents a noise-free posterior-median shrinkage of 0.079 in ln V (35% of the 0.223 margin). Together with the 0.074 half-width at SE_num = 0.045, "accurate" needs |r| < 0.149 before shrinkage is counted. E6 partly covers this for spheres only.
- Suggested change (pre-data): state the 1-df secondary slope as descriptive, and add the fitter shrinkage measured on the matched-sphere run to the E1 budget.

**m7. INTERFACES §3 signature drift.** `engine.run_batch` takes the six geometry arrays, not a `Geometry` and `kappa`; `p_cross` replaces `kappa`. Harmless; update the contract.

### Notes (no action required, recorded for completeness)

- **n1. Angular convergence will fail for the 32-point subset.** Smoke `angular_dev32` = 7.6e-3 (rad_thick_l40) and 4.0e-2 / 4.4e-2 (locality probe A/B), against sigma_m/5 = 2.2e-3; `angular_dev64` = 4.5e-4 and 2.0e-3 / 2.3e-3 (locality, borderline). DESIGN prescribes the fallback (fit arithmetic means, report both), so this is expected, but the two 32-direction shells (b = 1500 short, 2300 long) are then fitted against a quadrature that the real acquisition may not share.
- **n2. |dS| <= 2 P_enc is near-vacuous.** Smoke ratio 0.126. The real test of the coupling is the identity gate; it passed, and my test confirms no snapshot earlier than tau differs for either variant (1500 walkers each, d_enc = 1).
- **n3. Rerun reproducibility holds for arrays, not file bytes.** `meta_json` carries timings and host. `test_simulate_run_rerun_arrays_bitwise_identical_cpu` passes. Sidecar sha256 will differ on rerun; only array content is reproducible.
- **n4. Flat prior `q/(rho V)`.** Bank weights divided by rho V are not constant (0.05 to 1 of the maximum, in steps tied to the k-node spacing: 1 up to k = 30, then 5, trapezoid ends at half weight). They equal quadrature weights, so the quotient is flat in (log rho, log V, k) as the integral measure; I could not prove from the bank metadata that the quadrature weights are exactly the node measures, but all values fall into the 1/20, 1/10, 1/5, 1/4, 3/10, 1/2, 3/5, 1 ladder that the spacing predicts.
- **n5. Runner race.** `remove_stale_tmp` deletes `<run>.npz.tmp*` of any pid. Two overlapping array tasks working on the same run (resubmission while the first job still runs) can delete each other's temp file; the loser raises at `os.replace`, is counted as an error and is rerun. No corrupt output results.
- **n6. `ccv_array.sbatch` needs `logs/` to exist** (it documents this). A missing `logs/` fails the job with no output.

## 4. Things verified clean

- Units: K = sqrt(b / (delta^2 (Delta - delta/3))) with b in ms/um^2 = s/mm^2 / 1000 reproduces b = (gamma G)^2 delta^2 (Delta - delta/3) in SI for all 8 pairs x 32 b to 1e-12 (`test_b_from_gradient_roundtrip`); `SNAP_TIMES_MS`, `PAIR_SNAP_IDX`, `B_COLUMNS`, `K_TABLE` equal my independent construction; a constant-drift Y gives dM = -v delta Delta (G4).
- `signals.reduce` (powder, direction cos/sin, M2) and `signals.pair_stats` (dS, enc_count, diverged, identity) match own code to 1e-13; the sinc small-x branch is continuous to 1e-15; b = 0 gives exactly 1.
- Float comparison `tau * ts <= delta + Delta` agrees with the integer step comparison for all 8 pairs and ts in {1, 0.5, 0.25} us (+-3 steps around each threshold).
- RNG: free-walk increments (1.3M values): mean, sd, kurtosis, x/y/z correlation, lag 1-3 correlation, neighbouring-walker correlation all within 5 SE. Draws per step are geometry independent (3 normals, spare cached, none on rejection), so A and B see identical increments. 1024 batch-seed identifiers over the production manifest are unique.
- Locality coupling (both variants, d_enc = 1, 1500 walkers, CPU): tau identical in A and B; walkers with tau = -1 are bitwise identical; no snapshot strictly before tau differs (so tau is not late); divergence only after a recorded tau.
- Tunnelling / continuity: crafted L-shaped capsules, concave inner corner: step blocked with code 1 and target recognised; the same primitives with a segment through the shared ball accepted; a 0.5 um gap cannot be crossed even with a proposal at the far centre (wall reject); proposals landing in a non-neighbour primitive are wall rejects (documented false-wall case, needs a step longer than the primitive thickness, impossible at sigma = 0.0775 um). Randomised stress at the soma/process ring of `radial(6,6,1,40)` (17,435 trials, steps up to 6 sigma): 15,344 accepted, 122 blocked, 0 accepted-but-outside (161-point segment sampling), 0 blocked-but-fully-inside after a 20,001-point recheck.
- Walk invariants on radial(6,6,1,40), 4096 walkers, CPU: all final points inside the union by my own distance test; `cell_violations = outside_violations = 0`; final soma-sphere occupancy within 4 binomial SE of V_soma / V_cell (own count from `x_final`); soma->process and process->soma counts balanced within 5 sqrt(N).
- Starting distribution: `sample_uniform_in_union` gives the exact soma fraction (G6 evidence above) and the ownership volume estimators agree with exact forms.
- Manifest: seeds, uniqueness, task coverage, design sha, run counts (64 = 32 voxel + 24 locality + 4 convergence + 4 lattice), cost packing (12 x 8 units), matched volumes.
- Banks: CDMD and C2 banks have identical 74,613 members after the v_i cut; shell order and b values match `run_joint18_transfer`; universal-bank pair indices 277/283/294/313/376/382/393/412 map to the stated (delta, Delta) in `pair_deltas/pair_Deltas`; PCHIP evaluation range (b <= 12000, alpha b for D = 2) is inside the grid; cell V (0.13-4.4 pL, x 0.544 for D = 2) lies far from the bank V edges (0.041-99 pL).
- `pas.loglik` amplitude marginalisation: algebra re-derived (Gaussian integral over a in [lo, hi] gives -1/2 (XX - XY^2/YY) + 1/2 ln(2 pi/YY) + ln mass - ln(hi - lo)); per-shell sigma broadcasts correctly; weighted quantile is the inverted-CDF quantile; k = 0 profile and edge/kmax masses are computed on the alpha-scaled parameters.
- Slurm scripts: LF endings (0 CR in sbatch, py, json, DESIGN), `#!/bin/bash`, `--export=NONE`, no `sleep`, no `set -u`, `CCV_ENV` set inside, `SLURM_SUBMIT_DIR` set by Slurm itself, `$3` correctly unquoted for extra args, `--max-minutes 100` inside `-t 2:00:00`, `ccv_check.sbatch` stops on a failed merge. The transfer archive converts to LF and `code_sha256` normalises CRLF, so Windows and Sol hash identically.
- Runner atomicity/restart: temp file + fsync + `os.replace`; the npz is replaced before the sidecar, so a crash in between leaves a sha mismatch that triggers a rerun; scale/manifest mismatch triggers a rerun.
- Lattice calibration: k_phys within 1.7 SE of k_true = 30; in and out crossings balanced (12,715 vs 12,748); p_cross equals the planar limit kappa sqrt(pi ts / D), as expected for R >> sigma; the Eq. 5 ratio is reported as measured (1.403 +- 0.013, no assumed factor).

## 5. Limits of this audit

- GPU on Sol not run; no GPU run at all (another job may hold the local GPU). CPU/GPU parity (G11), CUDA codegen, FMA contraction and device libm differences are unchecked. A GPU/CPU parity run would need `log/cos/sin` in the Box-Muller step to match; the 1e-12 tolerance is plausible, bit-identity is not expected.
- numpy 1.26 is untested (only numpy 2.1 / numba 0.63 / scipy 1.14 here). The branched solver (m3) and any `Generator` stream dependence are the exposed spots.
- Production-scale statistics (1.05M walkers per run) were not simulated: G3 bias estimates have SE 0.14-0.26% per pair at 131k walkers; G6/G9/G10 power at production size is projected, not measured.
- Not audited in depth: `selfcheck_fitter.py` coverage numbers (G12), the neuropil surrogate, `tests/*` written by other roles, `make_archive.py` beyond reading, STAGE2 handoff documents, and the bank files' internal construction (kept as the lead's read-only inputs).
- The D = 2 alpha-scaling law (V x alpha^1.5, rho x alpha^-1.5, b -> alpha b) was re-derived by dimensional argument, not tested against a D = 2 bank.
- The smoke merge is a preflight on a laptop GPU with tiny batches; none of its numbers is production evidence.
