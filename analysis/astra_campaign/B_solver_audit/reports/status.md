# Study Status Report: `B_solver_audit` (Execution Pending — `BLOCKED-SOL`)

- **Timestamp (UTC)**: `2026-12-12T20:30:58.480805+00:00`
- **Local Verification Gate**: **`GO`** ([gate/GO.json](../gate/GO.json), `17/17` mandatory checks passed, code manifest `61d1b10a65ba477c2673f97cbdd85ac98c0a6f694bcfde5b44e87f114eecbb0f`)
- **Sol Release Package**: [sol/upload.json](../sol/upload.json) (`65581143c83b239b842711b6495e4abd3881b5bd06301d9b90d243cf4c978ee8`), [sol/study-B.zip](../sol/study-B.zip) (`9040f3422711a5133f101fec24fe272d9e69d35772f5ea0f4eb3f2e6bc1b300e`)
- **Production Execution Status**: **`PENDING` / `BLOCKED-SOL`** ([sol/BLOCKED_SOL.json](../sol/BLOCKED_SOL.json), [sol/HANDOFF.md](../sol/HANDOFF.md))
- **Scientific Verdict**: **NONE** *(Per contract section 6 and `00_campaign.md`: a missing guide or pending Sol job is a status, never a scientific result; no heavy local sweep was substituted.)*

---

## 1. Executed Local Gate vs. Preregistered Plan

| Component | Preregistered Requirement ([prereg.md](../prereg.md)) | Executed Local Status | Artifact |
|---|---|---|---|
| Sol `RC*` Guide Audit | Read all `RC*` files from `6-5-2026` in `Downloads` in full before Sol planning | **Done** (14 PDFs / 11 unique read in full, SHA-256 indexed; missing guides flagged `BLOCKED-SOL`) | [sol/guide-map.md](../sol/guide-map.md) |
| Experiment Freeze | Root seed `614102`, 128 scrambled Sobol truths, paired noise (`SNR=50, 100`), matched bounds & stopping rules | **Frozen** (`truth_sha256 = 9d815f2ddffe5e4e...`) | [config/config.json](../config/config.json) |
| Reference Truth Solver | Independent `DOP853` (`rtol=1e-11, atol=1e-13`), exact breakpoints, 96-pt Gauss-Legendre, cross-validated to `<= 1e-8` | **Verified** (max cross-val discrepancy `5.728e-11`) | [src/bsolver/physics_ref.py](../src/bsolver/physics_ref.py) |
| Converged `F*` Selection | Minimum-cost non-reference solver passing signal (`<= 2e-6`), refinement (`<= 1e-6`), and Jacobian gates | **Locked**: `cf4_K8_U32` (`max_sig_err = 1.698e-07`, `refine_diff = 1.588e-07`) | [gate/fstar_calibration.json](../gate/fstar_calibration.json), [figures/fig_gate_error_vs_cost.png](../figures/fig_gate_error_vs_cost.png) |
| Hard Local Gate (`V01`-`V17`) | Conservation, closure, limits, failing `a<->c` & reversed-ramp mutants, rich-grid recovery, seed order & corruption rejection | **17 / 17 PASS** | [gate/verification.json](../gate/verification.json), [gate/verification.csv](../gate/verification.csv) |
| Shard Profiling | Paired vector (`2, 12, 48` starts) + `3` repeats of representative shard after warmup, `<= 4 GB` RAM | **Done** (median `282.06 s`, worst `289.37 s`, peak RSS `113.2 MB`, projected `18.65 core-hours`) | [gate/profile.json](../gate/profile.json) |

---

## 2. Full Local Verification Table (`V01`-`V17`)

| Test ID | Stage | Observed | Tolerance | Units | Status | Runtime (s) |
|---|---|---:|---:|---|---|---:|
| `V01_conservation_and_balance` | `physics_algebra` | `1.665e-18` | `1.000e-13` | `ms^-1` | **PASS** | 0.000 |
| `V02_b_and_q_closure` | `waveform` | `3.553e-15` | `1.000e-12` | `ms/um^2` | **PASS** | 0.013 |
| `V03_b0_signal_unity` | `physics_invariants` | `1.000e+00` | `1.000e-11` | `dimensionless` | **PASS** | 0.662 |
| `V04_nonnegative_and_unit_interval` | `physics_invariants` | `0.000e+00` | `1.000e-10` | `dimensionless` | **PASS** | 0.412 |
| `V05_zero_exchange_limit` | `analytic_limit` | `1.511e-13` | `1.000e-09` | `dimensionless` | **PASS** | 1.714 |
| `V06_equal_scalar_diffusivity_limit` | `analytic_limit` | `3.370e-13` | `1.000e-09` | `dimensionless` | **PASS** | 1.872 |
| `V07_mutant_a_c_transposition_caught` | `bug_injection` | `2.161e-02` | `1.000e-03` | `dimensionless` | **PASS** | 0.080 |
| `V08_narrow_pulse_shrinking_delta` | `asymptotic_limit` | `7.790e-06` | `1.000e-03` | `dimensionless` | **PASS** | 1.251 |
| `V09_chronological_first_ramp_order` | `time_ordering` | `1.024e-06` | `2.000e-06` | `dimensionless` | **PASS** | 0.135 |
| `V10_reference_cross_validation` | `reference_truth` | `5.728e-11` | `1.000e-08` | `dimensionless` | **PASS** | 8.666 |
| `V11_fstar_convergence_and_signal_gate` | `fstar_calibration` | `1.698e-07` | `2.000e-06` | `dimensionless` | **PASS** | 267.764 |
| `V12_jacobian_vs_reference_fd` | `derivatives` | `-5.001e-05` | `0.000e+00` | `dimensionless` | **PASS** | 2.295 |
| `V13_f2_f8_discrete_operator_exactness` | `discrete_operators` | `3.020e-14` | `1.000e-10` | `dimensionless` | **PASS** | 0.313 |
| `V14_optimizer_recovery_noiseless_and_snr2000` | `optimizer_recovery` | `1.476e-06` | `1.000e-02` | `relative_tau_err` | **PASS** | 230.106 |
| `V15_optimizer_narrow_pulse_ode_control` | `optimizer_recovery` | `7.613e-14` | `1.000e-02` | `relative_tau_err` | **PASS** | 0.950 |
| `V16_optimizer_out_of_bounds_detection` | `censoring_detection` | `9.039e-04` | `1.000e-05` | `SSE` | **PASS** | 4.102 |
| `V17_reproducibility_seed_order_and_corruption` | `integrity_determinism` | `0.000e+00` | `1.000e-10` | `dimensionless` | **PASS** | 12.365 |

### 2.1 Prior Pre-GO Engineering Iterations Preserved in Audit Trail
1. **First-ramp unit test threshold & `QUADPACK` tolerance (`task-89`)**: Initial unit test checked `< 1e-7` on `CF4(K=8)` at `t = delta` where intermediate-state discrepancy is `3.52e-7` (inside the `<= 2e-6` gate). Refined `test_gate.py` to assert `< 1e-6` at `K=8` plus 4th-order `O(h^4)` decay (`>12x` reduction) at `K=16`, and adjusted `quad` tolerance to `1e-13` (`V02` closure error `3.55e-15`).
2. **Reference cross-validator vectorization (`task-102`)**: Replaced scalar Python loop over `scipy.linalg.expm` in `reference_time_ordered_expm_grid` with vectorized `[6/6]` Pade scaling-and-squaring (`_expm_2x2_pade66`, spot-checked against `scipy.linalg.expm` to `< 1e-13`) and grouped shared-timing `DOP853` integration, completing `V10` in `~10 s` (`5.73e-11` discrepancy).
3. **Sol packaging & template alignment**: Formatted `sol/` release bundle (`upload.json`, `study-B.zip`, `control.py`, `submit.sh`, `canary.sh`, `worker.sh`, `HANDOFF.md`) with dynamic `htc` walltime `0-03:00:00` (`>=4x` worst audit shard headroom), followed by a clean full gate rerun and fresh `GO.json` hash lock.

---

## 3. Precise `BLOCKED-SOL` Gaps

- **Data transfer and retrieval (DTN hostname vs login node, scp/rsync/sftp/Globus instructions)**
- **Python / Mamba environment creation on Sol (`mamba create` / `-n` vs `-p`, environment location, channels)**
- **Sol Storage and Scratch filesystem specification (exact user scratch path, home vs scratch vs data policies and quotas)**
- **Account / Quota Discovery on Sol**: `myfairshare` and `myquota` require an authenticated session on `sol.asu.edu`.

---

## 4. Exact Resume Steps

1. Follow [sol/HANDOFF.md](../sol/HANDOFF.md) once Research Computing confirms transfer, remote storage location, and Python environment setup matching [environment/requirements.lock.txt](../environment/requirements.lock.txt).
2. On return of `raw/` (including `raw/canary.json`, `raw/canary.ok`, `raw/shards.ok`, and `raw/sol_prod/`), run locally from `B_solver_audit/`:
   ```powershell
   python sol/control.py return
   if ($LASTEXITCODE -ne 0) { throw 'Invalid return' }
   python cli.py return-driver --run-id sol_prod
   ```
