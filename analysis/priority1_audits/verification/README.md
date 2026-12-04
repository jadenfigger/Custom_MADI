# Phase 3 Independent Verification Audit (Complete: Preflight, P1.1, P1.2, P1.3, P1.4)

**Overall Sign-Off: PASS** (zero numerical/unit defects, zero `Inf`, zero unexpected `NaN`s, 36/36 consistency spot-checks exact, all CPU reproducibility checks passed).

Unified machine-readable sign-off artifact: `analysis/priority1_audits/verified_p1_metrics.json`.

## Summary Matrix

| Workstream | Verdict | JSON/CSV Finite | Unexpected NaNs/Infs | Unit Checks | Consistency | Reproducibility Max Abs Diff |
|---|---|---:|---:|---:|---:|---|
| `preflight` | **PASS** | 100% | 0 / 0 | Pass | 5/5 | `0.0` (260 files + NIfTI counts) |
| `p1_1_discrepancy_and_transfer` | **PASS** | 100% | 0 / 0 | Pass | 8/8 | `9.95e-14` params, `3.67e-4` chi2 (f32/64), `1.04e-12` vs JSON |
| `p1_2_scaling_and_kurtosis` | **PASS** | 100% | 0 / 0 (16,416 expected boundary blanks) | Pass | 8/8 | `0.0` signal & `K` proxy, `9.66e-12` MC SE (f32/64) |
| `p1_3_gm_mc_and_microphysics` | **PASS** | 100% | 0 / 0 | Pass | 9/9 | `9.99e-17` cleft 24 NPZs->CSV, `1.04e-14` interp summaries, `2.84e-13` DB Test C chi2, `1.42e-14` DB ratio, `2.22e-16` z-scores |
| `p1_4_springer_reconciliation` | **PASS** | 100% | 0 / 0 (11 expected empty-set blanks) | Pass | 6/6 | `0.0` relSD%, `7.11e-15` cohort summary |

## P1.3 Independent Verification Highlights

- **NaN/Inf/Empty Scan:** All 8 JSONs (`metrics.json`, `cleft_metrics.json`, `db_metrics.json`, `acquired_shell_metrics.json`, `c2_acquired_shell_metrics.json`, `pca.json`, `pca_geometry_heldout.json`, `db_equilibrium_gate.json`) and all 6 final CSVs (`interpolation_acquired_shells.csv`, `interpolation_c2_acquired_shells.csv`, `cleft_comparison.csv`, `db_equilibrium_gate.csv`, `db_signal_grid.csv`, `db_testc_comparison.csv`) are 100% finite with 0 NaNs, 0 Infs, and 0 empty strings.
- **Deliverable 1 (50 Off-Grid GM Points):** CDMD 9 acquired shells max `|dS|/sigma_m = 0.488` (median `0.091`, max `0.945 sigma_th`), C2 9 fitted shells max `|dS|/sigma_m = 0.506` (median `0.092`, max `1.374 sigma_th`), C2 4 held-out low-`b` shells max `0.506 sigma_th`. Raw median errors (`0.00100` CDMD, `0.00087` C2) lie below the median MC SE floor (`0.00138`, `0.00119`), so reported values are upper bounds.
- **Deliverable 2 (20-PC `delta=8 -> delta=6` PCA):** Worst-column `delta=6` max error is `0.0101 sigma_m` (entry-held-out) and `0.0099 sigma_m` (geometry-held-out).
- **Deliverable 3 (Cleft Step-Size Audit):** Recomputed all 1,152 rows of `cleft_comparison.csv` directly from the 24 `cleft_*.npz` files (max diff `9.99e-17`). At `t_s = 1.0 us` vs `0.25 us`, bias reaches `+0.04082` (`3.733 sigma_m`, `7.391 sigma_th`, `z = 19.55`) at tightest packing `(v_i=0.96, V=0.4 pL, k_io=25)`, while `(v_i=0.92, V=0.8 pL)` stays `< 1.0 sigma_m`; halving to `t_s = 0.5 us` cuts worst-case bias ~3x to `1.219 sigma_m` (`2.434 sigma_th`).
- **Deliverable 4 (Detailed-Balance `D_i < D_e` & Test C):** Independently verified `p_ie / p_ei = sqrt(D_e / D_i)` (max diff `1.42e-14`), binomial SE/z-scores (`2.22e-16`), and 13-shell `L8_noB50` `chi2` (`2.84e-13`) with identical GM target signal across all 5 `(D_i, D_e)` pairs (`std = 8.60e-17`). Equilibrium gate passes (`|z_t64| <= 1.48`, flux ratio `[0.9998, 1.0001]`) while naive controls drift `+27.94 SE` at `(1.5, 3.0)`. Equal-`D` `(3.0, 3.0)` matches canonical library within `0.00236` (`0.22 sigma_m`). Hindered `D_i < D_e` worsens fixed-`S0` GM-median `chi2` monotonically (`15.26 -> 17.31 -> 40.22 -> 50.73 -> 119.76`, voxel median `94.11 -> 206.77` vs canonical full-library `22.02`), with every pair hitting `k_io = 70 s^-1`.

## Documented Partial Spec Items & Caveats

- **P1.1 LOSO (`PARTIAL`):** Uses `b=0`-propagated thermal proxy (`0.007213` normalized) on 100 sampled voxels/ROI/subject + plug-in PSD residual moment rather than `ses-01`/`ses-02` rescan variance on all voxels.
- **P1.2 Phase Kurtosis (`PARTIAL`):** Uses finite-window ensemble cumulant proxy `K(0..1000/1500/2000)` on `k_io=0` row 12904 (includes ECS walkers; raw phase moments unavailable and GPU reserved for P1.3).
- **P1.3 Caveats (all `DONE`):** Off-grid errors are upper bounds due to MC SE; C2 `b=50` not simulated; PCA tests library nodes only; cleft runs share geometries but not Brownian paths across `t_s`; DB Test C evaluates one fixed geometry `(V=0.75 pL, v_i=0.88)` and `k_io <= 70 s^-1`.

## Verification Scripts (`analysis/priority1_audits/verification/`)

- `scan_all_outputs.py`, `check_preflight.py`, `check_p1_1.py`, `check_p1_2.py`, `check_p1_3.py`, `check_p1_4.py`, `repro_all.py`, `build_verification_report.py`, `build_verified_p1_metrics.py`.
