# Phase 3 Independent Verification Audit (Partial: Preflight, P1.1, P1.2, P1.4)

Scope: CPU-only independent verification of `preflight`, `p1_1_discrepancy_and_transfer`, `p1_2_scaling_and_kurtosis`, and `p1_4_springer_reconciliation` under `analysis/priority1_audits/`. `p1_3_gm_mc_and_microphysics` is still running and excluded from this partial pass.

Structured machine-readable output: `analysis/priority1_audits/verification/verification_p1_1_2_4.json`.

## Summary Table

| Workstream | Status | JSON/CSV Finite | Unexpected NaNs/Infs | Unit Checks | Consistency Checks | Reproducibility Max Diff |
|---|---|---:|---:|---:|---:|---|
| `preflight` | **PASS** | 100% | 0 / 0 | Pass | 5/5 exact | `0.0` (260 files + NIfTI counts) |
| `p1_1_discrepancy_and_transfer` | **PASS** | 100% | 0 / 0 | Pass | 8/8 exact | `9.95e-14` params, `3.67e-4` chi2 (float32/64), `1.04e-12` vs worker JSON |
| `p1_2_scaling_and_kurtosis` | **PASS** | 100% | 0 / 0 (16,416 expected derivative boundary blanks) | Pass | 8/8 exact | `0.0` signal & `K` proxy, `9.66e-12` MC SE (float32/64) |
| `p1_4_springer_reconciliation` | **PASS** | 100% | 0 / 0 (11 expected empty-set blanks) | Pass | 6/6 exact | `0.0` relSD%, `7.11e-15` cohort summary |

## Key Findings & Documented Deviations

1. **Preflight (`PASS`)**: All 260 inventoried files exist with exact byte sizes; `c2_sub01_harmonized/sub-01_tissue_seg.nii.gz` independently yields 42,655 cortical GM (label 2) and 22,302 deep WM (label 5) voxels; 21 distinct CDMD part-real sessions confirmed.
2. **P1.1 (`PASS`)**: Zero references to superseded exploratory files in `metrics.json`. Thermal proxy median SD is `0.007213` normalized signal units (plausible `[0.004, 0.01]`).
   - *Documented deviation (`PARTIAL` on LOSO spec bullet)*: T1/T2 use `b=0`-propagated temporal SD proxy (not `ses-01`/`ses-02` rescan variance) on 100 sampled voxels/ROI/subject, with plug-in PSD-projected residual second moment.
   - *Headline locked numbers*:
     - CDMD canonical cortical GM: `T0` `k_io = 69.39 s^-1`, `V = 0.754 pL`, `rho = 1.168e6/uL`; `T2` `k_io = 67.08 s^-1` (`1.30x` 90%-width vs `T0`; `_rhoV2x` `1.19x`).
     - Harmonized full-mask C2 cortical GM (`n=42,655`): fixed-S0 `bayes_V = 0.395 pL` (IQR `0.346–0.456`), `bayes_kio = 72.7 s^-1`; free-amp `bayes_V = 0.378 pL`, `bayes_kio = 78.2 s^-1`, `map_amp = 0.926` (9.1% at lower bound `0.5`).
     - Harmonized full-mask C2 deep WM (`n=22,302`): fixed-S0 `bayes_V = 0.290 pL`, `bayes_kio = 41.3 s^-1`.
     - Frozen CDMD -> C2 transfer excess `chi2` (`sigma_m` units): `99.11` (GM fixed) / `100.21` (GM free), `414.85` (WM fixed) / `416.33` (WM free).
3. **P1.2 (`PASS`)**: All 57,960 surface rows (72 tissues × 805 stored pairs) are finite and positive; 16,416 NAs in derivative columns are expected non-extrapolated boundary blanks matching `metrics.json` fractions (`0.9006`, `0.8161`) to 12 digits. Physics guard confirmed (`G = 460.1 mT/m`, `l_g = 2.90 um < R = 5.80 um` at `V = 0.815 pL`).
   - *Documented deviation (`PARTIAL` on phase-kurtosis bullet)*: Raw walker phase moments are not stored in the universal NPZ and GPU was reserved for P1.3, so `phase_proxy.csv` reports finite-window ensemble cumulant proxies `K(0..1000/1500/2000)` on `k_io=0` row 12904 (includes ECS walkers; strongly window-dependent).
   - *Headline locked numbers*:
     - Full-ROI within-CDMD `beta`: cortical GM median `+0.1` (range `[-0.2, +0.2]`, median `Delta_chi2(0) = 0.275`, width `0.4`); cerebral WM median `-0.4` (range `[-1.0, -0.2]`, median `Delta_chi2(0) = 1.548`, width `0.6`).
     - 100-draw noisy replication: closed-cell falls inside human GM range `95%` of draws (`10%` WM); sticks fall inside human WM range `88%` (`24%` GM).
4. **P1.4 (`PASS`)**: All 11 NAs in final CSVs are expected empty-set blanks (7 in `kio_GM_lt_WM_counts.csv` where count=0; 4 in `peak_sensitivity_linear_log_kde.csv` for A8 which lacks a secondary high-V branch). Paired 4-shell baseline equivalence verified exact (`0.0` diff across 168 rows).
   - *Headline locked numbers*:
     - Pooled cortical `V >= 3 pL` (`n=28,000`): `L2s MAP = 13,997 (49.99%)`, `L2s Bayes = 4,246 (15.16%)`, `A8 MAP = 12 (0.04%)`, `A8 Bayes = 41 (0.15%)`.
     - Subject-level `k_io(GM) < k_io(WM)`: `14/14` for `L2s MAP`, `0/14` for all other arms/methods (`A2`, `A8`, `L8`, `L2s Bayes`).
     - Reconciled all-9 wCV: `_rhoV2x` = `4.6% (rho)` / `5.1% (k_io)` vs canonical = `4.5%` / `5.2%`; Paper I Fig 4a median `|Delta S| = 0.00236`.

## Verification Scripts

All scripts live under `analysis/priority1_audits/verification/`:
- `scan_all_outputs.py` -> `scan_summary.json`
- `check_preflight.py` -> `results_preflight.json`
- `check_p1_1.py` -> `results_p1_1.json`
- `check_p1_2.py` -> `results_p1_2.json`
- `check_p1_4.py` -> `results_p1_4.json`
- `repro_all.py` -> `repro_results.json`
- `build_verification_report.py` -> `verification_p1_1_2_4.json`
