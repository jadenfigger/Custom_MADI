# Two-diffusion-time hypotheses: scripts, outputs, seeds

Tests of the five competing explanations for the ISMRM abstract's single- vs two-Δ result. **Read `FINDINGS.md`
first.** `SPEC_FROZEN.md` is the Step-0 specification record; `LOG.md` holds the pre-registered expectations and the
per-analysis results.

Nothing here writes under `data/` or into any other analysis folder; the published pipeline and stored fits are
untouched. Every posterior is recomputed with the abstract's exact path (`core.py`), verified to reproduce the stored
posterior means to ≤ 2×10⁻¹⁵ relative.

Run from the repo root with `PYTHONUTF8=1 python analysis/two_delta_hypotheses/<script>`, in this order (later
scripts read earlier outputs). Times are on this laptop (16 threads, CPU only) while other jobs were running.

| Script | Analysis | Reads | Writes | Seed | Time |
|---|---|---|---|---|---|
| `core.py` | shared helpers: candidates, posteriors, ⟨A/V⟩ and S_V per entry | library, madi-prep | – | – | – |
| `s0_spec.py` | Step 0a–0e | libraries, universal library (memory-mapped), sidecars | `outputs/s0_spec.json` | 20261102 (voxel pick) | 5 min |
| `s1_tier1.py` | A1, A2, A5 engine: 14 subjects × 5 GM regions × 120 voxels × 7 protocols | madi-prep arms | `outputs/tier1_voxels.npz`, `tier1_example_posteriors.npz` | 20261102 (+ subject offset) | 45–80 min |
| `s1b_summarize.py` | A1 / A2 / A5 tables and figures | tier1 outputs | `outputs/a1_coordinates.csv`, `a2_profile_sets.csv`, `a5_conditional.csv`, `figures/a1_*.png` | – | 1 min |
| `s2_extract_shells.py` | all 16 shells, full and odd/even-direction halves, for the same voxels | raw part-real DWI | `outputs/shells_<sub>_ses-01.npz` | 20261102 | 1 min/subject |
| `s3_calibration.py` | A3: measured noise, between-session signal, split retest, simulation | shells, registrations | `outputs/a3_*.csv` | 20261102 | 25 min |
| `s4_delta_consistency.py` | A4: residuals by shell, interval overlap, Δ-specific k_io at fixed geometry | shells | `outputs/a4_*.csv`, `figures/a4_residuals_by_shell.png` | 20261102 | 7 min |
| `s4b_geometry_compat.py` | A4: profile likelihood of the nine-shell geometry under each protocol | shells, a3 noise | `outputs/a4_geometry_compat.csv` | – | 10 min |
| `s5_cumulants.py` | B2: D, K, third cumulant per Δ; library PCA | shells, library | `outputs/b2_*.csv` | 20261102 (bootstrap) | 10 s |
| `s6_collisions.py` | C2: collision graph and neighbourhood census; cross-reference to voxel widths | coarse library, tier1 | `outputs/c2_*.csv` | – | 5 min |
| `s7_cost.py` | C1 / explanations 3, 5: measured per-shell noise, equal volumes, short-TE Δ19, calibrated likelihood | shells, a3 noise | `outputs/c1_cost*.csv` | 20261103 | 15 min |
| `s8_scaling_collapse.py` | B1 (library-only): scaled-twin collapse with wrong-scaling controls | universal library | `outputs/b1_*.csv`, `figures/b1_collapse.png` | – | 1 min |
| `s9_stick_probe.py` | Discrepancy probe: library + non-exchanging stick compartment (3 subjects) | shells, a3 noise | `outputs/b6_*.csv`, `figures/b6_residuals_stick.png` | – | 12 min |
| `s10_heldout_delta.py` | C3 (MADI part): predict one Δ from the other's posterior | shells, a3 noise | `outputs/c3_heldout_delta*.csv` | – | 5 min |

Simulation truths in `s3_calibration.py` and `s7_cost.py` are library nodes (on-grid), and the synthetic data come
from the library model itself, so those runs measure calibration *given the model is right*; the real data show
model misfit (FINDINGS.md).

`logs/` holds the console output of each run.
