# Output classes · CDMD voxel-level estimator audit v2

**Class 1 (preregistered, `prereg.md` §§3–7).**
- **Stage A:**
  - `raw/A/noise/` (calibration, Rician-averaging bound);
  - `raw/A/replay/` (full-mask replay);
  - `raw/A/perturb/` (4,096 prefix, attribution);
  - `raw/A/validate/` and `raw/A/fullmask/` (full-cortex responses);
  - `raw/A/controls/controlsA` (RDR §2 reproduction, V0 controls);
  - `gate/stage_A_gate.json`.
- **Stage B:**
  - `raw/B/perturb_cortex/`, `raw/B/perturb_controls/`, `raw/B/perturb_repeat/`;
  - `raw/B/step3/`;
  - `raw/B/variants/`, for the Class 1 variants V0–V4 only. V4 counts as Class 1 only if the averaging bound passes;
  - `raw/B/controls/controlsB` (Class 1 variants and CSF mixtures);
  - `raw/B/erosion/`, at levels whose median retention is ≥ 25 %.
- **Verifier outputs:** `verify_cdmd_audit_v2_stageA_output.txt` and `verify_cdmd_audit_v2_stageB_output.txt`, the
  sections computed from the above.

**Class 2 (exploratory, preregistered as non-decisive).**
- Variants V1s (σ_d × 0.5, × 2), V2s (±5 %), V4u (uncorrected magnitude) and V4s (Rician at the temporal σ).
- V4 itself if the averaging bound fails.
- Voxel-level control metrics.
- Erosion levels with retention < 25 %.
- The baseline-SNR association.
- Half-step (60↔65, 65↔70) control rows.
- Any analysis added after approval, logged in `DEVIATIONS.md` and reported apart: `diagnose_stopT_reference_state.py`
  (Stage A) and `diagnose_v4_nonfinite.py` (Stage B), with their `_output.txt` files.

**Class 3 (derived or infrastructure).**
- `REPORT.md`, `STATUS.md`, `DEVIATIONS.md`, `run_log_stage*.txt` (including `run_log_stageB_resume.txt`).
- The smoke outputs `raw_smoke/` (with `config/smoke_config.json`, a test fixture never used for results) and
  `gate/stage_A_gate_smoke.json`.
- `tests/`.

`raw/` and `raw_smoke/` stay local and are never staged: they hold voxel signals derived from `data/subjects/cdmd/`.

The superseded v1 scaffold (`analysis/2026-12-14_cdmd_estimator_audit/`, commit 6150cfd) produced no Class 1 output.
