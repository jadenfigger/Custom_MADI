# Deviation log · CDMD estimator audit v2

`prereg.md` is locked, so deviations made after approval are recorded here.

- **2026-12-15 — no deviation from the frozen plan.**
  - Stage A ran as preregistered from 6531f8f.
  - `verify_cdmd_audit_v2.py --stage A` returned STOP-T. As the prereg requires, the study halted with no Stage B.
  - The verifier was not edited and the gate was not rewritten.
  - One addition was made after the gate: `diagnose_stopT_reference_state.py`. It is read-only (no fitting, no
    writes to `raw/` or `gate/`) and characterizes the 12 failures. Its output is
    `diagnose_stopT_reference_state_output.txt`.
- **Proposed for a PI ruling, not applied:** change the reference-vs-replay comparisons
  (`verify_cdmd_audit_v2.py:471`, `:583`) from an absolute 1e-9 on all four outputs to the prereg §3 per-output
  replay tolerances; re-verify Stage A from the existing raw outputs; continue to Stage B only if the gate then reads
  CONTINUE. Reasoning is in `REPORT.md`.

- **2026-12-15T14:47Z — APPLIED, deviation 1 (verifier tolerance).**
  - **Authorization:** after reading the Stage A brief (`pi_briefs/2026-12-15_PI_BRIEFING.md`) the PI replied:
    "Approve and continue for stage B".
  - **Change:** `verify_cdmd_audit_v2.py` gains `replay_match()`. It is used at the two reference-vs-replay checks,
    formerly lines 471 and 583. Both now use the prereg §3 per-output replay tolerances from the locked config:
    k_io abs 1e-6 s⁻¹, ρ and V relative 1e-9, v_i abs 1e-9. Before, they applied an absolute 1e-9 to all four
    outputs.
  - **Unchanged:** no run code, config, prereg, raw output or other check was changed. The `variants` V0-vs-replay
    check compares k_io only at 1e-9 abs and is left as is.
  - **Stage A provenance:** the verifier is outside the run-code fingerprint (`src/core.py` `CODE_FILES`), so Stage A
    provenance is unchanged.
  - **Superseded files:** the Stage A verify output and gate were regenerated from the existing `raw/A`. The STOP-T
    versions are in git at 9553301 (`verify_cdmd_audit_v2_stageA_output.txt`, `gate/stage_A_gate.json`).
  - **What follows:** Stage B runs only if the regenerated gate reads CONTINUE.

- **2026-12-15 — APPLIED, deviation 2 (verifier robustness; no decision rule changed).**
  - **Authorization:** while Stage B was running, the PI asked "Also fix the verifier".
  - **Changes to `verify_cdmd_audit_v2.py`:**
    1. The Step 1 replay relative error no longer divides 0/0. This was the RuntimeWarning at the top of the Stage A
       output. A stored zero with a zero difference counts as exact; a stored zero with a nonzero difference becomes
       inf and fails.
    2. `replay_match()` also returns the worst per-output differences, so a reference-vs-replay failure message
       states its size.
    3. A new `--no-gate` option re-runs the verification read-only and does not rewrite `gate/stage_A_gate.json`. A
       zero-history briefer can then re-verify without changing the gate.
  - **New tests:**
    - `test_replay_match_per_output_tolerances`: ρ rounding passes, and a real change in any output fails.
    - `test_no_gate_flag_leaves_gate_untouched`.
    - The suite now has 36 tests, all passing (`tests_after_deviation2.txt`).
  - **Unchanged:** tolerances and gate and Stage B decision rules. No run code, config, prereg or raw output was
    touched. The verifier is outside the run-code fingerprint, and Stage B was not interrupted.
  - **Check after the change:** `verify --stage A --no-gate` with the patched verifier exited 0 (INTEGRITY PASS, gate
    CONTINUE).
    - Its output is identical to `verify_cdmd_audit_v2_stageA_output.txt`, except that the two RuntimeWarning lines
      are gone.
    - `gate/stage_A_gate.json` was byte-identical before and after.
    - The committed Stage A output is kept as the record of the gate-writing run, so its `V:<line>` citations stay
      valid.

- **2026-12-15 — Stage B pause and resume (no change to the frozen plan).**
  - **Pause:** on PI request, Stage B was stopped cleanly between jobs at 12,281 s, after 126 completed jobs
    (`run_log_stageB.txt`). Every job had its `.npz` and `.json` completion marker; no partial output remained.
  - **Resume:** on the PI's instruction it was restarted with the same command, logging to a new file
    (`run_log_stageB_resume.txt`) so the original log was kept. It ran 13:25–14:03 local time. The 126 finished jobs
    were skipped by the provenance check, and the remaining 22 (controlsB and 21 erosion) ran.
  - **Cap:** the runner's 8 h wall cap counts from each launch, so the resumed launch was wrapped in a 16,400 s
    watchdog to keep the total under the 8 h prereg cap. Total Stage B time was 14,557 s (4.04 h); the watchdog did
    not fire.
  - **Unchanged:** no run code, config, prereg, library or completed raw output.
- **2026-12-15 — post-run diagnostic (read-only, not preregistered).**
  - `verify_cdmd_audit_v2.py --stage B` reported `INTEGRITY: FAIL (16)`: non-finite `V4_magnitude_rician` values in
    16 variants jobs (`verify_cdmd_audit_v2_stageB_output.txt:778-793`).
  - `diagnose_v4_nonfinite.py` was added to characterize them. It reads `raw/B/variants/` only: no fitting, no writes
    to `raw/` or `gate/`, and no change to the verifier. Its output is `diagnose_v4_nonfinite_output.txt`.
  - The verifier was not edited and was not re-run.
- **Proposed for a PI ruling, not applied (deviation 3):** exclude voxels with `s0_mag ≤ 0` from the magnitude
  variants (V4, V4u, V4s) in the verifier, and re-verify Stage B from the existing raw outputs with no refit.
  V4 stays Class 2 either way. Reasoning is in `REPORT.md`.
