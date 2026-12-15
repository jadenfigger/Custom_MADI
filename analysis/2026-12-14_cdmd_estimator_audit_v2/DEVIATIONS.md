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
