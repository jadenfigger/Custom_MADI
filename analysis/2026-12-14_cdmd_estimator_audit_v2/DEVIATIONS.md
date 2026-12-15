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
