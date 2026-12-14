# Block 1 | Operational review

The complete approved schedule finished locally and stopped at the cap. The verifier matched the recorded input hashes, schedule and raw trajectory dimensions, recalculated the rate calibration, checked for escapes and rebuilt the signals. See verify_block1_output.txt:1 through verify_block1_output.txt:120.

## Class 1

- Elapsed runner time was 145.47 s, peak host working set 478,507,008 bytes, largest device-wide use sampled before launch 1,120,600,064 bytes, and raw output 102,699,959 bytes (verify_block1_output.txt:121). GPU peak and process-only GPU memory were not measured. The dry-run projection overcounted startup.
- All layouts met the packing checks (verify_block1_output.txt:67, verify_block1_output.txt:85, verify_block1_output.txt:103). Maximum absolute occupancy drift was 0.0263672 (verify_block1_output.txt:106 and verify_block1_output.txt:112). This does not independently establish flux balance.
- The largest absolute coarse-minus-fine signal change was 0.02138693 at node 177, rate 65/s (verify_block1_output.txt:124). No operational review threshold was crossed (verify_block1_output.txt:67 through verify_block1_output.txt:139).
- Return costs for PI review. The contrast vectors are descriptive (verify_block1_output.txt:140 through verify_block1_output.txt:161). A single shared layout per node and unmatched Brownian paths across resolutions leave sampling noise and bias inseparable. No convergence, classification accuracy, or false-call conclusion follows. Free diffusion and sealed crossings had analytic or unit checks only.

No Class 2 analyses. No additional batches authorized.

## Execution record

PI approved the proposed design in chat. The original checkout was on exp/option3-block1-2026-12. Git denied index.lock creation, preventing the scheduled pre-run commit. The temporary bundle was removed at PI request. Input hashes matched the smoke record before launch. The design and preregistration were locked read-only and their hashes recorded in STATUS.md. This procedural departure is recorded here to preserve the locked preregistration.
