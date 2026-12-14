# Block 1 independent repeat | Operational review

The complete 18-batch schedule ran once locally with fresh layout seeds (46121400 + node) and walker
seeds (56121400 + node), no retries, and stopped at the cap. The verifier matched the recorded input
hashes, schedule and raw trajectory dimensions, recalculated the rate calibration, checked for escapes
and rebuilt the signals from raw trajectories (verify_block1_repeat_output.txt:1 through :121).

## Class 1

- Elapsed runner time 142.08 s, peak host working set 470,642,688 bytes, largest device-wide use sampled
  before launch 1,120,600,064 bytes, raw output 102,700,020 bytes (verify_block1_repeat_output.txt:122).
  GPU high-water and process-only GPU memory were not measured.
- All layouts met the packing checks; fresh realised packings were 0.76881, 0.897 and 0.58535 for nodes
  177, 236, 227 (verify_block1_repeat_output.txt:67, :86, :104).
- Maximum absolute occupancy drift was 0.0251465 at node 177, 65/s, coarse step, below the 0.03 review
  screen (verify_block1_repeat_output.txt:73).
- Largest absolute coarse-minus-fine signal change was 0.01928384 at node 177, 65/s, below the 0.025
  review screen (verify_block1_repeat_output.txt:125). No review flag was raised anywhere
  (verify_block1_repeat_output.txt:67 through :139).

## Class 3 (descriptive)

- Repeat-minus-Block-1 signal differences, rebuilt from both blocks' raw trajectories, have a largest
  absolute value of 0.01362729 over all 18 cases and 9 shells (verify_block1_repeat_output.txt:178;
  all cases :166 through :204). No threshold applies; two blocks give one between-block difference per
  case, so this does not establish convergence, covariance or direction accuracy.

## What could not be checked

Discretization and Monte Carlo noise remain inseparable (unmatched Brownian paths across resolutions).
Occupancy is only a flux proxy. No decision-rule, accuracy or false-call analysis was run (not authorized).
No Class 2 analyses. No further batches authorized.
