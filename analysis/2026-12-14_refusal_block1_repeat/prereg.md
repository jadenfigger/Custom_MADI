# Block 1 independent repeat preregistration | 2026-12-14

Authorized by PI ruling 2026-12-14 (root research_decision_record.md, "PI rulings · 2026-12-14",
items 1-2): one independent repeat of Block 1, same 18-batch cap, no retries, fresh cell layouts and
fresh random walker seeds, then stop for review.
Hard cap 18 nine-shell batches, one layout per node, one local GPU, no retries.
Stop on execution failure. Never expand, fit human data, test decision rules or recommend acquisition.

## Design

Identical to analysis/2026-12-14_refusal_block1/prereg.md (locked, SHA-256
F0951F4FA067188908F96F0B8DF216830285C0C589C7CBD3640CDA894A41A8A5) in every respect except seeds.
config/design.json differs from Block 1 only in layout_base 46121400 (was 26121400) and walk_base
56121400 (was 36121400). Layout seed 46121400 + node, walker seed 56121400 + node; these six seeds
are disjoint from all six Block 1 seeds (tests/test_block1_repeat.py::test_fresh_seeds). The seed
values were chosen arbitrarily before any repeat output existed; no other value was tried.
Nodes, rates, time steps, walkers, shells, signal formula, U/V mixtures and contrasts are unchanged.

## Operational decisions

Same fail-closed checks and review flags as Block 1: packing within max(.005, 4 point SE,
5 spatial SE) and .02 of bank, exact Eq 5 calibration, no escapes, review flag if maximum occupancy
shift > .03 or absolute coarse-fine difference > .025 on any shell.
The verifier additionally prints, per case, the repeat-minus-Block-1 signal difference rebuilt from
both blocks' raw trajectories. This is descriptive only: no threshold is applied to it and no
convergence, covariance or accuracy verdict follows from two blocks.
Both branches stop and return to the PI.

## Deviations
