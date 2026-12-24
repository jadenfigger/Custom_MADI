# Amendments after the freeze (2026-12-23)

## Amendment 1 (technical; no outcome value had been seen)

The first run after the freeze stopped with an error. The published CMRO2, OEF and M maps hold NaN outside fitted voxels, and a zero weight times NaN is NaN, so every regional CMRO2 and OEF was empty. `s03_extract.py` now sets invalid voxels to zero before the weighted sums, where their weight is already zero. Validity rules, regions and statistics are unchanged. New hash: `AMENDED_HASHES.json`.

## Amendment 2 (exploratory; made after the outcomes were seen)

CMRO2 rose only 0.7% in the anatomical visual region, against the published 12%. `s09_response_check.py` was added to find out why, and runs the primary model once more in the published activation region. That region was selected on the group CBF response of these same people, so it is a positive control and a sensitivity check. It cannot replace the primary test. It also repeats the primary model with the two people removed by the 70% validity rule (`sub-05532`, `sub-14445`).
It also counts failed voxels as zero, as the published averages do (found when the grey-matter mean, 147, did not match the published 138; with their convention it is 137).
The primary result, the regions, the exclusions and the frozen scripts were not changed.
