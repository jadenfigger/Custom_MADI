# P1 frozen analysis plan · does apparent MD follow head position without learning? (CDMD)

Class 2. Authorized by the 2026-12-23 PI rulings (RDR). Frozen before any between-session MD change was formed. Hash and time: `FREEZE.json`. Later changes go in `REPORT.md` as amendments; this file is not edited.

## What was known at freezing
- **Prior use of these rescans.** C1 already analysed the same seven pairs for a different question (timing contrast T). I did not open its `ADC19` column or any session signal table.
- **Partial exposure.** C1's report says that rescan changes in cortical *signal* track adjacent white matter (slope 1.0) and that its 19 and 49 ms errors correlate (0.79, 0.56). It does not relate them to head position or report MD. Checks 2 and 3 below are therefore not fully blind.
- Seen: headers, labels, T1 images, L1's saved results, and within-shell noise residuals of the seven pairs (each shell divided by its own mean, so no MD can be recovered).

## Data
Seven people (sub-001..007), two same-day sessions, about 1 h apart, repositioned. Real-valued DWI primary, magnitude check. No exclusions.

## Measure
- **Locations:** 16 mm cubes fixed in ses-01 scanner space and carried to ses-02 by the rigid transform, separately for cortex (voxel fraction >= 0.6), white matter (>= 0.9), ventricles (>= 0.9). Minimum 25 / 40 / 15 voxels in **both** sessions; 2-voxel slab edge removed.
- **MD:** block mean of signed signal, mean over directions, then weighted log-linear fit over b = 0, 50, 350, 800 (19 ms, primary) or 0, 200, 950 (49 ms, check). Weights = volumes x exp(-1.6 b), b in ms/um2. Change y = ln MD(ses-02) - ln MD(ses-01).

## Predictor (one)
**x = change in ln(local b / nominal b)** at the block's true distance from isocentre in each session, from the scanner's own gradient field. The field was recovered from the distortion-correction edges of the T1 images (`a2_isocentre.py`), so no parameter comes from diffusion data.
- *Physics:* a coil field obeys Laplace's equation; its leading error grows with squared height. Here ln b falls by 2.9e-5 per mm2 (R2 0.998 with radius).
- *Why not squared height alone:* two people moved 16-19 mm front-to-back, which also changes local b. Squared height is the named robustness predictor.
- *L1:* the same predictor describes L1's saved MD changes at all heights, including the reversal below isocentre.

If y = beta * x, then **beta = 0** means no position effect and beta near 1 means the full physical error. **Expected beta = 0.72 (L1, 95% CI 0.61-0.83).** Half of expected = 0.36.

## Primary test
Per person: slope of y on x over cortex + white-matter blocks, with an intercept per tissue, so a uniform session change cannot contribute. Across people: mean slope weighted by each person's sum of squared x (geometry only), person-clustered (CR2) standard error, Satterthwaite t, 95% CI. The test is run once.

## Decision rule (evaluated in this order)
2. **Excluded:** upper 95% limit < 0.36. This kills the correction paper.
1. **Supported:** lower 95% limit > 0, **and** every leave-one-person-out estimate >= 0.36, **and** cortex-only and white-matter-only estimates both >= 0.36.
3. **Inconclusive:** anything else.

If "supported" holds but the interval without sub-003 includes zero, the report must say in its first lines that the result depends on one person.

## Checks (reported, not part of the rule)
1. Near isocentre (|z| < 20 mm in both sessions): mean MD change with 95% CI; expected within +-0.25%.
2. Same proportional change in tissues: cortex minus white-matter slope; ventricle minus tissue slope. **The ventricle check is weak by design** (standard error about 0.2-0.4) and cannot confirm equality.
3. 49 ms slope minus 19 ms slope.
4. Direction: slopes in those who moved up (001, 002) and down (003, 006, 007) separately; sign of superior-cortex change in each person. sub-004 and sub-005 barely moved and act as near-zero controls.

A gradient error predicts all four. Physiology (hydration, time of day, posture) has no reason to follow the coil field, reverse with direction of movement, or spare the isocentre.

## Descriptive comparison with L1
Superior cortex (within 30 mm of the ses-01 cortex top): slope of mean MD change against vertical shift, % per 10 mm. Expected here -2.3, against -3.2 in L1's motor network, because CDMD heads sit about 28 mm lower.

## Robustness
Leave each person out, especially sub-003; label-only (Procrustes) instead of registration-based matching, and both shift measures for the descriptive slope; squared-height predictor; stricter tissue masks (0.8 / 0.99); 24 mm cubes; partial-volume change predicted from label fractions as a covariate; only blocks whose tissue fractions changed < 0.03; magnitude data.

## Verification
Headline numbers re-derived by separately written code that imports nothing from `scripts/`. Anything decided after seeing results is labelled exploratory.

## Limits fixed in advance
- Seven people, about 2.7 effective degrees of freedom; sub-003 carries 47% of the weight.
- A positive result shows that position **can** produce such a change. It does not show that the learning effect is false.
- A slope below 1 is expected (diffusion is not mono-exponential; L1's position estimates carry error), so this does not calibrate the coil.
