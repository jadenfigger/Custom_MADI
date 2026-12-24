# P1 · Does apparent MD follow head position without learning? (CDMD rescans)
Class 2, exploratory human data. 2026-12-23. Seven people, two same-day scans, no learning. Plan frozen before outcomes (`FREEZE.json`); run once after the PI's `approved, run`.

## Answer
**Outcome 3: inconclusive.** The slope of MD change on the predicted b-value change was **0.73 (95% CI -0.26 to 1.72)**. The learning study (L1) led us to expect 0.72. No effect is 0; the full gradient error is 1.

- The estimate lands on the expected value, but the interval includes zero, the expected effect and the full error.
- The position effect is **not confirmed and not excluded**. The kill rule for the correction paper is not met.
- **My precision estimate was too optimistic.** The actual standard error was 0.29, against 0.044 predicted from within-scan noise and 0.125 in the stress case. Gate 2 passed on an assumption that did not hold: scans differ from session to session by more than I modelled.

## Frozen result
| Person | Shift, cortex top (mm) | Weight | Slope |
|---|---:|---:|---:|
| 001 | +7.2 | 6% | 0.76 |
| 002 | +8.8 | 19% | 0.61 |
| 003 | -23.6 | 47% | 0.45 |
| 004 | +1.6 | 1% | -1.77 |
| 005 | 0.0 | 1% | 0.76 |
| 006 | -10.3 | 11% | **2.65** |
| 007 | -4.9 | 16% | 0.58 |

Six of seven slopes are positive. The exception, sub-004, barely moved.

**Does one person drive it?** Not the estimate: leaving out any one person gives 0.50 to 0.98. The *width* is mostly sub-006. Without them it is 0.50 (0.25 to 0.75). I chose to highlight that after seeing the data, and there is no independent reason to exclude them. Without sub-003, the largest mover, it is 0.98 (-0.49 to 2.46).

## Checks
| Check | A gradient error predicts | Found | Reading |
|---|---|---|---|
| 1. Near isocentre | within +-0.25% | **+1.7% (0.1 to 3.4)** | **Failed** |
| 2. Cortex minus white matter | 0 | -0.05 (-0.32 to 0.22) | Agrees |
| 2. Ventricle minus tissue | 0 | 0.18 (-1.90 to 2.27) | Uninformative, as expected |
| 3. 49 ms minus 19 ms | 0 | 0.33 (-1.24 to 1.90) | Undecided |
| 3. 49 ms slope alone | about 0.72 | **1.06 (0.43 to 1.69)** | Supports an effect, but is not the primary test |
| 4. Slope: moved up / moved down | both positive | 0.64 / 0.80 | Agrees |
| 4. Superior-cortex MD: up falls, down rises | reversal | Correct in 2 of 5 movers | **Not shown** |

**Check 4 in detail.** Superior cortex rose in 003 (+7.2%) and 006 (+8.4%), who moved down, as predicted. It also rose in 001 and 002, who moved up, and did not rise in 007. A general rise at the second scan hides the reversal. The slopes are positive in both groups because the frozen model removes any uniform change.

**Comparison with L1 (descriptive).** Superior-cortex MD changed by -2.2% per 10 mm, against -2.3% expected here and -3.2% in L1's motor network. Seven points and one large mover make this weak.

**Robustness.** Nothing changes the outcome: magnitude data 0.75, label-only matching 0.73, stricter tissue 0.76, larger cubes 0.70, partial-volume covariate 0.75, stable blocks 0.70, squared height 0.78. Every interval includes zero.

## Why was it so noisy? (exploratory, after seeing the result)
- **The disturbance looks like a signal offset, not a b-value error.** In several people the whole 19 ms run shifted relative to the b = 0 images by a similar amount at b = 50, 350 and 800 (in sub-006: -2.5, -2.9, -2.3%). A b-value error would grow with b.
- **It differs between the two diffusion times in the same scan.** Sub-006 has slopes of 2.65 at 19 ms and 0.33 at 49 ms. Neither tissue change nor local b-value error should do that.
- **Refitting without the b = 0 images** cancels such an offset:

| | 19 ms | 49 ms |
|---|---|---|
| Slope | 0.88 (0.11 to 1.65) | 1.00 (0.37 to 1.64) |
| Slope without sub-003 | 0.66 (-0.22 to 1.54) | 0.78 (0.55 to 1.00) |
| Near-isocentre change | +0.6% (-0.4 to 1.6) | +0.4% (-0.4 to 1.1) |

These lean toward a position effect, and the near-isocentre failure shrinks. **They cannot upgrade the outcome.** I chose this fit after seeing the failure, on the same seven people. The source of the offset is unknown: scan order is not released.

## Which physiological explanations survive?
- **A general rise in MD at the second scan** (hydration, time of day, brain temperature) is not ruled out. It is also compatible with the signal offset above. The position slope removes it, so it cannot create that slope, but it could affect any before-and-after study.
- **A physiological change that happens to follow the gradient field** is not formally excluded, because the primary interval includes zero. It would have to match in cortex and white matter and appear in both movement directions, which seems unlikely.
- **Partial volume** does not explain the slope.

## What this means for L1
- **It does not confirm** that position produced L1's MD changes, and **it does not clear L1** either.
- L1's own evidence is unchanged. Its saved MD changes follow this scanner type's gradient field with height, at 0.72 of full strength (0.61 to 0.83), and reverse below the isocentre. I found this in Stage A. It is exploratory and still needs a no-learning test.
- Nothing here shows that the learning effect is false.
- New caution: same-day rescans without learning can show MD changes of 1-3% even near the isocentre, similar in size to L1's average motor change (-2.9%), though mostly in the opposite direction here.

## Recommendation: **revise**
Do not advance the correction paper on this result, and do not drop it. **Do not re-analyse these seven people**: they cannot settle the question, and further fits would only be chosen with the answer in view.

A decisive test would need new no-learning data with more people or sessions. Its plan should fix three things in advance: a fit that tolerates signal offsets between runs, noise taken from real rescans, and deliberate movement in both directions. The public repeat-scan set (MICRA) is one candidate, but it needs a new PI ruling. A stable test object moved through the head positions would test the physics directly, but scanning is on hold.

## Verification
- `verification/verify_stageB.py` re-derived the result from the raw images with its own gradient field, block building, MD fit and interval: 0.76 (-0.26 to 1.78), same outcome. Near-isocentre change and superior-cortex slope match exactly. It reuses the saved T1 registration and C1's tissue fractions.
- Stage A numbers: `verification/verify_stageA.py`. Gate details: `GATES.md`.
- Frozen files are unchanged. No deviation from the plan. The exploratory scripts (`b2`, `b3`) have no independent check.

## Limits
Seven people and about 2.7 effective degrees of freedom. C1 had already used these rescans and reported shared signal errors, so checks 2 and 3 were partly exposed. Real distortion appears about 11% stronger than the authors' correction, unexplained. Local b-values were predicted, not measured.
