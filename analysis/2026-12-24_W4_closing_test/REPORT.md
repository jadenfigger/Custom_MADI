# W4 closing test: result

2026-12-24. 133 people, 18 to 30 ms. **Class 2, exploratory.** Run once after the PI's `approved, run` ([approval](APPROVAL.txt), [plan](ANALYSIS_PLAN.md), [lock](PLAN_LOCK.json)). No deviation from the plan.

## Decision: STOP, UNRESOLVED
**The visual cortex line closes.** Two of the four combinations pass; all four were needed. These data cannot settle the question. **This is not evidence that the effect is absent.**

- **Position does not explain the excess.** Adjusting for height and front-to-back position leaves it large, and it passes on both signals.
- **Thickness leaves it undecided.** The excess stays just above 0.010, but about 12% of random region groups do as well, so it no longer stands out.

| Model | Signal | Excess | 95% interval | Shuffle p | Passes? |
|---|---|---:|---|---:|---|
| A: thickness | Noise removed (`S_rc`) | +0.014 | 0.010 to 0.017 | 0.117 | **No** |
| A: thickness | Not removed (`S`) | +0.013 | 0.010 to 0.016 | 0.114 | **No** |
| B: position | Noise removed (`S_rc`) | +0.037 | 0.035 to 0.040 | 0.019 | Yes |
| B: position | Not removed (`S`) | +0.033 | 0.031 to 0.035 | 0.019 | Yes |

Both failures are on the shuffle test alone. W4's own model gave +0.022 (`S_rc`, sinus regions out). For B, 0.019 is the smallest p possible: no other group matched visual cortex.

**Check.** Separate code gives the same excesses and intervals to four decimals. With its own random draws, p is 0.119 and 0.124 for A, and 0.014 for both B rows ([output](verification/verify_real.txt)).

## Descriptive only (cannot change the decision)
- **Thickness and position together:** +0.033 (0.030 to 0.036) with noise removed, +0.034 (0.032 to 0.036) without. Mostly extrapolation.
- **Across people:** thinner visual cortex, relative to the comparison regions, does not go with a larger W4 excess (r = −0.03, −0.20 to 0.14). Absolute visual thickness gives r = −0.16 (−0.32 to 0.01). Neither clearly supports the thickness explanation.
- **Each visual region.** Cuneus is lowest in every combination:

| Region | A, `S_rc` | A, `S` | B, `S_rc` | B, `S` |
|---|---:|---:|---:|---:|
| Pericalcarine | +0.014 | +0.023 | +0.042 | +0.046 |
| Cuneus | +0.002 | +0.005 | +0.018 | +0.019 |
| Lingual | +0.019 | +0.014 | +0.043 | +0.036 |
| Lateral occipital | +0.020 | +0.010 | +0.046 | +0.031 |

## Limits
- **Extrapolation.** Visual cortex is about 2 SD thinner and further back than the comparison regions, so both models project their trend beyond the data. That may be why the excess in B is larger than in W4.
- **The thickness measure is a proxy.** It comes from region labels, not cortical surfaces. If true thickness were the cause, part of the excess could survive model A.
- **Thickness overlaps with myelin.** Adjusting for it can also remove real biology.
- **Same data as W4.** Passing model B does not show the excess is specific to visual cortex. On synthetic maps, chance regional quirks that matched W4 usually passed the full test too ([simulation](verification/pass_chance.txt)).
- **The intervals cover differences between people,** not the choice of regions. Only the shuffle test covers that.
- **The design was chosen after seeing W4's results.** Eddy currents remain uncorrected.

Eddy-current reprocessing is not proposed, because the test did not pass.
