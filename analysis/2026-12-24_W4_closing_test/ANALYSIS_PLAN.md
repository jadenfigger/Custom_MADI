# W4 closing test: analysis plan

Written 2026-12-24, before any fit of model A or B to real data. **Class 2 whatever happens.** Authority: PI rulings 2026-12-24, item 2. [`closing_test.py`](scripts/closing_test.py) is the executable version. It refuses real data until every hash in `PLAN_LOCK.json` matches and `APPROVAL.txt` records `approved, run` for that lock. It runs once.

**Question.** Does visual cortex still lose less diffusion signal than expected from 18 to 30 ms once cortical thickness, or position in the head, is taken into account?

## Already known
- **All W4 results,** including the excess of +0.023 (`S_rc`) and +0.018 (`S`), and the failed locked shuffle test (p = 0.14).
- **W4's own model passes the shuffle test on both signals** once groups touching the sinuses are left out.
- **This design was chosen after seeing both.**

## Design
- **People and signals:** as in W4: 133 people, the same D (b = 4200, 18 to 30 ms) and the same starting signal (b = 2200, 18 ms). Stop if fewer than 100. `S_rc` has the noise floor removed; `S` does not.
- **Regions:** 24, left and right averaged. Visual: pericalcarine, cuneus, lingual, lateral occipital. The other 20 set the trend. Dropped: entorhinal, fusiform, inferior temporal, lateral and medial orbitofrontal, parahippocampal, rostral anterior cingulate.
- **Model A:** starting signal + myelin map + the person's own thickness (`thickness_label_mm`).
- **Model B:** starting signal + myelin map + height (`mid_z`) + front-to-back position (`mid_y`), from C3's `parcels_DKT.csv`.
- **Excess:** mean over the 4 visual regions of D minus the trend, averaged over people, 95% t interval.
- **Shuffle test:** W4's method, 5,000 rotations, seed 20261224, groups with a dropped region discarded, one-sided p. This keeps 3,066 rotations in 192 distinct groups. The visual group itself is drawn 56 times, so p cannot go below 0.019.

## Decision
A combination **passes** if its excess is at least 0.010, its interval is above 0 and its shuffle p is below 0.05.

| Result | Rule | Next |
|---|---|---|
| **PASS** | All four combinations pass | Propose eddy-current reprocessing to the PI |
| **STOP, EXPLAINED** | In A or in B, the excess is below 0.010 on both signals | Close the line |
| **STOP, UNRESOLVED** | Anything else | Close the line; not evidence that the effect is absent |

## Descriptive only
- Thickness and position in one model (mostly extrapolation).
- Across people: correlation of visual thickness, minus the comparison regions' thickness, with W4's saved person-level excess. The thickness explanation predicts a negative one. W4 is not refitted.
- Each visual region.

## Chance of each result ([full table](verification/pass_chance.txt))
Synthetic maps with real predictors. "Scatter" is how far regions stray from the trend for no known reason. Published W4 numbers suggest 0.009 to 0.014.

| Truth | PASS, scatter 0.010 to 0.013 | PASS, scatter 0.016 to 0.020 |
|---|---:|---:|
| No effect, ignoring what W4 showed | 1 to 3% | 3 to 4% |
| W4-sized effect | 54 to 75% | 29 to 51% |
| C2-sized effect | 78 to 95% | 47 to 71% |
| **No effect, given what W4 showed** | **61 to 89%** | **30 to 49%** |
| W4-sized effect, given what W4 showed | 68 to 92% | 28 to 64% |

If an ordinary explanation caused all of W4's excess (scatter 0.007 to 0.013), PASS is wrong this often:

| True cause | All maps | Given what W4 showed |
|---|---:|---:|
| Thickness, exactly as measured | 2 to 7% | under 1% |
| Thickness, but our measure is a proxy | 17% | 4 to 10% |
| Front-to-back position | 3 to 7% | 0 to 4% |
| **Half thickness, half position** | **17 to 31%** | **14 to 28%** |

## What each result may claim
- **PASS:** neither thickness alone nor position alone accounts for the excess. **Not** that it is specific to visual cortex, nor that the two together fail to explain it.
- **EXPLAINED:** adjustment removes the excess. Thickness and myelin overlap, so this can also remove real biology.

## After the run
Separate code ([`verify.py`](scripts/verify.py)) recomputes the headline numbers. `REPORT.md` is one page or less. Anything added later is labelled exploratory.
