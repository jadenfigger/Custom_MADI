# C3 amendments

The frozen plan, code and results are unchanged (`scripts/09_freeze.py check`). Everything here was decided **after** seeing C1/C2 reports or the frozen Stage B output unless marked otherwise.

| # | Outcomes seen? | What | Why |
|---|---|---|---|
| A0 | C1/C2 status lines and plans, not C3 associations | Adapter choices by the frozen rules: T(2500) primary (first listed), T(5000) sensitivity; sign -1 because both studies define T as ln S(long) - ln S(short); sub-08 omitted; C1 eligible, real-valued rows only | Required by the plan |
| A0b | As above | C1 releases no anisotropy measure, so its "conventional" step has ADC only. C2 has ADC and l=2 power at b = 1000, 27 ms | Input limitation |
| A1 | **Yes, exploratory** | Stress tests (`scripts_stageB/12_stress.py`): each study's own thickness proxy, white-matter and CSF fractions; position; single-time signal; removal of C2's seven susceptibility-prone parcels; tissue-corrected T; the five participants with released labels; and C2's early (12-27 ms) response | C1 and C2 both name thickness/partial volume as the main rival, and C2's repeatability failure comes from those seven parcels. The frozen controls used group-average thickness only |
| A2 | **Yes, exploratory** | Reverse test: does thickness still track timing after adjusting for T1w/T2w? | Asks whether either variable can be preferred |
| A3 | **Yes, exploratory** | Leave-one-lobe-out sign and size of the T1w/T2w association (`13_lobes_and_counterexamples.py`) | Checks whether occipital cortex alone carries it |

Stress-test p-values are uncorrected. They can weaken a frozen finding; they cannot create a new supported one.
