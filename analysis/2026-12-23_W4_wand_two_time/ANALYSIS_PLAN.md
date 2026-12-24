# W4 analysis plan: WAND at two diffusion times

Frozen 2026-12-23, before any S or S_rc row of the multi-time table was loaded. Class 2, exploratory. Authority: PI rulings 2026-12-23, item 1.
`scripts/analyse.py` is the executable version of this plan. Both are hashed in `PLAN_LOCK.json`. The script refuses real data until the hashes match and `APPROVAL.txt` records the PI's `approved, run`.

## Question
From 18 to 30 ms, does visual cortex lose less signal than its starting signal and its myelin predict, in new people?

## Prior exposure
- An earlier agent accidentally displayed one S value (one person, one non-visual region, one diffusion time).
- The November two-person pilot (`sub-00395`, `sub-01187`; findings index item 055, report X1) computed tissue-class median signals and timing exponents from these same scans. **While checking it, this agent displayed the start of that report: whole-tissue-class medians at the eight shells and one 18→30 ms exponent for `sub-00395`.** They are not regional and say nothing about visual cortex against the rest. Both people stay in; a sensitivity analysis removes them.
- The hypothesis, the visual group and the trend method come from C2 (seven other people), where they were chosen after seeing the maps.
- Read for planning: noise rows (`sigma_rel`), QC tables, the single-time CHARMED predictors and maps, sidecars, gradient tables.

## Data
- **People:** passing AxCaliber runs 1 and 2, and passing the strict W0 person-level flag (`dwi_qc_pass`): **133**. Stop if fewer than 100 have a primary value.
- **Runs:** AxCaliber1 (Δ 18 ms; b 2200, 4400) and AxCaliber2 (Δ 30 ms; b 4000, 8000). δ 7 ms and TE 80 ms in both.
- **Regions:** 31 DKT regions, left and right averaged after taking logs. Visual: pericalcarine, cuneus, lingual, lateral occipital. The other 27 define the trend.
- **Signal:** `S_rc` (noise floor removed) is primary. In simulation it returns 0.029 for a true 0.031; uncorrected `S` returns 0.022. `S` is reported beside it.

## Primary outcome
1. lnS at b = 4200 for each run, by straight-line interpolation of lnS between that run's two shells.
2. D = lnS(30 ms) − lnS(18 ms). Negative means signal lost.
3. Per person, across the 27 non-visual regions: D = c0 + c1·(starting signal) + c2·(myelin).
4. Excess = mean over the four visual regions of D minus the trend. Report the mean over people and its 95% t interval.

- **Starting signal:** lnS at b = 2200, 18 ms. It shares b0 images with D, but simulation shows this moves the result by 0.001 or less. The independent CHARMED b = 2400 signal (Δ 24 ms, TE 59 ms) is the check.
- **Myelin, primary: C3 group T1w/T2w map.** It is the predictor behind the C2 finding, exists for everyone, and is the harder test, because visual cortex ranks high on it.
- **Myelin, side by side: each person's own qMT index (BPF)**, 121 people passing qMT QC. It agrees only weakly with T1w/T2w (r = 0.43 across regions) and ranks visual cortex mid-range, so it removes little of a visual excess. An excess that survives BPF but not T1w/T2w does **not** count as "above myelin".

## Decision table
"Above" = 95% interval above 0 **and** mean at least 0.010. "On trend" = upper 95% limit below 0.010.

| Row | Result | Rule | Next move |
|---|---|---|---|
| 1 | Above both trends | joint, starting-signal-only and myelin-only all "above" | Advance: write the paper, start the layer study |
| 2 | Above starting signal only | starting-signal-only "above", joint "on trend" | No leading paper |
| 3 | On both trends | joint and starting-signal-only "on trend" | **Kill the cortical line** |
| 4 | Only lower visual regions depart | lingual "above", lingual minus cuneus interval above 0, cuneus not "above" (overrides row 1) | Pause; resolve location bias |
| 5 | **Inconclusive** | anything else | No claim; PI decides |

**Kill verdict:** upper 95% limit of the joint excess below **0.010**. One third of the effect expected in this window is 0.0104, so the original number stands.
**Spatial qualifier:** the interval treats the trend as known and says nothing about whether other groups of four regions deviate as much. If row 1 applies but the spatial null gives p ≥ 0.05, the report must say so in its headline and recommend *revise*, not *advance*.

## Secondary analyses (descriptive)
Each predictor alone; no trend; BPF joint and alone, with T1w/T2w in the same people; each visual region; lingual minus cuneus; touch, motor and auditory cortex (each also left out of the fit); white-matter fraction added; distance from isocentre added; seven sinus-prone regions removed; CHARMED start; uncorrected `S`; spatial null (2,000 sphere rotations).
**Subsets:** strict quality, no W0 flag (105); original noise rule (120); all four runs (129); no unstable visual region (104); motion ≤ 2 mm and same field of view (128); without the two pilot people.

## Scan order
WAND always ran 18 before 30 ms; C2 always ran long times first. A drift that created C2's excess would push WAND's the other way. An excess here therefore argues against scan order. A null would not separate "no effect" from "drift cancelling an effect".

## Not done
No exchange-model fitting, no new cohorts, no tuning after results. The analysis runs once. Headline numbers are then recomputed with separately written code. Anything added later is labelled exploratory.
