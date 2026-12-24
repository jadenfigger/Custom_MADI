# W4: does visual cortex lose less signal over time than predicted?

WAND, 133 people, 18 to 30 ms at b ≈ 4200. 2026-12-23. **Class 2, exploratory.** The frozen analysis ran once, after the PI's `approved, run` ([`APPROVAL.txt`](APPROVAL.txt), [`PLAN_LOCK.json`](PLAN_LOCK.json)). Plan: [`ANALYSIS_PLAN.md`](ANALYSIS_PLAN.md).

## Answer

**Yes on average, but the result is not specific enough to visual cortex to advance.** Visual cortex lost less signal than its starting signal and T1w/T2w myelin together predict: **+0.023, 95% interval 0.020 to 0.026**, in 116 of 133 people. That is about 2.3% of signal and about 80% of what C2 led us to expect.

Two results count against it with equal weight:

- **It is uneven.** Cuneus, on the upper bank, shows less than half the excess of the other three regions.
- **It is not unusual.** About 14% of similarly compact groups of four regions, placed at random on the cortex, sit at least as far above their own trend (p = 0.14).

| Decision item | Outcome |
|---|---|
| Decision table | **Row 4: only lower visual regions depart** (borderline, see below) |
| Kill verdict | **Not killed.** The upper limit, 0.026, is above 0.010 |
| Recommendation | **Revise.** Pause the paper; resolve location first |

## Results

| Excess of visual cortex | Mean | 95% interval | People above 0 |
|---|---:|---|---:|
| **Above both trends (primary)** | **+0.023** | 0.020 to 0.026 | 116 / 133 |
| Above starting signal only | +0.033 | 0.029 to 0.036 | 127 / 133 |
| Above T1w/T2w myelin only | +0.027 | 0.024 to 0.030 | 126 / 133 |
| Above starting signal and personal myelin (BPF) | +0.031 | 0.027 to 0.034 | 114 / 121 |

The BPF row is not stronger evidence: BPF is a weak control and overstates the excess in simulation (Stage A, below).

| Region (above both trends) | WAND | 95% interval | Expected from C2 |
|---|---:|---|---:|
| Lateral occipital | +0.030 | 0.026 to 0.033 | 0.03 |
| Pericalcarine | +0.029 | 0.024 to 0.034 | 0.04 |
| Lingual (lower) | +0.024 | 0.020 to 0.028 | 0.03 |
| **Cuneus (upper)** | **+0.010** | 0.006 to 0.013 | 0.03 |
| Lingual minus cuneus | +0.014 | 0.009 to 0.018 | about 0 |
| Touch / motor / auditory | −0.008 / −0.003 / −0.011 | all below 0 | n/a |

**How firm is row 4?** Not very. The rule asks whether cuneus reaches 0.010; it is 0.0098. Resampling the people gives row 4 53% of the time and row 1 47% (exploratory). The row's name also overstates the case: cuneus is above zero, only weakly. **The recommendation does not depend on this.** Under row 1 the failed spatial null would also have meant *revise*.

**Checks.** Every planned variant gives an excess between +0.018 and +0.032:

| Variant | Mean |
|---|---:|
| Independent CHARMED starting signal | +0.023 |
| Uncorrected signal `S` | +0.018 |
| White-matter fraction added | +0.032 |
| **Distance from scanner centre added** | **+0.019** |
| Seven sinus-prone regions removed | +0.022 |
| Strict quality subset (105 people) | +0.022 |
| Other subsets (104 to 131 people) | +0.023 to +0.024 |

## Which explanations survive?

| Explanation | Status |
|---|---|
| **Mixing** of the same two tissues | **Not sufficient.** The excess remains above starting signal, and grows when white-matter fraction is added |
| **T1w/T2w myelin** | **Not sufficient**, using a group map from other people |
| **Noise** | **Rejected as the cause.** Simulated noise pushes the result slightly down |
| **Scan order** | **Unlikely as the shared cause.** WAND ran short times first and C2 long times first, yet both show an excess |
| **Location** | **Survives; now the main rival.** Other region groups deviate as much, upper and lower visual cortex differ, and distance from the scanner centre removes about a fifth of the excess |

The groups that rank above visual cortex are mostly near the air sinuses: lower temporal and orbitofrontal (exploratory). They may reflect image distortion rather than biology, but that would need its own test.

## Limits

**What a kill would have meant.** The line was not killed, but the reach of the rule matters. **A kill only rules out an excess of roughly half the C2 effect or more.** The method reads about 0.002 to 0.003 low, so an observed 0.010 means a true excess near 0.013: 41% of the C2 effect (35 to 45% if noise is misjudged by 10%), or about half of the lower end of C2's interval. A smaller true excess could be killed by this rule.

**Gradient field error.** The strong gradients weaken or strengthen away from the scanner's centre, so the true b-value differs from the nominal one by location. WAND's images are not corrected for this, and no coil file is public.

- **The same error in both runs cannot explain the excess.** The person lies in the same place for both, so most of it cancels. On C2's curves, a b-value error of up to 15% in visual cortex alone never adds more than 0.001, and mostly lowers the excess (exploratory).
- **An error that differs between runs could.** If b in run 2 were just 1% too low in visual cortex and nowhere else, it would add about 0.014, over half the result. A 1% error across the whole brain would change it by only 0.001. The two shells used about 283 and 203 mT/m, so an error that depends on both gradient strength and location is possible. Uncorrected eddy currents could act the same way. We have no evidence for or against this.
- **Position does matter here.** Adding distance from the centre lowers the excess to +0.019 and does not close the lingual–cuneus gap (+0.016, exploratory). Distance is a crude stand-in for the real field map.

**Other limits**

- The interval covers differences between people, not the choice of regions. The spatial null covers that, and it failed.
- The visual group and trend method were chosen after seeing C2.
- Regions follow folds, not true visual areas. Pericalcarine and lateral occipital each span upper and lower visual field.
- This is not an exchange rate, and it does not identify a cause.

## Recommendation: revise

The visual excess appears in new people, on a different scanner, with the opposite scan order. That is worth keeping. Do not write the leading paper or start the layer study until location is resolved:

1. **Obtain the Cardiff scanner's gradient coil field map** and correct b-values by location. This is the most direct test of the main rival.
2. **Redo the diffusion correction with eddy-current handling** for these two runs.
3. **Repeat the upper–lower comparison** in true visual areas instead of folds.

None of these is authorized or started.

## Verification
- Separate code sharing nothing with the analysis reproduces all eight headline values to four decimals, with bootstrap intervals within 0.0003 ([`verify_real.txt`](verification/verify_real.txt)).
- A differently built spatial check (each region with its three nearest neighbours) agrees: 6 of 30 groups sit at least as high.
- Full output: [`stageB_output.txt`](verification/stageB_output.txt). After-the-fact checks: [`exploratory.txt`](verification/exploratory.txt), [`limits.txt`](verification/limits.txt).
- No deviation from the plan.

---

# Stage A record (written before results were opened)

At the time of writing, no regional multi-time result had been opened.

| Gate | Verdict |
|---|---|
| 1. Metadata | **PASS.** δ and every recorded sequence setting match between the two runs |
| 2. Noise simulation | **PASS.** Noise cannot create the effect, and a C2-sized effect would be seen |
| People | **PASS.** 133 (at least 100 needed) |

## Gate 1: metadata

Counts are people whose first and second AxCaliber runs match, out of the 133 in the primary analysis. All 168 people with two complete runs give the same answer.

| Item | Run 1 | Run 2 | Match |
|---|---|---|---|
| **Δ** | **18 ms** | **30 ms** | differs by design |
| **δ** | 7 ms | 7 ms | protocol and paper (no sidecar field) |
| b-values (30 directions each) | 2200, 4400 | 4000, 8000 | differ by design |
| b0 images | 6 | 6 | 133 / 133 |
| TE, TR | 80 ms, 3.9 s | same | 133 / 133 |
| Partial Fourier, acceleration | 6/8, 2 | same | 133 / 133 |
| Effective echo spacing, bandwidth | 0.265 ms, 2275 Hz/px | same | 133 / 133 |
| Sequence, scheme, software | MGH diffusion EPI, monopolar, VD11 | same | 133 / 133 |
| Shim, transmit reference, coil | per person | same | 133 / 133 |
| Direction table | same table | same | all but one person within 3°; `sub-74193` 7.7° (head box re-drawn) |
| Order | first | second, about 5.3 min later | 133 / 133 |

**Δ is 18 ms.** The scanner's exported protocol ("Big Delta 18 ms"), the published paper and the sidecar field agree. "delta17p3" appears only in the typed series name. The gradient check leans slightly the other way (289 mT/m at 17.3 ms, 283 at 18, against 287–290 in the other runs), but nominal b-values and ignored ramp times make it too coarse to decide. If 17.3 were true, the expected effect would be about 7% larger and no conclusion would change.

**δ is 7 ms in both runs.** The scanner protocol lists "Small delta 7 ms" separately for each run; the two protocol pages differ only in name and Δ. The paper gives one δ, 7 ms, for all four runs. The paper's correction notice and Table S3 could not be opened.

**Scan order.** All 133 people were scanned at 18, 30, then 42 ms, and 131 went on to 55 ms (the other two have no complete 55 ms run). C2 ran the reverse order. If drift had created C2's visual excess, it should push WAND's *down*. An excess in WAND therefore argues against scan order. A null would be ambiguous.

### What the "cannot isolate Δ" note means
W0's note gives three reasons:

- **"b-value differs with Δ": true.** It rules out comparing the scans shell by shell, because no b-value was acquired at two times.
- **"TE differs from CHARMED": true.** It rules out using CHARMED (59 ms) as one of the two times. It does not affect this test: both AxCaliber runs use 80 ms.
- **"Reduced correction only": true, and it still applies.** These scans had no eddy-current or outlier correction. The shell near b = 4200 used about 283 mT/m in run 1 and 203 mT/m in run 2, so leftover distortion may differ between them. This is a caveat, not a mix-up of b and Δ.

Runs 1 and 2 overlap in b-value (2200–4400 and 4000–8000). Reading both at b = 4200 removes the b-value problem: the gap to the nearest real shell is only 200 in each. **The note is too broad for this comparison, so there is no reason to stop.**

## Gate 2: noise simulation

Expected effect, from C2's curves interpolated to 18→30 ms and b = 4200 (seven people, 95% interval):

| Measure | True | Seen in WAND, `S_rc` | Seen, `S` | Seen if visual cortex is truly on trend, `S_rc` |
|---|---:|---:|---:|---:|
| **Joint excess (primary)** | **+0.031** [0.026, 0.036] | **+0.029** | +0.022 | **−0.002** |
| Starting signal only | +0.053 | +0.048 | +0.040 | n/a |
| Myelin only | +0.030 | +0.028 | +0.022 | −0.003 |
| Visual minus rest | +0.050 | +0.046 | +0.039 | −0.005 (no change anywhere) |

- **False effect.** −0.003 to +0.001 for `S_rc` in every stress test: noise misjudged by 10%, uneven tissue, a 5% b-value error in visual cortex, extra signal dropout. The bias is mostly the straight-line interpolation, not noise, and works against a positive result.
- **Shrinkage.** About 9% for `S_rc` and 30% for `S`. **`S_rc` is primary.** A 10% error in the noise level moves its answer by about 0.003.
- **Shared b0.** Replacing the b = 2200 start with the independent CHARMED one changes the simulated result by 0.001 or less, so b = 2200 stays primary.
- **Earlier rough estimate** (visual minus rest 0.045 true, 0.039 seen, −0.002 false): recomputed as 0.050, 0.039 and 0.000 for `S`. Same picture.
- **Power.** Above 99% for the expected effect with 133 people, even if people vary four times more than simulated. Smallest detectable excess: 0.002 to 0.007.
- **Independent check.** Separate code that draws every noisy image gives +0.029 and −0.001 for `S_rc`, and +0.022 and −0.004 for `S`.

**Kill threshold.** One third of the effect was 0.009 in C2's 12→27 ms window and is **0.0104** here. **Recommendation: keep 0.010.**

## What could still mislead us
1. **Personal myelin (BPF) is a weak control.** It agrees with the T1w/T2w map at only r = 0.43 and barely marks visual cortex as special. In simulation it shows an excess of 0.017 when there is none beyond T1w/T2w myelin. T1w/T2w is therefore primary.
2. **C2 may not transfer.** WAND's starting-signal map correlates with C2's at only 0.36 and varies half as much between regions.
3. **People are many, regions are few.** With 133 people almost any small regional quirk gives a tight interval. The spatial null matters as much as the interval, and the plan ties the recommendation to it.
4. **Not simulated:** leftover eddy-current distortion and slow drift.

## Corrections to the brief
- 133 is right for this test, which needs runs 1 and 2 only. Of the 163 people passing all four runs, **129** pass the strict flag.
- The strict quality subset (no quality flag) has 105 people.

## Exposure
While checking the November pilot, I displayed whole-tissue signals and one timing exponent for one person (`sub-00395`). They were not regional. The plan records this and tests the result without both pilot people.

## Verification files
[`g1_tables.txt`](verification/g1_tables.txt), [`cohort.txt`](verification/cohort.txt), [`simulation.txt`](verification/simulation.txt), [`verify_c2.txt`](verification/verify_c2.txt), [`verify_null.txt`](verification/verify_null.txt), [`synthetic_tests.txt`](verification/synthetic_tests.txt). Stage B code was tested only on synthetic data.
