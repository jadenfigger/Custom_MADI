# PI briefing · The visual cortex test (W4) and the head-position test (P1)

**Date:** 2026-12-23. Independent review. I recomputed both results from saved outputs with my own code and read no other briefing on these tests.
**Evidence status:** everything here is Class 2: exploratory evidence that can suggest ideas but cannot support a claim.

---

## 1. Bottom line

1. **Visual cortex (W4).** The basic observation held up in 133 new people. Between 18 and 30 ms, visual cortex lost about 1.7% of its diffusion signal, against 5.1% in the rest of cortex. But visual cortex is not clearly special: other groups of regions stand out as much, and the leading ordinary explanation, thin cortex, was never tested.
2. **Head position (P1).** The test could not decide. Published work already shows that head position changes this measurement, so I would not repeat it.
3. **My recommendation.** Pause the visual line, with one cheap closing test. Shrink the head-position paper to a short note. No paper leads today. Keep the scanning hold.
4. **What I need from you:** the five decisions in Section 8. The closing test (decision 2) matters most.

---

## 2. How the tests work

**The measurement.** Diffusion MRI makes the signal sensitive to water movement. The **b-value** is the strength of that sensitivity. The **diffusion time** is how long the water is allowed to move, in milliseconds (ms).

**W4** used the Welsh Advanced Neuroimaging Database (WAND). It compared two scans at the same b-value but different diffusion times. For each person, a straight-line trend across 27 non-visual regions predicted signal loss from two things: the **starting signal** (signal left at the short time) and a **myelin map** (an image ratio from other people, sensitive to the fatty coating of nerve fibres). The result is the **visual excess**: how far four visual regions sit above that trend. An excess of 0.01 is about 1% of signal.

A **shuffle test** (the plan's "spatial null") then moved the four-region group to random places on the cortex and counted how often another group stood out as much.

**P1** used seven people who left the scanner, were repositioned and were scanned again the same day, with no learning in between. **Mean diffusivity** is the average mobility of water. The gradients that create the b-value change strength away from the scanner's centre, so a shifted head can show a false change. P1 compared measured change with that predicted error. A slope of 0 means no position effect; 1 means the full error. Our earlier learning study (L1) suggested 0.72.

A **95% interval** is the range of values the data reasonably allow.

---

## 3. What came out

| | W4: visual cortex | P1: head position |
|---|---|---|
| **Question** | Does visual cortex lose less signal than its starting signal and myelin predict? | Does mean diffusivity follow head position when nobody learned anything? |
| **Main result (95% interval)** | Excess **+0.023** (0.020 to 0.026), 133 people | Slope **0.73** (−0.26 to 1.72), 7 people |
| **Frozen outcome** | Row 4, "only lower visual regions depart": pause and resolve location bias. Not killed | Outcome 3: inconclusive |
| **My verdict** | Same outcome. Real difference, not shown to be specific to visual cortex | Same outcome. The test was too imprecise to answer |

**Were the plans followed?** Yes, as far as the files show. Every locked file still matches its recorded hash (digital fingerprint). Both approvals were recorded after locking and before results. W4's report includes the two statements you asked for. I found no undeclared change.

### 3.1 W4 in more detail

**Preregistered results.** All headline numbers reproduce to four decimals. A kill was never close: it needed an upper limit below 0.010, and the limit was 0.026. The shuffle test failed: about 14% of random groups did at least as well (15% in my version).

**How close was a different outcome?** Very close. Row 4 applied because one region, the cuneus on the upper bank, averaged 0.0098 instead of 0.010. Resampling the people gives row 4 53% of the time and row 1 ("advance") 47%. The failed shuffle test would have turned row 1 into "revise" anyway.

**Did the rule behave sensibly?** Only partly.

- The label is misleading. Two regions spanning both banks also departed, and the cuneus was weak, not absent (0.006 to 0.013).
- With 133 people, almost any region looks "significant". In my after-the-fact check, 25 of the 27 comparison regions also have intervals excluding zero, and four sit at least as high as visual cortex.

**The strongest case against the result**

- **Thin cortex.** It mixes more white matter into each image volume, and white matter signal barely changes with time. Three of the four visual regions are the thinnest of all 31 on our reference map.
- **Errors that differ between the two scans.** The short-time scan used stronger gradients, so distortion from eddy currents (stray currents caused by gradient switching) may differ between scans. Such an error, growing by about 0.9% of signal per cm from the top to the bottom of the head, would reproduce both the excess and the weak cuneus. This is arithmetic, not evidence that the error exists.
- **Noise.** It cannot create the average excess. But people varied almost three times more than simulated, so something was not modelled.

**In its favour.** The raw difference appears in 132 of 133 people, and removing any one person leaves the excess at 0.023. Against the thin-cortex objection, [Chan et al. 2025](https://doi.org/10.1162/imag_a_00544) found no link between cortical thickness and their exchange times (model estimates of how long water stays in one compartment). They do not call that conclusive.

**It shows** a repeatable regional difference. **It does not show** a cause, or anything unique to visual cortex.
**What would most change my mind:** the excess surviving adjustment for thickness and position, and then passing the shuffle test.

### 3.2 P1 in more detail

**Preregistered results.** The slope, interval, leave-one-person-out results and outcome all reproduce. One planned check failed: near the scanner's centre, where little should change, diffusivity rose by 1.7% (0.1 to 3.4) at the second scan.

**How close was a different outcome?** Not close. With this precision, the slope had to exceed about 1.0 to count as "supported", or fall below about −0.6 to count as "excluded". The expected value, 0.72, could not have passed. "Inconclusive" was almost guaranteed.

**Did the rule behave sensibly?** The rule did, but the gate before it did not. It assumed a standard error (typical uncertainty in the slope) of 0.04 to 0.13. The real one was 0.29. This was foreseeable: our earlier study of the same rescans (C1) had already reported large errors shared across whole scans.

**Influential people.** One person carries 47% of the weight. Another causes most of the width: without them the slope is 0.50 (0.25 to 0.75), but nothing independent justifies excluding them.

**Exploratory only.** In several people, whole sets of images shifted by roughly 1–3% against their reference images, differently at the two diffusion times. A refit that cancels such shifts gives 0.88 (0.11 to 1.65). It was chosen after seeing the result and cannot upgrade the outcome.

**It shows** that same-day rescans without learning can change by 1–3%, similar in size to the published learning effect but mostly in the opposite direction. **It does not show** that position caused the learning effect, or that the effect is false.
**What would most change my mind:** the learning data re-analysed with b-values corrected for each location. If the effect stayed the same size, I would drop this paper.

---

## 4. Where I disagree with the reports

The numbers are right. I disagree about what they mean. Points 2 and 4 use my own after-the-fact checks, so they are exploratory.

**W4**

1. **The main rival was left out.** C1 named cortical thickness as the leading alternative. The earlier seven-person study (C2) named tissue mixture, including thickness. There, adjusting for thickness, white matter and fluid cut the visual–touch difference from 0.037 to 0.008. W4 never mentions thickness, although WAND has it for each person. "Mixing is not sufficient" is therefore too strong.
2. **"Less than predicted" oversells the result.** The two predictors explain only 16% of the average regional pattern in WAND, against 57% in C2's early window. Departing from a weak prediction means little. The honest wording is "less than average cortex".
3. **The top follow-up is aimed at the wrong target.** The report first wants the scanner's gradient field map. Yet its own limits section shows that a field error common to both scans barely changes the result. Eddy-current correction addresses the error that could matter.
4. **The outcome depends on noise handling, and the report does not say so.** With the uncorrected signal, the same rule gives row 1, and the gap between lower and upper regions shrinks from 0.014 to 0.004.
5. **Opposite scan order reassures less than it seems.** It argues against drift. But C1, C2 and W4 all used gradients 1.3 to 1.7 times stronger at the short time, so they could share an error tied to gradient strength.

**P1**

6. **The basic question was already answered.** [Rudrapatna et al. 2021](https://doi.org/10.1002/mrm.28464) scanned six volunteers, with no learning, at the centre and 3 to 6 cm away on this type of strong-gradient scanner. Without local correction, mean diffusivity was underestimated by up to 30% in some parts of the brain. Correcting local b-values largely removed the problem. Neither P1 nor our previous briefing cites this work.
7. **More no-learning data is the wrong next step.** The suggested public set, [MICRA](https://doi.org/10.1016/j.neuroimage.2020.117406), was processed with local b-value correction, so its finished maps should no longer contain the effect.

---

## 5. Reading the tests together

**Shared lesson.** Results varied far more than noise predicted: almost threefold in W4, nearly sevenfold in P1. Future plans should take their error from real repeat scans.

| Link | What changes |
|---|---|
| **P1 → W4** | W4 compares two separate scans, so it is exposed to the shifts P1 saw. A uniform shift cancels; an uneven one does not |
| **C1** (14 people, 19 and 49 ms) | P1 strengthens its warning that single scans are unreliable. Its visual result stays undecided |
| **C2** (seven people) | The direction now appears in new people, and drift is less likely. Specificity did not carry over: no comparison region matched visual cortex there; four did in WAND |
| **L1** (motor learning) | P1 changes little. L1's own exploratory pattern is stronger: the change follows the predicted error at 0.72 of full strength (0.61 to 0.83) and reverses below the centre |

---

## 6. How sure I am

| Conclusion | Confidence | Why |
|---|---|---|
| Visual cortex loses less signal than average cortex in WAND | **High** | 132 of 133 people; reproduced independently |
| This is specific to visual cortex | **Low** | Shuffle test failed; four other regions match it |
| Starting signal and myelin are ruled out as explanations | **Low** | Both predict poorly in WAND; thickness untested |
| P1 cannot confirm or exclude a position effect | **High** | Interval covers zero and the full error |
| Off-centre heads give false diffusivity changes on this scanner type | **High** | Published direct test, known physics |
| Position explains much of the published learning effect | **Medium** | Strong pattern in L1, but found after the fact |

**Still open:** whether thickness explains the visual difference, and whether the learning effect survives local correction.

---

## 7. What should happen next

**Visual cortex line: PAUSE.** This is also the frozen rule's instruction.

**Head-position and learning paper: REVISE.** The general point is already published. Keep a short note on one question: how much of this learning effect remains after local correction? The [learning paper](https://doi.org/10.1371/journal.pbio.3003861) says it corrected gradient nonlinearity but cites a 2006 structural-imaging paper on image distortion. I found no mention of local b-values. One email could settle this.

**Which paper leads?** Neither. Visual cortex stays first in the queue only because one cheap, decisive check remains.

**The strongest honest claim today:** *In 133 people, visual cortex lost less diffusion signal between 18 and 30 ms than the average of other cortical regions, in the same direction as a seven-person study on another scanner. Other regions stand out as much, and the cause is unknown.*

**How new is it?** [Uhl et al. 2024](https://doi.org/10.1162/imag_a_00104) reported the longest exchange times in occipital cortex. Chan et al. 2025 listed visual cortex among several long regions. A 2026 paper from Uhl's group, on the newer scanner, did not find high values there. Our previous briefing overstated Chan and missed the 2026 paper. A quick search found no model-free version of our comparison, but it was not a systematic review.

### The single most valuable next step

**One frozen closing test on the saved WAND table.** Keep the same people, outcome and shuffle test. Add each person's cortical thickness and each region's position (height and front-to-back).

- **Cost:** under an hour of agent time, plus your review of a one-page plan. No images, downloads or scanning. It needs a new ruling, because W4's cap is used.
- **Main risk:** we have already seen these results, so even a pass stays exploratory. Thickness is measured coarsely and overlaps with myelin, so adjusting for it could remove real biology.
- **Stop if** the excess falls below 0.010, or 5% or more of random groups still do as well. Then kill the line.
- **If it passes:** reprocess the scans with eddy-current correction before drafting, under separate approval.

### The case for stopping now

The case is good. Our largest sample failed the specificity test, and the closing test will probably fail too. Even a pass would not reveal the cause, which needs tissue or new scanning. I recommend the test only because it is nearly free and settles whether to continue. If a pass would not lead you to write the paper, kill the line today.

For head position, a note on one published result has limited reach and depends on its authors' cooperation.

**Hold on new scanning: keep it.** Neither result needs scanning now.

---

## 8. Decisions for you

1. **Accept both frozen outcomes?** *Default:* yes: W4 "pause", P1 "inconclusive". Before applying the draft decision-record entry in the W4 folder, change "revise" to "pause" and add that thickness is untested. *Would change it:* an error in the frozen files that I missed.
2. **Allow the closing test?** *Default:* yes. You see the plan first, then it runs once. *Would change it:* a pass would not lead you to a paper. Then kill the line now.
3. **Narrow the head-position paper to a short note?** *Default:* yes. Drop MICRA, and send one email from you asking whether b-values were corrected locally. *Would change it:* they were, so drop the paper. If nobody replies, consider correcting the learning scans we already hold, under a new ruling.
4. **Name a lead paper?** *Default:* no, and no drafting. *Would change it:* the closing test passes and the result survives eddy-current correction.
5. **Keep the scanning hold?** *Default:* yes. *Would change it:* the authors made no local correction and cannot re-analyse. Then discuss a test-object scan.

**Copy, edit and return:**

```text
[ ] 1  Outcomes (W4 pause, P1 inconclusive):  accept / discuss
[ ] 2  WAND closing test:                     plan it / kill the line now / leave paused
[ ] 3  Head-position paper:                   narrow + I will email / narrow, no email / drop
[ ] 4  Lead paper:                            none for now / visual / head position
[ ] 5  Scanning hold:                         keep / lift for test object only
```

**If you accept the defaults,** agents draft the one-page closing-test plan and stop. Anything further needs your separate approval.

---

## 9. Sources and receipts

Paths are relative to this folder. "Recomputed" means my own code on saved tables. Those scripts were temporary and are not in the repository.

| Section | Source |
|---|---|
| Rulings and scope | [`research_decision_record.md`](../research_decision_record.md) (2026-12-22 entry and 2026-12-23 rulings); [`AGENTS.md`](../AGENTS.md); [previous briefing](2026-12-23_PI_BRIEFING_FINAL.md) |
| W4 plan, lock, approval, report, draft entry | [`ANALYSIS_PLAN.md`](../analysis/2026-12-23_W4_wand_two_time/ANALYSIS_PLAN.md), [`PLAN_LOCK.json`](../analysis/2026-12-23_W4_wand_two_time/PLAN_LOCK.json), [`APPROVAL.txt`](../analysis/2026-12-23_W4_wand_two_time/APPROVAL.txt), [`REPORT.md`](../analysis/2026-12-23_W4_wand_two_time/REPORT.md), [`proposed_rdr_entry.diff`](../analysis/2026-12-23_W4_wand_two_time/proposed_rdr_entry.diff) |
| W4 numbers | Recomputed from the private WAND multi-time table and checked against [`stageB_output.txt`](../analysis/2026-12-23_W4_wand_two_time/verification/stageB_output.txt). Noise comparison: person SD 0.0192 observed, 0.0069 in [`simulation.txt`](../analysis/2026-12-23_W4_wand_two_time/verification/simulation.txt). Common field error: [`exploratory.txt`](../analysis/2026-12-23_W4_wand_two_time/verification/exploratory.txt), [`limits.txt`](../analysis/2026-12-23_W4_wand_two_time/verification/limits.txt) |
| My W4 diagnostics (exploratory) | 25 of 27 regions, four regions as high, 16% and 57% explained, outcome with uncorrected signal: residuals of the frozen fit; C2 figure from [`parcel_signal_long.csv`](../analysis/2026-12-22_C2_connectome_cortical_timing/outputs/parcel_signal_long.csv), 12 to 27 ms, b = 2500. Thickness ranks and the 0.9% per cm arithmetic: [`parcels_DKT.csv`](../analysis/2026-12-22_C3_cortical_biology/derived/parcels_DKT.csv) |
| Gradient ratios 1.57, 1.68, 1.33 | Calculated from b-value, pulse duration and diffusion time; W4's recorded values, 283 and 203 mT/m, give 1.39 |
| P1 plan, lock, approval, gates, report | [`ANALYSIS_PLAN.md`](../analysis/2026-12-23_P1_cdmd_head_position/ANALYSIS_PLAN.md), [`FREEZE.json`](../analysis/2026-12-23_P1_cdmd_head_position/FREEZE.json), [`APPROVED.txt`](../analysis/2026-12-23_P1_cdmd_head_position/APPROVED.txt), [`GATES.md`](../analysis/2026-12-23_P1_cdmd_head_position/GATES.md), [`REPORT.md`](../analysis/2026-12-23_P1_cdmd_head_position/REPORT.md) |
| P1 numbers | Recomputed from saved block tables and checked against [`stageB_primary.json`](../analysis/2026-12-23_P1_cdmd_head_position/results/stageB_primary.json); refit in [`exploratory_nob0.json`](../analysis/2026-12-23_P1_cdmd_head_position/results/exploratory_nob0.json); L1 field match in [`expected_effect.json`](../analysis/2026-12-23_P1_cdmd_head_position/results/expected_effect.json) |
| C1, C2, L1 | [C1 report](../analysis/2026-12-22_C1_cdmd_cortical_timing/REPORT.md), [C2 report](../analysis/2026-12-22_C2_connectome_cortical_timing/REPORT.md), [L1 report](../analysis/2026-12-22_L1_motor_learning/REPORT.md) |
| Papers read in the repository copies | [Chan 2025](../docs/papers/extracted/chan_2025_nexi_500mtm_c2.txt), [Uhl 2024](../docs/papers/extracted/uhl_2024_nexi_300mtm.txt), [Uhl 2026](../docs/papers/extracted/uhl_2026_reduced_nexi_c2.txt) |
| Papers searched online (open full text, relevant passages) | Rudrapatna 2021 and its [2018 conference abstract](https://cds.ismrm.org/protected/18MProceedings/PDFfiles/1206.html); MICRA 2021; the 2026 learning paper |

**What I could not verify**

- **Approvals.** They are the agents' own records of your replies. I did not see the original messages.
- **Single runs.** File times fit one frozen run of each test, but cannot prove it.
- **Two inputs were not locked.** W4's lock omits its myelin and region-position table, and P1's omits C1's saved anatomy. File dates put both before the plans.
- **P1's image steps.** I started from saved block averages, not images, so alignment and tissue masks are unchecked.
- **Two papers were read as abstracts only.** [Mesri et al. 2020](https://doi.org/10.1016/j.neuroimage.2019.116127) and [Bammer et al. 2003](https://doi.org/10.1002/mrm.10545) both report that gradient nonlinearity distorts diffusion measures. I could not open the full texts and relied on neither above.
