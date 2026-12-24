# Final PI briefing · The visual cortex test (W4) and the head-position test (P1)

**Date:** 2026-12-23. This replaces two independent briefings: **A** (mine) and **B** (the other agent's). I settled each difference from saved outputs, frozen plans and primary papers.
**Evidence status:** everything here is Class 2: exploratory evidence that can suggest ideas but cannot support a claim.

---

## 1. Bottom line

1. **Visual cortex (W4): pause.** In 133 new people, visual cortex lost about 1.7% of its diffusion signal between 18 and 30 ms, against 5.1% in the rest of cortex. The locked test of whether this is special to visual cortex failed.
2. **New, and missed by both briefings:** that failure depends on how noise is handled. With the plan's secondary signal, the same rules would have said "advance". The locked outcome stands, but the question is undecided, not answered "no".
3. **Head position (P1): inconclusive.** Seven people could not settle it. Published work already shows that head position changes this measurement.
4. **Recommendation:** run one cheap closing test on saved W4 data, shrink the head-position paper to a short note, name no lead paper, and keep the scanning hold.
5. **What I need:** the five decisions in Section 9. Decision 2 matters most.

---

## 2. How the tests work

**The measurement.** Diffusion MRI makes the signal sensitive to water movement. The **b-value** is the strength of that sensitivity. The **diffusion time** is how long water is allowed to move, in milliseconds (ms).

**W4** used the Welsh Advanced Neuroimaging Database (WAND) to compare two scans at the same b-value but different diffusion times. For each person, a straight-line trend across 27 non-visual regions predicted signal loss from the **starting signal** (signal at the short time) and a **myelin map** (an image ratio sensitive to the fatty coating of nerve fibres). The **visual excess** is how far four visual regions sit above that trend; 0.01 is about 1% of signal. A **shuffle test** then moved the four-region group to random places on the cortex and counted how often another group stood out as much.

**P1** rescanned seven people on the same day after repositioning, with no learning. **Mean diffusivity** is the average mobility of water. The scanner's gradients change strength away from its centre, so a shifted head can show a false change. P1 compared the measured change with that predicted error: a slope of 0 means no position effect, 1 means the full error. Our learning study (L1) suggested 0.72.

A **95% interval** is the range of values the data reasonably allow.

---

## 3. What came out

| | W4: visual cortex | P1: head position |
|---|---|---|
| **Question** | Does visual cortex lose less signal than starting signal and myelin predict? | Does mean diffusivity follow head position without learning? |
| **Main result** | Excess **+0.023** (0.020 to 0.026), 133 people | Slope **0.73** (−0.26 to 1.72), 7 people |
| **Frozen outcome** | Row 4, "only lower visual regions depart": pause, resolve location bias. Not killed | Outcome 3: inconclusive |
| **Final verdict** | Real difference; specificity undecided | Too imprecise to answer |

Both briefings reproduced every headline number and both outcomes. All locked files match their recorded fingerprints, and approvals came before results. I found no undeclared change.

### 3.1 W4

**Preregistered.** The kill rule was never close. Row 4 was: one region, the upper-bank cuneus, averaged 0.0098 instead of 0.010. Resampling people gives row 4 53% of the time and row 1 ("advance") 47%. The shuffle test failed, with 14% of random groups doing as well, so row 1 would have become "revise".

**Did the rule behave sensibly?** Only partly. Two regions spanning both banks also departed, so "only lower regions" is a misleading label. And with 133 people almost any region looks "significant", so the shuffle test was the real hurdle.

**Exploratory: the noise question.** MRI has a noise floor, a minimum signal that remains when nothing is left to measure. The plan's primary signal subtracts it; the secondary signal does not.

| | Noise removed (locked primary) | Not removed (secondary) |
|---|---|---|
| Visual excess | +0.023 | +0.018 |
| Lower minus upper bank | 0.014 | 0.004 |
| Decision row | 4 | 1 |
| Shuffle test | p = 0.14, fails | p ≈ 0.01, passes |

- With noise removed, every random group that matched visual cortex included a region near the air sinuses. There, the noise floor is about 65% of the short-time signal, against about 44% elsewhere.
- Among groups away from the sinuses, none matched visual cortex under either treatment.

This does not upgrade W4. The plan chose the corrected signal because it did better in simulation, and I looked only after seeing the result.

**The strongest case against biology.** Thickness and position in the head were not properly tested. All our datasets used stronger gradients at the short time, so they could share an error tied to gradient strength. People also varied almost three times more than simulated.

**It shows** a repeatable regional difference, **not** its cause.
**What would most change my mind:** the excess surviving adjustment for thickness and position under both noise treatments.

### 3.2 P1

**Preregistered.** At the precision achieved, the slope had to exceed about 1.0 to count as "supported", so even the expected 0.72 could not pass. The rule rightly prevented a false claim, but the precision check before it was too optimistic: it assumed a standard error of 0.04 to 0.13, and the real one was 0.29. One planned check also failed: diffusivity rose 1.7% (0.1 to 3.4) near the scanner's centre.

**Influential people.** One person carries 47% of the weight. Another causes most of the width; without them the slope is 0.50 (0.25 to 0.75).

**Exploratory.** In several people, whole sets of images shifted by about 1–3% against their reference images. A refit that cancels this gives 0.88 (0.11 to 1.65). It was chosen after the result and cannot upgrade it.

**It shows** that rescans without learning can change by 1–3%, similar in size to the published learning effect but mostly in the opposite direction. **It does not show** that the learning effect is false.
**What would most change my mind:** the learning data re-analysed with locally corrected b-values.

---

## 4. Where the two briefings disagreed

| Issue | A said | B said | Resolution and evidence |
|---|---|---|---|
| **Next step for W4** | Saved-table test of thickness and position | Eddy-current reprocessing | **A's order.** Raw scans for only three people are on disk, and the software needs Linux and a licence you must accept. Both agree no paper should go out without it |
| **Eddy currents** (stray currents from gradient switching) | A possible cause | The main barrier | **Probably neither.** In 19 people processed both ways, skipping the full correction would *hide* a visual excess, not create one. That was a different scan type, so this is indirect |
| **Cost of reprocessing** | Not costed | Low, no permissions | **B was wrong.** It needs about 11 GB of downloads, which your rulings do not allow |
| **Failed shuffle test** | Not specific | Muddied by sinus regions | **B was closer.** Neither saw that the result flips with noise handling |
| **Thin cortex** | The main rival, left out | Not mentioned | **A was right that it is untested, but overstated it.** See below |
| **W4 label** | Pause | Revise | **A.** The frozen table says pause for row 4 |
| **P1's question** | Already answered in print | Papers unavailable | **A.** [Rudrapatna et al. 2021](https://doi.org/10.1002/mrm.28464) moved volunteers 3–6 cm off centre on this scanner type. Uncorrected diffusivity was up to 30% too low in places |
| **Public repeat scans** ([MICRA](https://doi.org/10.1016/j.neuroimage.2020.117406)) | Unsuitable: already corrected | Check its metadata | **Both partly right.** Raw scans are released too, so it could work. It would only repeat a known point |
| **Recent literature** | A 2026 paper found no high visual values | All three papers found them | **A.** The 2026 paper says so directly |
| **Claim across datasets** | Limited to W4 and one earlier study | Beats both predictors in all three | **B overstated.** In the 14-person study the myelin result includes zero |

**Thin cortex, in balance.** *For:* the cortical map in the 14-person study (C1) follows thickness closely. In the seven-person study (C2), adjusting for thickness and tissue mixture cut the visual–touch difference from 0.037 to 0.008. *Against:* W4's excess grew when white-matter content was added, C2's grew in purer voxels, and [Chan et al. 2025](https://doi.org/10.1162/imag_a_00544) found no link between thickness and exchange time (a model estimate of how long water stays in one compartment).

### What both briefings got wrong

- **Specificity.** Both treated the failed shuffle test as robust. It depends on noise handling.
- **Eddy currents.** Both treated them as a likely source of the excess. The only direct evidence points the other way.
- **L1's reversal.** Both said the learning-study effect reverses below the scanner's centre. That rests on 10 of 400 regions and is clear only at 24 hours.

### What survived rechecking

An error in the gradient field common to both W4 scans cannot explain the excess: my own estimate is a change between −0.005 and +0.001. L1's match to the predicted error also holds, at 0.77 (0.64 to 0.88) with my simpler method, against the reported 0.72.

### Where I changed my mind

1. **Specificity:** from "not clearly special" to undecided.
2. **The uneven upper and lower banks:** from a location warning to mostly an effect of noise handling.
3. **Eddy currents:** from a likely cause to an unlikely one that still needs correcting.
4. **Thin cortex:** from the main rival to an untested one with mixed evidence.
5. **The closing test:** I expected it to fail. I no longer know.

---

## 5. Where I disagree with the reports

1. **W4 does not say that its outcome flips with noise handling.** This matters most.
2. **W4 says mixing is "not sufficient"** without testing thickness.
3. **W4 puts the scanner's field map first.** Its own numbers show that a shared field error barely matters.
4. **"Less than predicted" is generous.** With noise removed, the two predictors explain 16% of the regional pattern, against 63% in C2 at matching settings. Without removal it is 45%.
5. **P1 asks for more no-learning data.** The general question is already answered in print.

---

## 6. Reading the tests together

- **Shared lesson:** real scatter exceeded the noise estimates about threefold in W4 and sevenfold in P1. Future plans should use real repeat scans.
- **C1:** P1 supports its warning that single scans are unreliable.
- **C2:** its direction now appears in new people with the opposite scan order. That argues against drift as the shared cause but does not rule it out.
- **L1:** P1 changes little. Part of the learning effect also survives adjustment for position: diffusivity in motor regions still falls 1.1 points more than in control regions (0.4 to 1.8).

---

## 7. How sure I am

| Conclusion | Confidence | Why |
|---|---|---|
| Visual cortex loses less signal than average cortex in WAND | **High** | At least 132 of 133 people under either noise treatment |
| The difference is specific to visual cortex | **Low** | Locked test failed; the answer depends on noise handling |
| Missing eddy correction did not create the excess | **Low** | Indirect evidence from 19 people |
| P1 cannot confirm or exclude a position effect | **High** | Interval covers zero and the full error |
| Off-centre heads give false diffusivity changes | **High** | Published direct test |
| Position explains much of the learning effect | **Medium** | Strong pattern in L1, found after the fact |

**Still open, and the evidence cannot decide:**

- **Which noise treatment is right?** Simulation favours removal, but our preparation notes say it slightly over-corrects.
- **Would full correction raise or lower W4's excess?** Only reprocessing can tell.
- **Does thickness explain the difference?**

---

## 8. What should happen next

**Visual cortex line: PAUSE,** with one closing test.
**Head-position and learning paper: REVISE** to a short note asking how much of the learning effect survives local correction. The [learning paper](https://doi.org/10.1371/journal.pbio.3003861) cites a 2006 image-distortion method, and I found no mention of local b-values.
**Lead paper:** none. Visual cortex stays first in the queue.
**Scanning hold:** keep it. Neither result needs scanning now.

**The strongest honest claim today:** *In 133 people, visual cortex lost less diffusion signal between 18 and 30 ms than the average of other cortical regions, in the same direction as a seven-person study on another scanner. Whether this is special to visual cortex, and why, is unknown.*

**How new is it?** Only partly. [Uhl et al. 2024](https://doi.org/10.1162/imag_a_00104) reported the longest exchange times in occipital cortex. A quick search found no model-free version of our comparison.

### The single most valuable next step

**One frozen closing test on the saved W4 table.** Add each person's cortical thickness and each region's position. Run it under both noise treatments, with the shuffle test limited to regions away from the sinuses.

- **Cost:** under an hour of agent time, plus your review of a one-page plan. No images or downloads. It needs a new ruling, because W4 was capped at one analysis.
- **Main risk:** the design is shaped by results we have seen, so a pass stays exploratory. Thickness overlaps with myelin, so adjusting for it could remove real biology.
- **Stop if,** under either noise treatment, the excess falls below 0.010 or 5% or more of random groups do as well. Then kill the line.
- **If it passes:** ask you to approve full reprocessing before any drafting.

### The case for stopping now

The locked test failed, the cause cannot be found without tissue or new scanning, and slow signal loss in visual cortex is partly known. A pass would still leave a costly reprocessing step. If that is more than the paper is worth to you, kill the line today. For head position, a note on one published study has limited reach.

---

## 9. Decisions for you

1. **Accept both frozen outcomes?** *Default:* yes: W4 "pause", P1 "inconclusive". Agents then redraft one decision-record entry for your sign-off; the existing W4 draft says "revise" and omits noise and thickness. *Would change it:* an error in the frozen files.
2. **Allow the closing test?** *Default:* yes. You approve the plan, then it runs once. *Would change it:* a pass would not lead you to a paper. Then kill the line.
3. **Approve eddy-current reprocessing now?** *Default:* no, only if decision 2 passes. *Would change it:* you already have a licensed Linux setup and want the answer regardless.
4. **Narrow the head-position paper to a short note?** *Default:* yes, with one email from you asking the authors whether b-values were corrected locally, and no MICRA work. *Would change it:* they were corrected. Then drop the paper.
5. **Name no lead paper and keep the scanning hold?** *Default:* yes to both. *Would change it:* the visual result survives decisions 2 and 3.

**Copy, edit and return:**

```text
[ ] 1  Outcomes (W4 pause, P1 inconclusive):  accept + redraft entry / discuss
[ ] 2  W4 closing test on saved data:         plan it / kill the line now / leave paused
[ ] 3  Eddy-current reprocessing:             only if 2 passes / approve now / never
[ ] 4  Head-position paper:                   narrow + I will email / narrow, no email / drop
[ ] 5  No lead paper, keep scanning hold:     yes / change
```

**If you accept the defaults,** agents draft the closing-test plan and the decision-record entry, then stop.

---

## 10. Sources and receipts

Paths are relative to this folder. "Recomputed" means my own temporary code on saved tables; those scripts are not in the repository.

| Topic | Source |
|---|---|
| Earlier briefings (unchanged) | [A](2026-12-23_PI_BRIEFING_W4_P1_6f1q.md), [B](2026-12-23_PI_BRIEFING_W4_P1_k7m4.md), [campaign briefing](2026-12-23_PI_BRIEFING_FINAL.md) |
| Rulings | [`research_decision_record.md`](../research_decision_record.md), [`AGENTS.md`](../AGENTS.md) |
| W4 | [plan](../analysis/2026-12-23_W4_wand_two_time/ANALYSIS_PLAN.md), [lock](../analysis/2026-12-23_W4_wand_two_time/PLAN_LOCK.json), [approval](../analysis/2026-12-23_W4_wand_two_time/APPROVAL.txt), [report](../analysis/2026-12-23_W4_wand_two_time/REPORT.md), [output](../analysis/2026-12-23_W4_wand_two_time/verification/stageB_output.txt), [simulation](../analysis/2026-12-23_W4_wand_two_time/verification/simulation.txt), [draft entry](../analysis/2026-12-23_W4_wand_two_time/proposed_rdr_entry.diff) |
| Noise table, sinus finding | Recomputed from the private WAND multi-time table. The study's own random seed reproduces p = 0.141; the uncorrected signal gives 0.006 to 0.012 across seeds. The seven sinus regions are those named in W4's plan |
| Eddy-current comparison | Recomputed from the private WAND measurement table: 19 people, same scan with full and reduced correction. Visual minus other regions shifts by +0.013 to +0.027 at 229 mT/m and more at 281. Scaled to W4, the bias is −0.004 to −0.020. The full correction also handles outliers and motion |
| Missing raw scans, software, licence | [WAND preparation report](../analysis/2026-12-22_W0_wand_preparation/REPORT.md), [handoff](../analysis/2026-12-22_W0_wand_preparation/HANDOFF.md); file search; 11 GB estimated from one person's files |
| P1 | [plan](../analysis/2026-12-23_P1_cdmd_head_position/ANALYSIS_PLAN.md), [lock](../analysis/2026-12-23_P1_cdmd_head_position/FREEZE.json), [approval](../analysis/2026-12-23_P1_cdmd_head_position/APPROVED.txt), [gates](../analysis/2026-12-23_P1_cdmd_head_position/GATES.md), [report](../analysis/2026-12-23_P1_cdmd_head_position/REPORT.md), [results](../analysis/2026-12-23_P1_cdmd_head_position/results/stageB_primary.json), [expected effect](../analysis/2026-12-23_P1_cdmd_head_position/results/expected_effect.json) |
| C1, C2, C3, L1 | [C1](../analysis/2026-12-22_C1_cdmd_cortical_timing/REPORT.md), [C2](../analysis/2026-12-22_C2_connectome_cortical_timing/REPORT.md), [C3](../analysis/2026-12-22_C3_cortical_biology/REPORT.md), [L1](../analysis/2026-12-22_L1_motor_learning/REPORT.md) |
| Papers in the repository | [Chan 2025](../docs/papers/extracted/chan_2025_nexi_500mtm_c2.txt), [Uhl 2024](../docs/papers/extracted/uhl_2024_nexi_300mtm.txt), [Uhl 2026](../docs/papers/extracted/uhl_2026_reduced_nexi_c2.txt), [Huang 2022](../docs/papers/extracted/huang_2022_cdmd_dataset.txt) |
| Papers searched online (open full text, relevant passages) | Rudrapatna 2021, MICRA 2021, the 2026 learning paper (Griffa et al.) |

**Smaller differences, settled**

- **Regions above visual cortex.** A counted four at or above the visual *average*; B counted four above every visual region. Both are right; the definitions differ.
- **Trimmed averages** (0.0236 and 0.0233). Both are right, with different trimming.
- **Size against expectation.** B said three-quarters of 0.029; it is 80%.
- **Predictor strength.** A compared 16% with 57% at different settings; matched, C2 gives 63%.
- **P1's shifts.** B said they reverse between diffusion times; that holds in four of seven people.
- **P1's precision.** B said the report downplays its miss; the report states it openly.
- **P1's field error.** B said P1 "confirmed" the b-value drop; it was predicted from image distortion, not measured.
- **True visual areas.** B's idea is sound, but needs cortical surfaces we lack and a further licence key.
- **2020 learning paper.** B named the wrong first author; it is Jacobacci et al.

**What I could not verify**

- Approvals are the agents' own records of your replies, and file times cannot prove that each test ran only once.
- Each test used one input that was not locked. File dates put both before the plans.
- I did not check P1's image steps or tissue masks.
- I read [Mesri 2020](https://doi.org/10.1016/j.neuroimage.2019.116127) and [Bammer 2003](https://doi.org/10.1002/mrm.10545) as abstracts only and did not rely on them.
