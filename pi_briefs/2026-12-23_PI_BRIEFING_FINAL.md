# Final PI briefing · Brain microarchitecture campaign

**Date:** 2026-12-23. This is the single decision document. It reconciles three briefings of the same date, called Briefing 1, 2 and 3 below. Briefing 3 is mine. I wrote and froze it before opening the other two.
**Evidence status:** everything from this campaign is Class 2 (exploratory). Nothing here promotes a claim or changes the decision record.

---

## 1. Bottom line

1. **Strongest opportunity.** As water is given longer to move, visual cortex loses far less diffusion signal than touch and motor cortex: about 3% against 9%. All three briefings put this first.
2. **What makes it interesting.** Visual cortex loses less than its *starting signal* would predict, in both human datasets. In the better dataset it also loses less than its *myelin* would predict. The second dataset cannot decide that point.
3. **What it is not.** It is not a measured exchange rate, not a myelin finding, and not ready to publish.
4. **Do next.** Run one frozen test in more than 100 new people whose scans we already hold. None of the other reviews noticed that these scans can answer the question.
5. **Keep separate.** Head position may explain much of a published learning effect. Check it in people who learned nothing, using scans already on disk.
6. **Hold.** No new scanning until the first test reports. Stop using the single-time diffusion measure to predict brain function.

---

## 2. The measurement in one page

A diffusion scan makes the signal sensitive to water motion. The strength of that sensitivity is the **b-value**. The **diffusion time** is how long we let water move, in milliseconds (ms). We compare signals at two diffusion times with the b-value held fixed.

Two processes compete:

- **Exchange.** Water passing between compartments, such as from inside a fibre to outside it, makes signal *fall* as time lengthens.
- **Restriction.** Water trapped by walls, such as inside a cell body, makes signal *rise*.

A small loss can therefore mean little exchange, or two effects cancelling. It can also mean **mixing**: the voxel (one small image volume) contains tissue whose signal hardly changes, such as white matter.

Three kinds of evidence recur below:

- **Starting signal:** how much signal remains at the shortest time. If regions differed only in the proportions of the same two tissues, the starting signal would predict the loss.
- **Myelin map:** an average image ratio from other people that is sensitive to myelin, the fatty wrapping of nerve fibres. It is not a direct measure of myelin.
- **The rest-of-cortex trend:** the line relating loss to either predictor, fitted with visual regions left out. We then ask how far visual cortex sits from it.

---

## 3. What the campaign actually found

### 3.1 The visual observation

**Dataset A** is the Connectome 2.0 study: seven people, two visits, 12 to 45 ms. **Dataset B** is an older Connectome study: 14 people, 19 and 49 ms, with seven rescanned the same day.

At b = 2500 s/mm² in dataset A:

| Region | Lost from 12 to 27 ms | Lost from 27 to 45 ms |
|---|---:|---:|
| Primary visual | 2.3% | 0.7% |
| Touch | 7.1% | 2.0% |
| Motor | 7.4% | 1.7% |

At b = 5000, a group of four visual regions lost less than the rest of cortex in 7 of 7 people in A and 14 of 14 in B. For that comparison, touch and motor cortex were set aside.

**Three weaknesses travel with it:**

- Dataset A's preregistered test **failed**. Its later-time map repeated between visits at 0.58 and 0.61, below the required 0.70. The early-time map repeated at 0.97–0.98, but it was chosen afterwards.
- Dataset A always scanned long times first, so scan order and diffusion time cannot be separated.
- The four-region visual group was also chosen after the maps were seen.

### 3.2 Can something simpler explain it?

I measured how far the four visual regions sit above the rest-of-cortex trend. The values are differences in log signal; 0.03 is roughly 3% of signal. Brackets are 95% intervals across people.

| Predictor used for the trend | A, 12→27 ms, b = 2500 | A, 27→45 ms, b = 5000 | B, 19→49 ms, b = 2500 | B, 19→49 ms, b = 5000 |
|---|---|---|---|---|
| Starting signal | +0.039 [0.031, 0.047] | +0.037 [0.029, 0.044] | +0.026 [0.019, 0.033] | +0.070 [0.054, 0.086] |
| Myelin map | +0.025 [0.017, 0.032] | +0.030 [0.018, 0.041] | +0.003 [−0.011, 0.018] | +0.025 [−0.002, 0.052] |

Reading the table:

- **Starting signal is not enough.** Visual cortex sits above that trend in every person in both first-scan datasets, and in 6 of 7 rescans. A second diffusion time therefore seems to carry information that one time does not.
- **The myelin map is not enough in A.** In B the intervals include both zero and values like those in A. **B is undecided, not contradictory.** The rescans in B sit at zero or slightly below.
- **White-matter mixing** accounts for about 15–36% of the gap in simple arithmetic, and choosing purer voxels makes the gap larger. It contributes, but does not look sufficient.

These are after-the-fact checks on people we had already studied. They sharpen the question. They do not confirm the answer.

### 3.3 The other studies

- **Brain function.** In the Welsh Advanced Neuroimaging Database (WAND), the diffusion measure compared two b-values at *one* diffusion time, close to the noise floor. It did not predict visual rhythm frequency (97 people, correlation 0.02). Its link to blood flow across regions reversed sign once noise was removed (112 people). The oxygen study (25 people) could not have detected a realistic effect.
- **Learning.** In a 2026 learning study, the brain measure did not improve prediction of next-day performance (27 people). Heads sat about 5.8 mm higher at the scan 30 minutes after learning. People whose heads moved further showed a larger apparent fall in water mobility (rank correlation −0.78). White matter and fluid behaved the same way. Gradients weaken away from the scanner's centre, so this can happen in unchanged tissue.

---

## 4. The three briefings compared

### 4.1 Where they agree

- The visual response leads. The learning question is separate and second.
- The failed preregistered test must be reported openly.
- Touch-versus-motor similarity is not a headline.
- The WAND single-time measure should be retired as a predictor.
- No biological claim is ready to print, and a map that looks like myelin is not proof of myelin.
- A layered-tissue study at 9.4 tesla (T) is the natural mechanistic experiment.

**This agreement is weak evidence.** All three rest on the same study outputs. It shows that the reading is reasonable, not that the biology is true.

### 4.2 The sharpest disagreements, and how I resolve them

| Question | Briefing 1 | Briefing 2 | Briefing 3 | Resolution |
|---|---|---|---|---|
| What is the paper about? | *How much* against *how quickly* signal is lost | Whether the starting signal predicts the loss | Whether visual cortex departs from the myelin trend | **Combine 2 and 3.** Both make testable predictions now. Three diffusion times cannot separate amount from speed. |
| What comes next? | Tests in new people; a mouse study first for the scanner | A limited check on the same people | A frozen WAND test | **WAND.** It offers new people without new scanning. Rechecking the same people cannot confirm anything. |
| Which tissue at 9.4 T? | Mouse cerebellar layers, then hippocampus | Mouse layers where fibre content and packing disagree | Post-mortem human visual cortex | **Briefing 2's selection rule, applied to human tissue first.** Mouse hippocampus is the fallback. |
| What to do at 3 T? | Check timing limits, otherwise a position study | Same, with a test object first | Nothing yet | **Nothing yet.** If the position effect is confirmed, adopt the test-object design from 1 and 2. |
| Does the learning check need new material? | Yes: correction history and no-training scans | Yes: a controlled local study | No: dataset B's same-day rescans | **Use the rescans first.** |

### 4.3 Errors and overstatements in each

**Briefing 1**

- It opens by saying visual and motor cortex look similar in *when* they lose signal. That holds at b = 2500, where 78%, 78% and 81% of the loss comes early. At b = 5000 the shares are 86%, 70% and 68%. When the reference images are pooled differently, the visual share at b = 2500 falls to 54%. The claim should not lead a paper.
- It makes mouse cerebellar layers the first comparison. Those layers differ in fibre content *and* cell packing together. The campaign's own design modelling says that pair cannot separate the two. [Aggarwal et al. 2020](https://doi.org/10.1002/mrm.28189) has also already measured diffusion-time effects there.

**Briefing 2**

- Its key argument is that visual cortex starts *between* touch and motor cortex yet loses least. The average supports this (17.0 against 16.4 and 18.4), but only 5 of 7 people show that order. Visual and touch cortex start almost level in most people. **The argument survives in a stronger form:** nearly equal starting signals, a threefold difference in loss, and the wider check in Section 3.2.
- It lists the three regions' shared richness in myelin as a reason to doubt the myelin account. In dataset A, touch and motor cortex lie *on* the myelin trend. Only visual cortex departs.

**Briefings 1 and 2 together**

- Neither saw that WAND contains scans at several diffusion times that can address the main question.

**Briefing 3 (mine)**

- **I overstated the failure to replicate.** I wrote that the departure from myelin was absent in dataset B. With intervals attached, B is inconclusive. I had not calculated them, and I should have.
- **I overstated a warning sign.** The lower visual region loses less than the upper one in 7 of 7 people in the early window of A. I said their tissue should be alike. The labels cover several visual areas, not only the two banks of primary visual cortex, so they may truly differ. It remains worth checking, but it should not stop the project on its own.
- I missed the starting-signal argument, which is Briefing 2's best contribution.
- I quoted 163 available people for WAND. Only 133 pass the strictest quality flag stored with those scans.
- I called human layers the *only* experiment able to separate the two causes. Part of the mouse hippocampus could also do it.

I found no conflict among the three in the main numbers. The early-map repeatability of 0.97 or 0.98 reflects two ways of averaging voxels.

### 4.4 What changed in my judgment

| Changed | Did not change |
|---|---|
| The paper now tests *two* simple predictors, starting signal and myelin | Visual cortex leads |
| Dataset B moves from "hints no" to "undecided" | WAND is the right next test |
| The upper/lower check becomes a warning, not a stop rule | Learning stays a separate paper |
| A test-object scan becomes the agreed follow-up for head position | The single-time measure is closed |
| Mouse hippocampus becomes a real fallback | No scanning yet |

---

## 5. Final research portfolio

### 5.1 Leading direction and paper

**Working title:** *Human visual cortex loses less diffusion signal over time than its starting signal or myelin predicts.* This title states the claim to be tested, not one we can make today.

**Central argument.** Two simple accounts could explain regional differences. Regions might hold different proportions of the same tissues, or myelin might set the pace. Each predicts how much signal visual cortex should lose. If visual cortex loses less than both predict, in new people, something else about its architecture must matter.

**Closest competitors.** [Chan et al. 2025](https://doi.org/10.1162/imag_a_00544) and [Uhl et al. 2024](https://doi.org/10.1162/imag_a_00104) already report the longest fitted exchange times in occipital cortex. "Visual cortex is slow" is not new. Failing two explicit predictions, without a fitted exchange model, would be.

**Claim supportable today:** in two public datasets, visual cortex shows a smaller diffusion-time response than most of cortex, and starting signal alone does not account for it.

**Figures:**

1. Signal against diffusion time for visual, auditory, touch and motor cortex, with every person shown.
2. Observed loss against loss predicted from starting signal, then from myelin, with visual regions left out of the fit.
3. The same test in WAND, as a frozen prediction.
4. Rival explanations side by side: white-matter mixing, noise, scan order and location.
5. If obtained, the layer experiment.

### 5.2 Immediate test 1: WAND at two diffusion times

**Why it works.** One WAND scan type sampled several diffusion times with the same echo time of 80 ms. Its 18 ms scan reached b = 4400 and its 30 ms scan b = 4000. Both can be read near b = 4200 with little interpolation. The preparation notes said these scans could not isolate diffusion time, and no later review questioned it.

**Will noise ruin it?** Probably not. I combined WAND's recorded noise levels with typical signals from dataset A. A true difference of 0.045 between visual cortex and the rest would appear as about 0.039. Noise alone would create about −0.002. This is a rough estimate, and the full simulation remains a gate.

**Frozen design, for your review before any regional result is opened:**

- *Primary outcome:* how far each person's visual regions sit above the trend predicted by starting signal and myelin together.
- *Starting signal:* taken from the separate b = 2200 scan, so the same noise does not enter both sides.
- *Myelin:* the group map and each person's own scan, reported side by side. The personal measure is only relative.
- *Secondary:* upper against lower visual cortex, touch and motor cortex, and white-matter content.

| Result | Interpretation | Next move |
|---|---|---|
| Visual cortex clearly above both predictions | Simple mixing and myelin are both insufficient | Write the paper; start the layer study |
| Above the starting-signal trend, on the myelin trend | Myelin or something that travels with it suffices | No leading paper; short report at most |
| On both trends | Dataset A's result was specific to that scan | **Kill the cortical line** |
| Only lower visual regions depart | Regional biology or a location bias | Pause; resolve before writing |

**Proposed kill rule:** stop if the upper 95% limit of the visual excess is below 0.01, about a third of the size seen in dataset A.

**Gates:** confirm scan order from the records; pass the noise simulation; retain at least 100 people. If WAND ran short times first, it would also test the scan-order explanation directly.

### 5.3 Immediate test 2: head position without learning

**The test.** Seven people in dataset B left the scanner, rested, were repositioned and scanned again. Nobody learned anything. Does apparent water mobility in upper cortex fall by about 3% for every 10 mm of upward shift, as in the learning study?

**Why it matters.** [Griffa et al. 2026](https://doi.org/10.1371/journal.pbio.3003861) reports the learning effect. An [earlier study with a non-learning group](https://doi.org/10.1073/pnas.2009576117) saw a similar pattern on an ordinary scanner, so some of it may be real. The estimate left after our simplest correction is −1.1% [−2.3, +0.1], against −2.9% before it.

- **Gate:** heads must have moved enough between scans to measure a slope.
- **If seven people cannot decide it:** use the [public repeat-scan set](https://pmc.ncbi.nlm.nih.gov/articles/PMC7779421/) of six people over five sessions.
- **Kill rule:** drop the correction paper if a precise no-learning test shows no position slope.
- **Before any submission:** contact the original authors and ask how local gradient strength was corrected.

This is the easier paper and may finish first. It is not the more important one.

### 5.4 Prospective 9.4 T: justified only if test 1 succeeds

**Question:** do myelinated fibres or packed cell bodies hold the signal up?

- **First choice:** a post-mortem human block spanning the border between the first two visual areas. The first area has a myelin-rich, cell-poor stripe directly against a cell-dense, myelin-poor layer. Its neighbour does not.
- **Fallback:** in mouse hippocampus, the dentate granule cell layer against the hilus beside it, at about 0.05 mm resolution.
- **Requirements:** matched b-values, randomised order, and staining for myelin and cells in the same tissue.
- **Do not start** if the layers cannot be resolved, or if the two stains vary together.
- **Limit:** fixed tissue can rank explanations. It cannot give living exchange rates.

This is the **most scientifically valuable** experiment in the portfolio, because it is the one that addresses cause.

### 5.5 Prospective 3 T: not justified yet

The early window needs about 370 mT/m. Our local scanner's usable limit is still unverified, but an ordinary clinical gradient of 80 mT/m would miss it. If test 1 succeeds, seek a collaborator with strong gradients and reverse or shuffle the scan order.

If test 2 confirms the position effect, a small local study earns its place. Move a stable test object through the head positions first. Then compare people who stay still with people who are moved and returned, over equal time and with no learning. Any later learning, posture or sleep study depends on that answer.

### 5.6 Final status of each study

| Study | Decision | Reason |
|---|---|---|
| C2 · Dataset A, cortex | **ADVANCE** | Source of the leading hypothesis |
| C1 · Dataset B, cortex | **REVISE** | Supporting evidence only; drop touch-versus-motor |
| C3 · Matching to brain maps | **REVISE** | Stop comparing maps; use them to make predictions |
| W1 · Visual rhythms | **ABANDON** | Clear null for a noisy measure; keep the rhythm data |
| W2 · Blood flow | **ABANDON** | Null within regions. The thin-cortex, high-flow lead is **deferred** |
| W3 · Oxygen use | **DEFER** | The response itself was not repeatable enough |
| L1 · Learning | **REVISE** | Drop retention prediction; pursue head position |

---

## 6. Settled and open

**Settled for planning:**

- The visual response is repeatable in these datasets. Its cause is unknown.
- The preregistered test in dataset A failed.
- The single-time WAND measure is not a useful predictor.
- Head position is strongly associated with the learning effect.

**Open:**

- Does the visual departure appear in new people? *Test 1.*
- Does scan order create it? *Test 1 if its order differs; otherwise a new acquisition.*
- Is the cause fibres, cell packing or boundaries? *The layer study.*
- Is any of the learning effect tissue change? *Test 2, then a controlled study.*

---

## 7. Decision checklist

| # | Decision | Recommendation | Override or kill condition | If you do not decide |
|---|---|---|---|---|
| 1 | Run the frozen WAND two-time test | **Approve** planning and gates, then the test after you review the frozen plan | *Kill:* noise gate fails, or visual excess is below 0.01. *Override:* you would not value a result showing that myelin suffices | Cortical line stays on hold, unpublished |
| 2 | Run the no-learning head-position check | **Approve** | *Kill:* a precise test shows no position slope. *Override:* you prefer to contact the authors first | We do not cite the learning effect as biology |
| 3 | Make the visual question the lead paper and learning a separate one | **Approve** | *Override:* test 1 fails and test 2 succeeds; learning then leads | No drafting |
| 4 | Close the single-time measure, touch-versus-motor, map matching and retention prediction | **Approve** | *Override:* a collaborator brings repeatable oxygen measurements, which reopens W3 only | No new work on them |
| 5 | Hold all new scanning; allow desk enquiries on specimens and gradient limits | **Approve** | *Override:* a rare specimen or scanner slot would be lost | No scanning |

**Copy, edit and return:**

```text
[ ] 1  WAND two-time test:          approve / revise / decline
[ ] 2  Head-position check:         approve / contact authors first / decline
[ ] 3  Visual lead, learning apart: approve / revise
[ ] 4  Close the four weak lines:   approve / revise
[ ] 5  Hold scanning, enquire only: approve / revise
```

**After approval,** agents will draft both frozen plans and return them to you before opening any regional result. **Without separate approval** they will not analyse participant images, contact authors, scan, promote a claim or edit the decision record.

If you can make only one decision today, make it number 1.

---

## 8. Evidence receipts

Paths are relative to this folder. "Recomputed" means derived from a saved table, with no images and no exchange-model fitting. The trend lines in Section 3.2 are simple straight-line fits across regions.

| Claim | Source |
|---|---|
| Three briefings | [`Briefing 1`](2026-12-23_PI_BRIEFING.md), [`Briefing 2`](2026-12-23_PI_BRIEFING_2.md), [`Briefing 3`](2026-12-23_PI_BRIEFING_3.md) (full appendix of corrections to the two technical syntheses) |
| Campaign scope and Class 2 status | [`research_decision_record.md`](../research_decision_record.md) 403–833 |
| Loss table; starting signals 17.0 / 16.4 / 18.4; order in 5 of 7; early shares 78/78/81% and 86/70/68%; lower–upper difference | Recomputed from [`parcel_signal_long.csv`](../analysis/2026-12-22_C2_connectome_cortical_timing/outputs/parcel_signal_long.csv) |
| Trend table, dataset A | Same file with [`parcels_DKT.csv`](../analysis/2026-12-22_C3_cortical_biology/derived/parcels_DKT.csv). Starting signal comes from the opposite visit, so errors are not shared |
| Trend table, dataset B | [`parcel_session_T.csv`](../analysis/2026-12-22_C1_cdmd_cortical_timing/tables/parcel_session_T.csv) with [`parcels_DK.csv`](../analysis/2026-12-22_C3_cortical_biology/derived/parcels_DK.csv). Starting signal shares the scan, so this row is weaker. Rescans: starting signal +0.018 and +0.050 (6/7 each); myelin −0.011 [−0.026, 0.004] and −0.001 [−0.035, 0.033] |
| Failed test, 0.58 / 0.61 against 0.70 | [`results.json`](../analysis/2026-12-22_C2_connectome_cortical_timing/outputs/results.json) 96, 129; early map in [`early_controls.json`](../analysis/2026-12-22_C2_connectome_cortical_timing/outputs/early_controls.json) 109 |
| Purer voxels; fixed scan order | [`REPORT.md`](../analysis/2026-12-22_C2_connectome_cortical_timing/REPORT.md) 76; order in the study's [`ANALYSIS_PLAN.md`](../analysis/2026-12-22_C2_connectome_cortical_timing/ANALYSIS_PLAN.md) |
| 54% share after pooling references; cerebellar pair cannot separate causes; dentate pair can | [`ASSUMPTIONS.md`](../analysis/2026-12-23_prospective_cortical_figures/ASSUMPTIONS.md) section 5; [`STATUS.md`](../analysis/2026-12-23_prospective_cortical_figures/STATUS.md) 11. These are model results, not data |
| WAND "cannot isolate" note | [`HANDOFF.md`](../analysis/2026-12-22_W0_wand_preparation/HANDOFF.md) 93 |
| WAND noise estimate; 163 and 133 people | Noise column and quality flags of the private multi-time table, with signals from dataset A |
| W1, W2, W3 | [`associations.csv`](../analysis/2026-12-22_W1_wand_gamma/tables/associations.csv) 2; [`A_regional.csv`](../analysis/2026-12-22_W2_wand_perfusion/tables/A_regional.csv) 2, 4; [`primary_and_sensitivity.csv`](../analysis/2026-12-22_W3_wand_metabolism/tables/primary_and_sensitivity.csv) 2 |
| Learning: retention, head height, position slope, value at zero shift | [`primary.json`](../analysis/2026-12-22_L1_motor_learning/results/primary.json) 3–4; [`position_checks.json`](../analysis/2026-12-22_L1_motor_learning/results/position_checks.json) 8–12; [`position_checks.csv`](../analysis/2026-12-22_L1_motor_learning/results/position_checks.csv) 3 |

**Limits of this reconciliation**

- **Blinding.** I did not examine WAND regional multi-time results. While checking the table's layout, one signal value was displayed by accident: one person, one non-visual region, one diffusion time. It says nothing about the planned contrast, but the frozen plan should record it.
- **After-the-fact checks.** The trend analysis was designed after seeing the maps. My conclusion on starting signal followed from reading Briefing 2.
- **Not opened.** I did not open the two final technical reconciliations behind Briefings 1 and 2. I checked those briefings against the study outputs instead.
- **Not verified.** WAND scan order; head movement between dataset B's rescans; the local 3 T and 9.4 T gradient limits; access to human tissue.
