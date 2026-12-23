# PI briefing 3 · What the brain campaign found, and what to do next

**Date:** 2026-12-23 · **Role:** independent lead advisor, reconciling the two syntheses of the brain microarchitecture and physiology campaign.
**Status of all evidence:** Class 2 (exploratory). Nothing here is a confirmed scientific claim, and nothing here changes the decision record.
**Independence:** written without opening the other two briefings of this date or any final reconciliation. One caveat: the captions of the cortical figure set quote a few statements from a final reconciliation, and I read those captions. The appendix says what that could have influenced.

---

## 1. Bottom line

1. **What we found.** When water is given longer to move, visual cortex loses about 3% of its diffusion signal, while motor and touch cortex lose about 9%. This holds in all seven people scanned on the strongest human gradients. It is one good observation, not yet a discovery about tissue.
2. **What we corrected.** Most of a recently published drop in brain water mobility after motor learning tracks how far each person's head had moved along the scanner.
3. **What we ruled out.** A single-time diffusion measure does not usefully predict visual gamma rhythms or individual blood flow. For oxygen metabolism the test was too weak to say.
4. **Best paper.** Does visual cortex depart from the brain's myelin gradient? It is not ready to submit. A second dataset already hints that the answer could be no.
5. **Next step.** Run one frozen test in up to 163 people whose scans we already hold. Alongside it, run one small check of the head-position effect. Do not book new scanning yet.

---

## 2. The measurement, in plain terms

**Diffusion time.** A diffusion scan tags water, waits, and measures how far the water moved. The wait is the diffusion time, in milliseconds (ms). The strength of the tag is the b-value. If we hold the b-value fixed and lengthen only the wait, any change in signal should come from how tissue shapes the motion, provided the scanner behaves the same way each time.

**The quantity used here.** We take the signal at a long wait and compare it with the signal at a short wait, at the same b-value. I call the difference the **time response**. A negative time response means signal was lost as the wait grew.

**Two processes push it in opposite directions.**

- *Exchange.* Water crosses between compartments, for example from inside a nerve fibre to outside it. A longer wait allows more crossing, and signal falls.
- *Restriction.* Water trapped inside a cell body reaches the walls and stops spreading. A longer wait then costs little, and signal at a fixed b-value rises.

So a small time response has at least two readings: little exchange, or exchange cancelled by restriction. **It is not a measured exchange rate.** Mixed tissue inside a voxel can also shrink it.

**Why strong gradients matter.** Short waits leave little time to apply the tag, so the gradient must be stronger. A 12 ms wait at b = 2500 s/mm² needs about 370 mT/m. An 80 mT/m clinical scanner cannot get below about 24 ms at that b-value.

**The myelin idea being tested.** Myelin is the fatty wrapping around nerve fibres. A natural proposal is that heavily myelinated cortex exchanges water slowly, and so loses less signal. Our reference is an average T1-weighted/T2-weighted ratio map made from other people. It is sensitive to myelin, but it is not a measurement of myelin content. It also runs almost parallel to the general gradient from sensory to association cortex (correlation −0.82), so the two are hard to separate.

---

## 3. What the seven studies showed

### 3.1 Cortex on the strongest gradients (study C2)

**Why.** To ask whether cortical regions respond differently to diffusion time.

**How.** Seven people were each scanned twice on Connectome 2.0, at waits of 12 to 45 ms, using public data. The preregistered main result was the regional map of change from 27 to 45 ms. It had to repeat between visits with a correlation of at least 0.70.

**What came out.**

- The main map was shared between people (correlations 0.54 and 0.65 at the two b-values, p = 0.0001). But it repeated between visits at only 0.58 and 0.61. **The preregistered test failed, and that failure stands.**
- The change from 12 to 27 ms at b = 2500 was much larger and repeated at 0.98. That analysis was chosen afterwards, so it generates a hypothesis and does not confirm one.
- From 12 to 45 ms at b = 2500, primary visual cortex lost 3.0% of its signal, auditory cortex 6.4%, and touch and motor cortex 9.0% each. The visual–touch gap has the same sign in 7 of 7 people.

**What it does and does not show.** The visual difference is repeatable in these scans. Two things stop me calling it tissue biology. The waits were always run in the same order, longest first, so scan time and diffusion time are tangled together. Visual cortex is also thin, and about 19% of its voxel content is white matter, against 11–12% in touch and motor cortex.

Simple mixing arithmetic explains 15–36% of the visual gap. The range depends on the b-value and on how bright white matter is assumed to be. Mixing is therefore a real contributor, but by this arithmetic not a sufficient one.

### 3.2 A second cortical dataset (study C1)

**Why.** To see whether the pattern holds elsewhere, and whether touch cortex behaves more like visual or motor cortex.

**How.** Fourteen people were scanned at 19 and 49 ms on an earlier Connectome scanner. Seven were repositioned and rescanned the same day.

**What came out.**

- Visual cortex again lost less than the rest of cortex: in 13 of 14 people at b = 2500 and 14 of 14 at b = 5000.
- The touch-cortex question gave a strong answer within a scan (p = 0.0006) that vanished when the same people were compared across rescans (p = 0.89). It reflected errors shared by a whole scan, not anatomy.
- Regional thickness appeared to explain the map. But within a region, people with thinner cortex did not show a smaller response. That argues against thickness being the direct cause.

**What it changed.** The visual effect has two datasets behind it. The touch-versus-motor question should be dropped.

### 3.3 Matching the map to cortical biology (study C3)

**Why.** To ask which published brain map the time response follows.

**How.** Several maps, including the myelin-sensitive one, were compared with C1 and C2. The tests allowed for the fact that neighbouring regions resemble one another.

**What came out.** The myelin-sensitive map passed in one dataset (C2) and pointed the same way in the other, short of the threshold at b = 2500. A direct prediction, that auditory cortex should differ from motor cortex, held in C2 and pointed the other way in C1.

**What it changed.** C3 adds no new people. It re-describes C1 and C2, so it cannot count as a third line of support.

### 3.4 The Welsh dataset: rhythms, blood flow, metabolism (W1, W2, W3)

**Why.** To ask whether diffusion contrast relates to function in the same people. The dataset is the Welsh Advanced Neuroimaging Database (WAND).

**How.** The diffusion measure, called H, was the signal change between two high b-values at *one* wait. It correlated 0.75 with the noise level, and noise alone could supply 57–77% of the strongest-weighted signal.

**What came out.**

| Question | People | Result | Reading |
|---|---|---|---|
| Does H predict visual gamma frequency? | 97 | correlation 0.02 [−0.22, 0.26] | No useful relation; large effects excluded |
| Does H predict blood flow? | 112 | regional −0.43 turns to +0.22 once the noise floor is removed; within regions 0.03 | Mostly noise between regions, nothing between people |
| Does H predict oxygen metabolism? | 25 | correlation 0.16 [−0.38, 0.56]; outcome reliability 0.13 | Could not have detected a realistic effect |

One side result deserves a note. Regions with thinner cortex had higher blood flow (correlation −0.69). Thin voxels blur both measures, so this is a lead and not a finding.

### 3.5 Motor learning (study L1)

**Why.** To ask whether brain changes after learning predict how well a skill is kept overnight.

**How.** We reanalysed the public data of a 2026 study. It scanned 27 people before learning, 30 minutes after it, and 24 hours later.

**What came out.**

- The prediction failed. It explained no additional variance in retention. The brain measure's own reliability was 0.24, so small effects remain possible.
- Thirty minutes after learning, mean diffusivity (the average mobility of water) had fallen 2.9% in motor cortex. But heads sat 5.8 mm higher at that scan, and people whose heads moved more showed larger drops (rank correlation −0.78).
- At zero head movement the estimated change is −1.1% [−2.3, +0.1]. White matter and the fluid-filled ventricles follow head position too, which learning should not cause.

**Why position matters.** Gradient strength falls away from the scanner's centre. Motor cortex already sits about 9 cm above it. Move the head further up, and the true b-value drops below the nominal one. Water then looks less mobile than it is.

**What it does not show.** A smaller motor-specific change may remain, about −1%. Its size and significance depend on which position correction is used. There was also no group scanned without learning.

---

## 4. My integrated reading

**The studies agree less independently than they appear to.** C1, C2, C3 and W2 all partly rediscover the same sensory-to-association gradient. C3 reuses the people in C1 and C2. W1–W3 draw on one cohort. C1, C2 and L1 come from the same scanner family. Agreement among them strengthens one modest statement: *cortex differs regionally in its time response, and the visual end is the least responsive*. It does not strengthen any explanation of why.

**The myelin objection has been framed the wrong way round.** One synthesis argues that touch and motor cortex, though heavily myelinated, break the myelin account. I tested this by fitting the myelin trend on non-visual regions only. In C2, motor, touch and auditory cortex all sit **on** that trend. Visual cortex is what departs. The other synthesis noticed that departure, but did not check whether it repeats in C1. The trend predicts roughly a 6% early loss in primary visual cortex; about 2% was observed, and the gap is in the same direction in 7 of 7 people.

**The departure does not clearly replicate.** In C1, visual cortex sits close to the myelin trend. Its excess is +0.003 at b = 2500 and +0.025 at b = 5000, and in the rescans it is −0.011 and −0.001. So C1 supports "visual cortex loses little" but not "visual cortex loses less than its myelin predicts". This is the most important open point in the campaign.

**A warning sign inside the best-looking result.** Primary visual cortex spans an upper and a lower bank, and tissue on the two should be alike. Yet in the early window the lower visual region (lingual) loses less than the upper one (cuneus) in 7 of 7 people. That asymmetry is absent in the later window and in C1. Two lower-surface regions outside visual cortex, the parahippocampal and fusiform areas, are flat as well. A repeatable location-related bias would produce exactly this. The 0.98 agreement between visits proves stability, not validity.

**I also withdraw one of my own first impressions.** I initially read visual cortex as a scaled-down version of the same response: the same speed, but smaller. That holds at b = 2500 and fails at b = 5000. Whether visual cortex differs in *amount* or in *speed* is unresolved.

**Explanations still standing for the visual effect:**

| Explanation | For | Against |
|---|---|---|
| White matter and boundary mixing | Visual cortex is thin, with the most white matter per voxel | Arithmetic covers 15–36%; the contrast is larger in purer voxels; no thickness effect between people |
| Myelinated fibres slow exchange | Follows the myelin-sensitive map; published exchange-time maps agree | Visual cortex overshoots the trend in C2 |
| Densely packed small cell bodies offset the loss | Layer IV of visual cortex is unusually cell-dense | No direct test; a simple trapped-signal model predicts the higher b-values poorly |
| Scan order or drift | Order was fixed in C2 | A different study with scrambled order also found little time dependence there, in one person |
| Position-dependent gradient error | Lower/upper asymmetry; flat neighbours on the lower surface | Does not obviously explain C1 |

---

## 5. Paper options

### 5.1 Leading candidate: visual cortex and the myelin gradient

**Working title:** *Does human visual cortex depart from the cortical myelin gradient in its diffusion-time response?*

**Central argument.** A common reading is that myelin sets how slowly cortical water exchanges. That predicts one ordering of regions. If visual cortex consistently falls off that ordering, myelin alone cannot be the explanation, and cell packing or layer structure must matter.

- **Closest competitor.** [Chan et al. 2025](https://doi.org/10.1162/imag_a_00544) already reports slower fitted exchange in occipital cortex (33.5 ms, against 15–18 ms elsewhere) on Connectome 2.0, and likens the pattern to myelination. [Uhl et al. 2024](https://doi.org/10.1162/imag_a_00104) also found the longest exchange times there. "Visual cortex is slow" is therefore not new. Only the *departure from myelin*, shown without a fitted model, would be.
- **Strongest claim supportable today.** Visual cortex shows a smaller diffusion-time response than the rest of cortex in two public Connectome datasets.
- **What a skeptic will say.** Seven people; fixed scan order; thin cortex; a failed main test; the key analysis chosen afterwards; and the departure absent in the second dataset.
- **Smallest additional evidence.** The WAND test in Section 6.
- **What would kill it.** Visual cortex falls on the myelin trend, or the effect vanishes once noise and white matter are handled.

**Figures that would carry it:**

1. Signal against diffusion time for visual, auditory, touch and motor cortex, with every person shown.
2. Time response against the myelin-sensitive map, with the trend fitted *without* visual cortex. This is the key figure.
3. The same plot in WAND, using each person's own myelin measurement.
4. Rival explanations: predicted against observed effect for white-matter mixing, noise and scan position, with upper and lower visual cortex shown separately.

Panels for figure 1 and part of figure 4 exist. The rest do not.

### 5.2 Independent alternative: head position and learning

**Contribution.** A specific published biological conclusion is much weaker than it looks, because of a measurable physical cause.

- **Closest work.** [Griffa et al. 2026](https://doi.org/10.1371/journal.pbio.3003861) is the paper being re-examined. That gradient error biases diffusivity [is already known](https://doi.org/10.1371/journal.pone.0350808); its bearing on this learning result is new.
- **Strongest claim today.** Head displacement accounts statistically for most of the apparent motor-cortex change.
- **What a skeptic will say.** Correlation is not a corrected measurement. An [earlier study with a non-learning group](https://doi.org/10.1073/pnas.2009576117) saw a similar pattern on an ordinary scanner, so some real effect may exist.
- **Smallest additional evidence.** Show the same position dependence in people who learned nothing.
- **What would kill it.** No position dependence in repositioned people, or a full b-value correction that leaves the drop intact.

This is a short correction, and it is nearer to submission than 5.1. It is also less exciting, and it should stay a **separate** paper. The authors should be contacted before anything is submitted.

### 5.3 What I would not write

- **One integrated campaign paper.** The studies share people and gradients but not a question.
- **A paper on H.** It would report the failure of a noisy measure.
- **A methods paper** built from the controls alone.

---

## 6. Recommended programme

### 6.1 First: the WAND two-time test

**An overlooked opportunity.** Both syntheses, and our own preparation notes, state that WAND cannot isolate diffusion time. That is not quite right. One WAND scan type used four waits, all at the same 80 ms echo time. Two of them nearly match in b-value: 18 ms sampled b = 4400, and 30 ms sampled b = 4000. Both can be read at about b = 4200 with little interpolation.

**What it offers.** Up to 163 people have all four waits passing basic checks, and 153 of those also have usable quantitative myelin scans. That is about ten times the cortical samples so far, at a different site, though on the same family of strong-gradient scanner. I checked only how the data are laid out. I did **not** look at regional results, so the test can still be frozen blind.

**What it separates:**

| Outcome | Meaning | Next move |
|---|---|---|
| Visual cortex alone departs from the myelin trend | Supports the leading paper; myelin is not enough | Advance to layer-level tissue work |
| Visual cortex lies on the trend | Myelin or its correlates suffice; little novelty | Stop the leading paper; report briefly or not at all |
| Lower visual cortex departs, upper does not | Points to a location bias | Stop; treat the C2 early result as a likely artifact |
| Effect scales with white matter within a region | Mixing explains it | Stop |

**Gates before looking at any regional result:**

- Confirm the acquisition order from the scan records.
- Show by simulation that noise alone cannot create the expected contrast. These are magnitude images, and noise flattens weak signals, so this gate could stop the test.
- Freeze the visual regions, the trend model, the exclusions and the pass rule.

### 6.2 Alongside: the no-learning head-position check

Seven people in C1 were removed from the scanner, rested, repositioned and rescanned the same day. Nobody learned anything. If position drives apparent mobility, their superior cortex should follow the slope seen in the learning study, roughly −3% for every 10 mm upwards.

The first gate is whether their heads actually moved enough to tell. If not, a [public repeat-scan dataset](https://pmc.ncbi.nlm.nih.gov/articles/PMC7779421/) of six people over five sessions is the fallback.

### 6.3 Prospective 9.4 T: the most valuable experiment, conditional on 6.1

**Question.** Is the small visual response caused by myelinated fibres or by packed cell bodies?

**Design.** Use a post-mortem human block that contains the border between primary and secondary visual cortex. Primary visual cortex has a myelin-rich, cell-poor stripe lying directly against a cell-dense, myelin-poor layer. The secondary area next door lacks this arrangement. Scan at several diffusion times with matched b-values, randomised order and about 0.1 mm resolution, then stain the same block for myelin and cells.

**Outcomes.** A flat response in the stripe favours myelin. A flat response in the packed layer favours cell bodies. Flat in neither points back to mixing.

**Limits.** Fixation and death change membranes, so this can rank explanations but cannot measure living exchange. We have not confirmed specimen access or our own 9.4 T gradient limits. A mouse version alone is weaker, because [Aggarwal et al. 2020](https://doi.org/10.1002/mrm.28189) already measured diffusion-time effects in mouse cerebellar layers and after demyelination. Neither synthesis cites that study.

### 6.4 Prospective 3 T: nothing to book now

An 80 mT/m scanner misses the 12–27 ms window where the effect is largest. The remaining late-window difference is about 0.01, against within-person scatter of about 0.006. If WAND supports the visual departure, the right study is a **collaboration** on a scanner of about 370 mT/m or more. It would use counterbalanced waits and each person's own myelin and surface maps, and compare visual, auditory and motor cortex.

### 6.5 Most valuable versus easiest

- **Most valuable:** the layer experiment. It is the only one that separates two biological causes directly.
- **Best value now:** the WAND test. It decides whether the layer experiment is worth doing.
- **Easiest:** the repositioning check.

None of these returns to fitting an exchange rate from one scan, which earlier work showed cannot be pinned down.

---

## 7. Settled and open

**Settled for planning (still Class 2):**

- H should not be used again as a marker of cell architecture.
- The C2 main analysis failed its repeatability rule.
- The touch-versus-motor question in C1 has no reliable answer.
- Head position is strongly tied to the apparent learning-related change.

**Open, with what would settle it:**

- Whether visual cortex departs from the myelin trend: the WAND test.
- Whether the early-window result carries a location bias: upper against lower visual cortex in WAND.
- Whether myelin or cell packing is responsible: the layer experiment.
- Whether any learning-related change survives: a no-learning comparison plus a full b-value correction.
- Whether thin cortex truly has higher blood flow: a test that corrects for voxel mixing.

---

## 8. Decisions for you

### Decision 1 · Authorize the frozen WAND two-time test?

- **Why it needs you:** the current campaign does not cover it, and it decides the leading paper.
- **Options:** (a) run it with the three gates; (b) write up C2 and C1 now; (c) stop the cortical line.
- **Recommendation: (a).** Option (b) would be overtaken by Chan 2025 and exposed on sample size.
- **Override if:** you would not pursue a paper whose most likely "failure" is that myelin suffices.
- **If undecided:** the cortical result stays an unpublished lead.

### Decision 2 · Authorize the no-learning head-position check?

- **Why it needs you:** it reads participant images, and it leads towards publicly correcting another group.
- **Options:** (a) run it, then decide about contacting the authors; (b) contact them now; (c) leave it.
- **Recommendation: (a).** The case is strong but still correlational.
- **Override if:** you prefer to share the concern privately first. That is reasonable, and it costs little.
- **If undecided:** we should not cite the learning effect as biology in our own work.

### Decision 3 · Close the weak lines?

- **Closing means:** retire H, the touch-versus-motor question, further map matching, and retention prediction in this learning dataset. Keep the gamma measurements and the thickness–blood flow lead on file.
- **Recommendation: yes.**
- **Override if:** a collaborator offers a repeatable metabolism measurement. That would reopen W3 only.
- **If undecided:** no new work starts on these lines.

### Decision 4 · Hold prospective scanning until the WAND result?

- **Recommendation: yes.** Allow only a paper enquiry about visual-cortex specimens and 9.4 T gradient limits.
- **Override if:** a suitable specimen or scanner slot would otherwise be lost.
- **If undecided:** no scanning.

**Sign-off checklist (copy and edit):**

```text
D1 WAND two-time test, frozen, with gates:          [approve / revise / decline]
D2 No-learning head-position check:                 [approve / contact authors first / decline]
D3 Close H, touch-vs-motor, map matching, retention: [approve / revise]
D4 Hold scanning; allow specimen and gradient enquiry: [approve / revise]
```

**If you approve the defaults,** agents will write the two frozen plans for your review, check the gates, and only then open regional results. **Without separate approval they may not** promote any claim, contact authors, scan, or edit the decision record.

---

## Appendix · Records and receipts

### A. Preliminary assessment, and what the reviews changed

I recorded this after reading the studies and before opening either synthesis. SHA-256 of the note: `76927e58143311ff2ab1d39421f0ede8ffa74eb5d1d03cff17978843997e3961` (held outside the repository).

| Topic | First judgment | Now | What changed it |
|---|---|---|---|
| Strongest result | C2 early window | Visual contrast across *all* windows | My own upper/lower visual check |
| Nature of the effect | Amplitude, not rate | Unresolved | My recomputation at b = 5000 |
| Lead paper | Response follows the myelin/sensory axis | Visual cortex *departs* from it | Prompted by one claim in each review, which I then tested in both datasets |
| Alternative | Head-position correction | Same | Strengthened by a literature check |
| Best immediate analysis | WAND 18 vs 30 ms | Same | Neither review proposed it |
| 9.4 T | Myelin against packing, in layers | Same, moved to human V1/V2 | Aggarwal 2020 weakens the mouse route |
| C1, C2, C3, W1, W2, W3, L1 | Revise, Advance, Revise, Abandon, Abandon, Defer, Revise | Same | — |

**Exposure.** The figure-set captions quote parts of a final reconciliation, including the grouping into visual and sensorimotor cortex. The grouping may have influenced which contrasts I tested. The trend-residual, upper/lower and WAND points did not come from there.

### B. Decisions by investigation

| Study | Decision | Scientific reason |
|---|---|---|
| C1 | **REVISE** | Keep as secondary evidence for the visual contrast. Drop the touch-versus-motor question: scan-wide error dominates it, and pooled baselines plus unknown order prevent a repair. |
| C2 | **ADVANCE** | Source of the leading hypothesis. Its failed main test stands, and the early window must not be the sole basis. |
| C3 | **REVISE** | Stop comparing maps. Recast as a prediction with a residual test. |
| W1 | **ABANDON** | Informative null for a contaminated measure. Gamma split-half reliability is good (0.78), so keep the peaks. |
| W2 | **ABANDON** (H) | Noise artifact between regions, null within them. Thickness–blood flow is **deferred**. |
| W3 | **DEFER** | Outcome reliability 0.13 caps the observable correlation near 0.37. Not evidence of absence. |
| L1 | **REVISE** | Abandon retention prediction here. Advance only the position question. |

**Retained prospects.** F1 (layers, 9.4 T): advance in the redesigned form above, conditional on WAND. F2 (learning memory), F3 (posture and sleep) and F7 (volume change): defer, because all three would reposition or shift the head and need position handled first. F4 (reversible swelling, 9.4 T): keep for later. F5, F6 and F8: no new evidence either way.

### C. Key corrections to the two independent reviews

| Point | Who | Correction |
|---|---|---|
| "Motor, touch and auditory cortex are as myelinated but not flat", used against myelin | Anthropic | In C2 they lie on the trend: motor −0.007, touch −0.003, auditory 0.000. Visual regions depart: pericalcarine +0.040, lingual +0.035, lateral occipital +0.020 (each 7/7), cuneus +0.005 (5/7). |
| "WAND's multi-time scan cannot isolate diffusion time" | Both, inherited from W0 | Echo time differs only *between* scan types. The 18 and 30 ms runs nearly match at b ≈ 4200. |
| Early window is the best basis because it repeats at 0.98 | Both (OpenAI with a caution about series-dependent bias) | Lingual minus cuneus is +0.030 (7/7) early, −0.003 (2/7) late, and −0.012 (3/14) in C1. |
| "The fitted model highlights a different region in the same people" | Both (OpenAI more cautiously) | Less secure than stated. [Uhl et al. 2026](https://doi.org/10.1162/IMAG.a.1380) describes visual cortex inconsistently within the paper. |
| Missing literature | Both | Aggarwal 2020 (mouse layers, demyelination). [Uhl et al. 2025](https://doi.org/10.1162/IMAG.a.32) scrambled diffusion-time order and still found no significant slope in pericalcarine, fusiform and parahippocampal cortex. That was one person, and the authors suspect partial volume. |
| White-matter mixing "14–30%" | Anthropic | 15–32% at b = 2500 and 17–36% at b = 5000, for assumed white-matter signals of 0.2–0.5 and 0.1–0.2. |
| Strength of the thickness test | Anthropic | Direction confirmed. Removing each person's mean thickness cuts the separation from about 9 to about 3 standard errors. |
| Visual departure from the myelin map | OpenAI | Correctly noticed in C2. Not checked in C1, where it largely disappears. |
| Points I adopt | OpenAI | The failed main test must lead any account of C2. The residual learning effect depends on the correction used. |
| Points I adopt | Anthropic | The visual-versus-rest contrast across both datasets, the V1/V2 border as a test site, the within-region thickness test, and scan-wide error as the reason C1's main result failed. |

### D. Evidence receipts

Paths are relative to this folder. "Recomputed" means I derived it from the saved table without new fitting or images.

| Claim | Source |
|---|---|
| Campaign scope, Class 2, F1–F8 | [`research_decision_record.md`](../research_decision_record.md) 403–833; F1–F8 at 728–815 |
| C2 main result: 0.54/0.65; visit 0.58/0.61 | [`results.json`](../analysis/2026-12-22_C2_connectome_cortical_timing/outputs/results.json) 80, 96, 113, 129 |
| C2 early window, visit r 0.98 | [`early_controls.json`](../analysis/2026-12-22_C2_connectome_cortical_timing/outputs/early_controls.json) 109 |
| 3.0 / 6.4 / 9.0 / 9.0%; visual excess; trend residuals; lingual–cuneus | Recomputed from [`parcel_signal_long.csv`](../analysis/2026-12-22_C2_connectome_cortical_timing/outputs/parcel_signal_long.csv) and [`parcels_DKT.csv`](../analysis/2026-12-22_C3_cortical_biology/derived/parcels_DKT.csv) |
| C1 affiliation test: p = 0.0006 against 0.89 | [`primary_and_robustness.csv`](../analysis/2026-12-22_C1_cdmd_cortical_timing/tables/primary_and_robustness.csv) 2–3 |
| C1 visual contrast 13/14, 14/14; trend residuals; within-region thickness | Recomputed from [`parcel_session_T.csv`](../analysis/2026-12-22_C1_cdmd_cortical_timing/tables/parcel_session_T.csv) and [`parcels_DK.csv`](../analysis/2026-12-22_C3_cortical_biology/derived/parcels_DK.csv) |
| C3 myelin-map tests | [`C1_primary.csv`](../analysis/2026-12-22_C3_cortical_biology/stageB/C1_primary.csv) 12; [`C2_primary.csv`](../analysis/2026-12-22_C3_cortical_biology/stageB/C2_primary.csv) 12; contrasts in [`C1_contrasts.csv`](../analysis/2026-12-22_C3_cortical_biology/stageB/C1_contrasts.csv) 5 and [`C2_contrasts.csv`](../analysis/2026-12-22_C3_cortical_biology/stageB/C2_contrasts.csv) 5 |
| Myelin map against sensory–association axis, −0.82 | [`reference_corr_DKT.csv`](../analysis/2026-12-22_C3_cortical_biology/derived/reference_corr_DKT.csv) |
| Purer voxels enlarge the visual–touch gap | [`REPORT.md`](../analysis/2026-12-22_C2_connectome_cortical_timing/REPORT.md) 76 |
| Visual cortex off the myelin map in C2, not listed in C1 | [`counterexamples.csv`](../analysis/2026-12-22_C3_cortical_biology/stageB/counterexamples.csv) 3, 5 |
| Trapped-signal model at higher b-values | [`ASSUMPTIONS.md`](../analysis/2026-12-23_prospective_cortical_figures/ASSUMPTIONS.md) 74 (model; measured values are near the noise floor) |
| H and noise; multi-time scan "cannot isolate" note | [`REPORT.md`](../analysis/2026-12-22_W0_wand_preparation/REPORT.md) 8; [`HANDOFF.md`](../analysis/2026-12-22_W0_wand_preparation/HANDOFF.md) 8 and 93 |
| W1 correlation | [`associations.csv`](../analysis/2026-12-22_W1_wand_gamma/tables/associations.csv) 2 |
| W2: −0.43, +0.22, thickness −0.69; within-region 0.03 | [`A_regional.csv`](../analysis/2026-12-22_W2_wand_perfusion/tables/A_regional.csv) 2, 4, 13; [`B_individual.csv`](../analysis/2026-12-22_W2_wand_perfusion/tables/B_individual.csv) 3 |
| W3 correlation; outcome reliability | [`primary_and_sensitivity.csv`](../analysis/2026-12-22_W3_wand_metabolism/tables/primary_and_sensitivity.csv) 2; [`measurement_error.csv`](../analysis/2026-12-22_W3_wand_metabolism/tables/measurement_error.csv) 8 |
| L1 retention test | [`primary.json`](../analysis/2026-12-22_L1_motor_learning/results/primary.json) 3–4 |
| L1 head height; motor drop raw and at zero shift | [`position_checks.json`](../analysis/2026-12-22_L1_motor_learning/results/position_checks.json) 8–12; [`position_checks.csv`](../analysis/2026-12-22_L1_motor_learning/results/position_checks.csv) 3 (n = 26) |
| L1 residual depends on correction | Same file, 14–15 (−0.88%, p = .035; −1.09%, p = .003); [`position.json`](../analysis/2026-12-22_L1_motor_learning/results/position.json) 220–225 (−0.32%, p = .33) |
| WAND waits, b-values, echo time; 163 and 153 people | Schema and participant counts of the private WAND release only. No regional outcome was read. |
| Candidate figure panels | [`cortical figure set`](../analysis/2026-12-23_cortical_timing_figures/FIGURES.md). The [`prospective set`](../analysis/2026-12-23_prospective_cortical_figures/FIGURES.md) shows models, not data. |

**Not verified.** WAND acquisition order; how far heads moved in the C1 rescans; specimen access; 9.4 T gradient limits; terms of use for the public repeat-scan dataset. The [gradient-error paper](https://doi.org/10.1371/journal.pone.0350808) was checked only at summary level. C3's spatial statistics have not been independently reimplemented.
