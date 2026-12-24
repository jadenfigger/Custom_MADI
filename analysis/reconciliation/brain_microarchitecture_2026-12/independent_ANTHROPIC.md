# Independent synthesis: brain microarchitecture campaign

REVIEWER_ID: anthropic · 2026-12-23 · **Class 2, hypothesis-generating.** This is an agent's opinion. It records no ruling and authorizes nothing.

**Independence.** At least C2 and C3 were run by the same AI model that wrote this review, and probably others were too. I read plans and result tables before most reports, and I did not open the other reviewer's output. Shared blind spots are still likely.

**Path key.** `C1/`, `C2/`, `C3/`, `W0/`–`W3/` and `L1/` stand for the matching `analysis/2026-12-22_<ID>_*/` directories. The number after a colon is a line number. "R1" to "R5" are my own small calculations on stored tables, listed in section 9. They were made after seeing outcomes and carry no spatial significance test.

---

## 1. Executive assessment

**The campaign did not show that tissue microstructure explains brain function, perfusion or oxygen use.** It produced one important correction to a published learning result, one tissue observation that holds on two scanners, and several nulls of very unequal strength.

1. **Strongest discovery: head position tracks much of an apparent learning effect (L1).** In a published motor-learning dataset, mean diffusivity (MD) falls after training. Heads also lay about 6 mm further along the scanner bore at that scan. That shift tracks each person's MD change (ρ = −0.78 and −0.89), and white matter and ventricular fluid show the same dependence. This is a finding about the evidence for a biological claim, not about tissue.
2. **Strongest tissue observation: visual cortex holds its signal as diffusion time lengthens.** Elsewhere in cortex, signal at a fixed b-value falls. Visual cortex falls less in all 21 people at b = 5000, on two scanners. The reports describe a thickness map (C1), a V1 outlier (C2) and a myelin association (C3). I think visual cortex is the part common to all three.
3. **The myelin interpretation is weaker than C3 suggests.** Primary motor and somatosensory cortex are heavily myelinated, yet respond like average cortex in C2. The T1w/T2w map also cannot be separated from the general sensory-to-association axis.
4. **Regional patterns did not become individual differences.** This recurs in C1, C2 and W2. It argues against using these measures as personal markers.
5. **No paper is ready.** Two are plausible with existing data. A third needs a 9.4 T experiment.

**What I would do:** first test the head-position effect in a public repeat-scan dataset with no learning, because it decides whether any longitudinal human study is interpretable. In parallel, test whether the visual-cortex effect changes at the V1/V2 border. Then use layered mouse tissue to separate myelin from cell bodies, which human cortical maps cannot do.

---

## 2. What each investigation established

T(b) is the change in log signal from a short to a long diffusion time at the same b-value. Negative T means signal is lost as water has longer to move. Exchange between compartments pushes T negative. Restriction inside cell bodies pushes it positive. T is a signal property, not an exchange rate.

| Study | Measured | Main result | Category |
|---|---|---|---|
| **C1** CDMD, 14 people, 7 rescans; 19 vs 49 ms | T at b = 2500, 5000 (interpolated) | Shared regional map, but scan error is as large as regional differences. Is S1 like V1 or M1? D = −3.63 within scans, +0.15 across rescans (`C1/tables/primary_and_robustness.csv:2-3`) | Map: positive. S1 question: **inconclusive** |
| **C2** Connectome 2.0, 7 people, 2 visits; 12–45 ms | T at truly matched b | Pattern shared across people (r = 0.54, 0.65), but visit agreement of 0.58 and 0.61 missed the locked 0.70 rule (`C2/outputs/results.json:80,96,113,129`). The 12–27 ms response is far more repeatable (r = 0.98; `C2/outputs/early_controls.json:109`) | Positive, with a **failed reproducibility rule** in the primary window |
| **C3** C1 and C2 maps vs reference maps | Rank correlation across parcels | T1w/T2w passes in C2 (−0.42), not in C1 (−0.42) (`C3/stageB/C2_primary.csv:12`, `C3/stageB/C1_primary.csv:12`) | Association in one dataset. Other maps **inconclusive** (low power) |
| **W0** WAND preparation | `H` = ln S(6000) − ln S(2400) at one diffusion time | Pure noise would give 57–77% of the b = 6000 signal in key parcels; `H` tracks noise (`W0/HANDOFF.md:8`) | Operational; limits W1–W3 |
| **W1** visual gamma, n = 97 | Peak frequency vs `H` | Partial r = 0.02 (−0.22 to 0.26) (`W1/tables/results.json:29-31`); gamma itself is reliable | **Negative** for a strong effect; small effects open |
| **W2** perfusion, n = 112 | Blood flow vs `H` | Regional r = −0.43 reverses to +0.22 without the noise floor (`W2/tables/A_regional.csv:2,4`). Within regions r = 0.03 (−0.01 to 0.07) (`W2/tables/B_individual.csv:3`) | **Negative**, tightly bounded |
| **W3** evoked oxygen use, n = 25 | CMRO2 change vs `H` | Partial r = 0.16 (−0.38 to 0.56) (`W3/tables/primary_and_sensitivity.csv:2`). Reliability of the individual response is only 0.13 (`W3/tables/measurement_error.csv:8`) | **Inconclusive**: the outcome cannot rank people |
| **L1** motor learning, n = 27 | Neurite-fraction change vs retention | ΔR² = −0.043, p = 0.45; could detect only partial r ≥ 0.50 (`L1/results/primary.json:3-4,27`). Head-position effect found afterwards | Retention: **inconclusive**. Position: strong, exploratory |

Two readings to avoid:

- **W1–W3 did not test the campaign's central idea.** `H` is a high-b signal ratio at a single diffusion time, so it says nothing about time dependence. WAND's multi-time scans change b and diffusion time together and cannot fill the gap.
- **W3 is not evidence against a metabolic link.** Even a perfect predictor would show r of only about 0.37 at that reliability.

---

## 3. Which validity problems matter

**Serious**

- **Scan-wide errors look like biology if repeat scans are ignored.** C1's S1 result had p = 0.0006 and vanished on rescanning. The error is spatially smooth and equal in cortex and neighbouring white matter (slope 1.02 and 1.00; `C1/tables/amendments.json:279-281`). That is what a gain change would do. Splitting one scan's directions cannot reveal it.
- **Head position changes the true b-value.** This affects L1 directly and any longitudinal MD study on similar systems.
- **Diffusion time and scan order are confounded in C2.** Every visit ran 45, 27, 20, 15, 12 ms. Order is unknown in C1. Global T values are therefore unsafe. Regional differences are safer, not immune.
- **Noise floor.** It undermines `H` in WAND, and the size of T at b ≥ 5000 in C1 and C2. It does not remove the visual-cortex contrast.

**Real but probably not decisive**

- **Partial volume, for the visual contrast.** V1 parcels hold 19% white matter, S1 12%. If gray matter were identical everywhere and white matter had no time dependence, mixing would explain only about 14–30% of the V1–S1 difference (R3). C2's purest voxels agree: the contrast grows rather than shrinks (S1 − V1 = −0.048; `C2/outputs/early_controls.json:70-71`).
- C2 also found that regressing out thickness and tissue fractions cuts the late contrast to −0.008. I give that less weight. V1 is the extreme parcel on those covariates, so regression across 31 parcels removes V1's identity along with any artifact.

**Cortical thickness needs a distinction the reports did not draw.** In C1, T follows thickness across regions (r = −0.75, −0.77). If thin cortex caused this geometrically, people with thinner cortex in a given region should show it too. Applying the regional slope predicts a within-region correlation near −0.36 and −0.43. The observed values are +0.03 and 0.00, with jackknife errors of 0.04 and 0.06 (R2; `C1/tables/amendments.json:756-758`). Thickness repeats well between scans (r = 0.86), so poor measurement is not the reason.

The modelled partial-volume effect is small enough to be compatible with this null, but it is also too small to create the map. **Thickness looks like a label for cortical area, not the cause of the pattern.** This assumes regional and individual slopes would match, which is reasonable for geometry but not for biology.

---

## 4. Cross-experiment synthesis

### 4.1 Visual cortex is the replicated part of the timing map

I compared four visual parcels (pericalcarine, cuneus, lingual, lateral occipital) with the rest of cortex, leaving out sensorimotor parcels (R1). Positive values mean visual cortex loses less signal.

| Dataset, interval | b | Visual − rest | People | Sensorimotor − rest | People |
|---|---|---|---|---|---|
| CDMD, 19→49 ms | 2500 | +0.025 | 13/14 | +0.026 | 13/14 |
| CDMD, 19→49 ms | 5000 | +0.075 | 14/14 | +0.057 | 12/14 |
| CDMD rescans | 5000 | +0.055 | 7/7 | +0.078 | 7/7 |
| C2, 12→27 ms | 2500 | +0.036 | 7/7 | +0.004 | 5/7 |
| C2, 15→27 ms | 5000 | +0.064 | 7/7 | +0.009 | 7/7 |
| C2, 27→45 ms | 5000 | +0.042 | 7/7 | +0.006 | 4/7 |

**The visual effect generalizes. The sensorimotor effect does not.** This explains the apparent conflict between C1 and C2 over S1. In CDMD, S1 and V1 are both flat, so they cannot be told apart. In C2 only V1 is flat, so S1 falls with M1. The disagreement concerns sensorimotor cortex, and its cause is unknown. Candidates are the different time windows, pulse durations (8 against 5 ms), echo times (77 against 66 ms) and CDMD's larger scan error.

Visual cortex also drives much of the agreement between datasets. Rank correlations at b = 5000 fall from 0.57–0.62 to 0.38–0.47 without it (R4).

**The contrast is not a static difference in disguise.** At b = 5000, visual cortex and the rest of cortex start about 2% apart at 15 ms and are about 13% apart at 45 ms (R1). A single diffusion time would give a different answer depending on which one was chosen.

### 4.2 What could keep visual signal high?

| Explanation | For | Against | Distinguishing evidence |
|---|---|---|---|
| **Slower exchange**: more myelinated or less permeable neurites | Visual cortex keeps more signal at high b and long times | S1, M1 and A1 are as myelinated but not consistently flat | Effect follows myelin, not cell bodies, across layers |
| **Restriction in densely packed small cell bodies** (layer IV) | V1 is the extreme parcel | Contrast persists at b = 5000; layer IV unsupported in C3, though weakly tested | A step at the V1/V2 border; fading at high b |
| **White matter in the voxel** | V1 has the most | Explains 14–30% (R3); purer voxels increase the contrast | Sampling by cortical depth |
| **Very fast exchange**, already complete by 12 ms | Would also flatten T | Predicts *lower* high-b signal; the opposite is seen | Already disfavoured |
| **Instrument or position**: all visual parcels lie together at the back of the head | Location is shared | Seen on two systems with different protocols | V1 and V2 share position but not tissue |

The first two rows are hard to separate because myelin and restriction both push T in the same direction. **The sign of T alone cannot identify the mechanism.**

### 4.3 The myelin association should be downgraded

C3 followed its frozen rules, but its headline rests on a fragile base:

- The one supported result uses C2's b = 2500, 27–45 ms map, which failed C2's own reproducibility rule. At b = 5000 the same test does not reach the 0.01 threshold (`C3/stageB/b5000/C2_primary.csv:12`).
- **M1 and S1 rank 8th and 9th of 31 regions in T1w/T2w but only 13th and 10th for early flatness** (R4). A1, the most myelinated, contradicts the prediction in CDMD (`C3/stageB/C1_contrasts.csv:5`).
- T1w/T2w correlates −0.82 with the sensorimotor–association axis (`C3/derived/reference_corr_DKT.csv:11`). In simple rank correlations that axis fits the early response at least as well (−0.71 against 0.67, R4).

Cortical maps share very few independent patterns. Thickness, myelin, perfusion, gene expression and function all run along similar axes. **More map correlations will not identify a mechanism.** W2 shows the same problem: thickness, T1w/T2w, kurtosis and anisotropy all correlate with perfusion at 0.5–0.7. The way out is adjacent areas that differ sharply, or tissue in which the properties vary separately.

### 4.4 Strong across regions, absent between people

| Measure | Across regions | Between people, same region |
|---|---|---|
| T vs thickness (C1) | −0.75, −0.77 | +0.03, 0.00 |
| Thickness vs perfusion (W2) | −0.69 | −0.11, falling to −0.06 adjusted |
| `H` vs perfusion (W2) | −0.43 | +0.03 |

Region explains 39–43% of the variance in T, and the stable person-by-region part only 3–11% (`C1/tables/variance_components.csv:2,4,7,9`). For `H`, the W2 interval excludes more than about 0.5% of variance in personal perfusion patterns.

These measures seem to describe how the human cortex is laid out, not how one healthy adult differs from another. Low reliability contributes in C1. It is a weaker excuse in W2, where personal perfusion patterns repeat within a scan (split-half r = 0.64). **This removes the main motivation for more individual-difference studies in healthy adults using these measures.**

### 4.5 Head position links L1 to the rest of the campaign

Heads were 87.0, 92.8 and 89.9 mm above isocentre at the three scans (`L1/results/position_checks.json:8-12`). The MD response has the pattern expected from a field effect, not a tissue effect:

| Tissue (30 min) | MD change per 10 mm | ρ with shift |
|---|---|---|
| M1 cluster | −3.6% | −0.81 |
| Motor network | −3.2% | −0.78 |
| Superior white matter | −2.8% | −0.80 |
| Control cortex | −1.7% | −0.78 |
| Ventricular fluid | −1.6% | −0.75 |
| Hippocampus | −1.0% | −0.35 |

Source: `L1/results/position_checks.csv:3,9,21,39,117,129`. Superior tissue responds most and the hippocampus, near the centre, least. White matter and cortex at similar heights behave alike. The sign fits as well: away from the centre, real gradients are weaker than nominal, so MD is underestimated. A native-space check gives ρ = −0.81 and −0.89 (`L1/results/verify_position.json:4,16`).

**This does not overturn the whole paper.** Its headline concerns soma and neurite fractions, which depend less on position. The parietal and precuneus MD changes keep about half their size after adjustment, although those clusters were selected on the same data and the correction assumes a linear effect.

**The result most worth rescuing is hippocampal.** Between 30 min and 24 h, hippocampal MD rises 2.8%, almost independently of head shift (`L1/results/position_checks.csv:43`). It may still be fluid, time of day or selection: ventricular MD rises 1.6% over the same interval (`:133`).

**An unexpected opportunity.** T is largely protected from this artifact. An error that scales b equally at both diffusion times mostly cancels: a 10% error moves T by at most 0.008 (`C1/tables/results.json:2345-2364`), against regional differences of 0.03–0.08. T could therefore be a safer longitudinal measure than MD, provided gain drift is controlled by interleaving the diffusion times. No one has shown that T responds to learning, so this is a design idea and not a result.

---

## 5. Literature and novelty

**Visual cortex and time dependence: partly known, and disputed.**

- [Chan et al. 2025](https://doi.org/10.1162/imag_a_00544) used the NEXI exchange model on Connectome 2.0. They reported exchange times from 14.9 ms (frontal) to 33.5 ms (occipital), and described the cortical pattern as "akin to cortical myelination". They found no correlation with thickness. **This is the strongest novelty problem.**
- [Uhl et al. 2024](https://arxiv.org/abs/2307.09492) also found the longest exchange times in occipital cortex. [Mezzano et al. 2026](https://doi.org/10.1002/mrm.70507) reported long times in sensorimotor, occipital and temporal cortex **using CDMD, the C1 dataset**.
- [Uhl et al. 2026](https://doi.org/10.1162/IMAG.a.1380) analysed **the same people as C2** and reported the opposite emphasis: long exchange times in sensorimotor cortex but not clearly in visual cortex.

The last point is the opening. **In the same seven people, the fitted model singles out sensorimotor cortex, while the raw signal singles out visual cortex.** Model exchange time is not the same quantity as T, because neurite fraction and diffusivities also shape the signal. The mismatch is therefore not proof of a model error. It does question the common reading of these maps as maps of membrane permeability or myelin. I found no paper making this comparison, which is weak evidence of novelty.

**Time dependence in cortex generally** is established ([Lee et al. 2020](https://arxiv.org/abs/2001.06529), whose related conference abstract says regional time dependence of diffusivity did not survive correction; [Olesen et al. 2022](https://arxiv.org/abs/2108.09983) on exchange).

**Head position.** The mechanism is known. [Irfanoglu et al. 2019](https://cds.ismrm.org/protected/19MProceedings/PDFfiles/3398.html) showed that repositioning combined with gradient nonlinearity can create spurious longitudinal differences. [Rudrapatna et al. 2021](https://doi.org/10.1002/mrm.28464) addressed correction on ultra-strong gradients. What appears new is showing it at this size inside a published learning effect ([Griffa et al. 2026](https://doi.org/10.1371/journal.pbio.3003861)). That study had no no-learning group. Its methods were available to me mainly as an extracted summary, which mentions nonlinearity correction without saying whether b-values were corrected. This must be confirmed with the authors.

**Layer contrast in mice.** Oscillating-gradient studies already separate cerebellar layers ([Wu et al. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4198437/); [2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8063586/)). They probe short-time restriction. I did not find a matched-b test in the exchange regime.

**WAND.** W3 cites a preprint linking resting CMRO2 to soma surface area (Carriero et al. 2026). I could not open it. W3's related signal measures did not survive a spatial test.

---

## 6. Publication opportunities

**A. Ready after verification: none.**

### B1. Visual cortex resists the diffusion-time-dependent signal loss seen across human cortex

- **Question:** which areas change most with diffusion time, and do exchange-model maps describe that change?
- **Strongest claim today:** at matched b, visual cortex loses less signal than other cortex on two scanners, and voxel-level white-matter mixing explains only a minority of the V1–S1 difference.
- **Main evidence:** section 4.1; the 0.98 visit agreement of the early response; purer voxels strengthening the contrast.
- **Main rival:** something shared by the back of the head (coil, field, vessels), or intracortical myelin acting by dilution.
- **Novelty:** moderate. Occipital exchange times are already reported as long. The additions are a model-free test, replication, and the conflict with model maps in the same people.
- **Still needed:** a V1/V2 border test; cortical-depth sampling; the published model's predicted T compared with measured T; a frozen test in new people. The visual grouping was chosen after seeing both maps.
- **Figures:** (1) decay curves separating with time; (2) maps from both scanners; (3) every person's contrast; (4) the V1/V2 border profile; (5) measured T against model-predicted T.
- **What would undermine it:** no change at the V1/V2 border together with a smooth front-to-back trend, or failure when diffusion times are randomized.

### B2. How much of rapid learning-related diffusivity change is tissue?

- **Question:** does brain diffusivity change within an hour of motor learning once head position is accounted for?
- **Strongest claim today:** in this dataset, head displacement tracks most between-person variation in motor-network MD change (R² = 0.68 at 30 min, 0.81 at 24 h; `L1/results/position_checks.csv:3,5`), and tissues with no expected learning response behave the same way.
- **Main rival:** real global fluid shifts that coincide with position, such as time spent lying down.
- **Novelty:** the mechanism is known; its consequence for a plasticity claim is new.
- **Still needed:** the same slope in repeat scans without learning, its disappearance after voxelwise b-value correction, and contact with the original authors before any submission.
- **Figures:** (1) displacement by session; (2) MD change against displacement in motor cortex, white matter and fluid; (3) slope against distance from isocentre; (4) the no-learning dataset before and after correction; (5) what survives, with the hippocampus shown separately.
- **What would undermine it:** no position slope without learning.

The PI does not want methods papers. I would still pursue B2 because its subject is a biological claim, and because plans F2, F3 and F7 depend on the answer.

### C. Needs new experiments

**What sets cortical time dependence: membranes, myelin or cell bodies?** See direction 3 below.

### D. Interesting, no paper yet

- T1w/T2w against T: largely anticipated by Chan et al.
- Thin cortex has higher perfusion (r = −0.69; `W2/tables/A_regional.csv:13`): plausible, but needs surface-based thickness and multi-delay perfusion.
- The gamma null: a clean result that belongs in a supplement or a data note.
- Hippocampal MD rebound: a hypothesis for a controlled study.

---

## 7. Future research

### Direction 1. Does the visual effect follow cortical architecture? (existing data)

V1 and V2 touch. They share coil sensitivity, scan order and head position, but differ sharply in layer IV and in the myelinated stria of Gennari.

| Outcome at the V1/V2 border | Interpretation |
|---|---|
| Step in T, sharpest at V1 | Local architecture matters. Myelin and cell bodies remain to be separated |
| Smooth change from back to front | Position or large-scale gradient; B1 loses its biological claim |
| Flat across all visual areas | A property of visual cortex generally, not of V1's layer IV |
| Too noisy at 2 mm | Inconclusive; needs higher resolution, not more modelling |

It needs CDMD, ds008771 and a published V1 atlas. A freshly frozen plan is essential, because both datasets are now exposed.

### Direction 2. Does head position alone change MD? (existing data)

[MICRA](https://pmc.ncbi.nlm.nih.gov/articles/PMC7779421/) has six people scanned five times within two weeks on a 300 mT/m system, with a 24 ms gradient separation and shells close to those in L1. Its authors describe tracking b-values through nonlinearity and motion.

- **Slope present, and removed by correction:** the L1 mechanism is confirmed.
- **Slope present, but not removed:** position matters for another reason.
- **No slope despite several millimetres of movement:** L1's correlation reflects something physiological, which would be more interesting.
- **Too little movement:** ambiguous. The CDMD rescans offer a second attempt.

Access terms for the raw, uncorrected data need checking.

### Direction 3. Separating myelin from cell bodies at 9.4 T (highest long-term value)

In human cortex the candidate causes vary together. In mouse tissue they do not:

| Tissue | Cell bodies | Myelin | If myelin slows exchange | If cell bodies restrict water |
|---|---|---|---|---|
| Cerebellar molecular layer | Few | Low | Largest signal loss | Largest signal loss |
| Dentate granule cell layer | Dense | Low | **Large loss** | **Small loss, or a gain at low b** |
| White matter | Few | High | **Small loss** | **Large loss** |
| Cerebellar granular layer | Dense | Moderate | Intermediate | Small loss |

The bold cells are the test: the two hypotheses predict opposite orderings, which cortical maps cannot offer.

- **Design:** matched b, identical directions, randomized diffusion times from about 8 to 50 ms, several b-values, then histology for myelin and cell density in the same animals.
- **Second stage, only if layers differ:** a myelin-deficient or demyelinated mouse. I would not start there, as C3 proposes. Mouse cortex has little myelin, and mutants change more than myelin.
- **Risks:** thin layers, and fixation, which alters time dependence (Wu et al. 2014). An in vivo cerebellar anchor is needed.
- **Positive:** a mechanism for human maps. **Negative:** if layers do not differ, time dependence is not mainly set by either property, and exchange-based readings of human maps lose support. **Ambiguous:** both effects contribute, seen as an ordering that changes with b.

### Direction 4. Learning, done so that it can be interpreted (human 3 T, conditional)

Only after direction 2. Required: a no-learning group, fixed head height, interleaved diffusion times, repeat baselines, and a prespecified hippocampal outcome. The question is whether tissue change outlasts behaviour, as in F2.

### Earlier prospects (2026-12-22 ruling)

| Prospect | View |
|---|---|
| F1 cellular architecture, 9.4 T | **Advance**, redesigned as direction 3 |
| F2 learning, F3 water redistribution, F7 brain-volume change | **Defer** until position effects are resolved. F3 is also the main rival explanation in L1 |
| F4 swelling and recovery | **Keep as a second 9.4 T project.** It perturbs tissue directly, which this campaign shows is needed |
| F5 glioma, F6 comparative | No new evidence for or against |
| Metabolic–microstructural coupling (F8) | **Deprioritize** in healthy adults |

---

## 8. Ranking and recommendations

| Direction | Significance | Novelty | Evidence now | Separates explanations | Feasibility | Publication |
|---|---|---|---|---|---|---|
| 1. Visual cortex, V1/V2 | High if architectural | Moderate | Strong contrast, cause open | Good | High | Good |
| 2. Position vs learning | High for the field | Moderate | Strong, one dataset | Very good | High | Good, short paper |
| 3. Layers at 9.4 T | Highest | Good | Indirect | **Best** | Moderate | High if clear |
| 4. Controlled learning study | High | Moderate | Weak | Good if controlled | Low now | Uncertain |
| T1w/T2w map confirmation | Moderate | Low | Moderate | Poor | High | Limited |
| `H` vs function or metabolism | High in principle | Moderate | Null | Poor | High | Low |

**Main tradeoff.** Direction 2 is the fastest and most certain, but teaches little about tissue. Direction 3 teaches most, but could fail technically. Direction 1 lies between them and decides whether the human observation deserves a mechanism study. If no V1/V2 step appears, direction 3 still stands as basic biology but loses its human anchor.

**Answers to the brief**

- **Strongest discovery:** the head-position dependence of apparent learning-related MD change. Among findings about tissue, the visual-cortex effect.
- **Most interesting unresolved observation:** why visual cortex holds its signal while similarly myelinated sensorimotor cortex does so on one scanner only, and why the exchange model in the same people highlights the opposite region.
- **Most promising immediate direction:** the visual-cortex question (direction 1), with direction 2 run first as a short gate.
- **Highest-value longer-term experiment:** layered tissue at 9.4 T (direction 3).

| Study | Recommendation |
|---|---|
| C1, C2 | **Advance together**, refocused on visual cortex. Drop the "is S1 like V1 or M1" question; it depends on the dataset |
| C3 | **Revise.** Stop whole-cortex map matching; test borders and layers |
| W1 | **Abandon** for `H`; keep the gamma data |
| W2 | **Abandon** for `H`; **defer** the thickness–perfusion lead |
| W3 | **Defer** until evoked CMRO2 is shown to be repeatable |
| L1 | **Revise.** Abandon the retention hypothesis in this dataset; **advance** the position question |

**If I ran this program**, I would drop the idea that one microstructural measure links exchange, metabolism and function. The campaign offers no support for it. I would ask a narrower question: what physically makes some gray matter change with diffusion time and other gray matter not? Visual cortex provides the human contrast, and layered mouse tissue provides the test.

---

## 9. Checks, limits and sources

**My calculations (stored tables only; no images opened, no models fitted; scripts not saved in the repository)**

| | What was computed | Inputs |
|---|---|---|
| R1 | Visual and sensorimotor means minus the mean of all other eligible parcels, per person | `C1/tables/parcel_session_T.csv`; `C2/outputs/parcel_signal_long.csv` |
| R2 | Mean within-parcel correlation of T with thickness, against the value implied by the regional slope; jackknife over people | `C1/tables/parcel_session_T.csv` |
| R3 | Predicted V1 change (12→45 ms, b = 2500) if V1 had S1's gray matter and its own tissue fractions. White-matter signal was varied from 0.2 to 0.5 and assumed constant in time. Predicted −0.075 to −0.086; observed −0.030; S1 −0.094 | `C2/outputs/parcel_signal_long.csv`, `C2/outputs/parcel_timing_long.csv` |
| R4 | Spearman correlations and ranks between timing and reference maps, with and without visual parcels | as R1, plus `C1/tables/parcel_group_map.csv`, `C3/derived/parcels_DKT.csv` |
| R5 | Mean shift × slope + remainder reproduces the raw 30 min motor MD change (−1.85 − 1.08 = −2.93%) | `L1/results/position_checks.csv:3` |

C2 values in R1, R3 and R4 are differences of parcel medians. C2 reports medians of voxel differences, so numbers differ slightly. R4 uses all 58 shared parcel names, without C3's overlap filter.

**Dependence.** C3 reuses C1 and C2 and adds no independent people. W1–W3 share participants and preprocessing. C2's participants were already published. C1 and C2 are the only independent pair supporting the visual-cortex result.

**Not verified.** I did not re-run any study's pipeline. The Carriero 2026 preprint and Uhl et al.'s clinical-scanner paper could not be opened. Griffa 2026 and MICRA were read partly through an extracted summary. Chan 2025, Uhl 2024, Uhl 2026 and Mezzano 2026 were read in the relevant passages of the repository copies. Lee 2020, Olesen 2022, Rudrapatna 2021 and both Wu papers were checked only through search results or abstracts. The other reviewer's output was not opened.
