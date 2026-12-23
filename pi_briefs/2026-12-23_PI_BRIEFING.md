# Why does visual cortex lose less diffusion signal as time passes?

**PI briefing · 23 December 2026 · Custom_MADI brain microarchitecture campaign**

Across two human datasets, visual cortex retains more signal than much of the rest of cortex when we give water more time to move. In the clearest example, the visual and motor regions differ markedly in **how much** signal they lose. They look surprisingly similar in **when** they lose it.

That distinction should drive the next paper. We may be seeing differences in the amount of water that contributes to a changing signal. We have yet to establish whether water moves between environments at different rates in those areas.

I recommend one cortical investigation, a separate check on head position in the learning study, and no further pursuit of the current high-weighting predictor for brain function. All new findings remain exploratory, or Class 2. None is ready for a specific biological claim in print.

## How to read the signal

Imagine two regions containing water in cell bodies, fine branches, spaces between cells and bundles of fibres. A diffusion magnetic resonance imaging (MRI) scan uses magnetic gradients to make the measured signal sensitive to water motion. The more the water molecules spread along the measurement direction, the more their contributions tend to cancel.

We can change two things. The **diffusion weighting**, called b, sets the strength of that sensitivity. The **diffusion time** sets the interval over which the measurement probes motion. In the cortical studies we compare different intervals at the same nominal weighting. We divide each signal by a reference acquired without strong diffusion weighting. A 5% loss means the normalized signal at the longer interval is 95% of the earlier one. It says nothing directly about the percentage of water that crossed a membrane.

Why would time matter at fixed weighting? Water in open and confined environments contributes differently. If water samples more of those environments during the longer measurement, their differences can become less visible and the strongly weighted signal can fall. If water encounters barriers that limit how far it spreads, the signal can rise instead. Both processes can be present. A shallow change can arise because very little changes, or because two changes oppose each other.

There is another possibility. Suppose much of the measured signal comes from fibres whose signal barely changes over this interval. The rest comes from tissue with a larger response. A region containing more of the stable component will show a smaller change even if the responding tissue behaves identically in both areas. Those fibres might lie inside the cortex. They could also be in white matter just underneath it, blurred into the measurement.

That is why a map that repeats beautifully can still mislead us. The same fold and the same gray–white boundary will be there on the second scan.

## What the human scans tell us

### The strongest clue comes from the first part of the curve

The Connectome 2.0 study, C2, measured seven people twice. It sampled short intervals that are hard to reach on an ordinary clinical scanner. Consider three anatomical regions near primary visual, touch and movement cortex. Each is a rough anatomical stand-in for a functional area.

At a diffusion weighting of 2,500 s/mm², the following percentages come from the saved average rates of signal change. Each column measures the loss relative to the start of that interval.

| Cortical region | From 12 to 27 milliseconds | From 27 to 45 milliseconds |
|---|---:|---:|
| Visual | 2.3% | 0.7% |
| Somatosensory, associated with touch | 7.1% | 2.0% |
| Motor | 7.4% | 1.7% |

Motor cortex loses roughly three times as much signal as visual cortex in the first interval. Yet when we express the early change as a share of the total change on the logarithmic scale used in the study, the figures are about **78%, 78% and 81%**, respectively. The regions could be tracing a similar time course at different amplitudes.

This is a clue from group averages. We have no uncertainty interval for the comparison of those shares. The late visual change is small enough that its uncertainty includes zero. The next test should ask whether one common curve, scaled up or down and mixed with a stable contribution, can describe the measurements within useful precision. If it can, the first biological question becomes which tissue contributes to each part of the signal. If the curves bend differently even after careful controls, then local differences in barriers, connections or exchange become more compelling.

The early spatial pattern repeated very well across the two visits. Depending on how we summarized the small volume elements within each region, the agreement between group maps was about 0.97 or 0.98 on a correlation scale where 1 means a perfect match. There is a catch. All participants experienced the same acquisition order. A regional effect that changes as the scanner or participant settles can repeat along with the anatomy.

### The original test was harder to reproduce

We started with a specific biological idea. Touch cortex shares some features of cellular layering with visual cortex, yet sits beside motor cortex. Which does its diffusion response resemble?

In C1, the first human dataset, the investigators compared 19 and 49 milliseconds in 14 people. They estimated signal at common weightings because the scanner had sampled different strengths at each time. Comparing two sets of directions from the same scan put touch closer to motor. Seven participants had another scan. Each scan considered separately gave the same answer. **When one scan had to predict the separation in the other, the result disappeared.**

An example explains how that can happen. Suppose visual cortex reads unusually high on one visit and unusually low on the next. Both halves of either visit agree that visual cortex is far from touch cortex. They disagree about which way. A test that requires the direction to carry across visits exposes the problem. In these data changes in underlying white matter tracked those in cortex, making a shared measurement effect plausible.

C2 did find touch closer to motor in the later interval at the stronger of the two planned weightings. The weaker weighting missed the study's threshold. The planned whole-cortex late maps also fell short of their required agreement of 0.70 at both weightings.

There is evidence of a useful late signal outside the hardest places to image. When the investigators omitted seven regions they had flagged in advance as vulnerable to measurement errors, agreement rose above 0.93 at both weightings. That helps locate the problem while leaving the original whole-cortex test unsuccessful. The especially promising early result came from a secondary analysis. It deserves its own test.

### A broader observation survives those disappointments

Instead of asking which of three small areas resembles which, compare four visual regions together against the remaining eligible cortex, setting the motor and touch regions aside. At the stronger weighting of 5,000 s/mm², visual regions retained relatively more signal in all 14 people in C1 and all seven in C2. The same direction appeared in the seven C1 repeats. Those repeats belong to the original group.

This comparison was chosen after the maps were visible. The consistency makes it a good prediction to freeze for new people. It does not give us 21 independent confirmations of a prediction made in advance. And it matters what we compare visual cortex with. In the first dataset, the motor and touch regions sometimes showed as much relative preservation as visual cortex. The evidence supports a broad regional pattern more strongly than a unique property of primary visual cortex.

### What anatomy adds

C3 compared these same scans with reference maps of cellular layering, staining, a structural MRI ratio sensitive to myelin, and the way brain regions connect functionally. Myelin is the insulating material around many nerve fibres. Areas with a higher structural ratio tended to lose less diffusion signal.

At the lower weighting, the association met the study's strict statistical rule in Connectome 2.0 and its weaker transfer rule in the other dataset. That is useful evidence of an anatomical relationship. It falls short of identifying myelin. The ratio also varies with other tissue properties. Thickness, location and functional organization change together across much of the brain. When the investigators asked which explanation consistently beat the others, none did.

Removing voxels more likely to include white matter strengthened one key visual difference. Statistically accounting for tissue composition greatly weakened it. Both outcomes make sense. Removing voxels also changes the depth sampled. Statistical adjustment can subtract genuine biological structure along with contamination. We need measurements that let us separate the two.

## Why the other studies belong outside this paper

**Brain function and energy use.** The Welsh Advanced Neuroimaging Database studies asked whether diffusion could predict the frequency of visual brain rhythms, resting blood supply and the oxygen response to visual stimulation. Their shared preparation, W0, revealed an important limitation. These studies compared two gradient strengths. They could not isolate the effect of waiting longer. At the stronger weighting, even noise alone could produce a large fraction of the measured signal magnitude.

- **W1** found a clear visual rhythm in many participants. Among 97 with the full measurement set, adding the diffusion ratio made predictions of rhythm frequency slightly worse in people left out of training. I would end this predictor's use for that purpose.
- **W2** found an apparent relationship with resting blood flow across regions in 112 people. Its direction changed after accounting for noise. It provided essentially no help predicting individual departures from the usual regional pattern. A separate observation that thinner cortex appeared to receive more blood per unit of tissue is worth remembering. Thickness also influences the correction used to estimate flow.
- **W3** compared oxygen use during visual stimulation with rest in 25 people. In the anatomical visual region, oxygen use rose less than 1% while the comparison cortex fell almost 4%. Selecting the most blood-flow-responsive tissue gave a much larger increase, about 12%. The visual scan always came second. We need to distinguish location and time effects before interpreting differences between people.

Fifteen people contributed to all three analyses. All three inherit the same diffusion measurement problems. These results give us good reason to stop using this ratio for the proposed predictions. Whether a reliable timing response relates to neural function remains open.

**Learning and head position.** The motor-learning study, L1, asked whether a modeled change in the fraction of signal attributed to nerve-cell processes helped predict next-day tapping performance. In 27 people, prediction error increased by about 4% when that measurement was added. The experiment did not test whether a hidden memory persists after behavior returns to baseline.

The unexpected result was more important. In 26 people with complete signal checks, a landmark at the top of the head shifted by nearly 6 mm on average between baseline and the scan half an hour later. The farther it shifted, the more apparent water mobility tended to fall in motor cortex. A similar relationship appeared in white matter and fluid spaces.

A gradient can have a slightly different strength at different places in the scanner. Moving the head can therefore make unchanged tissue appear to change. The investigators who published the original study report applying a gradient correction. We need to establish exactly how that correction handled local diffusion weighting after repositioning. Time lying down could also change fluid distribution. One adjustment left a motor-specific difference, while another made it uncertain. **We cannot say how much was plasticity.** This is an independent scientific problem worth keeping.

## The paper I would develop

**Working title — Does visual cortex differ in how much diffusion signal changes, or how quickly it changes?**

Chan and colleagues have already shown regional signal differences and reported longer fitted exchange times in occipital cortex. Uhl and colleagues have mapped exchange in these same Connectome participants and compared exchange with myelin-sensitive measurements in other work. Another map resembling myelin would add little.

Our contribution would be to show where the observed signal differs, separate response size from time course, and establish which part survives measurements designed to expose tissue mixing and scanner effects. A published model might reproduce the visual curve without assigning visual cortex the longest exchange time. Comparing the signal it predicts with the signal actually measured would resolve that apparent puzzle more directly than comparing two colored maps.

I would build the argument around four figures. The first two can use the existing observations. The last two require validation.

1. **The curves.** Show visual, touch and motor signal at the measured intervals, then show how much of the change happens early. Include individual visits so a group average cannot hide a reversal.
2. **The geography.** Show both cohorts, each person's broad visual comparison, and the original three-area test that failed across visits. Let readers see exactly which claim travels.
3. **The anatomical challenge.** Compare the middle of the cortical ribbon with its boundaries, neighboring white matter and nearby nonvisual cortex. Show what happens when higher-resolution data are deliberately blurred.
4. **The decisive prediction.** Use one visit to predict a second. Show whether a common curve scaled for each region succeeds and whether reversing acquisition order changes the conclusion. Include uncertainty large enough to show when the test cannot decide.

## What is settled and what remains open

**Settled in the earlier audited work**

- The two historical fitting approaches could repeat within themselves while reversing how they ranked people. The proposed explanation based on tissue packing did not hold robustly across the planned checks.
- The new regional observations answer a different question. They do not repair that ranking problem or establish a correct exchange rate for individuals.

**Still open in this exploratory campaign**

- Does the visual advantage persist in fresh participants when timing order and scanner position change?
- Does a single time course suffice, or do regions have measurably different shapes? A noisy comparison cannot establish that the curves are equivalent.
- Does the response follow tissue composition inside the cortex, or how much neighboring tissue enters each measurement? A higher-resolution comparison tied to independent anatomy can decide more than another atlas correlation.

## Sources for the decisions

The [technical reconciliation](../analysis/reconciliation/brain_microarchitecture_2026-12/final_reconciliation.md) contains the calculations, original table and code locations, and links to the primary publications. Sections 2–4 cover the cortical evidence, section 5 the functional studies, section 6 learning, and sections 7–9 the competing interpretations and research choices. The [decision record](../research_decision_record.md) distinguishes earlier accepted results from the exploratory campaign and future prospects.

## Three decisions for the PI

### 1. Which question should lead the next paper?

**Choose the cortical time course.** First lock the broad visual comparison, a nearby posterior control and one consistent way to summarize the signal. Ask whether a second visit is better predicted with timing information than with anatomy and a single diffusion time alone. Stop the biological claim if the result follows the chosen boundary or disappears on matched measurements. Require independent participants before presenting it as a discovery.

Prefer the learning question only if the original correction history and suitable no-training comparison scans become available and the cortical effect fails these checks. Keep the current rhythm and perfusion predictors closed. Defer the oxygen question until the response itself repeats.

### 2. Which scanner experiment is worth developing?

**Give the 9.4 tesla small-animal experiment first scientific priority.** Compare adjacent cerebellar layers with very different densities of cell bodies. Measure myelin, cell packing and branching processes directly in the same tissue. Then ask whether the relationship predicts a second comparison in the hippocampus. Deliberately blur the images. If the effect appears only after blurring, investigate tissue boundaries. If one anatomical feature predicts across structures, that feature earns a targeted biological experiment.

Override this choice if the layers cannot be resolved or the tissue measurements cannot distinguish the competing explanations. Fixed tissue can answer questions about geometry. A living-tissue comparison is needed before transferring the timing interpretation to people.

### 3. What should the human 3 tesla scanner be used for?

**Check which timings are actually achievable first.** The short interval that produced the clearest human result requires unusually strong gradients. If a useful comparison is possible, repeat it in people with the order reversed and head position controlled. A later interval can validate the later finding only.

If the available interval is too insensitive, use the scanner to separate position from time spent lying down. Move a stable test object through the same positions first. Then compare repositioned and stationary intervals in people without training. A change shared with the test object points toward instrumentation. A change in stationary people alone would justify studying physiology. Hold a new learning study until that distinction is clear.

**Suggested sign-off for planning**

- [ ] Prioritize cortical response size and time course. Retain head position as the independent alternative.
- [ ] Develop the 9.4 tesla anatomy comparison subject to resolution and tissue measurements.
- [ ] Assess 3 tesla timing feasibility, with controlled repositioning as the fallback.

If these choices remain undecided, the campaign stays on hold. The next product after planning approval would be a validation plan with explicit stopping rules. New analysis, participant access and scanning require separate authorization.
