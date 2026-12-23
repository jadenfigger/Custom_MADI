# Why does visual cortex lose so little diffusion signal?

**PI briefing · 23 December 2026 · Independent assessment**

Across two human datasets, visual cortex retained more of its diffusion-weighted signal than much of the rest of cortex as we gave water longer to move. In the dataset with the best view of the early change, a visual region lost roughly a third as much signal as the regions associated with touch and movement. The observation concerns **how much signal changes**. We still do not know whether water exchanges more slowly there.

I would build the paper around what carries this unusually stable signal. The strongest alternative is a separate finding about how much apparent change after motor practice follows head position. Neither is ready for a biological claim. The entire campaign remains exploratory, Class 2. I would first test whether a difference in tissue proportions can explain the visual effect.

## What the scanner is telling us

In diffusion magnetic resonance imaging (MRI), we can use a pair of gradient pulses. The first labels water by position. The second tries to undo that label. Water that has moved between them leaves the spins less well aligned, reducing the echo we measure. We average across gradient directions and compare the echo with a reference acquired without diffusion weighting.

The **b-value** describes how strongly the measurement penalizes motion. We can move the pulses farther apart and reduce their strength to keep b constant. In an ideal liquid with constant diffusivity, that would leave the signal unchanged. In brain tissue, water encounters membranes, narrow processes and branches. The distance and time over which we observe motion now matter.

Two effects can pull in opposite directions. Water confined inside a small space can appear less mobile as we wait, preserving signal. Water moving between relatively slow and fast environments can reduce the contribution of the slow water that survives strong diffusion weighting. Even movement between a dendrite and its spines can change the signal without crossing a membrane.

This distinction matters for MADI, our project to infer tissue properties from simulated water motion. A region with many fibres that contribute a fairly stable echo could show little overall change even if the water in its other environments behaves just as it does elsewhere. Fitting an exchange time to that echo introduces assumptions about which environments are present. A repeatable fit can still rank people differently when the acquisition changes. The earlier project already encountered that problem. This campaign asks what we can learn from the echoes themselves.

## Where the visual region stands apart

The Connectome 2.0 study measured seven people twice, with several pulse separations at exactly the same b-value. We can follow the response from 12 to 27 milliseconds and then from 27 to 45. The regions below are anatomical approximations to primary visual, touch and movement cortex. They were drawn from folds of the brain, without mapping the exact functional boundaries in each person.

At b = 2,500 s/mm², these are the percentages of signal lost relative to the beginning of each interval. They come from differences between typical regional log signals, averaged across hemispheres, visits and people.

| Region | First 15 milliseconds, 12 to 27 | Next 18 milliseconds, 27 to 45 |
|---|---:|---:|
| Visual | 2.32% | 0.68% |
| Touch | 7.13% | 2.01% |
| Movement | 7.37% | 1.74% |

The first interval is shorter, yet the signal changes much more. The later visual estimate is uncertain enough to include no change. Starting at 27 milliseconds misses most of the separation. That matters for how we interpret previous studies and for what the local human scanner could usefully test.

**The strongest clue comes from looking at where the three curves start.** Express the early echo in units where the unweighted signal is 100. Touch starts at about 16.4, visual at 17.0 and movement at 18.4. Over the first interval they lose about 1.17, 0.39 and 1.36 units respectively. These are absolute changes on the reference scale. The table above expresses each loss relative to the much smaller echo left after diffusion weighting. The two summaries average people at different stages, so the percentages agree only approximately with these ratios.

Suppose every region contained the same two kinds of signal, in different proportions. One kind might change little and the other might fall rapidly. If the visual region starts between the other two, its mix must be intermediate. Its absolute loss should then also be intermediate. Instead, it loses the least.

This is the observation I would put at the center of the next analysis. The current summaries combine medians, logarithms and averages across people. Those operations can break the simple mixing prediction even when it holds within each person. **The simple mixture remains a live explanation.** Use ordinary signal averages in the same tissue at each time, test each person separately and use repeat measurements to keep error in the starting signal from creating a spurious relationship.

If the simple mixture fails, a region could still have a different amount of time-sensitive water sitting on a different background. We can test that more flexible explanation by asking whether the same fraction of the total response occurs early. In the original curves, about four fifths of the log-signal fall happens early in all three regions. Changing how the unweighted references are combined moves the visual fraction from 78% to 54%, while the others stay near three quarters. Dividing by a small total change makes the answer fragile. Even genuinely different curves could arise from mixing populations with different fixed responses. Three observations do not identify a local exchange rate.

## How far the result travels

In the older Comprehensive Diffusion MRI Dataset (CDMD), we used 14 eligible people and seven repeat scans. This acquisition samples 19 and 49 milliseconds. Its diffusion weightings differ between the two times, so the analysis estimates a common b-value between measured points. This is a useful independent comparison with a different vulnerability. It cannot tell us exactly what happened before 27 milliseconds.

At b = 5,000, a group of four visual regions retained relatively more signal than the rest of cortex in all 14 people and all seven people in Connectome 2.0. The comparison leaves movement and touch regions out of the reference. We chose that grouping after seeing the maps. The consistency deserves attention, and the choice needs testing in new people. In CDMD, touch and movement regions sometimes retained just as much signal as visual cortex. The size of the difference between these territories does not travel nearly as well as the broader visual pattern. At this strong weighting, residual scanner noise can also look like surviving signal. I would lead with the cleaner early measurement at 2,500.

The original question was whether touch cortex behaves more like visual or movement cortex. Two results explain why I would retire that as the headline.

* In CDMD, splitting the directions within a scan put touch cortex much closer to movement cortex. Both halves shared the same scan conditions. Comparing independent visits removed that evidence, even though each visit looked persuasive on its own. Nearby regions can share a smooth measurement error.
* In Connectome 2.0, all seven favored movement cortex in the planned high-weighting comparison across visits. The full cortical maps nevertheless missed their preselected repeatability target. On a scale where perfect agreement is one, the visit maps correlated about 0.58 and 0.61 at the two weightings, below the required 0.70. Leaving out seven areas flagged in advance as difficult to image raised agreement above 0.93 in both cases. That locates much of the instability. The original whole-cortex test still failed.

The early map looked much better, with group visit agreement around 0.97 using the same regional summary as the curves. This was a follow-up. Both scans ran from long to short separations in the same order. Anything that changes systematically over a scan could repeat too. And people can share the same map of cortical areas even when we cannot reliably tell which person has the largest response in one area.

## Does the pattern follow myelin?

A third investigation compared the two sets of timing maps with independent reference maps of cortical anatomy and function. It asked whether the match exceeded what one would expect from two smooth maps, even after accounting for thickness, folding and conventional diffusion measurements.

The most transferable association was with the ratio of two structural magnetic resonance images, T1-weighted and T2-weighted. Myelin is the insulation around many nerve fibres. Regions high on this myelin-sensitive measure tended to lose less diffusion signal. At b = 2,500, the association passed both stringent spatial tests in Connectome 2.0 and the planned weaker transfer requirement in CDMD. That is useful anatomical evidence. This comparison reuses the same people and echoes. It adds anatomical context without adding another cohort.

Three reasons keep me from calling this a myelin result. The reference ratio also reflects other properties of tissue and the scanner. The competing cell-body measures come from a single donor and capture staining or layer thickness imperfectly. And the visual, touch and movement territories are all relatively rich in myelin, yet their early responses separate widely.

The visual ribbon is also thin. One small volume sampled by the scanner, called a voxel, can contain both cortex and underlying white matter, which in CDMD loses little signal. Selecting voxels richer in gray matter actually increases the visual difference. That challenges the simplest contamination explanation. But it also selects different depths and folds. Adjusting statistically for anatomy greatly reduces one later contrast and could remove the very biology we seek.

I would compare samples on opposite sides of an independently located boundary between the first two visual areas. They share much of the same scanner environment. A change concentrated at the true boundary, away from white matter and absent at nearby artificial boundaries, would favor local architecture. A broad effect spanning both areas could still be visual biology. If the image is too blurred to resolve the boundary, the test has no answer.

## The paper I would want to read

**Can the starting signal predict where human cortex loses the most signal as diffusion time increases?**

Chan and colleagues have already shown regional diffusion curves and a resemblance between fitted exchange maps and cortical myelination. Uhl and colleagues analyzed the same Connectome 2.0 participants. Their full model highlighted long exchange times in movement and touch cortex more clearly than in visual cortex. That is intriguing, but a fitted time and a measured signal loss are different quantities. A model can predict the visual curve correctly through its other parameters. We should compare the echoes it predicts with the measured echoes in the same tissue before alleging a discrepancy.

A practical test would use one visit to predict the other. Give one prediction the starting echo and the anatomy. Give the second an additional diffusion time. Give the first an equally precise repeat at the starting time so that both have the same measurement budget. If timing improves the prediction in regions left out of the analysis, it adds information worth acquiring.

I would tell the story in five figures.

1. **Where the curves separate.** Show the actual sampling times, acquisition order, starting echoes and losses for all three regions. Include every person's early contrast.
2. **What repeats.** Put both acquisitions and repeat visits side by side. Show the recurring broad visual effect and the unstable touch comparison together.
3. **Can one tissue proportion explain the result?** Plot starting signal against absolute loss. Show each person's three regions, then ask separately whether scaling the response makes the curves agree. Show how that answer depends on the reference.
4. **Where in the cortex does it arise?** Test the true and artificial borders, distance from white matter and deliberate blurring of higher-resolution signals. Include a prediction from the published model if available.
5. **Does the prediction survive a new acquisition?** Reverse or interleave the order, repeat the same directions and reserve additional times for a genuine prediction. Show the original forecast alongside the result, including failures.

The existing figures give us much of the first two and a starting point for the third. The prospective illustrations show what competing explanations could look like. They supply no new observations. I would wait for real validation before submitting the biological story.

## Why the other studies change the priorities

**Brain function and energy use.** The Welsh Advanced Neuroimaging Database (WAND) let us compare diffusion with visual brain rhythms, resting blood flow and oxygen use during stimulation. Its usable diffusion measure compares two strengths at one timing. It cannot measure the early response above. Fifteen people contributed to all three analyses. The same very weak high-weighting echoes enter all three and are strongly affected by noise.

Among 97 people with clear visual rhythms and the required scans, the diffusion measure added no useful prediction of peak frequency. In 112 people, regional blood flow seemed related to diffusion, but the association changed sign under noise correction. After removing differences common to each person and each region, the remaining correlation was only 0.03. The oxygen analysis had 25 usable people and an imprecise response. Most of the apparent visual advantage during stimulation came from a fall in the comparison cortex. That leaves the biology open. I would stop pursuing this diffusion measure as a general predictor. None of these results tests whether cortical timing predicts function.

**Motor learning.** A separate study estimated how much of the echo came from the long branches of nerve cells. Could a change in that fraction in motor cortex relative to a comparison region half an hour after practice help predict next-day tapping speed? Among 27 people, we predicted next-day performance using only their final training speed and accuracy. Adding the imaging measurement increased the squared prediction error by about 4%. That result says little about whether the brain changed.

The unexpected observation came from checking head position. In 26 people, a landmark near the top of the head shifted about 5.8 mm on average. Those who shifted farther showed larger falls in apparent water mobility in motor cortex. White matter and ventricular fluid showed similar relationships. Moving tissue through a spatially varying gradient field can change the actual diffusion weighting. A change in weighting can mimic a change in mobility.

The original investigators describe a gradient correction. We need to establish whether it also accounted for the local weighting after each move. A simple adjustment leaves a motor-specific fall. Accounting for pitch and two directions of displacement in a smaller subset makes that remainder uncertain. Time spent lying down, genuine fluid shifts and learning could coexist. This is a strong reason to investigate the attribution, with insufficient evidence to dismiss the published biology.

## What would settle the important questions?

**The most informative tissue experiment would be at 9.4 tesla (T).** In mice, compare densely packed cell layers with nearby layers rich in branching processes in the cerebellum and hippocampus. Choose comparisons where measured fibre content and cell packing make different predictions. Measure both in the same tissue by microscopy. Check that the image genuinely separates the layers before interpreting it.

If the flatter response follows fibre content at similar cell packing, prioritize a fibre contribution. If densely packed, lightly myelinated tissue also retains signal, investigate the role of cell geometry. If the pattern appears mainly after blurring the images, prioritize mixing across boundaries. If the stains always vary together, that preparation cannot decide the question. I would resolve this before considering a genetically altered animal.

**The best local human study depends on the gradients.** Reproducing the early measurement with the same pulse width requires about 368 millitesla per metre even under ideal assumptions. The local 3 T system's usable limit remains unverified. A longer interval could be valuable, but it would miss the particular early observation we need to verify.

If the window is out of reach, seek a strong-gradient collaborator for the cortical study. Locally, first move a stable test object through the planned positions to check the predicted field effect. Then compare staying still with moving and returning to the starting position, with the same elapsed time and no learning. A change that reverses with position and matches the measured field implicates the acquisition. A change that develops while the head stays still, after instrument drift is excluded, points toward physiology. Only then compare learning a sequence with making the same movements without learning it. A dependable excess after learning would justify asking whether tissue change persists after performance returns to baseline.

## What is settled and what remains open

* **The earlier audit established** that the order of fitted rates across people could reverse between acquisition and analysis choices. The proposed explanation based on packing did not survive the full set of checks. A group map of brain regions cannot answer that question about individuals.
* **This campaign leaves open** whether the visual response follows the tissue when we change order and position, whether it adds information beyond the starting echo, and whether it arises inside the cortical ribbon. Those questions set the publication standard.

## Evidence guide

The [independent technical reconciliation](../analysis/reconciliation/brain_microarchitecture_2026-12/final_reconciliation_2.md) gives the numerical checks, competing literature and recommendations by investigation. Sections 2–5 cover cortex, 6 covers WAND, 7 covers learning and 8–9 cover publication and experiments. The [observed figures](../analysis/2026-12-23_cortical_timing_figures/FIGURES.md) and [hypothetical examples](../analysis/2026-12-23_prospective_cortical_figures/FIGURES.md) are separate. The closest direct comparisons are [Chan’s regional curves](https://doi.org/10.1162/imag_a_00544), [Uhl’s exchange maps](https://doi.org/10.1162/IMAG.a.1380) and [Griffa’s motor-learning study](https://doi.org/10.1371/journal.pbio.3003861). The [decision record](../research_decision_record.md) remains unchanged.

## Three decisions for the PI

1. **Which paper should lead?** I recommend the visual response. First authorize a limited check of starting signal, absolute loss and the local anatomical comparison. If independent summaries erase the pattern or static measurements fully predict it, drop the claim that timing adds regional information. Keep the motor-learning question separate.
2. **Where should the most ambitious biological effort go?** I recommend assessing the 9.4 T tissue comparison first. Proceed to a study only if microscopy can separate the proposed causes and imaging can resolve the tissue. Otherwise prioritize independent human replication.
3. **What should the local 3 T effort answer?** Check early timing feasibility first. If attainable with adequate precision, confirm the cortical result in new people with order balanced. Otherwise choose the no-learning position and elapsed-time comparison. Defer a retention study until an effect survives matched movement.

These are recommendations for review. Without a PI decision, no new analysis, acquisition or change in scientific status follows.
