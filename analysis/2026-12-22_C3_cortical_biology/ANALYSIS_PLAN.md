# C3 analysis plan (frozen before any C1/C2 outcome was read)

Class 2, hypothesis-generating. Authorized by the 2026-12-22 decision-record entry, item 5. `FREEZE.json` holds the hashes and time.

**Prior exposure.** While preparing this plan I read the campaign entry, `AGENTS.md`, file-name/metadata documents for both datasets and one CDMD preparation status file. These mention that a "CDMD ranking inversion" exists but not its direction. I opened no regional diffusion result. I also know the general literature on cortical microstructure. The C1 and C2 folders appeared (untracked) while I worked and were not opened.

## Outcome
C1's and C2's own **declared primary timing metric** per participant x parcel, sessions averaged. It is oriented so that **positive = signal falls as diffusion time lengthens at matched b** (exchange-like); structural restriction or disorder pushes the other way. If a study declares several primaries, the first listed is used and the others are reported as sensitivity. C1's b/time coupling is C1's to resolve; if C1 says it is unresolved, C3 inherits that limit.

## Hypotheses

| | Primary map | Direction | Why |
|---|---|---|---|
| H1a laminar | Layer IV fraction | two-sided | No established link from granularity to exchange |
| H1b packing | Staining darkness | **positive** (weak) | More, smaller cell bodies and processes give more membrane per volume. Stain does not measure neurites, so a negative result would not refute dense packing |
| H2 myelin | T1w/T2w | **negative** | Myelin removes permeable membrane |
| H3 hierarchy | FC gradient 1 | two-sided | A functional axis implies no diffusion sign |
| H4 confounds | Thickness, curvature, conventional diffusion | - | Thin, folded cortex mixes in CSF and white matter |

All tests are two-sided. Directions affect interpretation only.

## Where the hypotheses disagree
Reference differences in z units (DKT; `engine.contrast_z`). Contrast sets D1 and D2 were chosen from reference-map discordance alone.

| Contrast | H1a | H1b | H2 | H3 | Thickness | Use |
|---|---|---|---|---|---|---|
| V1 - M1 | +5.5 | +2.0 | +1.0 | +0.1 | **-2.5** | H1 vs H3, but thickness differs strongly |
| S1 - M1 | +0.7 | +0.6 | -0.1 | -0.3 | **-1.7** | H1 vs H2, but thickness differs |
| V1 - S1 | +4.8 | +1.4 | +1.1 | +0.4 | -0.8 | Laminar effect with less thickness difference |
| A1 - M1 | +0.7 | +0.1 | **+1.8** | +0.1 | -0.2 | Cleanest myelin test; A1 is small and strongly curved (+2.5) |
| D1 (inferior/middle temporal, entorhinal) - (A1, M1, isthmus cingulate, parahippocampal) | +0.1 | +0.8 | **-2.1** | +0.9 | +1.2 | H1b and H2 predict opposite signs *if both maps correlate with timing in the same direction* |
| D2 (isthmus cingulate, caudal middle frontal, inferior parietal) - (caudal anterior cingulate, insula, inferior temporal) | +0.1 | +0.7 | +1.3 | +1.3 | -1.2 | H2 and H3 predict opposite signs, since the two maps are otherwise anticorrelated |

A contrast **agrees** with a map if its sign equals sign(whole-cortex association) x sign(table entry). Entries under 0.5 make no prediction. **V1-M1 and S1-M1 cannot by themselves separate cytoarchitecture from thickness.**

## Statistics
1. **Group map:** standardise each participant's map, then average. Rank-based partial correlation with each of the four maps. Ranks are needed because V1's layer IV fraction (0.30) is about three times any typical region.
2. **Adjustment ladder:** none -> thickness + curvature -> plus up to two conventional diffusion measures (one mean-diffusivity-like, one anisotropy-like, as C1/C2 define them). The last step answers "beyond conventional"; if C1/C2 supply none, that question is unanswered.
3. **Two spatial nulls**, 5,000 draws each, Freedman-Lane residuals: hemisphere-mirrored parcel spins with one-to-one reassignment, and Moran spectral randomisation. Family-wise over the four maps.
4. **Support rule, per dataset:** family-wise p < **0.01 on both nulls**, positive leave-one-lobe-out R2 gain, and participant bootstrap interval excluding zero.
   Passing at 0.05 but not 0.01 is reported as "suggestive", never as support.
5. **Generalisation:** supported in one dataset, and same sign with uncorrected p < 0.05 on both nulls in the other. The two maps are also correlated directly on parcels with DK/DKT Dice >= 0.8.
6. **Attribution:** "explains best" needs participant-bootstrap dominance >= 0.95 over every other map **and** the same sign after adjusting for the other three maps. Otherwise: "not separable".
7. **Contrasts:** participant-level sign-flip tests, Holm over six. With n = 7 the smallest possible p is 0.016, so **no contrast in ds008771 can survive Holm**; there, report intervals and participant counts only.
8. **H4** is favoured only if no map is supported *and* confounds predict held-out lobes. A null alone is "inconclusive".
9. **Sensitivity (all reported):** without V1; Pearson; high-overlap parcels only; each hemisphere alone. Reversal in any is stated beside the headline.
10. **Contradictions:** the five largest residual regions under the leading map, always listed.

## Why 0.01, and what it costs
On synthetic autocorrelated maps with no true effect (`05_calibrate_fwer.py`, 18 scenarios), a nominal 0.05 gave any-map false positives of up to 25% with spins alone, 17% with Moran alone and 14.5% with both. Both at 0.01 gives at most 3.8%.
Power at that threshold (geometry-adjusted, `06_power.py`): 6-17% at map weight 0.4, 23-53% at 0.55, 54-94% at 0.7. **Only strong associations are detectable, so absence of support is weak evidence.** Even with a true effect, the wrong map was strongest in 32-48% of runs at weight 0.4.

## Multiplicity and secondary step
Primary family: 4 maps x 2 datasets, plus 6 contrasts. After the primary results are written, at most four secondary maps, all from neuromaps, family-wise as one set: Raichle CMRglc, CMRO2 and CBF; abagen gene-expression PC1. Not downloaded yet. No others.

## Stage B entry gate
Start only if **each** study has STATUS marked `complete`, a `REPORT.md`, evidence that its results were verified, and a parcel x participant table. Participant images are never opened. The adapter (`scripts/08_stageB.py`) may only rename, orient and select declared columns. Anything decided after seeing outcomes goes in `AMENDMENTS.md` as exploratory.

## Claims this design cannot support
Causation; exchange or permeability as the mechanism; population cytoarchitecture (BigBrain is one donor); area-level conclusions from DK/DKT parcels.
