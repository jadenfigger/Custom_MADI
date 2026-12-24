# C3: which cortical property does diffusion-time dependence follow?

2026-12-23 · Class 2, hypothesis-generating · Plan frozen before any C1/C2 outcome was read (`FREEZE.json`); later choices are in [`AMENDMENTS.md`](AMENDMENTS.md)

## Bottom line

1. **The best-supported match is the myelin-sensitive T1w/T2w map.** Cortex with higher T1w/T2w loses *less* signal as diffusion time lengthens. This is the direction predicted in advance for myelin.
2. **It passed the strict rule in one dataset only.** ds008771 (C2) passes. CDMD (C1) shows the same sign and similar size, enough for the frozen replication rule but not for support on its own.
3. **It is an association, not a mechanism.** T1w/T2w is not myelin content, and the data cannot show that myelin causes the effect.
4. **Laminar and cell-packing measures were not supported.** Those tests used proxies from one donor brain and had limited power, so they are not ruled out.
5. **Functional hierarchy is not excluded.** In CDMD at b = 2500 it fits as well as T1w/T2w, but a contrast designed to separate the two went against it.

Recommendation: **revise, then seek independent confirmation.** Do not claim a myelin mechanism.

## What was compared

"Signal loss over time" is -T, where T = ln S(long) - ln S(short) at matched b: 19 to 49 ms in CDMD (14 people, 64 DK parcels) and 27 to 45 ms in ds008771 (7 people, 62 DKT parcels). b = 2500 is primary by the frozen rule and b = 5000 a sensitivity.

![Maps](figures/B1_timing_maps.png)

## 1. Which reference property fits best?

Partial rank correlation with signal loss at b = 2500, adjusted for thickness, curvature and conventional diffusion. p = the larger family-wise value from the two spatial nulls; **support needs p < 0.01**.

| Hypothesis | CDMD | p | ds008771 | p |
|---|---|---|---|---|
| H1a layer IV fraction | -0.07 | 0.99 | -0.20 | 0.50 |
| H1b staining darkness | -0.23 | 0.64 | -0.12 | 0.85 |
| **H2 T1w/T2w** | **-0.42** | 0.11 | **-0.42** | **0.009** |
| H3 functional gradient | +0.46 | 0.048 | +0.22 | 0.41 |

At b = 5000, T1w/T2w is again strongest in both (-0.44, p = 0.024; -0.49, p = 0.028), but neither reaches 0.01.

**Formally, the maps are not separable.** The frozen rule asked for 95% bootstrap dominance over every rival. In ds008771, T1w/T2w beats staining and the gradient (100%) but layer IV only 87% of the time. In CDMD at b = 2500 the gradient beats T1w/T2w in 90% of resamples.

![Hypotheses](figures/B2_hypothesis_comparison.png)

## 2. Do the associations generalize?

**T1w/T2w does, by the frozen rule:** supported in ds008771; same sign with uncorrected p = 0.014 and 0.020 in CDMD. The two timing maps also agree directly on 49 shared parcels (Spearman 0.41, p = 0.012; 0.70, p = 0.004 at b = 5000).

Three weaknesses in CDMD:
- Predicting left-out lobes improves by almost nothing (R2 gain +0.01, against +0.11 in ds008771).
- Without frontal cortex the b = 2500 association falls from -0.42 to -0.14.
- On parcels that match well between atlases it is -0.30 (p = 0.071 and 0.014).

## 3. Does timing add information beyond conventional measures?

**In ds008771, yes by the frozen test** (the 0.009 above, after ADC and anisotropy). **In CDMD, not established** (p = 0.11), and CDMD could be adjusted for ADC only, since C1 releases no anisotropy.

Exploratory: adding single-time signal as well leaves the association in both (-0.38 and -0.32, uncorrected p <= 0.031), but only 5 of 7 people in ds008771 then show it. C2 itself concluded that 27 to 45 ms timing adds little to static signal.

## 4. Does it survive spatial and collinearity controls?

Mostly. C1 and C2 both named thickness and partial volume as the main rival, so I re-tested with **each study's own** thickness and tissue fractions (exploratory, uncorrected).

- T1w/T2w stayed negative in all 42 tests, and both nulls stayed below 0.05 in 38.
- The four exceptions: CDMD b = 5000 with position added; the early response with susceptibility-prone parcels removed (p = 0.052); and ds008771 at both b-values using only the five people with released labels.
- Removing V1 or the susceptibility-prone parcels does not remove it.
- **Thickness keeps its own role in CDMD:** it still tracks signal loss after adjusting for T1w/T2w (0.45 and 0.53). In ds008771 it does not.
- ds008771's more repeatable early response (12 to 27 ms) gives a stronger association than either primary b-value under the same adjustment (-0.66; -0.53 with own tissue).

![Stress tests](figures/B4_stress_tests.png)

## 5. Do the informative contrasts favour one explanation?

Contrast sets were fixed in advance from the reference maps. "Agrees" means the sign matches what that map's overall association implies.

| Contrast (b = 2500) | CDMD | ds008771 | Bears on |
|---|---|---|---|
| D1: dark staining/low myelin minus the reverse | +1.20 (0.92 to 1.45), 14/14 people | +0.28 (-0.13 to 0.66) | Agrees with H2 and H3, **against H1b** |
| D2: myelinated association minus unmyelinated low-gradient | -0.66 (-0.78 to -0.50), 13/14 | -0.19 (-0.49 to 0.08) | Agrees with H2, **against H3** |
| A1 - M1: the cleanest myelin test | **+0.11 (-0.24 to 0.44)** | -0.36 (-0.54 to -0.11) | **Fails H2 in CDMD**, agrees in ds008771 |
| V1 - M1 | -0.21 (-0.62 to 0.25) | -0.93 (-1.48 to -0.43) | Agrees with H1 and H2; confounded by thickness |
| S1 - M1 | -0.12 (-0.25 to 0.00) | +0.22 (0.03 to 0.44) | No consistent direction |

D1 and D2 in CDMD survive Holm correction (p = 0.001). No ds008771 contrast can, with seven people. Signs in D1, D2 and A1 - M1 are the same at b = 5000. **D1 and D2 also differ in thickness, in the direction that would produce these results**, so they weigh against H1b and H3 more clearly than they support myelin over thickness.

## 6. Which regions contradict the myelin explanation?

- **A1 against M1 in CDMD.** A1 has the highest T1w/T2w of any region, yet loses more signal than M1. A1 is small and strongly curved.
- **V1 in ds008771.** It is flatter than its T1w/T2w predicts, at both b-values. Something beyond T1w/T2w is needed, such as white matter in its voxels or its unusual layer IV.
- **M1 at b = 5000 in ds008771.** It is heavily myelinated but ranks mid-table (16th of 31) for signal loss.
- **Precuneus and inferior parietal cortex in ds008771 (b = 2500)** lose more signal than predicted, and **parahippocampal cortex in CDMD** likewise.
- The largest misfits differ between datasets, which points to noise as well as biology.

![Counterexamples](figures/B3_counterexamples.png)

## Secondary maps (four, fixed in advance)

Glucose metabolism, oxygen metabolism, blood flow and the main gene-expression axis were tested as one family. **None held in both datasets.** Oxygen metabolism passed 0.01 in CDMD at b = 2500 (-0.48) but was near zero in ds008771 and at b = 5000. The gene axis is nearly the same map as T1w/T2w (rank correlation 0.91) and adds nothing beyond it.

## Search space

- **Primary:** 4 maps x 2 datasets, at three adjustment levels, plus 6 contrasts per dataset.
- **Sensitivity:** b = 5000 throughout, ds008771's harmonic average, and five frozen variants.
- **Secondary:** 4 maps, with and without T1w/T2w adjustment.
- **Exploratory:** the stress tests and lobe removal.

Family-wise correction covers the four maps within one dataset and adjustment level, **not** the whole list.

## Interpretation

**Strongest supported inference:** across two datasets, cortical regions with a higher T1w/T2w ratio show less diffusion-time-dependent signal loss, beyond what group thickness and curvature explain.

**Compatible explanations, not separated here:**
- Myelin reducing water exchange across membranes.
- More myelinated fibre within the voxel, pulling the signal towards white matter's near-zero change.
- Iron, water content or another tissue property that also shapes T1w/T2w.
- Residual partial volume that the thickness and tissue measures miss.

H4 (confounds alone) is weakened, not eliminated.

## Limits

- Both timing maps are noisy: C2 missed its own reproducibility rule, and C1 found scan error as large as regional differences.
- The strict rule catches only strong effects (54-94% power at map weight 0.7; 6-17% at 0.4). Missing support for H1 or H3 is weak evidence against them.
- BigBrain is one donor. The T1w/T2w map comes from other people, not these participants.
- Diffusion time is confounded with scan order in ds008771; order is unknown in CDMD.
- DK/DKT parcels are gyral proxies. The pericalcarine parcel approximates V1, but C1 found the precentral parcel contains more area 6 than area 4.
- C2's participants were already published on, so this is not a fully independent replication.

## A discriminating 9.4 T experiment (proposal; not authorized)

**Question:** does changing myelin, with cell packing held roughly constant, change the early diffusion-time response of grey matter?

- **Why early times:** ds008771 gave its strongest like-for-like association and best repeatability at 12 to 27 ms.
- **Manipulation:** a myelin-deficient mouse such as *shiverer* against littermates.
- **Tissue:** cortex, plus cerebellar granular layer (dense small cells) against molecular layer (few cell bodies, little myelin), so packing varies separately.
- **Measurement:** several diffusion times at identical b with identical directions, **in randomized order**, resolved finely enough to avoid mixing layers. Then myelin, cell density and iron staining in the same tissue.
- **Myelin prediction:** more signal loss over time in myelin-deficient cortex. **Packing prediction:** granular and molecular layers differ in both genotypes. **If neither appears,** the human association more likely reflects partial volume or another T1w/T2w-related property.
- **Main risks:** *shiverer* changes more than myelin, and fixation alters membranes.

## Recommendation

**Revise.** The T1w/T2w association merits confirmation in new people, using the early response, randomized diffusion-time order and **each participant's own** T1w/T2w and surface thickness. The key test is A1 against M1, where the two datasets disagree. Nothing further was started.

## Files and verification

Frozen code ran unchanged (`09_freeze.py check`: OK; 7/7 tests pass). Results are in `stageB/`, and later scripts in `scripts_stageB/`, run in numeric order. Input file hashes are in `stageB/summary.json`. Map definitions: [`inventory/REFERENCE_MAPS.md`](inventory/REFERENCE_MAPS.md). The Stage B statistics have not been independently re-implemented.
