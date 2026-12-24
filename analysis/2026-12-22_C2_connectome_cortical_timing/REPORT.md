# C2: does diffusion-time dependence have an anatomical pattern in human cortex?

ds008771 (Connectome 2.0), seven people, two back-to-back visits each. 2026-12-22. **Class 2, hypothesis-generating.**
The plan was locked before any image was opened (`PLAN_LOCK.json`, 18:10:51 UTC). Changes are in [`DEVIATIONS.md`](DEVIATIONS.md).

## Bottom line

1. **The regional pattern is shared across people, but it failed the locked reproducibility rule.** Agreement between people is well above
   chance at b = 2500 and 5000 (both p = 0.0001). Agreement of the group map between visits is 0.58 and 0.61; the rule required 0.70.
   The shortfall comes mainly from parcels near air-filled sinuses. Without the seven such parcels named in the plan it is 0.95 and 0.93,
   but that does not rescue the locked verdict.
2. **S1 behaves like M1, not V1, at b = 5000.** All seven people show it. At b = 2500 the differences are about 1% of signal and the
   question is unresolved.
3. **V1 is the outlier.** Its signal barely changes from 27 to 45 ms, while S1 and M1 lose 4 to 5% at b = 5000. Tissue composition
   (thin cortex, more white matter in the voxels) could account for much of this and is not excluded.
4. **The strongest effect is earlier than the primary window.** From 12 to 27 ms at b = 2500 the pattern repeats almost perfectly between visits
   (r = 0.98). This was a secondary analysis and its controls were added afterwards.
5. **The released images have a noise floor**, although the paper describes real-valued data. At b >= 7500 cortical signal is close to it.

None of this is an exchange rate or a permeability.

## What was measured

**T(b) = ln E(b, 45 ms) − ln E(b, 27 ms)**, where E is direction-averaged signal over the b0 of the same series; parcel value = voxel median.
T < 0 means more signal loss at the longer time. T = −0.05 is about 5% less signal. V1, S1 and M1 are the pericalcarine, postcentral and precentral DKT gyri, which are
proxies, not cytoarchitectonic areas. All 31 bilateral parcels and all 14 visits passed the inclusion rules.
Shells were checked in the raw tables: b matches exactly at 1000 to 5000 and within 0.05% at 7500 and 10000. The 20 ms shell is 7350 and was never treated as 7500.

## Primary results

**P1: is the pattern shared, and does it repeat?**

| b | Mean T | Person vs other six, r (95% CI) | p | Visit 1 vs visit 2 group map, r | Locked verdict |
|---|---|---|---|---|---|
| 2500 | −0.016 | 0.54 (0.40 to 0.65) | 0.0001 | **0.58** | Shared, **not** reproducible by the rule |
| 5000 | −0.052 | 0.65 (0.52 to 0.76) | 0.0001 | **0.61** | Shared, **not** reproducible by the rule |

The p-value uses surrogate maps with the same spatial smoothness. Entorhinal and medial orbitofrontal cortex contribute most of the visit disagreement.

**P2: is S1 closer to V1 or M1?**

| b | V1 | S1 | M1 | S1 − V1 (97.5% CI) | S1 − M1 (97.5% CI) | Affiliation |
|---|---|---|---|---|---|---|
| 2500 | −0.006 | −0.015 | −0.013 | −0.009 (−0.017 to −0.002) | −0.002 (−0.005 to 0.001) | Not resolved (p = 0.031, needed 0.025) |
| 5000 | −0.008 | −0.045 | −0.051 | **−0.037 (−0.045 to −0.029)** | 0.006 (0.001 to 0.011) | **Nearer M1** (p = 0.016) |

Per person at b = 5000 (sub-01 to sub-07):
S1 − V1: −0.033, −0.029, −0.048, −0.042, −0.034, −0.030, −0.040. S1 − M1: 0.005, 0.008, 0.007, 0.000, 0.007, 0.013, 0.003.
With seven people p = 0.016 is the smallest value the exact test can give. **The planned Holm adjustment over six signed contrasts therefore cannot reach 0.05: all six adjusted
p-values are 0.094.** That was a design flaw in the plan. The affiliation test itself (Q) was not part of that family; the "different" readings rest on the confidence intervals.

![Participant values](figures/fig3_participants.png)

![Cortical maps](figures/fig1_cortical_maps.png)

## Absence of a difference, or too little sensitivity?

Margin fixed in advance: 0.02 in T.

| Contrast | Reading | Smallest detectable difference |
|---|---|---|
| S1 vs M1, b = 2500 | **Observed absence** of a difference larger than 2% | 0.004 |
| S1 vs M1, b = 5000 | Small difference (0.6%), inside the margin; vanishes in some controls | 0.006 |
| S1 vs V1, b = 5000 | Clear difference | 0.010 |
| S1 affiliation, b = 2500 | **Insufficient sensitivity:** V1 and M1 differ by only 0.008 | 0.008 |
| Any region, b >= 7500 | Not interpretable: near the noise floor | n/a |

## Controls

| Control | Effect |
|---|---|
| Direction sets differ between 27 and 45 ms | A real hazard: up to 0.02 (b = 2500) or 0.04 (5000) of false T at cortex-like anisotropy, 0.08 at stronger. Removing it leaves the maps unchanged (r = 0.97 and 1.00; S1 − V1 = −0.039 at 5000) |
| Baseline | The first b0 of each series is 1 to 5% high, unequally. **b = 5000 is stable. b = 2500 is not:** with pooled b0 or the first b0 dropped, V1 and M1 no longer differ |
| Noise floor | See below |
| Registration, 1 mm shifts in six directions | No material change |
| Pure grey-matter voxels | S1 − V1 grows to −0.047 at b = 5000 |
| **Adjusting for thickness proxy, white matter and CSF across parcels** | **S1 − V1 falls from −0.037 to −0.008** and is no longer distinguishable |
| Half the directions | Contrast size depends on the half used (S1 − V1 = −0.067 or −0.015), as expected from the direction hazard. The second half alone does not resolve affiliation |
| Five people with fully released labels | Same direction; visit r = 0.68 and 0.76 (the second passes 0.70) |

All five locked "survival" controls passed at both b-values. The pure-voxel and tissue-adjustment results point in different directions. V1 is the thinnest of the three on the
proxy and has the most white matter in its voxels (19%, against 11 to 12%), so a tissue-composition explanation remains open.

**Noise floor.** Ventricular signal, which should reach zero, levels off at about 2 to 3% of cortical b0. Cortical signal is about 6% at b = 5000 and 3 to 4% at b = 10000.
In sub-03, the only person with noise maps, V1 noise is about 1.6 times S1 noise. A floor pulls T toward zero, which could mimic a flat V1. Tests with a separate worst-case floor
for each region (added after seeing results) do not remove the contrast: S1 − V1 stays between −0.048 and −0.058 at b = 5000. A floor alone produces only about −0.004.
(These tests use the ratio of parcel medians, which gives −0.048 uncorrected, against −0.037 for the median of voxel ratios in the main table.)
The *size* of T at b = 5000 does depend on the correction (29 of 31 parcels shift by more than 0.02 when the ventricular level is subtracted).

![Floor sensitivity](figures/fig5_floor.png)

## Secondary results

**Early versus late.** Most of the change happens early, then slows. Units: 10⁻³ per ms of Δ, cortex mean with 97.5% CI.

| b | Early | Late (27 to 45) | Parcels with curvature (FDR) |
|---|---|---|---|
| 1000 | −0.69 (−0.99 to −0.39), from 12 ms | +0.53 (0.31 to 0.75) | 24 of 31 |
| 2500 | **−4.85 (−5.31 to −4.39)**, from 12 ms | −0.96 (−1.25 to −0.67) | 31 of 31 |
| 5000 | −10.9 (−12.4 to −9.5), from 15 ms | −3.2 (−3.8 to −2.5) | 31 of 31 |
| 7350 | −8.6 (−11.3 to −5.9), from 20 ms | −2.2 (−3.2 to −1.2) | 22 of 31; near floor |

The numerical saturation criterion is met at every b. At b = 1000 the sign reverses, so "saturation" is the wrong word there.
The 27 and 45 ms values at 7350 are interpolated between 5000 and 7500.

**Early regional pattern, b = 2500 (exploratory controls).** S1 − V1 = −0.045 (−0.055 to −0.034); S1 − M1 = 0.003 (0.000 to 0.006). S1 − V1 stays between −0.030 and −0.055 with the
harmonic average, relative to b = 1000, with pooled b0, in pure voxels and with floor subtraction; visit r is at least 0.97 in all of them. Signal here is about six times the floor.

![Response curves](figures/fig2_response_curves.png)

- **Direction and b-dependence.** T is slightly positive at b = 1000 (23 parcels) and negative at b = 2500 and 5000 (28 and 29 parcels). No parcel is
  significantly positive at b >= 2500. The b = 1000 map is unrelated to the b = 5000 map (r = 0.04).
- **Directional signal.** Its timing change also has a regional pattern, which is not a copy of the T map (r = −0.39 and −0.61 at the primary b-values).
- **Added information beyond static signal.** Single-time signal from the other visit explains 43% (b = 2500) and 56% (5000) of the T map. The remainder is still shared
  across people (p = 0.004 and 0.021), but weakly (r about 0.25) and with poor visit agreement (0.39 and 0.25). With anatomy added, b = 5000 no longer passes (p = 0.048).
  **27 to 45 ms timing adds little.**
- **Reliability.** Within-person SD of a parcel's T is 0.006 (b = 2500) and 0.011 (5000). Median ICC is 0.38 and 0.45: useful for group maps, poor for comparing individuals.
- **1.6 mm participant (descriptive).** No 27/45 ms pair exists above b = 1000. The 12 to 45 ms map at b = 2500 correlates 0.92 with the 2 mm group, and V1 is again flattest.
  Light smoothing to about 2 mm changes nothing.

## Limits

- **Diffusion time and acquisition order are fully confounded.** Every visit ran 45, 27, 20, 15, 12 ms. The global changes could include drift or heating.
  Repeat visits used the same order, so they cannot detect this. Regional differences are less exposed, not immune.
- **Labels for 3 of 14 visits were regenerated.** OpenNeuro refuses download of the 12 missing derivatives (HTTP 403). FastSurfer labels were made from the raw T1w images; on visits
  with released labels, the same procedure agrees on 72 to 75% of cortical voxels. The released T1w labels also carry a 1 to 2% scale error, which was corrected.
- The visits were back to back, so repeatability here says nothing about stability over days.
- No cortical surfaces are released: thickness is a proxy, and the maps are drawn on a standard surface.
- Uhl et al. already reported high exchange-time estimates in sensorimotor cortex and none clearly raised in V1 in these same people. This study is not an independent cohort.

## Competing explanations

| Explanation | Status |
|---|---|
| Direction sampling, registration, CSF | Unlikely to explain the b = 5000 contrast |
| Noise floor | Does not explain S1 − V1; does affect magnitudes at b >= 5000 |
| Drift tied to acquisition order | **Open** for global effects; less likely for regional ones |
| Tissue composition (thickness, white matter) | **Open**, and the main rival for V1 |
| Static microstructure | Explains about half of the T map |
| Exchange, or another process that increases attenuation with time | Consistent with the sign at b >= 2500; not tested |
| Restriction or structural disorder alone | Predicts the opposite sign, so not sufficient at b >= 2500 |

## Recommendation: revise, then seek independent confirmation

- **Do not advance the 27 to 45 ms contrast on its own.** It missed its reproducibility rule and adds little to static signal.
- **Advance the early response (about 12 to 27 ms, b about 2500)** as the hypothesis: *V1 changes less with diffusion time than sensorimotor cortex.* It has the best signal and repeatability.
- A useful follow-up would randomize the order of diffusion times, use identical directions at each, and include surfaces and noise maps in new participants. It would show whether
  V1's flat response is biology or tissue mixing. No follow-up was started.

## Verification and files

A separate script sharing no pipeline code recomputed every primary statistic checked (22 of 22 agree) and all parcel T values from the images in three visits
(largest difference 5 × 10⁻⁷ on the same voxels). It also found the unplanned voxel screen logged as D5 (effect on T at most 0.0012).

| For | See |
|---|---|
| C3 | [`METRIC_DEFINITIONS.md`](METRIC_DEFINITIONS.md), `outputs/parcel_timing_long.csv`, `outputs/parcel_signal_long.csv`, `outputs/results_parcel_summary.csv` |
| All statistics | `outputs/results.json`; floor: `rician_check.json`; early: `early_controls.json`; five-person run: `released_only.json` |
| Provenance | `outputs/source_manifest.json`, `exclusion_manifest.json`, `download_manifest.json`, `regenerated_label_validation.json` |
| Newly exposed data | [`EXPOSURE.md`](EXPOSURE.md) |
| More figures | `figures/fig4_parcels.png` (all parcels), `figures/figS1_cortical_maps_sh.png` |

Order of scripts: `fetch_missing`, `labels_check`, `extract_visit`, `n4` + FastSurfer 2.6.1, `register_seg`, `regen_labels`, `parcels`, `export_tables`, `analyse`, `rician_check`, `early_controls`,
`resolution`, `quadrature_error`, `verify`, `figures`, `manifest`.
