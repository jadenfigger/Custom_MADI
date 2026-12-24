# C1 · Does cortical diffusion-time dependence follow brain anatomy? (CDMD, Class 2)

2026-12-22 · 14 people, 7 rescanned the same day · real-valued data primary · plan frozen before regional signals were seen

## Bottom line

1. **There is a reproducible group map.** How much the signal changes between 19 and 49 ms varies across cortex in a pattern shared between people, scans and hemispheres.
2. **The S1 question is not answered.** Within a scan S1 looks much closer to M1 than to V1, but that does not survive rescanning the same people. The data support neither "S1 resembles V1" nor "S1 resembles M1".
3. **Cortical thickness is the main competing explanation.** The map follows thickness closely (r = -0.75 to -0.77 over parcels). Partial volume, as I could model it, reproduces the pattern but at most a third of its size.
4. **A single scan is not enough.** Scan-to-scan error is as large as the regional differences.

Recommendation: **revise, do not abandon**. Carry the group map into C3 as a hypothesis, test V1/S1/M1 in the matched-b data of C2, and make no claim about cellular organization from C1.

## What was measured

T(b) = ln S(49 ms) - ln S(19 ms) at matched b. Negative T means less signal at the longer time. Raw signed voxels were averaged over the parcel, then over directions, normalized to b0, interpolated per timing, and logged last. No voxel was dropped for being negative (5.8% were at b = 4250), and no parcel mean was undefined.

64 of 68 parcels passed the frozen support rule. Both middle temporal parcels, right superior temporal and left supramarginal failed because they reach the slab edge.

Average cortical T was -0.046 at b = 2500 and -0.120 at b = 5000; deep white matter was near zero (+0.005 and +0.019).

![Regional curves](figures/fig1_regional_timing_curves.png)

## The V1–S1–M1 comparison

D = (M1–S1 distance) - (V1–S1 distance), in cross-validated squared units. D > 0 would mean S1 is nearer V1.

| Analysis | n | D | 95% CI | p |
|---|---|---|---|---|
| **Frozen primary**, halves of one scan | 14 | -3.63 | -6.77 to -1.75 | 0.0006 |
| **Across rescans** (required check) | 7 | +0.15 | -0.87 to 2.32 | 0.89 |
| Partial-volume corrected, one scan | 14 | -4.00 | -6.67 to -2.26 | 0.0001 |
| Partial-volume corrected, across rescans | 7 | +0.24 | -0.81 to 2.70 | 0.89 |
| Anatomy adjusted, one scan | 14 | -2.19 | -3.91 to -1.18 | 0.001 |
| Anatomy adjusted, across rescans | 7 | +0.03 | -1.89 to 3.11 | 0.98 |

The frozen rule required the rescans to agree in sign. They do not, so **the primary p-value must not be read as evidence that S1 resembles M1**.

**Why the scan-level result misleads.** V1 differs from S1 in every scan, but in no fixed direction: the average V1–S1 difference is +0.004 (p = 0.67) and +0.023 (p = 0.31), and it reverses between same-day scans in some people. Splitting directions removes random noise but not an error shared by the whole scan. That error is spatially smooth (below), so S1 and M1, which are neighbours, move together while distant V1 does not. This favours "M1" whatever the biology.

**What survives.** M1 has slightly more negative T than S1 at b = 5000 (-0.019, p = 0.012, uncorrected). The M1–S1 distance is also above zero across rescans (0.20, p = 0.03). For V1–S1, the interval is too wide to say anything (-1.95 to 1.22).

![Primary result and every variant](figures/fig2_primary_and_robustness.png)

## Whole-cortex organization

| | b = 2500 | b = 5000 |
|---|---|---|
| Rescan correlation of the map, same person | 0.52 | 0.64 |
| One person vs the other 13 | 0.64 | 0.63 |
| Left vs right hemisphere, group map (spin p) | 0.77 (0.005) | 0.89 (0.004) |
| Regional variance ÷ rescan variance, one scan (95% CI) | 0.85 (0.43–1.76) | 1.43 (0.73–2.78) |

- **Does regional variation exceed rescan variation?** The pattern is clearly above chance (label permutation p = 0.0005), but in a single scan its variance is **not** shown to exceed the rescan variance. Averaging people is what makes the map usable.
- **Where.** T is least negative in occipital, pericalcarine, right postcentral and paracentral cortex, and most negative in temporal pole, entorhinal, anterior cingulate and insular cortex. Dropping five susceptibility-prone regions leaves the agreement between people almost unchanged (0.61 and 0.61).
- **Group versus individual.** Region explains 39% and 43% of variance; the stable region-by-person part explains 3% and 11%. Median per-parcel ICC is 0.13 and 0.26. **T from one scan is not usable as an individual marker.**

![Maps](figures/fig3_surface_maps.png)
![Repeatability](figures/fig5_repeatability.png)
![Similarity](figures/fig4_similarity_matrix.png)

The similarity matrix uses halves of one scan, so it inherits the bias described above: neighbours look too alike.

## Does timing add anything beyond ADC and one diffusion time?

**Yes, at group level.** After removing ADC and both 19 ms signals, 72–75% of the within-scan regional variance in T remained, and the residual map was still shared between people (r = 0.62 and 0.64) and rescans (0.50 and 0.64).

Naming a parcel from its signal, in people left out of training (chance 3%):

| Features | Correct |
|---|---|
| ADC + 19 ms signals | 28% |
| + two more 19 ms shells (same number of features) | 31% |
| **+ two 49 ms signals** | **40%** |

The 49 ms gain over the matched control is 9 points (CI 3 to 14, p = 0.008). It falls to about 5 points (p = 0.047) once anatomy and position are removed (exploratory). This shows that timing carries regional information, not what that information is.

## Competing explanations

| Explanation | Evidence | Verdict |
|---|---|---|
| **Cortical thickness / partial volume** | r = -0.85 and -0.80 with thickness (hemisphere mean, spin p = 0.003). The frozen correction barely changed this. In an exploratory null with identical signal in all cortex, the pattern matched (r = 0.71–0.75) but its SD was 4–18% (b = 2500) and 10–32% (b = 5000) of that measured | **Survives in part.** Explains some of the map; not its full size under this model |
| **Scan-specific smooth error** | Exploratory: rescan changes in cortex track adjacent white matter with slope 1.0; 19 and 49 ms errors correlate (0.79, 0.56) | **Survives.** Dominates single scans. Fits a gain change, such as head movement relative to the coil, but the cause was not tested |
| **Smooth position effects** | x, y, z position explains 36–40% of the map; the remainder is still shared between people (0.58, 0.55) | Partly survives |
| **Noise floor** | Ventricle signal flattens at about 1.5% of its own b0 even in real data (2.5% in magnitude), equal to 2.2–2.7% of cortical b0. Cortical signal at b = 5000 is only about 7%. Subtracting it keeps the map (r = 0.99, 0.90) but changes mean T at b = 5000 from -0.12 to -0.23 | Regional pattern robust; **absolute T at b = 5000 is not** |
| **Interpolation** | Map correlation at least 0.98 across five methods; native-shell pairs give the same primary sign | Unlikely |
| **b-value error (gradient nonlinearity)** | A 10% error common to both timings shifts T by at most 0.008 | Unlikely, if common to both timings |
| **Direction sampling** | Comparing two halves of the 19 ms data should give no map, but gives a small reproducible one (SD 0.006, against 0.019 and 0.042 for T). It correlates 0.60 with T at b = 2500, 0.18 at 5000 | **Control not clean.** Caution at b = 2500 |
| **Magnitude reconstruction** | Map correlation 0.99 and 0.90 with real data | Unlikely |
| **Motion** | Rotation proxy vs D: rho = -0.47, p = 0.09, n = 14 | Unresolved |

After adjusting for thickness, curvature and tissue fractions, the b = 5000 map still agrees between hemispheres (r = 0.69, spin p = 0.004) and people (0.42). At b = 2500 the hemispheric agreement is lost (r = 0.33, p = 0.19). **The b = 5000 residual map is the most interesting lead in C1.**

![Confounds](figures/fig6_confounds_and_floor.png)
![Scan error and partial-volume null](figures/fig7_scan_error_and_pv_null.png)

## Biological reading

- **Measured:** cortical signal falls between 19 and 49 ms at matched b, more in thick anterior and limbic cortex than in thin occipital and sensorimotor cortex.
- **Compatible mechanisms:** water exchange between compartments lowers signal with time at fixed b, so stronger exchange in thick cortex is possible. So is more myelinated fibre inside thin primary cortex, which would pull T toward white matter's near-zero value. C1 cannot separate these, and neither is established.
- **The cellular hypothesis:** V1 and S1 are both thin and granular, and M1 is thick and agranular, so thickness and cell type make the same prediction. These three regions alone cannot distinguish them, even with perfect data.
- **The proxies are loose.** In the one person with surfaces, the pericalcarine parcel was about 95% V1, but the postcentral parcel was only 22–27% area 3b, and the precentral parcel held more area 6 (35–37%) than area 4 (20–31%).

## Recommendation: revise

- **Confirmation warranted:** yes for the group map, especially b = 5000 after anatomical adjustment. Not for the V1/S1/M1 claim in its present form.
- **C2:** matched b removes interpolation. Use across-session distances as the primary comparison; halves of one scan are not independent.
- **C3:** test cytoarchitecture and myelin **against thickness and position**, using the adjusted map alongside the raw one. A raw correlation with any thickness-related map would be uninformative.
- **What a follow-up would add:** regions where cell type and thickness disagree would separate the two explanations.

## Limits

Seven rescans, all same-day. Per-participant age and sex are not released. Acquisition order is unknown because volumes are sorted by shell. Thickness and curvature come from 1 mm labels, checked against surfaces in one person only (r = 0.95 and |0.90|). CDMD was already used in earlier repo studies. Secondary p-values are uncorrected.

## Verification

- `s07_verify.py` rebuilt masks, spline and T from shell averages written in October by different code. It reuses C1's T1-to-diffusion alignment matrices. All 14 baseline scans agree within 1.3e-8; D, p and rescan reliability reproduce exactly.
- `s10_final_checks.py` reproduces the across-rescan D from the released table. The exploratory amendments have no independent reimplementation.
- Recovered alignment matches at least 99.5% of cortical labels in every image.

## Amendments (after outcomes were seen)

1. `s08_amendments.py`: same-seven-people comparison, white-matter reference, half-split control, position, floor subtraction, identification on rescans. Its first run had three coding errors, fixed before any affected number was used.
2. `s09_pv_null.py`: uniform-cortex null at 0, 2, 3 and 4 mm blur. The matching partial-volume correction is undefined at 4 mm and is not reported.
3. Thickness uses the parcel mean rather than the median (changed before outcomes, to avoid 1 mm steps).

Frozen results were not altered. **To reproduce,** from `scripts/`: `s00`, `s01 k n`, `s02 k n`, `s03 k n`, `s05`, `s04`, `s07`, `s08`, `s09 part k n`, `s09 merge`, `s06`, `s10`. Table guide: [`tables/DATA_DICTIONARY.md`](tables/DATA_DICTIONARY.md).
