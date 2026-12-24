# W2: Does cortical microstructure explain resting perfusion? (WAND, 2026-12-23)

**Answer: not with these diffusion measurements.** Regions differ in both perfusion and diffusion signal, but the primary high-b feature `H` does not explain perfusion once spatial autocorrelation and scanner noise are considered. People with different diffusion values do not have meaningfully different perfusion, and `H` adds nothing to prediction. The clearest regional pattern is anatomical: **thinner cortex has higher perfusion.**

Class 2, exploratory. Main cohort: 112 people (107 with the myelin measurement), 62 cortical regions. The plan and code were frozen before perfusion was compared with any tissue measurement ([plan](ANALYSIS_PLAN.md), [later changes](AMENDMENTS.md)).

## Results

| Question | Result for `H` | Verdict (frozen rule) |
|---|---|---|
| **A.** Do regions with different `H` have different perfusion? | rank r = -0.43; p = 0.20 (spin), 0.07 (Moran) | not supported |
| **B.** Within a region, do people with different `H` differ in perfusion? | r = 0.03 (95% CI -0.01 to 0.07), p = 0.13 | not supported |
| **B.** Whole cortex, person averages | r = 0.06 (-0.11 to 0.24), p = 0.53 | not supported |
| **C.** Does `H` improve prediction in unseen people? | change in R² = -0.0003 (-0.004 to 0.003), p = 0.48 | negligible |

Of the variance in ln perfusion, 47% is between people (whole cortex), 40% between regions, and 13% is a person's own regional pattern.

### A. Across regions ([maps](figures/fig2_cortical_maps.png), [scatter plots](figures/fig3_regional_associations.png))

- **The `H` relation is not robust to noise.** It changes sign when the noise floor is removed (`H_rc`, r = +0.22) and when noise level and distance from the magnet centre are adjusted for (+0.16). `H` is least negative in entorhinal, parahippocampal and medial orbitofrontal cortex. The first two also have about twice the relative diffusion noise of V1.
- **Thickness is the strongest correlate:** r = -0.69, and the only predictor with family-wise p < 0.05 under both spatial nulls (0.03 and 0.04). It misses the stricter p < 0.01 rule on one null (spin 0.002, Moran 0.028), so it is a lead, not a finding.
- **Myelin and conventional diffusion** correlate with perfusion (myelin index 0.51, T1w/T2w 0.55, MK 0.50, FA -0.60), but none survives family-wise correction. The myelin index falls to 0.29 after adjusting for thickness and curvature. MD shows nothing (0.03).
- **Cortical architecture** (layer IV share, histological staining, functional gradient): no supported relation.

### B. Between people ([participant figure](figures/fig5_participants.png))

- The test was sensitive: 80% power at r of about 0.05. The confidence interval limits `H` to about 0.5% of the variance in a person's own regional pattern.
- That pattern is measured reasonably well (split-half r 0.64, or 0.78 for the full scan; same scan, so an upper bound).
- No single region shows an `H` relation after correction (smallest corrected p = 0.26).
- **A trace remains, and it should not be hidden.** `H_b0w` gives r = 0.05 (p = 0.03), and `H` in the finer Schaefer-200 regions r = 0.04 (p = 0.008). Both explain under 0.3% of variance. `H_rc` shows no effect (r = 0.02, p = 0.46) and could not be computed for Schaefer-200. Under the frozen rule this is not evidence about tissue.

### C. Added prediction ([figure](figures/fig6_incremental_prediction.png))

None of the six high-b features improves prediction. All confidence intervals lie below the 0.01 relevance limit fixed in advance. The base model itself predicts almost nothing: age and sex give 2.6% at whole-cortex level, and all tissue measures together about 1% of the regional pattern.

### Strong across regions, absent between people ([figure](figures/fig4_regional_vs_individual.png))

| Measure | Across regions | Person averages | Own regional pattern |
|---|---:|---:|---:|
| `H` | -0.43 | -0.14 | 0.03 |
| FA | -0.60 | -0.04 | -0.01 |
| MK | 0.51 | 0.18 | -0.02 |
| Myelin index | 0.51 | -0.25 | -0.01 |
| Thickness | -0.69 | -0.01 | -0.11 |

Unadjusted, 107 people. The regional associations reflect how cortical areas are laid out in everyone. They do not show that changing the tissue would change perfusion. The myelin index even has opposite signs across regions and people, though the between-person relation fades after age and sex (-0.16, p = 0.10). Only thickness keeps its sign and significance within regions, and there the adjusted effect is small (-0.06).

## Exceptions to the regional pattern

- **Primary visual cortex:** perfusion 31-34% above the cortical average. The right side is the only region meeting the frozen exception rule for `H`. It fits the pattern once thickness is included, being the thinnest cortex measured.
- **Caudal middle frontal cortex:** 21% above average on both sides, and the least explained by `H`, thickness, gray-matter fraction and MD together (residual 2.2-2.4 robust SD). No explanation was tested.
- **Entorhinal and parahippocampal cortex:** 24-32% below average. This may be partly biological, but these regions also have the poorest signal.

## Is the thickness pattern real?

Added after seeing the results. It is not easily explained by partial-volume error:
- It remains in uncorrected perfusion (r = -0.54), where that error pushes the opposite way.
- In a simulation with identical true perfusion everywhere, a 10% segmentation error per SD of thickness produced only half the observed slope.
- It appears in the separate sample of 27 people (r = -0.71), and the regional perfusion map itself replicates there (r = 0.98).

Against it: thickness here is label-based, not measured on surfaces, and comes from the same segmentation as the partial-volume correction. Thickness also varies together with myelin and cortical type.

## Perfusion measurement

- **The released `_cbf` files are raw tag/control scans, not perfusion maps.** They were quantified with the standard single-delay model: label 1.8 s, delay 2.0 s plus slice timing, blood T1 1.65 s, separate M0 (TR 6 s). Tag comes first, and no vessel encoding was found in anyone.
- **Values are plausible:** gray matter 56 ± 8 ml/100 g/min uncorrected (83 ± 12 after partial-volume correction), white matter 11 ± 2. The absolute scale depends on assumed constants.
- **External check:** global perfusion follows venous oxygenation from a separate scan (r = 0.61; 0.47 with individual blood T1).
- **Hematocrit is not a validation.** Its correlation (-0.56) disappears with individual blood T1 (+0.13), so it largely reflects a calibration assumption. Using individual blood T1 leaves the `H` result null.
- **Partial volume:** in a simulation on real anatomy, corrected perfusion had 0.4% bias, unrelated to gray-matter fraction. Uncorrected perfusion was 24% too low, with error that followed it (r = 0.65).
- **Alignment** agrees to 0.3 mm between halves of a scan. FSL was not used (licence, as in W0).

## Cohort

| | People |
|---|---:|
| Eligible in W0 | 128 |
| Excluded, head motion (mean > 0.5 mm; 4 also had < 40 usable pairs) | 16 |
| **Main analysis** | **112** |
| Separate sample, reduced diffusion correction (2 more failed) | 27 |

Age 18.6-63.1 years (mean 29); 34% male. Exclusion reasons per person are in the private file `data/external/wand_w2_private/perfusion_qc.csv`.

## Controls ([figure](figures/fig7_controls.png))

The between-person result stays near zero (r = 0.01 to 0.05) in every check: seven perfusion versions, transit-time and quality proxies, low motion, alignment, sex, stricter QC and three region schemes. The regional `H` relation is less stable: -0.53 to -0.14 in most checks, and **+0.21** when all perfusion-quality measures are adjusted for together.

## Verification

- A and B recomputed with separate statistical software: identical to four decimals. C with scikit-learn: also no gain from `H` (-0.007).
- Perfusion recomputed from raw images with simpler code, without motion or distortion correction: within-person r = 0.96, median ratio 0.99.
- Synthetic data: false-positive rate 5.3% for B and 5.0-6.7% for C.

**Errors of mine found and fixed before any comparison with tissue data:** distortion correction about 60 times too strong; image alignment misled by uneven brightness; three people repositioned during the session; two people scanned with a different readout direction. One later error affected only an empty row for the myelin index in Schaefer-200.

## Limits

- **Transit time was not measured** (one delay). Proxies cannot exclude regional bias, although a 2 s delay is long for mostly young adults.
- **`H` is a weak instrument**: near the noise floor, with left-right agreement of only 0.58 in people's own patterns. The null concerns these measurements, not cellular architecture as such.
- Regions are large relative to cytoarchitectonic areas, and the perfusion voxels (3.4 x 3.4 x 5 mm) are thicker than cortex.
- One scan per person. No one has visually reviewed every alignment; I viewed pilot and failed cases and used numeric limits for the rest.
- Perfusion is not oxygen consumption, metabolic rate or ATP use.

## Interpretation

| Level | Statement |
|---|---|
| Measured | Perfusion varies about two-fold across regions, most in V1, least in entorhinal cortex |
| Association | Thin cortex is more perfused; `H` has no robust relation |
| Hypothesis, untested | Thin, heavily myelinated sensory cortex may need a denser blood supply per volume |
| Not supported | That individual differences in tissue organisation, as seen by diffusion MRI, set resting perfusion |

**Explanations that survive:** a shared layout of cortical areas in which thickness, myelin and blood supply vary together; and regional measurement quality, which affects both scans in the same ventral regions.

## Recommendation: abandon `H` as a predictor of perfusion

- **Do not confirm** the `H` hypothesis. A larger sample would only sharpen an effect already too small to matter.
- **Defer** the thickness pattern. It would merit confirmation only with surface-based thickness and multi-delay perfusion. That would show whether thinner cortex truly has a denser blood supply. This is not authorized now.
- **For W3:** the sign change of `H` with noise is a warning. Use `H_rc` and noise level from the start.

## Reproduce

Scripts run in numerical order from `scripts/`, using W0's Python environment. Freeze record: `PLAN_FREEZE.json`. `s01`, `s03`, `s06` changed afterwards, for the technical reasons in [AMENDMENTS.md](AMENDMENTS.md). Images and participant-level data stay in `data/external/wand_w2_private/` (untracked). Nothing in W0, other studies or the decision record was changed; nothing was committed.

**Sources:** WAND data paper, [McNabb et al. 2025](https://doi.org/10.1038/s41597-024-04154-7). Methods: Alsop et al. 2015 (perfusion model), Asllani et al. 2008 (partial volume), Lu et al. 2004 and 2012 (blood T1, venous oxygenation), Schaefer et al. 2018 (regions).
