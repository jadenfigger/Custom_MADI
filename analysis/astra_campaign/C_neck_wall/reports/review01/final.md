# Study C • Can a slit mimic a permeable wall?

**Reviewed decision — inconclusive.** AB predicted the imposed one-way outward rate more accurately than either repeated DDE (D) or repeated A (AA). It detected every high-permeability test draw. The unresolved question is whether AB keeps false membrane calls below 5% in **each** sealed case. Two intervals cross that limit. Neither lies wholly above it, so the evidence also falls short of contradiction.

[Decision JSON](decision.json) · [Summary table](summary.csv) · [Case results](cases.csv) · [Independent results](independent.json) · [Audit and commands](provenance.md) · [Preserved driver report](../../work/r01/reports/return01/final.md)

![Primary rate gains and per-case Wilson intervals](decision.png)

## What improved

| 20-shot design | Mean absolute rate error (s⁻¹) | AB reduction against design | Paired 97.5% interval | Required lower limit |
|---|---:|---:|---:|---:|
| D, repeat short and long gap DDE | 0.81721 | 54.03% | 53.52–54.52% | >10% |
| AB, add A and B | 0.37567 | — | — | — |
| AA, add A twice | 0.38728 | 3.00% | 1.97–4.01% | >0% |

The distinction matters. AA already removes most of the error seen with repeated DDE. Substituting B for the second A improves the average by another **0.01161 s⁻¹**. Only that smaller comparison holds the added spectrum fixed. It cannot identify a unique microscopic mechanism.

AB beat D in all 20 case means and AA in 16. The worst AB case was 18 (w = 4, P = 0.06, diffusivity 1.25), with true rate 7.5 s⁻¹ and errors 1.6964, 0.7995 and 0.7774 s⁻¹ in D, AB, AA order. The largest AB disadvantage against AA was 0.02431 s⁻¹ in case 8. High sensitivity can coexist with substantial rate error.

![Errors by case and the signed difference against AA](errors.png)

## What kept the study from passing

The statistic was minimum χ² at P = 0 minus the free minimum. A positive call required **strictly greater** than the arm-specific cutoff. Each cutoff is the largest of eight linearly interpolated 97.5th percentiles from 2,000 independent sealed-validation draws per substrate. Primary D, AB and AA cutoffs were 15.56022, 13.07274 and 14.37139. For AB the maximum came from w = 2.5 and diffusivity 1.1. These validation cases differ from the test cases. [All 96 calibration rows](calibration.csv) · [Frozen cutoffs](../../work/r01/raw/thresholds.json)

| Sealed case | w (µm) | Diffusivity (µm²/ms) | D / AB / AA positives, each out of 1,000 | AB false calls | Simultaneous Wilson interval | Upper ≤5% |
|---|---:|---:|---:|---:|---:|---|
| 0 | 2 | 1.25 | 25 / 53 / 33 | 5.3% | 3.61–7.72% | Unresolved |
| 1 | 2 | 1.75 | 2 / 21 / 16 | 2.1% | 1.14–3.84% | Pass |
| 10 | 4 | 1.25 | 14 / 39 / 45 | 3.9% | 2.49–6.06% | Unresolved |
| 11 | 4 | 1.75 | 5 / 19 / 15 | 1.9% | 1.00–3.58% | Pass |

The pooled AB false-call fraction was 132/4,000 (3.3%). Pooling would hide the uncertainty at lower diffusivity. At P = 0.03 and 0.06 µm/ms, cases 6–9 and 16–19 each had 1,000/1,000 AB positives and a 99.19–100% interval, clearing the 80% lower limit. The twelve designated intervals use Wilson score bounds with tail area 0.05/24 on each side. Intermediate P values are descriptive. [All denominators, calls, rate quantiles, failures and bounds](cases.csv)

## What was tested

The [brief](../../../C_neck_wall.md), [preregistration](../../prereg.md), [design](../../config/design.json) and [numerical rules](../../config/numerics.md) define the experiment. The complete return passed local verification, all 83 signed gate checks, the Linux canary, three stage seals, 7,620 shard and sidecar checks, and the unchanged Windows replay. The [run audit](provenance.md) accounts for prior failures and the missing scheduler summary. No production simulations were run on the PC.

- **Transport.** The reflecting 12 × 12 µm box has unit depth, an internal septum below y = 8 and a slit centered at y = 4. Width changes reflecting length. Interface length 12 and compartment areas 96 and 48 stay fixed. External water remains present when sealed. Equal diffusivities, uniform density, equal relaxation and no binding were assumed. Equilibrium one-way current in each direction is 12P. Dividing by the respective populations and converting ms to seconds gives outward **a = 125P** and reverse 250P, with zero net flux. The imposed law supplies synthetic truth. The gate checked directional currents using interface concentrations.
- **Acquisition.** All arms use 80 ms per shot and share 12 real signed observations at gaps 2, 12 and 32 ms, x or y, b = 1 or 3 ms/µm². D repeats the two extreme gaps. AB adds four shots per waveform. AA repeats four A shots. Noise is additive Gaussian relative to S₀ = 1, with shared base errors and independent extra errors. No low-b or imaginary channel entered prediction.
- **Split.** The 54-node coarse grid spans w = 1, 3, 5 µm, P = 0, .005, .01, .02, .04, .08 µm/ms and diffusivity 1, 1.5, 2 µm²/ms. The 126-node library adds widths 1.5, 2.5, 3.5, 4.5. The 20 tests cross w = 2, 4 with P = 0, .0075, .015, .03, .06 and diffusivity 1.25, 1.75. Validation crosses the four added widths with diffusivities 1.1 and 1.9 at P = 0. Each case number is zero-based in this Cartesian order, diffusivity fastest.
- **Estimator.** Multilinear interpolation and bounded least squares search every cell with two starts, including sealed faces. Fits receive no true substrate parameters. Within 10⁻⁸ χ² of the best converged value the smaller P wins. A cell with neither start converged invalidates the fit. Failed estimates cost 10 s⁻¹ and count as false positives when sealed or misses otherwise. Censored estimates stay in every denominator.
- **Uncertainty.** Average absolute error across draws within case, then weight each case 1/20. Gains are one minus AB MAE divided by comparator MAE. For each of 5,000 replicates, resample complete D/AB/AA tuples within each fixed case. Use 1.25th and 98.75th percentiles. All denominators were positive. Intervals condition on the panel, libraries and frozen cutoffs. They measure repeated simulated noise, excluding uncertainty across new physical designs or recalibrations.

## Robustness and numerical safeguards

| Panel | Draws per case | AB MAE (s⁻¹) | Gain vs D | Gain vs AA | Largest sealed upper |
|---|---:|---:|---:|---:|---:|
| Primary, SD .0025 | 1,000 | .3757 | 54.03% | 3.00% | 7.72% |
| Dense widths | 1,000 | .3368 | 55.69% | 2.87% | 5.70% |
| Uniform +.000125 | 1,000 | .3660 | 54.54% | 2.99% | 7.01% |
| Uniform −.000125 | 1,000 | .3854 | 53.55% | 3.01% | 8.07% |
| Largest observed vector | 1,000 | .3750 | 54.05% | 3.00% | 7.72% |
| Slit at y = 5 | 250 | .2908 | 63.38% | 4.31% | 6.45% |
| Quiet, SD .001 | 250 | .3670 | 58.09% | 3.81% | 9.25% |
| Loud, SD .01 | 250 | .6534 | 43.67% | −0.06% | 9.78% |

![Paired intervals by panel](robustness.png)

All eight combined decisions are inconclusive. Neither dense gain reversed sign. Shifting the slit preserved both benefits with the original cutoff. The shifted AA comparison interval was 1.95–6.67%. At SD .01 it was −3.38 to 3.31%, so the incremental benefit of B is unresolved there. Every high-P case in the smaller panels had 250/250 positives (lower 96.82%). [Full intervals](summary.csv)

**PDE error.** Training used graded x finite volumes and uniform y with maximum spacing 1/32 µm and time step .05 ms. Refined truth used independent incidence assembly and integrating-factor SDIRK2 at 1/64 and .025. Local checks included cosine decay, independent weak forms, polarity reversal, mass and leakage. At both widths and P extremes with diffusivity 1.25, independently coarsening space or time changed signed echoes by at most 2.626 × 10⁻⁵ and A−B by 1.640 × 10⁻⁶, below .000125 and .00005. These are observed changes. [Four corners × two refinements](refinement.csv) · [Gate evidence](../../logs/gate01/evidence.json)

![Convergence in local representative cases](convergence.png)

The three numerical refits used distinct shifts and the same primary noise and bootstrap indices. The largest L² vector was the spatial difference at case 0, norm 7.306 × 10⁻⁵. The signed report flags all three refits because none met every support criterion. The rate gains themselves persisted. These finite scenarios cannot bound every possible numerical error.

**Interpolation.** The small same-mesh gate probe found bias up to .00186. An exploratory comparison at the true test coordinates gives RMS discrepancy .00498 for the coarse library and .00440 for dense widths against refined signals, both larger than primary noise SD. This includes discretization differences and interpolation across all three axes. It cannot isolate a causal explanation for the false calls. [Mismatch by case and channel](mismatch.csv)

## Fits and permeability profiles

All 60,000 primary arm fits resolved. D, AB, AA had respectively 2,785 / 54 / 82 width-bound hits, 317 / 250 / 184 exact zero estimates, 310 / 0 / 0 upper P hits and no diffusivity-bound hits. Ambiguity required the tied P range to exceed 10⁻⁸ µm/ms. Counts were 1,318 / 1 / 0. The largest D range was only 2.84 × 10⁻⁷ µm/ms. AB's single flag was case 4 draw 150. Median whitened permeability sensitivities after projecting out width and diffusivity were 294.5 / 636.2 / 612.2 per µm/ms. These describe local slopes, without guaranteeing unique global recovery.

Across 537,000 arm fits, 18 of 36,144,000 attempts returned nonpositive status. Only the minus panel had an unresolved fit, D case 18 draw 764, both starts in cell 18. [Inference key minus-018-0750](../../work/r01/raw/minus-018-0750.npz), manifest index 876, received the failure penalty and a miss. The frozen 1% primary failure safeguard cleared. [Checks by panel](checks.csv) · [Example primary block](../../work/r01/raw/primary-000-0000.npz)

![Illustrative grid profiles with retained minima](permeability.png)

**Exploratory after unblinding.** [Retained minima](profiles.csv) summarize draw 0 in every primary case and arm, taking the best successful attempt across nuisance cells within each P interval. Bin −1 is the constrained zero face. Dots are minima within cells, not a continuous profile. The [sampled curves](profile_grid.csv) independently reconstruct three examples using P spacing .0005 plus retained P values, a .01 µm width grid, and analytic bounded minimization along each linear diffusivity segment. Lines connect samples. Dotted vertical marks indicate truth. The vertical scale is linear near zero and logarithmic above 1. The sampled minima differed from retained minima by at most .00138 χ². No fit or decision was replaced.

## Why the waveform contrast alone is insufficient

A and B have identical lag products [75, 20, −17, −16, −12] but adjacent squared-product sums 1,138 and 322. Peak-normalized spectrum discrepancy was 3.39 × 10⁻¹⁶. The three colored Gaussian controls differed by at most 1.11 × 10⁻¹⁶. Maximum gradient and slew in q units were .27768 rad/µm/ms and .22425 rad/µm/ms². [Channel peaks](peaks.csv)

All 40 case-axis low-b fits used positive real echoes. Fit log A minus log B through cubic order without intercept at b = .025, .05, .1, .2 and repeat at half those values. The largest absolute linear term shrank from 2.19 × 10⁻⁷ to 2.65 × 10⁻⁸. Half-grid quadratic terms ranged from −.01784 to −.000996, including nonzero sealed values. Maximum changes were 1.92 × 10⁻⁷ and 6.71 × 10⁻⁶ in inverse b and inverse b² units. Halving measures truncation sensitivity, without giving confidence intervals. [Coefficients](coefficients.csv) · [Complex echoes](echoes.csv)

![Paired signal differences and noise-only 95% bands](null.png)

The largest sealed |A−B| was .01621. The primary A−A noise-only 95% band was [−.00698, .00654]. Across three SDs the 2,000-draw variances differed from 2σ² by at most 4.06%. These bands illustrate noise scale only. Geometry alone can produce a visible contrast. The x imaginary component vanishes by reflection in the implementation. Maximum absolute imaginary test echo was .02618 on y. [Null checks](null.csv)

The nearest distinct AB test signals were cases 12 and 14, both w = 4, diffusivity 1.25, P = .0075 versus .015, rates .9375 versus 1.875 s⁻¹. Euclidean separation .02215 equals 8.86 nominal SDs in 20-dimensional signal space. This ranks noiseless panel distances, not observed misclassification probabilities. [All arms](closest.csv)

![Redistribution and well-mixed comparison](transport.png)

Starting with water concentration 1 inside and 0 outside, the diffusion-only solution allows return. At 10, 40 and 100 ms the largest interior departure from the well-mixed prediction (2 + exp(−3Pt/8))/3 was .02071 at 40 ms, P = .06, diffusivity 1.25. This is redistribution, distinct from first-exit survival and from the equilibrium target. [Concentrations and rates](transport.csv)

## Audit scope and next test

Independent checks covered shapes, units, finiteness, attempt status, best and sealed residual costs, tie selection, flags and all classification counts. Regenerating the first tuple of every 50-draw block from seed 614103 and the signed key scheme reproduced 10,740 observations to within 4.45 × 10⁻¹⁶ in signal units. An independent projected-slope check covered 180 fits. Recomputing paired resamples with multiplicity weights reproduced all interval endpoints to within 6.67 × 10⁻¹⁶. [Signed results](../../work/r01/reports/return01/results.json) · [Comparison log](../../work/compare.log) · [Stage time](stages.csv) · [Hardware, accounting and replay](provenance.md)

This idealized two-dimensional slit with fixed membrane area, equal intrinsic diffusivity, stationary density, matched relaxation and artificial waveforms cannot establish scanner feasibility, tissue specificity or biological exchange rates. A useful next study would freeze a new independent low-diffusivity sealed panel, vary permeability and diffusivity grid density separately, and size the repeat count prospectively to resolve false-call rates near 5%. Keep the present thresholds and results intact.

