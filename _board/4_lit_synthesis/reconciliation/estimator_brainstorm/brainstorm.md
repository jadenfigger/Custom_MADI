# When can MADI tell that exchange changed?

**Fund one independent check of a specific ambiguity before funding a new fitter or short scan.** I would build a rule that first tries to explain both measurements with the same outward rate, letting composition change. Report a direction only if all credible explanations agree. For now I would use it to identify comparisons to refuse. I would not rank people by it.

**The result that changed my recommendation** is an exact counterexample in the stored signals. Two samples can each pass the ADC screen, differ substantially on every fitted shell and still be equally consistent with a uniform 60 → 70 s⁻¹ change or with every component staying at 60. On four shells I can do this while keeping 84.6% of the baseline signal in the same dominant geometry. With more freedom in composition I can match even the nine-shell acquisition. These are constructed unresolved mixtures. They do not estimate how often this happens or explain the human reversal.

There is also real room to improve decisions on **single-geometry simulations**. A simple probability of direction raised worst correct calls from 19.7% to 45.9% at a lower worst false-call rate. Its attractive 86.0% conditional result after ADC screening broke when I moved signals between dictionary nodes. Both findings matter. There is information in the data that the current summary wastes, and a better summary can still be confidently wrong.

## One pair to keep in mind

**New calculation.** Consider a sample with several environments that contribute to one normalized signal. Assume their signals add, their baseline signal shares are the weights, and water does not cross between environments during encoding. Each environment can still have intracellular exchange. The weights need not equal anatomical volume fractions. Here is the [six-geometry example](interior.csv), rounded to percent of baseline signal. Geometry IDs are the supported dictionary indices used by Phase 1.

| ID | Nominal cell volume (pL) | Realized packing | Mix U (%) | Mix V (%) |
|---|---:|---:|---:|---:|
| 140 | 3.929 | .546 | 22.92 | 0 |
| 166 | 3.929 | .847 | 0 | 10.53 |
| 186 | 1.790 | .598 | 0 | 22.93 |
| 187 | 2.095 | .700 | 57.44 | 57.44 |
| 216 | 1.117 | .645 | 0 | 9.10 |
| 236 | 1.117 | .897 | 19.64 | 0 |

Sample 1 is U at 60. Sample 2 is either U at 70 or V at 60. In the first world every environment has a higher outward label. In the second, the mixture loses a tightly packed small-cell component, among other changes. The baseline-weighted mean packing moves only from .703 to .687. That small mean change hides a redistribution of 42.6% of signal mass.

| Normalized signal | 19 ms / 1500 | 49 ms / 2300 | 49 ms / 4250 | 49 ms / 6750 |
|---|---:|---:|---:|---:|
| U at 60 | .145591 | .076803 | .025597 | .011667 |
| U at 70 | .132802 | .064280 | .019697 | .008758 |
| V at 60 | .132802 | .064280 | .019697 | .008758 |

Diffusion weighting suppresses signal from water that moves farther. In these entries faster exchange reduces the protection from attenuation that restricted water enjoys. Altering the proportion of environments with that protection can produce the same loss. This is an explanation of the observed sign here, not a universal law of exchange.

**Deduction.** The last two rows agree to numerical precision before rounding. Under the same additive noise law the entire pair has the same distribution in both worlds. Every increase call in the first has exactly the same probability in the second, even after the same noisy ADC selection. A pointwise 5% false-call budget buys at most 5% correct increases there. More repeats of those means cannot fix exact equality. This extends the nuisance class beyond Phase 1. It does not change the original panel scores.

**How I found and challenged it.** For each common-rate signal matrix $S_k$ with one row per geometry, I solved a linear program for nonnegative unit-sum weights $u,v$ satisfying $u^T S_{70}=v^T S_{60}$. The first sample is identical by construction. I maximized the smaller of the two weights on a nominated anchor, scanning anchors from the noiseless passing same-geometry EVAL and adverse cases. This is an adversarial existence search. The rate label is uniform within each sample, so even the true component median differs between worlds.

- The [more concentrated example](witness1.5.csv) uses only 0.509–0.955 pL and shares 84.58% at one node. Only 11.61% of mass moves in total variation. It relies on packing up to .983. I would challenge that assumption first. The six-geometry example above caps packing at .90 and uses volumes within a factor of two of the anchor.
- For that six-geometry example, 10,000 illustrative independent Gaussian perturbations of the distinct component signals at SD .0003 gave median and 95th-percentile pair distances .34 and .59 at primary precision with weights fixed. This checks scale only. Shared streams, interpolation, systematic model error and true packing physics can behave differently. At the same thermal convention SIX gives distance 1.745 and the nine shells 3.036 for this **fixed rival**. That last number looked promising.
- **Reopening the acquisition question changed the answer.** Reoptimizing the mixture on all nine columns produced [another exact match](pass0.9_2.csv) with packing ≤.90, volumes 1.117–3.929 pL, and 1500 signals .1264 and .1150, both above .1054. The maximum nine-column discrepancy is below $10^{-10}$. It requires 64.9% mass redistribution. [Widening the volume range](pass0.9_4.csv) allows 59.0% at one shared node. This is a cost of generality, not evidence that a typical voxel contains such a mixture. The nine columns are 19 ms at 1500/2400/3450/4750/6000 and 49 ms at 2300/4250/6750/9850.
- A residual check alone misses the danger. On 2,000 fresh thermal pairs from the six-geometry example, the single-node profile rule below called an increase 28.75% of the time under **either** truth. Only 0.25% failed an absolute eight-coordinate 95% fit check. The more concentrated example was easier to flag (94.25% failed). Picking only the latter would wrongly vindicate residual screening.

## How the decision evolved

### 1. Is it worth optimizing the original task?

**Saved evidence.** The [decision record](../research_decision_record.md) reports 76/91 A1–A2 cortical reversals across 14 real first visits and 1/21 repeat reversals within each arm in seven participants. Stable anatomy, measurement errors or genuinely different timing sensitivities can all repeat. The [common-weight control](../../astra_campaign/reports/check_decision.py) pools geometry probabilities from the other six cases across arms. It makes both arms agree while giving median false gaps 19.87 and 22.92 s⁻¹ at fixed 60. Agreement with A8 cannot adjudicate truth either.

I checked the [frozen report](../phase1_dictionary_screen/reports/final.md) against [information](../phase1_dictionary_screen/results/report/information_summary.csv), [ceilings](../phase1_dictionary_screen/results/report/ceiling_by_stratum.csv), [noisy summaries](../phase1_dictionary_screen/results/report/noisy_summary.csv) and [amendment strata](../phase1_dictionary_screen/results/amendment/noisy/noisy_strata.csv). SIX and A3 both clear the necessary adjacent-rival distance in 42.68% of their worst EVAL stratum. A2+1500 reaches 47.32%, falling to 43.75% with independent geometry choices at the same three null rates. Its frozen worst matching ceiling .821 left room for optimism. The amendment followed pooled noiseless exposure and some amended EVAL information was visible before selection. All comparisons here are exploratory.

**Audit and rerun.** [The later calculation](../phase1_interpretation_check.py) asks a sharper question about just step+_same versus null60_down. Both use the EVAL row weights, equal edges within rows and half-edge shares at unchanged endpoints. The observation is the two stacked normalized vectors with independent Gaussian errors, common diagonal covariance per sample, SD $0.005\sqrt{64/N_j}/4$ at 16 effective repeats. There are no supplied geometry IDs, directional data, separate baselines or other voxel observations. The 5% cap is on either call averaged over this null. Bounding increases alone relaxes it.

For a step density $f$ and null density $g$, the excess of increase probability over twice its null probability is bounded by $1-\int\min(f,2g)$. At whitened distance $d$ the overlap is $\Phi(\log(2)/d-d/2)+2\Phi(-\log(2)/d-d/2)$. The linear program maximizes matched overlap subject to both mass capacities. Unmatched steps get perfect power. Dropping tiny overlaps and scaling the solution back to feasibility are conservative. The second check completes a greedy coupling preserving both marginals and reveals the same pair identity under either world. Conditional log likelihood ratios have means $\pm d^2/2$ and SD $d$. One global threshold spends 5% over the null mixture. Revealing that identity can only help. No optimality of the greedy matching is required. The two arguments use the same bank and Gaussian law.

[Reproduced bounds](check.txt) were .6828 and .6883 for A2+1500, .6307 and .6334 for SIX, with maxima .6923 and .6942 over designs. At 64 repeats A2+1500 gives .8385 and .8432, which settle nothing about feasibility. **Stop chasing 80% on all six original step strata at primary precision.** A ceiling minus an observed score is not recoverable power. A conditional claim among retained samples changes the denominator. A screen that simply abstains on exclusions still obeys the original bound.

### 2. Would using the correct noise width solve the remaining problem?

**Prediction in [initial notes](notes.md).** An overly broad likelihood could shrink the response. Alternatively, a sharply fitted weak signal can jump between distant explanations and make one global rate-gap threshold unusable.

I traced [fitting methods](../../../../docs/fitting_methods.md), [the fitter](../../../../madi/fitters.py), [voxel code](../../../../analysis/cdmd_cohort/finegrid/fit_gm_cohort.py), [the mask](../../../../analysis/cdmd_cohort/scripts/common.py) and [Phase 1 source](../phase1_dictionary_screen/src/). The cohort uses shell means divided by measured baseline, fixed amplitude, no fitted b0, cellular support .40–.99, no free-water atom. Log weights are log quadrature mass minus half squared standardized residual, normalized after subtracting the maximum. The regional statistic is the median of voxel posterior means. The cohort uses the refined grid. The primary screen uses 369 original geometries × 51 rates from 0 to 130. Neither quadrature mass nor the inverse sum of squared posterior weights measures independent repeats.

ORD uses .010934 everywhere. DW multiplies it by $\sqrt{64/N_j}$. TW starts at .005 with the same factor, **four times the primary SD**. Its saved SIX score rises from 6.7% to 10.4%. My matched width is .001768 on the two 32-direction shells and .00125 on the two 64-direction shells. It assumes known normalized thermal variance, no coherent error, exact predictions and homogeneous repeats. It is not an estimate of human precision.

**New paired test.** Same 200 draws per entry, same offsets and weights, same 16 CAL rows for cutoffs, no SEL optimization. Strictly exceed the largest of nine CAL weighted 97.5th percentiles of absolute score. No adverse cutoff tuning. Six step minima and nine null maxima appear separately as **correct / false percentages**. Wrong calls and abstentions both miss. The passing column uses the same global cuts, conditional on both noisy 1500 observations clearing the screen.

| A2+1500 rule | All EVAL | Passing EVAL | Adverse row |
|---|---:|---:|---:|
| ORD gap, saved | 19.7 / 3.2 | 37.5 / 5.6 | 6.4 / 9.4 |
| DW gap, saved | 27.5 / 3.0 | 53.3 / 5.8 | 15.4 / 13.6 |
| Matched mean gap | 2.4 / 2.7 | 0.2 / 0.1 | 0 / 0 |
| Matched posterior direction | 45.9 / 2.5 | 86.0 / 2.6 | 79.6 / 4.0 |
| Full profile | 45.6 / 2.2 | 87.0 / 3.4 | 81.0 / 4.8 |
| Specified endpoints | 49.3 / 2.8 | 92.0 / 2.5 | 88.9 / 3.8 |

[All strata and cutoffs](original.csv) · [Wider packing and neighboring-volume challenges](broad.csv)

The matched mean needed **32.58 s⁻¹** to protect against null tails, compared with 10.97 for ORD and 9.21 for DW. Even identical-geometry nulls at 70 gave 2.65% exceedance on EVAL. The mean rule punishes precise cases for the instability of weak ones. Recalibrating only on passing CAL observations in a paired 40-draw check recovered just 10.2% worst conditional correct. Dividing the gap by the root sum of posterior variances recovered 84.3% with the global calibration in that subset. This reopened a very simple repair.

**What changed in the score?** From exactly the same matched posteriors, sum products of marginal rate masses over $k_2>k_1$ and separately $k_2<k_1$. Take the larger with its sign, leaving equal-rate mass unassigned. The empirical cutoff was .9212. This uses uncertainty and asymmetry without a new forward model. It does not put a scientifically justified prior atom on equality. Grid spacing changes ties. A posterior probability cutoff is not automatically a false-call guarantee.

For the genuinely different profile test, minimize whitened squared residual over geometry independently at every rate for each sample. Call these arrays $D_1,D_2$. Let $L_+$ minimize their sum over $k_2\ge k_1$, and $L_-$ over $k_2\le k_1$. Score $L_- - L_+$, positive for increase. Equality belongs to both. Cumulative minima search every branch exactly on the grid. The cutoff was 3.898. The endpoint version compares only (60,70), (70,60) and the best of three equalities. Give the winning direction its margin in squared residual over the better of equality and the opposite direction, zero if equality wins. Its .959 cutoff is separately calibrated. The endpoint gain buys strong prior knowledge of the possible changes. It cannot classify general rates safely by assumption. Neither score uses true packing direction, row or ADC truth. Flexibility can fit noise, so I used simulated nulls for each score.

### 3. Is the ADC screen finding exchange-sensitive tissue?

**Prediction.** If the main difference is fractional sensitivity, dividing the size of the response by signal amplitude should preserve the split. If the large-cell rows mostly run out of signal, that split should shrink. I used the norm of the whitened 60 → 70 vector divided by the norm of the whitened 60 vector. This diagnostic uses truth. It cannot be supplied to the decision rule.

[Same-packing EVAL calculation](geometry.csv), weighted medians except where indicated. The two extreme groups are defined by noiseless eligibility. The other 2.26% change status.

| Quantity | Both pass | Neither passes |
|---|---:|---:|
| Weighted share | 50.42% | 47.32% |
| Nominal volume range, pL | .066–3.36 | 2.10–56.87 |
| Signal norm at 60, in noise units | 183.9 | 23.3 |
| Rate displacement in noise units | 18.86 | 2.30 |
| Fractional displacement | 10.89% | 9.96% |
| Distance to same geometry at common 65 | 13.39 | 1.64 |
| Distance to closest adjacent null | 8.29 | .59 |
| Fraction clearing 2.4865 | 92.92% | 1.01% |
| Same fraction without weights | 93.33% | 1.79% |

The raw displacement concerns one sample. The last distances stack both. A large part of this split exists even with known geometry. Equalizing the initial norm diagnostically gives median scaled displacements 8.19 and 7.49. That creates no extra precision in an observation. Geometry freedom then costs more separation. Amplitude, curvature and packing covary here, so this does not identify a cellular mechanism. The saved amendment's 19/1500 response of −.01041 versus −.00621 at 19/2400 also supports amplitude leverage. Acquiring, fitting and selecting on this shell have separate consequences.

**Selection test.** The operational proxy requires both observed normalized signals ≥ $e^{-2.25}$, with the same noise entering fitting. It retains 49.18%, 50.55% and 51.38% for increasing rate with falling, same and rising packing respectively. Even the 92% conditional endpoint result leaves about half the original comparisons unanswered. The adverse row passes throughout. For ORD, same-packing correct calls were 58.48% after noisy selection versus 58.44% under oracle selection. The main effect here is a change of population. Worst conditional null errors rise above 5% for ORD and DW. This small oracle/noisy difference need not survive noisy baseline division or actual per-voxel masking. The [saved ADC analysis](../phase1_dictionary_screen/results/amendment/adc/) reports 52.4% to 49.9% retention by geometry from 60 to 70 and loss of the entire largest-volume tertile at 60. A screen can remove the very change under study.

### 4. Could we salvage the screened rule by allowing intermediate packing?

**Attack.** I expected the full profile to travel better than a restricted classifier. I reused draws 0–19 and 100–119 in matched pairs, recalibrating on their original CAL nodes and locking the cuts for stress. I moved each row's two endpoints halfway toward their neighbors, tapering linearly to zero shift at its center. These are convex combinations of neighboring signals at each rate. This preserves order and changes edge sizes. It is an interpolation stress or an unresolved mixture, never independent ground truth. Separately I multiplied just the measured 1500 signal by 1.01 in both samples, including its noise. This is one bias scenario, not a measured scanner error.

| Rule and calibration | Passing EVAL nodes | Shifted | +1% at 1500 | Shifted adverse |
|---|---:|---:|---:|---:|
| Standardized gap, all CAL | 84.3 / 3.4 | 67.9 / 25.1 | 82.8 / 8.1 | 67.3 / 25.4 |
| Direction probability, all CAL | 85.4 / 2.8 | 69.2 / 23.7 | 83.9 / 5.5 | 66.8 / 26.8 |
| Endpoints, all CAL | 91.9 / 2.9 | 64.0 / 15.4 | 89.6 / 4.0 | 57.1 / 17.1 |
| Profile, all CAL | 86.1 / 3.2 | 69.4 / 26.4 | 84.5 / 7.9 | 67.1 / 30.0 |
| Profile, passing CAL | 84.5 / 1.9 | 66.8 / 23.5 | 82.2 / 5.3 | 60.7 / 27.9 |
| Profile over packing segments, passing CAL | 74.2 / 3.4 | 74.2 / 3.0 | 74.2 / 7.7 | 55.7 / 4.3 |
| Same on refined bank, passing CAL | 75.8 / 3.3 | 72.6 / 8.1 | 73.0 / 8.0 | 50.0 / 4.3 |

[Nodes](subset.csv) · [Shift](shift.csv) · [Bias](bias.csv) · [Segment stress](segmove.csv) · [Refined stress](finemove.csv)

Even shifted **identical** geometries at 70 gave 14.54% false calls under the original profile. Different packing between samples is not necessary for the failure. Fluctuations around a badly represented signal can swap which rate branch wins. A finer grid is not automatically safer.

**Revisit the discarded profile.** I projected each observation onto every line segment joining adjacent packing nodes within a volume row at each rate, allowing different positions for both samples. This repairs much of the false-call inflation at a substantial cost in power. The interpolated stress lies exactly on these segments by construction. The refined bank uses a different interpolant, and its segments need not contain those same chords. On the original segments the endpoint method actually reaches 80.1 / 3.4 on shifted passing EVAL but 68.9 / 8.9 on the adverse row. This is my strongest rejected alternative. Reopen it for a genuinely specified endpoint experiment if fresh intermediate geometries and the adverse family both pass, including coherent error. If the simple posterior direction score meets the same safety and power requirements, use it.

**A further check on the physics.** I allowed mixtures over local triangles in log volume and log extracellular fraction, separately for each sample. [Paired results](triangles.csv) use the noiseless passing subset and all original nodes as possible rivals including the adverse row. For unchanged packing, allowing these local mixtures drops the fraction clearing 2.4865 from 86.8% to 83.0% on EVAL but from 100% to 35.7% on the adverse row. For geometry 191 (1.307 pL, packing .487), a 60 → 70 step has closest single-node common-rate distance 2.659. A rival at 65 for both samples reaches 2.068 by mixing nodes 185/192 and 196/190 respectively. See [weights](rivals.csv). This motivated the exact mixture search above. A triangular patch is one interpolation assumption. As a set of noncommunicating mixtures its signal arithmetic is exact under the stated weights.

## What I would implement

**Target first.** Prioritize direction of a uniform outward-label change in controlled samples. Return a set of compatible differences alongside it. Magnitude needs coverage and bias checks over other rates. Evidence for practical equivalence requires a predeclared tolerance $\epsilon$ and a nonempty set wholly inside $[-\epsilon,\epsilon]$. A set covering large increases and decreases means insufficient information. An empty set means that the model or error budget failed. An equality fit alone never proves equivalence.

**Conservative reference algorithm.** Input two shell vectors in the recorded order, a joint covariance estimated independently for the actual reconstruction, a validated forward bank, and an independently justified range of compositions. Start with the stated Gaussian law for benchmarks. Allow one common label within each sample but arbitrary nonnegative baseline shares summing to one over the allowed geometries. For candidate rates $a,b$ compute

$$
R(a,b)=\min_{u,v}\left\|\Sigma^{-1/2}\left(\begin{bmatrix}y_1\\y_2\end{bmatrix}-
\begin{bmatrix}S_a^T u\\S_b^T v\end{bmatrix}\right)\right\|^2 .
$$

Use a constrained quadratic solver with simplex constraints. Add bounds on composition change only from outside information, for example an independently validated upper bound on $\|u-v\|_1/2$ in a paired preparation. Without that evidence leave the weights independent. Under independent errors solve each rate once per sample. Search all rates and keep disconnected solutions. A specified single-environment class instead uses the profile over admissible geometries. For a continuous claim refine volume, packing and rate, bound interpolation error and widen the allowed predictions accordingly. Until then the certificate applies only to the stated set.

Keep all $b-a$ with $R(a,b)\le\chi^2_{m,.95}$ where $m$ is the number of stacked independent whitened coordinates (8 for four shells, cutoff 15.507). Call only if the entire nonempty set is strictly positive or strictly negative. At the true pair the minimized residual is no larger than the measurement error's squared norm, hence at least 95% unconditional inclusion under a correct known Gaussian law. No subtraction of fitted parameters or asymptotic likelihood-ratio assumption is needed. An arbitrary number of incorrect model families can still invalidate coverage. Under unknown covariance, shared drift, magnitude reconstruction or noisy selection, simulate the complete observation and selection process and check simultaneous coverage and conditional safety on independent blocks before claiming either. A nuisance bound learned from the same pair loses this justification.

This is a **refusal benchmark**. Even with only packing segments, its worst passing correct rate on shifted EVAL was 54.4% at 0.22% worst false and only 13.6% correct on the adverse row ([strict rows](segmove.csv)). The full convex mixture set may be much less informative. I tested exact witnesses for that enlarged family, not a full operating curve. For more power I would compare the calibrated profile margin and posterior sign to this reference. Require independent worst-stratum calibration, explicit coverage including refusals and repeatable gain before paying for complexity. For selected use calibrate within selected nulls, show retention separately by condition, and charge refusals to the original denominator too.

**What transfers from the literature.** [Rafipoor et al.](https://pubmed.ncbi.nlm.nih.gov/35803473/) already compare change hypotheses under degeneracy. [Kor et al.](https://pubmed.ncbi.nlm.nih.gov/40800990/) include combinations and continuous microscopy covariates. A sparse-change prior could rank our identical explanations, but the preference would come from that prior. Include a simulation-based joint-change classifier if pursuing a methods claim. [Kuusela and Stark](https://doi.org/10.1214/17-AOAS1053) construct compatible spectra and project them to quantities of interest in particle physics. That inversion of a fit test transfers. Their Poisson observation model and shape restrictions do not. Here a fixed-rate signal mixture is convex but the union over unknown rates need not be. [Jallais et al., §4.2](https://doi.org/10.1162/IMAG.a.1317), checked against the [local primary text](../../../../docs/papers/extracted/jallais_2026_bayesian_exchange_restriction.txt) and [distillation, guards 1–6](../../../../docs/literature/master_distilled.md), report a NEXI mean MAP shift from 46.26 to 5.51 ms with stricter posterior-width filtering. That width is relative to prior span. This is a warning about voxel selection in another model, not a cortical truth estimate or a validation of ADC filtering. I claim no novelty for direct change inference, uncertainty filtering or confidence-set projection.

### What would make this a human comparison?

The [simulation convention](../../../../docs/deviations_from_paper.md) calibrates an ensemble label using a mean of cell area-to-volume ratios. At fixed permeability a geometry change can itself alter efflux. Even for stationary well-mixed exponential two-site exchange, the two-way time is $(1-f)/k_{io}$ for participating inside fraction $f$. Permeability, apparent filter recovery and the reciprocal of a population mean lifetime are separate quantities.

A plausible competing explanation is that the two timings weight genuinely different escape modes. For a positive sum of exponential deficits the instantaneous log-decay rate declines with slope equal to minus the current weighted variance of rates. A fast-plus-slow specimen can cross a single-rate specimen. This is an illustration, not a diffusion signal identity. Test noise-free matched-weighting, matched-visibility observables in a mixed-mode family and predict an omitted timing before attributing a crossing to inversion. If no shared scalar predicts those measurements, abandon the common-rate interpretation and report protocol-specific signal differences with their measurement uncertainty.

For heterogeneous regions define the target, for example the median true voxel label on a fixed anatomical population. Preserve voxel data. A mixture of resolved voxels need not be ambiguous when their separate vectors are observed. A within-voxel mixture can remain ambiguous even then. If rates differ inside a voxel, specify the target weights and extend the bank to geometry–rate mixtures or decline that voxel-level target. Bound missing voxel contributions instead of silently dropping them. Simulate paired regions with composition shifts, spatial dependence, shared baseline, angular sampling, distortion, motion, partial volume and relaxation. Replay masking, voxel inference and regional aggregation in order. Use participant-level validation, independent visits/sites and known-label controls. Measure actual residual covariance including 1500 and 4250. The 16 repeats here are neither 16 arbitrary cortical voxels nor a posterior candidate count. No change to human rankings is warranted.

## Reproduction and limits

Run from this directory in PowerShell with NumPy, SciPy and pandas. The check imports Phase 1 read-only. The scripts write tables locally. The approximate posterior neighbor truncation omits terms more than 72 log-likelihood units below the best and checks a subset against dense quadrature. The shortened stress run uses normalized weights for 40 draws. In segment files the auxiliary empty indicator is a model diagnostic only. Its null false column records empty frequency, not a directional call.

~~~powershell
python -B ../phase1_interpretation_check.py | Set-Content check.txt
python -B test_rules.py
python -B geometry.py
python -B stress.py
python -B continuous.py
python -B sanity.py
python -B triangles.py
python -B mixture.py
python -B attack.py | Set-Content attack.txt
python -B nine_check.py
python -B verify.py | Set-Content verify.txt
~~~

Phase 1 seed 20261212, sample 2 offset 100 modulo 200. Perturbation seed 20261213 and witness check seed 45001. [Numerical checks](sanity.py) compare pruned searches to brute force. [Attack output](attack.txt) includes the unscreened nine-shell solution whose second signal fails ADC. [The constrained search](nine_check.py) adds a .115 floor to both samples. [Verification](verify.txt) uses full-precision saved weights. The same signals serve as truth and candidates, neighboring entries share streams, and draws and reversed pairs are reused. These percentages are descriptive. Forty draws and one adverse row are especially poor grounds for certifying tails. No trajectories, human refits or training were run.

## One decision experiment, not yet launched

**Freeze the six-geometry U/V example above.** Ask whether an independently generated four-shell pair still defeats pointwise discrimination, and whether the extra five measurements rescue that particular comparison. The most valuable result against my recommendation would be clear separation on four shells after independent forward verification, with the simple posterior direction rule also passing controls.

1. Regenerate the six geometries at 60 and 70 with direct nine-column waveforms, independent walker streams and independently checked packing and rate calibration. Keep the listed weights fixed. Use four independent batches per entry to start, 48 vector batches total. Budget one analyst day for setup and scoring plus 48 times the measured cost of the first batch, with a predeclared doubling cap of 96 batches. No measured walker runtime is available. Use 2,000 cheap Gaussian pairs per world per sign for descriptive decision scores. Batch uncertainty is separate from measurement noise.
2. Compare A2+1500 against the nine-shell parent, explicitly paying 192 versus 512 DWIs. Score the frozen posterior direction rule and the compatible-set refusal on four shells. Include U60/U60, V60/V60, U60/V60, reversed order, the uniform step, and a pure anchor step and null. Keep the same denominator before screening. Check baseline and 1500 bias separately. Refit nuisance rivals only as a labeled secondary search after scoring the frozen pair.
3. Predefine simultaneous bounds on whitened mean differences using independent simulator batches, including a discretization allowance checked by a smaller time step. For example, under approximately normal batch means use Bonferroni componentwise t intervals across the nine differences and both planned looks, propagate the box extrema to distance, and withhold judgment if convergence or that approximation is doubtful. With known common covariance, $d_* = \Phi^{-1}(.95)+\Phi^{-1}(.80)=2.4865$ is necessary even for an observer told the two rival identities.
4. **If the four-shell upper limit is below 2.4865**, publish a conditional refusal for this pair. If nine clears it from below, test the reoptimized nine-shell witness before buying more shells. If both upper limits fail, seek independent composition information or retain resolved measurements. **If the four-shell lower limit exceeds 2.4865**, retire this particular obstruction as evidence against the independent simulator. Reopen the simplest calibrated rule only if its step and null controls also meet 80% and 5% with simultaneous limits. Separation alone does not establish power. **If intervals overlap the boundary**, use the one budgeted refinement or report unresolved. No outcome here certifies general cortical ranking.
