# Can a shorter diffusion MRI protocol preserve a meaningful difference between people?

**Research decision record · Version 2 · 12 December 2026**  
**Canonical location:** repo root since 2026-12-13 (moved from `analysis/astra_campaign/reports/`); the earlier root reorganization log (RDR-001) is preserved in [docs/provenance/reorg_log_2026-12.md](docs/provenance/reorg_log_2026-12.md).  
**Decision for the next sprint** — Test whether spending the same number of diffusion-weighted volumes across two diffusion times improves the ability to detect a known change in apparent outward exchange without mistaking cell packing for exchange. Start with the existing MADI data and dictionary. Defer new production simulations and any recommendation to replace a human protocol.

Two observations set the priority.

* **Human observation.** Two three-shell fits to the same 14 people put 76 of 91 cortical comparisons in opposite order. Even among the 27 pairs separated by more than a repeat-based margin in both fits, all 27 reversed. Neither fit tells us the true order.
* **Constructed counterexample.** In eight noiseless dictionary cases with exactly the same outward rate, forcing common geometry weights made the two fits agree on all 28 pairs. Every ordering ran opposite to packing fraction. Median spurious gaps reached 19.9 and 22.9 s⁻¹. An intervention that looked like a successful repair made the rate differences much worse.

**This overturns the previous advancement rule.** Retire “reduce discordance from 76 to at most 38 pairs while preserving spread.” A shared confound can pass both conditions. Keep geometry reweighting as a way to diagnose the estimator. The useful paper would predict, before acquiring a cohort, which protocol and fitting choices preserve a specified difference, which produce false differences, and where there is too little information to compare people.

For a Master's project I would fund the **equal-budget comparison of three shells with 64 directions versus six with 32**, with a short test of the estimator first. The physical bet is that sampling both times at more weightings can separate the signal change caused by exchange from changes caused by packing, even after losing angular precision. If the extra shells fail that test against a well-chosen mixed three-shell protocol, recommend the simpler design only where it passes the same controls. A useful negative result specifies when to decline the comparison.

[Human evidence](#1-what-the-human-data-establish) · [Counterexample](#2-how-perfect-agreement-can-be-wrong) · [Mechanism](#3-what-can-be-attributed-to-geometry) · [Experiments](#4-the-next-experiments-in-decision-order) · [Prior work](#5-what-would-make-this-a-paper) · [Decision ledger](#6-return-here-after-each-test)

## 1. What the human data establish

The MGH Connectome Diffusion Microstructure Dataset (CDMD) provides phase-corrected real data for 14 participants, seven with a same-day repeat after repositioning. All results reported here are retrospective development analyses. The endpoint is the **median across cortical gray matter voxels of the voxelwise posterior mean MADI $k_{io}$**. The input is a normalized, direction-averaged diffusion signal. The original analysis fixed the baseline, used a Gaussian working width of 0.010934 and quadrature weights, restricted intracellular volume fraction to 0.40–0.99 and excluded the free-water atom. The refined grid interpolated the original simulations in density and volume.

**What a rate means here.** The MADI coordinate $k_{io}$ is a one-way outward rate in s⁻¹. In a stationary, well-mixed two-pool model with detailed balance, the one-way mean residence time is $\tau_i=1/k_{io}$ and the two-way relaxation time is

$$
t_{ex}=\frac{1}{k_{io}+k_{oi}}=\frac{1-f_i}{k_{io}}.
$$

Times in this equation are seconds. The fraction is the equilibrium water fraction among the exchanging pools. A neurite signal fraction, a geometric whole-cell fraction and a relaxation-weighted fraction at TE 77 ms can differ. Excluded macromolecular volume and differences in compartmental $T_2$ matter. The conversion also presumes a consistent rate definition and simulator flux calibration. It does not identify permeability, active transport or the apparent recovery rate AXR of filter exchange imaging. Human results below concern a fitted coordinate.

### What was actually fitted

The pulse duration was 8 ms and the echo time was 77 ms. Columns give pulse separation $\Delta$ and diffusion weighting $b$ in s/mm². Counts come from the real-data preparation sidecars and arm files. A subscript in parentheses is the number of diffusion-weighted volumes averaged per shell.

| Arm | 19 ms | 49 ms | Nominal DWIs | First-visit pairs opposite to A8 |
|---|---|---|---:|---:|
| A1 | 2400 (64), 4750 (64), 6000 (64) | — | 192 | 84/91 |
| A2 | — | 2300 (32), 4250 (64), 6750 (64) | 160 | 12/91 |
| A3 | 2400 (64), 6000 (64) | 4250 (64) | 192 | 24/91 |
| A4 | 4750 (64) | 2300 (32), 6750 (64) | 160 | 30/91 |
| A6 | 1500 (32), 2400 (64), 3450 (64), 4750 (64), 6000 (64) | — | 288 | 77/91 |
| A7 | — | 2300 (32), 4250 (64), 6750 (64), 9850 (64) | 224 | 11/91 |
| A8 | All five A6 shells | All four A7 shells | 512 | Reference only |

The full acquisition had 16 diffusion-weighted shells. **A6 and A7 use five and four of those shells.** A7 stops at 9850. The fits reused a baseline averaged over 50 volumes. One [recorded exception](analysis/cdmd_cohort/outputs/shell_deviations.csv) is the second scan of sub-002, with 60 volumes at 6000. Nominal directions need not remain identical after motion correction. A1 and A2 differ in timing, weighting and cost. Neither is a shortened version of the other. Comparing them tests interchangeability. Comparing a subset to A8 tests fidelity to an overlapping reference and can benefit from shared noise.

### Repeatability, ordering and resolution

| Cortical comparison | Opposite order | Spearman $r_s$ |
|---|---:|---:|
| A1 versus A2, first visits | 76/91 | −0.824 |
| A1 first versus A1 repeat | 1/21 | +0.964 |
| A2 first versus A2 repeat | 1/21 | +0.964 |
| A1 first versus A2 repeat | 20/21 | −0.964 |
| A2 first versus A1 repeat | 20/21 | −0.964 |

Of 21 pairs in the repeat subset, 19 kept their order across visits in both arms. All 19 reversed between arms. This is a selected subset of seven people. The crossed comparisons reuse those people. The additional seven participants without repeats had 17/21 opposite pairs on their first scans. Leaving out one of the 14 at a time gave first-visit $r_s$ from −0.896 to −0.780. Shared within-visit noise alone is an inadequate explanation. Stable anatomy, tissue mixtures, subject-specific acquisition effects and the fitting rule remain plausible.

**How large are the gaps?** For each arm, let $d_i$ be repeat minus first visit for the seven rescanned people. Define a repeat error scale $s_w=\sqrt{\sum_i d_i^2/(2n)}$, observed spread $s_b$ as the sample SD across 14 first visits, and a screening margin $m=1.96\sqrt{2}\,s_w$. This RMS convention includes systematic visit shifts. The factor 1.96 is a descriptive choice motivated by independent, equal-variance Gaussian errors. Seven repeats cannot calibrate a 95% decision guarantee. The ratio $R=s_b/s_w$ includes measurement noise in its numerator and is not an intraclass correlation.

| Arm | First-visit median | $s_b$ | Mean visit shift | $s_w$ | $R$ | Margin $m$ |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 59.83 | 2.34 | +0.83 | 0.84 | 2.77 | 2.34 |
| A2 | 62.32 | 2.59 | −1.28 | 1.03 | 2.52 | 2.86 |
| A3 | 69.10 | 2.60 | −1.58 | 1.16 | 2.23 | 3.22 |
| A4 | 62.06 | 1.29 | −0.68 | 1.41 | 0.92 | 3.90 |
| A8 | 70.98 | 5.29 | −3.02 | 2.72 | 1.95 | 7.53 |

All columns except $R$ are in s⁻¹. The means of the visit shifts matter even when the rankings repeat well.

| First-visit A1 versus A2 screen | Opposite / included | Excluded / 91 |
|---|---:|---:|
| All pairs | 76/91 | 0 |
| A1 gap exceeds its margin, regardless of A2 | 39/40 | 51 |
| Both gaps exceed their respective margins | 27/27 | 64 |
| Both exceed twice their margins | 8/8 | 83 |

Leaving out one repeat at a time **when estimating the margins**, then screening all 91 pairs, retained 24–31 pairs. All retained pairs reversed in every run. In each crossed-visit comparison 8/21 cleared both margins and all eight reversed. The result extends beyond near-ties, with substantial loss of coverage. Selecting on both outputs favors large differences and cannot estimate prospective performance. For future replacement tests fix eligibility by an independent reference or the known simulated change. Report results on all pairs alongside any screen. A4 illustrates why this matters. It disagrees with A8 on 30/91 pairs, yet only two pairs clear both margins and those two agree.

**Checks against overgeneralization.** The original grid gave 76/91 opposite in real data. A6 versus A7 gave 70/91. Replacing the cortical median by a mean gave 65/91. The A1–A2 correlation was −0.820 in caudate, −0.160 in putamen and −0.235 in cerebellar cortex. Median fitted intracellular fraction and volume correlated positively across arms (+0.899 and +0.811). On the original grid, magnitude reconstructions gave −0.851 in the same 14 and −0.308 in the additional 12 (42/66 opposite). These magnitude analyses lacked a dedicated noise-floor correction. The 12 have already been examined. They can test a locked new analysis as a secondary check, but cannot become an untouched cohort.

## 2. How perfect agreement can be wrong

The main challenge in the [independent audit](analysis/astra_campaign/reports/audit.txt) was that fixing the full geometry distribution also fixes the distribution of intracellular packing. With less intracellular water or more CSF partial volume, a darker high-weighting signal could then be explained by assigning a higher rate in both arms. That is a testable failure mode.

**New noiseless check.** Take the original dictionary's nominal cell volume nearest 1 pL (0.95464 pL), every supported density at that volume, and the rate label 60 s⁻¹. This gives eight geometries with realized fractions from 0.443 to 0.955. Feed their own three-shell signals back into the original Bayesian estimator. Compare its ordinary posterior to two ways of fixing geometry weights while retaining each signal's conditional rate estimates.

| Geometry weighting, all true labels 60 s⁻¹ | A1–A2 opposite | Median absolute false gap A1 | Median absolute false gap A2 |
|---|---:|---:|---:|
| Ordinary posterior | 11/28 | 3.34 | 3.89 |
| Fixed geometry marginal of the quadrature prior | 0/28 | 10.49 | 15.75 |
| Shared average posterior from the other six cases, pooled across arms | 0/28 | 19.87 | 22.92 |

Gaps are in s⁻¹. Both fixed-weight comparisons ordered all 28 pairs inversely to packing in both arms, with no ties. At 70 s⁻¹ the last row again gave 0/28 opposite and false gaps of 19.40 and 23.33 s⁻¹. The prior version gives each case a single score. The last version uses a different reference for each pair. Both fail. The example spans a broad packing range and may force conditional rates far outside a case's supported geometries. It establishes a counterexample to the repair criterion, without establishing the source or magnitude of the human effect.

**Positive control.** Now change only the rate label, keeping each geometry fixed. The ordinary posterior rose for just 3/8 A1 cases versus 8/8 A2 cases for the 60 to 70 step. To avoid making the case on one volume, repeat across every original geometry, counting each once.

| Imposed step, s⁻¹ | A1 positive / 369 | A1 median fitted step | A2 positive / 369 | A2 median fitted step |
|---|---:|---:|---:|---:|
| 20 → 25 | 307 | +2.28 | 331 | +3.63 |
| 50 → 60 | 307 | +1.57 | 345 | +2.38 |
| 60 → 70 | 301 | +1.25 | 344 | +1.84 |
| 70 → 80 | 296 | +0.87 | 342 | +1.46 |

There were no ties. Even in this favorable setting, a positive response can be far smaller than the imposed change. For 60 to 70, 68 A1 responses and 25 A2 responses ran backwards. These counts weight grid points equally and use the same Monte Carlo signals for generation and fitting. They are **estimator checks**, with no independent physics, biological population weights or measurement noise. They do not select a winning arm. They do identify a cheap test that should precede any more expensive design search.

## 3. What can be attributed to geometry

**A useful distinction.** Brightening a measured echo, changing a simulated rate and comparing two people are three different interventions. A brighter echo may change which rate the estimator prefers at each geometry. It can also move posterior weight to geometries with very different conditional rates. Those effects can oppose one another. The direction of a simulated rate change depends on how *all* echoes move together.

For a fixed prior and support, let $L$ denote the likelihood or the positive weight function actually used and $K(y)=E[k\mid y]$. Differentiating the normalized weights gives

$$
\partial_{y_j}K=\operatorname{Cov}\!\left(k,\partial_{y_j}\log L\mid y\right).
$$

For a Gaussian fit with fixed covariance $\Sigma$ and fixed baseline, the score is $\Sigma^{-1}(S-y)$, where $S$ is the candidate signal. With independent errors this reduces to $\operatorname{Cov}(k,S_j\mid y)/\sigma_j^2$. Recompute the score for other amplitude and noise models. Use finite changes across clipping, changing support or nondifferentiable boundaries. Neither this derivative nor its sign is a physical derivative of signal with respect to permeability.

### What the simplified fit showed

For each participant, fit the three **regional median signals** instead of summarizing voxel fits. These operations do not commute. Different voxels can supply the median at different shells. The 0.010934 width is a working discrepancy, with no calibration as the standard error of a cortical median. Group the dictionary by nominal density and volume $g$. Total covariance divides the local response into the mean within-geometry response and the response due to changing geometry weights.

| Refined proxy, first-visit column medians in s⁻¹ per +0.001 normalized signal | Within geometry | Between geometries | Total |
|---|---:|---:|---:|
| A1 at 6000 | −0.114 | +1.442 | +1.332 |
| A2 at 6750 | −0.107 | −0.596 | −0.704 |

Separate medians need not add. Directly adding 0.001 raised A1 by 1.26–1.36 and lowered A2 by 0.54–0.74 s⁻¹ in the 14 first scans. The *between* term switches sign. The two measurements differ in weighting as well as timing.

For natural differences, write $p_i(g)$ for the posterior mass and $\mu_i(g)$ for the mean rate at geometry $g$ for case $i$. With bars denoting the average of the two cases and $\Delta$ denoting their difference **in this equation only**,

$$
K_i-K_j=\sum_g\bar p(g)\,\Delta\mu(g)+\sum_g\Delta p(g)\,\bar\mu(g).
$$

This symmetric identity shares the interaction equally. On the refined grid the full proxy gave 81/91 opposite pairs versus 11/91 using only the first term. Repeats gave 19/21 versus 2/21. The original grid gave 80/91 versus 11/91 and 20/21 versus 2/21. First-visit median within-arm geometry overlaps were 0.918 and 0.947. The first term uses **pair-specific and arm-specific** weights. It supplies neither a common population ordering nor an estimate of how many human comparisons are correct.

**New sensitivity check on the proxy.** With refined-grid widths 0.005, 0.010934 and 0.020, the A1 high-$b$ derivative was positive and A2 negative in all 14 cases, with 79, 81 and 81 opposite pairs respectively. At 0.001 the counts fell to 62/91 on the refined grid and 41/91 on the original. A thermal-only illustration using $0.005\sqrt{64/N_j}$ gave 80/91 on the refined grid. Simple direction weighting alone did not cure this proxy. The narrow-width result makes interpolation and prior sensitivity worth checking before interpreting any apparent improvement.

### How to separate packing from size

With density $\rho$ in cells/µL and volume $V$ in pL, $v_i=10^{-6}\rho V$. A useful parameterization uses $u=\log v_i$ and $v=\log(\rho/\rho_0)-\log(V/V_0)$, where the constants set units. The second coordinate trades size against density at fixed packing. Orthogonality of the coordinate directions in log space does not imply independent posteriors or known tissue fractions.

**Implementation constraint discovered in the files.** The original grid has 369 geometries and 369 distinct realized fractions. The refined grid has 1,463 and 1,463. Each has 51 rates per supported geometry. Exact grouping by realized $u$ leaves a single geometry in each group. Replacing $p(v\mid u)$ on that grid would silently do nothing.

Start with prespecified fraction bins of width 0.02, repeat at 0.01 and 0.04 with half-bin offsets, and report within-bin fraction drift, occupancy and unsupported mass. With bin $B$ and score $h=\partial_{y_j}\log L$, write $\mu_g=E[k\mid g,y]$, $h_g=E[h\mid g,y]$. Suppressing conditioning on the data, total covariance gives

$$
\operatorname{Cov}(k,h)=
E_g\operatorname{Cov}(k,h\mid g)
+E_B\operatorname{Cov}(\mu_g,h_g\mid B)
+\operatorname{Cov}(E[k\mid B],E[h\mid B]).
$$

These are rate changes within geometry, geometry changes within a packing band, and shifts across bands. The split is exact for the chosen bins. The physical interpretation of the middle term is approximate. If it depends on bin edges, test a small independently checked constant-fraction transect before interpreting it. A stable correlation with estimated packing or high-$b$ signal is a warning. A fixed-rate control like Section 2 is the decisive falsifier.

## 4. The next experiments in decision order

### First, check the estimator and explain the original outcome

Run two small checks together. One asks what moves the actual human endpoint. The other asks whether those same settings produce a usable response to known changes. Do not choose a likelihood width, mask or prior by maximizing human agreement. Use repeat residuals and independent calibration data to specify plausible noise models. Keep model discrepancy separate from thermal variance and account for the covariance introduced by dividing all shells by the same baseline.

1. **Replay the voxel fits.** Use the same deterministic, spatially stratified 256 voxels per scan across arms for an implementation pilot. Reproduce the stored posterior means at their saved indices. Record maximum error, shell order, baseline, counts and exclusions. Increase the nested sample and confirm the final A1/A2 analysis on the full masks. Report the effect of excluding the repeat with missing directions. Analyze cortex first, then caudate, putamen and cerebellar cortex as strong and weak controls. All four patterns are already known.
2. **Perturb and reaggregate.** Apply ±0.001 and ±1% to each shell separately, plus a shared ±1% baseline perturbation and an additive all-shell offset. Use fractional changes only where meaningful. Recompute each regional median after every intervention. For fixed voxel weights, conditional rates, and packing bands, change one component at a time. Average over all update orders to allocate interactions. Report signed changes in s⁻¹. A median of derivatives can give the wrong answer.
3. **Challenge nuisance attribution.** For each voxel retain its own packing-band masses and replace only the conditional distribution inside each band by a single cross-arm reference, learned from other participants in the same anatomical stratum. Exclude both people in a test pair and all their visits. Report overlap and mass placed outside supported regions. This pairwise analysis is diagnostic. A deployable score requires one frozen external reference. Also apply each voxel's own A8 geometry weights to A1 and A2 conditional rates. A8 shares data with both arms and costs more. Keep full geometry freezing as the deliberately vulnerable control from Section 2.
4. **Separate acquisition from estimation.** Change one factor at a time from the saved local baseline. Compare a direction-dependent thermal term plus a separate discrepancy term, bounded baseline fitting, and the implemented Bretthorst option with its residual floor. Repeat the key comparison on matched real and magnitude reconstructions of the same 14 using a calibrated magnitude-mean model that accounts for averaging. Test fixed-mask erosion, partial volume, baseline SNR, head position and motion where metadata allow. Use paired plots and leave-one-person-out checks. Fourteen participants cannot sustain a large explanatory regression.
5. **Predict differences before looking at the target fits.** Use local responses to all shells and signal changes from a training reference to predict the sign and size of region-level changes. Map the reference and observed voxels to the same anatomical strata and aggregate predicted voxel estimates by the same median. Compare against a simple baseline using high-$b$ intensity alone. Freeze predictions before scoring new simulated blocks or new participants. A decomposition evaluated at both observed endpoints explains arithmetic after the fact. It cannot by itself demonstrate prediction.

Two implementation details matter. The [current fitter](docs/fitting_methods.md) treats free water as a separate atom and computes rate moments conditional on cellular mass. Adding that atom alone cannot model a continuous voxel mixture or reliably test CSF leakage. Inject explicit mixtures at known fractions and test erosion separately. Also, a 0.015 trust floor in default column mode would discard **every A1 and A2 diffusion column** on the supported dictionaries. Candidate-wise screening keeps about 51% and 49% of entries respectively and changes the prior support. Report low-signal mass, use a common support sensitivity analysis and flag lost data. Do not silently turn on the floor.

**Decision.** If recalibration or masking removes the inversion and improves known-change recovery without increasing fixed-rate errors, pursue that processing change first. If packing-band attribution is unstable or the voxel results disagree with the proxy, retract that mechanism. Keep the acquisition comparison only if independent rate-step and nuisance controls still justify it. A biological explanation remains open even if the estimator mechanism is reproducible.

### Second, compare designs at 192 diffusion-weighted volumes

The primary comparison is the six measured shells versus A3. The other rows isolate single-time fitting, exact weighting matches and a signal-only alternative. Compare repeated balanced angular subsets from direction-level data using the rotated gradient tables. Subsampling a stored shell mean cannot reproduce angular variance. Use identical voxel masks, noise realizations where appropriate and baseline budgets across methods.

| Design | 19 ms shells | 49 ms shells | Cost and purpose |
|---|---|---|---|
| A1 | 2400, 4750, 6000 | — | 3 × 64. Single-time stress case |
| A3 | 2400, 6000 | 4250 | 3 × 64. Fixed mixed comparator |
| Six measured shells | 2400, 4750, 6000 | 2300, 4250, 6750 | 6 × 32. Spend directions on more measurements |
| Matched weighting, simulated | 2400, 4250, 6000 | 2400, 4250, 6000 | 6 × 32. Separate timing from weighting |
| Direct contrast | 4750, 6000 | 4250 | 3 × 64. No fitted geometry |

In a separate 160-volume comparison use A2, A4 and A1 with 32 directions at 2400. Keep A8 as a longer benchmark. If a short design looks promising, screen all three-shell combinations among the nine supported acquisitions at feasible direction counts, with a target-weighted precision or fitted-error comparator. Freeze the best eligible fixed baseline on development data. Expanding to all 16 acquired shells requires additional supported signal columns and a low-$b$ nuisance model. A local shell swap cannot establish a global optimum.

**Cost and feasibility.** Use the Huang dataset descriptor's TR of 3.8 s for planning, flagging the 4.0 s value in the Dong record. At 3.8 s, 192 DWIs occupy 12.16 minutes before baselines and overhead. A planning allowance of 12 interspersed baselines and five reverse-encoding volumes gives 13.24 minutes before setup. Equivalent counts at 160 DWIs are 10 and five, or 11.08 minutes. These are estimates. Record actual TR, TE, gradient amplitude, slew, duty cycle, angular set, calibration and overhead before claiming time savings. The retrospective fits used all 50 baseline volumes. Simulate the smaller baseline budget explicitly.

The two CDMD dictionaries store a **Cartesian product** of two separations and ten $b$ values including zero. All four combinations of A1 and A2 shell lists with either separation are present. Computational availability does not imply scanner feasibility. At fixed waveform shape, scaling 290 mT/m for 6000 at 19 ms to 6750 requires approximately $290\sqrt{6750/6000}=307.6$ mT/m. Keep that cell as a numerical diagnostic only on this 300 mT/m platform. The matched six-shell proposal stays within the observed short-time weighting envelope but still needs sequence verification. Compare at TE 77 ms first. A prospective minimum-TE comparison needs a feasible waveform and coupled relaxation along exchanging paths. Static post-hoc compartment weights are insufficient when spins change pools.

**Signal benchmark.** Use the [previously derived contrast](docs/MADI_paper_proposal_and_evidence_audit_2026-12-05.md)

$$
C=S_{49}(4250)-1.4S_{19}(4750)+0.4S_{19}(6000).
$$

For a single time-independent convex decay with matched normalization, angular sampling and tissue weights, ordered secant slopes imply $C\ge0$. Use common-weight regional **means** for that inequality. A negative value challenges the joint assumptions. It does not isolate exchange. Score the contrast on its own three shells, with orientation fixed on development data, and test nuisance sensitivity in the same units as its response to a known rate step. For exact matched simulations also compare the same-$b$ time difference. A fixed-gradient comparison changes $b$ with time. Neither contrast is available from a single-time arm.

### Third, decide whether any measured difference is useful

**Cheapest next calculation.** Extend the 369-geometry check in Section 2 to the mixed and six-shell candidates. Make a table with one row per design, fitting rule, rate step and nuisance condition. Use noiseless signals first, then add independent repeat noise, a baseline shared within each visit, and angular sampling error. Use the observed repeats to estimate plausible dispersion separately from the likelihood width. Do not interpret equal noiseless signals at 32 and 64 directions as evidence about the value of direction trading.

For the first comparison, pair equal nominal volumes at adjacent densities for the packing control and use the full range as a separate stress test. Match on baseline rate and stratify by packing. Keep the eight-case example out of protocol selection. For each design $P$, measure a signed response $D_P$ to a true positive step at fixed geometry and a false gap $F_P$ between two different geometries at the same rate. Record both distributions. A useful scalar for comparing unlike units is

$$
Q_P=\frac{q_{0.95}(|F_P|)}{\operatorname{median}(D_P)}.
$$

Evaluate this within each rate and nuisance stratum. A nonpositive denominator fails. A small ratio is useful only if absolute sensitivity, sign accuracy and coverage survive. For example, $Q_P>1$ means the upper tail of false differences exceeds the typical response to the intended change. Pair the noise conditions for both quantities and show noiseless and noisy results separately.

| Panel | Required contrast | Failure it exposes |
|---|---|---|
| True change | Start with 60 → 70 s⁻¹. Add 5%, 10% and 20% changes around 10–30 and 50–80 s⁻¹ where supported | Wrong sign, compressed response, dependence on operating point |
| Constant rate | Change packing at fixed nominal volume, size at nearly fixed packing, CSF mixture, baseline and relaxation separately | Apparent exchange produced by other changes |
| Population composition | Correlate, anticorrelate and permute rate and geometry while holding marginal distributions fixed | A design that only works for one covariance pattern |
| Model mismatch | Restricted somas, connected processes, impermeable spines or beads, and a two-rate mixture | False differences at zero flux or genuinely different temporal weighting |

The dictionary uses steps of 1 s⁻¹ through 30 and 5 s⁻¹ thereafter. Record actual steps. Use independent off-grid simulations for unavailable values. The original build shares random numbers across geometries and rates. Holding out exact atoms, or using their interpolated descendants, cannot provide independent truth. Hold out entire geometry families from selection and generate a small fresh-seed panel at off-grid points for the finalists. Require convergence of the differences of interest. For models with a different biological target, test only defined perturbations and sealed controls, without assigning a fictitious common rate.

**Proposed development criteria, open to revision before the first independent run.** Use +10 s⁻¹ as an engineering challenge, with no claim of clinical significance. Orient any direct contrast before evaluation. Count wrong signs, ties, missing fits and abstentions as separate outcomes. For known unequal rates, the primary loss is the fraction of all eligible comparisons that are wrong **or unresolved**. At fixed truth there is no correct ordering. For the primary rate test, count an estimated gap above 5 s⁻¹ in absolute value as a call, half the imposed step. At equal truth each call is false. At unequal truth smaller gaps are unresolved. Also report the complete error-versus-coverage curve and the repeat-margin analysis.

* Advance a replacement only if its loss improves by at least 10 percentage points against the strongest frozen equal-budget fit, its correctly oriented median response retains at least 80% of that fit's positive response in common units, and at least 80% of eligible comparisons return a direction. If the comparator itself has no positive response, it cannot set the sensitivity standard.
* Require $Q_P<1$ on the primary nuisance panel and no increase in the fixed-rate false-call fraction versus the comparator. For a signal-only outcome use its own repeat-based margin and $Q_P$, sign and coverage. Do not compare raw signal amplitude with a rate. Report every adverse stratum and paired uncertainty. If uncertainty spans a decision limit, leave that claim open.
* For human use, flag $R<1.5$ as provisional insufficient dynamic range and abstain on gaps within the chosen margin. Vary the threshold and report coverage. Neither 1.5 nor a specific correlation with estimated packing is a validated diagnostic cutoff. A rule that only works after removing difficult cases fails the intended use.

**If the budget trade fails**, first inspect A3 and the direct contrast. If neither recovers a defined change with tolerable false gaps, narrow the claim to a specified acquisition-window contrast or decline ranking at that budget. Do not search the human outcomes for a more favorable endpoint.

## 5. What would make this a paper?

The contribution worth pursuing is a **prospective prediction about comparisons between people**. For a stated effect size, population range, noise level and scan budget, give the investigator a protocol, a fitting rule, expected sign errors, false differences under nuisance changes and the fraction of comparisons where the method will decline to decide. Show where this changes the protocol choice relative to optimizing precision or average estimation error. If it never changes a decision or cannot predict failure on fresh examples, there is little case for a new design method.

### What prior evidence already covers

The record identifiers and numbered findings below refer to the [49-paper distilled corpus](docs/literature/master_distilled.md). The case for novelty is provisional.

| Evidence | Constraint on this project |
|---|---|
| Huang 2022, DS-1/2. Dong 2025 SANDIX, QF-03/07 | The CDMD timing comparison is established territory. Dong's matched-$b$ benefit was a forward simulation. Include it as a serious design comparator. |
| Mezzano 2026, QF-01–04/09–10. Chan 2025, QF-02 | CDMD model and reconstruction dependence and paired protocol shifts are known. Mezzano's real and magnitude summaries cover different sample sizes. In Chan's five paired participants the apparent NEXI time ratio changed from 2.67 to 1.54 with different processing. Neither comparison isolates one cause. |
| Coelho 2022, QF-03. Uhl reduced NEXI, QF-04–06. Jallais 2026, QF-05 | Prior pull, bounds and selection can make repeatability look good. Uhl's Corner subset had 8.4% exchange-time within-subject CV versus 10.9% for Full while other parameters degraded. Full is a comparator in human data. |
| Farooq & Lenglet 2026, QF-09. [Liao et al.](https://pubmed.ncbi.nlm.nih.gov/40800319/). [POLAR preprint](https://arxiv.org/abs/2610.28099) | Normalized precision objectives, sensitivity and specificity analysis, and optimization through noisy fitting already exist. A covariance identity or a lower average fitted error alone is insufficient. |
| Oliveira 2026, QF-05. Simsek 2026, QF-05. Kiselev & Li 2026, evidence boundaries | In a particular noiseless preclinical simulation, 5% permeable somas increased NEXI time bias by 68%. Impermeable spines and connected geometries can yield apparent exchange. Test false differences across morphologies before a tissue interpretation. |

### How the completed studies change the design

| Evidence and decision | What to carry forward |
|---|---|
| [Study A](analysis/astra_campaign/A_shared_clock/reports/final.md) · [verdict](analysis/astra_campaign/A_shared_clock/reports/verdict.json) · [stress tests](analysis/astra_campaign/A_shared_clock/derived/sensitivity.csv) | Supported in 36 ideal sealed tubes. Joint testing rejected 73.9% versus 1.7% for separate curves. Uncompensated detector relaxation raised joint rejection to 85.9% in true nulls. Multiple windows can expose different modes. Include the relaxation control. |
| [Study B](analysis/astra_campaign/B_solver_audit/reports/review_r02_v1/final.md) · [decision](analysis/astra_campaign/B_solver_audit/reports/review_r02_v1/decision.json) · [table](analysis/astra_campaign/B_solver_audit/reports/review_r02_v1/tables/arm_summary_recomputed.csv) | A meaningful narrow-pulse advantage was contradicted within the frozen equivalence margin. The coarsest solver scored well despite worse noiseless error. At SNR 50 the converged fit hit some bound in 61.8% of fits and a time bound in 22.6%. Keep convergence and statistical accuracy separate. |
| [Study C](analysis/astra_campaign/C_neck_wall/reports/review01/final.md) · [decision](analysis/astra_campaign/C_neck_wall/reports/review01/decision.json) · [table](analysis/astra_campaign/C_neck_wall/reports/review01/summary.csv) | Inconclusive. AB reduced rate error by 54.0% against repeated DDE but only 3.0% against AA. Two sealed intervals crossed the 5% limit. Compare against the strongest simple allocation and retain every adverse null. |

Reuse [connected-cell cases](analysis/connected_cell_validation/REPORT.md) only where the relevant signals converge. The failed G9 junction analysis is exploratory. The [clinical waveform pilot](analysis/neuropil_waveform_pilot/PILOT_DECISION_REPORT.md) missed its precision target and retained relaxation sensitivity. Neither supplies independent human rate truth. If the comparison project stalls, the [earlier dictionary-refinement proposal](analysis/astra_campaign/reports/post_campaign_ideas.md) remains a fallback, conditional on blind equal-budget gains against uniform sampling and a simple interpolation baseline.

### What would justify generalization?

**Transfer the question before transferring the answer.** A1 and A2 stress a single-time fit. Multi-time compression is a separate experiment. Use Study B's converged finite-pulse stick–extracellular model with informative multi-time windows. Three normalized shell means alone cannot identify four freely varying parameters. Verify time discretization and orientation quadrature against an independent high-accuracy solution and the narrow-pulse limit. An attribution of integration error in a published comparison does not establish that every ODE solver fails.

Run a matched posterior-mean estimator over fraction and diffusivities alongside bounded multistart least squares. Apply the score decomposition to the posterior. Report alternative minima and bounds separately for least squares. Score two-way $t_{ex}$ and one-way $(1-f)/t_{ex}$ separately, converting each posterior draw before averaging if the latter is the target. Reciprocation reverses order even at fixed fraction. Varying fraction changes it further.

Add restricted soma contamination and a two-component mixture in which the relative fast and slow contributions differ between cases. **Open physical alternative.** If the ordering crosses in noise-free window-specific observables before any inversion, the windows may genuinely measure different mixtures. In that case name the window and stop forcing a universal ordering. If crossing appears only after fitting a single rate, prioritize estimator or model mismatch. The human data do not yet choose between these explanations.

**Independent human target.** The [published Uhl study](https://pubmed.ncbi.nlm.nih.gov/42866636/) identifies [OpenNeuro ds008771](https://openneuro.org/datasets/ds008771) with [public dataset metadata](https://github.com/OpenNeuroDatasets/ds008771). Seven people underwent back-to-back scans on Connectome 2.0 at TE 66 ms, pulse duration 5 ms. Confirm version, visit completeness, direction tables and the exact published subsets before inspecting outcomes. Lock a prediction for Corner, Mid-Range and XAI-reduced comparisons. This tests transfer of the method to multi-time NEXI. It cannot directly reproduce CDMD timing or validate a specific MADI substitution. The [earlier CUBRIC study](https://pubmed.ncbi.nlm.nih.gov/40800458/) had four participants and three rescans. Raw access has not been verified here. A single local scan cannot validate population ordering.

## 6. Return here after each test

All numerical results above are development evidence. The thresholds below are project decisions to freeze or revise with reasons **before** independent evaluation. Leave this baseline intact and append dated results.

| Decision | Evidence at version 2 | Next result that changes the decision |
|---|---|---|
| Pursue the human discrepancy? | Yes. 76/91 overall and 27/27 above both margins, with 64 excluded | A reproducible preprocessing or calibration explanation redirects the project to that correction |
| Deploy full geometry freezing? | No. 0/28 discordant despite large false gaps at constant rate | Retain as an adverse control. Any alternative must separately pass true-change and nuisance tests |
| Does packing or size reweighting explain the voxelwise result? | Open. The regional proxy and its score split are insufficient | Full-mask intervention, stable packing-band sensitivity, weak-region controls and independent predictions |
| Recommend six shells at 32 directions? | Open. No equal-budget noisy comparison has been run here | Better loss, retained response and coverage, controlled false gaps on unseen geometries and angular subsets |
| Generalize or fund new simulations? | Defer large runs | A named finalist and an unresolved comparison requiring fresh truth. Broader claims need a second estimator family and independent participants |

**Entry to append**

* **Date, question and prediction.** Specify target units, minimum useful difference, predicted direction, eligibility, comparator, thresholds and what would overturn the decision.
* **Inputs.** Link code, manifest, protocol cost, masks, support, seeds, training and test groups, numerical checks and any previously inspected outcomes.
* **Results.** Report signed steps, false gaps, $Q_P$, all-pair and screened counts, ties, missing fits, abstentions, coverage, spread, visit shifts and the worst counterexample. Include per-stratum uncertainty.
* **Dependence.** Resample people with visits together. For pair statistics exclude comparisons of duplicate copies of the same original participant. Show leave-one-person-out influence for small cohorts. Cluster simulations by independently generated geometry with all paired arms and noise replicates together. Refit any learned reference within each training split.
* **Action.** Continue, narrow, redirect or stop. Record deviations and exploratory reruns separately. Link the table that justifies the next decision.

### Reproduction and provenance

Run these read-only checks from this report's directory with NumPy, SciPy and the project data available.

```powershell
python -B check_ordering.py
python -B check_decision.py
```

[check_ordering.py](analysis/astra_campaign/reports/check_ordering.py) verifies saved voxel indices, regional summaries, the simplified posterior, finite differences and the symmetric decomposition. [check_decision.py](analysis/astra_campaign/reports/check_decision.py) reads the actual shell sidecars and arm files, computes margin and influence checks from the rounded regional tables, inspects dictionary support, sweeps proxy widths, and runs the constant-rate and positive-step controls. It uses original dictionary entries as noiseless inputs. No new Monte Carlo campaign or human acquisition was run.

The source trail includes the [cohort methods](analysis/cdmd_cohort/report.md), [voxel fitting](analysis/cdmd_cohort/finegrid/fit_gm_cohort.py), [grid construction](analysis/cdmd_cohort/finegrid/README.md), [first visits](analysis/cdmd_cohort/pi_update/sd_region_medians_allrois_rhoV2x.csv), [rescans](analysis/cdmd_cohort/abstract/table1_retest_medians_rhoV2x.csv), [original-grid results](analysis/cdmd_cohort/outputs/region_medians.csv) and [signal extraction](analysis/phisoma_transect_validation/scripts/02_cdmd_extract_rois.py). The first-visit field named `mean_kio` holds a regional median of voxel posterior means.

## 2026-12-13 · Directional resolution after the Phase 1 screen

status: accepted

This entry updates the working recommendations in §§4–6. The official root log is unchanged. Evidence and source key in the [independent reconciliation](analysis/reconciliation/audits/reconciliation_2026-12/reconciliation_dossier.md), §§2–6. D denotes analysis/reconciliation/phase1_dictionary_screen/, J denotes analysis/reconciliation/audits/phase1_blind_2026-12/independent_branches.json and T denotes analysis/reconciliation/working_notes/estimator_brainstorm/round2/. All outcomes are internal development evidence.

### Class 1 · Close the allocation screen

Keep the mixed practical triplet P as a baseline. Withhold a SIX confirmation and any recommendation for people. On EVAL at n16, SIX gains .03452 and .06012 in worst ADJ fraction over SEL-selected I and P. Neither clears .10 or lifts the ceiling through .80. Of 30 triplets, 27 meet both .10 tolerances, including I, P and Cnv. Branch 1 fails and 2 holds. A3 remains a fixed control, MATCH numerical. Reopen only for a robust useful gain against both strong equal-cost comparators with realistic angular sampling and independent positive and null controls. See D/prereg.md:10–30,46–65, D/results/noisy/selection.json:2–18, J:124633–124686.

- Branch 3 is false under the disclosed information gate. The standalone sign clause would trigger. All original labels have separated-case noiseless reversals. The report code skips the sign test. Preserve both readings (D/prereg.md:59,83, D/src/s07_report.py:167–175, J:125235–125274).
- Branch 4 is false under the frozen matching rule. All n16 worst ceilings lie in 0.66928–0.79417 but the n64 maximum reaches .926. No observed EVAL Branch 5 or 6 flip under tested checks. After cancelling identical entries and reoptimizing, the n64 maximum moves .903 → .782 on pooled DEV and .926 → .822 on EVAL. Only DEV crosses below .80. These are diagnostic pseudo-distances. Actual paired MC covariance remains unresolved. Require fresh direct signals and paired differences before promotion. See J:1711–2563,123570–123641,124677–124686,125313–125323,125371–125379,126015–126025 and D/src/s00_data_contract.py:142–163.
- **Branch 7 fails.** Replace the degenerate interpretation. Worst correct is 0 for ΔC versus .12426 for P REF and .11438 for P ORD at 192 DWIs. Both differences exceed .10. The common CAL rule does not equalize realized risks. P ORD already wins at lower false risk. Retrospective EVAL risk matching agrees but cannot select future cutoffs. Keep C as a signal check only (D/prereg.md:63,82, J:1051–1060,1201–1210,28862–28893,32094–32109,32254–32269).
- SEL determined the rankings. The adverse row was excluded from development edges, reference median and ADJ rivals but used in pre-freeze controls and retained in posterior support. EVAL and adverse summaries were computed before selection. Complete blinding is unsupported. TW uses n1 width, four times the n16 SD. See D/prereg.md:4–18,79–81, D/run_commands_snapshot.txt:1–10,18–23, D/src/s04_expB.py:27–34 and s05_noisy.py:40–53,139–212.

### Post hoc evidence · Keep separate from the branch record

The matching bound at 5% per null is necessary. ORD targeted 2.5% on CAL. Their difference does not identify recoverable power. The dossier’s calculation N brackets attainable worst correct on the exact EVAL law at n16 for P (0.4165–0.4775) and SIX (0.4654–0.5263). Its simultaneous upper limit across original designs at n64 is 0.659. The 95% protection concerns numerical sampling only. The designer knows the case distributions. Between-node shifts break safety for both rules. This justifies predicting refusals and testing transfer before paying for a new estimator. It does not revise Branch 4 or bound human performance.

**Class 2 only.** Amendment A1 followed outcome exposure. A2+1500 won both SEL rankings but adds 32 DWIs to 160. Cnv+1500r19-3450 reallocates within 192 and scores .21260 versus .19725 EVAL ORD. A4+1500 slips from .07707 to .07657. Reopen b1500 only with independent fixed-cost parents and separately frozen acquisition, fitting and inclusion. Charge shared screening fairly and disclose unconditional and selected errors, retention and exclusions (D/prereg.md:79–81, D/src/common.py:350–379, J:28494–28509,96083–96098,96563–96578,97523–97538).

### Next decision

Keep the calibrated ensemble outward label distinct from one-way residence, two-way relaxation, apparent recovery and permeability. Rebuild equal-permeability nulls before changing targets. Check full-mask voxel posterior summaries before regional medians, dispersion and repeat shifts. Agreement, A8 proximity and geometry freezing cannot validate truth. Retain fixed-label packing, joint changes, adverse rows, bias and matched-window controls. Compare posterior sign and worst-CAL-row segment profiling with pooled calibration and compatible-set refusal. Report all misses and coverage. Reopen controlled low b only with externally verified motion, visibility and drift. If a window-specific crossing precedes inversion, test a held-out timing before assuming a shared ordering.

**Proposed gate.** Freeze the 85/15 sparse rival (nodes 177/236 versus 177/227) from T/compact_pairmiddle0.15.csv:2–4. Test a uniform 60→70 s⁻¹ outward-label step against constant 60 with changing b0 composition. Primary P, secondary SIX and A2+1500 at 192 DWIs, longer nine-column control at 512. Use n16, no ADC exclusions, 80% correct and ≤5% either-sign false per specified null. A one-sided oracle needs d* = 2.4865 (unrounded quantiles govern). Include pure, unchanged, reversed and adverse controls. Generate paired direct signals at both time-step resolutions in independent blocks, 72 vector batches initially and 144 total at most. Require simultaneous 95% limits including discretization. No production authorization is implied.

- If the P upper distance limit is below d*, refuse this pair for P. If longer or alternate measurements clear d* from below, challenge them with a refitted rival on development data and fresh validation. If all upper limits are below d*, seek external composition information or resolved observations.
- If the P lower limit exceeds d*, retire this specific obstruction for P. Reopen simple estimation only if fresh simultaneous power and safety limits clear both targets on all required cases. Kill a rule on a conclusive violation. Distance alone cannot advance a rule.
- If bounds straddle or touch d*, controls fail, or convergence is uncertain, use at most the one planned refinement, then record unresolved. No human ordering or protocol change follows from any branch.

PI decisions before launch are the target and loss, admissibility of this composition change, and capped resources. Freeze thresholds, physical tolerances and independent blocks in advance as detailed in the dossier §6. Require a prospective decision beyond simpler baselines before advancing a method.

### PI rulings · 2026-12-13

The PI accepted the three recommended defaults in [PI briefing 2](pi_briefs/2026-12-13_PI_BRIEFING_2.md) §5. They resolve the three pending decisions above and narrow the proposed gate where they differ.

1. **Target and loss.** Test a uniform 60 ↔ 70 s⁻¹ outward-rate step at n16, without ADC exclusions. Require ≥80% correct and ≤5% false calls across both directions per null. Count refusals as misses on steps. The step runs in both directions; nulls are unchanged-rate cases at 60, 65 and 70 s⁻¹. This tests direction only.
2. **Admissibility.** Admit the 85/15 swap as a model stress test without assuming it is common in people.
3. **Resources.** Authorize Block 1 only, capped at 18 batches. Return costs and checks before any expansion. Block 1 is three geometries × three rates (60, 65, 70 s⁻¹) × two time steps, with frozen cases, seeds, tolerances and decision rules before launch. It is a runtime, memory and time-step benchmark and stops for review. It supersedes the 72-initial / 144-total batch budget in the proposed gate. It does not authorize the four-to-eight-block sweep, a human protocol recommendation or fitting held-out human data, including ds008771.

### PI rulings · 2026-12-14

The PI reviewed [the 2026-12-14 briefing](pi_briefs/2026-12-14_PI_BRIEFING.md) on [Block 1](analysis/2026-12-14_refusal_block1/) and chose **Go — for planning only**.

1. **Repeat.** Authorize one independent repeat of Block 1 with the exact same 18-batch cap and no retries, using fresh cell layouts and fresh random walker seeds. Then stop again for review.
2. **Boundaries unchanged.** All prior boundaries stay in force: no decision-rule testing, no human protocol recommendation, no held-out human data (including ds008771) and no automatic follow-up runs.

### PI rulings · 2026-12-14 · after the repeat

The PI reviewed [the second 2026-12-14 briefing](pi_briefs/2026-12-14_PI_BRIEFING_2.md) on the [independent Block 1 repeat](analysis/2026-12-14_refusal_block1_repeat/) and chose **Hold**, the recommended default.

1. **Hold.** Hold after the Block 1 repeat. No further batches. The Block 1 benchmark ends at the two runs on record, and the study is closed.
2. **Boundaries unchanged.** Decision-rule testing, human protocol work and held-out human data (including ds008771) stay unauthorized. This ruling authorizes no new run and no proposal for a larger precision study.

### PI rulings · 2026-12-14 · ds008771 metadata audit

1. **Metadata audit.** Authorize a read-only metadata audit of OpenNeuro ds008771 at `data/subjects/connectome2_ds008771` (the ruling as given wrote `data/subject/`). Confirm, per §5, the dataset version, visit completeness across the 7 back-to-back participants, acquisition parameters (TE, TR, pulse duration, b-values, b-vecs, direction counts) from sidecars and headers, and the exact definitions of Uhl's Corner, Mid-Range and XAI-reduced subsets.
2. **Hard cap.** Local CPU only. Metadata, sidecar and header inspection only. Zero image-intensity reads, zero signal extraction and zero model fitting.
3. **Boundaries.** Block 1 remains closed. No new Monte Carlo simulations, no human protocol recommendations, and no fitting or outcome inspection of ds008771. The earlier ds008771 boundary opens for the metadata audit in item 1 only.

### PI rulings · 2026-12-14 · ds008771 audit closure and CDMD voxel-level estimator audit

1. **Close the metadata audit.** The ds008771 metadata audit is closed on record (main commit 5e8fb04). Adopt the Figure 5C definition of Uhl's Corner subset (274 directions).
2. **Future ds008771 predictions.** They will be locked blind to our own refit, ordering and refusal outcomes, while acknowledging Uhl's published CV summaries.
3. **ds008771 boundary.** ds008771 image reads and fitting stay strictly unauthorized.
4. **CDMD voxel-level estimator audit.** Authorize §4.1 ("First, check the estimator and explain the original outcome") steps 1–4, on existing CDMD data and dictionaries only. Narrow exception to the `data/subjects/**` rule: read-only access to `data/subjects/cdmd/`.
   1. Replay the deterministic, spatially stratified 256-voxel pilot and full-mask voxel fits for A1/A2 across cortex plus caudate, putamen and cerebellar cortex controls, reporting the effect of excluding the sub-002 repeat with missing directions.
   2. Shell and baseline perturbations with regional-median reaggregation.
   3. Packing-band cross-arm nuisance attribution and A8-weight check, retaining full geometry freezing only as an adverse control.
   4. One-factor-at-a-time estimation checks (thermal plus separate discrepancy width, bounded baseline, Bretthorst, matched real versus calibrated magnitude on the same 14 participants, mask erosion and CSF checks), paired with positive-step and constant-rate controls.
5. **Hard cap.** Local compute only. Zero new Monte Carlo simulations. Zero fitting or reading of ds008771 signals.
6. **Analysis limits.** No maximizing human agreement to pick widths, masks or priors. Do not silently enable the 0.015 trust floor.
7. **Stop.** Stop for review and briefing.

### PI rulings · 2026-12-15 · CDMD estimator audit v2

These record instructions the PI gave on 2026-12-15 during the [CDMD estimator audit v2](analysis/2026-12-14_cdmd_estimator_audit_v2/), which runs under item 4 of the previous block. Items 1–3 were applied that day and are logged in the study's `DEVIATIONS.md`. They are entered here as rulings so that the record carries their authority.

1. **Deviation 1 and Stage B continuation.** After the Stage A briefing ([2026-12-15](pi_briefs/2026-12-15_PI_BRIEFING.md)) the PI replied "Approve and continue for stage B". This authorized deviation 1: the two reference-versus-replay checks in the verifier use the preregistration's §3 per-output replay tolerances instead of one absolute tolerance on all outputs, and Stage A is re-verified from its existing raw outputs with no refit. It authorized Stage B only if the regenerated Stage A gate read CONTINUE. It changed no run code, configuration, preregistration, raw output or decision rule.
2. **Deviation 2.** While Stage B was running the PI asked to "also fix the verifier". This authorized robustness changes to the verifier only: no division of zero by zero in the Step 1 replay error, failure messages that state their size, and a read-only `--no-gate` re-check option, with tests. It changed no tolerance, gate or Stage B decision rule, and did not interrupt Stage B.
3. **Stage B pause and resume.** At the PI's request Stage B was paused cleanly between jobs, then resumed on the PI's instruction with the same command, skipping completed jobs, with the total kept within the preregistered 8 h Stage B cap. No run code, configuration, preregistration, library or completed raw output changed.
4. **Stage B accepted as executed.** Stage B of the CDMD estimator audit v2 is accepted as executed. The 16 integrity failures in the magnitude Rician variant (V4) are ruled Class 2 only: V4 is recorded as invalid as computed. There is no verifier change and no refit. Deviation 3 is not authorized.
5. **Treat the outcome as a milestone.** Run the Stage 1 blind audit, then the Stage 2 reconciliation, under [the milestone workflow](docs/agent_workflows/milestone_reconciliation.md). No decision-record change follows from this audit before the PI replies `accept RDR update` on a proposed patch.
6. **Boundaries unchanged.** This ruling adopts or retracts no claim and records no answer to the §4.1 decision. All boundaries of the previous block stay in force: zero new Monte Carlo simulations, no ds008771 image reads or fitting, no step 5 (prediction), no human protocol recommendation, and no maximizing human agreement to pick widths, masks or priors.

### 2026-12-15 | CDMD estimator audit v2 | Section 4.1 steps 1–4

status: accepted

[Stage 2 dossier](analysis/reconciliation/audits/cdmd_estimator_audit_v2_reconciliation_2026-12/reconciliation_dossier.md) §§2–3 gives the executed sources, class boundaries and checks. [Stage 1 output](analysis/reconciliation/audits/cdmd_estimator_audit_v2_blind_2026-12/verify_output.txt) lines 80–97, 145–185, 191–194 and 204–243 support the following proposed decisions.

- Retain the observed cortical A1/A2 ranking inversion and the local geometry-mediated response to a high-b signal perturbation. Retract the claim that the preregistered cross-arm packing-band nuisance attribution robustly explains the between-person inversion. The Class 1 cross-arm reference gives 17/91 opposite pairs at the primary setting but 0–79 over the frozen grid. Poor support can erase differences. Geometry redistribution remains plausible. The audit does not establish which human ordering is biologically correct, whether one rate applies across windows, or whether missing tissue physics causes the inversion. Failure of the tested processing changes does not establish estimator adequacy.
- Pursue no tested processing change first. V0–V3 give 79, 74, 78 and 62 opposite pairs out of 91 on the nested sample. None clears the joint rule. Withhold the acquisition comparison for these estimators. Even V3 gives an A1 fixed-rate geometry false-gap fraction of 0.295 against 0.05 in the independent regional recomputation of internal dictionary controls.
- V4 remains Class 2 and invalid as computed. No exploratory sensitivity or derived summary votes. Calibrated magnitude and biological ordering remain unresolved.
- Hold. Preserve Phase 1 and all previous limits. No new work is authorized, including the optional stored-array diagnostic, decision-rule testing, further Monte Carlo, ds008771 image access or fitting, step 5 or human protocol advice.

### PI rulings · 2026-12-16

The PI reviewed [PI briefing 3](pi_briefs/2026-12-15_PI_BRIEFING_3.md) and the [Stage 2 dossier](analysis/reconciliation/audits/cdmd_estimator_audit_v2_reconciliation_2026-12/reconciliation_dossier.md) and replied `accept RDR update` with a wording refinement. These rulings resolve the dossier's §7 `[BLOCKER - NEEDS PI DECISION]` on the §4.1 decision.

1. **Accept the scoped retraction and Hold.** The entry above is accepted with the PI's wording for the first two sentences of its first bullet and the PI's added scope clarification at the end of that bullet. Its numerical evidence and the statement that geometry redistribution remains plausible are unchanged from the proposed patch. The Stage 2 dossier and its `proposed_rdr_patch.diff` stay as committed.
2. **Other decisions unchanged.** No tested processing change is pursued, the acquisition comparison stays withheld for these estimators, and V4 remains Class 2 and invalid as computed. Phase 1 and all prior limits stand.
3. **No follow-up authorized.** This entry authorizes no follow-up, including the optional stored-array support diagnostic (dossier §6). Decision-rule testing, further Monte Carlo simulations, ds008771 image access or fitting, step 5 and human protocol advice stay unauthorized. No new research direction is adopted. Subject-data permissions are unchanged.
4. **Track 0 unaffected.** The [exploratory sprint workflow](docs/agent_workflows/exploratory_sprint.md) stays as is. A separate sandbox trigger can authorize ordinary synthetic exploration within its fences. It cannot reopen closed studies, run the held-out predictions, test the frozen refusal rules, or supply evidence for this entry.


## 2026-12-22 · Brain microarchitecture, physiology and plasticity

status: accepted

### Scientific direction

The PI authorizes a new research campaign investigating how the
microscopic architecture of neural tissue influences water diffusion
and how this architecture relates to brain function, metabolic demand
and structural plasticity.

The primary objective is a biological, physiological or neuroscientific
discovery supported by diffusion MRI.

The development of acquisition protocols, mathematical models,
simulation libraries and estimators remains available as supporting
work when required to answer a scientific question. Standalone
methodological optimization is deprioritized.

There is no requirement that MADI, its original forward model, or
quantitative transmembrane exchange estimation remain central to the
eventual publication.

The working overarching question is:

How does the microscopic organization of neural tissue shape water
transport, and what can that relationship reveal about the functional
and energetic specialization of the brain?

This question is deliberately non-exclusive. Independent biological
questions, particularly those concerning learning and plasticity,
remain eligible for advancement.

### PI rulings · 2026-12-22

1. **Previous evidence and decisions.**

   Preserve every previously accepted experimental finding,
   limitation, retraction and study closure.

   The December 16 Hold remains in force for the previous estimator,
   acquisition optimization, refusal-rule and simulation studies.

   The new authorizations below supersede previous restrictions only
   for the explicitly commissioned investigations.

   No biological explanation of the CDMD ranking inversion is
   accepted by this ruling.

   The inversion and previous simulation findings may motivate
   hypotheses, competing explanations and measurement controls.

2. **New campaign classification.**

   Commission seven independent, formal, exploratory human-data
   investigations, identified as C1, C2, C3, W1, W2, W3 and L1.

   These investigations are outside the synthetic Track 0 sandbox.

   Each investigation shall use a dated directory under analysis/,
   a STATUS.md, a written analysis plan, reproducible scripts,
   explicit input and exclusion records, verification of reported
   results and a standalone REPORT.md.

   All scientific results from this initial campaign are Class 2,
   hypothesis-generating evidence. Freezing an analysis plan does
   not retroactively establish confirmatory status.

   A major scientific claim, publication-level conclusion or change
   to previously accepted evidence requires subsequent PI review
   and appropriately independent validation.

3. **C1 — Cortical organization of diffusion-time dependence.**

   Authorize analysis of the existing CDMD cohort, prioritizing
   real-valued diffusion measurements and available repeat scans.

   Determine whether the diffusion signal exhibits reproducible,
   anatomically organized differences in its dependence on diffusion
   time across the cerebral cortex.

   Investigate primary sensory, motor and association territories,
   with particular attention to the relationship between primary
   visual, somatosensory and motor cortex.

   Explicitly address the coupling between b-value and diffusion
   time in CDMD.

   Authorize the complete available real-valued cohort, its repeat
   acquisitions, and matched magnitude measurements as a secondary
   sensitivity analysis.

4. **C2 — Matched-b cortical diffusion-time dependence.**

   Authorize independent analysis of OpenNeuro ds008771 using
   matched diffusion weightings across diffusion times.

   Lift the previous prohibition on ds008771 image-intensity reads
   and signal extraction for this investigation only.

   Before inspecting any image intensities, the executing agent must
   freeze its primary hypotheses, anatomical definitions, signal
   metrics, controls, exclusions and analysis decisions.

   Authorize the complete seven-participant repeat cohort. The
   additional higher-resolution participant is authorized separately
   for descriptive spatial-resolution sensitivity analyses.

   Prior exposure to published results must be acknowledged.

   This investigation does not authorize the previously proposed
   MADI, NEXI or SMEX held-out estimator benchmark, protocol
   optimization, refusal-rule evaluation or the original §4.1 step 5.

   Once C2 has inspected the data, ds008771 shall be recorded as
   exposed for the relevant signal and anatomical outcomes. Future
   analyses must describe this exposure accurately.

5. **C3 — Anatomical and functional interpretation.**

   Authorize comparison of the independently generated C1 and C2
   cortical measurements with publicly available reference maps of:

   - Cytoarchitecture and cortical laminar organization.
   - Myelin-sensitive tissue properties.
   - Sensory-to-association functional organization.
   - Cortical thickness, curvature and other anatomical confounds.

   Secondary exploratory analyses may investigate cellular gene
   expression, receptor distributions and metabolic organization.

   The primary reference maps and comparison strategy must be
   selected before examining C1 or C2 regional outcomes.

   Test competing anatomical explanations and incremental explanatory
   information beyond conventional diffusion measurements.

6. **W1 — Microstructure and neural oscillations.**

   Authorize investigation of relationships between visual cortical
   diffusion measurements and individual differences in visually
   induced gamma oscillations in WAND.

   The primary functional outcome is peak induced gamma frequency.

   Secondary outcomes may include gamma amplitude and independently
   measured occipital neurochemistry.

   Assess the contribution of diffusion measurements beyond relevant
   demographic, anatomical and myelin-sensitive measurements.

7. **W2 — Microstructure and resting cerebral perfusion.**

   Authorize investigation of whether cortical tissue microstructure
   explains spatial and individual variation in resting cerebral
   blood flow in WAND.

   Distinguish associations across anatomical regions from differences
   between individuals within corresponding regions.

   Compare diffusion-derived explanatory information with structural
   and myelin-sensitive measurements.

   Cerebral blood flow shall be interpreted as a physiological
   measurement distinct from oxygen consumption.

8. **W3 — Microstructure and cerebral oxygen consumption.**

   Authorize investigation of whether tissue microstructure predicts
   resting oxygen consumption and the additional metabolic response
   associated with visual stimulation in WAND.

   Prioritize previously released, calibrated metabolic parameter
   maps where their provenance and participant correspondence can be
   established.

   Authorize reconstruction from public WAND acquisitions using
   established published calibration methods when necessary.

   Investigate the anatomical and physiological specificity of any
   association. Do not infer active transmembrane water transport or
   sodium-pump activity directly from these measurements.

9. **L1 — Motor learning and persistent microstructural change.**

   Authorize investigation of the public longitudinal motor-learning
   dataset associated with Griffa et al. (2026), Zenodo 20527091.

   Determine whether the spatial distribution and temporal evolution
   of diffusion changes contain information about motor-memory
   retention beyond initial learning performance.

   Distinguish previously published analyses from new hypotheses.
   Investigate conventional diffusion measures, existing SANDI
   estimates and, where scientifically useful, the underlying
   multi-shell signal.

   This study does not establish behavioral washout or relearning
   savings unless those conditions are independently demonstrated
   in the available data.

10. **Data access authorization.**

    For C1, authorize read-only access to:
    data/subjects/cdmd/

    For C2, authorize read-only access to:
    data/subjects/connectome2_ds008771/

    For W1–W3 and shared WAND preparation, authorize read-only access
    to existing files under:
    data/subjects/wand/

    For C3 and L1, authorize the public reference datasets and
    learning dataset specified above.

    Authorize retrieval of missing public acquisitions, derivatives,
    anatomical atlases, published analysis scripts and supporting
    metadata required for these investigations.

    New downloads may be organized in dedicated, untracked
    subdirectories under data/external/ or the corresponding dataset's
    existing data directory. Existing source files must not be
    overwritten or deleted.

    C3 may read the frozen derived outputs of C1 and C2.
    W1–W3 may share frozen WAND preprocessing products.

    No other subject-data access is authorized by this ruling.
    Existing truth_secret and truth_cache restrictions remain absolute.

11. **Execution authorization and caps.**

    Authorize immediate local implementation, preprocessing,
    quality control, statistical analysis, verification and reporting
    for all seven named investigations.

    Each experiment is capped at its specified public dataset and
    complete available eligible cohort. WAND analyses may use all
    eligible participants for each respective modality combination.

    Authorize installation of necessary open-source research
    dependencies into isolated environments.

    Authorize use of available local CPU and GPU resources. No paid
    computing, cloud uploads, cluster submission or scanner use is
    authorized.

    No additional PI approval is required between preparation,
    smoke testing and full execution of the named analyses, provided
    the frozen plan remains within this ruling.

    This explicit authorization replaces the ordinary intermediate
    approval gate for these seven exploratory investigations.

    Technical failures may be corrected and documented. Scientific
    changes after examining outcomes must be clearly separated as
    exploratory amendments. Preserve original results and decisions.

12. **Scientific standards.**

    Each investigation must distinguish:

    - Measured signal properties.
    - Statistical associations.
    - Model-dependent estimates.
    - Mechanistic hypotheses.
    - Independently supported biological interpretations.

    Use participant-level inference wherever the scientific question
    concerns individuals. Account for spatial autocorrelation where
    the scientific question concerns cortical maps.

    Prespecify primary outcomes, nuisance controls, exclusion rules,
    relevant comparison models and statistical uncertainty estimates.

    Report negative results and substantial contrary evidence with
    the same prominence as favorable findings.

    Do not tune exclusions, regions, preprocessing, model choices or
    hypotheses to maximize a favorable biological association.

    Previous Class 2 experiments may motivate hypotheses but cannot
    serve as established biological ground truth.

13. **Shared execution and repository boundaries.**

    Conduct all seven investigations on the campaign branch selected
    by the PI.

    Agents may work concurrently in separate study directories.
    They must not switch branches, modify another agent's work,
    commit unrelated files or independently merge changes.

    Create one shared WAND preparation directory. Its frozen outputs
    are read-only inputs to W1–W3.

    Do not edit sealed studies, the decision record, AGENTS.md,
    existing project infrastructure or previously published results.

    Do not commit subject data, downloaded datasets, private
    participant-level outputs, large intermediate arrays or credentials.

    No automatic follow-up experiments, additional public cohorts,
    new Monte Carlo simulations or prospective acquisitions are
    authorized.

14. **Campaign completion.**

    Each experiment shall conclude with an independent scientific
    recommendation identifying:

    - What was observed.
    - Which competing explanations survived.
    - Whether the observation warrants independent confirmation.
    - What scientific knowledge a follow-up would add.
    - Whether to advance, revise, defer or abandon the direction.

    A subsequent independent campaign synthesis shall compare the
    completed investigations on biological significance, novelty,
    robustness, mechanistic interpretability and feasibility.

    No direction advances automatically because it produced a
    statistically significant result.

### Future research prospects · Retained, not authorized

These directions are recorded to preserve their scientific motivation
and avoid repeatedly rediscovering or prematurely discarding them.
Their inclusion does not authorize implementation or data access.

#### F1. Experimental characterization of cellular architecture · 9.4 T

Determine whether anatomically distinct regions with similar cellular
organization exhibit similar diffusion-time responses.

Particular opportunities include cerebellar granular and molecular
layers, hippocampal cellular and dendritic layers, sensory and motor
cortex, and deep gray matter.

Combine high-resolution diffusion imaging with independent anatomical
or quantitative histological characterization where available.

Reconsider following C1–C3, or earlier if suitable specimens and
independent anatomical measurements become available.

#### F2. Persistent microstructural memory of learning · 3 T

Investigate baseline, motor adaptation, behavioral washout, delayed
retention and relearning.

Determine whether persistent diffusion changes predict savings after
behavior returns toward baseline.

Reconsider following L1 and assessment of prospective human research
availability.

#### F3. Physiological redistribution of brain water · 3 T

Investigate the temporal response of brain diffusion following
postural changes, prolonged recumbency, wakefulness, sleep and other
reversible physiological transitions.

Separate scanner drift, motion, vascular effects, alertness and tissue
water redistribution.

A short feasibility study may precede a larger longitudinal study
under appropriate approvals.

#### F4. Reversible swelling, injury and recovery · 9.4 T

Investigate whether tissues with similar conventional ADC exhibit
different diffusion behavior during physiological disruption and
recovery.

The central hypothesis is hysteresis in the relationship between
microstructure, tissue water mobility and functional recovery.

Reconsider when suitable biological preparations and independent
viability or histological measurements are available.

#### F5. Neural tissue surrounding glioma and edema

Investigate displacement, infiltration, preservation and destruction
of neural architecture surrounding pathological tissue.

Reconsider existing clinical data, public glioma cohorts and prospective
multi-time imaging when diagnoses, acquisition metadata and independent
pathological or longitudinal endpoints are sufficient.

#### F6. Comparative tissue organization

Investigate conserved and species-dependent relationships between
water transport, neuronal density, cellular morphology and brain size.

Potential resources include comparative primate MRI, BigMac,
Digital Brain Bank, rodent imaging and human Connectome datasets.

Explicitly address fixation, temperature, acquisition and species
differences.

#### F7. Brain-volume change and water redistribution

Investigate longitudinal changes in brain volume and diffusion during
pregnancy, physiological adaptation and naturally occurring tissue
remodeling.

OpenNeuro ds005299 is a potential intensive longitudinal case study.

The contribution of intracellular water, extracellular water and
tissue composition remains an open mechanistic question.

#### F8. Additional retained biological directions

- Gray–white matter interfaces as distinct anatomical environments.
- Functional territories within the striatum.
- Relationships between axonal microstructure, myelination and neural
  response latency.
- Hemispheric functional specialization and tissue architecture.
- Hippocampal organization and memory performance.
- Disease-associated disruption of metabolic–microstructural coupling.
- Intracranial pulsatility and physiological motion in diffusion phase.
- Extracranial tissue opportunities, including temporalis and skull marrow.
- Existing preclinical Alzheimer's and plasticity datasets, contingent
  on confirmation of experimental design and biological metadata.
- Independent physical validation of water turnover and permeability.
- Hibernation and metamorphosis as models of substantial reversible
  tissue remodeling.

These directions remain available for reconsideration when new evidence,
resources or collaborations make their biological interpretation
sufficiently compelling.

### PI rulings · 2026-12-23 · after campaign synthesis

Basis: pi_briefs/2026-12-23_PI_BRIEFING_FINAL.md, Section 7. All five recommendations are approved. All evidence remains Class 2.

1. W4, WAND two-time test. Planning and gates are approved. Before any regional result is opened:
   (a) a hard metadata check must explain the "cannot isolate" note in the W0 HANDOFF.md and confirm matched pulse duration (δ) and sequence parameters between the two runs;
   (b) the noise simulation must be scaled to the 18→30 ms window;
   (c) the plan must be frozen and returned to the PI.
   Regional results may be opened only after the PI replies `approved, run`. Cap: one frozen analysis of the eligible existing WAND cohort, with at least 100 people retained. Read-only access: data/subjects/wand/, data/external/wand_w0_private/, and saved C1–C3 and W0 outputs.

2. P1, no-learning head-position check. Approved, using the seven existing CDMD same-day rescans. The frozen plan and gate results return to the PI before outcomes are opened. Read-only access: data/subjects/cdmd/ and saved C1 and L1 outputs. The public repeat-scan fallback (MICRA) is not authorized by this ruling. Contacting the original authors is not authorized.

3. The visual cortex question leads the next paper. Learning and head position remain a separate paper.

4. Closed: the single-time measure H as a predictor of brain function; the touch-versus-motor question; further brain-map matching; retention prediction in the L1 dataset. The gamma measurements and the thickness–blood flow lead stay on file. W3 may reopen only if repeatable oxygen measurements become available.

5. All new scanning is on hold. Desk enquiries about tissue specimens and scanner gradient limits are allowed.

These rulings override the campaign's "no automatic follow-up" limit only for W4 and P1. Not authorized: new cohorts or downloads beyond missing WAND metadata, exchange-model fitting, Monte Carlo tissue simulations, claim promotion, or drafting for submission. All truth-directory protections remain.

### PI rulings · 2026-12-24 · after W4 and P1

Basis: pi_briefs/2026-12-23_PI_BRIEFING_W4_P1_FINAL.md, Section 9, checklist returned by the PI on 2026-12-24. Recorded in Mode A; the PI confirmed that no blind audit is required. All evidence remains Class 2. This block replaces the unapplied draft in analysis/2026-12-23_W4_wand_two_time/proposed_rdr_entry.diff.

1. Outcomes accepted as executed.
   - W4: pause. The result falls in frozen decision row 4, the kill rule was not met, and the locked shuffle test (spatial null) failed. Whether the visual excess is specific to visual cortex is undecided: the answer depends on how the noise floor is handled, and cortical thickness was not tested. No biological explanation is accepted.
   - P1: inconclusive. It neither confirms nor excludes a head-position effect, and it does not show that the published learning effect is false.

2. W4 closing test. Planning is approved: a frozen plan, predictor-only checks and synthetic-data checks. The test adds cortical thickness and position in the head to the W4 analysis, under both noise treatments, using saved WAND tables only. It may run once, and only after the PI replies `approved, run`. If it does not pass, the visual cortex line closes. That closure would be a decision about effort, not evidence that the effect is absent.

3. Eddy-current reprocessing of the two WAND runs is not authorized. It may be proposed to the PI only if the closing test passes, and would need its own ruling covering downloads and the software licence.

4. The head-position and learning paper is dropped. No short note, author contact, MICRA analysis or further analysis of the seven CDMD rescans is authorized. The L1 and P1 results stay on file with their limits.

5. No paper leads. The hold on all new scanning stays.

Rulings 4 and 5 replace ruling 3 of the 2026-12-23 block. The other 2026-12-23 rulings stand, including the closed lines and the desk enquiries allowed in ruling 5. The W4 and P1 caps are used: neither frozen analysis may be rerun or re-tuned. Not authorized: new cohorts, downloads, participant image reads, exchange-model fitting, Monte Carlo tissue simulations, claim promotion, or drafting for submission. All truth-directory protections remain.
