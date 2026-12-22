# What repeats when the exchange ranking reverses?

**Independent scientific briefing for the PI · 17 December 2026 · Custom MADI**

**Two versions of the same cortical exchange fit repeatedly put the same people in opposite orders.** In 14 people, changing the diffusion measurements reversed 76 of 91 pairwise comparisons. Among seven rescanned people, each version changed just one of 21 orderings on its own repeat. The practical consequence is that a repeatable fitted rate can give a protocol-dependent answer to “whose rate is higher?”

**Give the next unit of work to communicating that result.** Put both visits and both fits on one person-linked figure, alongside the real benefit of mixing diffusion times. More measurements can rule out many simulated tissues while leaving biological ordering unresolved. The cause of the reversal can remain open.

**The next scientific question I would fund conditionally** is whether an independent measurement can rule out slow membrane crossing even in a heterogeneous specimen. I derive a way to try with one longitudinal recovery delay and a reference. First cost the independent calibration on paper. If you need a ranking, two lower limits cannot supply it.

The accepted **Hold** stands. The new arithmetic and theory below are my analysis for this briefing. They change no study classification or decision.

## 1. How much of the human result survives scrutiny?

The Massachusetts General Hospital Connectome Diffusion Microstructure Dataset provided phase-corrected real images for 14 participants. Seven people returned for another scan the same day after repositioning. In each cortical voxel, Metabolic Activity Diffusion Imaging (MADI) compares the direction-averaged signal to simulations of water moving among packed cells. Each candidate has a label for how rapidly intracellular water leaves cells. The fit averages those labels using likelihoods and prior weights, then takes the median over that person's cortical voxels.

A shell groups diffusion measurements taken in different directions at the same weighting and timing. The audited replay used the refined library, a fixed measured baseline, a Gaussian working width of 0.010934 in baseline units and no free-water component. Both fits used 8 ms gradient pulses and a 77 ms echo time. The pulse separation, diffusion weightings and sampling budgets changed together.

| Fit | Separation | b-values in s/mm² | Directions per shell | Mean repeat shift in s⁻¹ |
|---|---:|---|---|---:|
| Short (A1) | 19 ms | 2400, 4750, 6000 | 64, 64, 64 | +0.83 |
| Long (A2) | 49 ms | 2300, 4250, 6750 | 32, 64, 64 | −1.28 |

**Accepted observation.** Compare one person's score with another's. Even taking the short score from visit one and the long score from visit two, 20 of 21 pairs reverse. Swap visits and the answer is again 20. One repeat had only 60 directions at the highest short weighting. Excluding that person gives 14 and 15 reversals among 15 pairs. A shared visit shift cannot reorder people. Stable anatomy, tissue mixing, subject-dependent acquisition errors or the fit's handling of weak signals could all survive rescanning.

Here is the repeat result person by person. Each column follows one rescanned participant. Rank 1 is the lowest score among these seven. Reading down column A, the person ranked lowest by the short fit ranks highest by the long fit on both visits.

| Fit and visit | A | B | C | D | E | F | G |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short, first | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| Short, repeat | 1 | **3** | **2** | 4 | 5 | 6 | 7 |
| Long, first | 7 | 6 | 5 | 4 | 3 | 2 | 1 |
| Long, repeat | 7 | 6 | 5 | **3** | **4** | 2 | 1 |

### Are a couple of people responsible?

The independent units are people. Counting every pair gives each person 13 appearances. I therefore checked how many people one would have to remove to eliminate every large reversal. I used the project's descriptive margin for each fit, 1.96 times the root mean square of its seven repeat differences, including drift. Those margins are 2.34 and 2.86 s⁻¹. They are noisy scales estimated from this same cohort.

| First-visit comparison | Pairs kept | Reversed | Minimum people whose removal erases all retained reversals |
|---|---:|---:|---:|
| All | 91 | 76 | — |
| Both gaps exceed their own margin | 27 | 27 | 5 |
| Both exceed twice their own margin | 8 | 8 | 2 |

**My descriptive check on stored scores.** Five disjoint pairs demonstrate the first minimum, and five people together touch all 27. Re-estimating the margins without one repeat at a time leaves 24–31 qualifying pairs, all reversed, with the same minimum of five. Among the rescanned people, **six pairs** clear both margins on both visits with the same reversal, including three disjoint pairs. At twice the margins every remaining comparison involves one of just two people. The effect is distributed at the ordinary threshold. The extreme tail is fragile.

The unfiltered result should lead. The screen discards 64 pairs, the repeat sample is small and a rescan shares participants with discovery. These counts give neither population prevalence nor a biological ordering. The most serious threat to a broader claim is confounding of timing with the rest of the acquisition. A matched replication could overturn a timing explanation while leaving this observation intact.

### Keep the positive result beside it

A separate historical analysis on sampled voxels in the same cohort asked how far apart two nearly equally good simulated explanations could be. It retained grid entries within $3.84(0.010934)^2$ of the minimum sum of squared signal errors. It measured their span in each voxel, then took medians within people and across people. This removes the prior's preference among near-ties. The cutoff has no demonstrated confidence coverage here.

| Shell choice | Nominal images | Rate span in s⁻¹ | Density span (log₁₀) | Volume span (log₁₀) |
|---|---:|---:|---:|---:|
| Short only | 192 | 130 | 1.35 | 1.41 |
| Long only | 160 | 130 | 2.00 | 2.22 |
| Short with the middle shell replaced by long b = 4250 (A3) | 192 | 90 | 0.50 | 0.51 |
| All nine shells (A8) | 512 | 60 | 0.23 | 0.21 |

Counts exclude baseline images. A density span of 0.50 means about a threefold range. At equal image count, one substitution narrows both size and density ranges, consistent with constraining the trade between many small cells and fewer large ones at similar packing. Even 90 s⁻¹ is enormous beside the few s⁻¹ separating people's fitted scores. The span and the score answer different questions. This is evidence for extra constraints **within the library**. The substitution also changed b, and the nine-shell fit reuses the data. Neither supplies independent truth or establishes that mixing times fixes the ranking.

## 2. What could produce opposite orders?

**An intervention on the fit succeeded.** Adding 0.001 of baseline to the highest-b shell of each fit moved every person's short score up and long score down. Full-mask median changes were about +1.065 and −0.607 s⁻¹. The ordering still reversed in 76 pairs. On the audited voxel subset, much of the movement came from shifting weight between simulated geometries. A small signal change shifts which sizes and densities look plausible, carrying their associated rate labels with them.

**An explanation of the differences between people failed its robustness check.** Trying to compare the two fits at standardized packing gave 17 reversals at the primary setting and anywhere from 0 to 79 across the frozen alternatives. Some comparisons exhausted common support. The accepted correction withdraws the claim that this procedure robustly explains the reversal. The local response survives.

Changing the error covariance, bounding baseline error or integrating over unknown scale left 74, 78 or 62 pairs reversed versus 79 on the same 4,096-voxel subset. Even the last method flagged a spurious short-arm rate gap in about 29% of fixed-rate simulated comparisons with changed packing, against a 5% limit. The magnitude-data variant failed verification. These controls justify withholding an acquisition comparison using these estimators. They leave room for estimation error, missing physics and genuinely different biological sensitivities.

### Can the two scores identify a small common offset?

A recent proposal argues that a person-specific offset of roughly a quarter percent of baseline could account for the score spread. For scale, dividing the observed short and long score standard deviations of 2.34 and 2.59 by the approximate responses below gives offsets of 0.0025 and 0.0029. This rough calculation ignores repeat noise and mixes full scores with subset responses. A direct comparison on **the same voxel subset** shows why the cause remains open.

| Change to normalized shell signals | Short score change in s⁻¹ | Long score change in s⁻¹ |
|---|---:|---:|
| Add 0.001 to every shell | +0.936 | −0.888 |
| Change only the last shell of each fit by +0.000893 short and +0.001458 long | +1.048 × 0.893 | −0.609 × 1.458 |

These are first-order calculations on median sensitivities. Individual responses can differ. Two responses to six signals leave at least four invisible directions to first order. Matching spreads cannot identify a common error. A residual proportional to noise variance divided by signal also needs a reconstruction-specific justification in phase-corrected real data.

One useful distinction is already visible **before fitting**. In a historical exploratory table, the cortical contrast

$$
S_{49}(4250)-1.4S_{19}(4750)+0.4S_{19}(6000)
$$

was negative in all 14 first visits and all seven repeats, with medians −0.00421 and −0.00336. A common additive offset cancels exactly. A common convex decay versus b would put the 4250 point on or above the line extrapolated from 4750 and 6000. Thus a flat offset alone cannot account for this departure from that common curve. Shell-specific errors bounded by just 0.0015 could move the contrast by 0.0042 in the worst direction. Angular weighting and normalization also matter. A varying offset could still drive the **ordering across people**. Keep this contrast as a signal check. In the internal simulation screen its worst-group correct-call fraction for a rate step was zero, versus 11.4% for the ordinary fitted mixed triplet.

### Two physically distinct ways to be wrong

These exploratory simulations are Class 2 counterexamples. They leave the human cause open.

- **The rate can stay fixed.** In one size-varying synthetic cohort, telling the fit the true geometry moved cross-arm rank correlation from −0.61 to +0.92 even though the true rate had zero spread. In a separate size challenge both fits agreed on false gaps for 1,146 of 1,650 pairs. A warning based on prediction error on unused shells missed 1,112 of them. Restoring agreement or predicting other shells can leave a shared error intact.
- **A heterogeneous specimen can really change order with observation time.** Compare a uniform outward rate of 30 s⁻¹ with 40% slow water at 10 and 60% fast at 60. The latter has mean turnover 40. In the stored walker results its apparent loss rate among water yet to exit fell from 33.5 over 0–19 ms to 21.2 over 19–49 ms. The uniform specimen stayed near 29.5. Fast water leaves early. The remaining water is selectively slow. In a separate sweep, fast fractions around 0.58 put the mixture on opposite sides of the uniform specimen at the short and long shells even before fitting. First-exit survival and diffusion signal are different observables.

So the two human fits cannot both preserve a single strict ordering for the reversed pairs. Which, if either, carries information about actual membrane traffic remains open.

## 3. Which rate would be worth measuring?

I would start by counting **outward water passages per intracellular water-second at equilibrium**, $k$. Specify the boundary and the convention for completed transfers. A collision or arbitrarily fine recrossing of an imaginary surface need not be a transfer. Equal inward and outward traffic gives zero net flux even at high turnover.

For a well-mixed cell of area $A$, volume $V$ and permeability $\kappa$, its outward rate is $\kappa A/V$. Averaging those rates over cells weights a small cell as heavily as a large one. Counting passages per water-time weights by water volume. The project's nominal cell-averaged label and this latter quantity can differ. Re-expressing a library entry as permeability changes its dependence on geometry without adding an observation. Even in two well-mixed pools with intracellular water fraction $p$, the relaxation of a population imbalance has rate $k/(1-p)$ because both directions contribute. Reporting all three numbers as “exchange” invites a false contradiction.

Three earlier results change where I would look for evidence.

1. **More shells and a better estimator have limits.** The internal screen asked whether a rate change separated cleanly from changes of geometry at fixed rate. At 192 images, six shells of 32 directions improved the worst group's fraction clearing the separation threshold by 6.0 and 3.5 percentage points over two strong mixed-time triplets of 64 directions. The requirement was ten points. A later calculation even let the decision rule know the simulated case distribution. For a 60 ↔ 70 s⁻¹ step at 64 effective noise averages, the exploratory numerical upper bound was 65.9% correct in the worst step group across the original designs. The goal was 80%, counting refusals as misses and limiting false calls to 5% per unchanged-rate group. This limits that challenge, including ideal estimators. It says little about smaller nuisance ranges or a different measurement. The two subsequent benchmarks checked simulation cost and consistency only.
2. **Several decay rates can occur with sealed walls.** In the controlled bent-tube study, moving around a bend changes which diffusion directions retain signal. Across 36 cases, fitting all filters with one shared decay rate was rejected about 74% of the time, versus about 2% for separate fits. No membrane crossing was possible. The neck-versus-wall study also exposed the cost of a weak comparator. Two different encodings cut average error by 54% versus extra gap measurements but by only 3% versus repeating the first encoding. Its decision was inconclusive.
3. **Model upgrades need a property they can independently recover.** An exploratory sealed, connected cell of volume 1.67 pL was assigned about 0.56 or 0.50 pL and positive rates by a simpler library. A numerical validation check failed in that line of work, so the example carries little quantitative weight. The separate finite-pulse solver audit found no meaningful advantage for the narrow-pulse approximation under its primary synthetic conditions. Neither result identifies the missing tissue component. A flexible simulator is valuable for trying to break a claim once its physical target is clear.

### A different use of relaxation

The searches changed my view here. Earlier work asked how much of a diffusion filter's contrast actually labels the two sides of a membrane, or how large a relaxation change can occur **without** crossing in a moving readout. Both need difficult calibrations. A suggestion to increase extracellular longitudinal relaxation led me to a simpler question. *After inverting all the water, how little unrecovered signal could remain if very little water had escaped?*

Imagine a suspension of red cells. Outside water recovers quickly, inside water slowly. Invert both uniformly. Measure signed magnetization once after a delay and against a fully recovered reference. Define the remaining deficit $M=(1-S/S_{\rm eq})/2$, initially one. If the intracellular water fraction is at least $p_-$ and its mean intrinsic recovery rate at most $r_i^+$, passive reversible motion implies

$$
\boxed{\quad k\ \ge\ \max\{0,\ \log(p_-/M^+)/t-r_i^+\}\quad}
$$

where $M^+$ allows for measurement error and $t$ is in seconds. **A deficit too small to be explained by recovery inside requires traffic out.** The outside need never be perfectly labeled. No uniform mixing time inside a cell is assumed. A bound on outside relaxation strengthens the test. Appendix A gives the proof, a weaker version without reversibility and an example where misusing a two-pool fit gives the wrong answer.

Extracellular contrast and recovery measurements are established methods. The contribution here is to use independently bounded **side averages** to exclude slow turnover despite hidden structure. A particular weighted average of the curve even gives a sharp two-pool lower bound. I make no priority claim. Importantly, changing how early the curve is weighted can reverse the inferred order of two specimens with known traffic. The warning from the diffusion simulations survives a change of measurement.

### Does it pay to measure the whole curve?

I used published intact red-cell parameters at **0.5 T and 25 °C** to set a scale. The authors used 0.26 for the intracellular water fraction at 33% hematocrit and inferred an inside rate of 2 s⁻¹ assuming fast exchange without contrast. Taking 20 mM outside at their reported relaxivity gives a nominal 94.5 s⁻¹ outside. I rounded the fitted 19.1 ms lifetime to a planning rate of 50 s⁻¹. This is a two-pool example, with no independent truth and no transfer of relaxivity to 9.4 T.

Suppose we want to exclude turnover at or below **25 s⁻¹**, half the nominal rate. For illustration allow $p\ge0.24$, $r_i\le3$ and $r_e\le100$ s⁻¹. The table charges each design 100 fully recovered cycles including references, assumes independent raw noise of 2% of equilibrium per cycle and allows an additional absolute bias of 0.002 in deficit units. These are planning assumptions. Independent calibration costs extra.

| Test | Predicted deficit or weighted average | Must fall below | Available gap | Bias plus 1.96 standard errors |
|---|---:|---:|---:|---:|
| Inside information alone, 112 ms | 0.00735 | 0.01043 | 0.00308 | 0.00588 |
| Both side bounds, 100 ms | 0.01186 | 0.01917 | 0.00730 | 0.00585 |
| Weighted average, 11 delays | 0.15506 | 0.16141 | 0.00636 | 0.00533 |

**One delay with both bounds is competitive.** The apparent slack is small. With centered Gaussian noise its chance of passing is about 77%, dropping to 39% for bias at the adverse limit. A 1% differential reference error alone can shift the comparison by about 0.0048. Equal amounts at 25 and 75 s⁻¹ retain the same mean 50 but give 0.02214 at 100 ms, failing even without noise. Reducing outside relaxation to 47.5 s⁻¹ gives 0.05235 in the homogeneous example, defeating this setting too.

The acceptable lower limit matters more than the sampling scheme. To exclude **20 s⁻¹**, the inside-only test at 90 ms has gap 0.01261 against an allowance of 0.00580 in the original example. Decide what exclusion matters before selecting a delay. Failure to exclude a rate leaves both fast and slow traffic possible.

## 4. What deserves the next unit of work?

**First, finish the human evidence display.** One figure should connect each person's short and long ranks, distinguish rescans, show actual score gaps against the repeat margins and put the equal-count profile result alongside. Report the unfiltered pair counts, fragile extreme tail, subset versus full-mask results and failed geometry attribution. Check person and visit alignment, the one direction-count exception and the distinction between sampled profiles and full-cortex scores against the existing tables. Stop there if they agree. If a mismatch changes the ordering, withhold that panel for reconciliation. No new fit or causal diagnosis is essential. This is the strongest result available regardless of the fate of the physical idea.

**Then decide whether a one-sided physical test is useful.** My default is a single feasibility table for one preparation and one instrument, before scanner development. Every row needs an independent source of uncertainty, a worst-case effect on the comparison and a reason to stop.

- Establish intracellular **water** fraction independently of the recovery curve. Bound intracellular relaxation under the actual preparation. For example, an undoped intracellular reference needs a separate limit on additional relaxation from leakage or surface contact. An undoped bulk measurement interpreted through the same exchange model is circular. Use a separate outside measurement if claiming the stronger threshold.
- Account for nonuniform inversion, receive sensitivity, transverse signal loss before readout, reference drift and magnetization transfer without water transfer. Require a credible absolute error budget and a sealed or physically separated control that would expose a false positive. A uniform phantom cannot expose selective loss of intracellular signal.
- Identify a same-preparation, independently calibrated measure of water turnover with compatible temperature, cell volume and transfer definition. Reserve it for a check. A lower limit above a credible reference upper limit challenges the assumptions. A compatible bound shows consistency only. If an independent measurement of turnover is available and is the sole objective, use that reference directly.

If the inside bound or signal weighting cannot be checked, stop the proposed measurement. If a useful limit survives realistic mixtures and costs, seek separate approval for a controlled test. If the PI needs **ordering**, require an independent upper bound on the slower specimen or a two-sided reference first. Comparing lower bounds alone repeats the project's original mistake.

### What would change that order of work?

| Alternative | What it could settle and what delay costs | When I would move it up |
|---|---|---|
| Decompose existing regional signal differences | Cheap, potentially informative about a removable artifact. A leading component and the fit responses reuse the same signals. Regional means cannot reconstruct a median of nonlinear voxel fits. Delaying leaves the source unresolved. | If independently measured noise, reconstruction or gain variation predicts a prespecified signal pattern across visits. Give the offset-free contrast above a role. Without an external check, report compatibility only. |
| Matched human comparison | The closed Connectome 2.0 metadata audit shows five shared nominal b-values from 1000 through 10000 with matching direction counts at 27 and 45 ms. This is the strongest extension for isolating the b-list explanation. It changes the time range and cohort, and separate acquisitions still permit offsets. | First choice if the PI's goal is human generalization. Lock predictions before any authorized outcome access. Persistence weakens a shell-list-only explanation. Disappearance limits transfer and cannot identify which original factor mattered. |
| Existing spinal-cord double diffusion data | The Williamson inspection found six fixed specimens with triplicate grids at four mixing times and detergent-treated comparisons. With closed two-state dynamics and fixed linear preparation and detection, the four grids must be mixtures of just two fixed patterns. A reproducible third pattern would reject that description. Bath, drift or extra relaxation modes could do it too. No rank test was run. | Prefer for a low-cost test of model dimension if acquisition order, normalization and replicate errors can be bounded. It cannot label a mode as transmembrane. |
| New diffusion simulations or sequence development | Could locate the conditions where a mechanism appears. The existing counterexamples already establish possibility. Further variants without a distinguishing observation add little. | Revisit once two mechanisms predict separable outcomes in a calibrated system. Compare any new encoding against repetition at equal cost. |

The physical calibration is the uncertain choice. The red-cell ghost literature varies packing but does not independently calibrate turnover at every packing and blockade setting. A packed-cell series includes swelling. Optical and diffusion responses to aquaporin expression offer group contrasts with different weightings. The searches found useful controls but left this calibration gap open. If no independent calibration is credible, I would move the matched human question ahead of new experimental work.

**Longer term**, the useful bridge would be a specimen in which turnover can be constrained while size and packing are independently characterized, then a blinded test of what diffusion reports when these change separately. A success would establish a domain of validity in that preparation. Neural tissue would still require a new test. Membrane crossing alone says nothing specific about metabolic activity.

The flexible 9.4 T MR Solutions system becomes relevant if its coil, signed readout, minimum echo time, inversion uniformity and relaxation contrast meet the budget. A suitable relaxometer may be simpler. The anticipated 3 T Siemens work is limited here to pulsed-gradient spin echo. Actual waveforms, timing, achievable b-values and reconstruction access remain unverified. Neither scanner is needed for the first decision. **No acquisition, human analysis, simulation, specimen work or change to the decision record is authorized here.** Absent a PI decision, stop with this briefing.

## Appendix A. What a recovery measurement can prove

These are derivations and constructed examples. Times are in seconds and rates in s⁻¹. Let $L$ generate stationary reversible microscopic Markov motion with equilibrium water measure $\pi$. Hidden states can include position and cell type. Let $B$ be one inside and zero outside, $p=E_\pi B$, $q=1-p$, both positive. For finite transfer activity,

$$
\langle B,-LB\rangle_\pi
=\tfrac12\sum_{ij}\pi_i L_{ij}(B_i-B_j)^2=pk .
$$

The sum counts outward and inward traffic equally. This finite-state proof extends when the indicator has finite energy with the stated transfer interpretation. It does not automatically extend to every continuum dividing surface.

Let $R$ be local nonnegative intrinsic longitudinal recovery, with conditional means $r_i,r_e$ on the two sides. Uniform inversion, water-weighted linear readout and relaxation of the deficit along water paths give

$$
H=-L+R,\qquad
M(t)=\langle 1,e^{-tH}1\rangle_\pi
=E_\pi\exp\left(-\int_0^t R(X_u)\,du\right).
$$

Transport of magnetization independently of water would invalidate the passage interpretation. The microscopic process must include any memory needed to use this operator.

### One delay

Choose a mathematical test function $f$ equal to one inside and $x$ outside, $0\le x<1$. No physical filter prepares it. Set

$$
N=p+qx^2,\qquad E=p r_i+qx^2r_e+pk(1-x)^2.
$$

Because the propagator preserves nonnegativity, replacing both ones by $f$ only decreases the signal. The spectral weights of $f$ sum to $N$ and have mean eigenvalue $E/N$ after normalization. Jensen's inequality gives

$$
M(t)\ge\langle f,e^{-tH}f\rangle_\pi\ge N e^{-tE/N}.
$$

To test $k\le K$, use $K$ and upper bounds on the means, then minimize the right side over allowed water fractions. In the example $r_i^++K(1-x)^2<r_e^+$, so increasing $p$ raises $N$ and lowers the weighted mean $E/N$. Use the smallest $p$. Setting $x=0$ gives the simple result in the text. Fix $x$ and the delay independently of the observed errors or provide simultaneous coverage.

**What breaks it?** A stationary four-state one-way cycle, jumping at 20 with rates of recovery $(1,1,100,100)$ and the first two states inside, has $k=10$. At 0.2 s direct matrix exponentiation gives $M=0.03679$, below the reversible prediction $0.5 e^{-2.2}=0.05540$. Also, even a sealed sample at $p=0.26$ and outside rate 94.5 could mimic the nominal 100 ms signal if inside recovery were about 30.9. An independently defensible inside cap is essential.

**What survives without reversibility?** The probability of starting inside and never exiting is at least $z=p(1-Kt)$ when $Kt<1$, since the expected total number of exits is at most $pKt$. On those paths, the unconditional contribution to integrated relaxation is at most $p r_i^+t$ by stationarity and nonnegativity. Conditional Jensen and monotonicity in the surviving mass give

$$
M(t)\ge z\exp(-p r_i^+t/z).
$$

This needs neither a Markov assumption nor an outside cap. At 100 ms it becomes vacuous for $K\ge10$. The stronger claim about 25 therefore depends materially on reversibility.

### A sharp bound for a different observable

Let $s>0$ set the weighting of early recovery and $a=s+r_i$, $b=s+r_e$. Completing the square gives

$$
I_s=s\int_0^\infty e^{-st}M(t)\,dt
=s\sup_g\{2\langle1,g\rangle-\langle g,(s+H)g\rangle\}.
$$

Restrict $g$ to constants $u,v$ on the two sides. The quadratic cost is $pa u^2+qb v^2+pk(u-v)^2$. Optimizing the two constants yields

$$
I_s\ge F_s(k)=s\left[\frac p a+\frac q b-
\frac{pk(1/a-1/b)^2}{1+k/a+pk/(qb)}\right].
$$

With unequal side means this decreases strictly with $k$. A homogeneous reversible two-pool system attains equality. Thus a two-pool inversion of **this weighted observable**, when feasible with known means, gives a sharp lower limit over the stated class. For the conservative threshold use the largest allowed means and $K$. For $a<b$ the optimized value increases with $p$, since its derivative divided by $s$ is $(u-v)(1+kv/q)\ge0$ at the optimum.

The identical comparison at a **single time** is false. Take equilibrium masses $(1/4,1/4,1/2)$, recovery $(0,2,10)$, first two states inside. Only the first and third communicate, at rates 6 out and 3 back. Then $k=3$. At 0.25 s the deficit is 0.364931, below the homogeneous value 0.365754. The one-delay inequality above still holds.

**A reversal without fitting error.** Mix noncommunicating samples with the same $p,r_i,r_e$ as the nominal example, 40% at 10 and 60% at 60. Their average turnover is 40. For the two-pool inverse $k_*$ of the mixture's $I_s$, set $c=(1/a+p/(qb))^{-1}$. The formula above reduces to

$$
k_*+c=\left(\frac{0.4}{10+c}+\frac{0.6}{60+c}\right)^{-1}.
$$

At $s=10$ this gives 25.55 and at $s=60$ it gives 32.89, on opposite sides of a homogeneous 30. The differences in $I_s$ from that comparator are only +0.00543 and −0.00168. This is an exact ordering example, with no claim of experimental resolution. For an interior value of $I_s$, a sufficiently slow component can also be mixed with an arbitrarily fast one to hold $I_s$ fixed while mean turnover grows without bound.

This argument uses standard reversible-process energy and variational identities. Its added value here is a direction of error for hidden states and a choice of observable for which that direction is guaranteed. Related diffusion theory weights exits by squared diffusivity contrast. Factoring that weight from mean turnover requires zero covariance with the **squared contrast** under the relevant water measure. Mere lack of linear association with diffusivity is insufficient.

## Appendix B. Reproducing the illustrative budget

For the nominal two-pool example use

$$
M(t)=(p,q)\exp\left[-t
\begin{pmatrix}r_i+k&-k\\-pk/q&r_e+pk/q\end{pmatrix}
\right]\binom{1}{1}.
$$

For one delay use 50 measurements and 50 independent references. The threshold $T$ is $Ne^{-tE/N}$ under the adverse limits, with $x=0$ or $0.11$ respectively. Compare $S(t)-(1-2T)S_{\rm eq}$ to zero. In units of twice true equilibrium signal its standard error is $\sigma=0.01\sqrt{1/50+(1-2T)^2/50}$. At a gap $d=T-M$, the centered pass probability is $\Phi((d-0.002)/\sigma-1.96)$ with $\Phi$ the standard normal cumulative distribution. Subtract another 0.002 in the numerator for adverse bias. The multiplier is illustrative and does not cover unknown calibration errors.

For the curve use $s=10$, $t_j=0.001\,2^j$, $j=0,\ldots,10$, and $w_j=(\log 2)st_j e^{-st_j}$. Put the remaining weight $w_*=0.006918$ at the known $M(0)=1$. Then $Q=w_*+\sum_j w_jM(t_j)=0.155058$ versus exact $I_s=0.154889$ in the example.

A one-sided integration allowance holds over all nonnegative spectral mixtures. For a single mode of rate $\lambda$, compare $f=10/(10+\lambda)$ with $g=w_*+\sum_j w_j e^{-\lambda t_j}$. Both decrease. On the grid $\lambda_i=10[\exp(i/10000)-1]$ for $i=0,\ldots,120000$, the largest $f(\lambda_i)-g(\lambda_{i+1})$ is below 0.000101 and the remaining tail has $f<w_*$. Hence $I_s\le Q+0.00011$ with rounding room. Use $T=F_{10}(25)-0.00011=0.161414$ at the adverse limits.

Use 40 references and $(1,1,2,3,5,9,13,14,8,3,1)$ repetitions across delays. The corresponding error is $0.01\sqrt{\sum_j w_j^2/n_j+(1+w_*-2T)^2/40}=0.001700$. This charges equal readout counts assuming a common cycle long enough for full recovery. It establishes no optimum and omits preparation and calibration time. Early delays, full inversion, recovery between cycles and the stated noise and bias all require verification.

## Sources and checks

Links point to the underlying tables, code, primary texts and rulings. Numbers after the hash in local links identify lines. The independent calculations in this briefing are descriptive or theoretical only.

| Section | Evidence and provenance |
|---|---|
| 1 · Human comparison | [Huang et al.](../docs/papers/extracted/huang_2022_cdmd_dataset.txt#L18-L25) and [data description](../docs/papers/extracted/huang_2022_cdmd_dataset.txt#L37-L40). [Frozen inputs and score](../analysis/2026-12-14_cdmd_estimator_audit_v2/prereg.md#L32-L43), [verified replay and paired scores](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageB_output.txt#L47-L93), [margin definition](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2.py#L100-L103), [prior screens](../research_decision_record.md#L46-L79), [accepted scope and Hold](../research_decision_record.md#L382-L400). |
| 1 · Dependence of pairs | [First scores at stored precision](../analysis/cdmd_cohort/pi_update/sd_region_medians_allrois_rhoV2x.csv#L2-L467) and [repeats](../analysis/cdmd_cohort/abstract/table1_retest_medians_rhoV2x.csv#L37-L467), cortical rows only. The rank table sorts the seven rescans by first short score. In first-visit order of the verified replay, disjoint pairs 1/2, 3/7, 5/6, 11/14, 12/13 give the lower bound of five. Removing 1, 3, 5, 12, 14 covers all 27. At twice the margins, pairs 1/5 and 2/12 are disjoint and 5, 12 suffice. I enumerated subsets in increasing size, holding first visits fixed when recalibrating margins. |
| 1 · Historical profiles | [Arms](../analysis/cdmd_delta_comparison/run_arms.py#L102-L110), [sample](../analysis/two_delta_hypotheses/core.py#L34-L45), [cutoffs](../analysis/two_delta_hypotheses/s1_tier1.py#L27-L29), [profile widths](../analysis/two_delta_hypotheses/s1_tier1.py#L119-L163), [medians](../analysis/two_delta_hypotheses/s1b_summarize.py#L30-L33), [output](../analysis/two_delta_hypotheses/s1b_summarize.py#L76-L83). Cortical columns in [A1](../analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv#L2-L4), [A2](../analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv#L44-L46), [A3](../analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv#L86-L88), [A8](../analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv#L128-L130). |
| 2 · Audited perturbations | [High-b decomposition](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageA_output.txt#L118-L132), [full-mask changes](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageA_output.txt#L164-L245), [all-shell changes](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageB_output.txt#L122-L125), [subset medians](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageB_output.txt#L162-L165), [lost support](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageB_output.txt#L553-L557), [range](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageB_output.txt#L710-L711). The [offset hypothesis and proposed analysis](../pi_briefs/2026-12-17_PI_BRIEFING_2.md#L120-L156) and its [scale calculation](../pi_briefs/2026-12-17_PI_BRIEFING_2.md#L283-L291) are interpretations. |
| 2 · Processing controls | [Variants](../analysis/2026-12-14_cdmd_estimator_audit_v2/prereg.md#L177-L180), [region draws and gap definition](../analysis/2026-12-14_cdmd_estimator_audit_v2/prereg.md#L200-L209), [scores](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageB_output.txt#L795-L805), [integrity failures](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageB_output.txt#L857-L860), [independent verification](../analysis/reconciliation/audits/cdmd_estimator_audit_v2_blind_2026-12/verify_output.txt#L190-L208). Different simulated draws give 116/400 versus 118/400, both over the limit. See [study seed](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2.py#L688) and [audit seed](../analysis/reconciliation/audits/cdmd_estimator_audit_v2_blind_2026-12/verify_cdmd_estimator_audit_v2.py#L1269-L1294). |
| 2 · Historical contrast and Class 2 examples | [Contrast definition](../analysis/independent_review_2026_12_06/audit.py#L104-L138), [real cortical means](../analysis/independent_review_2026_12_06/within.csv#L94-L334) at lines 94 and 262 onward every 12 rows for 14 and seven visits respectively. [Size cohort](../analysis/sandbox/2026-12-16_cohort-inversion/out/p2_stdout.txt#L6), [false gaps and unused-shell warning](../analysis/sandbox/2026-12-16_residual-rank/out/a12_R25_s0.06.json#L331-L364), [exit survival](../analysis/sandbox/2026-12-16_window-crossing/out/p1_specimens.csv#L3-L9) using −ln(P₁₉)/0.019 and ln(P₁₉/P₄₉)/0.030, [signal crossings](../analysis/sandbox/2026-12-16_window-crossing/out/p4_stdout.txt#L1-L18). |
| 3 · Physical target | [Springer et al., equations 4–5](../docs/papers/extracted/springer_2023_madi_part1.txt#L736-L770), [supplement IV](../docs/papers/extracted/springer_2023_madi_part1.txt#L1391-L1393), [implementation](../docs/deviations_from_paper.md#L74-L99). [Jensen et al., equations 18 and 29–33](https://pmc.ncbi.nlm.nih.gov/articles/PMC13746082/) for diffusion contrast weighting. |
| 3 · Internal simulation screen | [Design](../analysis/reconciliation/phase1_dictionary_screen/prereg.md#L10), [rules](../analysis/reconciliation/phase1_dictionary_screen/prereg.md#L57-L63), [six](../analysis/reconciliation/phase1_dictionary_screen/results/report/information_summary.csv#L4165), [triplet one](../analysis/reconciliation/phase1_dictionary_screen/results/report/information_summary.csv#L5560), [triplet two](../analysis/reconciliation/phase1_dictionary_screen/results/report/information_summary.csv#L7110), [differences](../analysis/reconciliation/phase1_dictionary_screen/results/report/branches.json#L8-L18). [Simple contrast and ordinary triplet, rows 19 and 53](../analysis/reconciliation/phase1_dictionary_screen/results/report/contrast_vs_fit_EVAL.csv#L19-L54) and [contrast definition](../research_decision_record.md#L190-L195). Exploratory upper bound for 37 original designs at 5% false calls per null from [calculation N](../analysis/reconciliation/audits/reconciliation_2026-12/reconciliation_dossier.md#L41-L64), [code](../analysis/reconciliation/audits/reconciliation_2026-12/verify_N.py#L84-L92) and [output](../analysis/reconciliation/audits/reconciliation_2026-12/verify_N_output.txt#L4-L40). [Benchmark close](../research_decision_record.md#L344-L350). |
| 3 · Simulated controls | [Reflecting tube](../analysis/astra_campaign/A_shared_clock/prereg.md#L20-L30), [case averages](../analysis/astra_campaign/A_shared_clock/derived/per_case.csv#L2-L37) of joint and separate rejection fractions. [Pulse comparison](../analysis/astra_campaign/B_solver_audit/prereg.md#L1-L8) and [paired error](../analysis/astra_campaign/B_solver_audit/reports/review_r02_v1/tables/paired_contrasts.csv#L2-L5). [Encoding comparators](../analysis/astra_campaign/C_neck_wall/prereg.md#L14-L20) and [absolute-error ratios](../analysis/astra_campaign/C_neck_wall/reports/review01/summary.csv#L2). [Connected example](../analysis/independent_review_2026_12_06/connected_results/rescore.csv#L10-L26) with [time-step warning](../analysis/connected_cell_validation/stage2/out/gates_production.json#L1661-L1684). |
| 3–4 · Prior proposals and searches | [Filter calibration and moving readout](../pi_briefs/2026-12-17_PI_BRIEFING.md#L41-L135), [campaign synthesis](../docs/research_campaigns/exchange_identifiability_2026-12/synthesis/exchange_identifiability_synthesis.md#L7-L30), [physical validation review](../docs/research_campaigns/exchange_identifiability_2026-12/physical_validation_search/RESEARCH_RECOMMENDATION.md#L9-L105), [literature assessment](../docs/research_campaigns/exchange_identifiability_2026-12/deep_literature_investigation/RESEARCH_SYNTHESIS.md#L193-L224), [extracellular relaxation suggestion, §1.3](../docs/research_campaigns/exchange_identifiability_2026-12/deep_literature_investigation/2026-12-16_neon_literature_search/agent-1.txt#L1), [rank proposal](../docs/research_campaigns/exchange_identifiability_2026-12/deep_literature_investigation/2026-12-16_neon_literature_search/agent-2/research_synthesis.md#L13-L19). These motivated questions only. |
| 4 · Limits of external checks | [Thelwall et al.](../docs/papers/uploads/thelwall_2002_erythrocyte_ghosts.pdf) pp. 653–654 and 656, figure 4 and table 1. [Latour et al.](../docs/papers/uploads/latour_1994_packed_erythrocytes_dt.pdf) pp. 1230–1232, table 1. [Obata et al.](../docs/papers/extracted/obata_2018_dwi_cars_aqp4.txt#L51-L62). [Williamson et al.](https://doi.org/10.7554/eLife.51101), [array inventory](../analysis/2026-12-16_williamson_dexsy_feasibility/inspection_output.txt#L64-L75) and [limitations](../analysis/2026-12-16_williamson_dexsy_feasibility/FEASIBILITY_REPORT.md#L114-L154). Connectome 2.0 [shell counts](../analysis/2026-12-13_ds008771_manifest/shell_table.csv#L10-L21) and [closed metadata audit](../analysis/2026-12-14_ds008771_metadata_audit/REPORT.md#L47-L58). |
| Appendices · Theory and scale | [Aldous and Fill, chapter 3](https://www.stat.berkeley.edu/~aldous/RWG/Book_Ralph/Ch3.S5.html) for reversible-chain identities. [Gianolio et al.](https://doi.org/10.1016/j.bbamem.2015.12.029), [author manuscript](https://iris.unito.it/bitstream/2318/1632282/1/text%20rev%20II%20unmarked.pdf), §§2.3 and 3 and appendix A.1–7, especially pp. 8–9. For the illustrative outside rates I used 0.5 + 4.7 times the assumed extracellular concentration in mM. The paper inferred the intracellular rate using an undoped fast-exchange approximation. Its estimates motivate the scale and cannot certify the required bounds. |
