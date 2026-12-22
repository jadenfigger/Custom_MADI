# What can diffusion MRI tell us about water crossing a membrane?

**PI briefing · 16 December 2026 · Custom_MADI**

Independent assessment. The existing hold remains in effect.

## 1. Bottom line

**First ask whether MRI detects a change in membrane turnover when packing also changes.** The best starting point is a published experiment on resealed red-cell membranes. Two analyses of the same signals agreed that blocking water channels lengthened residence time. They disagreed sharply about the absolute time. That gives us a concrete test of what might transfer between methods.

I recommend a short reconstruction of that experiment on paper before committing to simulations. Identify which observations could genuinely test a prediction and which would already be inputs. If the distinction cannot be made, use the study to design a paired measurement with a collaborator.

**The fixed spinal cord files have been verified.** They can test whether a compact description of the echoes fails. Even a clear result cannot tell us how often water crossed a membrane. Give that question a short, separate analysis only if technical effects can be bounded.

**Keep the Master's paper moving independently.** The human audit established that changing the acquisition can reverse the ordering of people. Neither external study can decide which human ordering is biologically correct.

## 2. How we got here

### What the maps actually measure

A diffusion gradient puts moving water out of phase. The surviving echo depends on water positions throughout both gradient pulses. We vary the strength of diffusion weighting, called *b*, and the separation of the pulses, called Δ. At each setting we average directions to get one signal relative to a baseline. Each such group of directions is a shell.

Our simulation-based fitting method, MADI, compares these measurements with a library of simulated water paths through simplified packed cells. Each candidate specifies cell density, characteristic cell volume and an outward exchange label in inverse seconds. The fit assigns weight to many candidates. The number on the exchange map is their weighted average rate. The regional result used in the latest audit is the median of those voxel estimates. Averaging the signals first would answer a different question.

Many small cells and fewer large cells can occupy similar total space. Water meets their boundaries on different time scales. A second diffusion time can expose that difference. Earlier work checked whether the narrowing survived without averaging candidates. It kept the **best** fit at each volume while density and exchange adjusted. In the historical cortical comparison the range of compatible volumes spanned a factor of about 26 for three shells at 19 ms and 166 for three at 49 ms. For one three-shell combination across times it spanned a factor of 3.3. That narrowing depends on the assumed error, shells and library boundaries. It cannot tell us which structure sets apparent volume.

Correcting preprocessing, masks and baseline fitting left substantial disagreement when we transferred parameters between acquisitions. Scanner, sample and waveform differences remained entangled. A simulated tissue made only of thin processes and surrounding water reproduced much of the apparent volume change without any cell bodies to shrink. Adding finite cell bodies did not rescue the interpretation. An alternative estimate of cell-body fraction tracked an anatomical ranking in a subset of regions and lost that relationship in the full comparison. Apparent volume may track a **length scale sampled by the gradients**. Identifying it with cell size requires independent structural evidence.

### The human result worth defending

The Connectome Diffusion Microstructure Dataset let us fit the same cortex twice at the first visit. One fit used three shells at 19 ms and the other three at 49 ms. The b-values and direction counts also differed. For each pair of people, we asked whether the person ranked higher by one fit ranked lower by the other. Small repeat errors within one acquisition can coexist with this disagreement if each acquisition reproduces a different bias.

**The two fits ranked 76 of 91 pairs in opposite orders among 14 people.** The pairs share people, so the count is descriptive. Across seven repeat scans, mean absolute changes within each acquisition were 0.92 and 1.28 s⁻¹ respectively. A fixed subset of 4,096 voxels per cortical sample gave 79 reversals. These estimates are not interchangeable. Neither biological order nor the effect of Δ alone follows from this comparison.

The audit separated two claims about geometry.

- **Can geometry weights move the estimate?** We added one thousandth of baseline to the highest-b shell. Across people, the median shift in cortical estimates was +1.065 s⁻¹ at 19 ms and −0.607 s⁻¹ at 49 ms. The change in how the fit weighted geometries consistently helped produce these signs. Yet the count stayed at 76. A local response shared across people need never move them past one another.
- **Can packing weights explain the reversal across people?** For each pair, the audit kept each voxel’s weights across bands of packing fraction (the share of space inside cells). Within supported bands it substituted a common rate estimated from the other people using both acquisitions. This left 17 opposite pairs under the primary specification on the subset. Across the predefined choices it left anywhere from 0 to 79. Where a fit supplied little support, the procedure could erase differences. **The accepted retraction concerns this explanation of the population reversal.** The observation and the local response stand.

Changing the assumed error, handling the baseline with tighter bounds or averaging over uncertain signal scale left 74, 78 or 62 opposite pairs respectively, against 79 on the same subset. Even the last approach produced false differences in 29.5% of simulated short-time region pairs when packing changed at a fixed rate. A false difference here means an absolute gap above 2.34 s⁻¹. The limit for comparing acquisitions was 5%. The magnitude-data variant produced invalid values and cannot adjudicate the issue. No tested change met the joint requirements.

### Where the information runs out

The internal simulation screen used known labels. Given signals from two samples, can we tell the direction of a 60 to 70 s⁻¹ difference while rarely calling a change when only packing differs? A refusal misses a real step. Six shells with 32 directions each did not clear the required advantage over the strongest mixed three-shell designs with 64 each. A simple contrast between shells also failed as a decision rule. The most promising exploratory low-b addition increased the measurement count. It did not settle the fixed-cost comparison.

A later calculation grouped changes by direction and packing shift. It let the decision maker know the entire distribution of possible test cases, while hiding which case produced each noisy observation. At a 5% false-call limit per unchanged group, **no original design could exceed 65.9% correct in its worst change group**, even at the thermal precision of 64 independent, identical voxels. This post hoc bound rules out reaching 80% by estimator improvements alone for those archived signals and that noise law. Two subsequent runs checked the cost and operation of fresh simulations. Neither evaluated a decision rule or established convergence.

**My judgment is that returns are diminishing sharply for internal comparisons on the same inputs.** A simulation earns its place if it predicts an unexamined observation, exposes a consequential ambiguity under realistic constraints, or tells us how accurate an independent measurement must be to break that ambiguity.

## 3. Three ways to get the wrong order

The four recent synthetic explorations are **Class 2, hypothesis-generating only**. With earlier controls, they separate three problems that look similar on a map.

### The estimator can reverse a real increase

Group candidates by geometry. Each group has a probability and its own average rate. The total change in the reported rate equals the change **within** groups, weighted by their average probabilities, plus the change from **moving probability between** groups, weighted by their average rates. Using the two endpoint averages makes this an exact identity.

In one selected example a 10 s⁻¹ label increase contributed +9.43 within geometries at the short time. Moving probability between them contributed −14.48. The reported change was −5.05. At the longer time the two terms gave about +3.1. In a separate noiseless six-shell example the true label of 60 fit exactly, 90 fit almost as well, and the posterior mean was about 85 s⁻¹. A fit-quality check alone can miss this error.

The error also depends on *which sizes a population contains*. At nearly matched packing and a fixed 60 s⁻¹ label, the short-time estimate fell from 77.5 to 58.8 and rose to 69.3 as model cell volume increased from 0.51 through 2.87 to 6.31 picoliters. The long-time estimate rose across those three points. A population concentrated on one side of the trough can give the opposite impression of cross-scan agreement from one on the other side. Density also changes along this path.

In one noisy synthetic cohort with **identical true rates**, supplying the correct geometry moved cross-acquisition rank correlation from −0.61 to +0.92. The spurious between-person standard deviations grew from 2.58 and 2.67 to 3.82 and 3.64 s⁻¹. This refutes agreement as a sufficient success criterion. It is a weak explanation of the human result so far. Only one of eight cohorts with thermal noise and size variation met the combined exploratory criteria for repeatability, disagreement and spread.

A plausible reason is that some geometries make the signal nearly insensitive to rate. Their estimates are pulled more strongly toward the center of the allowed rates. Two acquisitions could inherit the same pull. Changing that center should move the least informative cases most, even with geometry supplied. If the errors instead persist under well-separated signals and negligible weighting effects, that account fails. Pooling can conceal the distinction by assuming whole groups share one rate. Success at estimating a group step then gives no guarantee about individuals.

### The physical ordering itself can change

Imagine two isolated patches of tissue with fast and slow escape. At first, fast water accounts for many exits. Among molecules that have never left, slow water becomes progressively more common. If each patch has a constant escape rate, the time derivative of the combined escape rate equals minus the variance of the rates among survivors. This follows by differentiating the log of a weighted sum of exponentials. No membrane has changed.

In the exploratory sphere simulations, a uniform sample had about 30 outward crossings per intracellular second. A mixed sample had about 40. The mixed sample also lost its initially intracellular water faster over the first 19 ms, about 33.5 versus 29.4 s⁻¹. From 19 to 49 ms the order reversed to 21.2 versus 29.5. A different mixture with virtually the same crossing rate as the uniform sample gave only 15.8 in that later interval.

There is a second reversal inside this example. At the *same* 49 ms separation, the uniform sample had more signal than the faster-flux mixture at low b and less at the two higher b-values. These are simulated differences before scanner noise or relaxation. A long diffusion measurement contains early motion, outside starts and returns. It cannot be read as a stopwatch started at 19 ms. A defensible prediction about a new window has to specify the pulse widths and b-values, and be made before seeing even the pure-component echoes at that window.

### The signal can be compatible with different mechanisms

A sealed branching cell lets water move from a narrow process to a large cell body. A diffusion filter can preferentially label one environment. Subsequent redistribution then looks like exchange even with zero membrane crossings. Our connected-cell examples are suggestive but failed a numerical convergence check for junction-containing cells, and even compact controls showed fit bias. Independent neuronal calculations and restricted-domain theory make this rival physically serious.

The cleaner project demonstration used sealed bent tubes. It tested whether all combinations of initial filter and final detection could share one decaying spatial pattern at one rate. Testing curves jointly rejected that account in about 74% of simulated draws versus 2% for separate tests, averaged over the chosen tubes. But uncorrected detector-dependent relaxation also made the joint test reject genuine single-mode controls about 86% of the time. A very sensitive test can be sensitive to the wrong thing.

In the slit-versus-permeable-wall simulations, adding two waveforms cut average rate error by 54% relative to repeating the original measurement, yet by only 3% relative to adding the first waveform twice. The study could not certify a low enough false-alarm rate in sealed samples. A separate waveform pilot improved rejection of spurious exchange while missing its precision goal. A controlled solver comparison found no meaningful advantage for treating the pulses as instantaneous over a converged finite-pulse calculation. **Require the new waveform to beat a good repeat and the best physically admissible rival after refitting.**

## 4. What should count as an exchange measurement?

I would retain **one-way water turnover across a specified interface** as the physical goal. For the near term, report the range of turnover compatible with credible alternatives, alongside a measured description of recovery. If that range includes zero and biologically large rates, label turnover unresolved. Recovery still measures how long an initially selected environment remains distinguishable.

| Quantity | Physical meaning and conditions for interpreting it |
|---|---|
| Diffusional permeability $P_d$, length per time | Transport per unit area for a water tracer concentration difference. Swelling under an osmotic gradient measures another property. Converting a turnover rate to permeability requires an independent area estimate. |
| Outward turnover $k_{\rm out}$, s⁻¹ | Outward transfers divided by total time spent inside by all water molecules. At equilibrium net flux can vanish while this is large. For uniform water concentration and a specified permeable surface, turnover is $\int P_d\,dA/V_i$, where $V_i$ is intracellular water volume. Counting events requires a consistent crossing convention. |
| Residence and first exit | Mean duration of complete visits can equal reciprocal stationary turnover by accounting for time and events. Starting at a random instant inside preferentially samples long visits. The remaining time to first exit generally has a different distribution. Only a memoryless population gives the simple exponential conversion for both. |
| Occupancy recovery | Ask whether water that started inside is inside later, including returns. With two well-mixed, stationary, memoryless pools the excess occupancy decays at $\lambda=k_{\rm out}+k_{\rm in}$. Detailed balance gives $k_{\rm out}=f_e\lambda$, with $f_e$ the equilibrium outside water fraction. |
| Diffusion recovery | How rapidly the signal loses memory of the first encoding. Spatial restriction, recrossing, pulse duration and relaxation determine which motions are visible. A fitted apparent rate summarizes a stated measurement window. It need not equal any single rate above. |

I would keep the symbol $k_{io}$ for the library label and avoid relabelling it as permeability or a two-way rate. Averaging each cell's area-to-volume ratio gives small cells more influence than dividing summed area by total intracellular water volume. Signal weights can differ from both. Even in one pure lattice control, the nominal library formula gave 21.71 s⁻¹ for a crossing probability that yielded 29.99 counted events per intracellular second. This is a calibration warning specific to that implementation.

### Two connections that change what we should measure next

**First, packing can alter a perfectly measured recovery rate with no change in outward turnover.** For identical cells with unchanged permeability and area per intracellular volume, increasing packing decreases $f_e$. The ideal two-way rate must then *increase* as $1/f_e$. Holding the two-way rate fixed while changing $f_e$ silently changes outward turnover. The three controls “same permeability,” “same outward turnover” and “same recovery rate” separate further when cell size changes. That distinction limits how far we can take both the dictionary controls and models of osmotic perturbation.

That yields a useful experiment for a future collaborator. Change packing within one cell stock. Independently measure the water fractions and cell area, check tracer turnover over the scan interval, and predict whether $f_e\lambda$ stays constant across packing. Then change transport at matched packing. For measured transporting area $A$, check whether $f_e\lambda V_i/A$ follows independently measured permeability. A systematic failure beyond assay and relaxation uncertainty rejects the conversion. Deliberately adding sealed internal surface tests whether a short-time diffusion estimate of area actually sees the transporting membrane. The project's earlier area proposal and published yeast packing studies supply pieces of this design. The decisive part is an independent turnover check in **both** contrasts.

**Second, the best structural measurement is the one on which otherwise indistinguishable explanations disagree.** Fisher information describes how sharply the signal changes relative to noise near one chosen tissue. A distant mixture can still land on the same echo vector. Conversely, a mathematical projection onto arbitrary directions can invent a rival requiring negative amounts of tissue. Require nonnegative mixtures, measured ranges and common physical constraints across acquisitions.

Suppose we ask whether turnover exceeds a specified rate. For each component subtract that rate times its intracellular exposure from its outward event count. The sign of the weighted sum answers the question exactly. Even though turnover is a ratio, **testing either side of a proposed bound becomes a linear comparison** when the mixture and visibility model is specified. Find two admissible explanations on opposite sides that still fit. Check whether a noisy measure of size spread, accessible area, relaxation or a new echo excludes one. If both predict the new measurement within uncertainty, discard it as a discriminator. A certificate on a finite library applies only to that library.

This also gives a reason to keep voxel variation and paired observations. Two mixtures with the same regional mean can have different spatial variability. Repeating a measurement on the same specimen can constrain which mixtures can change together. Both advantages disappear if we impose homogeneity or declare geometry fixed without measuring it.

## 5. The next two to six weeks

### First priority · test the proposed conversion in a simpler system

Thelwall and colleagues studied red-cell “ghosts”, membrane sacs emptied of much of their original contents and resealed. They changed how densely the sacs were packed. At one packing they also blocked water channels. The two analyses below used the same diffusion experiment.

| How residence time was estimated | Range across untreated packings | At nominal 33% packing, untreated → blocked |
|---|---|---|
| Decay of the slow signal fraction | 20.5–23.7 ms | 20.5 → 44.9 ms (2.19×) |
| Two-compartment exchange fit | 10.0–16.1 ms | 10.0 → 25 ms (2.50×) |

**The same intervention has a similar direction under both analyses even though their starting values differ twofold.** That makes a relative response worth testing. A shared bias could survive in both. The independent manganese comparison came from other samples. With blockade at only one packing, the study cannot tell us whether the response survives a packing change.

Latour and colleagues illustrate the danger of using these tables as ground truth. Their densely packed bovine cells were also swollen. They assumed no extracellular space remained and flagged the resulting permeability as too high. A simulation that uses an uncertain water fraction to match that estimate could reproduce the original error.

**Week one, if approved.** Build a table of measured inputs, assumed quantities, fitted outputs and uncertainty for each preparation. Recover the pulse timings, signal normalization, available attenuation curves and fitting procedures. Check whether our simulator can represent the shape, water fractions and pulse sequence. Treat the two papers as separate systems. Do not tune permeability to a fitted lifetime and then claim its recovery as validation.

**Weeks two to six, conditional on a separate decision.** If enough independent inputs exist, specify a range of predictions for an omitted packing before using it in calibration. Compare predicted echoes first, then apply both published analyses to the simulated echoes. Ask whether one fixed membrane property can account for the different packing trends. Test the blocker direction separately, allowing changes in volume and relaxation. The tables are already known, so this is a retrospective consistency check. If only fitted summaries can be recovered, report which combinations of inputs reproduce them and stop short of a forward-model validation.

**The result that would change our plans.** If several plausible preparations fit the baseline but predict different packing responses, measure the quantity separating them first. If they all miss the measured response beyond uncertainty, revisit the model or sequence implementation. If they agree, the next experiment still needs an independent turnover reference in each condition. Cross packing with blockade in the same stock and reserve one complete combination for prediction. Measure water fractions, size, relaxation and tracer turnover on matched material. This missing combination is more informative than another baseline rate estimate.

### Secondary question · how much detail do the fixed-cord echoes require?

Diffusion exchange spectroscopy (DEXSY) selects water by mobility, waits, then probes mobility again. The Williamson archive contains unnormalized real echoes on a 21 × 21 grid of encoding pairs at 0.2, 4, 20 and 160 ms. Six fixed mouse cords have three repeats each. Four detergent-treated cords contribute eleven repeat sets. The paper reports five fixed cords. Show all six separately and repeat the summary without the January 4 specimen missing from the rapid series. Its absence does not establish why the counts differ.

**The proposed test has changed.** A common recovery curve plus a background allows all four grids to be built from at most two patterns. Even sealed structures can pass. The surrounding fluid relaxes differently from tissue and could add a pattern of its own. The order of the mixing-time scans is unknown, so a slow change in grid shape could recur across repeats.

1. **Calibrate before fitting tissue.** Set aside the low-weighting corner where bath water contributes most. Vary the assumed bath fraction, relaxation, acquisition order, drift and noise on synthetic grids with the actual timings. As a provisional design goal, detect an extra pattern at 5% of the changing signal in at least 80% of trials while controlling false alarms. Define the changing signal after gain correction and report absolute errors too. Stop if that denominator is unstable or technical effects can mimic the target.
2. **Treat every delay as noisy.** Fit the two patterns jointly on two repeats per cord. Use them to predict a third, allowing only overall gain per grid estimated from predefined calibration entries. Rotate the repeats. Compare with an unrestricted repeat average using identical gain handling. Only a reproducible improvement beyond repeat noise warrants extra complexity. Test omitted encoding regions separately to distinguish repeatability from prediction across encodings.
3. **Map the errors.** Look for the same signed error at the same encoding pairs across repeats and cords. Run the same comparison on detergent-treated cords, training on one repeat when only two exist and matching repeat counts in the comparison. Detergent changes tissue structure and relaxation. These controls can expose confounding but cannot establish zero exchange.

| Result | Decision |
|---|---|
| Errors are small and a consequential departure was detectable | Bound the error of the compact description for these delays. Several physical processes can still produce it. |
| A reproducible pattern survives controls and improves prediction when modeled | Require future sealed and permeable models to predict those encoding pairs. The pattern alone cannot identify a membrane. |
| Bath, drift, treated controls or low sensitivity can explain the result | Report the sensitivity limit and stop. Do not infer another compartment. |

Cap this at roughly one researcher-week after approval, with a stop after calibration. If timing uncertainty dominates, acquisition timestamps would be more valuable than further fits. No tissue comparison has run.

### When to return to realistic neural geometry

The strongest competing proposal combines reconstructed cortical structure, sealed dendrites with spines and a lower bound derived from how signal kurtosis changes with diffusion time. Existing simulations already show that spines affect exchange-sensitive estimates. **The useful new question is whether a sealed structure can pass the proposed validity checks and still give a positive apparent lower bound.** First derive the conditions under which the bound applies. If restriction violates the assumed compartment model, a positive value diagnoses misuse of the bound. It cannot certify membrane transport. Start with a simple sealed example and a matched permeable one before committing to large electron-microscopy reconstructions. A reconstruction constrains geometry while leaving membrane transport unknown.

## 6. What to finish, what to defer, and what could sustain a PhD

### Master's horizon · three to six months

**Defend the limits of between-person inference.** Ask whether small repeat differences within each acquisition imply stable ordering across acquisitions. The audited results support a paper. The contribution beyond published comparisons of gray-matter models on this dataset is pairwise ordering in the same cohort, a controlled signal intervention and simulated tests that penalize false differences. Keep the external recovery work separate unless it genuinely tests a shared prediction.

Build the paper around three figures. Show repeat disagreement beside the full-mask ordering comparison. Show how one small echo perturbation moves the two estimates in opposite directions while preserving the overall reversal count. Then show recovery of simulated rate steps alongside false differences under unchanged-rate geometry controls. State what was selected retrospectively, include unsuccessful variants and the scoped retraction, and exclude invalid magnitude results from inference.

Reconstruct the displays from approved results, check how strongly individual people influence the conclusion using audited summaries, and review methods and reuse permissions. If the necessary summaries are absent, seek separate authorization for the smallest missing analysis or keep the result descriptive. No independent biological measurement is needed to establish failure of interchangeability. A claim about general prevalence, a causal role for Δ or which map is accurate would need new evidence. Budget several weeks for figures and verification and the balance for writing and review.

### Where I would invest next

| Direction | First useful result and cost | What would change the decision |
|---|---|---|
| Red-cell reconstruction and bounds on turnover | One week to separate inputs from predictions. Continue only if the comparison can expose a wrong prediction. | A tight bound that survives new measurements merits a calibration test. A wide bound with explicit opposing examples tells us what evidence is missing. |
| Controlled physical calibration | Months to establish feasibility, potentially years to validate. Highest payoff for mechanism. Requires an assay collaborator, timing controls and scanner access. | Advance only if tracer turnover, area and water fractions can be determined independently in comparable material. Otherwise confine claims to signal behavior. |
| Waveforms and alternative tissue models | Months of simulation and sequence work. Existing sealed examples and the repeat comparator raise the bar. | Add a mechanism only when it predicts a particular residual and beats a refitted rival on withheld data. Similar predictions justify a bound or a stop. |
| Estimator redesign | Weeks for a focused comparison. Low return on the old bank alone. | Pursue if measurements distinguish feasible alternatives but the estimator still misses known changes. Improvement must survive ties, changed mixtures and calibration error. |

I would **defer both previously proposed simulations**. Simulating cell volumes between library entries on both sides of the predicted trough becomes worthwhile if measured structures span that range or a calibrated reference can test the predicted bias. Compare noisy independent structure, a replacement echo and a change of estimator on the same cases. Include true ties as well as changes. Earlier interpolation checks and the exploratory geometry intervention cannot answer that comparison. Study escape at a new radius only with a prospective prediction that separates competing mechanisms beyond pulse, relaxation and numerical uncertainty.

Stop selecting estimators by agreement, repeatability or narrowing alone. Keep the mixed three-shell design as an internal comparator. Leave six-shell confirmation, blanket low-b additions, expanded refusal benchmarks and human protocol selection on hold.

### PhD horizon · three to five years

**Under what physical conditions can an MRI experiment rule out unchanged membrane turnover when tissue structure also changes?**

- **First year.** Establish a hierarchy from transferable echo predictions to bounds on turnover. Build explicit rival specimens for every claimed ordering. Publish the minimum structural or relaxation precision that would separate them. A negative result should describe what extra observation would help.
- **Middle years.** With a collaborator, use one simple system with independently measured tracer washout, packing, size distribution and relaxation. Prefer matched aliquots with demonstrated equivalence if the assay is destructive. Measure the bath switching response and check whether internal mixing or boundary layers dominate washout. Cross packing and transport interventions, include sealed and permeable controls, and withhold a full condition. The risk is spending years validating an assay whose own rate is delivery-limited. Stop if that ambiguity exceeds the predicted transport change.
- **Later years.** Use the surviving rival pair to choose a feasible waveform, compare it with equal-time repetition, and predict both withheld echoes and independently measured turnover. Transfer to connected tissue only after the simple system works. A separately approved human study could then test reproducibility and prospective signal predictions within the validated domain. Human permeability still needs its own justification.

Even if the conversion fails, a dissertation can establish which recovery features transfer, which mechanisms remain indistinguishable and what precision would separate them.

## 7. Decisions for the PI

1. **What is the physical target?** I recommend gross one-way turnover across a named boundary, with recovery reported separately. Choose permeability as the primary target only when transporting area and tracer kinetics can both be measured independently. The next agent should define units and specify which of permeability, turnover and recovery stays constant in each control.
2. **Where should the next research block go?** Start with a one-week red-cell reconstruction and a decision on whether independent prediction is possible. Reserve the cord analysis for a separately approved, time-limited test. If capacity is tight, protect the Master's paper first.

3. **What should the Master's claim be?** I recommend the scoped human reliability paper. Broaden it only with independent evidence of physical accuracy. The next agent should prepare a figure-to-evidence outline and list any missing permissions or summaries.

> - [ ] Adopt turnover as the long-term target and keep recovery as a separate observable.
> - [ ] Authorize the red-cell input and prediction inventory only. Stop before simulation.
> - [ ] Separately consider synthetic calibration for the fixed-cord test. Stop before fitting the experimental grids.
> - [ ] Prepare the Master's paper outline from existing approved evidence.
> - [ ] Keep the existing research hold in every other respect.

If undecided, the hold continues. These are proposals. No decision record change, data request, new fitting, simulation, human data access or launch follows from this briefing.

## 8. Evidence and references

### Technical notes on the proposals

**What the echo test can falsify.** Let $Y_t$ be the vector of linear echoes for one grid at delay $t$. The proposed null is

$$
Y_t=g_t(A+B h_t)+\epsilon_t ,
$$

where $g_t$ is a common grid gain, $A$ is a fixed background, $B$ gives each encoding pair its own response, and $h_t$ is any shared recovery. In the absence of noise all grids lie in the span of two vectors (matrix rank at most two). Fit all delay columns jointly with a noise-weighted rank constraint. A held-out repeat tests stability at measured coordinates. For a separate encoding test, learn the temporal basis outside a predefined block, estimate the held-out pairs' coefficients from a subset of delays and score the remaining delays on independent repeats. Propagate noise in the basis and coefficients. Skip prediction where those coefficients are poorly determined.

A time-independent two-state linear propagator has at most two temporal factors even with unequal longitudinal relaxation, provided preparation and detection remain fixed, evolution of the selected magnetization is homogeneous, and the readout is linear. Unknown gains per grid preserve the span. Extra additive recovery, changing readout or a bath with independent decay can break it.

This is a necessary, deliberately weak test. A mixture of sealed structures can pass. Components with proportional response patterns can hide multiple time scales. With independently known gains, differences of corrected grids should be proportional. Under the stronger single separable spatial mode model, the difference reshaped as filter by detector must also be an outer product. Several modes with the same rate can pass the first test and fail the second. This distinction revives the earlier spatial test without imposing its instantaneous filters, equal delays or known baseline on the primary comparison.

**Why fast processes need explicit limits.** For a normalized survival curve that is a positive mixture of exponentials, replace a fraction $\varepsilon$ with a component of rate $M$. The absolute change in survival is at most $\varepsilon$ everywhere, yet the initial decay rate becomes $(1-\varepsilon)k_0+\varepsilon M$ for original initial rate $k_0$. With finite error and no upper limit on $M$, the initial slope can be arbitrarily steep. This example concerns survival in a specified model. It does not turn a diffusion echo into survival or prove a universal impossibility theorem. Report how any turnover bound depends on the fastest allowed component.

**What a turnover bound needs.** For noncommunicating patches with physical mixture amounts $w_i\geq0$, outward counts $C_i$ and intracellular water exposures $E_i$ per unit amount, $K=\sum w_i C_i/\sum w_i E_i$. For positive total exposure, $K>q$ exactly when $\sum w_i(C_i-qE_i)>0$. Minimize and maximize that expression over mixtures consistent with the measured echoes and structural uncertainties. Opposite feasible signs give explicit rivals. The same physical amounts must predict all baselines and echoes using appropriate visibility factors. Substituting signal fractions for amounts without modelling relaxation breaks the argument. The linear comparison does not make uncertain geometry or exchange between patches linear.

### Project evidence

Line numbers refer to the current checkout. The first six rows cover executed evidence with different scopes. The final two distinguish exploratory results and prior ideas. All proposed follow-ups above remain unexecuted.

| Topic | Sources and numerical checks |
|---|---|
| Historical precision and transfer | [Profile sets](../analysis/two_delta_hypotheses/outputs/a2_profile_sets.csv) lines 4, 46, 88 give cortical log₁₀ spans 1.4085, 2.2196 and 0.5120. Raising ten to each power gives 25.6, 165.8 and 3.25. [Interpretation](../analysis/two_delta_hypotheses/FINDINGS.md) lines 71–114 and [harmonization](../analysis/priority1_audits/SUMMARY_REPORT.md) lines 9–15 describe the scope. See [historical findings](../docs/MADI_findings_index.md) and [catalog](../docs/INDEX.md) for earlier side tests. |
| Structure and calibration | [Process-only model](../analysis/post_abstract_strategy/alternative_substrate_comparison/REPORT.md) lines 6–18, [finite cell bodies](../analysis/post_abstract_strategy/neuropil_phantom_validation/REPORT.md) lines 10–18 and [regional tests](../analysis/phisoma_transect_validation/tables/statistical_tests_summary.csv) lines 2–5. [Implementation](../docs/deviations_from_paper.md) lines 74–84, [lattice outputs](../analysis/connected_cell_validation/stage2/out/tables/lattice.csv) header and line 4 give 29.9869 / 21.7098 ≈ 1.38. [Numerical and compact-control failures](../analysis/connected_cell_validation/REPORT.md) lines 63–78 and 120–128 limit interpretation. |
| Audited human ordering | [Design](../analysis/2026-12-14_cdmd_estimator_audit_v2/prereg.md) lines 40, 93–100, 143–156, 173–180, 192–214 and 263–273. [Independent replay](../analysis/reconciliation/audits/cdmd_estimator_audit_v2_blind_2026-12/verify_output.txt) lines 67–72, 80–97, 191–194 and 204–208. The denominator is 14 × 13 / 2. Full-mask shifts are +1.065 and −0.607. [Reconciliation](../analysis/reconciliation/audits/cdmd_estimator_audit_v2_reconciliation_2026-12/verify_reconciliation_output.txt) lines 1–15 verify the 17, range 0–79 and 0.295. [Audit report](../analysis/2026-12-14_cdmd_estimator_audit_v2/REPORT.md) lines 3–8 and [accepted scope](../research_decision_record.md) lines 382–400 govern interpretation. |
| Information limits | [Internal screen](../analysis/reconciliation/phase1_dictionary_screen/reports/final.md) lines 7–34, as corrected by [reconciliation](../analysis/reconciliation/audits/reconciliation_2026-12/reconciliation_dossier.md) lines 41–57 and 181. Maximum across [calculation N](../analysis/reconciliation/audits/reconciliation_2026-12/verify_N_output.txt) lines 4–40 is 0.658586 at line 6. Its simultaneous protection covers numerical sampling. [Rulings](../research_decision_record.md) lines 304–315 and 346–348. [Operational test](../analysis/2026-12-14_refusal_block1/REPORT.md) lines 3–10 and [repeat](../analysis/2026-12-14_refusal_block1_repeat/REPORT.md) lines 3–19. |
| Simulated recovery and relaxation | Equal-weight averages of [sealed cases](../analysis/astra_campaign/A_shared_clock/derived/per_case.csv) lines 2–37 give 0.73892 and 0.01742 at normalized noise standard deviation 0.004. [Relaxation controls](../analysis/astra_campaign/A_shared_clock/derived/secondary.csv) lines 182–195 yield 0.85943 uncompensated and 0.01429 corrected. [Earlier prediction test](../analysis/astra_campaign/A_shared_clock/reports/final.md) lines 94–114. |
| Alternative encodings and solver | [Waveform pilot](../analysis/neuropil_waveform_pilot/PILOT_DECISION_REPORT.md) lines 11–17 and [solver comparison](../analysis/astra_campaign/B_solver_audit/reports/review_r02_v1/final.md) lines 10–16. [Slit and wall](../analysis/astra_campaign/C_neck_wall/reports/review01/summary.csv) line 2 gives reductions of 1 − 0.37567/0.81721 and 1 − 0.37567/0.38728. [Case review](../analysis/astra_campaign/C_neck_wall/reports/review01/final.md) lines 17–31. |
| Class 2 only | [Within and between geometry](../analysis/sandbox/2026-12-16_inversion-directions/out/p3_orig_stdout.txt) lines 83–96. [Known geometry](../analysis/sandbox/2026-12-16_cohort-inversion/out/p2_stdout.txt) line 6 and [thermal cohorts](../analysis/sandbox/2026-12-16_cohort-inversion/out/p3_main_summary.csv) line 11. [Size series](../analysis/sandbox/2026-12-16_residual-rank/out/p12_R25_s0.06.json) lines 56–100 and [refit](../analysis/sandbox/2026-12-16_residual-rank/out/p5_refit.json) lines 34–57. [Survival](../analysis/sandbox/2026-12-16_window-crossing/out/p1_specimens.csv) lines 4, 6, 9, recalculated as $-\log S(19)/0.019$ and $\log[S(19)/S(49)]/0.030$. [Echo differences](../analysis/sandbox/2026-12-16_window-crossing/out/p2_stdout.txt) lines 17–22, +0.00400, −0.01107, −0.01261 at b = 1500, 4750, 6000 s/mm². |
| Prior proposals and overlap | [Original questions](../docs/MADI_research_prompts_2026-12-16.md), [campaign synthesis](../docs/research_campaigns/exchange_identifiability_2026-12/synthesis/exchange_identifiability_synthesis.md) lines 58–168, [mixture and pairing work](../analysis/reconciliation/working_notes/estimator_brainstorm/round2/round2.md) lines 13–105, [spatial modes, area and bounds](../analysis/reconciliation/working_notes/lit_synthesis/astra_field_synthesis.md) lines 57–113 and [post-campaign critique](../analysis/astra_campaign/reports/post_campaign_ideas.md). These motivate the proposals and do not change a ruling. |

### What changed after the four reviews

- **Red cells.** The [Opus full-text update](../docs/research_campaigns/exchange_identifiability_2026-12/deep_literature_investigation/NEW_EVIDENCE.md), sections S1–S2, supersedes its abstract summaries. Checked against the local papers, [Thelwall](../docs/papers/uploads/thelwall_2002_erythrocyte_ghosts.pdf) pp. 653–654, Table 1, and [Latour](../docs/papers/uploads/latour_1994_packed_erythrocytes_dt.pdf) pp. 1231–1232, Table 1 and discussion of sample C. The untreated ranges use the four density rows. The ratios are 44.9/20.5 and 25/10.0. The PDFs are local only. I narrow the [proposed simulation](../docs/research_campaigns/exchange_identifiability_2026-12/deep_literature_investigation/RESEARCH_SYNTHESIS.md) because fitted outputs cannot double as independent inputs.
- **Neural alternatives.** [Neon 1](../docs/research_campaigns/exchange_identifiability_2026-12/deep_literature_investigation/2026-12-16_neon_literature_search/agent-1.txt) explicitly used prior knowledge. Its finite-window argument motivates the restricted example above. [Neon 2](../docs/research_campaigns/exchange_identifiability_2026-12/deep_literature_investigation/2026-12-16_neon_literature_search/agent-2/research_synthesis.md) lacked the local corpus. Treat its Jensen benchmark and code availability as leads pending verification. [Chakwizira et al.](../docs/papers/extracted/chakwizira_2026_spines_dde_fwf.txt) lines 789–800, Figure 6, already compare permeable and impermeable spines. Reversibility alone does not limit a system to two visible patterns.
- **Measured echoes.** [Williamson et al.](https://doi.org/10.7554/eLife.51101), Figure 3 and Methods. [Structural inspection](../analysis/2026-12-16_williamson_dexsy_feasibility/inspection_output.txt) lines 30–45 and 65–75 show real and imaginary grids, six untreated records × three sets and treated sets of 3 + 3 + 3 + 2. Compare the five rapid-series identifiers at lines 201, 217, 232, 247 and 262. [Feasibility audit](../analysis/2026-12-16_williamson_dexsy_feasibility/FEASIBILITY_REPORT.md) §§B–E documents scaling, bath, missing order and proposed sensitivity targets. These are design choices pending review.

### Other primary sources

- **Prior analyses.** [Real-time exchange measurement](https://pmc.ncbi.nlm.nih.gov/articles/PMC7427561/), discussion of timing dependence, [restriction and exchange](https://pmc.ncbi.nlm.nih.gov/articles/PMC10104504/), Figures 2 and 6, and the [diffusion exchange ratio](https://pmc.ncbi.nlm.nih.gov/articles/PMC11451752/) establish why another apparent-rate comparison would be weak. [Cai et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC13387582/) demonstrate localization in a reflecting domain. [Kiselev and Li](https://arxiv.org/abs/2601.20657) examine recovery in impermeable neuronal geometries.
- **Structural and transport assumptions.** [Schillmaier et al.](https://doi.org/10.1007/s10334-023-01107-w), Table 2, Figure 5 and Discussion, give conflicting density-direction cues, so I use the existence of dependence only. [Eriksson et al.](https://doi.org/10.1371/journal.pone.0177273) address relaxation. [Scher et al.](https://doi.org/10.1002/nbm.70224), equations 17–20 and sections 4–5, compare same-sample methods and alternative pools. Their experimental supplement is listed, its contents unverified.
- **Limits on independent validation.** [Obata et al.](https://doi.org/10.1038/s41598-018-36264-9), Methods, Figure 5 and Table 1, compare tracer replacement in individual cells with packed-sample MRI. The underlying data are available by request. Their composite MRI time equals the outside fraction times the fitted inside lifetime. [Williamson et al.](https://doi.org/10.1016/j.mrl.2025.200225) model redistribution across multiple environments. [Ravin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC13826779/) pair optical responses and magnetic resonance but do not independently count membrane crossings. [Mezzano et al.](https://doi.org/10.1002/mrm.70507) provide the relevant human cross-model benchmark.
