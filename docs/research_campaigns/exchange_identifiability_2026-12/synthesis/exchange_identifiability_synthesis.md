# Which exchange differences can diffusion MRI defend?

**Independent campaign synthesis · 16 December 2026 · Research advice only**

The accepted Hold stands. All E-DIR, E-COH, E-RES and E-WIN evidence below is exploratory **Class 2**, including my arithmetic on saved outputs. This is a retrospective synthesis. No formal audit, new experiment, study authorization, human protocol recommendation or decision-record change follows from it.

## My judgment

**The most consequential result is that the same mechanism can produce convincing agreement or convincing disagreement.** Consider two tissues with the same outward-rate label. Change their size distributions. In one region of the simulated dictionary the fitted rates move in opposite directions. In another region both rise together, reproducibly. Even supplying each voxel’s true geometry can convert disagreement into agreement while increasing fictitious between-person differences. A strategy that rewards stable rankings, good signal fits and agreement across acquisitions can reward the wrong answer on all three counts.

Conversely, two systems can genuinely exchange places in their **first-exit** ordering over time. A scalar fit that forces agreement would then suppress a real difference. This is the dilemma worth building a thesis around. The project needs to distinguish a comparison the data support from one the fitting rule supplies, and a difference in physical targets from an error in either fit.

**Revised priority after reviewing the full project record.** I would advance neither sandbox result to a clean rerun now. Both are scientifically useful. Neither resolves the most expensive uncertainty for a biological exchange program. Can an achievable MRI measurement distinguish a change in transmembrane water transport from a change in geometry when the answer is known independently? I would first establish whether the lab can make that comparison in a controlled physical system. Keep the cortical inversion as a challenge any proposed explanation must face.

### Why the portfolio changes the decision

My initial ranking assumed that recovering the outward label more faithfully was the next step toward measuring transport. That assumption deserves a test of its own.

- **The size-turn study has asymmetric value.** A failed replication could expose a numerical artifact worth fixing. Success would tell us how to recover an imposed label in the Voronoi family. It would still leave open whether real tissue varies along that family’s size axis. The connected-cell length series even suggests a possible reversal between true and fitted volume, although its failed convergence check weakens that evidence. I would retain the turn as a software regression case. A targeted numerical check is worthwhile if the research deliverable specifically concerns V0.
- **The window study has a stronger physics question but a weak discriminator as proposed.** A pure intermediate can cross a mixture in a curved signal family. Sealed internal modes and changing relaxation weights can also produce timing dependence. A successful forecast on another lattice establishes transportability within that model. It earns priority if it predicts an observation that a plausible sealed or geometry-changing system cannot also reproduce.
- **The index shifts the burden of proof.** The soma-free and impermeable neuropil controls reproduce parts of the apparent exchange story. Even a simple matched-b copy was competitive in a selected cross-dataset comparison. Those tests involve different samples and endpoints from the within-CDMD inversion. They neither explain that inversion nor disprove exchange. They do make another successful same-family recovery study less decisive for biology. [I4, I5]

### The comparison I would design first

**Can MRI detect a calibrated change in water transport across a barrier while rejecting a matched structural change?** Start with a tractable barrier system in which the lab can independently measure water transport and geometry. A change within the same specimen is a narrower, more defensible problem than ordering unrelated people. It does not validate the latter.

1. **Choose the reference first.** For a barrier with independently measured diffusive water permeability, exposed area and internal water volume, test the prediction for outward flux under a stated mixing model. Check its assumptions and measurement uncertainty. Osmotic transport, unrelated tracer kinetics and first-exit survival need their own calibration. If no credible reference is available, keep the endpoint at signal prediction and make no membrane-rate claim.
2. **Cross transport and structure.** Include a transport change at measured stable geometry, an independently verified equal-flux geometry change, their combination and a sham. At fixed permeability a geometry change can change flux. Track the actual reference value in each condition. Measure diffusivity, relaxation, temperature, baseline stability and any collateral effects of the perturbation. Include a sealed, internally connected rival where feasible. Use independent specimen preparations as replicates.
3. **Make a risky prediction.** Identify two explanations that agree on the initial observations. Before acquiring a held-out waveform, predict the signed difference and uncertainty for both. Require separation larger than reference uncertainty, preparation variability and scanner repeat error. Compare against matched-b copying and the simplest repeat at equal cost. If no feasible observation separates them, document the limitation before spending on an acquisition. Existing waveform and neck-versus-wall studies make this a real possibility.
4. **Let the outcome choose the next investment.** If the raw measurement tracks independently verified transport and rejects the structural control while V0 fails, the estimator study becomes compelling. If distinct models fit the initial data and only the heterogeneous model predicts the withheld contrast beyond controlled rivals, the window study moves up. If all fail, use the physical discrepancy to constrain forward-model development. If only the paired change works, pursue within-specimen sensitivity and leave cross-person ranking unresolved.

**Immediate investment** would be a feasibility assessment with transport and imaging collaborators, roughly one to two researcher-weeks to identify an available system, reference assay, attainable uncertainties and incompatible predictions. No new simulation or scanner allocation is assumed. Physical costs and replication requirements depend on that assessment. Earlier planning already contemplated a controlled perturbation [I3]. The change here is to establish its feasibility before underwriting another simulation campaign. This is a proposed direction, not a claim that a suitable platform exists.

### Relative support

| Explanation | Strength within the evidence here | Limit for the cortical inversion |
|---|---|---|
| Estimator-induced bias | Strongest direct mechanism. A change in posterior weight across geometries can overwhelm the correctly signed response within geometries. False regional differences can survive repeated measurements. | Strong candidate contributor. The synthetic populations do not routinely reproduce the human joint pattern. Neither arm earns biological priority. |
| Acquisition limitations | Strong evidence for the specified dictionary contrasts and precision. A rate change can look very similar to a geometry change. Earlier decision bounds constrain even an estimator with extraordinary prior information. | Explains vulnerability to bias. Weak information by itself does not predict a persistent reversal of sign. |
| Forward-model mismatch | Demonstrably capable of breaking inference under particular synthetic violations. A missing constituent can matter even when unused shells look ordinary. | Live alternative. A model with no omitted constituent already produces false rankings. The campaign supplies no unique signature of missing cortical physics. |
| Heterogeneous kinetics | Convincing existence example in a fixed lattice with imposed heterogeneity. Flux, survival and shell signals answer different questions. | The weakest link is transfer to tissue. Neither the distribution of rates nor the relative weights of these environments were independently measured in cortex. |
| Instrumental and other physical effects | Persistent additive offsets can reverse rankings in the bank. Restricted motion, connectivity, relaxation and varying diffusivities provide competing sources of time dependence. | A fresh within-visit error alone is a poor explanation for crossed repeats. Stable participant-specific effects remain possible. Their sizes and covariance need external calibration. |

These are judgments of evidence for mechanisms. The data do not support a percentage attribution of the human effect. The same subject-specific anatomy can change the signal, affect which geometries receive posterior weight, and change the physical time course of escape.

## What was already known

The [original question](../../../MADI_research_prompts_2026-12-16.md) asks what property of exchange survives variation in composition, over which windows, and what could falsify that interpretation. The [accepted record](../../../../research_decision_record.md) concerns a particular endpoint, the cortical median of voxelwise posterior means of a dictionary outward-rate coordinate. Call the generating label k and its fitted value K. A1 uses the shorter separation and A2 the longer. Their b-values and direction counts also differ. The combined six observed shells in this campaign have a different noise budget from the balanced SIX design in Phase 1.

The human observation is substantial. In the full first-visit sample, **76 of 91** cortical pairs reversed between arms. The crossed visits also reversed frequently. Pair counts reuse people. The accepted audit retained the local response to a high-b perturbation and withdrew the specific robust between-person packing-band attribution. Changing support and weighting could produce almost any degree of apparent repair. None of the eligible processing changes passed the joint test. The magnitude variant remains invalid as computed. [Human and audit evidence, H]

The pre-campaign evidence materially changes how to interpret a promising estimator.

- **Phase 1** withheld the proposed SIX advantage over strong mixed triplets. The later numerical bound on worst-stratum correct calls was at most **0.659** even at n64 across the original designs under that specific observation law and false-call constraint. This is a conditional bound on a decision problem. It does not bound a different regional population, new measurement or new physical target. An optimistic estimator comparison must explain which information or assumptions changed. [P]
- **Studies A, B and C** established distinct cautions. Idealized preparation changes exposed multiple recovery modes in sealed geometries, and uncompensated detector relaxation could also trigger the test. A meaningful narrow-pulse advantage failed the frozen comparison against converged inference. Neck versus wall remained inconclusive on sealed controls. The waveform pilot improved specificity while missing its precision criterion. More signal structure can reveal a violation without identifying membrane transport. [A–C]
- Earlier work already constructed false agreement by fixing common geometry weights, found backwards steps in noiseless fits, and searched for unresolved mixture rivals. The new contributions are the link to persistent synthetic populations, the paired warning-versus-error comparison, and the chain from transport tallies through matched shells to different fitted summaries. [H, M]

## What the four explorations add

### 1. E-DIR separates a loss of information from a reversal introduced in the fit

For a posterior over geometry g, write K as the sum of geometry probabilities p times conditional rate means μ. For a finite change, bars denoting endpoint averages,

$$
\Delta K=\sum_g \bar p_g\,\Delta\mu_g+\sum_g\bar\mu_g\,\Delta p_g .
$$

This identity has no causal assumptions. Its **signs and magnitudes** are empirical. At the selected geometry g232, a true increase from 60 to 70 s⁻¹ gave an A1 within-geometry contribution of +9.43 and a reweighting contribution of −14.48, giving **−5.05 s⁻¹**. A2 gave +10.52 and −7.44, hence about **+3.1 s⁻¹**. The same competition appears in the other selected reversals. Supplying the actual geometry restores the sign in those examples. It does not guarantee the amplitude everywhere. At g107, even conditional responses were only +2.51 and +3.66. [D1]

At the signal level, I recalculated a median signed cosine of **−0.964** between a rate increase and a density increase at nearly fixed volume, over 319 eligible geometries. The median residual after projecting onto that line was **0.267** of the rate distance, with a 90th percentile of **0.866**. Some geometries therefore preserve much more distinguishing signal than others. A negative coefficient on an upward density step extrapolates in the opposite direction. It does not supply a simulated, admissible lower-density rival. The span of enough unrestricted nuisance vectors can fill the entire observation space by construction. A valid rival must obey sign, magnitude, support and joint physical constraints. [D2]

This reconciles two apparently competing messages. Geometry can be hard to distinguish from exchange in the signal, and the particular posterior mean can convert that ambiguity into a systematic backwards response. A more informative measurement and a different estimator could both be useful.

### 2. E-COH makes a falsifiable population prediction, with a substantial miss

The most informative law varied the distribution of cell volume across synthetic people at a common k, targeting similar packing. In the thermal-only condition the median repeat rank correlations were **+0.88 and +0.93**, yet the median between-arm correlation was **−0.43**. Between-person SDs were **3.00 and 2.62 s⁻¹**, with repeat errors **0.60 and 0.50**. Only **one of eight** cohorts met the exploratory joint band. The most discordant had **69** opposite pairs, short of the human **76**. The band did not require matching absolute repeat errors, arm levels or visit shifts. At constant truth every nonzero estimated difference is false by definition. Its size, persistence and direction were the informative outcomes. [C1, H]

The reason is visible even in the near-matched packing transect. As simulated volume rose from 0.51 through 2.87 to 6.31 pL, A1 moved **77.49 → 58.78 → 69.29**, while A2 moved **56.65 → 69.94 → 72.16** at the same k. This is a local turn. A1 also rises at very small sizes and A2 has small dips. Moving the population center from 0.7 to 6 pL shifted the median cross-arm correlation from **−0.42 to +0.95**. The center shift is a useful prediction within the same simulation family, with reused random streams. It is not independent replication. Size, density and realized packing move together when snapping to the grid. In particular, fixed packing requires density to change with size. [C2, R1]

The oracle control is more revealing than a higher correlation alone. In one noisy constant-rate cohort, conditioning on true geometry changed cross-arm correlation from **−0.61 to +0.92**, while the two spurious SDs grew from **2.58/2.67 to 3.82/3.64**. On a stressed rate–packing law it recovered useful direction against varying truth. Conditioning removes one source of bias and leaves geometry-dependent shrinkage. Forcing identical geometry weights across different people is a different intervention again. [C3]

The rate-only, packing-only and normalization laws provide no general exclusions. For example, in the rate-only law, people shared a geometry distribution, yet their actual voxel samples differed. The persistent highest-shell offset produced a striking noiseless rank inversion but very little spread, and no thermal-only cohort passed the joint band. Uniform gain cancels on normalization. A differential baseline error, an additive error on all diffusion shells and an offset on just the highest shell are different hypotheses. Measuring their covariance independently is more useful than tuning an amplitude to match a cortical rank. [C1, C3, D2]

### 3. E-RES shows why a good fit is an inadequate warning

The cleanest evidence is regional. At equal k, the groups aimed at 2 and 6 pL differed by **+7.03 and +5.85 s⁻¹** on the first visit and **+6.94 and +6.01** on the second. In another seed the first-visit differences were **+2.46 and +5.92**. These are differences of group means of person medians. For comparison, a true +10 step at the first center in the first seed yielded **+1.00 and +1.87**. Seed sensitivity matters. [R2]

An exact noiseless bank node always permits zero residual at truth. A posterior mean averages many candidates and can move far from that node. In one case the joint six-shell profile assigned zero loss at 60 and only 0.002 at 90, with a posterior mean near 85. In another example supplying both constituents and their weights narrowed the compatible range sharply. This grants extra information. A small excess cost for equality or the opposite sign indicates ambiguity under that loss, without a calibrated confidence level. [R3]

I recounted the noisy voxel pairs. Of **1,146** same-sign false gaps exceeding the chosen response cut in both arms, six-shell misfit missed **1,102** and unused-shell prediction missed **1,112**. But even identical-node noisy pairs produced **102 such gaps in 300**. The response cut was the median noiseless fitted step, far from a calibrated repeatability standard. The other **504** size comparisons included **307 discordant false gaps**. Calling all 504 undamaged overstates specificity. The true-step reference and the size challenge also sampled different geometry distributions. No broad superiority of the joint ambiguity score follows. [R4]

**The pooled result needs correction.** At the higher synthetic noise scale I count **10/12** exact +10 step contrasts, **12/12** positive signs and **4/6** exact zero null contrasts. Only **10/12** individual group rate estimates were exact. In the larger-size group one seed estimated 55 and 65 instead of 60 and 70, preserving the matched gap while biasing both levels. At the lower noise scale three step contrasts ending in that group tied. Comparisons share groups. The code sums voxel profiles across every person in a group, uses the first visit for this comparison, and gives the estimator the true common-rate structure. That does not test individual ordering. [R2]

One nuisance example makes the risk concrete. An additive offset of 0.005 on the fitted shells of the second member changed a true +10 pooled estimate to **−5**, with an equality penalty of **66.29**. A wrong model can become confidently wrong as more observations accumulate. Conversely the unequal 10% same-rate mixture changed a false pooled gap from +5 to +10 with prediction error moving only **4.552 → 4.615**. The often-cited **5.218** belongs to a different assignment of contamination. A universal early warning is unsupported. [R5]

### 4. E-WIN disentangles three meanings of faster

Flux counts outward events including recrossings per intracellular exposure. First-exit survival P concerns the initially intracellular walkers that have never left. The interval rate is the log survival drop divided by elapsed seconds. PGSE records phase accumulated over trajectories, including outside starts and returns. A long separation contains early motion as well. Treating it as a late-only survival measurement would assume the conclusion.

I recomputed the interval rates from the saved evaluation survival fractions. All rates below are in s⁻¹. The mixtures combine noncommunicating patches of the same sphere lattice. [W1]

| Specimen | Outward flux | First exit 0–19 ms | First exit 19–49 ms | Cumulative 0–49 ms |
|---|---:|---:|---:|---:|
| Pure 30 | 29.96 | 29.43 | 29.50 | 29.47 |
| 60% slow 10, 40% fast 60 | 30.00 | 24.43 | 15.78 | 19.14 |
| 40% slow 10, 60% fast 60 | 40.00 | 33.47 | 21.17 | 25.94 |

The nearly flux-matched pair separates in **both** escape windows. The higher-flux mixture escapes faster early and slower late. Faster components disappear from the survivor population first. No change in any component’s membrane properties over time is needed. The early/late crossing is in the saved physical observables. The example was chosen within a crossing region, so it gives no prevalence estimate.

**A sharper prediction comes directly from the pure signals.** For fast share w the assumed patch signal is a straight line between the two component signals. Its crossing of the pure 30 signal in shell j occurs at

$$
w_j^*=\frac{S_{10,j}-S_{30,j}}{S_{10,j}-S_{60,j}}.
$$

Using the rounded template batches alone gives the following predictions. The last two columns use the separate evaluation batches at 60% fast share. Positive differences mean the mixture attenuates more. [W2]

| Matched b, s/mm² | Crossing share at 19 ms | Crossing share at 49 ms | Pure minus mixture at 19 ms | Pure minus mixture at 49 ms |
|---:|---:|---:|---:|---:|
| 1500 | 0.505 | 0.583 | +0.0161 | +0.0040 |
| 4750 | 0.542 | 0.655 | +0.0082 | −0.0111 |
| 6000 | 0.548 | 0.666 | +0.0064 | −0.0126 |

This retrospective calculation predicts the split at the longer separation without fitting a rate. The arithmetic is built into linear mixing. **What needs explanation is the timing and b dependence of the pure response curvature**, which determines how far the crossings separate. Comparing two weights on the same chord alone cannot reverse a monotone shell’s order. Here the comparison with a distinct pure intermediate makes the crossing possible.

There is a useful reversal of perspective here. If the two pure endpoints are known, each shell independently implies a fast fraction by substituting its measured signal for the pure 30 signal in the formula. The ideal mixture must return the **same fraction** everywhere. The intermediate pure system returns **different fractions** across shells. Thus the very disagreement that defeats a universal scalar ranking could distinguish a particular pure system from a particular mixture. The hard question is whether that separation survives unknown endpoints, geometry, relaxation and noise. A realistic comparison must allow the pure rival to change geometry too.

The actual free-geometry A1 and A2 estimates switch sign near fast shares **0.55 and 0.66** on the evaluated grid. The physical early and late thresholds are about **0.52 and 0.78**. At 65% fast share the longer-time shells split, and projecting onto the interpolated pure lattice curve can favor the mixture while cumulative escape favors pure 30. That projection already imposes a single-component model on a mixture. It cannot establish that the full PGSE vector lost information. The split itself may identify heterogeneity. Neither lengthening Δ nor adding a third time is guaranteed to recover late escape. [W2, W3]

## Assumptions that can decide the answer in advance

I used the [six reviews](../reviews/), [two reconciliations](../reconciliation/) and [revised prompts](../experiment_prompts/) as competing arguments. The following issues survive the revisions or change how I read the results.

- **One latent factor.** R1’s negative square-root reliability relation is a useful special case for linear Pearson correlations with independent errors. It cannot bound true exchange variation from these ranks. Extrapolating one regional step slope across a nonlinear population likewise cannot exclude true rate variation in A2. I reject the categorical exclusions of rate and CSF in the earlier reconciliation. A common perturbation on existing observations does not explain how a distribution of people arose.
- **Shared simulation error.** R2 and R3 were right to press on calibration. Reusing the generating node in the fit makes exact lookup a software check. The refined bank reuses simulations, and five of the six fitted b columns use interpolation. That weakens positive recovery claims. A failure under such favorable conditions remains a useful counterexample. Equal grid weighting describes neither prior mass nor prevalence. [D1]
- **What actually changed.** E-DIR moves density at nearly fixed volume. E-RES’s lower-packing neighbor near 2.87 pL also reduces volume to 2.45 pL and increases density. Its negative projection coefficient points away from that neighbor. The two tests do not demonstrate the same physical mimic. E-DIR’s blanket absence of reversals above 10 pL also fails for packing changes, with ten cases in the upper bin. [D2, R1]
- **Baseline and warning mismatches.** The current E-RES prompt specifies one shared baseline per specimen. The recorded code draws one per timing and scores separate covariance blocks, unlike E-COH’s shared denominator. This changes cross-arm noise dependence. Its direction of impact is unknown. The residual cut was calibrated on pure nodes, so it mainly tests departure from that family. A harmful shift along the family need leave no large residual. R5 and R6’s directional idea is valuable only if its inputs are observable without knowing the true perturbation. [R4, R6]
- **Selection and units.** R4 correctly separated earlier case-level work from the new population question. Eight cohorts, reused geometries, offset sweeps with one seed, and many mixture weights from the same components are thin evidence. A step, a pair, a voxel, a person and a layout are different units. Identical lattice halves even gave very stable bootstrap signs for small differences. The templates stayed fixed during resampling. A threshold from one split cannot calibrate resolution. [C1, R5, W3]
- **Provenance.** E-DIR logged accidental display of participant-derived calibration rows and reported discarding them. I used no such calibration values. All campaign noise scales here are synthetic. Several saved CSV and JSON files are local-only. The checked-out E-RES and E-WIN prompts include working-tree edits, so code and executed outputs take precedence over intended design. [D3]

## What has already been done?

I checked both proposals against the [MADI findings index](../../../MADI_findings_index.md), including its historical run references. Its snapshot ends on December 9, so I also checked the later Phase 1, A–C, Block 1, estimator and sandbox records. **I found no completed study answering either full question. Several proposed components already have executed results.** The remaining scientific tests are narrower than the initial descriptions. This is a repository overlap check, with no claim of novelty in the field.

| Prior experiment | What to retain as existing evidence | What would justify new work |
|---|---|---|
| Index 005–008, 069 · Independent off-grid MC and convergence | P1.3 already generated **50** off-grid points at the acquired CDMD shells. The realized design covered volumes **0.47–1.41 pL** and labels **12.5, 32.5, 57.5, 82.5, 107.5 s⁻¹**. Its endpoint was interpolation error. Separate tight-cleft tests examined time-step sensitivity. [I1] | These points do not straddle the putative A1 turn near 2.9 pL or contain the 60/70 contrast. Ask if **the sign of a between-person error** survives independent direct simulation on both sides of the turn. Do not repeat a generic interpolation survey. |
| Index 014–015, 019, 022–025, 047, 067, 076–077 · Geometry, estimation and timing | Conditional precision, on-grid bias, equal-cost timing changes, predicting one timing from another, identical-target timing controls and recovery with a different neuropil model all have precedents. Phase 1 and the CDMD audit also tested known steps and geometry nulls. [I2, P, H] | Measure the incremental value of **noisy independent structure versus replacing a measurement versus changing inference**, on the same blinded specimens, at the individual level. Another Fisher comparison, same-bank bias table or timing transfer score alone adds little. |
| Later Block 1 and estimator work, E-DIR/COH/RES | Fresh layouts and step-size checks already exist at selected nodes. Earlier exploratory work constrained exact structural moments and tested regional quadratic scores. The sandboxes tested true geometry and group pooling. [BUD, I3, M, C3, R2] | Separate the value of independently measurable structural **spread** from means alone, with uncertainty in both. Demand individual recovery when pooling assumptions fail. Leave the closed benchmarks closed. |
| Index 062–068, 093–097 · Sealed mimics, restriction, lattice and timing | The connected-cell study already checked pure lattice flux, survival and fitted rates as well as timing transfer on alternative geometries. The restriction probe crossed a signal ratio by varying a single label. E-WIN then linked flux, escape and mixed signals at one radius. [I4, W1–W3] | Freeze **where shell order and escape order diverge** and test the prediction at an unseen radius and timing against independently generated, geometry-changing rivals. A crossing found by sweeping the original mixture fractions is already on record. |
| Index 073–077, 079–082 and Studies A–C · Model alternatives | Preparation-dependent modes, relaxation bias, specificity, cross-window prediction and neck-versus-wall discrimination already have controlled comparisons. [A–C, I2] | Use these as competing explanations for a particular predicted reversal. Separate success at predicting held-out signals from success at identifying transport. |

**Reuse boundary.** Existing outputs can establish feasibility, expose overlap and inform development. Results already examined cannot serve as independent confirmation. In particular, the shell crossing formula above follows from linear mixing. Predicting the crossing after measuring every pure endpoint at the test timing would give away the answer. The genuinely held-out prediction must precede access to those endpoint signals as well as the mixture signals.

## Two conditional rerun designs, both deferred

These are proposals for separate decisions. The sizes are planning estimates, with no power guarantee. Neither proposes reopening a closed study or testing the frozen refusal rule.

### Estimator study · Which intervention recovers individual ordering across the predicted size turn?

**Primary prediction.** At fixed outward label, varying size across the descending part of A1’s response will generate opposing fitted changes. Beyond the turn the changes will tend to agree. The change of sign should persist on fresh direct-b signals if it reflects the geometry of the estimator rather than shared table errors. More importantly, can either side be distinguished from a genuine rate change using the same observations?

**Independent truth.** Use a new off-grid panel spanning both sides of the predicted turn and several packing levels, chosen before seeing new fits. Simulate the actual b-values directly with fresh layouts and walker streams. Keep the original inference bank frozen. Record realized packing, size, surface area, outward counts and exposure, and check time-step and layout uncertainty against the signal differences under test. Separate a fixed-label null from a flux-matched null if calibration drifts. Equal permeability is yet another null. A size change at constant outward rate may require changing permeability.

**One crossed comparison.** Include equal rates with altered geometry, both directions of a rate step with geometry held, and joint changes that reinforce or cancel. Score distances to actual feasible rivals before fitting. On exactly the same noisy observations compare voxel V0, a person-level profile and a partially pooled model allowing genuine within-person variation. Compare each at the same input budget, first with ordinary geometry uncertainty, then with independently perturbed structural measurements, then exact geometry as an information benchmark. Separately replace part of the acquisition with a matched-b timing contrast selected on development simulations only. Cross the same b lists with both separations at matched precision to isolate timing from shell selection. Keep a further directly simulated observation hidden from selection and fitting. Use one shared baseline, a separate-baseline sensitivity and visit effects. Include same-rate mixtures and heterogeneous-rate people as challenges to pooling.

**Readout.** Predefine the population-level target for each panel. Score signed error, false gaps on ties, step attenuation, rank against known truth, uncertainty coverage and hidden-signal prediction. Inspect worst geometry strata as well as averages. Keep individual people separate. Resample independent layouts and cohorts, carrying shared bank error through comparisons. A gain must exceed simulation uncertainty and survive a nuisance challenge. Fit quality alone cannot win.

| Result on independent cases | Research consequence |
|---|---|
| Turn vanishes or shifts with integration precision | Repair the numerical bank and interpolation before interpreting tissue mechanisms. |
| Feasible rivals are well separated and an alternative recovers truth on identical inputs | Invest in inference and calibration. Quantify which assumptions make the gain possible. |
| Rivals overlap and only independent structure or a replacement measurement separates them | Invest in the information source that worked. If only exact geometry helps, establish the structural precision needed before buying a new scan. |
| Pure cases pass and mixtures fail despite narrow intervals | Challenge a minimal mixture model on withheld signals against gain and relaxation rivals. |
| All reasonable alternatives remain ambiguous | Narrow the target or report a bound. Do not optimize a point estimator against the same cases. |

**Planning cost.** For example, 24 geometry settings × 3 labels × 4 layouts × 2 time steps gives 576 batches. At the earlier local runner’s average this is about 1.3 GPU-hours and 3.3 GB raw. Allow **3–10 GPU-hours, 4–16 CPU-hours, 10–30 GB and roughly two to four researcher-weeks** for new signal outputs, controls and independent checking. This assumes comparable walkers per batch and reuse of trajectories for extra encodings. A precision shortfall could multiply the cost. A new full bank is outside this estimate. Synthetic structural noise measures required precision. Only independent metrology can establish whether that precision is attainable. [BUD]

### Transport study · Can the divergence of shell and escape order be predicted at a new radius and timing?

**Independent truth.** On new lattice radii at matched packing, use independent pure components, directly simulated intermediate rates and new mixture fractions. Keep a third timing and one radius out of model selection. Separate template and evaluation seeds and propagate uncertainty in both. Record exposure, recrossings, survival and signal on linked trajectories. Verify the pure response and first-exit convention with a second numerical method or independent implementation. Include a sealed geometry with internal connectivity, a one-rate control and a relaxation-weighted mixture. Score noisy observations as well as simulation means.

**Critical comparison.** Predict the shell-specific crossings and the ordering at the hidden timing before seeing evaluation signals. Test a scalar rate model against a constrained heterogeneous model and a geometry-only rival, with equal access to calibration. Compare full-vector predictions with projection onto a pure curve. A shell split that predicts escape on new systems supports a window-specific target. A split that predicts only the MRI waveform supports a descriptive signal contrast. If a sealed or relaxation rival passes equally well, membrane specificity fails. If the effect disappears at realistic precision, keep the physical example and deprioritize translation.

**Planning cost.** Three radii × six pure settings × two independent sets of 16 batches gives 36 run units. At the historical lattice throughput this is about 2.2–6.7 GPU-hours for the original horizon. Allow **6–24 GPU-hours, 2–8 CPU-hours, 5–20 GB of reduced outputs and two to four researcher-weeks** for longer trajectories, convergence and rival controls. Benchmark before treating that as a ceiling. Mixture recombination is cheap. A second solver developed from scratch and physical validation are separate costs. [BUD]

## A PhD program with a result even if a universal rate fails

**Aim for a theory that predicts which physical comparisons survive a specified measurement, and supplies counterexamples when they cannot.** The deliverable would be a tested map from tissue assumptions, waveform and precision to a measurable quantity, a useful error bound and a pair of physically different systems that challenge it.

1. **Mathematical foundation.** Start with noncommunicating patches and known weighting. Let columns of S be component signals and p be nonnegative weights summing to one. For a linear target \(a^\top p\), exact recovery from \(Sp\) for every mixture is possible precisely when a is in the row span of S augmented by the normalization row. Otherwise a null vector preserves signal and total weight while changing the target. Perturb an interior mixture in both directions along it to construct the counterexample. With noise, bound the largest target difference among physically admissible pairs whose predicted signals remain close. Apply this first to survival at fixed times with known initial weights. For interval rates, flux ratios and unequal relaxation, retain the proper numerators and denominators and bound them jointly. Extend earlier mixture optimization [M] to linked transport observables. The linear algebra is elementary. The research contribution would be physically credible bounds that predict unseen failures.
2. **Forward physics.** Build a library of linked trajectory observables across independently varied permeability, surface-to-volume ratio, connectivity, diffusivity and relaxation. Compare outward flux, survival, return-sensitive occupancy correlations and waveform responses. Require the simplest added mechanism to predict data its rivals miss. A switch from k to a two-way rate or permeability changes the target and nulls. It cannot create missing information.
3. **Acquisition design.** Optimize for breaking the closest plausible rival pair under equal scan time, TE, angular sampling, baseline and drift costs. Compare another separation, altered pulse duration, preparation or mixing time, and independent structural or relaxation information against the strongest simple repeat. Hold out entire geometry families. A local Fisher-information gain is useful for screening but cannot exclude distant mixture rivals.
4. **Physical validation.** Seek a transport and microscopy collaborator. Build a controlled series in which barrier transport and geometry can be varied separately, with sealed, connected and mixed controls. Measure geometry independently, characterize relaxation and temperature, and obtain a water-specific transport reference with an independently quantified error model. A bulk permeability assay can test a flux prediction only through explicit area and volume calibration. A tracer with different transport cannot validate water first exit by assumption. If late survival has no defensible reference, restrict the claim to the independently measurable quantity. This is the largest scientific risk and worth addressing early.
5. **Translation.** Only after independent validation and separate approvals, freeze predictions of shell-level changes, repeat dispersion and failure regions before examining a new human cohort. Test scanner and session transfer, motion, partial volume and structural dependence. Treat a successful human prediction as transportability evidence. Absolute biological accuracy still needs an independent anchor.

My highest ambition would be a prospective prediction of **where the sign of an apparent exchange difference will reverse**, followed by a measurement that resolves the competing mechanisms in a physical system. A rigorous demonstration that only a bounded, window-specific quantity survives would also be a substantial result. I would deprioritize another shell-count tournament, a larger unconstrained tissue model, and any attempt to identify the correct cortical ranking by agreement alone.

## Evidence guide

Line numbers refer to the local checkout at review. Paths below are relative to the repository root. For sandbox rows, D, C, R and W abbreviate the corresponding [inversion-directions](../../../../analysis/sandbox/2026-12-16_inversion-directions/), [cohort-inversion](../../../../analysis/sandbox/2026-12-16_cohort-inversion/), [residual-rank](../../../../analysis/sandbox/2026-12-16_residual-rank/) and [window-crossing](../../../../analysis/sandbox/2026-12-16_window-crossing/) directories. Output filenames are inside each directory’s out folder. I recalculated selected aggregates from saved tables and checked the corresponding implementations. I did not rerun the experiments.

| Key | Evidence and line references |
|---|---|
| H | research_decision_record.md 18–63, 81–104, 382–397. analysis/reconciliation/audits/cdmd_estimator_audit_v2_blind_2026-12/verify_output.txt 67, 80–86, 111–113, 145–185, 191–194, 204–243. |
| P | analysis/reconciliation/phase1_dictionary_screen/reports/final.md 3–22. analysis/reconciliation/audits/reconciliation_2026-12/verify_N_output.txt 1–40, maximum of final column over lines 4–40. Same directory reconciliation_dossier.md 47–53. |
| A–C | Under analysis/astra_campaign/ see A_shared_clock/reports/final.md 3–10, 109–110, B_solver_audit/reports/review_r02_v1/final.md 11–16 and C_neck_wall/reports/review01/final.md 3–9. analysis/neuropil_waveform_pilot/PILOT_DECISION_REPORT.md 11–17. |
| M | analysis/reconciliation/working_notes/estimator_brainstorm/round2/round2.md 49–66, 91–105, 130–147. Historical exploratory work only. |
| I1 | docs/MADI_findings_index.md 3–9, 1673–1686. Under analysis/priority1_audits/p1_3_gm_mc_and_microphysics/ see sampling.json 1–61, interpolation_acquired_shells.csv 1–451 and README.md 9–23, 40–52. Volumes and labels from the design file, distinct point count and b coverage from the executed CSV. |
| I2 | analysis/two_delta_hypotheses/s3_calibration.py 11–15, FINDINGS.md 121–180 and s10_heldout_delta.py 1–8. analysis/neuropil_waveform_pilot/PILOT_DECISION_REPORT.md 149–176. docs/MADI_findings_index.md 1627–1642, 1918–2002. |
| I3 | analysis/2026-12-14_refusal_block1/REPORT.md 3–10 and analysis/2026-12-14_refusal_block1_repeat/REPORT.md 3–10. analysis/reconciliation/working_notes/estimator_brainstorm/round2/round2.md 67–91, 195–202. |
| I5 | docs/MADI_findings_index.md 1508–1580, 1982–2002, 2107–2176. analysis/post_abstract_strategy/alternative_substrate_comparison/REPORT.md 6–18 and analysis/post_abstract_strategy/neuropil_phantom_validation/REPORT.md 14, 55, 74. analysis/connected_cell_validation/REPORT.md 63–78. |
| I4 | docs/MADI_findings_index.md 1604–1617, 2223–2262, 2289–2328. analysis/connected_cell_validation/REPORT.md 250–266, 284–299 and stage2/out/tables/lattice.csv 1–5. |
| D1 | D verify.json 15–50, 110–126. p3_orig_stdout.txt 47–80, 83–96. Reversal examples are selected by sign. |
| D2 | D nearest_orig.json from line 2, packing-eligible rows. analyze_orig.txt 1–28, 45–60. analyze.py 9–24. p3_orig_stdout.txt 2–29. p3.py 19–47. edir.py 205–217. |
| D3 | D LAB_NOTES.md 10–11. |
| C1 | C p1_main.csv 1, 67–95 every fourth row for L2 thermal. p3_main_summary.csv 3, 7, 11, 15, 19, 22–23. p3_summarize.py 9–14. LAB_NOTES.md 18–20. |
| C2 | C p3_vc0p7_summary.csv 3, p3_vc6_summary.csv 3, p3_dbl256_summary.csv 2, p3_grid2x_summary.csv 3. p1_cohort.py 35–64, 71–95. |
| C3 | C p2_stdout.txt 1–7, 12–13. p2_conditional.json 105–144. p1_cohort.py 106–130. |
| R1 | R p12_R25_s0.06.json 4–26, 30–118, 1018–1033, 1074–1087. p12_size_packing.py 30–73. |
| R2 | R p3_np8_nv60_s0.06_seed11.json and p3_np8_nv60_s0.06_seed12.json 12–87, 95–271, especially 195–202 and 235–242. p3_np8_nv60_s0.03_seed11.json 95–271. p3_regional.py 51–86. |
| R3 | R p5_refit.json 2–25, 34–57, 66–91. |
| R4 | R p12_pairs_R25_s0.06.csv 2–1951 and reference rows thereafter. a12_R25_s0.06.json 2–18, 331–367, 525–552. a12_summarize.py 11–53. p12_size_packing.py 77–96. |
| R5 | R p4_np8_nv40_s0.06_seed21.json 2–25, 270–330, 902–949. p4_nuisance.py 2–6, 22–26. LAB_NOTES.md 35. |
| R6 | Campaign experiment_prompts/E-RES.md 29. R rr.py 131–143, evalpairs.py 35–58, LAB_NOTES.md 19. C p1_cohort.py 90–96. |
| W1 | W p1_specimens.csv 1–10. p1_pairs.csv 2–13. wc.py 18–27, 78–85. LAB_NOTES.md 13–25, 73–75. |
| W2 | W p2_stdout.txt 5–11, 17–23, 34, 46, 82, 94. Crossings calculated from lines 6 and 18. p3_stdout.txt 1, 18–19, 29–30, 40–41. |
| W3 | W p4_stdout.txt 1–30, p4_crossing_sweep.py 22–42, p3_lattice_interp.py 1–35, p2_stdout.txt 27, 39. |
| BUD | analysis/2026-12-14_refusal_block1/verify_block1_output.txt 13–64, 67–121, 18 batches in 145.47 s and 102,699,959 bytes. C p1_main_stdout.txt 63–65. R p3_np8_nv60_s0.06_seed11.json 315 and p4_np8_nv40_s0.06_seed21.json 1218. analysis/connected_cell_validation/sol/SOL_RUNBOOK.md 32–45, approximately 5.98 × 10¹⁰ walker-steps per unit at 0.9–2.7 × 10⁸ steps/s. Budgets above are projections. |

