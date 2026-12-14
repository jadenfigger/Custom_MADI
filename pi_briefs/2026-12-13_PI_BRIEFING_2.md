# Can a short diffusion scan tell faster water exchange from a change in tissue?

*Principal investigator briefing · 13 December 2026 · Decision requested before new simulations*

## 1. Executive summary

Two repeatable fits of the same human scans often rank people oppositely. Neither establishes who has faster exchange.  
The internal screen is closed. Keep the simpler scan as the benchmark and leave human protocols unchanged.  
Even an analyst who knows every possible simulated case cannot meet our accuracy goal with the original measurements alone.  
**I recommend testing one predicted failure with fresh simulations before investing in a new fitting method.**  
Three decisions need your sign-off. What change must we detect? Must the method tolerate a shift in tissue composition? How much computing should we authorize?

## 2. How these tests actually work

### From a tissue neighborhood to a measurement

Diffusion magnetic resonance imaging (MRI) makes the echo sensitive to water motion. Water can encounter a cell wall, cross it or remain confined. Both the chance of crossing and the space available to move affect the echo. A weaker signal alone cannot tell us which changed.

The **metabolic activity diffusion imaging (MADI) dictionary** stores predictions from Monte Carlo simulations that follow random water paths through irregular three-dimensional cells and the gaps between them. We vary cell size, **packing fraction** (the share of space inside cells) and **outward exchange rate** $k_{io}$, the model's one-way rate of water leaving cells, measured per second (s⁻¹). This is a calibrated simulation label. It cannot by itself establish metabolic activity.

A **shell** collects images along different gradient directions at one diffusion weighting $b$ and one pulse separation $\Delta$. Higher $b$ makes signal more sensitive to displacement. Changing $\Delta$ changes how long water has to encounter boundaries. We average the directions and divide by the signal with no diffusion weighting, called the baseline. Each shell then contributes one number. The dictionary predicts these numbers at 19 and 49 milliseconds (ms).

### What the scan budget buys

A protocol specifies shells and the number of directional images (volumes) per shell. The equal-cost designs spend **192 diffusion-weighted volumes per sample**, about 13 minutes under the planning assumptions, including baseline and distortion checks but excluding setup and any separate tissue screening. More directions reduce random noise in each average. More shells let us see more of the signal decay.

| Protocol and purpose | $b$ at 19 ms (s/mm²) | $b$ at 49 ms (s/mm²) | Nominal volumes |
|---|---|---|---|
| Short-time human fit (A1) | 2400, 4750, 6000 | — | 3 × 64 = 192 |
| Long-time human fit (A2) | — | 2300, 4250, 6750 | 32 + 64 + 64 = 160 |
| Fixed mixed-time comparison (A3) | 2400, 6000 | 4250 | 3 × 64 = 192 |
| Practical three-shell triplet (P) | 2400, 6000 | 9850 | 3 × 64 = 192 |
| Triplet selected for signal separation (I) | 3450 | 4250, 6750 | 3 × 64 = 192 |
| Six-shell, 32-direction design (SIX) | 2400, 4750, 6000 | 2300, 4250, 6750 | 6 × 32 = 192 |
| Longer nine-shell reference (A8) | 1500, 2400, 3450, 4750, 6000 | 2300, 4250, 6750, 9850 | 512 |

A8 uses 32 directions at 1500 and 2300 and 64 elsewhere. Shared measurements can inflate agreement with A8. The primary simulations modeled fewer directions through higher thermal noise alone, leaving the effect of sampling oriented tissue untested.

### What counts as getting it right

Give a rule two noisy lists of normalized shell signals. These represent two people, regions or time points. Without tissue labels, the rule must say **higher in sample 2**, **lower in sample 2**, or **refuse to decide**. Refusing means insufficient evidence, leaving equality undecided.

- In a **step**, the rate goes from 60 to 70 s⁻¹ or the reverse. Packing can stay fixed, rise or fall by one neighboring dictionary setting. That gives six groups. Only the correct direction earns credit. A wrong sign, tie or refusal misses the step.
- In an **unchanged-rate case**, also called a null, both samples have the same rate, either 60, 65 or 70 s⁻¹. The same packing choices give nine groups. Either directional call is a false alarm. Refusing protects against this error. A failed fit counts against the rule in both tests. A later null changes which neighborhoods contribute to one image element (voxel).

The engineering goal is **at least 80% correct in the hardest step group and at most 5% false calls, both signs combined, in every null group**. All eligible pairs count. Within a group, each cell-size family gets equal weight, then each neighboring packing pair within that family. The 10 s⁻¹ step has no established clinical significance.

Thermal noise is random measurement scatter. **n16**, our primary setting, models averaging 16 independent repeats of identical tissue. **n64** gives the precision of 64 repeats, halving the remaining noise amplitude. Real cortical voxels differ and can share errors, so these labels are not voxel counts.

## 3. How the evidence changed the plan

### 3.1 A repeatable ranking can run backwards

**Retrospective human data.** In the Massachusetts General Hospital Connectome Diffusion Microstructure Dataset (CDMD), we fitted all eligible cortical gray matter voxels on a finer grid of candidate geometries, then took each person's median rate. Each fit starts with weights for the possible tissues, favors those matching the observed signals and averages their rates with the updated weights. This is the **posterior mean**.

Among seven people rescanned after repositioning, A1 and A2 each reversed just **1 of 21** pairwise rankings between visits. Yet on first visits the two fits placed **76 of 91** pairs of 14 people in opposite order. Could these simply be near ties? Repeat differences gave descriptive screening margins of 2.34 s⁻¹ for A1 and 2.86 s⁻¹ for A2. Only 27 pairs cleared both margins. **All 27 reversed.** Pairs share people, and the screen uses both answers. Near ties alone cannot explain the result.

Each fit may translate a stable personal feature differently. Timing, weighting and count all differ. The cause remains unknown.

**Noiseless simulation control.** If the fits disagree because they favor different geometries, why not force them to agree on geometry? We took eight neighborhoods of the same nominal cell size, varied packing and set every rate to 60 s⁻¹. For each pair we gave both fits the same distribution of plausible geometries, averaged across both protocols using the other six cases. Each fit could still adjust its rate within each geometry.

The fits agreed on **28 of 28** comparisons, always assigning the higher rate to the less packed case. Median absolute false gaps grew from 3.34 to **19.87 s⁻¹** for A1 and from 3.89 to **22.92 s⁻¹** for A2. Once the geometry weights were fixed, the rate absorbed the signal change caused by packing. Perfect agreement hid entirely false differences.

### 3.2 Would more shells protect the comparison?

**Preregistered Phase 1, internal simulations.** Could SIX expose a timing pattern unique to exchange despite noisier shells? We used separate cell-size families to set decision thresholds, select protocols and evaluate them. Some evaluation summaries existed before selection. Test signals and fitting candidates came from the same dictionary.

**Experiment A asked what the signals could distinguish.** For each true step, search for the most similar unchanged-rate pair across eligible cell sizes, allowing identical or neighboring packings. Divide each shell difference by its noise standard deviation, square and sum across both samples, then take the square root. Even an observer told the two exact possibilities and the direction to look for needs a distance of **2.4865** to meet the 80% and 5% targets for that pair under the assumed bell-shaped noise. Clearing it does not guarantee success against all rivals.

We counted the weighted share of steps clearing that distance. Separately, we matched steps to nearby nulls without using any case more often than its assigned weight allowed. When a substantial share is difficult to distinguish, the false-alarm budget limits how often a rule can call those steps. Even crediting the remaining steps as perfect gives an upper limit on group success, the **matching ceiling**.

**Experiment B asked what the fit actually delivered.** We added noise, fitted both samples and compared their posterior means. For each design we set a cutoff high enough to target at most 2.5% calls in each calibration null group. Only larger absolute gaps triggered calls. Actual false rates could differ.

| Evaluation at n16 | Hardest group's share clearing the distance test | Matching ceiling at 5% | Ordinary fit, lowest correct | Ordinary fit, highest false |
|---|---:|---:|---:|---:|
| I | 39.23% | 74.88% | 0.86% | 2.92% |
| P | 36.67% | 73.38% | 11.44% | 2.00% |
| SIX | 42.68% | 78.33% | 6.73% | 1.98% |

On selection data, I led 30 mixed triplets on separation. P led on correct calls among those meeting the false-alarm limit. On evaluation SIX gained **3.45 and 6.01 percentage points** in separation over I and P. It needed ten over both or a ceiling reaching 80% from below. Neither happened. P stayed within ten points of SIX on both signal measures. We retained P for comparison. Its low hit rate precludes endorsement for people.

**Could we skip fitting?** The simple contrast (C) compares the 49 ms signal at 4250 with what a straight line through the 19 ms signals at 4750 and 6000 predicts at 4250. We calibrated changes in C to call a direction. Comparing C with a fit on its own shells suggested a tie at zero in the hardest group. The blind audit restored the required comparison with the best fitted method. At equal cost C scored **0%**, P with a finer grid of candidate geometries scored **12.43%**, and ordinary P scored **11.44%** with fewer false alarms than C (2.00% versus 2.32%). Both gaps exceeded ten points. C can flag an unusual signal shape but failed as a ranking rule.

### 3.3 A lower weighting helped some designs

**Exploratory Amendment A1** (distinct from scan A1). At 19 ms, $b=1500$ left a larger absolute signal response to the rate step than 2400. It also responded more to packing. Adding that shell to A2 won both exploratory selection rankings. Three caveats limit that result.

1. **Timing of the idea.** The amendment followed exposure to pooled results. Some amended evaluation results were also visible before selection. It cannot decide a preregistered question.
2. **Cost.** A2 plus 1500 added 32 volumes, taking 160 to 192. Its ordinary fit rose from 14.7% to 19.7% worst-group correct at n16. That comparison credits both extra time and the new measurement.
3. **Dependence on the starting design.** Adding the same shell to a different 160-volume mixed scan slightly lowered that score, from 7.71% to 7.66%. A triplet that funded 1500 by halving its directions at 3450 stayed at 192 volumes and reached 21.26%.

The human analysis also estimated the **apparent diffusion coefficient (ADC)** from signal loss at 1500 to exclude fast-diffusing voxels. In a noiseless simulation at 65 s⁻¹ this filter kept every geometry in the smallest cell-volume third and none in the largest. A better score among survivors could come from changing which tissue was tested. Phase 1 used no such exclusions. A fair follow-up must price the measurement consistently, separate fitting from screening and report exclusions alongside all-case performance.

### 3.4 Why a better fitting rule alone cannot reach the goal

**What the audit corrected.** The best n16 matching ceilings were around 78–79%, while even a comparatively strong fit achieved only about 12%. It was tempting to call the roughly 65 percentage points between those figures recoverable. But the ceiling grants generous credit wherever the matching argument cannot prove a loss. No rule was shown to earn it.

Imagine two different steps that produce nearly the same noisy observations. An observer told which step to test against one particular null can spend the full 5% allowance looking in the right direction. A global rule might need to say “higher” for one step and “lower” for the other. It gets one answer and must respect every null budget. The original fitter also targeted 2.5% at calibration. Subtracting its score from a 5% bound mixes different error budgets and assumes that every unexcluded success is attainable.

**Calculation N, a later exploratory test.** Give an ideal observer the full evaluation menu and frequency of every pair. Reveal only the two noisy signal lists on each trial. For every possible observation, weigh the evidence for higher and lower against a penalty for calling unchanged cases. Take the best payoff from higher, lower or refusal. Average these payoffs and add back the maximum penalty allowed by the 5% budget. This bounds any rule’s weighted average because no choice can earn more on each observation. The weakest group cannot beat that average. Unlike pairwise matching, this calculation accounts for all competing explanations at once.

A rule that called the likelier direction only when it sufficiently outweighed the nulls supplied a lower bound on fresh noise draws. At n16 the optimum lay between **41.65% and 47.75% for P**, and between **46.54% and 52.63% for SIX**. So some improvement is possible in the stored experiment. Even at the quieter n64 setting, the simultaneous upper limit across **37 original protocol labels** (including duplicate designs and numerical controls) was **0.659 (65.9%)**. The simultaneous 95% confidence limits cover numerical sampling alone. No estimator working from those observations under those case weights and noise assumptions can reach 80% while respecting every null limit. This says nothing quantitative about people or extra measurements.

**Would even those better rules transfer?** We kept their cutoffs and moved the simulated signals toward neighboring packing settings, halfway at the ends of each cell-size row and progressively less toward its center. At n16 the worst false-call rates rose above the limit to **7.1% for P and 9.0% for SIX**. The rules were sensitive to the grid. These interpolated signals cannot predict the exact risk on fresh tissue.

**Can we trust tiny differences in the table?** Finite simulations leave random errors that repeat whenever we reuse the table. They can inflate squared distances, so we tried subtracting the expected inflation. The original correction subtracted an allowance for two simulation errors even when both explanations used the very same entry. Subtract a number from itself and its error cancels too.

The audit cancelled identical entries, treated distinct entries as independent for an approximate correction, searched again for the nearest rivals and rebuilt the matching ceilings. At n64 the largest ceiling estimate fell from **0.903 to 0.782** on pooled development cases (including evaluation), and **0.926 to 0.822** on evaluation alone. Only the pooled result crossed below 0.80. The shifts reflect all these changes together. Distinct entries shared random sequences. Without paired runs at the exact timings we cannot measure that dependence, so these are sensitivity checks. Calculation N used the unchanged table. A small physical gap needs fresh verification.

### 3.5 Would permeability fix the human disagreement?

**Exploratory retrospective check.** Membrane permeability $\kappa$ describes how readily water crosses per unit membrane area. A cell with more membrane around the same volume offers more ways out. The dictionary uses $k_{io}=\kappa\,\langle A/V\rangle$, where the last factor averages each cell's surface area divided by its volume. Two neighborhoods can have equal outward rates and different permeabilities. Changing which quantity we report changes what counts as a true tie.

We kept the fitted weights and divided each candidate's rate by its own area-to-volume factor **before** averaging candidates in each voxel. Dividing two averages would lose the association between geometry and rate. We then took the cortical median. This comparison used the original dictionary and 2,400 sampled voxels per person per visit, shared across protocols but resampled between visits. Its starting count differs from the full-cortex, finer-grid analysis above.

| Same sampled voxels, two quantities | Outward rate | Permeability |
|---|---:|---:|
| First-visit pairs ranked oppositely by A1 and A2 | 73 of 91 | 54 of 91 |
| A1 first-visit spread across people, standard deviation divided by mean | 3.91% | 1.89% |
| A1 pairs reversing between visits | 2 of 21 | 8 of 21 |
| A2 pairs reversing between visits | 3 of 21 | 2 of 21 |

A1 lost about half its relative spread. Small visit or voxel-sampling differences can then move people past one another more easily. A2 remained comparatively stable. Fewer disagreements could reflect weaker discrimination in A1. These data cannot tell whether the lost differences were biological or artifacts.

### 3.6 A visible change with two explanations

**Exploratory mixture constructed from archived simulations.** Imagine a voxel containing two neighborhoods. Dictionary node 177 supplies 85% of its baseline signal and node 236 supplies 15%. Both start at 60 s⁻¹. Now compare two possible second scans.

- **Faster exchange.** Keep 177 and 236 and raise both rates to 70 s⁻¹.
- **Different composition.** Keep both rates at 60 s⁻¹. Keep 177 and replace the tightly packed 236 contribution with the more loosely packed 227 contribution.

At 19 ms and $b=1500$, the normalized signal starts at **0.1430**. Faster exchange brings it to **0.1301**. The swap brings it to **0.1308**. In this model either faster escape from cells or less water in tightly confined spaces reduces the surviving signal. Detecting the drop is much easier than explaining it.

Across P's own shells, the two explanations are only **0.650** noise-scaled distance units apart at n16. Even A8 gives **1.015**, below the required **2.4865**. For node 177 alone, the same step versus no change gives P **5.148**. Calculation N bounded group averages. This example challenges a guarantee for one pair. **Option 3** predicts that P must decline this comparison to avoid promising accuracy it cannot deliver. Fresh simulations can test that prediction.

## 4. What is settled and what remains open

**Settled within the tests performed**

- Repeatability and agreement cannot validate a rate ranking. The constant-rate control disproved that criterion.
- SIX missed its preregistered advantage. P remains the baseline and C remains a signal check.
- No estimator meets both targets on the original simulated observations.

**Still open**

- **Human mechanism and target.** Repeat the permeability analysis on all eligible voxels, test both quantities against their own unchanged controls and predict the effect of changing the fit on new data. Human accuracy requires independent evidence of the underlying quantity.
- **Better measurements.** Test 1500 against fixed-cost alternatives with inclusion decided in advance. In a separate simulation, $b=500$ looked promising only under tight limits on changes within a specimen. Verify geometry stability, signal weighting and scanner drift independently, then retest at those limits.
- **Physical ambiguity.** Regenerate the fixed pair and check whether finer time steps leave the prediction intact. Establishing relevance to a particular tissue also requires independent measurements of composition.

## 5. Three decisions for the principal investigator

All three choices await approval.

### 1 · Target and cost of errors

**Which change must we detect, and which mistakes can we tolerate?** You decide which scientific claim is useful and what a false alarm costs relative to a missed change.

| Choice | Claim and consequence |
|---|---|
| **Uniform outward-rate step, recommended** | Test 60 → 70 s⁻¹ in every component and the reverse at n16 without ADC exclusions. Require ≥80% correct per specified step and ≤5% false calls across both signs per specified null. This tests direction only. Refusals miss real changes. |
| Median rate in a fixed regional population | Test whether people can be ranked. Define eligible voxels in advance and simulate regional variation and repeat errors. The single mixed-voxel test cannot answer this. |
| Permeability | Specify how to weight components and construct cases with genuinely equal permeability. The present packing controls would misclassify some real changes as false alarms. |

This default gives us a known change without assuming the true ordering of people. **Override** if the paper must rank people, quantify change or address membrane transport per unit area. **If undecided**, neither the success criterion nor the simulated comparisons can be frozen.

### 2 · Which composition changes count?

**Must a valid comparison withstand this 15% redistribution of baseline signal?** Only the intended use can define the allowable tissue variation.

| Node | Nominal cell volume (picoliters) | Intracellular packing | Mean $A/V$ (µm⁻¹) | Start and true step | Composition-only second scan |
|---|---:|---:|---:|---:|---:|
| 177 | 2.869 | 76.95% | 0.456 | 85% | 85% |
| 236 | 1.117 | 89.72% | 0.614 | 15% | 0% |
| 227 | 0.816 | 58.67% | 0.718 | 0% | 15% |

Think of sampling a slightly different patch at a boundary. The minor contributor now has smaller cells and more space between them. Packing averaged with these signal weights falls from **78.87% to 74.21%**. The swap concerns signal share. It specifies neither a fraction of cells lost nor a physical volume replaced. We assume the two contributions add, keep their baseline weights across settings and exchange no water with each other during encoding. Water can cross membranes within each neighborhood.

**What the papers support.** Springer and colleagues simulated irregular cells separated by gaps. Palombo and colleagues found that the estimated signal contribution from cell bodies varied across human cortical areas. Their comparison with tissue staining used different people. Dong and colleagues explicitly weighted component signals by how much remained after magnetic relaxation. This helps explain why equal tissue volumes need not contribute equal signal. None establishes these exact neighborhoods, their prevalence, stable weights or isolation at both timings. Assigning these nodes to particular cell types would be speculative.

**I recommend admitting the swap as a stress test.** A verified failure limits claims about unresolved mixtures that permit this swap. The risk is spending effort on a rare case. **Exclude it** only for a narrower use, such as a paired specimen with independently measured limits on composition and signal contributions. Then build the hardest allowed rival under those limits. Exclusion by convenience would make success misleading. **If undecided**, the example remains mathematical and the verification stays paused.

### 3 · Compute scope

**How much new simulation should we authorize before we know the cost?** You decide whether earlier results justify committing resources before we measure runtime.

**I recommend Block 1 only.** This benchmark measures runtime, memory use and sensitivity to time-step size. It cannot establish uncertainty across independent runs. Deferring all compute leaves a paper restricted to archived signals. Funding the proposed four blocks, with at most eight after refinement, could support a formal decision but commits resources before runtime is known.

**Defer** if the tissue assumptions need evidence first. **Expand** only with a credible cost estimate and explicit budget. **If undecided**, no jobs start.

**Copy to approve the defaults**

- [ ] Test a uniform 60 ↔ 70 s⁻¹ outward-rate step at n16, without ADC exclusions. Require ≥80% correct and ≤5% false calls across both directions per null. Count refusals as misses on steps.
- [ ] Admit the 85/15 swap as a model stress test without assuming it is common in people.
- [ ] Authorize Block 1 only, capped at 18 batches. Return costs and checks before any expansion.

## 6. What happens next if you approve

Recent analyses added noise to stored signals. **Block 1 generates new water paths.** Freeze the cases, random seeds, error tolerances and decision rules first. Simulate three geometries at three rates (60, 65 and 70 s⁻¹) at two time steps. Halving the time between simulated water moves tests whether the original step was too coarse. Each of the **18 batches** returns the nine shell signals directly at the intended settings. Reuse them to evaluate P, SIX, A2 plus 1500 and A8.

Check that an unweighted signal normalizes to one, sealed cells prevent crossings, equilibrium flows balance and identical contributions cancel. Compare paired results across time steps, test the pure 177 control, reverse sample order and include both unchanged and swapped mixtures. Report runtime, memory and the cost of independent repeats. **Stop for review.**

A later, separately approved study would use independent layouts and water paths to form simultaneous 95% uncertainty limits, including error from finite time steps. Use the full-precision threshold, rounded here to 2.4865.

| Later result for the distance between explanations | Decision |
|---|---|
| Controls pass and P's upper limit is below the threshold | **Refuse this comparison with P.** Even knowing both explanations would be insufficient. If another scan separates them, find the closest competing mixture for that scan and verify it on fresh simulations. |
| Controls pass and P's lower limit is above the threshold | **Retire this specific obstruction.** A usable rule must still pass fresh true-change and false-alarm tests. |
| The limits touch or straddle the threshold, controls fail or numerical accuracy remains uncertain | **Stop unresolved at the approved cap.** No automatic extension. |

Block 1 approval does not authorize a four-to-eight-block sweep, a human protocol recommendation or fitting held-out human data, including the OpenNeuro dataset ds008771.

## 7. Sources and receipts

Links are relative to this briefing. Line numbers include table headers. For grouped results, take the minimum correct or maximum false rate across the specified evaluation groups. For the geometry table, divide the outward label by each candidate’s calibrated permeability. Signal-weighted packing uses the unrounded shares and packing fractions.

| Section and claim | Evidence and line numbers |
|---|---|
| 1, 4–6 · Status and scope | [Decision record](../research_decision_record.md) 296–327 · [Proposed verification and pending choices](../analysis/reconciliation/audits/reconciliation_2026-12/reconciliation_dossier.md) 301–327 |
| 2 · Model and rate convention | [Springer I](../docs/papers/extracted/springer_2023_madi_part1.txt) 70–78, 153–156, 694–706 · [Calibration and simulation settings](../analysis/reconciliation/phase1_dictionary_screen/results/data_contract.json) 1528–1538 |
| 2 · Protocols and planning time | [Acquisitions](../analysis/reconciliation/phase1_dictionary_screen/src/common.py) 85–97, 350–372 · [Human counts and A8](../research_decision_record.md) 30–44 · [Time calculation](../analysis/reconciliation/phase1_dictionary_screen/src/s07_report.py) 350–366 · [Audited costs](../analysis/reconciliation/audits/phase1_blind_2026-12/independent_branches.json) 126325–126335 |
| 2, 3.2 · Case groups, weighting, noise and criteria | [Case counts](../analysis/reconciliation/phase1_dictionary_screen/results/panel_summary.json) 2–40 · [Preregistration](../analysis/reconciliation/phase1_dictionary_screen/prereg.md) 3–65 · [Distance threshold](../analysis/reconciliation/audits/phase1_blind_2026-12/independent_branches.json) 664–670 |
| 3.1 · Pair signs and repeat margins | [First visits](../analysis/cdmd_cohort/pi_update/sd_region_medians_allrois_rhoV2x.csv) 2–467 · [Repeat visits](../analysis/cdmd_cohort/abstract/table1_retest_medians_rhoV2x.csv) 2–467 · [Cortical median and margin calculation](../research_decision_record.md) 20, 46–77 |
| 3.1 · Fixed-rate geometry control | [Ordinary and shared weights](../analysis/reconciliation/phase1_dictionary_screen/results/controls_reproduction.json) 60–121 · [Out-of-pair construction](../research_decision_record.md) 81–93 |
| 3.2 · Information and selection | [Selections](../analysis/reconciliation/phase1_dictionary_screen/results/noisy/selection.json) 2–18 · [SIX, P and I](../analysis/reconciliation/phase1_dictionary_screen/results/expA/strata_scan.csv) 4514–4519, 4904–4909, 5204–5209 · [Group bounds](../analysis/reconciliation/phase1_dictionary_screen/results/expA/ceilings_thermal.csv) 2–39961 · [Selection and visibility audit](../analysis/reconciliation/audits/phase1_blind_2026-12/phase1_blind_audit.md) 59–97, 136–140 |
| 3.2 · Rules and contrast correction | [Same-shell fit, C, SIX, P, refined P and I](../analysis/reconciliation/phase1_dictionary_screen/results/noisy/noisy_strata.csv) 4622–4636, 4847–4861, 10922–10936, 13847–13861, 14297–14311, 17447–17461 · [Contrast weights](../analysis/reconciliation/phase1_dictionary_screen/src/s04_expB.py) 24 · [Cutoff](../analysis/reconciliation/phase1_dictionary_screen/src/s05_noisy.py) 92–110 · [Benchmark correction](../analysis/reconciliation/audits/reconciliation_2026-12/reconciliation_dossier.md) 179–181 |
| 3.3 · Amendment and filtering | [Exposure log](../analysis/reconciliation/phase1_dictionary_screen/prereg.md) 79–81 · [Signal changes](../analysis/reconciliation/phase1_dictionary_screen/results/amendment/local_sensitivity.csv) 2–4 · [Rankings](../analysis/reconciliation/phase1_dictionary_screen/results/amendment/selection_amendment.json) 2–6, 109–114 · [Parents](../analysis/reconciliation/phase1_dictionary_screen/results/noisy/noisy_strata.csv) 1472–1486, 3722–3736 · [Challengers](../analysis/reconciliation/phase1_dictionary_screen/results/amendment/noisy/noisy_strata.csv) 572–586, 1922–1936, 4622–4636 · [Retention](../analysis/reconciliation/phase1_dictionary_screen/results/amendment/adc/adc_summary.json) 2–24 |
| 3.4 · Calculation N and shifted signals | [Limits and shifted counts](../analysis/reconciliation/audits/reconciliation_2026-12/verify_N_output.txt) 1–40 · [Shift and denominators](../analysis/reconciliation/audits/reconciliation_2026-12/verify_N.py) 11–32, 63–92 · [Scope and proof](../analysis/reconciliation/audits/reconciliation_2026-12/reconciliation_dossier.md) 35–64 |
| 3.4 · Simulator error | [Recomputed maxima](../analysis/reconciliation/audits/phase1_blind_2026-12/independent_branches.json) 123570–123641 · [Cancellation and limitations](../analysis/reconciliation/audits/phase1_blind_2026-12/phase1_blind_audit.md) 101–107 · [Missing timing pairs](../analysis/reconciliation/phase1_dictionary_screen/src/s00_data_contract.py) 142–159 |
| 3.5 · Permeability and relative spread | [First visits](../analysis/cdmd_cohort/kappa_comparison/sampled_cortex.csv) 2–29 · [Rescans](../analysis/cdmd_cohort/kappa_comparison/sampled_repeats.csv) 2–15 · [Sampling](../analysis/cdmd_cohort/kappa_comparison/ranking.py) 2–13 · [Repeat sampling](../analysis/cdmd_cohort/kappa_comparison/repeat.py) 2–9 · [Independent recalculation](../analysis/reconciliation/audits/reconciliation_2026-12/reconciliation_dossier.md) 242–248 |
| 3.6, 5 · Signal shares and distances | [Node weights and packings](../analysis/reconciliation/working_notes/estimator_brainstorm/round2/compact_pairmiddle0.15.csv) 2–4 · [Sparse mixture signals and packing change](../analysis/reconciliation/working_notes/estimator_brainstorm/round2/audit.csv) 6 · [Protocol distances and controls](../analysis/reconciliation/audits/reconciliation_2026-12/reconciliation_dossier.md) 309–313 |
| 3.5, 5 · Area per volume | [Original dictionary, zero-based entries 9064, 12073, 11614 at 60 s⁻¹](../data/libraries/madi_cdmd_d8_D19-49.npz) · [Geometry order](../analysis/reconciliation/phase1_dictionary_screen/src/common.py) 176–208 · [Divide rate by candidate permeability](../analysis/cdmd_cohort/kappa_comparison/estimate.py) 10–21 · [Exploratory interpretation](../analysis/reconciliation/working_notes/kappa_and_kio.md) 11–39 |
| 4, 5 · Controlled low weighting | [Restricted simulation](../analysis/reconciliation/working_notes/estimator_brainstorm/round2/facets.csv) 219, 362–541 · [Assumptions](../analysis/reconciliation/working_notes/estimator_brainstorm/round2/round2.md) 95–111 · [Audit and reopening conditions](../analysis/reconciliation/audits/reconciliation_2026-12/reconciliation_dossier.md) 227, 275 |
| 5 · Primary tissue evidence | [Palombo, human maps and histology](../docs/papers/extracted/palombo_2020_sandi.txt) 114–118 · [Dong, relaxation-weighted fractions](../docs/papers/extracted/dong_2025_sandix_high_gradient.txt) 257–270 · [Springer, simulated geometries](../docs/papers/extracted/springer_2023_madi_part1.txt) 694–706 |
| 5, 6 · Block size, later limits and independent data | [Three geometries × three rates × two steps per block](../analysis/reconciliation/audits/reconciliation_2026-12/reconciliation_dossier.md) 301–325 · [Independent cohort reserved for transfer](../research_decision_record.md) 261 · [Proposed status](../research_decision_record.md) 296–300 |
