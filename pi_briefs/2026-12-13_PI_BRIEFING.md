# MADI PI briefing | 13 December 2026

**I recommend A / A / Block 1 only.** Build a methods paper around outward exchange. Test whether changing just 15% of the baseline signal can fool the three-shell scan. Time one simulation block before committing more compute. All three decisions are pending.

## 1. The last two weeks in plain English | 3-minute timeline

**The December 11 lab meeting exposed a paradox.** A second diffusion time narrowed the range of fitted cell sizes and exchange rates. Yet a repeatable short-time fit ranked people in almost the reverse order of the longer protocol. In a separate comparison of two three-shell fits on the full cortical masks, **76 of 91 pairs** changed order. We have no independent measurement telling us which order is right.

**Campaigns A, B and C shaped the controls.** In A, comparing several signal curves together exposed departures from a single recovery time in sealed tubes. Uncorrected relaxation could mimic that result. In B, a more accurate signal calculation did not guarantee better estimates from noisy measurements. In C, combining two measurements barely improved on repeating the stronger one. False membrane calls in sealed geometries remained unresolved. We needed a strong simple comparator, a known change and a convincing way to fool the scan.

**Phase 1 asked whether more shells buy that protection.** Spend 192 diffusion-weighted volumes on six shells with 32 directions each, or three shells with 64 each. Both designs sample two diffusion times. Could we tell faster water exit from a change in how tightly the virtual cells are packed? Six shells sample more points on the signal curve, but each point is noisier.

Against two strong triplets selected on development cases, SIX improved the fraction of changes separated from nearby packing alternatives by **3.5 and 6.0 percentage points** in the hardest evaluation group. Both fell short of the 10-point margin. This score measures how far apart the signals are, before anyone tries to classify them.

**At first, the estimator looked like the bottleneck and b1500 looked helpful.** The fitter missed many changes, even reversing some without measurement noise. Adding b1500 at 19 ms put the amended A2 scan atop both development rankings, but it grew from 160 to 192 volumes. Another scan gained essentially nothing. We had already seen results when we added this comparison.

**The blind audit caught a gap in the reasoning.** The original ceiling asked how well one could distinguish particular pairs of explanations. A working rule has to handle all the pairs without being told which pair it faces. The fitter also used a stricter calibration target than the ceiling allowed. Subtracting its score from the ceiling could never tell us how much a better fitter would recover. The simple signal contrast also failed against the best equal-cost fits. Keep it as a diagnostic.

**Stage 2 asked how well even an oracle could do.** Calculation N let the designer know the exact menu and frequencies of evaluation cases. The observer still sees only two noisy sets of normalized shell averages. Where faster exit and packing alone produce overlapping signals, calling more increases also raises false alarms. N bounded the best possible tradeoff across those overlapping cases.

Across all 37 original design labels, the highest upper limit on correct direction in the hardest group was **0.659, or 65.9%, even at n64**. With false calls in either direction together capped at 5% in each unchanged-rate group, **no estimator using those observations can reach 80% in every change group**. Here n64 means the thermal precision of 64 independent repeats of identical tissue. The primary n16 setting is noisier, so the exclusion holds there too.

This post hoc bound assumes the archived signals, case frequencies and Gaussian noise. Its simultaneous 95% confidence covers numerical sampling alone. It sets no ceiling on human performance or on scans supplying extra information.

**Even safety depended on the grid.** At n16, the team shifted signals toward neighboring packing entries by up to half a grid interval and kept the decision cutoffs fixed. The rules built with full knowledge of the original distribution exceeded the 5% limit. Worst-group false calls reached **7.1% for the practical triplet P and 9.0% for SIX**. Those rules could exploit where the grid points sit. This test used interpolated signals. Fresh simulations must establish what happens between those points.

## 2. What is settled vs. what is actually proposed next

**Close the internal screen.** Keep **P** at 19 ms with b2400 and b6000, plus 49 ms with b9850 (b in s/mm²). Stop pursuing SIX confirmation or a fitter-only route to the full goal. A better rule may still help on narrower questions. Revisit b1500 only in a fresh, equal-cost comparison that also holds voxel eligibility fixed. No human protocol change follows.

**Proposed Option 3.** Start where faster exit and looser packing produced nearly identical signals. A tiny difference could reflect random walker sampling, interpolation or the simulator time step. Regenerate the signals directly, pair the simulations to cancel shared errors, and check that the scan can see a simple rate change.

If even an observer told the two possible explanations cannot meet the target, refuse that comparison. If a longer scan separates them, let the packing alternative change to fit the new measurements and test again on fresh data. If all scans fail, the next useful measurement may be an independent estimate of composition or finer spatial sampling that keeps the environments separate. Neither remedy has been validated here.

## 3. Decision guide — Blocker 1 | What scientific target and paper are we building?

### Choice A · Uniform outward exchange rate with refusal — recommended

Ask whether water leaves the modeled cells faster. Every environment takes the same outward-rate step, **k_io from 60 to 70 s⁻¹**. A competing explanation keeps that rate fixed while composition changes. This is a calibrated one-way ensemble rate. It does not identify the membrane mechanism or the time for two water pools to equilibrate.

For a **methods paper**, require at least **80% correct direction** on each required change and **at most 5% false calls** counting both directions together on each unchanged-rate case. A refusal counts as a miss when the rate changes. Test both directions at n16. Report wrong calls, refusals and the fraction answered without ADC exclusions. The method should predict a failure or a successful rescue that a simpler rule misses.

### Choice B · Membrane permeability κ

Ask how readily water crosses a unit area of membrane. At the same permeability, water has more opportunities to leave a cell with more membrane per unit volume. In the MADI calibration, outward rate equals permeability times the ensemble mean surface-to-volume ratio (A/V). Springer and colleagues derive this for their random walks. Jelescu and colleagues likewise need an assumed neurite diameter to translate a NEXI exchange time into permeability.

That distinction matters in our sampled cortex. We converted each candidate geometry and rate to κ before averaging, using the same fits. In the short-time arm, **between-person spread relative to the mean fell from 3.9% to 1.9%**. Outward-rate rankings tracked fitted A/V closely. Permeability rankings tracked it weakly. Removing that geometry factor could strip away a reproducible source of variation. The data cannot tell whether it was anatomy or a fitting preference.

Across the two arms, disagreements fell from 73 to 54 of 91 pairs in this sampled analysis. Short-time repeat rankings also weakened. Closer agreement could simply mean people became harder to distinguish. These sampled results are separate from the full-mask comparison above.

A **membrane biophysics paper** would need an independently justified geometry model, a specified permeability change and fresh controls. Holding k_io fixed while A/V changes forces κ to change. Decide whether equality applies to every component or to a weighted average, then rebuild the comparisons and recalculate the limits.

### Choice C · Population or regional cortical median

Ask which person or region has the higher median across a defined set of cortical voxels. For a **cohort paper**, fix the population, masks and smallest meaningful gap. Fit voxels first, then take regional medians. Check full-mask repeats, visit shifts, between-person spread and sensitivity to partial volume. Validate rankings against an independent reference. The longer scan is another fit. Mezzano and colleagues could check exchange-time accuracy against simulated truth, while human maps alone cannot supply that check.

**Override A only if the primary scientific commitment is already to a different endpoint.** Choose B for membrane transport or C for ranking people. In either case, redesign the test before spending the proposed compute.

## 4. Decision guide — Blocker 2 | Is the 85/15 mixture admissible?

Picture a voxel containing two patches. Both are made of randomly shaped, contracted Voronoi cells, like irregular tiles in three dimensions with gaps for extracellular water. Each node is a whole simulated neighborhood. None identifies a neuron, glial cell or tumor cell. The table gives nominal mean cell volume, realized intracellular packing and calibrated mean A/V.

| Node | Volume (pL) | Packing | A/V (µm⁻¹) | Share of baseline signal |
|---|---:|---:|---:|---|
| 177 | 2.869006 | 76.9534% | 0.456297 | 85% throughout |
| 236 | 1.117145 | 89.7249% | 0.614147 | 15% initially |
| 227 | 0.815772 | 58.6739% | 0.718035 | Replaces 236 in the rival |

**Two stories start at 177/236.** In the first, both patches stay put and the rate rises. In the second, the rate stays at 60 and the smaller patch now samples smaller, more loosely packed cells with wider gaps. The voxel becomes 177/227. Think of sampling across a tissue boundary. No individual cell has to transform into another cell.

The 15% measures **b0 signal share**. Cell counts and anatomical volume fractions remain unknown. We assume fixed visibility and no exchange between patches during encoding. Signal-weighted packing falls from **78.9% to 74.2%**. At 19 ms and b1500 the initial signal is 14.30% of baseline. Faster exit brings it to **13.01%** and the swap to **13.08%**. The drop is easy to see. Its cause is hard to tell.

**How realistic is that scale?**

- **Cortex and regional comparisons.** Palombo and colleagues found regional gradients in apparent soma signal fraction across human cortex. A boundary voxel could sample different proportions across regions or visits. Dong and colleagues found no systematic association between gray-matter fraction and ambiguous fits at gray–white boundaries in their analysis. Mixing is plausible, but it need not cause this failure.
- **Glioma and edema.** In untreated rats, Schlegel and colleagues reported fitted intracellular fractions of 83.5% around the tumor and 88.8% on the opposite side. That regional difference is similar in size to our weighted shift. Histology also showed denser tumor than surrounding tissue. Those regional fits cannot establish the much larger local packing contrast between 236 and 227.
- **Longitudinal change.** In isolated mouse spinal cord, Williamson and colleagues observed a change in restricted water fraction alongside a change in exchange after a perturbation. That makes a constant-rate explanation a demanding control. **None of these papers verifies this exact 15% swap at fixed rate and visibility, or its frequency in healthy repeat scans.**

**Choice A · Admit it and run the dossier §6 test — recommended.** For a claim covering unresolved mixtures, one reproducible counterexample can show exactly where a guarantee fails. The price is that an uncommon case may dictate a conservative refusal. Limit the claim to the stated model and comparisons.

**Choice B · Exclude it.** Skip this test if the intended experiment follows the same tightly controlled preparation. First measure how far packing, position, baseline visibility and signal drift can move. Freeze those limits and challenge them at their extremes. A low-weighting b500 measurement looked promising under narrow assumptions. Its usefulness depends on independently defending those limits.

## 5. Decision guide — Blocker 3 | Compute scope and exit ramp

**Approve Block 1 only, conditional on both A choices.** Three geometries at 60, 65 and 70 s⁻¹, each at the original and half time step, give **18 Monte Carlo batches**. Each returns nine signal measurements reusable for P, SIX, A2+1500 and a longer 512-volume comparison. Time the entire block to estimate the cost of the remaining work. Compare the paired results for an early warning of time-step bias. One block cannot measure variability across independent runs.

Stop for review before funding the balance. Four blocks total 72 batches for the first formal assessment. One planned refinement could bring the total to eight blocks, **144 batches maximum**.

Check unchanged, reversed and pure 177 cases. Allow for both simulation noise and time-step error. If the pure change is visible and even the optimistic separation for the mixture falls short of what 80% power at 5% false calls requires, refuse it for that scan. If even the pessimistic separation clears the threshold, retire this particular objection and test actual decision rules. If controls fail or uncertainty still spans the threshold at the cap, record **unresolved** and stop.

## 6. Your 3-item sign-off checklist

```text
Blocker 1 (Target & Loss): [ ] Choice A (Default) / [ ] Choice B / [ ] Choice C
Blocker 2 (85/15 Admissibility): [ ] Choice A (Run §6 test) / [ ] Choice B (Exclude)
Blocker 3 (Compute Cap): [ ] Approve Block 1 benchmark first (max 72/144 batches) / [ ] Hold compute
```

## Where the Detailed Receipts Live

| Question | Sources and line references |
|---|---|
| What prompted the screen? | [Lab meeting](../analysis/lab_meeting_2026-12-11/PLAN.md#L8) 8–28, [ranks](../analysis/lab_meeting_2026-12-11/numbers.json#L382) 382–385, [full cortex](../analysis/cdmd_cohort/pi_update/sd_region_medians_allrois_rhoV2x.csv#L2) 2–467, [A](../analysis/astra_campaign/A_shared_clock/reports/verdict.json#L3) 3–8, [relaxation](../analysis/astra_campaign/A_shared_clock/reports/final.md#L109) 109–114, [B](../analysis/astra_campaign/B_solver_audit/reports/review_r02_v1/decision.json#L19) 19–28, 68, [C](../analysis/astra_campaign/C_neck_wall/reports/review01/summary.csv#L2) 2 |
| Why P? | [Frozen question](../analysis/reconciliation/phase1_dictionary_screen/prereg.md#L10) 10–30, 57–58, [separation](../analysis/reconciliation/phase1_dictionary_screen/results/report/information_summary.csv#L4165) 4165, 5560, 7110, [blind audit](../analysis/reconciliation/audits/phase1_blind_2026-12/phase1_blind_audit.md#L85) 85–107 |
| Contrast and b1500 | [Original calls](../analysis/reconciliation/phase1_dictionary_screen/results/noisy/noisy_strata.csv#L3722) 3722, 4848, 13847, 14297, [amended calls](../analysis/reconciliation/phase1_dictionary_screen/results/amendment/noisy/noisy_strata.csv#L572) 572, 1922, 4622, [allocations](../analysis/reconciliation/phase1_dictionary_screen/src/common.py#L93) 93–96, 350–372 |
| What does N exclude? | [Verified output](../analysis/reconciliation/audits/reconciliation_2026-12/verify_N_output.txt#L1) 1–3 and 4–40, [calculation](../analysis/reconciliation/audits/reconciliation_2026-12/verify_N.py#L12) 12–30, 67–92, [scope](../analysis/reconciliation/audits/reconciliation_2026-12/reconciliation_dossier.md#L41) 41–64 |
| Rate, permeability and people | [First visits](../analysis/cdmd_cohort/kappa_comparison/sampled_cortex.csv#L2) 2–29, [repeats](../analysis/cdmd_cohort/kappa_comparison/sampled_repeats.csv#L2) 2–15, [Springer I](../docs/papers/extracted/springer_2023_madi_part1.txt#L694) 694–715, 737–765, [Jelescu](../docs/papers/extracted/jelescu_2022_nexi.txt#L1052) 1052–1069, [Mezzano](../docs/papers/extracted/mezzano_2026_cdmd_gm_benchmark.txt#L613) 613–624 |
| What are the nodes? | [Panel](../analysis/reconciliation/phase1_dictionary_screen/results/panel_primary.csv#L1837) 1837, 1987, 2657, [bank and calibration](../analysis/reconciliation/phase1_dictionary_screen/results/data_contract.json#L3) 3–4, 1528–1540, [A/V conversion](../analysis/cdmd_cohort/kappa_comparison/estimate.py#L10) 10–21, [weights](../analysis/reconciliation/working_notes/estimator_brainstorm/round2/compact_pairmiddle0.15.csv#L2) 2–4, [signals](../analysis/reconciliation/working_notes/estimator_brainstorm/round2/audit.csv#L6) 6 |
| How plausible is the swap? | [Palombo](../docs/papers/extracted/palombo_2020_sandi.txt#L116) 116–121, [Dong](../docs/papers/extracted/dong_2025_sandix_high_gradient.txt#L1373) 1373–1388, [Schlegel](../docs/papers/extracted/schlegel_2026_madi_rat_glioma.txt#L449) 449–464, 496–509, 559–600, [Williamson](../docs/papers/extracted/williamson_2023_active_water_exchange.txt#L338) 338–350 |
| What would approval cover? | [Proposed decision](../research_decision_record.md#L296) 296–327, [dossier §6](../analysis/reconciliation/audits/reconciliation_2026-12/reconciliation_dossier.md#L301) 301–325, [controlled b500 alternative](../analysis/reconciliation/working_notes/estimator_brainstorm/round2/round2.md#L95) 95–111 |
