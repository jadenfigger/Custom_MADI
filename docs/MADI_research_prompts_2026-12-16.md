# MADI research handoff and exploratory launches • 16 December 2026

**Long-term question.** Which property of exchange can an MRI experiment distinguish from changes in tissue composition, over which time windows, and what independent observation would show that the interpretation is wrong?

Treat this as a PhD research program. The short experiments below decide where to invest in model development, independent physical measurements and eventual human validation. This file collects prompts. It records no ruling and launches nothing.

## How to use this file

Send block 0 to the agent handling the CDMD decision record. Review its diff separately. For each experiment, paste just its own block into a fresh session in Custom_MADI. Use one checkout sequentially. Start each new topic from the same intended project base containing Track 0, avoiding accidental branch stacking. Review the preceding memo before choosing another launch. The prompts stand alone. Proposed caps are ceilings, not estimates. An agent reading this file for context has no launch authorization.

## 0. Resolve the outstanding CDMD milestone

```text
accept RDR update for CDMD estimator audit v2, with the wording refinement below.

Use docs/agent_workflows/pi_signoff_and_sync.md Mode B. The exact source is analysis/reconciliation/audits/cdmd_estimator_audit_v2_reconciliation_2026-12/ with proposed_rdr_patch.diff, reconciliation_dossier.md and verify_reconciliation_output.txt. Check the preconditions, including pi_briefs/2026-12-15_PI_BRIEFING_3.md. Leave the committed dossier and source patch unchanged.

My decision on the dossier's §4.1 blocker is to accept the scoped retraction and Hold. In the proposed final append, replace the first bullet's opening two sentences with:

"Retain the observed cortical A1/A2 ranking inversion and the local geometry-mediated response to a high-b signal perturbation. Retract the claim that the preregistered cross-arm packing-band nuisance attribution robustly explains the between-person inversion."

Keep the numerical evidence and the statement that geometry redistribution remains plausible. Add this scope clarification:

"The audit does not establish which human ordering is biologically correct, whether one rate applies across windows, or whether missing tissue physics causes the inversion. Failure of the tested processing changes does not establish estimator adequacy."

Preserve the other decisions, V4 status and all prior limits. Include the dated ruling resolving the blocker. This entry authorizes no follow-up, including the optional support diagnostic. Keep the existing Track 0 workflow intact. A separate sandbox trigger can authorize ordinary synthetic exploration within its fences. It cannot reopen closed studies, run the held-out predictions, test the frozen refusal rules, or supply evidence for this entry. No change to subject-data permissions. No new research direction is adopted here.

Show the full exact append-only unified diff and summary, then wait for my explicit apply. Only after apply, sync and commit as specified in Mode B. Preserve unrelated working-tree changes, including the untracked briefing. No push or merge.
```

## What the project already covered

The [findings index](MADI_findings_index.md) is a discovery aid. The distinctions below also draw on later studies and exploratory notes. No exact prior execution of the three paired comparisons below was located in the checked materials. This is a local overlap check, not a literature novelty claim.

| Earlier work | What remains open |
|---|---|
| Index 022, [synthetic controls](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageB_output.txt) lines 714–726 and [ordering analysis](../analysis/astra_campaign/reports/check_ordering.py) cover estimation bias, known steps, geometry shifts and repeat rankings. | Can one generative process produce stable within-arm rankings, opposing between-arm rankings **and** nontrivial spread in the same synthetic cohorts? |
| Index 025 and 047, [timing fits](../analysis/independent_review_2026_12_06/within.csv) and [geometry profiles](../analysis/two_delta_hypotheses/s4b_geometry_compat.py) assess transfer and compatibility. The [stick probe](../analysis/two_delta_hypotheses/outputs/b6_stick_probe_summary.csv) line 14 assesses absolute residuals. A candidate can be near both separate minima even if both minima are poor. The studies also differ in aggregation, noise scale and shell sets. | Which omitted contributions can change the ordering while leaving little residual evidence, and which give conspicuous residuals without changing the ordering? |
| Index 062–067, 077–082, 093–097, [Study A](../analysis/astra_campaign/A_shared_clock/reports/final.md), [the mixture work](../analysis/reconciliation/working_notes/estimator_brainstorm/round2/round2.md) and [the RDR](../research_decision_record.md) §4 discuss alternative substrates, multiple modes, rival mixtures and window dependence. | Can we follow one pair of systems from a known distribution of rates to a physical time-dependent observable, then to matched-weighting PGSE and finally to a fitted rate, identifying where ordering first changes? |

The [Phase 1 screen](../analysis/reconciliation/phase1_dictionary_screen/MANIFEST.md) and the two Block 1 runs stay closed. None of these prompts reruns the design tournament, the decision rules or the support diagnostic.

## 1. Can the existing model produce repeatable disagreement?

```text
start exploratory sprint: cohort-inversion [cap: 90 min total local wall time, 1 process, up to 6 CPU threads, 6 GB RAM, 200 MB new disk]

Follow docs/agent_workflows/exploratory_sprint.md end to end, including the branch/active-topic check before writes, STATUS.md, append-only LAB_NOTES.md, one logged physics check per probe, and a one-page TRIAGE_MEMO.md at close. Class 2 only. Skip a probe if its cap cannot support a meaningful check. No keep after a failed or skipped check. Record failed cases, actual cost and the smallest clean graduation experiment. Commit only sandbox work as directed. Stop at the memo.

Use only local CPU, saved simulation libraries, small synthetic calculations, code and published project summaries. No participant-level inputs or fitting, data/subjects/**, truth_secret, truth_cache, adaptive_protocol/node_modules, new walker simulations, GPU, Sol, production jobs, changes to protected files or studies, step 5, refusal-rule testing, human recommendations, push or merge. Do not execute old top-level scripts that read subjects or write outside the sandbox. No new dependencies required. Use PYTHONDONTWRITEBYTECODE=1 and disable pytest caching.

For CDMD mappings consult research_decision_record.md §1 and analysis/2026-12-14_cdmd_estimator_audit_v2/config/audit_config.json plus its src/ read-only. Inspect data/libraries/madi_cdmd_d8_D19-49.npz (original) and madi_cdmd_d8_D19-49_rhoV2x.npz (refined, interpolated). Verify units, b/Δ columns, normalized baseline, valid cellular support, prior weights and labels. Use the audit's V0 as the reference where applicable, trust floor off. Label any cheaper proxy and validate decisive examples against V0. The fit width is not the simulated measurement noise. Check for newly completed duplicates before implementing.

Question: How readily can correctly specified single-geometry voxels produce the combined CDMD pattern without any missing tissue physics? Earlier index 022 and audit controls tested direction and bias. This test needs repeat visits and between-person ranks jointly.

1. Make a tiny benchmark first. Generate and fit from exactly the same supported bank for the primary experiment. Use the refined bank if feasible. Otherwise use original-on-original with a small refined-on-refined check. Keep every truth in the fit support. Do not use refined-versus-original differences as independent biological validation.
2. Before seeing rankings, log a few simple population laws. Include constant rate with geometry varying across people, rate varying independently of geometry, and a rate-only positive control at fixed geometry. Use modest and broad geometry spread. Describe sampling in realized packing and size, avoiding accidental prior changes from grid density. If affordable add a correlated change stress case with both signs. No hand selection of reversing pairs or tuning to human rankings.
3. Simulate cohorts of 14 people, with 7 selected independently for a repeat. Represent each person by a persistent distribution of single-node voxels. Keep latent voxels fixed across visits first. Redraw measurement noise across visits. Use the same latent voxel and a shared baseline error across A1/A2, with arm-specific shell averaging. Start noiseless, then use a stated aggregate thermal scale and a sensitivity to visit-wide offsets or partial voxel resampling. Keep assumptions distinct. Use small batches and many independent cohort draws where feasible. If caching responses, ensure independent errors and report reuse. Check sensitivity to doubling the voxel count. Label small-region results as scale dependent.
4. Compute each person's median voxel posterior mean. For each cohort jointly report within-arm repeat ordering, between-arm and crossed-visit reversals, ties, spread, repeat error and separation relative to that error. Compare with RDR §1 as descriptive landmarks only. Show the joint distribution, not separate best examples. If counting joint hits, state thresholds up front and report counts over cohorts, never 91 independent trials. Show whether the signal range and spread are remotely comparable before calling it human-like.
5. To locate the failure, repeat a small subset with true voxel geometry supplied and the same rate prior conditional on geometry. Include a noiseless forward lookup check for the generating node, check ties and verify one posterior by direct summation. Do not require a posterior mean to equal truth.

Decision: distinguish robust reproduction, reproduction only at extremes or near-ties, and no reproduction in the tested range. A positive case shows sufficiency under that law. A negative cannot prove missing biology. Recommend one way to falsify the strongest explanation.
```

## 2. Can residuals reveal the errors that change rankings?

```text
start exploratory sprint: residual-rank [cap: 75 min total local wall time, 1 process, up to 6 CPU threads, 6 GB RAM, 150 MB new disk]

Follow docs/agent_workflows/exploratory_sprint.md end to end, including the branch/active-topic check before writes, STATUS.md, append-only LAB_NOTES.md, one logged physics check per probe, and a one-page TRIAGE_MEMO.md at close. Class 2 only. Skip a probe if its cap cannot support a meaningful check. No keep after a failed or skipped check. Record failed cases, actual cost and the smallest clean graduation experiment. Commit only sandbox work as directed. Stop at the memo.

Use only local CPU, saved simulation libraries, small synthetic calculations, code and published project summaries. No participant-level inputs or fitting, data/subjects/**, truth_secret, truth_cache, adaptive_protocol/node_modules, new walker simulations, GPU, Sol, production jobs, changes to protected files or studies, step 5, refusal-rule testing, human recommendations, push or merge. Do not execute old top-level scripts that read subjects or write outside the sandbox. No new dependencies required. Use PYTHONDONTWRITEBYTECODE=1 and disable pytest caching.

For CDMD mappings consult research_decision_record.md §1 and analysis/2026-12-14_cdmd_estimator_audit_v2/config/audit_config.json plus its src/ read-only. Inspect data/libraries/madi_cdmd_d8_D19-49.npz (original) and madi_cdmd_d8_D19-49_rhoV2x.npz (refined, interpolated). Verify units, b/Δ columns, normalized baseline, valid cellular support, prior weights and labels. Use the audit's V0 as the reference where applicable, trust floor off. Label any cheaper proxy and validate decisive examples against V0. The fit width is not the simulated measurement noise. Check for newly completed duplicates before implementing.

Question: Is a detectable failure to fit the signal a useful warning that the fitted exchange ordering is wrong? Index 025/047 already looked for compatible candidates. Index 063 tested contaminants. analysis/astra_campaign/reports/post_campaign_ideas.md projected solver error onto rates. The new comparison is the paired change in absolute fit, compatibility and ordering on the same known cases.

Use the following starting design and simplify the case count before cutting controls.

1. Choose an outcome-independent spread of original bank geometries. For each make pairs at equal rate and at a known 60 to 70 per second step. Start with matched geometry, then allow different geometries. Use the same pairs, same draws and paired noise for all counterfactuals. Score noiseless first. For noisy checks distinguish the thermal signal model including shared baseline covariance from the V0 fitting width.
2. For each pure voxel make a synthetic mixture by replacing a small b0 signal fraction with a second geometry at that voxel's SAME rate. Change the fraction unequally across members and swap which receives more. Also test equal contamination. Include a different perturbation such as a coherent normalization error and a null sham. Compare perturbations at similar signal distance where possible. A signal mixture assumes noncommunicating populations with fixed weights. It changes the single-geometry assumption without changing the common rate label.
3. Compare three quantities for each case. (a) Absolute best common nine-shell residual after refitting, scaled by stated measurement errors. (b) Excess loss of the best compromise over separate timing minima, with the same nine observations split by timing as in within() in analysis/independent_review_2026_12_06/audit.py. (c) A1 and A2 V0 fitted gaps, changes in gaps versus pure controls, false ordering on steps and spurious gaps on nulls. Also score (a,b) on the six A1/A2 shells to isolate the role of extra observations. Account for correlated errors in the joint score. When comparing separate block scores use marginal covariances and state that the minimax excess is diagnostic.
4. Use independent noisy pure-node cases to give the residuals an empirical reference range and check the false alarm rate on fresh pure draws. Use matched shell counts, grid and noise settings. Avoid nominal chi-square claims. Keep continuous scores and ties. Tabulate high/low residual versus preserved/damaged order, separating pre-existing V0 failures from damage caused by the perturbation. Check an example of each occupied cell by direct refit. Inspect whether an apparent ordering change is vanishingly small. Use one thermal-scale sensitivity.
5. Checks include zero mixing recovering the exact original vector, zero noiseless minimum at a supported truth and feasible nonnegative mixture weights. For one consequential case compare a fit permitting the known two constituents with the single-node fit. Report any ambiguity remaining in rate.

End with what physical perturbation, if any, merits an independent experiment. Do not infer that an error seen here caused the CDMD inversion. If residuals and rank damage decouple, specify what extra observable would distinguish the rivals.
```

## 3. Does the ordering change before fitting?

```text
start exploratory sprint: window-crossing [cap: 60 min total local wall time, 1 process, up to 4 CPU threads, 4 GB RAM, 100 MB new disk]

Follow docs/agent_workflows/exploratory_sprint.md end to end, including the branch/active-topic check before writes, STATUS.md, append-only LAB_NOTES.md, one logged physics check per probe, and a one-page TRIAGE_MEMO.md at close. Class 2 only. Skip a probe if its cap cannot support a meaningful check. No keep after a failed or skipped check. Record failed cases, actual cost and the smallest clean graduation experiment. Commit only sandbox work as directed. Stop at the memo.

Use only local CPU, saved simulation libraries, small synthetic calculations, code and published project summaries. No participant-level inputs or fitting, data/subjects/**, truth_secret, truth_cache, adaptive_protocol/node_modules, new walker simulations, GPU, Sol, production jobs, changes to protected files or studies, step 5, refusal-rule testing, human recommendations, push or merge. Do not execute old top-level scripts that read subjects or write outside the sandbox. No new dependencies required. Use PYTHONDONTWRITEBYTECODE=1 and disable pytest caching.

For CDMD mappings consult research_decision_record.md §1 and analysis/2026-12-14_cdmd_estimator_audit_v2/config/audit_config.json plus its src/ read-only. Inspect data/libraries/madi_cdmd_d8_D19-49.npz (original) and madi_cdmd_d8_D19-49_rhoV2x.npz (refined, interpolated). Verify units, b/Δ columns, normalized baseline, valid cellular support, prior weights and labels. Use the audit's V0 as the reference where applicable, trust floor off. Label any cheaper proxy and validate decisive examples against V0. The fit width is not the simulated measurement noise. Check for newly completed duplicates before implementing.

Question: Can two specimens genuinely change their relative escape behavior between observation windows, and can a single-rate fit distinguish that from a reversal introduced during inference? RDR §4 and §5 raise this possibility. Study A used preparation-dependent recovery in sealed tubes. This is a different toy problem with known outward-rate distributions and matched-b signals.

1. Start with an explicit idealization. Two noncommunicating subpopulations have constant one-way first-exit hazards k_fast and k_slow in s^-1. For an initially intracellular ensemble define survival P(t) = w exp(-k_fast t) + (1-w) exp(-k_slow t), t in seconds. Use the instantaneous conditional hazard -P'(t)/P(t) and window average -log(P(t))/t separately. Verify the single-rate limit and the sign of the hazard derivative. These are toy observables. Neither is a PGSE signal or automatically the physical interpretation of a MADI label.
2. Compare specimen pairs from a compact grid of supported labels and fractions chosen before inspecting fits. Vary weights alone with the same two rates as a negative control for hazard crossing. Then vary component rates and heterogeneity between specimens. Include a matched-initial-mean control. Compare order at 19 and 49 ms. Plot any crossing curve and show its sensitivity to neighboring weights and rates. Keep exact ties separate. Report all denominators and avoid interpreting grid frequency as biological prevalence.
3. Bridge to a distinct synthetic signal experiment. Form convex combinations of normalized bank signals from the same geometry at the two labels, first keeping geometry common across specimens. Explicitly state when the b0 signal fractions equal the intracellular starting fractions. Verify equal labels and pure endpoints. Treat the library label as nominal. Do not claim the library follows exponential first-exit kinetics. Use a common b triplet present at both separations before comparing the actual A1/A2 shell lists. These are numerical comparisons only. Keep pulse duration fixed. Compare at least one other common triplet where available.
4. On identical pairs tabulate (i) toy hazard and window-average order, (ii) noiseless pairwise signal differences by matched shell, (iii) fitted single-rate order with geometry known and free. Where the single-rate forward response is monotone, orient shell differences using its local sign at a common reference. Flag weak or nonmonotone shells. A raw intensity crossing alone cannot identify exchange. Add a small noise check only after noiseless cases are understood.
5. Show examples with and without alignment across those levels. For a fit reversal without hazard crossing, locate whether changing shell weights or freeing geometry was necessary in that example. For a genuine toy crossing that fits miss, identify a third time or independent physical readout that could discriminate the competing descriptions. Do not extrapolate the bank to unmeasured times.

End with a proposed falsifier for the assumption that one scalar rate should order specimens identically across windows. If the toy-to-bank link is weak, say exactly which residence or flux measurement a future walker study would need. No new walkers in this sprint.
```

## Deciding what to fund

- **If sprint 1 reproduces the joint pattern across reasonable synthetic populations**, prioritize separating information loss from estimator bias. Disappearance with known geometry motivates an independently measured structural constraint. Persistence warrants testing the conditional rate response and measurement precision first.
- **If sprint 2 finds small-residual, large-bias cases**, a richer model must earn its additional freedom by separating those specific rivals on withheld measurements. A residual improvement alone is insufficient. Large residuals without ranking damage remain relevant for predicting signals.
- **If sprint 3 separates window-dependent behavior from fitting effects**, the next physical study should measure first exits, recrossings and MRI signals in the same controlled systems. Distinguish membrane permeability, ensemble outward flux and a window-specific effective rate before choosing the target.
- **If all are ambiguous**, identify the one missing calibration or external measurement with the greatest decision value. Avoid adding parameters simply to improve fit.

Longer term, test the winning prediction prospectively in a controlled system with independently varied geometry and permeability, then test transfer to human measurements. A human replication can validate a predicted measurement pattern. Biological accuracy needs an independent reference. Any graduation requires a separate decision and clean formal run.
