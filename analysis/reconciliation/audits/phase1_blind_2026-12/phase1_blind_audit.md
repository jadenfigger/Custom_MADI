# Phase 1 blind audit

**The acquisition verdict survives.** On EVAL, SIX gains 3.45 and 6.01 percentage points over the information and practical selections. Neither gain reaches the required 10 points. All three frozen triplets and 24 others clear both equivalence margins. This supports retaining a triplet for the tested problem. It does not establish that any acquisition gives reliable calls. [`prereg.md:55–65`, J `branches.EVAL.thermal`]

**Correct the simple-contrast decision.** The reported “degenerate” comparison uses the wrong benchmark. The direct contrast scores zero in its worst stratum. The best equal-budget fitted result is 0.12426. The contrast fails the margin even if the cheaper replay designs are excluded. [`reports/final.md:214`, J `branches.EVAL.contrast`]

## Scope and deviations from this prompt

Paths in this audit are relative to `analysis/reconciliation/phase1_dictionary_screen/` unless specified. **J** denotes the adjacent `independent_branches.json`. **F** denotes `reports/final.md`, **D** denotes `reports/decision.json`, **V** denotes the adjacent `verify_phase1.py`. In J, **A** means `original_A.EVAL.th_s1_n16`, **H** the corresponding `th_s1_n64`, **N** the records in `original_noisy` selected by protocol, rows, scenario, variant and endpoint. The defaults for N are EVAL, th_s1_n16, ORD and K. **A′**, **H′**, **N′** use the respective `amendment_A` and `amendment_noisy` keys. Named ranges below are extrema over these keys unless a subset is specified. Rates are fractions. Weighted “worst” uses the minimum across step strata or maximum across null strata. The worst stratum can differ between metrics.

I followed the two-stage order. No forbidden path was opened. I treated study files as evidence. I used file metadata for counts, ran the specified tests and processed Class 3 data programmatically. I deferred hashing the complete preregistration and decision until Step 2 to keep the log and decision closed. The required source read exposed the report algorithm and the command snapshot named amendment follow-ups. This was blind to outcome prose, not to those implementation choices. I ran Step 1 in stages, using temporary checkpoints inside the audit directory. After the record was complete I added Step 2 checks to the verifier. The Step 1 record has SHA-256 `c9c892614b9ed4f7588033765ee17f40411c65480c24bd142f4416113533172e`. [V `digest`, `finish`, `claims_hashes`]

This is a computational audit of existing outputs. I did not regenerate all posterior draws, rerun the forward simulator, inspect external production/cohort code, or establish who viewed files. I used the authorized local pickles. Reproduce from the repository root in PowerShell with the archived inputs and study environment [`results/input_manifest.json:runtime_final`].

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$script = 'analysis/reconciliation/audits/phase1_blind_2026-12/verify_phase1.py'
python -B $script --check
python -B $script --claims
```

A full second pass with `--check` returned an empty list of changed keys. [V `finish`, J `pytest`] The default invocation without flags generates a new Step 1 record. `--check` preserves it and compares a fresh evaluation, excluding pytest timing. `--claims` checks the deferred hashes, table cells and figures. Reproduce only with trusted pickles. Any fallback to archived rates when local fits are missing is explicitly flagged. A fallback comparison cannot independently verify those rates.

## Input integrity

All recorded reference sizes and hashes match. No `[MISSING]` items. [J `inputs` by filename, `missing`, `results/input_manifest.json:inputs` and `source_library_read_columns_only`, `MANIFEST.md:64–81`]

| data/libraries/ input | Bytes | SHA-256 on disk |
|---|---:|---|
| madi_cdmd_d8_D19-49.npz | 4,570,051 | `d85199f15122eab3e153b24e5e8f6a214f67dd3446c20e14ec1c2d9e0833f4bc` |
| madi_cdmd_d8_D19-49_rhoV2x.npz | 11,003,955 | `f51d845f12aee8f0396378ac61b003f80230cfbc64a5cfa217a993640ef89d0f` |
| madi_cdmd_d8_D19-49.json | 56,925 | `2554f372562cd14a425220398ec008ef89f8e0350c7156ee0e8452d21e94e378` |
| madi_dense_universal_remediated.npz | 15,242,165,309 | `ad2330b08b9603b04402321cb5f621dd17f47298a388360c8f89c2b0e03b7a92` |

The last digest is a **new streamed baseline**. Only its byte count has a prior reference. These checks establish current consistency with the supplied manifest. They cannot date a freeze or authenticate the original simulation.

All manifest inventory triples matched, listed as total/tracked/local. Experiment A 37/5/32, Experiment B 92/5/87, noisy 76/4/72, numerics 4/4/0, amendment 117/17/100, report tables 12/12/0, logs 18/0/18, config 1/1/0, source 11/11/0, tests 1/1/0. The singleton files and supporting files are present. All 18 figure files are tracked. [J `manifest` by path, `MANIFEST.md:10–60`, `git ls-files -- analysis/reconciliation/phase1_dictionary_screen/figures`]

| Manifest file | Matching SHA-256 | Verification |
|---|---|---|
| prereg.md | `5632f0c570c4e4384607b6ece187ce282999c5765cd6ebb3159d871415c6592e` | V `claims_hashes` |
| results/input_manifest.json | `4bcd9333923c9dfd032555e69ac805a9aecda5ba3f75c1b736e036252f04b115` | J `manifest.results/input_manifest.json` |
| run_commands_snapshot.txt and results/logs/run_commands.txt | `f59273ab2aafead9e6fb9d8f4adce3abf1a268f68638e07c9a0d3ef814514d59` | J `manifest.snapshot_hash` and `manifest.results/logs/run_commands.txt` |
| reports/decision.json | `1c4dab0aea5ec5ca6a65997d73ee5dd32669904bf01d5beb02d45c09f0df5088` | V `claims_hashes` |

## Test suite result

**15 passed**, exit code 0, in 15.66 s in the recorded run. [J `pytest`] The verifier launches `python -m pytest -q -p no:cacheprovider analysis/reconciliation/phase1_dictionary_screen/tests` with bytecode disabled. Passing those tests does not establish branch coverage.

## Independent branch evaluation (Step 1)

### Reconstruction

- I rebuilt the supported grid, sorted each volume row by realized packing, reconstructed the family assignments and compared every primary case and weight. All 4,915 keys and weights match. There are 369 geometries, 51 labels, 361 non-adverse rival geometries and 985 ordered ADJ pairs including identities. CAL/SEL/EVAL have 16/16/15 rows. A row with E edges in a set of R rows gives each directed edge weight 1/(RE) within a stratum. Each endpoint takes half on same-geometry cases. EVAL has 104 edges and 119 nodes, with weights renormalized within stratum. [J `panel`, `diffs.panel`, `prereg.md:14–22`]
- The critical distance is Φ⁻¹(0.95) + Φ⁻¹(0.80) = **2.4864748605243863**. I used the unrounded value for distances and the last matching radius, as in `src/s03_expA.py:29–30`. The config rounds that radius. I whitened by Cholesky factorization and searched stacked ADJ pairs by exact nearest neighbor. Primary maximum absolute distance error was 4.98 × 10⁻¹⁴ or less. [J `panel.dcrit`, `panel.cutoffs`, `original_max_case_error`, `config/phase1_config.json:decision_bounds`]
- I rebuilt sparse alternative/null proximity graphs within each row set, using sample-order symmetry, floored capacities at 10⁻⁹ and maximum flow. For matched mass p above α, the ceiling is 1 − p + p Φ(r + Φ⁻¹(α/p)), otherwise 1. I minimized over radii and null strata, then over steps. All 86,400 original and 32,400 amendment mass/ceiling records agree within 2 × 10⁻⁷. The bound requires control of each null stratum. Distance above threshold alone cannot guarantee power against a composite null. [V `flow`, `ceiling`, `info_engine`, J `diffs.original/flow`, `diffs.amendment/flow`, `prereg.md:38,69`]
- I re-paired the stored draws with a half-cycle shift, recalculated the maximum CAL null 97.5th percentile and scored strict exceedances. All 6,825 original and 2,400 amendment calibrated stratum records matched. No nonfinite scored values occurred. Direct posterior calculations at 216 original and 96 exploratory fit locations differed by less than 1.34 × 10⁻¹¹. These checks sample the fits and fully rescore the stored draws. [J `results_noisy`, `amendment_fit_checks`, `diffs` keys ending in `noisy/rates`, `original_rates`, `amendment_rates`, `config/phase1_config.json:noisy_estimator`]

### Frozen SEL choices

All 30 triplets qualified on SEL safety. The ranked selections agree, including the archived top lists. [J `selection.names`, `selection.qualified`, `selection.table`, `diffs.*_triplet`]

| Alias | Protocol | Winning SEL quantity |
|---|---|---|
| I | T_19-3450_49-4250_49-6750 | Worst ADJ 0.410714, mean 0.449405 |
| P | T_19-2400_19-6000_49-9850 | Worst correct 0.108402, worst false 0.026367 |
| Cnv | T_19-3450_19-6000_49-9850 | Mean absolute error 9.041176 s⁻¹ |

### Primary results

Every row below uses J `A[protocol].adj`, `A[protocol].ceiling`, `H[protocol].ceiling` and `N[protocol].t_cal / worst_correct / worst_false`. The matching ceiling and the call rate have different definitions. The former is an upper bound at 5% safety. The latter uses a CAL cutoff targeting 2.5% and can have a different EVAL false-call rate. [`prereg.md:38–44`, `config/phase1_config.json:noisy_estimator.calls`]

| Protocol | Worst ADJ | Ceiling | Ceiling at n64 | CAL cutoff s⁻¹ | Worst correct | Worst false |
|---|---:|---:|---:|---:|---:|---:|
| SIX | .42679 | .78331 | .90934 | 11.0443 | .06733 | .01977 |
| A3 | .42679 | .77181 | .91273 | 11.3675 | .01084 | .02330 |
| I | .39226 | .74878 | .85080 | 11.0055 | .00860 | .02920 |
| P | .36667 | .73377 | .90102 | 8.5242 | .11438 | .01997 |
| Cnv | .35476 | .69704 | .82780 | 10.5798 | .01395 | .01732 |
| MATCH, numerical | .43631 | .78331 | .91186 | 10.9449 | .06963 | .02046 |
| A2, replay | .41845 | .75023 | .86742 | 7.7502 | .14692 | .03234 |

On pooled development rows, SIX, I and P respectively have ADJ .427052, .407295 and .373860, with ceilings .782403, .736143 and .718412. DEV includes EVAL. [J `original_A.DEV.th_s1_n16` by protocol]

### Decision rules

The following decisions use `prereg.md:55–65` and J `branches.{EVAL,DEV}`. Branch numbers follow the preregistration. They differ from F's broader outcome categories.

| Branch | Independent EVAL decision | Evidence and DEV check |
|---|---|---|
| 1. SIX advantage | **No** | EVAL differences +.034524 and +.060119, DEV +.019757 and +.053191. No ceiling lift through .80. All required signs positive including the refined BROAD sensitivity. [`thermal.gaps`, `thermal.lift`, `scale`, `noise`, `numerical_fixed_bounds.refined_BROAD`] |
| 2. Triplet equivalent | **Yes** | 27/30 on each set, including I, P and Cnv. This is the specified absolute tolerance on two summaries, not a statistical equivalence test. [`thermal.equivalent`] |
| 3. Estimator failure | **No with the information gate. Yes if the final sign clause stands alone.** | Maximum worst ADJ .436310 EVAL, .427432 DEV. All 37 original protocol labels have a noiseless reversal on a separated case. SIX has 8/320 ordered EVAL cases and 30/952 DEV cases among separated steps, unweighted. Reversing samples duplicates physical pairs. [`thermal.max_adj`, `sign_errors_without_gate`, A and `original_A.DEV.th_s1_n16.SIX`] |
| 4. Indistinguishable | **No** | Best worst ceiling .794175 then .926091 at n16 and n64. DEV .784973 then .902964. The higher ceiling removes an exclusion, without demonstrating achievable power. [`thermal.best_bound`, `thermal.best_high`] |
| 5. Numerical dependence | **No observed EVAL flip under the tested proxies. Physical correction unresolved.** | A new reoptimized MC sensitivity flips branch 4 on DEV only. See below. [J `numerical_research`, `sensitivity`] |
| 6. Noise dependence | **No** | Recomputed all original designs under both levels each of baseline, shell and angular noise at n16 and n64. EVAL has 27–29 equivalent triplets, DEV 27–30. The smallest scenario maximum n64 ceiling is .859239 EVAL and .854972 DEV. No information gate opens. [`noise.*.equivalent`, `noise.*.eligible`, `noise.*.best_high`] |
| 7. Simple contrast adequate | **No** | C worst correct 0, worst false .023232. Best original fitted result A2 DW .148280 at .029863 false. Restricting to 192 DWIs gives P REF .124262 at .027113 false. Even P ORD scores .114375. [`contrast`, N by variant, `results_noisy.matched_budget`] |

The common CAL rule does not equalize realized false-call rates. As a diagnostic only, I set each threshold to the worst EVAL null quantile at the same budget. At 2.5%, C versus the best fitted score is .00000 versus .17142. At 5%, it is .00102 versus .25463, both with realized worst false .04997. The winning protocol in this diagnostic is T_19-2400_19-4750_49-9850 ORD. These are retrospective operating points, unsuitable for prospective power claims. [J `results_noisy.matched_budget`, keys `DC/ORD/C` and `T_19-2400_19-4750_49-9850/ORD/K`, V `noisy_analysis`]

### Numerical sensitivity

The stored MC correction subtracts the sum of two entry variances even for an identical entry on both sides of a difference. That entry cancels exactly. For SIX, 776 of 1,966 DEV ordered steps share an entry with their ADJ rival. Correcting the archived winner gives EVAL .418452 under the original convention and .426786 after cancellation. [`src/s06_numerics.py:107–131`, J `shared_entry_counts.SIX`, `panel.weights.DEV`, `sensitivity.EVAL.SIX`]

I also subtracted the independent-entry variance for each nonidentical pair, clipped negative joint squared distances to zero, searched again and rebuilt the matching graphs. The maximum n64 ceiling proxy moves from .926091 to .821723 on EVAL and from .902964 to .781551 on DEV. The corresponding n16 maxima are .760329 and .747404. Thus **DEV would cross the branch 4 threshold**, while EVAL still would not. The number of equivalent triplets becomes 23 and 17. Linear-signal PCHIP keeps 27 on both. [J `numerical_research.{mc_cancel_reoptimized,linear}.{EVAL_checks,DEV_checks}`, `branches.*.thermal`, V `extra_numerics`]

These adjusted distances need not be Euclidean. The resulting values are diagnostics and cannot certify a Gaussian power bound. Common-random-number covariance for the actual timing pairs is unknown. Injection adds variance and is a different test. The refined analysis changes BROAD rivals only. It supplies neither a refined ADJ panel nor refined null weights for matching. I held the original matching distribution fixed when checking that proxy. [`src/s00_data_contract.py:141–164`, `src/s06_numerics.py:67–100,160–175`, J `branches.*.numerical_fixed_bounds`]


## Claim-by-claim audit (Step 2)

### Decision, primary report and interpretation

| Claim | Classification and evidence |
|---|---|
| D `status`, `confirmatory`, F:3–13, `README.md:3–10` | **REPRODUCED** as an internal screen on shared simulated signals. The panel includes joint rate and packing changes in addition to rate-only cases. Exclusivity of historical execution, absence of outside activity and the claimed freeze date are **UNVERIFIABLE** from the allowed artifacts. [`prereg.md:3–6,22`, `results/input_manifest.json:runtime_final.compute`] |
| D `frozen_selection`, `key_numbers_EVAL_primary` and `branch_details` | **REPRODUCED** at displayed precision. Both selection lists, the numerical entries and the repeated DEV noise block match. The EVAL noise block itself contains DEV values, identified by its key. [J `selection`, A, N, `derived_branch_diff`, V `claims`, `src/s07_report.py:184–188`] |
| D `branches_EVAL`, F:19,208–214 | **REPRODUCED** for 1, 2, 4 and 6. **REPRODUCED** for 3 under the explicitly disclosed gate, **DISCREPANT** under an independent sign clause. **REPRODUCED** for 5 as an EVAL proxy result only, **UNVERIFIABLE** as a general MC correction. **DISCREPANT** for 7, “degenerate/within .10” versus **outside .10**. [J `branches.EVAL.verdict` and `contrast`, `prereg.md:59,63,82–83`] |
| F:17–18,57–59,211, D `recommendation.resolution_statement` | **REPRODUCED** for the worst-fraction maximum .43631 and all primary ceilings below .8. **DISCREPANT** for the full original range. Reported .70–.79 ceilings and 56–66% close rivals, observed .66928–.79417 and 56.37–67.74%. The lowest is T_19-6000_49-6750_49-9850. The smaller displayed subset explains much of the discrepancy. Worst-stratum statements do not automatically describe all cases. With equal stratum weights the highest mean passing fraction is .49663, so the “more than half” statement also holds for that mixture. [A `adj`, `fractions`, `ceiling`, F:44–53] |
| F:28–36, `status.md:5–12` | **REPRODUCED** for sizes, family counts, exact b columns, nominal SE scale, variants, draws, separate covariance models, scenario count and controls at their stated rounding. The original interpolation has 3,617 entry/pair linear fallbacks, omitted in F. TW uses the n1 thermal width, four times the n16 SD, so “true-noise” at primary precision is **DISCREPANT**. The highlighted-row claim is audited below. [J `panel`, `results/data_contract.json:b_interpolation.method` and `mc_and_b_interpolation_from_source`, `results/controls_reproduction.json:comparison_with_prior_record`, `src/s04_expB.py:27–34`, `src/s03_expA.py:35–48`] |
| F:44–53,59–61 | **REPRODUCED** for all displayed cells, A2 BROAD .112 and SIX same/up/down .427/.436/.608. **DISCREPANT** if “only .07–.09” is a range. Across originals n64 minus n16 spans .02321–.12619, median .07440. BROAD and ANYRATE contain ADJ by construction. Their ordering alone cannot identify the biologically difficult axis. [A, H, `results/expA/strata_scan.csv:4454–4459,4484–4489,4514–4519,4544–4549,4574–4579,4604–4609,4634–4639`, V `claims`, `prereg.md:34`] |
| F:70,74–88 | **REPRODUCED** for the fixed-rival squared-distance decomposition and the entire illustrated pair including its weighted median. The selected A3 case is geometry 162 with distances 1.24822 and 1.45843. **DISCREPANT** if the SD comparison is meant for A3. .0025 is SIX's difference SD, A3's is √2 × .005/4 = .001768. **UNVERIFIABLE** as phrased for “typically less than twice” without defining distance versus squared distance and weighting. “Cannot tell apart” is limited to the stated error targets. [J `rival_example`, `weighted_median_A3`, `src/s07_report.py:295–328`, `src/common.py:85–91,256–281`] |
| F:92–95 | **REPRODUCED** approximately for n16 injection size, primary fixed-rival correction, interpolation in the tabulated subset and DEV finite-noise shifts. Largest absolute n16 injection shift .03333, sample SD up to .01549, fixed-pair change up to .025. **DISCREPANT** for the claimed .03–.05 refined reduction as a range. A3 drops .40952→.34881 and Cnv .34167→.25714. SIX and I examples match. Baseline alone at infinite n has singular support, not a finite floor in every direction. SIX DEV fractions are 1 for baseline-only and .99126 for shell-only at 1%. [J `injection.EVAL.th_s1_n16`, `sensitivity.EVAL`, `branches.DEV.noise`, `results/report/numerics_summary.csv:3–21`, `results/report/information_summary.csv:4079,4119`, `src/s03_expA.py:74–87`] |
| F:101–106 | **DISCREPANT** for several original DEV ORD ranges. Worst median response .224–1.306 versus .5–4.2 s⁻¹. Correct sign .662–.904 versus .66–.88. Worst false at 5 is 3.15–29.03% versus 8–29%. Worst Q_P 4.045–28.439 versus 4–20. **REPRODUCED** for q95 ~4–8 and 28/28 common-weight false calls for each of the seven tested protocols only. [`results/expB/strata_noiseless.csv:2–16,752–766,977–991,1277–1291,2177–2191,6227–6241`, `results/expB/freezing_control.csv:2–8`, J `noiseless_DEV`] |
| F:112–121 | **REPRODUCED** except for two rounding **DISCREPANCIES**. I mean abstention .90 vs .894842 → .89. Cnv MAE 9.1 vs 9.049587 → 9.0. [N `mean_abstain` and `mean_abs_err_EVAL`, V `claims`] |
| F:123–125 | **REPRODUCED** for SIX TW .10359, A3 TW .08952, SIX DW .05210, SIX n64 .13033 and approximate C/T worst calls 0–.00145. “REF changes little” needs qualification, A2 .14692→.09956. C same-geometry DEV median .00005354, sign .5144. T6000 sign .5715. **UNVERIFIABLE** as a statistical chance claim. [N by variant and endpoint, `results/expB/contrast_noiseless.csv:12,87,162,237`] |
| D `outcome_classification` and `recommendation`, F:22,127,216–222 | **REPRODUCED** for no reliable comparison at the target precision and low realized calls. **UNVERIFIABLE** for the magnitude of recoverable information attributed to the estimator. The upper bound is compatible with much lower optimal power. Neither the pointwise fraction nor the ceiling supplies an attainable joint decision rule. The calibration target differs from the bound's budget. The recommendation to prioritize estimator work is a judgment. [J `branches.EVAL.thermal`, `branches.EVAL.contrast`, `prereg.md:38,65`] |
| F:254–272, D `smallest_observation_to_change` | **REPRODUCED** for internal limits, MATCH and direction assumptions. **DISCREPANT** if F:262 means all ceilings exceed .9 at n64. Only 15/37 do, 35/37 reach .8. Four times n_eff halves thermal SD. The lead over both selected triplets stays under .10. **OUT-OF-SCOPE** for real-tissue effects, a validated withdrawal threshold, or independent biological transportability. [H `ceiling`, `adj`, `src/common.py:85–97,256–281`, `results/data_contract.json:kio_label`] |

### Coverage against the original plan

**DISCREPANT** for completeness if `status.md:3–15` is read as execution of every endpoint. The broad panel is constructed, but the A/B drivers score the primary, adverse and secondary rate panels without scoring the wide/size panel. The archived scan has no required-repeat column. The noisy curve grid is shared between fitted rates and signal endpoints despite their different units. The calibrated rates remain separately reproducible. Variant runs on the replay and triplet sets are incomplete by design. The scope reduction for noisy sensitivities is disclosed, while the missing broad-panel scores and repeat summary are not listed in the deviation log. [`prereg.md:22,38–40,75–83`, `src/s02_panel.py:156–167`, `src/s03_expA.py:220–233,243–280`, `src/s04_expB.py:130–165`, `src/s05_noisy.py:32,104–123`, `results/expA/strata_scan.csv:1`]

### Timing, visibility and provenance

- **REPRODUCED** for mechanical SEL selection. `src/s05_noisy.py:176–212` filters information, calibrated calls and MAE to SEL. The original selection timestamp is 2026-12-13 03:13:37 UTC, between the local scoring entry and the late batch. The exploratory freeze is 04:01:03 UTC, between the amendment scoring and sensitivity entries. Both are on the evening of December 12 in Arizona. [J `selection.frozen`, `amendment_selection.frozen`, `run_commands_snapshot.txt:18–23`]
- **DISCREPANT** for F:30,270 and the literal “held out of everything” reading. The adverse row was excluded from development edges, reference median and original ADJ rival pool. It was used in the pre-freeze controls and retained in the posterior candidate library. The A scan computed adverse summaries. Noiseless B and the score stage computed EVAL and adverse results before selection. The deviation log itself discloses the freezing control. This contradicts complete isolation without demonstrating contamination of the SEL rule. [`prereg.md:6,16,48–50,79`, `src/s01_reproduce_controls.py:57–81`, `src/s02_panel.py:131–150`, `src/s03_expA.py:256–274`, `src/s04_expB.py:127–160`, `src/s05_noisy.py:139–174`, `run_commands_snapshot.txt:2–10,18`]
- **UNVERIFIABLE** for the exact original freeze, amendment arrival and first views. `prereg.md:79–80` says pooled noiseless outcomes were seen before amendment, and early amendment EVAL tables before challenger selection. The early batch and order are consistent with this disclosure. Display events and a contemporaneous sealed snapshot are missing. The command list expressly reconstructs early entries. The scoped git history for preregistration, config, source and reports shows a single commit `e999918` dated 2026-12-13 11:26:57 −07:00. A file having been computed does not prove anyone saw it. [`run_commands_snapshot.txt:1–22`, `src/s08_amendment.py:38–46,201–225`, `git log --format="%h %aI"` restricted to those paths]
- **REPRODUCED** for the limited noisy run inventory, with timing qualification. Main/replay and some variant fits started before original selection. Finalist sensitivities were run later. The log's “after frozen selection” cannot describe every fit start. **UNVERIFIABLE** for when outputs were viewed. [`prereg.md:81`, `run_commands_snapshot.txt:16–24`, J `original_noisy` and `amendment_noisy` by variant/scenario]
- **DISCREPANT** for `prereg.md:82` claiming literal branch 7. The same-shell DC fit scores zero under ORD, but the preregistration asks for the best fitted method. `prereg.md:83` transparently discloses the branch 3 gate. `src/s07_report.py:168–175` omits the sign test even inside the gate. This omission cannot affect the gated result here. [`prereg.md:59,63`, J `branches.EVAL.contrast`, N `DC`]

### Derived tables, figures and reproducibility claims

**REPRODUCED** for the ten Class 3 CSVs after matching by keys, the rival example, and the stored derived branch comparisons. The detailed decision object equals the derived branch object. The verifier compared rows by class where `set` exists, and by distinct protocol identifiers otherwise. It used the Class 1/2 stratum files for descriptive aggregation, recomputed the decision-critical distances, flows and noisy rates, and independently rebuilt the costs and contribution summaries. This does not verify every nonprimary distance or secondary endpoint. [J `diffs` by table basename, `derived_branch_diff`, `max_contribution_error`, V `tables` and `claims`]

**REPRODUCED** for F1–F7 and FA1–FA2. In-memory rendering matched every PNG pixel and every PDF after normalizing creation timestamps. The plot checks use the original plotting routines against verified tables. They test provenance separately from numerical independence. [V `figures`, `src/s07_report.py:193–347,390–401`]

| Figure | Interpretation check |
|---|---|
| F1 | **DISCREPANT** caption in F:65. It displays 13 of 31 scenarios, DEV only. [`src/s07_report.py:193–198`, `src/s03_expA.py:35–48`] |
| F2, F3, F4 | **REPRODUCED** DEV fraction below threshold, stratum ceilings and noiseless responses. F4 plots estimator responses, which cannot by themselves establish signal cancellation. [`src/s07_report.py:212–256`, J `diffs.information_summary`, `diffs.ceiling_by_stratum`, `diffs.noiseless_all`] |
| F5, F6 | **REPRODUCED** EVAL separation versus ORD and DEV design scatter respectively. F6 marks exploratory points separately. F5's diagonal is not an efficiency benchmark. [`src/s07_report.py:259–292`] |
| F7 | **REPRODUCED** here. Code takes the middle sorted case without weights. Its distance coincides with the weighted median in this dataset. [`src/s07_report.py:295–315`, J `weighted_median_A3`, `rival_example`] |
| FA1, FA2 | **REPRODUCED** exploratory heatmap and summary. FA2 combines DEV information and ceilings with SEL correct calls. It cannot be read as an EVAL result. [`src/s07_report.py:193,331–347,400–401`] |

**DISCREPANT** for full reproducibility as described in `README.md:24,29–48,57`, `status.md:17–18` and F:276–281. The report script writes `results/report/branches.json` and plots. It does not generate `reports/decision.json`, the narrative, `amend_contributions_summary.csv`, `numerics_summary.csv` or `noiseless_summary_DEV_ORD.csv`. It evaluates branches 1–4 and reports DEV fractions for 6. The README sequence omits amendment creation and extra runs. The command snapshot uses shorthand including `main+replay`, lacks contribution commands and gives no complete generating script for those summaries. Runtime is in `results/input_manifest.json:runtime_final`. The contribution writer names a single output, whereas two batch files are present. [`src/s07_report.py:138–189,369–402`, `src/s05_noisy.py:239–243`, `src/s08_amendment.py:174,254–255`, `run_commands_snapshot.txt:1,16–24`]

**REPRODUCED** for the remaining source descriptions, inventory, seeds and major stages in `README.md:14–23,25–27,47–55`, `status.md:5–15` and F:274–283. **UNVERIFIABLE** for universal absence of other work or external writes in `status.md:19`, F:3,222 and D `recommendation.next_experiment_started`. [J `manifest`, `pytest`, `results/input_manifest.json:runtime_final.seeds`, `src/s00_data_contract.py:154–165`]



## Class separation (primary vs amendment)

Class 1 alone determines the decisions above. Class 2 is exploratory. Class 3 aggregates both. Four CSVs lack a `set` field, including `contrast_vs_fit_EVAL.csv` and `noiseless_summary_DEV_ORD.csv`, which mix protocols from both classes. The other two are `numerics_summary.csv` and `amend_contributions_summary.csv`. Their provenance is identifiable from the input directories and protocol names. The report code iterates over both classes for branch 3. No amended design clears its gate, so this does not change that decision. [`src/s07_report.py:52–91,126–134,168–183`, J `diffs`, A′ `adj`]

**OUT-OF-SCOPE for primary decisions** are all claims in F:131–252 and D `amendment_A1_exploratory`. The following judgments concern their internal exploratory accuracy only.

| Claim | Classification and evidence |
|---|---|
| F:13,20,34,133–143, D `challengers_SEL` within the amendment | **REPRODUCED** for the disclosed exploratory status, 20 distinct 192-DWI designs, maximum gradient 290 mT/m under the stated approximation and both SEL choices of A2+1500. On SEL it achieves .473214 worst ADJ, .219714 correct and .020117 false. **DISCREPANT** if “best” means EVAL ORD. Cnv+1500r19-3450 scores .212595 versus .197250 for A2+1500. [J `amendment_selection`, `cost`, N′, `src/common.py:350–379`] |
| F:151–158 and D `A2plus1500_EVAL` | **REPRODUCED** for every displayed value. A2+1500 EVAL ADJ .473214, ceiling .820755, ORD correct .197250 and false .031780, n64 ORD .313268 and primary DW .275256. D's false rate is for ORD. [A′, N′ including scenario and variant, V `claims`] |
| F:162–166 | **REPRODUCED** for A2+1500 injection .47655 ± .01253 sample SD, refined BROAD .41845 versus SIX .375, REF .19568 and DW .27526. The three tested amended ORD designs keep their ordering at baseline 1%. **DISCREPANT** if extended to all information rankings. SIXr19-6000 drops .46369→.45060 while I+1500r19-3450 stays .45893. [J `injection.EVAL.th_s1_n16`, `sensitivity.EVAL.SIX`, N′, `results/amendment/numerics/refined_rivals.csv:8–13`, `results/report/information_summary.csv:2675`, `src/s03_expA.py:56–60` and `results/report/information_summary.csv:1125`] |
| F:170–171 | **REPRODUCED** for the raw local medians −.010410 versus −.006213 and packing .013150 versus .006742. The b1500 ratio is −.757. **DISCREPANT** for the full 19 ms ratio range, since 4750 gives −.931 outside −.85 to −.90. The diagnostic uses unweighted raw edge responses. Different direction counts change the SD. [`results/amendment/local_sensitivity.csv:2–10,12–19`, `src/s08_amendment.py:177–198`, J `diffs.local`] |
| F:172–174,234, D answer B | **REPRODUCED** approximately for old-rival and reoptimized median squared distances, 5.33–15.84% rescue, 24.98–65.11% same rivals and at most .203% newly below threshold overall. **DISCREPANT** for the 50% lower contribution endpoint, observed 47.12% minimum across design medians. “Most” of the gain lost is not general. For each design compute 1 − separated_after_reopt / old_rival_now_separated. Only 9/20 exceed half, median loss 44.60%. These are DEV summaries. The loss column uses all cases while the two rescue columns condition on initially close cases. [J `contributions`, V `contributions`, `results/report/amend_contributions_summary.csv:2–21`] |
| F:178–184,242–243, D answer E | **REPRODUCED** noiseless threshold .105399, retention 52.35%→49.86%, extreme volume tertiles 100% and 0%, EVAL same-step flips 2.26%, down/rate-up 4.52%. **DISCREPANT** for 1.8–2.7% if applied to all nulls. Same-geometry nulls have zero flips. The stated range fits changed-packing nulls. A flip is not itself a false rate call. No noisy or cohort effect can be verified. [J `adc`, `diffs.adc_panel`, `results/amendment/adc/adc_summary.json:retained_by_V_tercile_at_65`, `results/amendment/adc/adc_panel_strata.csv:17–31`, `src/s08_amendment.py:115–125`] |
| F:188–200,226, D `cost_minutes` | **REPRODUCED** for 13.24 and 15.39 min at 192 DWIs, 11.21 and 13.36 at 160, and 13.24 for the amended designs. The 2.15 min saving is conditional on a separate ADC screen for an original 192-DWI design. **DISCREPANT** description of A2+1500 as replacing a 64-direction shell. It adds 32 to the 160-DWI replay. [J `cost`, `src/common.py:93–96,357–369`, `src/s07_report.py:350–366`] |
| F:20,226,230–237, D answers A–C | **REPRODUCED** in direction for all 20 ADJ and ceiling changes against their named parents. **DISCREPANT** in magnitude and equal-cost framing. Reported +.03–.05 ADJ and +.03–.07 ceiling. Observed +.02857–.07976 and +.01968–.10136. Restricting to the 18 equal-DWI parent comparisons gives +.03214–.07976 and +.01968–.10136. A4+1500 ORD actually changes .07707→.07657. The two replay extensions start at 160 DWIs. Only a subset received numerical sensitivities. [J `contributions[].reference/challenger` joined to A, A′, N, N′, `injection`, `cost`] |
| F:174,237–240, D answers C–D | **REPRODUCED** for SIX→A2+1500 noiseless response 1.217→2.962 s⁻¹ and ORD .06733→.19725. A2+1500 beats all SIX replacements on ADJ and ORD, with maxima .46369 and .15894 for those replacements, while their best ceiling .83794 exceeds .82075. **UNVERIFIABLE** for which shells carry most rate information from the fixed-rival contribution table alone. [J `noiseless_DEV`, N, N′, A′, `contributions`] |
| F:230–232,245–263, D answers A and F | **OUT-OF-SCOPE** as acquisition funding advice, screening recommendations, or real-tissue validation. The hypothetical 1% residual withdrawal rule was not tested as a shell-specific model bias. A relative percent and an absolute normalized signal difference require a common scale. [`src/common.py:261–281`, `src/s03_expA.py:35–48`, `results/amendment/local_sensitivity.csv:2`] |

## Issues ranked by severity

1. **High — wrong simple-contrast benchmark.** F:214 and `prereg.md:82` change the comparison implied by `prereg.md:63`. `src/s07_report.py:126–134,378–385` makes a table but never tests the rule. Record branch 7 as failed under the common calibration rule, with the retrospective matched-budget check labeled separately.
2. **High — the estimator shortfall is not identified.** F:127,219 and D `recommendation.next_priority` treat a loose necessary bound as attainable. The data demonstrate poor realized calls and some noiseless reversals. They cannot tell how much improvement another estimator would deliver. The information-based exclusion at primary precision remains valid. [`prereg.md:38–40`]
3. **High for provenance — complete holdout is contradicted.** F:30,270 conflict with `src/s01_reproduce_controls.py:57–81`, `src/s03_expA.py:270–274` and `src/s05_noisy.py:145–169`. State precisely where the row was excluded and where it was used. Preserve the SEL-only conclusion without claiming enforced blinding.
4. **Moderate — numerical dependence incompletely tested.** `src/s06_numerics.py:103–133` does not cancel identical entries or recompute the graphs. `src/s07_report.py:137–189` lacks branch 5 and uses selected DEV fractions for branch 6. The independent DEV proxy crossing warrants reporting, without changing the EVAL verdict. [J `numerical_research.mc_cancel_reoptimized`]
5. **Moderate — amendment overstatement and class leakage risk.** F:226,234 overstate uniformity and confuse replay extensions with fixed-budget reallocations. `src/s07_report.py:126–134,169–181` lacks consistently explicit class filters. Present comparisons against matched-cost parents and retain a separate exploratory block.
6. **Lower — incomplete regeneration and descriptive inaccuracies.** `README.md:24,31–48`, `status.md:17–18`, F:65,101–104,119–121,280 and `src/s07_report.py:369–402` need an executable run history, generators for missing summaries, explicit denominators and consistent rounding.

## What would change the conclusion

- For the original acquisition decision, SIX would need the preregistered margin or ceiling crossing against both frozen comparators with robust sign, or all equivalent triplets would have to leave the tolerance region. The margins are well short here. [`prereg.md:57–58`, J `branches.EVAL.thermal`]
- A valid numerical correction that moved **every** original EVAL ceiling below .8 at both precisions would activate branches 4 and 5. The reoptimized EVAL proxy still reaches .82172. Independent walker realizations or actual paired simulation covariance at the study timings would address this uncertainty. [`prereg.md:60–62`, J `numerical_research.mc_cancel_reoptimized.EVAL_checks`]
- To quantify avoidable estimator loss, demonstrate an attainable competing rule using the same observations, a frozen cutoff and matched null-stratum budgets on fresh evaluation cases. Until then, the evidence supports a bounded resolution claim and a poor operating point. It leaves the recoverable gap unknown. [`prereg.md:38–44,59,63`]
- The b1500 preference requires a separate fixed-budget comparison on independent signals with a prespecified inclusion policy. The current evidence supports testing that idea. It cannot establish a biological or clinical advantage. [`prereg.md:79–81`, F:176–184,254–263]

