# The CDMD estimator audit has passed its blind audit and reconciliation. A scoped retraction and a Hold are now ready for your sign-off

## 1. Bottom line

- The two-stage review you ordered this afternoon is finished. An independent auditor, working without the study's report or the decision record, recomputed every preregistered (Class 1) verdict of the CDMD estimator audit from the saved outputs and found **no Class 1 number that disagrees**. A separate reconciliation then turned the results into a proposed decision-record entry. A third session re-ran the reconciliation's calculation, and every printed value matched.
- **The biggest shift: the retraction is narrow.** Both review stages agree that the "retract that mechanism" outcome comes from the preregistered sensitivity grid failing in two of its corners. In those corners the shared reference covers almost none of the cortex's posterior weight. The proposal retracts only the claim that the packing-band attribution *robustly* explains why A1 and A2 rank people differently. It keeps the inversion itself and the opposite-sign response of the two arms to a high-b signal change. It also says geometry redistribution remains plausible.
- No tested estimator change qualifies as a processing fix, and none justifies comparing the two acquisitions. The proposal is to **hold**, with no new work.
- **Decision waiting on you:** accept the proposed entry (`accept RDR update`), edit it, or decline it. Two smaller items: whether to authorize an optional one-CPU-hour diagnostic of the instability (default: no), and whether to restore the local read-block on all subject data (default: yes).

## 2. How the current tests work

The study itself has not changed since the last briefing. This section is a shorter recap, plus an explanation of the review process that ran today.

**The human puzzle.** The CDMD (the MGH Connectome Diffusion Microstructure Dataset) has phase-corrected diffusion data for 14 people. Seven of them were rescanned the same day. Two three-shell subsets of the same acquisition were fitted with the MADI dictionary, the project's simulation-based model of a cell population that exchanges water.

- **A1** uses a 19 ms pulse separation at b = 2400, 4750 and 6000 s/mm² (192 volumes).
- **A2** uses a 49 ms separation at b = 2300, 4250 and 6750 s/mm² (160 volumes).
- **A8** is the fit to all nine shells (512 volumes), used only as a common reference.

The endpoint is a region's median, across voxels, of each voxel's posterior-mean outward exchange rate (k_io, in s⁻¹). In cortex, A1 and A2 put 76 of the 91 possible pairs of people in opposite order. Each arm keeps its own order across rescans. This **inversion** is the puzzle. "Opposite pairs out of 91" is the main count throughout. The study's comparisons use a fixed 4,096-voxel sample per scan, on which the baseline count is 79 rather than 76.

**What a rate estimate is made of.** The estimator weighs 74,613 dictionary candidates (1,463 cell geometries × 51 rates) against each voxel's three shell signals. Its rate estimate can be split into three parts:

- how much posterior weight falls in each **packing band**, a slice of the intracellular volume fraction 0.02 wide;
- how that weight is shared **within a band**, among geometries with nearly the same packing but different cell size and density;
- the **conditional rate** each geometry implies.

**The tests whose verdicts are now under review.**

1. **The local mechanism check.** A tiny change in the high-b signal (±0.001 of the normalized signal) is applied, and the check asks whether A1 and A2 move in opposite directions in all 14 people, and whether the geometry parts carry that move.
2. **Nuisance attribution (step 3 of the decision record's plan).** Each voxel keeps its own packing-band weights, but its within-band rates are replaced by a shared **cross-arm reference**. The reference is learned from the other 12 people, both arms pooled, with both people of the pair being compared left out. A band counts as **unsupported** when the reference has too little weight there. The cutoffs are 0.01 (primary), 0.001 and 0.05. Unsupported weight is either kept at the voxel's own value (primary) or dropped, with the remaining bands renormalized. With six band schemes (band widths 0.01, 0.02 and 0.04, each with two edge positions), three cutoffs and two treatments, there are 36 settings. The frozen rule: if the cortical opposite count varies by more than 15 pairs across those 36 settings, the attribution is **unstable**, and the decision record's instruction is to "retract that mechanism".
3. **One-factor estimator changes (step 4).** Each changes one thing from the baseline V0:
   - V1 uses measured thermal noise plus a separate model-discrepancy term;
   - V2 lets the baseline signal float within about ±2.9 %;
   - V3 (the "Bretthorst" option) floats the baseline and averages over an unknown noise level;
   - V4 fits magnitude images with a Rician noise model.

   A change counts as a processing fix only if it leaves 45 or fewer pairs opposite, improves the response to a known change, and adds no false differences.
4. **Synthetic controls.** The dictionary's own signals with simulated noise, in synthetic regions of 1,024 voxels. They measure:
   - **recovery**: how often a true 60 ↔ 70 s⁻¹ step moves the regional median the right way;
   - **slope**: how far the median moves per 1 s⁻¹ of true change;
   - **geometry-shift false-gap rate**: how often two regions with the *same* true rate, one drawn from lower-packing and one from higher-packing geometries, differ by more than the arm's screening margin.

   Comparing A1 with A2 as acquisitions is justified only if recovery is at least 0.80 and the geometry-shift false-gap rate is at most 0.05, in both arms.

**Classes.** Class 1 results come from the frozen preregistered pipeline and can support decisions. Class 2 results are exploratory and can only suggest hypotheses.

**The review process.** A result that retracts a claim must pass two checks before the decision record changes.

- A **Stage 1 blind audit**. A fresh session sees only the preregistration, the code and the raw outputs, never the report, the decision record or the briefings. It writes its own verdicts and locks them (by file hash) *before* it reads the study's claims. Then it checks each claim.
- A **Stage 2 reconciliation**. A second session compares the audit with the report and the active plan, rules on each audit finding, and writes a *proposed* decision-record entry. Nothing in it takes effect until you accept it.

## 3. What we tested recently

**Since the last briefing.** You chose the default. Your instructions were entered in the decision record as a rulings block dated 2026-12-15:

- Stage B is accepted as executed.
- The 16 integrity failures in V4 are Class 2 only, with V4 recorded as invalid as computed: no checking-program change, no refit, no third deviation.
- Deviation 1, deviation 2 and the pause and resume are recorded as rulings.
- The outcome is a milestone, and no claim is adopted or retracted until a proposed entry is accepted.

The three review steps below then ran in that order.

### A. Stage 1 blind audit

**Why we ran it.** The study's verdicts would retract a claimed mechanism and answer the decision record's step 4.1 question. Before that happens, someone who has not seen the conclusions must re-derive them, so that an error in the study's own checking program, or wishful reading, cannot carry through.

**How it worked.**

- The auditor rebuilt the 74,613 candidates from the library arrays, recomputed the voxel posteriors in plain numerical code and re-derived the three-part split of the rate estimate.
- It rebuilt the cross-arm reference for every pair and drew its own synthetic regions with its own random numbers. That is why its control numbers differ from the study's by Monte Carlo noise.
- For V2 and V3 it only reproduced the project's fitter on 8 voxels, not an independent implementation.
- It checked the hashes of all 289 jobs, the library, the configuration and the run code, and re-ran the study's 36 tests (all pass).
- It could not open the subject data, which stays forbidden to auditors. The inputs' hashes are consistent across jobs but were not re-checked against the files.

**What came out.** Every Class 1 verdict reproduces:

| Verdict | Auditor's key numbers |
|---|---|
| Stage A gate: CONTINUE | replay errors ≤ 1.6 × 10⁻¹¹ s⁻¹; 76/91 on full masks, 79/91 on the sample |
| Local mechanism: SURVIVES | opposite-direction response in 14/14 people for every arm and sign; geometry parts carry it under all 6 band schemes |
| Step 3: UNSTABLE, so "retract that mechanism" | 0–79 of 91 across the 36 settings; primary 17/91; unsupported weight 0.37 % |
| Step 4: no variant qualifies | V0 / V1 / V2 / V3 leave 79 / 74 / 78 / 62 of 91 opposite |
| Acquisition comparison not justified | A1 geometry-shift false-gap rates 1.000 / 1.000 / 1.000 / 0.295 against the 0.05 limit |
| V4 is Class 2 | worst averaging-check value 0.2505 against 0.25 |
| Stage B integrity: FAIL (16) | all 16 failures are missing values (NaN) in V4, exactly where the magnitude baseline is zero |

Small differences from the study's report come from summary definitions or random draws. For example, A1's V3 false-gap rate is 0.295 here against the report's 0.290. The median unsupported weight is 0.37 % pooled over voxels, against 0.42 % as the study summarized it. No decision changes.

The auditor ranked its concerns:

1. **Medium.** The step 3 instability comes from **two corners of the grid**.
   - At cutoff 0.05, the narrower band schemes mark 94–100 % of the weight unsupported. "Keep own value" then simply restores the original fit (79), and "renormalize" collapses to 0–6.
   - The 0.01-wide bands at cutoff 0.01 with "keep own value" give 44 and 49.
   - Leave both corners out and the remaining settings give 12–17 of 91, a stable span of 5.
   - The auditor's reading: "retract" means the preregistered attribution is **not robust to its support and binning grid**. It is not evidence against geometry redistribution.
2. **Medium.** V4's exploratory status hinges on the third decimal place: 0.2505 against 0.25, on one shell of one person. A different reading of the rule (95th percentile of gaps over 95th percentile of noise) gives 0.156 and would pass. Even then V4 could not qualify: with the zero-baseline voxels removed, it leaves 74 of 91 opposite and adds false gaps in A2 (0.300 against 0.000).
3. **Medium, Class 2 only.** V4 takes a logarithm of a ratio with zero at zero-baseline voxels (1 to 72 per scan, the same voxels in both arms), and the runner saved the NaN without failing the job.
4. **Low.** Deviation 1 turned a gate from STOP to CONTINUE after the outcome was seen. The audit's recomputation confirms it was a defect in the checking program, not a replay failure, and you authorized it.
5. **Low, record-keeping.**
   - The runner's time cap resets at each launch. The external timer used for the resume left no record, but the total was only 4.04 h of 8 h.
   - Some summary definitions are not pinned down by the preregistration.
   - The preregistration's text for the validation-subject draw does not match the configuration that ran. The configuration is what ran.

**Blindness.** The auditor disclosed that its starting context showed a memory line and a commit subject that hinted at the V4 and integrity outcomes. It opened no forbidden file. Treat those two findings as not fully blind. Every other verdict had no outcome hint.

**Why it matters.** The audit removes the possibility that the step 3 and step 4 verdicts are artefacts of the study's own checking code. It also sharpens what the instability means. The decision rule tripped on settings where the shared reference has almost nothing to say about cortex, not on settings where it is well supported.

### B. Stage 2 reconciliation

**Why we ran it.** The decision record's step 4.1 text gives three branches:

1. pursue a processing fix if one removes the inversion without adding false differences;
2. retract the mechanism if the packing-band attribution is unstable;
3. keep the acquisition comparison only if the controls justify it.

Someone has to map the audited verdicts onto those branches and onto the rest of the plan, and decide how far the retraction reaches.

**How it worked.** The reconciler checked the audit's lock, ruled on each audit finding, traced every claim to its executed source, compared the result with earlier decision-record reasoning and the working notes, and wrote a proposed entry. It also recomputed the cortical grid, the variant counts, the V4 averaging check and the control decisions from the stored arrays, using the audit's functions without refitting.

**What came out.**

- **All three medium findings are sustained.**
  - The instability is real by the frozen rule, and its explanation does not redefine the gate.
  - V4 stays Class 2 under the rule as implemented, with no switch to the friendlier reading after the fact.
  - V4 is invalid as computed, with no exclusions or refit.
- **A post hoc breakdown, which casts no vote.** Dropping only the highest cutoff would *still* fail the rule (12–49, a span of 37). Only dropping both corners makes it pass. Choosing settings now, after seeing the counts, "would answer a different question".
- **Proposed decisions.**
  - Keep the inversion and the local high-b response.
  - **Retract the claim that packing-band redistribution robustly explains the between-person inversion.** Geometry redistribution remains plausible.
  - Pursue no tested processing change.
  - Withhold the acquisition comparison for these estimators.
  - V4 stays exploratory and invalid.
  - **Hold**, with no new work authorized.
- **One optional diagnostic is proposed, and not recommended for launch.** It would ask whether unsupported bands alone explain why the two treatments of unsupported weight disagree. For each pair and voxel, the gap between "keep own" and "renormalize" equals the unsupported fraction times the difference between the voxel's own rate there and the reference rate. That gives a hard bound on how far each regional median can move. The diagnostic reads stored arrays only, with no fitting and no new simulation, capped at one CPU-hour. It can show that the instability is a support artefact. It **cannot** restore the retracted claim, and it says nothing about which arm is biologically right.
- **For any successor study,** the reconciler asks for the loose definitions to be frozen and for elapsed run time to be saved with each job.

**Local re-execution.** In a separate session, the reconciler's calculation was re-run from the repository with no bytecode written. Every printed value matches the dossier and the proposed entry:

- variant counts 79, 74, 78 and 62;
- 16 affected V4 files;
- averaging check 0.250543 (0.155537 under the other reading);
- grid 0–79, primary 17, unsupported weight 0.367 %;
- A8-weight check 2, adverse control 10;
- V3 slopes, A1 0.259 → 0.206 and A2 0.068 → 0.183;
- 14/14 across all six schemes.

I confirmed that the dossier and proposed entry are unchanged since their own commit, and that the entry applies cleanly to the current decision record.

**Why it changes our thinking: what the retraction does and does not say.** Two things called "the mechanism" are easy to confuse.

- **The local response survives.** Brighten the high-b signal slightly in every voxel and the A1 estimate rises while the A2 estimate falls, in all 14 people, carried by a reshuffling of weight among geometries. That is reproducible and stays on record.
- **The between-person explanation is retracted.** Whether that same reshuffling explains *why A1 and A2 rank people differently* was tested by sharing a reference across arms. The answer depends on arbitrary settings. At the well-supported settings the inversion mostly disappears (12–17 of 91). At the poorly supported settings, the answer reflects only how missing information was handled.

The rule says that is not good enough to keep the claim, and the proposal follows the rule. Strictly, this proves that the preregistered attribution is not robust. It does not prove that geometry redistribution is wrong, and a low opposite count would not have shown which ordering is correct anyway. Separately, no estimator tested can be trusted to rank people regionally:

- A1 reads a pure packing difference as a rate gap (false-gap rate 0.295–1.000).
- A2 barely responds to a true change (slope 0.065–0.183 s⁻¹ per s⁻¹).

## 4. What is settled and what is still open

**Settled** (executed, Class 1, blind-audited, reconciled, re-executed):

- The cortical inversion holds on full masks (76/91) and on the working sample (79/91).
- A small high-b signal change moves A1 and A2 in opposite directions in 14/14 people, carried by geometry weighting under every band scheme.
- Uniform shell, baseline and all-shell offsets of the tested sizes do not reorder people.
- Under the frozen rule, the step 3 attribution is unstable (0–79 of 91 across 36 settings).
- No preregistered one-factor estimator change qualifies as a processing fix. The best, V3, leaves 62/91 opposite.
- No preregistered estimator's controls justify the A1-versus-A2 acquisition comparison.
- V4, the magnitude-data variant, is exploratory and invalid as computed.

**Still open**, with what would settle each:

- **Whether the instability is purely a support artefact.** The optional stored-array diagnostic would answer this narrowly. It cannot restore the claim.
- **Whether within-band geometry weighting carries the between-person inversion.** This would need a new preregistered test with one frozen external reference and fixed-rate controls.
- **Which ordering of people, if either, is right.** Prediction on new data (step 5) would be needed. It is not authorized, and these data cannot answer it.
- **Why some magnitude voxels are exactly zero, and what a valid magnitude fit would show.** This needs a read of the subject data or a new deviation.
- **Whether people's free-water fractions, motion or head position differ enough to matter.** Subject-level measurements would settle it.
- **The next item in the decision record's plan:** comparing designs at 192 diffusion-weighted volumes, with locked predictions for the held-out ds008771 data. It needs a new ruling.

## 5. Decisions needed from you

### 1. Accept the proposed decision-record entry? (the reconciliation's blocker)

**The question.** Should the decision record record the scoped §4.1 outcome and a Hold? The entry would keep the inversion and the local response, retract the claim that packing-band redistribution robustly explains the inversion, advance no processing change, withhold the acquisition comparison, keep V4 exploratory and invalid, and authorize no new work.

**Why this needs you.** Only you can change the decision record, and the entry retracts a claim. No further run is needed to decide. All preconditions for sign-off are met: the dossier and entry are committed untouched, the calculation was re-executed independently, and this briefing covers them.

**Context.**

| Item | Value |
|---|---|
| Class 1 discrepancies found by the blind audit | none |
| Step 3 grid, all 36 settings | 0–79 of 91 (rule: unstable if span > 15) |
| Without cutoff 0.05 only | 12–49 (still unstable) |
| Without both corners (post hoc) | 12–17 (would be stable) |
| Best processing change, V3 | 62 of 91 opposite (needs ≤ 45) |
| A1 geometry-shift false gaps, V0–V3 | 1.000 / 1.000 / 1.000 / 0.295 (limit 0.05) |
| Compute used, whole study | Stage A 3.06 h, Stage B 4.04 h; no new Monte Carlo; no ds008771 access |

**Options.**

| Choice | What it records | Main risk |
|---|---|---|
| **1. Accept as written** (`accept RDR update`) | The scoped retraction and Hold. The §4.1 question gets its answer | The wording "packing-band redistribution" could be misread (see below) |
| **2. Accept with a wording edit** | The same decisions, with the retracted claim named as "the preregistered packing-band nuisance attribution" | None of substance. The edited diff is shown again before it is applied |
| **3. Decline** | Nothing. The study stays unfolded | The §4.1 question stays unanswered, and the plan's next item rests on unrecorded conclusions |

**A wording point, my own observation.** In this study, sharing only the packing-band weights *left* most pairs opposite (66–75 of 91). What largely removed the inversion was sharing the geometry weighting *within* bands. The step 3 test the rule refers to keeps each voxel's packing-band weights and swaps the within-band reference, so "packing-band" names the construction of the test, not "packing carries the effect". The entry's next sentence, "Geometry redistribution remains plausible," already limits the reach. Option 2 only makes that explicit.

**Recommended default: option 1.** It follows the frozen rule, both review stages agree on its scope, and the re-execution matches. Choose **option 2** if the entry will be read by people outside the project, who might take "packing-band" to mean packing. Choose **option 3** only if you dispute the audit's findings. If left undecided, nothing changes: the study stays "not folded", and no work runs.

### 2. Authorize the optional support diagnostic?

**The question.** Should agents run the stored-array diagnostic from the reconciliation (up to one CPU-hour, no fitting, no new simulation) to test whether unsupported bands alone explain the instability?

**Why it needs you.** It is new analysis, and the proposed entry says Hold. The diagnostic's three exits are:

- support explains it: the switches occur only in poorly supported cases;
- support does not explain it: well-supported pairs still reverse between settings;
- ambiguous: stop.

None of the three restores the claim or changes a ranking.

**Recommended default: no.** Override only if you need to know, for planning a successor study, whether the attribution idea is worth re-preregistering with a frozen external reference. If left undecided, it does not run.

### 3. Restore the read-block on all subject data?

**The question.** The local agent-permission file still carries the uncommitted change that narrowed the read-block on all subject data to ds008771 only. Restoring it puts the CDMD data back behind the block.

**Why it needs you.** Changing those deny rules needs your approval. The study's CDMD access exception covered steps 1–4, and those are finished. **Recommended default: restore it** once you accept or decline the entry. Keep it only if you authorize decision 2 and want it to have the same access. The diagnostic itself reads stored outputs only, not subject data. If left undecided, the narrower block stays in place.

**Sign-off checklist** (send the lines you want):

- [ ] `accept RDR update` for the CDMD estimator audit v2. An agent shows the exact diff, and you reply `apply`.
- [ ] `accept RDR update` with the edit: name the retracted claim "the preregistered packing-band nuisance attribution".
- [ ] `record PI ruling: authorize the stored-array support diagnostic of the CDMD audit v2 step 3 (≤ 1 CPU-hour, stored arrays only, no fitting, no new MC, frozen schemes and cutoffs).`
- [ ] `restore the subject-data read-block` (an agent reverts the uncommitted permission-file change and shows the result).

## 6. What the agents will do next

**Under the defaults (decision 1 accepted, decision 2 declined, decision 3 restored):**

1. The sign-off workflow shows you the exact change to the decision record: the proposed entry with its status changed to accepted, plus a short rulings block that resolves the blocker. It waits for your `apply`.
2. After `apply`, it makes exactly that edit and updates the project-state summary that agents read first and the agents' memory. It marks the study as folded into the decision record. Whether the study is safe to archive needs a separate housekeeping sweep.
3. It commits locally on the current branch and prints the merge command for you to run. It does not push.
4. The project then **holds**. The next item in the plan, the design comparison at 192 volumes with locked ds008771 predictions, starts only on a new ruling.

**If you ask for edits,** the diff is redrafted and shown again in full before anything is applied. **If you decline,** nothing changes, and the study's status records that you declined.

**Forbidden without explicit approval, under every option:**

- refitting or rerunning any part of the study;
- re-running step 3 with settings chosen after seeing these counts;
- new Monte Carlo simulation;
- reading or fitting ds008771;
- reading subject data to trace the zero magnitude voxels;
- enabling the 0.015 trust floor (a signal threshold in the code that would discard every A1 and A2 diffusion measurement);
- choosing widths, masks or priors by agreement with the human data;
- step 5 predictions;
- testing the earlier call-or-refuse decision rules on simulated steps;
- human protocol recommendations;
- editing the decision record without your `apply`;
- pushing or merging.

## 7. Sources and receipts

Paths are relative to `pi_briefs/`. Citation keys:

- **AU:n**: line n of the blind audit report, [cdmd_estimator_audit_v2_blind_audit.md](../analysis/reconciliation/audits/cdmd_estimator_audit_v2_blind_2026-12/cdmd_estimator_audit_v2_blind_audit.md).
- **O:n**: line n of its locked verifier log, [verify_output.txt](../analysis/reconciliation/audits/cdmd_estimator_audit_v2_blind_2026-12/verify_output.txt).
- **C2:n**: line n of [step2_claim_checks_output.txt](../analysis/reconciliation/audits/cdmd_estimator_audit_v2_blind_2026-12/step2_claim_checks_output.txt).
- **DS:n**: line n of the reconciliation dossier, [reconciliation_dossier.md](../analysis/reconciliation/audits/cdmd_estimator_audit_v2_reconciliation_2026-12/reconciliation_dossier.md).
- **RX**: the re-execution output, [verify_reconciliation_output.txt](../analysis/reconciliation/audits/cdmd_estimator_audit_v2_reconciliation_2026-12/verify_reconciliation_output.txt).
- **R:n**: line n of [../research_decision_record.md](../research_decision_record.md).

**Method.** This briefing is not an audit. I read the two review reports, the dossier, the proposed entry and the re-execution output, and checked every number above against O, C2 and RX.

- `git log` and `git diff 1c41183` show that the dossier and entry have one commit and no later change.
- `git apply --check` on [proposed_rdr_patch.diff](../analysis/reconciliation/audits/cdmd_estimator_audit_v2_reconciliation_2026-12/proposed_rdr_patch.diff) succeeds against the current decision record.
- The breakdown by corner is from RX lines 4–9 and AU:194–205.
- I did not re-run any calculation; RX is the committed re-execution (commit `ba98933`).

**Section by section.**

- **Section 1.** AU:3–23; DS:5–10; RX; patch.
- **Section 2.**
  - Study design, as in [2026-12-15_PI_BRIEFING_2.md](2026-12-15_PI_BRIEFING_2.md) §2.
  - Step 3 design: [prereg.md](../analysis/2026-12-14_cdmd_estimator_audit_v2/prereg.md) lines 142–160.
  - Stage B rules: prereg lines 255–278.
  - Review process: [milestone_reconciliation.md](../docs/agent_workflows/milestone_reconciliation.md).
- **Section 3, since the last briefing.** R:371–380.
- **3A.**
  - Scope and blindness: AU:25–61.
  - Integrity and tests: AU:63–84, O:55.
  - Verdict table: AU:86–120.
  - Replay and sampling: O:65–70.
  - Mechanism: O:89–97.
  - Gate: O:119.
  - Step 3: O:145–185.
  - Variants: O:191–194.
  - Controls: O:204–243.
  - Averaging check: O:62.
  - NaN cause: O:189–190.
  - Definition differences: AU:122–180 (claims 12, 17, 19).
  - Issues: AU:192–237.
  - V4 with zero-baseline voxels excluded: C2:66–72; A2 V4 false gap: O:224.
- **3B.**
  - Rulings on findings: DS:12–24.
  - Post hoc breakdown: DS:44.
  - Claim table: DS:26–42.
  - Options and Hold: DS:111–121.
  - Optional diagnostic: DS:123–133.
  - Blocker: DS:139.
  - Proposed entry: [proposed_rdr_patch.diff](../analysis/reconciliation/audits/cdmd_estimator_audit_v2_reconciliation_2026-12/proposed_rdr_patch.diff).
  - Re-execution: RX (all lines).
  - After-Stage-2 preconditions: milestone_reconciliation.md, "After Stage 2".
- **Section 4.** As above. Plan's next item: R:172 onward. Step 4.1 decision text: R:170. Ledger row: R:271.
- **Section 5.**
  - Sign-off route: [pi_signoff_and_sync.md](../docs/agent_workflows/pi_signoff_and_sync.md), Mode B and the confirmation gate.
  - Band-only sharing 66–75: O:145 (A8 band-level).
  - Cost: [REPORT.md](../analysis/2026-12-14_cdmd_estimator_audit_v2/REPORT.md), confirmed by AU claim 31.
  - Permission file: working-tree diff of `.claude/settings.json` (restore with `git checkout -- .claude/settings.json`).
  - CDMD access exception: [../AGENTS.md](../AGENTS.md), project state.
- **Section 6.**
  - Study fold status: [STATUS.md](../analysis/2026-12-14_cdmd_estimator_audit_v2/STATUS.md) lines 42–43.
  - Limits: R:371–380 and [../AGENTS.md](../AGENTS.md).
