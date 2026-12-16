# The voxel-level estimator audit stopped on a checking-program tolerance. Fix it and continue?

## 1. Bottom line

- The voxel-level estimator audit on the human CDMD data (the MGH Connectome Diffusion Microstructure Dataset) ran its first stage, Stage A, in 3.06 hours. Stage A was the replay of the stored fits plus the first signal perturbations. It then stopped on a technical gate failure, labelled STOP-T, before the second stage (Stage B) started.
- All 12 failures come from one identity check in the study's checking program. That check demands an absolute agreement of 10⁻⁹ on a fitted cell density of about a million. The worst actual differences are 3 × 10⁻¹³ s⁻¹ in the rate and 4 × 10⁻¹⁵ relative in density, volume and packing. No regional median changed. Every job meets the replay tolerances written in the preregistration. Every other gate criterion passed.
- The biggest change in thinking is this. The voxel-level fits reproduce the opposite-sign high-b response of the earlier regional shortcut in 14 of 14 people. But the geometry part of that response is weight moving among geometries with nearly the same packing. It is not a shift in packing itself. No uniform calibration error tried here undoes the 76/91 inversion.
- This is an **operational check-in** inside your accepted 2026-12-14 ruling, not a milestone. Nothing is adopted or retracted yet.
- **Decision waiting on you (go / no-go):** either authorize a logged correction of that one check to the preregistered tolerances, re-check Stage A from the saved outputs with no refitting, and run Stage B if the regenerated gate says continue (about 6 hours, 8-hour cap). Or close the study at Stage A, leaving steps 3 and 4 unanswered.

## 2. How the current tests work

This study uses human data, not the Block 1 simulation framework, so the primer is written in full.

**The human puzzle being audited.** The CDMD provides phase-corrected real-valued diffusion data for 14 people. Seven of them were rescanned the same day. Two three-shell subsets of the same acquisition were fitted with the MADI dictionary.

- **A1** uses a 19 ms pulse separation at b = 2400, 4750 and 6000 s/mm², with 64 directions each.
- **A2** uses a 49 ms separation at b = 2300, 4250 and 6750 s/mm², with 32, 64 and 64 directions.

The endpoint is the median, across a region's voxels, of each voxel's posterior-mean outward exchange rate (written k_io, in inverse seconds). Among the 91 possible pairs of the 14 people, A1 and A2 put 76 in opposite order. Rescans keep each arm's order (1 of 21 pairs flips) while the cross-arm reversal persists. That combination is why noise alone is a poor explanation.

**The estimator being audited** is called V0 here, the saved baseline. For each voxel it compares the three direction-averaged, baseline-normalized shell signals with every candidate in the refined dictionary: 1,463 cell geometries × 51 rates = 74,613 candidates. It uses a Gaussian likelihood of fixed width 0.010934 in normalized-signal units, a fixed baseline, and the quadrature prior. The intracellular volume fraction (packing, written v_i) is limited to 0.40–0.99, with no free-water component. A 0.015 "trust floor" would discard every A1 and A2 diffusion column, so it is kept off. The software counted and confirmed zero calls to it.

**What a "mechanism" means here.** An earlier shortcut fitted each person's three regional median signals instead of fitting voxels. In that shortcut, adding 0.001 to the highest-b normalized signal raised A1's rate by 1.26 to 1.36 s⁻¹ and lowered A2's by 0.54 to 0.74 s⁻¹ across the 14 first visits. Most of the effect came from posterior weight shifting between geometries, with an opposite sign in the two arms. This audit asks whether that "geometry redistribution" story survives real voxel-by-voxel fitting and median aggregation.

**How the rate change is split into parts.** For one voxel, the estimate can be written as three nested ingredients:

1. **Between-band (P).** How much posterior weight falls in each packing band. A band is a slice of v_i 0.02 wide; widths 0.01 and 0.04, each with shifted edges, are sensitivity checks, giving six schemes.
2. **Within-band (π).** How the weight is shared among geometries inside a band. These are cells with nearly the same packing but different size and density.
3. **Conditional rate (μ).** The rate each geometry implies.

After a perturbation, each ingredient is swapped from "before" to "after" one at a time. The result is averaged over all six swap orders, which is a Shapley allocation. The allocation is applied to the regional median, so the three parts add exactly to the change in the median.

**Interventions.** Signal changes applied to every voxel of every person, on the normalized signal (signal divided by baseline):

- an additive ±0.001 on the highest-b shell;
- a ±1% change of that shell;
- a ±1% change of the shared baseline, which moves all three shells together.

**Output classes.** "Class 1" results come from the frozen preregistered pipeline and can support decisions. "Class 2" results are exploratory and can only suggest hypotheses.

**Two-stage gate.** After Stage A, the checking program writes a gate decision:

- **Technical stop (STOP-T)** on any integrity, sampling or validation failure, or if Stage B would exceed its 8-hour cap.
- **Scientific stop (STOP-S)** if any uniform intervention leaves 45 or fewer of the 91 pairs opposite. That would be a sign that a simple calibration error could explain the inversion.
- **Continue** otherwise.

Stage B holds the nuisance attribution (step 3), the one-factor estimator variants (step 4), the control regions, the repeats and the mask erosion.

**Units.** Rates are in s⁻¹. The repeat-based "margins" are 2.34 s⁻¹ (A1) and 2.86 s⁻¹ (A2). They are 1.96 × √2 times the rescan error scale and serve as the screening threshold for calling two people different. Noise is quoted as a fraction of the baseline signal.

## 3. What we tested recently

**Since the last briefing.** You ruled Hold on Block 1. The ds008771 metadata-only audit finished and was closed, adopting Uhl's Figure 5C Corner subset of 274 directions. You then authorized steps 1–4 of the estimator audit on existing CDMD data only. A first scaffold was abandoned before launch. Its packing bands contradicted the decision record's binning, and its voxel sets disagreed between configuration and preregistration. The replacement (v2) was approved, and Stage A ran from it.

### A. Does the saved estimator reproduce, and does the 4,096-voxel shortcut match full masks?

**Why we ran it.** Every later number depends on the replay being exact. The perturbation work also uses a 4,096-voxel spatially stratified subsample to save time. That subsample must not bias the endpoint.

**How it worked.** All 21 scans (14 first visits, 7 rescans) were refitted in both arms on full masks for cortex, caudate, putamen and cerebellar cortex. Each voxel was compared with the stored posterior means. The regional medians were compared with the stored tables. Nested subsamples of 256, 1,024 and 4,096 voxels were compared with the full cortex.

**What came out (Class 1).**

- The largest voxel rate difference from the stored fit was 1.56 × 10⁻¹¹ s⁻¹.
- All 112 first-visit and 112 rescan table rows matched within 5 × 10⁻⁵ s⁻¹.
- The only shell-count deviation was the known one: one rescan has 60 instead of 64 directions at b = 6000.
- Opposite pairs (A1 versus A2, first visits): cortex **76/91** (reproduced), caudate 73/91, putamen 51/91, cerebellar cortex 52/91.
- Cortical repeat margins reproduced at 2.342 and 2.857 s⁻¹. Without the deviating rescan they are 2.521 and 2.838 s⁻¹.
- At 4,096 voxels, the largest gap between subsample and full-cortex median was 0.687 s⁻¹ (limit 1.0). The opposite count was 79 versus 76 (limit ±5), so this passed. At 256 voxels the values were 2.772 s⁻¹ and 62 pairs. At 1,024 voxels they were 1.225 s⁻¹ and 71 pairs. Smaller subsamples would not have been safe.

**Why it matters.** The human inversion is a property of the stored estimator applied to these data, reproduced to numerical precision. It is not a bookkeeping artefact. The 4,096 subsample is adequate for the endpoint, but it moves the opposite count by 3 pairs. That is why the decisive high-b responses were also fitted on full masks.

### B. Do uniform signal errors move A1 and A2 in opposite directions, and could they explain the inversion?

**Why we ran it.** If a small calibration error at high b pushes the two arms' rates in opposite directions, it could in principle create the inversion. This is the decision record's "calibration redirect" scenario.

**How it worked.** Each of the six interventions was applied to every voxel of all 14 first visits. The regional cortical median was refitted. The signed change in that median was recorded per person, never as a median of derivatives. The opposite-pair count was then recomputed.

**What came out (Class 1).**

| Intervention (all voxels, all 14 people) | A1 change, s⁻¹ | A2 change, s⁻¹ | Opposite pairs after |
|---|---|---|---:|
| +0.001 on the highest-b shell (full masks) | +0.86 to +1.13 | −0.50 to −0.64 | 76 |
| −0.001 on the highest-b shell (full masks) | −0.85 to −1.15 | +0.51 to +0.64 | 77 |
| +1% / −1% of the highest-b shell (4,096 voxels) | +0.43 to +0.59 / −0.43 to −0.62 | −0.18 to −0.28 / +0.16 to +0.27 | 78 / 79 |
| +1% / −1% of the baseline (4,096 voxels) | +0.28 to +0.50 / −0.32 to −0.52 | −0.08 to −0.28 / +0.09 to +0.24 | 76 / 78 |

The direction was the same in all 14 people for every row. A brighter high-b echo raises A1's rate and lowers A2's.

**Why it changes our thinking.** The opposite-sign response that the regional shortcut predicted is real at the voxel level. It is somewhat smaller in A1: +0.86 to +1.13 s⁻¹ here, against the shortcut's +1.26 to +1.36. But a uniform error moves everyone together. So the ordering of people barely changes: the opposite count stays at 76–79, far above the 45-pair stop line. This rules out only one thing: a uniform calibration offset of these sizes as an explanation. It says nothing yet about errors that differ between people. Those are the subject of steps 3 and 4.

### C. Where does the response come from: rate, packing, or geometry within a packing?

**Why we ran it.** The shortcut attributed the response to "geometry". The decision record asks specifically whether that means packing (between-band, P) or rearrangement at fixed packing (within-band, π).

**How it worked.** The Shapley split described in Section 2 was run on the 4,096-voxel subsample, for every person, arm and intervention, under all six band schemes. The program independently checked that the parts add up exactly.

**What came out (Class 1).** For +0.001 at high b, with 0.02-wide bands:

| Arm | Total change | Between-band P | Within-band π | Conditional rate μ | Shortcut: between / within geometry |
|---|---:|---:|---:|---:|---|
| A1 | +1.048 | −0.232 | +1.407 | −0.124 | +1.44 / −0.11 |
| A2 | −0.609 | −0.108 | −0.394 | −0.111 | −0.60 / −0.11 |

- Across all six schemes, both arms and both signs, geometry (P + π) had the sign of the total change and outweighed the rate term in 14/14 people. The preregistered label is **SURVIVES**: sign test passed on full masks, and geometry dominance held in 6/6 schemes.
- The π term barely depends on band width or edge placement. For A1 it ranges from +1.375 to +1.411.
- Packing-band weight overlap before and after the change is at least 0.991, so almost no weight crosses bands.
- In A1 the between-band term opposes the total at every band width.
- The difference between "change in the median" and "median of the voxel changes" is small, at most 0.23 s⁻¹ in magnitude.
- The baseline perturbation behaves differently. In A1 it acts through the rate term, with geometry opposing the total in 0/14 people. In A2 it acts through geometry, and the rate term partly cancels it.

**Why it changes our thinking.** The mechanism survives as geometry redistribution. But that redistribution happens among geometries of almost identical packing: in effect, a trade between cell size and cell density. It is **not** the packing shift the earlier framing emphasized. This is an estimator property. The decision record warns that the physical reading of the within-band term is approximate until it is checked on an independent constant-packing transect.

### D. Does the estimator recover a known change, and does packing alone fake one? (dictionary controls, V0 only)

**Why we ran it.** It is an internal sanity check that the estimator responds to a true rate change and resists false ones. It uses the dictionary's own signals with simulated noise, not new physics.

**How it worked.**

- First, the decision record's earlier noiseless table was reproduced. That table ran 369 original geometries through four rate steps.
- Then synthetic "regions" were built. Each had 1,024 voxels drawn from the dictionary with per-direction thermal noise. There were 400 regions per metric.
- **True step.** The same region at 60 and then 70 s⁻¹, and in reverse.
- **Random false gap.** Two different random regions at the same rate.
- **Packing false gap.** A region drawn from the lower-packing half against one from the higher-packing half, at the same rate.
- A false gap counts when the medians differ by more than the arm's margin.

**What came out (internal estimator validation only).**

- The earlier noiseless table was reproduced exactly, 8 of 8 rows.

| | A1 | A2 |
|---|---:|---:|
| Correct sign on 60→70 and 70→60 | 1.000 | 1.000 |
| Change in regional median per 10 s⁻¹ true step | about 2.6 s⁻¹ (slope 0.262/0.264) | about 0.7 s⁻¹ (0.068/0.070) |
| Random false-gap rate | 0.018 | 0.000 |
| Packing false-gap rate (median shift) | **0.998** (−5.57 s⁻¹) | 0.000 (+0.20 s⁻¹) |
| Single-voxel median step / correct sign | +1.96 / 0.665 | +2.38 / 0.733 |

**Why it matters.** In A1, a packing difference at constant rate produces an apparent gap of about −5.6 s⁻¹. That is roughly twice the 2.6 s⁻¹ response to a true 10 s⁻¹ change, and it exceeds the margin almost always. In A2, packing fakes nothing, but a true 10 s⁻¹ change moves the regional median by only about 0.7 s⁻¹, well under A2's 2.86 s⁻¹ margin.

The study's own report reads this as the slope being "strongly shrunk toward the prior". The outputs do not establish that cause. In A2 the typical single voxel moves +2.38 s⁻¹, so most of the attenuation appears at the regional median, for reasons not yet examined.

These are same-dictionary checks with no independent physics. They do not select an arm. One preregistered Stage B criterion requires a geometry-shift false-gap rate of at most 0.05 in both arms. V0's A1 value of 0.998 already sits far outside it, so V0 would meet that criterion only if Stage B gave a different value. That is my reading, not a gate result.

### E. Noise calibration and the magnitude-data comparison

**Why we ran it.** Step 4 will compare estimators that use a measured thermal noise level. It will also compare real-valued data with magnitude data, where noise adds a positive floor (Rician noise). The second comparison is decisive only if averaging magnitude signals over directions is well approximated by the model.

**How it worked.** Thermal noise was estimated in each of the 21 scans from differences between successive unweighted volumes. That avoids the background, which is almost entirely exact zeros in real-valued data. For two prospectively drawn subjects, the error from averaging magnitude signals over directions was bounded with a second-order expansion. The bound was expressed as a fraction of the shell-mean noise.

**What came out (Class 1).**

- Single-volume thermal noise was 0.025–0.038 of the baseline in cortex.
- Total scan-to-scan baseline noise, which includes physiological fluctuation, was 0.043–0.063. The ratio between them is 0.51–0.70.
- The preregistered averaging bound required every shell in both test subjects to stay at or below 0.25 of the shell-mean noise. One shell, A1 at b = 6000 in one subject, came out at **0.251**.
- The magnitude-versus-real comparison therefore became **Class 2**, by the frozen rule, even though the pre-launch test subject had passed comfortably (0.02–0.16).

**Why it matters.** In Stage B, that comparison will run and be reported, but it cannot trigger a recommendation to change processing.

### F. Why the gate stopped

**Why it stopped.** One integrity check compares the "before" state of each full-cortex perturbation job with the replay of the same voxels. It requires all four fitted outputs to agree within 10⁻⁹ in absolute terms. The four outputs are rate, density, volume and packing. Density is of the order of 10⁶ cells per microlitre. A 10⁻⁹ absolute demand on it is therefore a 10⁻¹⁵ relative demand, which is at the limit of double-precision arithmetic.

**How it was diagnosed.** A read-only diagnostic was added after the gate and is logged as a post-hoc addition. It reads only the saved outputs. I re-ran it, and it reproduced its saved output exactly.

**What came out.**

- 12 of 28 full-cortex jobs fail that check. These are both arms of 6 people.
- In each failing job only 1–3 voxels differ, all at the end of the job's voxel list.
- Worst differences: rate 3.0 × 10⁻¹³ s⁻¹, density 9.3 × 10⁻⁹ absolute (3.5 × 10⁻¹⁵ relative), volume and packing at most 4.1 × 10⁻¹⁵ relative.
- No regional median changed.
- 0 of 28 jobs fail the preregistered replay tolerances: rate 10⁻⁶ s⁻¹ absolute, density and volume 10⁻⁹ relative, packing 10⁻⁹ absolute.

The study's report attributes the differences to the final partial batch of 512 voxels. That explanation is incomplete. Several passing jobs also end in a partial batch and show exactly zero difference. The root cause is untraced, but it does not affect any reported number.

**Other gate results.**

| Check | Result | Limit |
|---|---|---|
| Subsample median gap | passed, 0.687 s⁻¹ | 1.0 s⁻¹ |
| Subsample opposite-count gap | passed, 3 pairs | 5 pairs |
| Full-mask validation: median difference in response | 0.023 s⁻¹ | 0.10 s⁻¹ |
| Full-mask validation: maximum difference in response | 0.130 s⁻¹ | none set |
| Full-mask validation: sign agreement | 14/14 | — |
| Scientific stop | not triggered, lowest count 76 | 45 pairs |
| Projected Stage B time | 5.99 h (up from the pre-launch 4.5 h) | 8 h cap |

**Cost.** Stage A took 11,023 s against a 4.5-hour cap. Replays took 3,107 s and the full-cortex jobs took 4,240 + 1,632 s. Peak memory was 2.2 GB and outputs total 843 MB.

## 4. What is settled and what is still open

**Settled.** These are executed Class 1 results, recomputed by the study's independent checking program and spot-checked for this briefing. They are not yet blind-audited.

- The stored voxel fits, regional medians, 76/91 cortical inversion and repeat margins reproduce to numerical precision.
- A 4,096-voxel subsample reproduces full-cortex responses closely. Smaller subsamples do not.
- Uniform high-b and baseline errors move A1 and A2 in opposite directions in 14/14 people but leave 76–79 of 91 pairs opposite. A uniform calibration offset of these sizes does not explain the inversion.
- Under the preregistered criteria the geometry mechanism SURVIVES. It is carried by within-band rearrangement, not by between-band packing shifts, in every band scheme.
- The magnitude comparison is exploratory (Class 2) by the frozen rule.
- All 12 gate failures are double-precision differences that fail no preregistered tolerance.

**Still open**, with what would settle each:

- **Whether nuisance attribution is stable.** Step 3, the cross-arm reference across 6 schemes × 3 cutoffs × 2 treatments, settles it.
- **Whether any estimator change removes the inversion, improves known-change recovery and adds no fixed-rate errors.** Step 4 variants with matched controls settle it.
- **Whether the within-band term has a physical meaning, such as size against density at fixed packing.** An independently checked constant-packing transect would settle it.
- **Why a true step moves the A2 regional median so little, when single voxels move more.** A targeted aggregation analysis would settle it. None is scheduled.
- **Whether the pattern holds in control regions and rescans under perturbation.** Stage B settles it.
- **Whether any of this explains the human inversion biologically or predicts new data.** Step 5 prediction, which is not authorized, would be needed.

## 5. Decision needed from you

### 1. Correct the checking-program tolerance and continue to Stage B, or close at Stage A?

**The question.** Should the agents replace the over-strict identity check with the preregistration's own per-output tolerances, re-check Stage A from saved outputs, and proceed to Stage B if the gate then reads continue?

**Why this needs your judgment.** The preregistration says a technical stop means "halt; report; no Stage B". Changing a check after Stage A results are visible is a deviation from the frozen plan, however harmless, so only you can authorize it. No further run can settle that.

**Context.**

| Item | Value |
|---|---|
| Failing check | "Before" state equals replay, 12 of 28 full-cortex jobs |
| Worst rate difference | 3.0 × 10⁻¹³ s⁻¹ (preregistered tolerance 10⁻⁶) |
| Worst density relative difference | 3.5 × 10⁻¹⁵ (tolerance 10⁻⁹) |
| Regional medians changed | none |
| Every other gate criterion | passed |
| Projected Stage B time | 5.99 h (cap 8 h), local compute only, zero new simulations |

**Safeguards.**

- The replacement tolerances were written into the preregistration before launch.
- The fingerprint that binds the saved Stage A outputs covers the fitting code, not the checking program. So the correction does not invalidate those outputs, and no refitting is needed.
- The same over-strict comparison also guards the Stage B perturbation jobs. Correcting only the Stage A location would leave Stage B exposed to the same false stop.
- The study's own differences would also pass a stricter fix (10⁻⁹ relative on density and volume, 10⁻⁹ absolute on rate and packing). So the choice between those two fixes does not affect Stage A.

**Options.**

| Choice | What it enables | Main risk |
|---|---|---|
| **1. Go.** Log the deviation, correct both comparisons, re-check Stage A. Run Stage B automatically if the gate reads continue, then stop for review and briefing. | Steps 3 and 4 get answered, which the §4.1 decision (pursue a processing change, retract the mechanism, or keep the acquisition comparison) requires. | A post-outcome change to a gate check. It is mitigated because the change cannot move any scientific number. |
| **2. Go in two steps.** As option 1, but stop after the re-check and report the regenerated gate before Stage B. | You see the corrected gate first. | One extra round trip and no added information, since every other criterion already passed. |
| **3. No-go.** Close at Stage A. | Stage A results stand as recorded. | The §4.1 decision cannot be made. Nuisance attribution and estimator variants stay unanswered. |

**Recommended default: option 1.** The failure is a defect in how one check was written, not in the data or fits. Every scientific criterion passed, and Stage B stays inside your existing authorization and caps. This is my judgment.

**Override conditions.**

- Choose **option 2** if you want to see the corrected gate before committing 6 hours of local compute.
- Choose **option 3** if you consider any post-outcome change to a gate check unacceptable in principle, or if the §4.1 decision is no longer a priority.

**If left undecided.** Nothing runs. The study stays halted at Stage A, active and unfolded into the decision record.

**Sign-off checklist** (copy one line):

- [ ] `record PI ruling: authorize the logged verifier deviation (prereg §3 per-output replay tolerances at both reference-vs-replay checks), re-verify Stage A from existing outputs without refitting, and run Stage B under the frozen plan if the gate reads CONTINUE; stop for review and briefing after Stage B.`
- [ ] `record PI ruling: authorize the logged verifier deviation and re-verify Stage A only; stop and report the regenerated gate before any Stage B run.`
- [ ] `record PI ruling: close the CDMD estimator audit at Stage A; Steps 3–4 stay unanswered; no Stage B.`

## 6. What the agents will do next

**Under option 1:**

1. Record your ruling through the sign-off workflow.
2. Write a timestamped deviation entry.
3. Change only the two comparisons in the checking program.
4. Run the study's unit and tamper tests.
5. Re-check Stage A from saved outputs. This regenerates the gate. The original technical-stop gate stays in version history.

The exit branches are:

- **The gate reads continue.** Stage B runs: cortex extra perturbations, control regions, rescans, step 3, step 4 variants with matched controls, the cerebrospinal-fluid (CSF) mixture tests and mask erosion. It is capped at 8 hours. The agents then check, report and brief you.
- **The gate shows any other technical failure.** The study halts and is reported.

Stage B results would decide the §4.1 question, which is to adopt a processing change or retract a mechanism. That is a milestone. Before the decision record changes, it would go through a blind audit and reconciliation.

**Under option 2:** steps 1–5 above, then stop and report.

**Under option 3:** record closure and update the study status. Nothing runs.

**Forbidden without explicit approval, under every option:**

- refitting or rerunning Stage A;
- editing the preregistration or configuration;
- any new Monte Carlo simulation;
- reading or fitting ds008771;
- enabling the 0.015 trust floor;
- choosing widths, masks or priors by human agreement;
- step 5 predictions;
- human protocol recommendations;
- direct edits to the decision record.

**Housekeeping note.** The local agent-permission file has an uncommitted change. It narrows the read-block on all subject data to ds008771 only. The project's standing rule still permits only read-only access to the CDMD folder under this ruling. You may want that file restored once this study ends.

## 7. Sources and receipts

Paths are relative to `pi_briefs/`. `V:n` = line n of [verify_cdmd_audit_v2_stageA_output.txt](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2_stageA_output.txt); `D:n` = line n of [diagnose_stopT_reference_state_output.txt](../analysis/2026-12-14_cdmd_estimator_audit_v2/diagnose_stopT_reference_state_output.txt).

- **Sections 1, 5, 6.** Authority: [../research_decision_record.md](../research_decision_record.md), lines 357–369 (ruling), 158–170 (§4.1 steps and decision), 269–271 (§6 rows). Gate rules and stop wording: [prereg.md](../analysis/2026-12-14_cdmd_estimator_audit_v2/prereg.md), §7 (lines 216–278); replay tolerances §3 (lines 84–88); caps §8. Gate file: [stage_A_gate.json](../analysis/2026-12-14_cdmd_estimator_audit_v2/gate/stage_A_gate.json). Proposed fix: [DEVIATIONS.md](../analysis/2026-12-14_cdmd_estimator_audit_v2/DEVIATIONS.md). Failing comparisons: [verify_cdmd_audit_v2.py](../analysis/2026-12-14_cdmd_estimator_audit_v2/verify_cdmd_audit_v2.py), lines 471 and 583; gate logic 806–826. Code fingerprint excludes the verifier: [src/core.py](../analysis/2026-12-14_cdmd_estimator_audit_v2/src/core.py), line 31; Stage B gate enforcement [run_stage.py](../analysis/2026-12-14_cdmd_estimator_audit_v2/run_stage.py), lines 499–510. Routing: [../docs/agent_workflows/milestone_reconciliation.md](../docs/agent_workflows/milestone_reconciliation.md), "When to use this workflow". State: [../AGENTS.md](../AGENTS.md). Previous briefing: [2026-12-14_PI_BRIEFING_2.md](2026-12-14_PI_BRIEFING_2.md). Approval `approved, run` and Stage A commit: [STATUS.md](../analysis/2026-12-14_cdmd_estimator_audit_v2/STATUS.md) and commit 9553301 (not recorded in the decision record, as a launch approval).
- **Section 2.** Human data and endpoint: decision record lines 20–77; proxy lines 120–137; bands lines 145–154. Estimator and inputs: prereg §1; candidates V:7 (1,463 × 51). Classes: [MANIFEST.md](../analysis/2026-12-14_cdmd_estimator_audit_v2/MANIFEST.md). Attribution: prereg §4.
- **Section 3 (since last briefing).** Decision record lines 344–369; v1 abandonment: [../analysis/2026-12-14_cdmd_estimator_audit/STATUS.md](../analysis/2026-12-14_cdmd_estimator_audit/STATUS.md); prereg §9.
- **3A.** V:49–65, V:91–94. 76/91 and repeat shifts re-derived for this briefing from the per-scan medians V:67–88 (76 of 91 pairs; shifts +0.832 / −1.283).
- **3B.** V:99–116 (prefix), V:178–249 (full masks), V:253, 256, 278. Shortcut comparison: decision record lines 124–127.
- **3C.** V:119–162, V:277; prereg §7 "Mechanism classification".
- **3D.** V:260–275; metric definitions verify script lines 621–654 (1,024 voxels, 400 regions from config). "Shrunk toward the prior" is REPORT's interpretation, not established. Acquisition criterion: prereg lines 271–274.
- **3E.** V:11–46; prereg line 180.
- **3F.** V:165–176, 250–257, 278–283; D:2–37. Diagnostic re-run for this briefing: output identical to the saved file. Partial-batch check: passing jobs (for example 66,632 and 68,860 voxels) are not multiples of 512 yet show zero difference (D:10, D:2). Batch size 512: src/core.py line 308. Cost: [run_log_stageA.txt](../analysis/2026-12-14_cdmd_estimator_audit_v2/run_log_stageA.txt), lines 708–709 (per-part sums recomputed from the log); raw size 843 MB measured.
- **Section 4.** As above.
- **Claims checked, not used as sources.** [REPORT.md](../analysis/2026-12-14_cdmd_estimator_audit_v2/REPORT.md) and [STATUS.md](../analysis/2026-12-14_cdmd_estimator_audit_v2/STATUS.md). All of their numbers matched V or D lines or the run log. There are three qualifications. The partial-batch explanation is incomplete (above). The A2 slope attenuation cause is asserted, not shown. The drift range "~2–4e-5" is actually 1.50–3.83 × 10⁻⁵ (V:120–146).
- **Method.** This is not a blind audit. The verifier was not re-run, because it rewrites the gate file. All numbers come from its saved output, the read-only diagnostic (re-run, identical) and the run log. No subject data or raw outputs were read beyond what the diagnostic reads.
- **Housekeeping note.** `.claude/settings.json` working-tree diff versus HEAD.
