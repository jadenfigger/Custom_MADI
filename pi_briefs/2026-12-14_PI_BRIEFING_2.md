# Did a second, independent run of the exchange simulation agree with the first?

## 1. Bottom line

- The independent repeat of the Block 1 benchmark finished at the approved 18-batch cap in 142.08 seconds, with no retries and no review flag. Replaying the saved outputs from disk reproduced every recorded check.
- The biggest change is that we now have two runs of the same design with different random cell layouts and walker paths. Between the two runs, the simulated signals differ by up to 0.0136 of the unweighted signal. That is the same order as the composition and rate contrasts the eventual test must separate.
- Two runs cannot estimate repeatability or numerical convergence. Both questions stay open.
- This is an **operational check-in** inside the accepted Option 3 plan, not a milestone. No scientific claim is adopted or killed, so the milestone route does not apply.
- **Decision waiting on you:** hold here (my recommendation) or commission a proposal for a larger precision study. Neither option runs anything. The sign-off lines are in Section 5.

## 2. How the tests actually work

**The inputs.** Each simulated case starts from a frozen cell arrangement, which I will call a geometry. Each geometry has a numeric label from the frozen library (177, 236 or 227). A geometry fixes two things: the share of space occupied by cells (the cell volume fraction), and a reference surface-area-to-volume value. The run must reproduce the volume fraction to within 0.02 of the library value. Three geometries are used, and the schedule covers all of them.

**What is compared.** The model sets how fast water leaves cells. That outward rate is 60, 65 or 70 inverse seconds. The simulation converts the rate into a probability that a water molecule crosses the cell membrane at each time step. Two time steps are used: 1.0 microsecond and 0.5 microseconds. The records call them the coarse and fine steps.

**What a batch produces.** Each batch uses one geometry, one rate and one time step. It follows 4,096 simulated water molecules, called walkers, over 58 observation times. From their paths the batch computes nine signals, called shells. Each shell is a combination of two settings. The first is the gradient separation (19 or 49 milliseconds), which is the time between two magnetic field pulses that encode motion. The second is the diffusion weighting, written b and measured in seconds per square millimetre, which sets how strongly motion is weighted. The b values run from 1,500 to 9,850. Each signal is a fraction of the reference signal measured without diffusion weighting. So 0.01 means one percent of the reference.

**Mixtures.** Two competing explanations are built from the same geometries. Mixture U takes 85% of its signal from geometry 177 and 15% from geometry 236. Mixture V takes 85% from geometry 177 and 15% from geometry 227. These are model weights, not claims about human tissue.

**The decision rule that comes later.** A future rule will see paired measurements and report an increase, a decrease or a refusal. On a true step from 60 to 70 inverse seconds, a call counts as correct only if it points the right way. On a null, where the rate is unchanged at 60, 65 or 70, any call is a false alarm. The accepted target is at least 80% correct on each step, no more than 5% false calls per null across both directions, and refusals counted as misses on steps. No decision rule has been run yet.

**The precision unit.** The primary precision setting is thermal noise only, equivalent to averaging 16 independent measurements of identical tissue (see the Phase 1 pre-registration, Section 5). Block 1 and its repeat do not add noise. They measure the simulation itself.

## 3. What we tested recently

### A. Does the workload repeat at the same cost, and do the signals move between runs?

**Why we ran it.** Block 1 gave each case one sample. That left two things unknown. The first was whether the measured cost would reproduce on the same machine. The second was how much the signals move when the cell layouts and random walker paths are redrawn. The stated question was whether Block 1's operational checks and signals hold up with fresh layouts and walker seeds.

**How it worked.** The repeat used the same design, the same 18-batch cap and the same stop rules. The only changes were new random seeds for the layouts and for the walkers. The six new seeds were chosen before any repeat output existed and are disjoint from the Block 1 seeds. The run used one local graphics processing unit (GPU) in a single process, with no retries. Afterwards an independent replay recomputed every signal from the raw walker paths. It also rechecked the input fingerprints and compared each case with the matching Block 1 case.

**What came out.** The measured resources are below, with Block 1 alongside for comparison.

| Measure | Block 1 | Repeat |
|---|---:|---:|
| Elapsed runner time | 145.47 s | 142.08 s |
| Peak host working set (process memory) | 478,507,008 bytes | 470,642,688 bytes |
| Largest whole-GPU memory sampled before a launch | 1,120,600,064 bytes | 1,120,600,064 bytes |
| Raw output size | 102,699,959 bytes | 102,700,020 bytes |

The repeat was about 2% faster in elapsed time, and the memory figures agree closely. The GPU sample covers the whole device, including other processes, so it is not the memory used by this process alone. GPU peak use during computation was not measured.

**What this changes.** The cost reproduces on this machine. For another 18-batch run here, about 142 to 145 seconds is a sound planning reference. The earlier short startup test had badly overstated cost, so this is a better basis than that test.

### B. Are the 18 cases physically sound and calibrated?

**Why we checked.** A run can finish quickly while simulating the wrong thing. For example, an incorrect crossing probability would give the wrong rate. A wrong packing fraction would change the cell geometry. Either error would make the comparison meaningless before any signal is read.

**How it worked.** The replay confirmed the input fingerprints matched the locked preregistration and design file. It confirmed the batch schedule had exactly 18 cases. For every case it recomputed the crossing probability from the requested rate and checked it against the stored value to better than one part in a billion. It confirmed that no walker escaped, that every trajectory was complete and finite, and that each trajectory started from zero displacement. It also checked the realised cell volume fraction of each run against the library value.

Occupancy is the fraction of walkers inside a cell at each observation. The replay measured how far that fraction drifted from its starting value. The review line was 0.03.

**What came out.** All 18 cases passed the integrity and calibration checks. The realised cell volume fractions were 0.76881 for geometry 177, 0.897 for geometry 236 and 0.58535 for geometry 227. Each was inside its tolerance. The largest occupancy drift in the repeat was 0.0251 (geometry 177 at 65 inverse seconds, coarse step), below the 0.03 review line. In Block 1 the largest drift was 0.0264 (geometry 227 at 60 and 65 inverse seconds, fine step), also below the line.

**What this changes.** The checks show no gross packing, calibration or leakage failure in either run. They cannot show that the inward and outward flows are correct separately. Occupancy only counts walkers inside at each moment. Two opposite errors in inflow and outflow could cancel in that count. The free-diffusion and sealed-boundary controls were checked only by analytic or software tests, not by a full simulation.

### C. How much do the signals move when the time step is halved?

**Why we checked.** If halving the time step changes a predicted signal a lot, the signal is not yet reliable enough to judge subtle differences between explanations.

**How it worked.** For each geometry and rate, the replay computed the signal at the coarse step and at the fine step, then subtracted shell by shell. It applied the review line to the largest absolute difference across all nine shells, so one shell cannot hide behind the others. The review line was 0.025.

**What came out.** The largest difference in the repeat was 0.0193, in geometry 177 at 65 inverse seconds, on the shell with 19-millisecond separation and b = 6,000. Block 1 had a largest difference of 0.0214 in the same geometry and rate. Both are below the review line.

The true-increase contrast is also informative. It is the signal change from 60 to 70 inverse seconds with the composition held fixed, on the first shell (19 milliseconds, b = 1,500). In the repeat it was −0.0178 at the coarse step and −0.0089 at the fine step. In Block 1 it was −0.0168 at the coarse step and −0.0132 at the fine step. So on this shell, the time step alone changes the contrast by about 0.009 in the repeat and 0.004 in Block 1.

**What this changes.** The review line is a rough screen for unusually large movement. It is not a confidence limit. The coarse and fine runs also use different random paths, so the difference mixes time-step error with random sampling noise. The two cannot be separated with this design, so convergence is not established.

### D. Do the two independent runs agree, case by case?

**Why we checked.** Repeating a run with fresh random layouts and walkers is the most direct way to see how much the signals scatter from one run to the next.

**How it worked.** For each of the 18 cases and nine shells, the replay subtracted the Block 1 signal from the repeat signal. Each comparison uses the same case, shell and time step, but different random layouts and walkers.

**What came out.** The largest absolute between-run difference was 0.0136, in geometry 177 at 70 inverse seconds on the fine step, on the first shell. It is descriptive only. No threshold applies.

For scale, the verifier printed two contrasts on the same first shell. The composition contrast between U and V at 60 inverse seconds was 0.0105 at the coarse step and 0.0123 at the fine step. The pure rate step from 60 to 70 inverse seconds at geometry 177 was −0.0173 at the coarse step and −0.0053 at the fine step. The between-run scatter of up to 0.0136 is the same order as these contrasts.

**What this changes.** Each case has only two samples, so this gives one difference per case and no spread estimate. The between-run difference also mixes layout-to-layout variation with walker sampling noise, and the design cannot separate the two. We therefore cannot say whether run-to-run scatter, or the time-step effect, dominates for the contrasts the eventual rule will use.

## 4. What is settled and what is still open

**Settled, backed by executed and replayed evidence**

- The full 18-batch schedule finished within the cap, once, with no retries.
- The input fingerprints matched the locked preregistration and design file.
- All 18 cases passed the packing, calibration, escape and finiteness checks. No occupancy or time-step review line was crossed.
- The replay reproduced the saved verification output exactly when rerun. The study's six unit tests pass.
- Elapsed time, memory and output size are measured for this machine and workload (Section 3A).

**Still open**

- **Repeatability.** Two runs give one difference per case. More independent runs with a prespecified spread estimate would settle it.
- **Numerical convergence.** A design that matches the random paths across time steps, or a larger error budget, would be needed to separate time-step error from sampling noise.
- **Bias.** Sealed-boundary and free-diffusion checks need a full simulation to test them. Opposite flow errors that cancel in occupancy need a direct flux test.
- **Direction and safety of any rule.** No rule has been scored. A separately designed evaluation at the accepted precision setting, with the accepted thresholds, is needed to answer it.
- **Relevance to people.** The 85/15 mixture is a model stress test, not a claim about human tissue. Only new evidence, under a separate ruling, could address this.

## 5. Decision needed from you

### 1. After two clean runs, hold or commission a larger precision study?

**The question.** Should the agents stop the benchmark here, or draft a proposal for a larger precision study to be ruled on later?

**Why it needs your judgment.** The data are clean, but they cannot tell us how much precision is enough. That depends on how much compute time and attention a larger study is worth. It is a judgment about the purpose and deadline, not something another run can settle.

**Context.** The table compares what the two runs show.

| Measure | Block 1 | Repeat |
|---|---:|---:|
| Elapsed time | 145.47 s | 142.08 s |
| Largest occupancy drift (review line 0.03) | 0.0264 | 0.0251 |
| Largest time-step difference (review line 0.025) | 0.0214 | 0.0193 |
| Largest between-run difference (no threshold) | not applicable | 0.0136 (repeat compared with Block 1) |

**Options.**

| Choice | What it buys | Main limitation |
|---|---|---|
| **Hold.** No more batches. The benchmark ends at two runs. | Cheap. The cost, checks and the time-step and between-run numbers are on record. | Repeatability and convergence stay unknown. A later direction test would have no uncertainty estimate for paired differences. |
| **Commission a proposal.** The agents draft a precision-study design (cap, number of independent runs, comparators, an error budget and pass or fail lines) and return it. No batches run until a further ruling. | A designed study with the uncertainty question addressed directly. | It costs agent time. The proposal may conclude that repetition alone cannot separate time-step error from sampling noise. |
| **Run more batches now.** | Faster answers. | Not authorized. Any batch needs a new ruling. |

**Recommended default: Hold.** Two runs with unmatched random paths cannot set an error budget. The repeat also shows that the time-step effect is comparable to the between-run scatter. More repeats of this same design would not reveal which dominates. A useful larger study would need a different design, which should be drafted and reviewed first. This is my judgment, not a result.

**Override condition.** Choose the proposal if a deliverable with a fixed date needs a repeatability figure. Otherwise hold.

**If left undecided.** Nothing runs. The study stays stopped after its two blocks, and no scientific conclusion is drawn from it.

**Sign-off checklist** (copy one line into the chat)

- [ ] `record PI ruling: hold after the Block 1 repeat. No further batches. Decision-rule testing, human protocol work and held-out human data stay unauthorized.`
- [ ] `record PI ruling: draft a larger precision-study proposal only, for review. No batches until a further ruling.`

## 6. What the agents will do next

**If you choose hold.** The agents record the ruling through the sign-off workflow and mark the study closed. No further batches are run.

**If you choose the proposal.** The agents write a design for a larger precision study, with its cap, comparators, error budget and pass or fail lines set before any run. They return it for review. They do not run any batch.

**Forbidden without explicit approval, under either choice.**

- Running any batch, including the repeat or a replay under a new seed.
- Changing the 18-case schedule, the seeds, the locked preregistration or the design file.
- Scoring or promoting any decision rule.
- Recommending a protocol for people.
- Fitting or testing held-out human data, including dataset ds008771.
- Treating the 85/15 mixture as realistic for people.
- Editing the decision record directly. Changes go only through the sign-off workflow after your ruling.

## 7. Sources and receipts

Paths in this section are relative to this briefing's folder, `pi_briefs/`.

- **Sections 1, 5, 6.** Decision record, sections "PI rulings · 2026-12-13" and "PI rulings · 2026-12-14" ([../research_decision_record.md](../research_decision_record.md)). Routing and the milestone test ([../docs/agent_workflows/milestone_reconciliation.md](../docs/agent_workflows/milestone_reconciliation.md), "When to use this workflow"). Current project state ([../AGENTS.md](../AGENTS.md), "Current audited project state"). Previous briefing ([2026-12-14_PI_BRIEFING.md](2026-12-14_PI_BRIEFING.md)).
- **Section 2.** Repeat design and its seeds ([../analysis/2026-12-14_refusal_block1_repeat/prereg.md](../analysis/2026-12-14_refusal_block1_repeat/prereg.md)). Schedule, packing tolerance, occupancy and time-step lines ([../analysis/2026-12-14_refusal_block1_repeat/config/design.json](../analysis/2026-12-14_refusal_block1_repeat/config/design.json)). Cases, library and mixture pair ([../analysis/2026-12-14_refusal_block1_repeat/design.py](../analysis/2026-12-14_refusal_block1_repeat/design.py)) and pair table ([../analysis/reconciliation/working_notes/estimator_brainstorm/round2/compact_pairmiddle0.15.csv](../analysis/reconciliation/working_notes/estimator_brainstorm/round2/compact_pairmiddle0.15.csv)). Noise setting and decision targets ([../analysis/reconciliation/phase1_dictionary_screen/prereg.md](../analysis/reconciliation/phase1_dictionary_screen/prereg.md), Section 5 "Noise models"; decision-record ruling for "PI rulings · 2026-12-13", item 1).
- **Section 3A.** Runner and recorded timing ([../analysis/2026-12-14_refusal_block1_repeat/run.py](../analysis/2026-12-14_refusal_block1_repeat/run.py); [../analysis/2026-12-14_refusal_block1_repeat/run_log.txt](../analysis/2026-12-14_refusal_block1_repeat/run_log.txt), lines 1 to 18). Replay timing, memory and output size ([../analysis/2026-12-14_refusal_block1_repeat/verify_block1_repeat_output.txt](../analysis/2026-12-14_refusal_block1_repeat/verify_block1_repeat_output.txt), line 122). Block 1 comparison ([../analysis/2026-12-14_refusal_block1/verify_block1_output.txt](../analysis/2026-12-14_refusal_block1/verify_block1_output.txt), line 121). Seed tests ([../analysis/2026-12-14_refusal_block1_repeat/tests/test_block1_repeat.py](../analysis/2026-12-14_refusal_block1_repeat/tests/test_block1_repeat.py), `test_fresh_seeds`).
- **Section 3B.** Input fingerprints and schedule (replay output, lines 1 to 66; [../analysis/2026-12-14_refusal_block1_repeat/verify_block1_repeat.py](../analysis/2026-12-14_refusal_block1_repeat/verify_block1_repeat.py)). Realised volume fractions (replay output, lines 73, 86 and 104). Occupancy drift (replay output, lines 73 and 66 to 139; Block 1 output, lines 106 and 112).
- **Section 3C.** Coarse-minus-fine differences (replay output, lines 123 to 141; the 177 at 65 row is line 125). True-increase contrast (replay output, lines 144 to 165, first shell; Block 1 output, the "U70-U60" line, lines 140 to 161; Block 1 summary [../analysis/2026-12-14_refusal_block1/REPORT.md](../analysis/2026-12-14_refusal_block1/REPORT.md), Class 1).
- **Section 3D.** Between-run differences (replay output, lines 166 to 204; largest value line 177). Composition and rate contrasts for scale (replay output, lines 144 and 154 for the coarse step, 156 and 165 for the fine step).
- **Section 4.** Unit tests ([../analysis/2026-12-14_refusal_block1_repeat/tests/test_block1_repeat.py](../analysis/2026-12-14_refusal_block1_repeat/tests/test_block1_repeat.py)). Output classes and what remains local ([../analysis/2026-12-14_refusal_block1_repeat/MANIFEST.md](../analysis/2026-12-14_refusal_block1_repeat/MANIFEST.md)). Checked against the replay: the study's claims in [STATUS](../analysis/2026-12-14_refusal_block1_repeat/STATUS.md) and [REPORT](../analysis/2026-12-14_refusal_block1_repeat/REPORT.md). All of their numbers matched the replay output or the run log. REPORT's line citations were spot-checked by the lead (packing lines 67, 86, 104; maximum drift line 73; coarse-minus-fine line 125) and resolve correctly. These two documents were treated as claims and checked, not used as sources.
- **Provenance and method.** This briefing is not a blind audit. It replays the saved outputs from disk, using the study's own replay script, which reproduced its saved output exactly when rerun. Raw trajectory folders are local-only and were not opened for this briefing beyond what the replay reads.
