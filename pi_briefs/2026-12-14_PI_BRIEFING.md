# Can we afford to repeat the exchange simulation?

## 1. Bottom line

The local benchmark finished at the approved cap. Reconstructing the signals from the saved trajectories reproduced the recorded checks. Neither review threshold was crossed.

The biggest change is that we now have a measured cost for a complete run. The short startup test substantially overstated that cost. We still do not know how precisely the simulation separates a change in exchange from a change in tissue composition.

This is an **operational check-in** within the accepted plan. The decision is whether to authorize a limited independent repeat or hold here. I recommend a repeat for planning purposes only, with another mandatory stop. The scientific question stays open either way.

## 2. How the test works

Imagine measuring the same region twice with diffusion magnetic resonance imaging. The signal changes. One explanation is that water leaves cells faster. Another is that the relative contributions of different cell environments changed while their outward rates stayed constant. We need to know how different those explanations look across the measurements available to us.

The simulation starts with model cell arrangements. It follows walkers, each representing a possible path taken by diffusing water. The model sets an outward exchange rate in inverse seconds. That rate controls the probability of crossing the cell boundary, accounting for cell surface area relative to volume and the duration of a simulation step.

For each batch we use one arrangement, one rate and one simulation time step. From the saved motion we calculate what the scanner would see at several combinations of diffusion weighting and timing. Each combination is called a shell. Its signal is expressed as a fraction of an ideal reference signal measured without diffusion weighting. The list of shell signals gives us a way to compare competing explanations across the same measurements.

The simulation has two distinct sources of uncertainty. With a finite number of simulated paths, the shell averages fluctuate. A finite simulation time step can also introduce systematic error. A separate source of scatter would enter later when we model scanner noise. Averaging repeated measurements would reduce that noise even if the uncertainty in the simulated signal remained unchanged.

Eventually a decision rule will see paired measurements and report an increase, a decrease or a refusal to choose. On a true change only the right direction earns credit. On an unchanged rate, called a null, either direction is a false alarm. A refusal is safe on a null and a miss on a change. This benchmark generated signals and checked the computation. It never asked a rule to make a call.

## 3. What we tested and learned

### A. Could we complete the planned workload locally?

**Why we ran it.** A minimal startup test can expose a failure to launch. It gives a poor estimate of how much time a full run will spend doing useful work if initialization dominates. Before committing resources to repeated simulations we needed an actual cost.

**How it worked.** A separate dry check advanced a single simulation step, too little to generate a signal. Its rough projection multiplied that short timing across the workload and charged startup for every batch. The full run instead used one local graphics processing unit (GPU) in a single process. It covered three geometries at outward rates of 60, 65 and 70 s⁻¹, each at time steps of 0.001 and 0.0005 milliseconds. That filled the approved 18 batches. Each followed 4,096 walkers and yielded nine shell signals.

**What came out.** The dry check projected about 28,946 seconds. The measured resources for the full benchmark were as follows.

| Measurement | Observed value | What the measurement covers |
|---|---:|---|
| Elapsed time | 145.47 seconds | Runner start through the final batch timing sample |
| Peak host working set | 478,507,008 bytes | Resident memory of the running process |
| Largest device memory sample | 1,120,600,064 bytes | Whole GPU immediately before a launch, including other processes |
| Raw output | 102,699,959 bytes | Files in the completed benchmark output directory |

**What this changes.** The run shared startup and reused each geometry across conditions. Extrapolating an isolated first step failed as a cost forecast. We did not isolate the contribution of each overhead. For a repeat on this machine at the same workload, use the measured elapsed time as a planning reference. We have no measurement of peak GPU demand during computation or of the memory attributable solely to this process on the GPU.

### B. Did the saved run represent the intended physical cases?

**Why we checked.** A code path can finish quickly while simulating the wrong rate. For example, halving the time step changes how often the walker can encounter a boundary. Carrying over the same crossing probability without checking its calibration would compromise the comparison.

**How it worked.** The verifier compared the current input fingerprints with the saved record, checked the batch schedule and recomputed each geometry’s surface area per volume from the reference table. It checked the crossing probability against the library calibration and reconstructed the requested rate. It also checked that the fraction of space occupied by cells agreed with both the construction tolerance and the reference geometry.

For each batch the verifier required a complete array of finite position integrals starting at zero and no reported walker escapes. It then measured the greatest absolute change from the starting fraction of walkers inside cells. A large shift would warrant investigation even if all trajectories were present.

**What came out.** All 18 cases passed the required checks. The largest occupancy shift was 0.0263671875 of the walkers, below the review threshold of 0.03. This occurred in geometry 227 at both 60 and 65 s⁻¹ on the finer time step.

**What this changes.** We have evidence against a gross packing, calibration or occupancy failure in this run. Occupancy records how many walkers are inside at each observation. It cannot tell us whether the separate inward and outward flows are correct. Errors in opposite flows could cancel. The checks for free diffusion and sealed boundaries were limited to analytic or software controls. The benchmark included no separate full simulation of those controls.

### C. How much did the signals move when we halved the time step?

**Why we checked.** If a modest change in numerical resolution substantially alters a predicted signal, using it to judge subtle differences between explanations would be premature.

**How it worked.** We reconstructed the phase accumulated during the diffusion gradients from the saved position integrals and averaged its cosine over walkers and spatial axes. For each geometry and rate we subtracted the fine result from the coarse result shell by shell. The review rule applied to the largest absolute difference anywhere, so a discrepancy on one shell could not be hidden by averaging over the others.

**What came out.** The largest absolute difference was **0.02138693** of the unweighted reference signal. It occurred in geometry 177 at 65 s⁻¹, with gradient separation 19 milliseconds and diffusion weighting 2,400 s/mm². The review threshold was 0.025.

**What this changes.** No discrepancy triggered mandatory investigation. The threshold was a rough screen for unusually large movement. It supplies no confidence limit on numerical error. We reused a layout and random seed within each geometry, but changing the step size changes the sequence of physical displacements. The simulated paths do not match point for point. Random sampling and time-step error can reinforce or offset each other. We cannot establish convergence from this comparison.

### D. Why uncertainty matters for the composition test

**Why we checked.** The rate question concerns differences between measurements. Similar absolute signals can yield quite different conclusions after subtraction. We therefore checked that the intended competing explanations could be reconstructed directly.

**How it worked.** Mixture U gets 85% of its unweighted signal from geometry 177 and 15% from geometry 236. Mixture V keeps the same dominant contribution and replaces the minority with geometry 227. These are model weights. Their prevalence in people is outside this test.

Start both explanations at U with rate 60 s⁻¹. In the true increase, both components move to 70 s⁻¹ and composition stays fixed. In the competing null, the rate stays at 60 s⁻¹ and composition changes to V. Because the starting measurement is shared, the difference between explanations is just the difference between their endpoints.

**What came out.** The following descriptive example uses the first shell in the frozen schedule, with gradient separation 19 milliseconds and diffusion weighting 1,500 s/mm². All entries are fractions of the unweighted reference.

| Difference | Coarse step | Fine step |
|---|---:|---:|
| True increase, U at 70 minus U at 60 | −0.01678129 | −0.01315268 |
| Composition comparison, U at 60 minus V at 60 | +0.01186556 | +0.01084081 |
| Difference between endpoints, U at 70 minus V at 60 | −0.00491573 | −0.00231187 |

The middle row uses the reverse of the change from U to V. Adding it to the first row cancels the shared starting signal and gives the last row.

**What this changes.** On this shell, changing composition mimics part of the signal drop from faster exchange. The remaining difference depends appreciably on which simulation resolution we use. This illustrates why we need uncertainty on paired differences themselves. Other shells may carry different information. This example neither ranks measurement designs nor establishes that a direction call is possible or impossible.

## 4. What is settled and what remains open

**Settled for this benchmark**

- The full scheduled workload completed locally within the cap. Both the dry and full verification outputs were reproduced from disk.
- The saved cases passed the mandatory integrity and calibration checks. Neither occupancy nor shell sensitivity triggered review.
- The approved work ends here. The earlier proposal for a larger series has no standing authorization.

**Still open**

- **Repeatability.** Independent layouts and random walks are needed to estimate how the paired differences fluctuate together across shells. A single repeat offers an initial comparison, insufficient for a reliable estimate of that joint variation.
- **Numerical convergence.** Repeated comparisons with a prespecified error budget are needed to separate persistent resolution effects from sampling scatter. Further refinement would require separate approval.
- **Direction and safety.** A future test must use the accepted noise setting, equivalent to averaging 16 independent measurements of identical tissue with thermal noise only. This is a precision assumption, unrelated to the number of walkers. No cases may be discarded based on apparent diffusion coefficient. The rule must be correct on at least 80% of each specified step in each direction and make at most 5% false calls, both signs combined, on each specified null at 60, 65 and 70 s⁻¹. Only a separately designed and scored evaluation can answer this.

## 5. Decision needed from you

### 1. Authorize a bounded independent repeat or hold?

The question is whether an initial look at repeatability is worth another allocation before designing a larger uncertainty study. The short runtime makes that affordable on the tested machine. It does not determine how much uncertainty you are prepared to tolerate.

| Choice | What it buys | Main limitation |
|---|---|---|
| **Go — recommended for planning** | Authorize one independent repeat under the same 18-batch cap, with fresh layouts and walker seeds. Compare paired differences and return for review. | A large discrepancy would be informative. Close agreement could still be accidental. |
| **No-go — hold** | Keep the measured cost and checks as the endpoint of this benchmark. | Repeatability stays unknown until a new design is approved. |

Choose hold if the next allocation must deliver a defensible precision estimate or a scientific verdict. That would call for a separately justified replication design. Without a ruling, execution stays paused. The repeat is a new recommendation, outside the existing authorization.

**Sign-off — select one**

- [ ] record PI ruling: authorize one independent repeat only, capped at 18 batches with no retries. Freeze the design, seeds, tolerances and comparison rules before launch. Report costs, checks and paired differences, then stop.
- [ ] record PI ruling: hold after Block 1. No additional batches.

## 6. What happens after approval

Under the recommended choice, first document the new cap and freeze how to compare the repeat with the original. Use fresh randomness between blocks while preserving the within-block pairing. Reconstruct the same shell signals, occupancy checks, resolution differences and composition comparisons. Report the change in each paired difference alongside the resource measurements.

Stop on execution or integrity failure. If a review threshold is crossed, investigate the flagged case before reuse. If checks are clean, return the comparison for a decision on whether a larger precision study is justified. Neither branch permits another automatic run.

There is no authorization to score or promote a decision rule, select a protocol for people, fit held-out human data or close the scientific question. A later decision to adopt or reject a scientific claim would require a separate blind audit and reconciliation.

## 7. Sources and receipts

Study paths below are relative to [the Block 1 directory](../analysis/2026-12-14_refusal_block1/).

- **Sections 1, 4–6.** [Accepted decision and PI rulings](../research_decision_record.md), lines 298, 320–335, especially 331–335. [Routing criteria](../docs/agent_workflows/milestone_reconciliation.md), lines 12–17. The [earlier proposal](../analysis/reconciliation/audits/reconciliation_2026-12/reconciliation_dossier.md), section 6, is superseded on resources. The repeat in section 5 is advice only.
- **Sections 2–4.** [Preregistration](../analysis/2026-12-14_refusal_block1/prereg.md), lines 3–45, [schedule and thresholds](../analysis/2026-12-14_refusal_block1/config/design.json), lines 2–9, and [output classes](../analysis/2026-12-14_refusal_block1/MANIFEST.md), lines 3–5. [Thermal noise definition](../analysis/reconciliation/phase1_dictionary_screen/prereg.md), lines 28–30.
- **Section 3A.** [Runner](../analysis/2026-12-14_refusal_block1/run.py), lines 27–34 and 47–91. [Dry check](../analysis/2026-12-14_refusal_block1/smoke_output.txt), lines 16–18. [Raw timing and trajectory files](../analysis/2026-12-14_refusal_block1/raw/block1/), timing records 00–17, line 1 each, including device maximum in 07 and elapsed and host peak in 17. [Full replay](../analysis/2026-12-14_refusal_block1/verify_block1_output.txt), line 121.
- **Sections 3B–D.** [Verifier](../analysis/2026-12-14_refusal_block1/verify_block1.py), lines 14–91. Full replay above, lines 1–66 for fingerprints and inventory, 67–120 for trajectories and occupancy summaries, especially 106 and 112, 122–139 for resolution sensitivity, especially 124, and 140–161 for paired contrasts, especially 140, 146–147, 150 and 156–157. [Unit controls](../analysis/2026-12-14_refusal_block1/tests/test_block1.py), lines 34 onward.
- **Provenance caveat.** The [recorded inputs](../analysis/2026-12-14_refusal_block1/raw/block1/inputs.json) match the current files. The preregistration still says approval was pending and the study files were untracked at review. The accepted ruling documents the scope. Matching fingerprints alone cannot independently date the design freeze or verify a separate chat approval. This replay checks the saved run and is not a blind audit.
