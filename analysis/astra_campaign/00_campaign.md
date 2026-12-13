# Autonomous diffusion and exchange MRI campaign

**Decision.** Run A first. B and C can then run independently. A asks whether one clock describes the data. B asks whether the forward solver changes which estimator appears to win. C asks whether a different measurement helps locate the boundary that water crossed. Each yields a useful result even if the proposed improvement fails.

All three are simulation-only studies derived from astra_field_synthesis.md. No download, registration, scanner, wet lab or manual data request is on the critical path. The synthesis supplies the motivating questions. Its estimates are not ground truth. Thresholds and resource ranges are prospective choices, not literature claims or measured runtimes.

## Selection and decision value

| Order and prompt | Why fund it | Source of truth and decision |
|---|---|---|
| 1 · A_shared_clock.md | §3 paper 1. A cheap falsification of a shared recovery time has consequences for every downstream scalar calibration. | Analytic reflecting tubes, independent finite-volume checks, two-state nulls. Test whether joint rejection gains over 15 percentage points at controlled false-positive rates. Check an unseen preparation. |
| 2 · B_solver_audit.md | §1 unresolved NEXI–SMEX result. This is the most direct way to distinguish an integration artifact from an estimator trade-off without the original code. | Independent adaptive finite-pulse propagation, paired noise and identical multistart fits. Test whether the narrow-pulse advantage exceeds 0.02 mean absolute log-time loss after convergence. |
| 3 · C_neck_wall.md | §3 paper 2. This is the highest-risk mechanistic study and the only one that directly changes both an internal bottleneck and a transmitting wall. | A conservative two-chamber PDE supplies independent equilibrium transport truth. Equal-budget comparisons test whether the spectral pair adds over 10% error reduction versus repeat DDE and beats a same-spectrum repetition control while classifying sealed and permeable cases correctly. |

**Why these three.** They span model adequacy, numerical reliability and physical specificity with independently knowable answers. The area–recovery calibration needs assurance that two windows see the same interface. The osmotic and anatomical studies need independent physiological or microscopy evidence for their strongest conclusions. Simulating those assumptions would settle less. These studies establish operating limits in explicit synthetic families. None can quantify the membrane contribution in living cortex.

## Routing and cost

**Mandatory first step for any Sol work.** Before planning, configuring or using Sol, every responsible agent must first locate and read in full all files with titles starting with RC in the user’s Downloads folder, placed there on **6-5-2026**. Read all extensions and do not filter by modified time. The guides alone determine partitions, QOS, accounts, CPU/GPU requests, modules, directives, paths, transfer and monitoring commands. Never guess. Record exact sources. Missing or conflicting instructions block the affected Sol work. Local verification can continue.

| Study | Local verification | Production estimate | Memory, acceleration and elapsed time |
|---|---|---|---|
| A | About 5–20 min | Local CPU, 1–4 cores, approximately 1–10 core-hours | 1–4 GB total, no GPU. About 15 min–3 h with vectorization. |
| B | About 10–30 min on 1–2 cores, ≤4 GB target | Sol, roughly 100–2,000 CPU-core-hours for over 200,000 primary optimization starts plus checks | 1–4 GB per worker, no GPU required. About 3–63 h at illustrative throughput of 32 effective core-hours/hour. |
| C | About 30–120 min on 1–4 cores, ≤8 GB target | Sol, roughly 300–6,000 CPU-core-hours across geometry, waveforms, mesh checks and inference | 2–12 GB per solver process, no GPU required. About 5–94 h at illustrative throughput of 64 effective core-hours/hour. |

These are broad engineering estimates, **never scheduler requests**. Queue time is excluded. Recalculate elapsed time as measured work per shard times shard count divided by achieved parallel throughput, including refinement, stress runs and I/O. Estimate peak memory per worker times measured concurrency, allowing for shared arrays. If projections exceed authorized resources, checkpoint and report the gap. Do not silently reduce the study.

## How to execute

1. Give the entire A file to one coding agent in a fresh workspace. Every prompt includes all required equations, evidence rules and report instructions. No additional setup prompt or source document is needed.
2. Start B, then C, in separate workspaces. They can overlap within the documented allocation. There are **no scientific dependencies** among prompts. Do not import cutoffs, fitted parameters or test cases from another study. A negative or inconclusive A does not block B or C.
3. In each thread keep the lead responsible for the derivation, protocol hash, local GO/NO-GO, release decision and final interpretation. Optional helpers may extract a guide index, implement independent tests or audit logs. The lead reads every required guide and checks all handoffs. No subagent is required.
4. Use the same prompt to resume an interrupted study. Local GO must precede final batch files. B and C next require guide-compliant setup, a passing site canary and verified outputs. If the agent has shell access it launches and monitors. Otherwise it supplies an exact step-by-step handoff and executable return driver. A missing guide or pending job is a status, never a result.
5. Collect each study’s reports/final.md and machine-readable verdict. Evaluate them separately. Even three positive studies would establish only that the chosen test can detect specified departures, that a solver comparison has a defined outcome, and that a waveform pair helps in the chosen geometry. Human transfer remains open.

## Reading the evidence

**Verification** establishes that a computation implements its equations. **Synthetic sanity checks** establish the expected behavior on simple known answers. **Production tests** alone decide the hypotheses on frozen independent challenges. Completion requires all three layers and traceable checksums. Do not pool pseudo-replicates across studies, treat nominal rates as one-way fluxes, turn an undetectable transient into a lifetime, or interpret an isolated low residual as anatomical validation.
