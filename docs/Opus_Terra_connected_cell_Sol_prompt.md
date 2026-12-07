# Opus 5.5 assignment — connected-cell test of MADI

You are the lead researcher and implementation owner for a two-stage study in my Windows repository:

C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI

**Start Stage 1 now. I will run the production jobs on ASU Sol myself. Stop at the Stage 1 handoff. Resume Stage 2 when I tell you the outputs are available.** If starting in a fresh session with outputs already returned, read the handoff and verify their identity before resuming. Do not submit cluster jobs, sign in as me, request credentials, commit, push, or overwrite unrelated work.

## Team and scope

Use Opus 5.5 as lead and explicitly delegate to Terra subagents in parallel where available. Verify the available model names. If the requested routing is unavailable, disclose exactly which role is unavailable and continue the work you can do. Do not claim to have used a model you could not select.

Assign separate owners for (1) connected geometry, ground truth and transport theory, (2) simulation engine and waveform/physics validation, (3) Sol packaging, documentation and operational testing, and (4) independent adversarial review of design, inference and numerical checks. Agree on units, interfaces and file ownership before parallel coding. As lead, personally read the sources, resolve disagreements, integrate the code, run the tests and own the verdict. The auditor must independently recompute at least one result in each stage.

Read the repository instructions and start with these files in docs:

- MADI_reconciled_assessment_2026-12-06.md
- MADI_independent_review_2026-12-06.md
- MADI_paper_proposal_and_evidence_audit_2026-12-05.md
- unified_master_synthesis_and_paper_plan_2026-12-05.md
- critical_review_and_synthesis_2026-12-05.md
- deviations_from_paper.md, fitting_methods.md and sol_package_guide.md

Verify the integration hypothesis in MADI II p. 14 and definitions in MADI I and its supplement. Trace the relevant code and data in madi/, analysis/independent_review_2026_12_06/, analysis/neuropil_waveform_pilot/ including SPEC.md, DEVIATIONS.md and sol/SOL_RUNBOOK.md, analysis/priority1_audits/ and analysis/post_abstract_strategy/. Use the existing files read-only. Keep all new outputs, local caches and tests under analysis/connected_cell_validation/. Inspect git status first and preserve unrelated changes. Transfer only essential simulation inputs and code. No participant data are needed.

## Scientific question

Does the fitted Voronoi MADI volume V_app track known whole-cell volume when a finite soma is physically connected to processes? When does it instead reflect soma size or local confinement? Can the fitted k_io rise above zero without any membrane crossings? Test both favorable and unfavorable cases. Agreeing across timings is a separate endpoint from recovering the known truth.

**The main experiment must allow diffusion through open intracellular soma–process junctions.** The current neuropil pilot’s separate spheres and infinite cylinders, random-axis re-entry and clipped 3D rods do not meet this requirement. Do not simply extend or refit that surrogate. A validated finite geometric construction is acceptable. A 1D graph is a useful analytical control, but alone it cannot stand in for 3D volumetric cytometry.

## Stage 1 — build, validate locally, package for Sol, then pause

### Read the Sol guides first

Personally enumerate and read every page of every file whose title begins with RC and which was added June 5, 2026, in C:\Users\jaden\Downloads. Use file creation dates in Arizona local time, with modification dates and filename stamps as cross-checks. The 050626 stamps refer to June 5 here. My inventory found 14 PDFs and 11 distinct SHA-256 hashes, including duplicate copies on compiling MPI, running MPI and available software. Re-inventory and explain discrepancies. Identical duplicates may share one reading only after hash verification. Include the guides on hardware, partitions/QoS, modules, software, job submission, sbatch, interactive shells, arrays, useful commands and MPI. Extract text and inspect rendered pages where figures or commands are lost. If files cannot be read, identify the missing ones and do not invent cluster instructions.

Write RC_GUIDE_INDEX.md with filename, hash, pages read and page references for operational decisions. Reconcile these guides with both local Sol runbooks. Verify changing cluster details through current official guidance or supply short discovery commands for me. Do not assume GPU model, partition, account, QoS, installed packages, host or scratch limits. Check whether the existing madiEnv and checkout can be reused. Prefer independent Slurm array tasks if MPI adds no value.

### Freeze a manageable design

Write DESIGN.md and a versioned machine-readable manifest before examining production fits. Start with a small decisive study. Separate two questions.

1. **Locality control.** Couple paths in two cells identical near a defined starting region but different in distant arbor extent or connectivity. Include nearby and distant changes scaled by diffusion distance. Use the same initial distribution and random increments until first encounter. Record encounter probability, paired complex-signal difference and its uncertainty. Derive and test the bound |ΔS| ≤ 2 P(encounter) under its explicit assumptions, using the full waveform duration. Include a nearby change that should be measurable. This is a conditional local experiment.
2. **Voxel-level cytometry.** Sample the whole imaged tissue at equilibrium with correct volume weighting. Include isolated compact cells, finite soma-plus-process cells and a branched example. Vary process volume at fixed soma size and compare different shapes at matched whole-cell volume. Include a disconnected or capped twin, matched as closely as possible. A distant arbor changes the number of spins contributing if it lies inside the voxel. State which fractions or densities you adjust, what is held fixed, what changes inevitably and how those changes affect inference. Do not apply the conditional bound directly to this different sampling problem.

Use exact union volume or a converged independent estimate accounting for junction overlaps. Record number and size of cells, intracellular and soma fractions, total membrane area excluding internal junctions, A/V, process radius, length, orientation, diffusivities and topology. Keep extracellular treatment and diffusivities (including a D_i=D_e=3 control) matched across comparisons where possible. Distinguish explicit extracellular obstacles from an effective background. Prove path continuity through junctions and rule out crossing exterior walls or jumping between cells by numerical tunneling.

**Primary control is zero permeability.** Require zero accepted transmembrane crossings and demonstrate intracellular soma–process exchange separately. Include an independently calibrated permeable positive control if feasible. Do not jeopardize the impermeable study by building a full exchange library. If implemented, tally directional crossings, time spent in each pool, first-exit survival and equilibrium balance. Distinguish physical flux from the MADI Eq. 5 label. Do not assume a universal 1.382 correction. Include compact-cell recovery and a known library signal to check the fitter separately from transport.

Use finite-pulse PGSE for δ=8 ms, Δ=19/49 ms and δ=6 ms, Δ=13/30 ms on the actual nine-shell layouts. Add a small common-b crossed timing control if affordable. Separate an idealized experiment from hardware feasibility. Use arithmetic powder means and check angular convergence. Preregister primary comparisons, discrepancy scale, accuracy/agreement tolerances, equivalence margins, seeds, stopping criteria and how numerical uncertainty will be compared with scientific effect size. Allow mixed, null and inconclusive outcomes.

### Implement and test

Build a portable runner with a small local CPU reference or independently checkable analytical cases, plus a Sol implementation appropriate to the budget. Validate b=0, free diffusion exp(−bD), compact restriction, finite-pulse units, volumes, equilibrium, rotation, continuity and step/mesh convergence around junctions. Confirm that remote modifications do not alter paths before first encounter. Use independent batches to estimate Monte Carlo uncertainty and paired covariance. Zero observed encounters need an upper confidence bound. An insignificant difference does not establish equivalence.

Include deterministic task IDs and seeds, matched pair identifiers, version hashes, per-batch statistics, atomic outputs, restart support and a strict merger that rejects missing, duplicate, corrupted, nonfinite or incompatible shards. Preserve independent repeats and enough statistics for all Stage 2 analyses. Run a small end-to-end local smoke test, including loading the actual fitting bank, and a deliberately broken-shard test. Distinguish real transport tests from synthetic file tests. State what has only been syntax-checked or remains GPU/cluster-untested.

### Handoff

Deliver the implementation, tests, manifest, minimal transfer archive with checksum, LF-terminated Slurm scripts, merger, SOL_RUNBOOK.md and STAGE2_HANDOFF.md. Make a single-shard GPU preflight and a small timing/convergence pilot separate from production. Give a measured or clearly provisional GPU-hour, storage, memory and wall-time budget with a rule for sizing the full run from the pilot. No expensive jobs locally.

Give me copy-paste steps in order, clearly labeled Windows PowerShell or Sol shell. Cover transfer and checksum verification, scratch setup and environment, hardware/account discovery, compute-node preflight, pilot, pass/fail checks, production array submission, monitoring, log locations, failed-task reruns, merging, validation and download to an exact local return directory. Show expected outputs and which files I must return. Avoid unsourced Slurm flags and compute on login nodes. End Stage 1 with the immediate commands I should run and this resume message:

“Stage 2. Sol outputs are in [path]. Read STAGE2_HANDOFF.md, validate them and complete the study.”

**Stop here until I return results. Never present local smoke tests or fabricated shards as production data.**

## Stage 2 — verify, analyze and interpret

1. Check the manifest, hashes, logs, complete task coverage, independent seeds, matched pairs, convergence and numerical gates. If a gate fails, isolate the failure, finish unaffected work and give exact rerun instructions. Preserve the original design and log amendments.
2. Fit the saved signals with existing protocol-matched Voronoi libraries. Use fixed amplitude first, physical quadrature weights, unweighted best fits, profile sets and alternative prior/amplitude sensitivities. Report uncertainty and bank-edge mass. Keep Monte Carlo error, hypothetical scanner noise and model discrepancy separate. Compare against a simple stick model and copying at matched b-values where appropriate. Use the saved neuropil surrogate only as a comparator.
3. Compare V_app with actual connected-cell volume, soma volume and local restriction measures. Evaluate contrasts within matched pairs. Report absolute prediction error in each direction, the minimum loss required for a shared fit, volume accuracy, timing agreement and apparent efflux when true permeability is zero. Include posterior or likelihood support at zero. Keep signal-only tests distinct from fits that used both windows. Report whether the fit itself is acceptable.
4. Produce clean minimal figures, a compact table of known versus recovered quantities, machine-readable outputs, reproducible commands and REPORT.md. Have the Terra auditor independently reproduce key numbers and look for sampling, geometry, rate or averaging errors. Resolve discrepancies explicitly. Finish in chat with what was learned, what would contradict the proposed interpretation and whether the result changes Paper 1. Do not generalize synthetic results to human metabolic activity or glioma.
