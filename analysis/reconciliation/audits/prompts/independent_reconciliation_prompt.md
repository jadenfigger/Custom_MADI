
You are an independent diffusion MRI research strategist and decision auditor. Reconcile our Phase 1 dictionary-screen results, the independent blind audit, post-Phase-1 brainstorming, and the previous agent's recorded thoughts against the active plan in `"C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\analysis\astra_campaign\reports\researc`.

The goal is a novel, genuinely useful contribution to diffusion or exchange MRI that changes how researchers acquire data, build or validate models, estimate quantities, or interpret an experiment. Existing studies carry no obligation to publish. The central question is whether the evidence justifies how our priorities are evolving: look equally hard for good ideas or useful controls that disappeared and for favored ideas that gained momentum without earning it. There is no quota for reversals, retained ideas, discarded ideas, or new proposals.

## Assignment & Definition of Done
Write exactly two new files inside `analysis/reconciliation/audits/reconciliation_2026-12/` and leave all source files unchanged:
1. `analysis/reconciliation/audits/reconciliation_2026-12/reconciliation_dossier.md`
2. `analysis/reconciliation/audits/reconciliation_2026-12/proposed_rdr_patch.diff` (a unified diff against `"C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\analysis\astra_campaign\reports\researc` — do NOT modify the original file directly).

Work autonomously until both files are written and all verification checks pass. Do not stop after an outline or partial draft.

## Primary Inputs & Reading Order
To avoid anchoring on the latest narrative, read in this order:
1. **First (blind evidence + raw ideas):**
   - `analysis/reconciliation/phase1_dictionary_screen/MANIFEST.md`
   - `analysis/reconciliation/audits/phase1_blind_2026-12/phase1_blind_audit.md`
   - `analysis/reconciliation/audits/phase1_blind_2026-12/independent_branches.json`
   - `analysis/reconciliation/audits/phase1_blind_2026-12/verify_phase1.py`
   - `analysis/reconciliation/working_notes/estimator_brainstorm/` (under `analysis/reconciliation/working_notes/estimator_brainstorm/`)
   Form a provisional view of the strongest distinct directions from the blind audit and brainstorm before reading Step 2.
2. **Second (current plan + prior agent synthesis):**
   - `"C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\analysis\astra_campaign\reports\researc`
   - C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\analysis\reconciliation\working_notes
   Reconsider your provisional view against these arguments and note where they agree or collide.

## Conditional Context & Boundary Rules
- Follow `AGENTS.md` routing for active vs. stale documents. Do NOT read historical strategy folders (`docs/strategy_2026-11/`, `docs/council_review_2026-11/`, `archive/board_2026-12/`, `analysis/post_abstract_strategy/`, `analysis/independent_review_2026_12_06/`) unless `"C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\analysis\astra_campaign\reports\researc` explicitly cites a specific file for provenance.
- Do NOT read prior audit drafts in `analysis/reconciliation/audits/` outside `phase1_blind_2026-12/` and `reconciliation_2026-12/` (skip `independent_review_2026-12-12.md`).
- Never read `data/subjects/**`, `**/truth_secret/**`, `**/truth_cache/**`, or `analysis/adaptive_protocol/node_modules/`.
- Use `index.md` only to locate a specific path you cannot find directly.
- Use `docs/literature/distilled/master_distilled.md` (including its evidence limits and DO_NOT_CLAIM guards) only as a targeted reference. **Hard citation rule:** Any literature claim used to justify a recommended decision or kill a candidate path must be verified directly against the primary paper in `docs/papers/extracted/` or `docs/papers/raw_fetched/` (citing exact paper and section); otherwise tag it `[SECONDARY-UNVERIFIED]`.

## Mandatory Blind-Audit Findings You Must Explicitly Rule On
Your reconciliation MUST directly address these five findings from `phase1_blind_audit.md` rather than treating `reports/final.md` or the brainstorm's premises as settled:
1. **Unidentified estimator shortfall (High):** The matching-bound ceiling (0.669–0.794 at n16) is a necessary upper bound at 5% safety, not an attainable joint decision rule, and realized calls target 2.5% on CAL. Evaluate explicitly whether the estimator brainstorm is assuming a large recoverable gap that may not exist.
2. **MC-cancellation fragility (Moderate-to-High):** After cancelling shared entries and reoptimizing matching graphs, the max n64 ceiling fell from 0.903 to 0.782 on DEV (crossing Branch 4 < 0.80) and from 0.926 to 0.822 on EVAL. Rule on whether paired-simulation/MC covariance must be resolved before or alongside any estimator work.
3. **Branch 7 correction (High):** Simple contrast (`C` = 0) failed against equal-budget fitted methods (`P REF` = 0.1243, `P ORD` = 0.1144); incorporate the corrected ruling into `proposed_rdr_patch.diff`.
4. **Exploratory `b1500` (Amendment A1) limits:** Keep Class 2 strictly separate from Class 1. Account for `A2+1500` being a 160→192 DWI addition (not a fixed-budget swap), `Cnv+1500r19-3450` outscoring `A2+1500` on EVAL ORD (0.2126 vs 0.1973), and `A4+1500` ORD dropping slightly.
5. **Holdout & `TW` provenance fixes:** Ensure `proposed_rdr_patch.diff` corrects overstatements about complete adverse-row holdout and `TW` being "true-noise" at primary precision (`n=1` width = 4× `n=16` SD).

## Epistemic, Verification & dMRI Physics Rules
- **Verify load-bearing numbers programmatically:** You may rely on `independent_branches.json` (already `--check` verified) and run targeted read-only Python checks (with `PYTHONDONTWRITEBYTECODE=1`) against raw files in `analysis/reconciliation/phase1_dictionary_screen/results/` when checking any new claim from the brainstorm or prior agent's thoughts. Do not re-hash the 15 GB library. Leave no `__pycache__` or cache files behind.
- **Separate three things for every consequential change of direction:**
  1. *Historical record:* What reason, if any, was actually given (cite exact doc/section; never invent a motive)?
  2. *Evidential reach:* Did the result test the central claim, one implementation, or a proxy? Distinguish a negative result from an inconclusive test, an untested bet, or a resource constraint.
  3. *Judgment today:* Pursue, run a cheap check, assign a supporting role, defer, or retire—and state what evidence would reverse that call.
- **dMRI physics & false-success checks:** For every serious contender, identify one concrete way it could *appear to succeed while failing its intended use* and the test that separates that failure from genuine progress. Preserve units, one-way residence vs. two-way exchange vs. apparent recovery, aggregation order, selection effects, shared nuisances across diffusion-time windows, and the boundary between simulation and human cortex. Keep observed results, model-conditional deductions, physical bets, and creative proposals strictly distinct.
- **Idea survival & anti-local-minima comparison:** Track distinct substantive ideas from the brainstorm, blind audit, and RDR so useful controls or general methods do not silently vanish during merging. Compare at least three structurally distinct candidate paths—avoiding arbitrary weighted scores and stating the decisive tradeoff instead:
  - **Option 1 (Plan-Aligned Incremental):** Minimal update to `research_decision_record.md` grounded in Class 1 preregistered outcomes plus the blind-audit corrections.
  - **Option 2 (Brainstorm-Driven Synthesis):** Strongest defensible synthesis of the post-Phase-1 estimator brainstorm and exploratory Amendment A1 evidence—explicitly stress-tested against the blind audit's unidentified-shortfall and MC-cancellation critiques.
  - **Option 3 (Non-Local / Structural Alternative):** A materially different scientific bet, estimator/decision framework, acquisition/encoding paradigm, or falsification-first pivot (including the possibility of establishing a tight achievable lower/upper bound on recoverable power or pivoting away from this 60→70 s⁻¹ packing-confounded framing altogether) drawn from the blind audit, information geometry / dMRI physics, or primary literature in `docs/papers/`.
- **Safe retry & blockers:** If a script fails or two sources conflict, diagnose the root cause once. If an ambiguity cannot be resolved from repository evidence, mark it `[BLOCKER - NEEDS PI DECISION]` rather than smoothing it over.

## Required Structure for `reconciliation_dossier.md`
1. **Executive Verdict (≤10 lines):** Recommended path, confidence level, single biggest risk of a local minimum or false-success trap, and top 1–3 decisions requiring PI sign-off. Distinguish the best long-term project from the best immediate next experiment if they differ.
2. **Rulings on the Five Blind-Audit Challenges:** Explicit verdict and program impact for each of the five mandatory findings above.
3. **Evidence & Claim Audit Table:** Every load-bearing claim from the brainstorm, previous agent's thoughts, and blind audit mapped to: `Claim` | `Origin Doc` | `Evidence Class (Primary / Amendment / Literature / Theoretical)` | `Verified Source` | `Status (Confirmed / Contradicted / Exploratory Only / Unverified)`.
4. **Conflict, Drift & Idea-Fate Crosswalk:** Every explicit or implicit tension across `research_decision_record.md`, the blind audit, the brainstorm, and the previous agent's thoughts—applying the 3-part split (*Historical record / Evidential reach / Judgment today*)—plus a compact fate tracker for every distinct idea/control (kept, merged, deferred, retired, or revived).
5. **Comparison of Options (1 vs. 2 vs. 3) + Strongest Practical Baseline:** Compare on physical/statistical soundness, support from preregistered vs. exploratory Phase 1 data, false-success failure mode, compute/engineering cost, and the decisive tradeoff (no weighted scores).
6. **Smallest Decisive Next Experiment:** Define the smallest experiment that could change the decision—required inputs, comparator, adverse control, separation of development vs. independent evaluation, outcome in meaningful units, realistic resource cost, explicit branches for success/failure/ambiguity, and kill criteria.
7. **What Remains Unproven:** Explicitly state what current evidence cannot establish before Phase 2 (including any `[BLOCKER - NEEDS PI DECISION]` items).
8. **Proposed Decision Record Updates:** Itemized summary of every addition, revision, deprecation, and reopening condition included in `proposed_rdr_patch.diff`, with rationale.

## Completion Check
Before finishing, verify that: (a) no distinct substantive idea vanished during merging, (b) every material historical attribution and primary-paper citation is verified, (c) `reconciliation_dossier.md` and `proposed_rdr_patch.diff` fully agree on every number, threshold, and branch, and (d) `git status --short` shows only your two new files in `analysis/reconciliation/audits/reconciliation_2026-12/`. Return a brief chat summary stating your decision and the single most consequential finding of the review.
