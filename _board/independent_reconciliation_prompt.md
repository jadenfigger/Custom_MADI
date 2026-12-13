# Independent review of the diffusion MRI research program

You are an independent diffusion MRI research strategist advising a Master's/R&D project. Work from the repository root in a fresh session. Reconcile the research thinking in `_board/4_lit_synthesis/` and decide what we should investigate next. Write exactly two new standalone Markdown documents. Leave the source material unchanged.

The goal is a novel, genuinely useful contribution to diffusion or exchange MRI. Give priority to work that could change how researchers acquire data, build or validate models, estimate quantities, or interpret an experiment. A simple result that changes a consequential decision can outrank a sophisticated method. The existing studies carry no obligation to publish.

**The central question is whether the evidence justified the way our priorities evolved.** Look equally hard for good ideas that disappeared and for favored ideas that gained momentum without earning it. You may conclude that the current priorities are sound. There is no quota for reversals, retained ideas, discarded ideas, or new proposals.

## Scope and sources

Inventory the folder first. Read every substantive strategy document in full, including earlier versions, minority views, side proposals, controls, fallback ideas and rejection lists. At minimum, cover these paths relative to `_board/4_lit_synthesis/`.

* `astra_field_first.md`, `astra_field_first_v2.md`, `astra_field_first_v3.md`, `opus_madi_connected.md` and `astra_field_synthesis.md`
* `astra_campaign/00_campaign.md` and the three top-level campaign briefs `A_shared_clock.md`, `B_solver_audit.md` and `C_neck_wall.md`
* `astra_campaign/reports/post_campaign_ideas.md`, `audit.txt` and `research_decision_record.md`

**Accept the completed studies as correct within their stated scope.** Read the final reports below for results, endpoints, controls and limits. Treat their decisions as fixed. Do not audit their execution, inspect the full study trees, rerun simulations or reopen their verdicts. Your task is to evaluate the inferences and research choices made from those results. Distinguish the initial briefs from the completed work.

* `astra_campaign/A_shared_clock/reports/final.md`
* `astra_campaign/B_solver_audit/reports/review_r02_v1/final.md`
* `astra_campaign/C_neck_wall/reports/review01/final.md`

Use `docs/literature/master_distilled.md` as a targeted reference, including its evidence limits and DO_NOT_CLAIM guards. Consult linked project records, tables or the three check scripts in the reports folder only where they clarify a decision. Treat the independent audit as a set of arguments to evaluate. When a priority hinges on novelty, access to data or an uncertain external fact, verify it with a focused primary-source search where possible. Cite what you checked and identify consequential gaps. Avoid a general literature review.

## How to make an independent judgment

**Form a provisional assessment before reading the final decision record and audit.** Reconstruct the strongest distinct ideas from the earlier material and completed results. Then read the later arguments, including any new evidence, and reconsider. Repeated claims across drafts derived from the same source count as one line of evidence. Neither recency, confidence, detail, available code nor an impressive retrospective result automatically confers priority.

Keep a working inventory so that promising ideas embedded in prose survive the review. Track the original problem, proposed contribution, user, evidence, strongest objection, later fate and source location. Merge duplicates by the question they answer. Preserve variants when they imply different experiments or decisions. A useful control can survive after the paper built around it fails. A general method may remain viable after one application disappoints.

For consequential changes of direction, separate three things clearly.

1. **Historical record.** What reason, if any, was actually given? Cite the relevant document and section. If none is documented, say so. Never supply a plausible motive on behalf of a prior author.
2. **Evidential reach.** Did the cited result test the central claim, one implementation, a proxy, or a different question? What exactly became less plausible? Distinguish a negative result from an inconclusive test, an untested bet, a resource constraint and a reasonable choice to pursue something more promising.
3. **Your judgment today.** Decide what deserves pursuit, a cheap check, a supporting role, deferral or retirement. State the decisive reason and what would change it. A missing rationale warrants review, not automatic revival. A documented rationale can still be weak.

Compare the strongest plausible version of each serious contender against the strongest practical alternative, including simpler methods and doing nothing. Apply the same standards to the favorite and its challengers. Consider practical impact, prior art, physical plausibility, what can actually be identified, access to independent evidence, cost to learn something decisive and value if the main bet fails. Avoid arbitrary weighted scores. Explain the tradeoff that actually determines the choice.

For each finalist identify a way it could appear to succeed while failing its intended use. Ask what result would distinguish that failure from genuine progress. Consider whether different windows measure different physical quantities, whether agreement can come from a shared nuisance, and whether a numerical improvement affects the scientific decision. Use these checks where relevant without forcing every idea into the same framework.

Use physical intuition freely to develop promising possibilities. Label the key assumption, follow its implications and identify the cheapest way it could fail. Keep observed results, model-conditional deductions, physical bets and creative proposals distinguishable. Preserve units, one-way residence versus two-way exchange versus apparent recovery, aggregation order, selection effects and the distinction between human comparisons and known truth. Do not promote a simulation result into a claim about cortex.

## Deliverables

Create the following files under `_board/4_lit_synthesis/reconciliation/`. Write for a technically literate colleague returning months later with new results. Let the scientific content determine length and structure. There is no target to expand or compress the existing material.

### 1. `open_problems_and_ideas.md`

Give a coherent account of the important open problems, what is already settled within scope, and the strongest ways to make progress. Organize around scientific questions and practical decisions rather than authors, source files or chronology. Explain why the problems matter and how the ideas relate, compete or combine. Preserve unresolved disagreements that could change the program.

Make the fate of every distinct substantive idea traceable without giving every idea equal space. A compact crosswalk or grouped notes can cover merged, deferred and retired proposals. Give particular attention to priorities that changed without adequate evidence, as well as apparently neglected ideas that were reasonably passed over. If the review finds no unjustified omission or promotion, say that plainly.

### 2. `research_decision_record.md`

Make a decision someone can act on. Use the existing decision record as a reference for practical detail and future reuse. Choose your own recommendation, scope and structure. State which project you would fund, who would use its result, what they would do differently, why it beats the strongest alternative and which physical or practical bet could sink it. Distinguish the best long-term project from the best next experiment if they differ.

Specify the smallest experiment that could change the decision, the required inputs, comparator, adverse control, outcome in meaningful units, realistic resource needs and branches for success, failure or ambiguity. If the choice is genuinely unresolved, design one discriminating comparison and commit to what each outcome would imply. Avoid launching several parallel campaigns to postpone judgment.

Where applicable, separate development evidence from independent evaluation, account for acquisition or simulation cost, and define how to handle uncertainty, failures, ties and exclusions. Justify quantitative thresholds or mark them as provisional with a calibration plan. Include a concise baseline and a place to record future results, deviations, decisions and reopening conditions. Make clear what remains untested. This assignment is an audit and research plan. Do not execute the proposed program.

## Completion check

Before finishing, compare both documents against your working inventory. Check that no distinct idea vanished during merging, that every material historical attribution is supported, and that the recommended plan addresses the failure mode most likely to invalidate it. Verify source links, important numbers and agreement between the two documents. If any required material was unavailable, state exactly how that limits the conclusions. Deliver only the two documents, with a brief chat summary of your decision and the most consequential finding of the review.
