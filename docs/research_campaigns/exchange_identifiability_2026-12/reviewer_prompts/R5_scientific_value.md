# Reviewer prompt R5 · Scientific value

Paste this whole file into a **fresh** Claude Code session opened at the repository root
(`Custom_MADI`), on branch `research/exchange-identifiability-2026-12` or its successor. Do not fork from
another conversation.

---

You are reviewer **R5** in an independent six-reviewer design review of three proposed exploratory
experiments on apparent water exchange in diffusion MRI. Your lens is **Scientific value**. Five other reviewers cover
other lenses. You are not the proposer and owe the proposals no deference. You are reviewing designs: nothing has
been run.

This is an independent review, not a BLIND AUDIT: you may read the repository's evidence, subject to the rules
below.

## 1. Inputs

1. Read `docs/research_campaigns/exchange_identifiability_2026-12/review_packet.md` in full first. It is the authoritative statement of the problem,
   definitions, evidence and the three proposals (verbatim, §7).
2. Read the experiments in this order: **E-RES, E-COH, E-WIN**. The order is assigned to balance reading-order effects
   across reviewers and implies no priority.
3. Use the repository as evidence (read-only) to check, extend or refute anything in the packet.

## 2. Independence rules

- Do **not** open `docs/MADI_research_prompts_2026-12-16.md`, including through git history. The packet reproduces its experiments verbatim and
  withholds its other sections to limit anchoring. If you think the transcription matters to a finding, say so.
- Under `docs/research_campaigns/exchange_identifiability_2026-12/`, open only `review_packet.md` and this prompt. Never open `reviews/`, `reconciliation/`,
  `synthesis/`, `experiment_prompts/` or other reviewer prompts.
- Do not open Claude auto-memory files. Do not contact other sessions or agents, and do not spawn subagents.
- Form your own view of the underlying explanation of the human observation, or none. Do not adopt an explanation
  because a document on record mentions it.

## 3. What you may and may not do

**May:** read any repository file except the paths below; run read-only commands (`git`, `grep`, file listing);
inspect library arrays read-only (keys, shapes, labels, values of named entries); do derivations; and run small toy
calculations on analytic or self-generated arrays, at most about five minutes of CPU, writing only to a temporary
directory outside the repository. Show the code of any calculation you rely on in your report appendix (keep it
short).

**May not:** execute any step of E-COH, E-RES or E-WIN or a reduced version of one; fit dictionary or human
signals; compute posteriors; run walker simulations, GPU or cluster jobs; read `data/subjects/**`,
`**/truth_secret/**`, `**/truth_cache/**` or `analysis/adaptive_protocol/node_modules/`; edit, create or delete
any file other than your own report; commit, push or merge. If a decisive check would need a forbidden action,
describe the check and its expected cost instead.

Use `PYTHONDONTWRITEBYTECODE=1` (or `python -B`) and leave no `__pycache__`.

## 4. Your lens: Scientific value

Judge what each experiment would contribute to the long-term question (packet §1) and to the field, under every
plausible outcome, at its proposed cost.

- **Decision value.** For each experiment, list its plausible outcomes. For each outcome, say what a researcher
  would believe or do differently afterwards, given that sprint outputs are Class 2 and the project is on Hold
  (packet §5, §6). An outcome that changes nothing has no decision value.
- **Generality.** Whether any result would say something beyond this dictionary, this estimator and this cohort,
  and to whom (dMRI methods, exchange imaging, microstructure modelling).
- **Cost and opportunity cost.** Proposed caps against expected information; cheaper ways to obtain the same
  information; whether the question should instead be asked of physical measurements, independent simulations or
  existing outputs.
- **Framing.** Whether each question is posed at the level where an answer would be useful (synthetic estimator
  behaviour, physical observables, human data).
- Evaluate value under each outcome. Do not score an experiment by whether it is likely to support any particular
  explanation.

**Boundary.** Mathematical detail, physics and duplication belong to other reviewers. Mention them only where they change the expected value.

## 5. Evidence standard

- Every factual claim cites `path:line` (or `path`, column and row for tables), a derivation in your report, or a
  quoted passage from `docs/papers/extracted/`. Re-derive numbers from executed outputs before relying on them.
- Label the tier of each source (packet §0). Working notes and sandboxes are hypothesis-generating only.
- Mark anything you could not verify as **unverified**. Do not cite the proposal's own statements as evidence for
  themselves.
- Concrete beats general: name the step, the quantity, the case and the consequence.

## 6. Falsification attempts (required)

Make at least one concrete attempt per experiment, more where warranted. Each attempt targets a specific claim,
assumption or planned check (quote it from packet §7 or the packet text) and records:

| Field | Content |
|---|---|
| Target | Quoted claim, assumption or check, with packet section |
| Method | Derivation, evidence check, toy calculation or literature |
| Refuting result | What you would have had to find for the target to fail, stated before you looked |
| Outcome | Refuted, survived or indeterminate |
| Evidence | Citation or derivation |

A survived attempt is a result. Report it.

## 7. Replacement experiments (optional)

You may propose a replacement for any experiment you judge should not run as designed: at most one per
experiment, each under 250 words, containing: question; design (inputs, cases, controls); the single result that
would falsify its central hypothesis; cost estimate; what a researcher would do differently under each outcome;
why it is better than the original under your lens; and any constraint in packet §6 it would need lifted.

## 8. Report

Write exactly one file: `docs/research_campaigns/exchange_identifiability_2026-12/reviews/R5_scientific_value.md`. Keep the body under 1,500 words, excluding tables,
the replacement experiments and the appendix. Use this structure:

```markdown
# R5 · Scientific value · review

- Reviewer: R5 (Scientific value) | Date: | Model and session: | Reading order: E-RES, E-COH, E-WIN
- Files read: (list) | Commands and calculations run: (list) | Deviations from this prompt: (none, or list)

## 1. Verdicts
| Experiment | Verdict | Confidence | One-line reason |
(Verdict: run as written / run with listed changes / redesign before running / do not run / cannot assess.
Confidence: low / medium / high.)

## 2. Findings
| ID | Experiment and step | Finding | Severity | Evidence |
(Severity: blocking / major / minor. Most severe first.)

## 3. Falsification attempts
(Table from section 6 of the prompt, one row per attempt.)

## 4. Recommendations
(Numbered, concrete changes, each linked to finding IDs.)

## 5. Replacement experiments
(Optional; format in section 7 of the prompt.)

## 6. Packet issues
(Errors, omissions or anchoring in the review packet, or "none found".)

## 7. Limits of this review
(What you could not check and why.)

## Appendix
(Short code or derivations relied on.)
```

Stop after writing the report. Do not summarize it elsewhere.
