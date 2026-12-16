# Exchange identifiability · independent design review campaign · December 2026

**Status:** prepared 2026-12-16; no reviewer launched; no experiment executed.
**Branch:** `research/exchange-identifiability-2026-12`, base commit `3f7b119`.
**Object under review:** the three proposed exploratory experiments in `docs/MADI_research_prompts_2026-12-16.md`
(commit `1fcfdbd`), labelled here E-COH (`cohort-inversion`), E-RES (`residual-rank`) and E-WIN (`window-crossing`).

This campaign records no ruling, adopts no research direction and authorizes nothing. It does not change
`research_decision_record.md`. The project is on Hold (RDR PI rulings 2026-12-16). Running any of the experiments
needs its own PI trigger under [`exploratory_sprint.md`](../../agent_workflows/exploratory_sprint.md), and any result
would be Class 2 only.

## Contents

| Path | Purpose | State |
|---|---|---|
| [`review_packet.md`](review_packet.md) | Common packet given to every reviewer: problem, definitions, acquisition, findings on record, evidence limits, constraints, the three proposals verbatim, prior work index | ready |
| [`reviewer_prompts/`](reviewer_prompts/) | Six standalone reviewer prompts, one per lens | ready |
| [`reviews/`](reviews/) | One report per reviewer, written by that reviewer only | empty |
| [`reconciliation/`](reconciliation/) | Comparison and verification of the six reports | empty |
| [`synthesis/`](synthesis/) | Summary of the reconciled review for the PI | empty |
| [`experiment_prompts/`](experiment_prompts/) | Revised experiment prompts, if the PI asks for them | empty |

## Reviewers

| ID | Lens | Prompt | Report | Reading order |
|---|---|---|---|---|
| R1 | Mathematical validity | [`R1_mathematical_validity.md`](reviewer_prompts/R1_mathematical_validity.md) | `reviews/R1_mathematical_validity.md` | E-COH, E-RES, E-WIN |
| R2 | Diffusion physics | [`R2_diffusion_physics.md`](reviewer_prompts/R2_diffusion_physics.md) | `reviews/R2_diffusion_physics.md` | E-RES, E-WIN, E-COH |
| R3 | Identifiability | [`R3_identifiability.md`](reviewer_prompts/R3_identifiability.md) | `reviews/R3_identifiability.md` | E-WIN, E-COH, E-RES |
| R4 | Duplication of previous work | [`R4_prior_work_overlap.md`](reviewer_prompts/R4_prior_work_overlap.md) | `reviews/R4_prior_work_overlap.md` | E-COH, E-WIN, E-RES |
| R5 | Scientific value | [`R5_scientific_value.md`](reviewer_prompts/R5_scientific_value.md) | `reviews/R5_scientific_value.md` | E-RES, E-COH, E-WIN |
| R6 | Adversarial criticism | [`R6_adversarial.md`](reviewer_prompts/R6_adversarial.md) | `reviews/R6_adversarial.md` | E-WIN, E-RES, E-COH |

The six reading orders are the six permutations of the three experiments, so each experiment is read first, second
and third by exactly two reviewers.

Every prompt requires the same report structure: verdict per experiment with confidence, findings with severity
and `path:line` evidence, at least one pre-stated falsification attempt per experiment, numbered recommendations,
optional replacement experiments (at most one per experiment), packet issues, and limits of the review. The report
body is capped at 1,500 words.

## Independence and anchoring controls

- **Withheld from reviewers:** the source document's table of what earlier work leaves open, its section mapping
  outcomes to funding choices, and its unrelated decision-record instruction (resolved by the PI on 2026-12-16).
  The packet lists every prior investigation that table cites, neutrally, in §8. Reviewers are told not to open the
  source document.
- **Verbatim proposals:** packet §7 reproduces each experiment's trigger and body, plus the three paragraphs common
  to all three, from commit `1fcfdbd` (source lines 46–62, 68–86, 92–108). Every non-empty source line was checked
  to appear unchanged in the packet when it was prepared.
- **No preferred explanation:** the packet lists the explanations the accepted record keeps open without ranking
  them and adds none.
- **Isolation:** each reviewer runs in a fresh session with only the packet and its own prompt, may not read other
  reports or later-stage folders, auto-memory or the source document, and may not spawn agents.
- **No execution:** reviewers may read evidence, derive, inspect library arrays read-only and run small toy
  calculations outside the repository. They may not run any step of the proposed experiments or fit any signals.

## Launching reviewers

Not done in this preparation step. When the PI decides to launch:

1. Open six fresh Claude Code sessions at the repository root on this branch, with the same model and settings.
   Do not fork any of them from this or another conversation.
2. Paste the full contents of one prompt file into each session.
3. Each reviewer writes only its own file in `reviews/`. Reviewers do not commit; whoever coordinates commits the
   six reports together once all are present, without editing them.
4. Begin reconciliation only after all six reports exist.

## Later stages

The folders below exist so the outputs have fixed locations. Their method is decided when each stage is launched;
this preparation predetermines no outcome.

- `reconciliation/`: compare the six reports, re-check cited evidence, and record agreements, disagreements and
  unverified claims, including any packet issues reviewers raise.
- `synthesis/`: a short summary for the PI of the reconciled findings, the options the reviews support and their
  trade-offs.
- `experiment_prompts/`: revised or replacement experiment prompts, written only if the PI asks for them.
  A prompt stored here is not a launch authorization.

## Provenance

- Source of the proposals: `docs/MADI_research_prompts_2026-12-16.md` at `1fcfdbd`.
- Evidence state: `research_decision_record.md` and repository outputs at `3f7b119`.
- Before this campaign there was no `analysis/sandbox/` folder and no `sandbox/*` branch for these topics.
- The empty `README.md`, `review_packet.md` and folder skeleton present in the working tree before preparation
  were filled in place.
