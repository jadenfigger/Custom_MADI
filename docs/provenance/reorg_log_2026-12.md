> **Provenance (moved 2026-12-13).** This was the root `research_decision_record.md` until 2026-12-13, when the
> active decision record was promoted from `analysis/astra_campaign/reports/` to the repo root. Content below is unchanged.

# Research decision record (append-only)

Human decisions only. Each entry: ID, date, decision, evidence paths (tier-1 where possible), status
(`adopted` | `proposed` | `superseded-by RDR-NNN`). Never edit an existing entry; supersede it with a new one.
Agent memos elsewhere (e.g. `analysis/reconciliation/audits/independent_review_2026-12-12.md`,
`analysis/astra_campaign/reports/research_decision_record.md`) are NOT entries here unless restated below
and marked `adopted` by the human.

## RDR-001 · 2026-12-13 · Repository reorganization
- Decision: `_board/` Stage 0–4 material archived to `archive/board_2026-12/`; Phase 1 dictionary screen and
  reconciliation notes moved to `analysis/reconciliation/`; astra campaign moved to `analysis/astra_campaign/`;
  this file becomes the official decision log; `AGENTS.md` is the agent entry point.
- Branches `claude/gallant-sutherland-55f39f` and `wip/stash-0-20261206` not merged (superseded / debug code);
  preserved as tags `archive/*`. Pre-reorg state preserved as tags `backup/*-pre-reorg-2026-12-13`.
- `docs/literature/` kept local-only (not published).
- Evidence: `archive/board_2026-12/REORG_AND_GIT_PLAN.md`
- Status: adopted (approved in chat, 2026-12-13)
