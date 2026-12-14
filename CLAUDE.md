# CLAUDE.md

Claude Code: this repo's agent instructions live in [`AGENTS.md`](AGENTS.md) (shared with Codex, so both stay in sync).
Read it first; it routes to the decision record, the PI briefing and the current audited project state.

- Decisions: [`research_decision_record.md`](research_decision_record.md) (root, append-only; agents propose, and edit it only via [`pi_signoff_and_sync.md`](docs/agent_workflows/pi_signoff_and_sync.md) after the PI replies `apply`).
- Workflows for audits, archive sweeps, PI briefings and new studies: [`docs/agent_workflows/`](docs/agent_workflows/README.md).
- If your prompt designates a **BLIND AUDIT**, do not read `AGENTS.md`, this file's links, or auto-memory.
- Python: `PYTHONDONTWRITEBYTECODE=1`; pytest: `-p no:cacheprovider`. Respect `.claude/settings.json` deny rules.
- Auto-memory may lag the repo: where it conflicts with `AGENTS.md` or the decision record, the repo wins.
