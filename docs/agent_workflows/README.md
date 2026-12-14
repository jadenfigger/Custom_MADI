# Agent workflows

Reusable prompts and templates for running this repository with agents (Claude Code, Codex, subagents).
Routing for the current project state lives in [`AGENTS.md`](../../AGENTS.md); decisions live in
[`research_decision_record.md`](../../research_decision_record.md) at the repo root.

## Repository zones

| Zone | Where | What belongs there | Who may change it |
|---|---|---|---|
| **1. Root governance** | `research_decision_record.md`, `PI_BRIEFING.md`, `AGENTS.md`, `CLAUDE.md`, `docs/agent_workflows/`, `docs/provenance/` | The decision record, the PI briefing, routing and operating rules, provenance logs | Agents propose (diffs, `status: proposed` entries); the PI adopts |
| **2. Active exploration** | `analysis/<YYYY-MM-DD_slug>/` (older folders keep their existing names) | One folder per investigation: code, configs, results, reports, and a `STATUS.md` from [`STATUS_TEMPLATE.md`](STATUS_TEMPLATE.md) | Agents, freely, inside the folder they were assigned |
| **3. Historical archive** | `archive/` | Finished or abandoned investigations and superseded plans, kept for provenance | Only through an approved [housekeeping sweep](housekeeping_archive_sweep.md) |

Sealed/preregistered studies (anything with a `prereg.md` or `gate/GO.json`) are read-only once run:
never edit their `src/`, `tests/`, `config/`, `cli.py` or `prereg.md`.

## When agents act on their own vs. when the PI must approve

**Agents act without asking:**
- Reading anything not denied in `.claude/settings.json` or by `AGENTS.md`.
- Creating a new `analysis/<YYYY-MM-DD_slug>/` folder with a `STATUS.md`, and writing code/results inside it.
- Re-running tests and read-only verification scripts (`PYTHONDONTWRITEBYTECODE=1`, `pytest -p no:cacheprovider`).
- Writing proposals: a dossier, a `proposed_rdr_patch.diff`, a dry-run move plan, a draft `PI_BRIEFING.md`.
- Local commits on a non-`main` branch when the task says to commit.

**PI approval required:**
- Setting any decision-record entry to `status: adopted`, or resolving a `[BLOCKER - NEEDS PI DECISION]`.
- Applying a decision-record patch that changes recommendations (applying it with `status: proposed` intact is fine when the task says so).
- Moving folders into `archive/`, deleting files, or rewriting history.
- Merging to `main`, pushing (the GitHub repo is public), or spending cluster/scanner/cohort resources.
- Changing `.gitignore`, `.claude/settings.json` deny rules, `madi/`, `scripts/`, `tools/` or `docs/papers/`.

## Spawning subagents with these workflows

Each workflow file is a self-contained prompt. To use one:

1. **PI-launched:** open a fresh agent session at the repo root, paste the prompt section of the workflow
   file, and fill in the `<…>` placeholders (milestone name, folder paths, dates).
2. **Main-agent-launched:** the main agent reads the workflow file, fills the placeholders, and passes the
   filled prompt to a subagent (Agent/Task tool). The main agent keeps the decisions: it reviews the
   subagent's outputs against the workflow's completion checks before reporting to the PI.
3. For **blind** stages, the launcher hides routing context first (see
   [`milestone_reconciliation.md`](milestone_reconciliation.md)) and restores it afterwards.

| Workflow | Use it when |
|---|---|
| [`STATUS_TEMPLATE.md`](STATUS_TEMPLATE.md) | Starting any new investigation folder |
| [`milestone_reconciliation.md`](milestone_reconciliation.md) | A study finishes and its result must be audited blind, then reconciled with the plan |
| [`housekeeping_archive_sweep.md`](housekeeping_archive_sweep.md) | `analysis/` has accumulated finished folders |
| [`pi_catchup_briefing.md`](pi_catchup_briefing.md) | The PI needs a plain-English update (refreshes root `PI_BRIEFING.md`) |
| [`literature_pipeline.md`](literature_pipeline.md) | Adding papers, grounding a question in the literature, or auditing the corpus and its preprints |
