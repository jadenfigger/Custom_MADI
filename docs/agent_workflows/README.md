# Agent workflows

Reusable prompts and templates for running this repository with agents (Claude Code, Codex, subagents).
Routing for the current project state lives in [`AGENTS.md`](../../AGENTS.md); decisions live in
[`research_decision_record.md`](../../research_decision_record.md) at the repo root.

## Repository zones

| Zone | Where | What belongs there | Who may change it |
|---|---|---|---|
| **1. Root governance** | `research_decision_record.md`, `pi_briefs/`, `PI_WORKFLOW_GUIDE.md`, `AGENTS.md`, `CLAUDE.md`, `docs/agent_workflows/`, `docs/provenance/` | The decision record, dated PI briefings, the PI cheat sheet, routing and operating rules, provenance logs | Agents propose (diffs, `status: proposed` entries); the PI accepts (via [`pi_signoff_and_sync.md`](pi_signoff_and_sync.md)) |
| **2. Active exploration** | `analysis/<YYYY-MM-DD_slug>/` (older folders keep their existing names) | One folder per investigation: code, configs, results, reports, and a `STATUS.md` from [`STATUS_TEMPLATE.md`](STATUS_TEMPLATE.md) | Agents, freely, inside the folder they were assigned |
| **2a. Sandbox** (un-audited sub-zone) | `analysis/sandbox/<YYYY-MM-DD_slug>/` on branch `sandbox/<slug>-YYYY-MM` | Track 0 exploratory sprints: scripts, `LAB_NOTES.md`, `TRIAGE_MEMO.md`, a `STATUS.md` stamped `Track: exploratory`. Class 2 only; never sealed, audited or folded into the decision record ([`exploratory_sprint.md`](exploratory_sprint.md)) | Agents, freely, inside the sprint folder |
| **3. Historical archive** | `archive/` | Finished or abandoned investigations and superseded plans, kept for provenance | Only through an approved [housekeeping sweep](housekeeping_archive_sweep.md) |

Sealed/preregistered studies (anything with a `prereg.md` or `gate/GO.json`) are read-only once run:
never edit their `src/`, `tests/`, `config/`, `cli.py` or `prereg.md`.

## When agents act on their own vs. when the PI must approve

**Agents act without asking:**
- Reading anything not denied in `.claude/settings.json` or by `AGENTS.md`.
- Creating a new `analysis/<YYYY-MM-DD_slug>/` folder with a `STATUS.md`, and writing code/results inside it
  (or, on a `start exploratory sprint` trigger, an `analysis/sandbox/<YYYY-MM-DD_slug>/` folder).
- Re-running tests and read-only verification scripts (`PYTHONDONTWRITEBYTECODE=1`, `pytest -p no:cacheprovider`).
- Writing proposals: a dossier, a `proposed_rdr_patch.diff`, a dry-run move plan, a new dated briefing in `pi_briefs/`.
- Local commits on a non-`main` branch when the task says to commit.

**PI approval required:**
- Any edit to `research_decision_record.md` (only via [`pi_signoff_and_sync.md`](pi_signoff_and_sync.md) after the PI replies `apply`), setting an entry to `status: accepted`, or resolving a `[BLOCKER - NEEDS PI DECISION]`.
- Applying any decision-record patch (including one still marked `status: proposed`): only through `accept RDR update`.
- Deciding whether a result is an operational check-in or a major phase (see [`milestone_reconciliation.md`](milestone_reconciliation.md#when-to-use-this-workflow)).
- Moving folders into `archive/`, deleting files, or rewriting history.
- Merging to `main`, pushing (the GitHub repo is public), or spending cluster/scanner/cohort resources.
- Changing `.gitignore`, `.claude/settings.json` deny rules, `madi/`, `scripts/`, `tools/` or `docs/papers/`.

## PI triggers

The PI starts most workflows with a short trigger phrase; the table lives in
[`AGENTS.md`](../../AGENTS.md) (`## PI trigger routing`) and the PI's cheat sheet is
[`PI_WORKFLOW_GUIDE.md`](../../PI_WORKFLOW_GUIDE.md). Without a trigger, agents just answer.

## Spawning subagents with these workflows

Each workflow file is a self-contained prompt. To use one:

1. **PI-launched:** open a fresh agent session at the repo root, paste the prompt section of the workflow
   file, and fill in the `<…>` placeholders (milestone name, folder paths, dates).
2. **Main-agent-launched:** the main agent reads the workflow file, fills the placeholders, and passes the
   filled prompt to a subagent (Agent/Task tool). The main agent keeps the decisions: it reviews the
   subagent's outputs against the workflow's completion checks before reporting to the PI.
3. For **blind** stages, the launcher hides routing context first with
   [`blind_audit_toggle.ps1`](blind_audit_toggle.ps1) `-Hide` (see
   [`milestone_reconciliation.md`](milestone_reconciliation.md)) and restores it afterwards with `-Restore`.

| Workflow | Use it when |
|---|---|
| [`STATUS_TEMPLATE.md`](STATUS_TEMPLATE.md) | Starting any new investigation folder |
| [`milestone_reconciliation.md`](milestone_reconciliation.md) | A study finishes and its result must be audited blind, then reconciled with the plan |
| [`housekeeping_archive_sweep.md`](housekeeping_archive_sweep.md) | `analysis/` has accumulated finished folders |
| [`run_next_experiment.md`](run_next_experiment.md) | `start the next test`: run the PI-authorized next experiment up to its cap, verify, brief |
| [`pi_signoff_and_sync.md`](pi_signoff_and_sync.md) | `record PI ruling: ...` / `accept RDR update`: the only route to edit the decision record |
| [`blind_audit_toggle.ps1`](blind_audit_toggle.ps1) | `-Hide` / `-Restore` / `-Status` routing context around a Stage 1 blind audit |
| [`pi_catchup_briefing.md`](pi_catchup_briefing.md) | The PI needs a plain-English update (adds a dated briefing in `pi_briefs/`) |
| [`literature_pipeline.md`](literature_pipeline.md) | Adding papers, grounding a question in the literature, or auditing the corpus and its preprints |
| [`exploratory_sprint.md`](exploratory_sprint.md) | `start exploratory sprint: <topic>` / `summarize sprint`: a 1–7 day Track 0 sandbox for generating and screening hypotheses; winners graduate only by a clean re-run |
