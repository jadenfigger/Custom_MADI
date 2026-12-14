# PI Quick Guide — Running Research & AI Agents in This Repo

Use this guide to keep experiments reproducible, avoid local minima, and stop agent sprints from cluttering the project.

---

## 1. Where Everything Lives (The 3 Zones)

| Zone | Path | Purpose | Who Edits It |
|---|---|---|---|
| **Governance (Source of Truth)** | `research_decision_record.md`<br>`PI_BRIEFING.md`<br>`AGENTS.md` / `CLAUDE.md`<br>`docs/agent_workflows/` | Active scientific plan, plain-English status, agent routing rules, and reusable prompts. | Agents draft diffs/updates; **only you approve** changes to the decision record. |
| **Active Exploration** | `analysis/<YYYY-MM-DD_slug>/` | One self-contained folder per test, simulation, or brainstorm—each with a 10-line `STATUS.md`. | Agents work freely inside the active folder. |
| **Historical Archive** | `archive/` (plus legacy strategy dirs listed in `AGENTS.md`) | Completed, superseded, or abandoned analyses kept for provenance. | Moved **only** during approved housekeeping sweeps (`git mv`). |

**Protected paths (never read by agents):** `data/subjects/**`, `**/truth_secret/**`, `**/truth_cache/**` (enforced in `.claude/settings.json`).

---

## 2. What to Do in the 4 Common Situations

### A. Starting a New Experiment or Analysis
Give the agent a short scope and point it to the template:
> *"Create a new folder `analysis/<YYYY-MM-DD_short_name>/` with a `STATUS.md` from `docs/agent_workflows/STATUS_TEMPLATE.md`. Run Python with `PYTHONDONTWRITEBYTECODE=1` and pytest with `-p no:cacheprovider`. Keep all outputs inside that folder and update `STATUS.md` when finished."*

*If the test has a preregistered primary question plus later exploratory follow-ups:* keep them in separate subfolders (e.g., `results/` vs. `results/amendment/`) and record the split in a short `MANIFEST.md` so nothing gets conflated later.

### B. Catching Up After a Fast Sprint (When You Lose Track)
Open a fresh agent session and run:
> *"Follow `docs/agent_workflows/pi_catchup_briefing.md` to refresh `PI_BRIEFING.md` in plain English, covering all recent `STATUS.md` files and audits since the last update."*

Read `PI_BRIEFING.md` (10–15 min) before making any new scientific decisions.

### C. Finishing a Major Phase (Preventing Local Minima)
Never let the same agent that ran an experiment decide what it means. Run the two-stage workflow in `docs/agent_workflows/milestone_reconciliation.md`:

1. **Stage 1 — Blind Evidence Audit (fresh local session, ideally a different model family than Stage 2):**
   * Hide `AGENTS.md` and Claude auto-memory first (PowerShell commands in Section 3 below).
   * Have the auditor recompute metrics from raw files (`verify_*.py`), check input hashes, and lock an independent JSON verdict **before** reading any narrative reports or brainstorm notes.
   * Restore `AGENTS.md` and memory immediately afterward, then commit Stage 1 outputs on a branch.
2. **Stage 2 — Independent Reconciler (fresh GPT-6.3 Astra / frontier session):**
   * Reads the blind audit + brainstorm notes first, *then* `research_decision_record.md` and prior agent notes.
   * Produces a dossier + `proposed_rdr_patch.diff` (never edits `research_decision_record.md` directly), evaluating at least **3 distinct options** (plan-aligned, brainstorm synthesis, and a non-local structural alternative).
3. **Stage 3 — Your Sign-Off:**
   * Verify any new load-bearing calculation locally, decide any `[BLOCKER - NEEDS PI DECISION]` items, apply the diff, flip `status: proposed` → `status: accepted`, and sync `AGENTS.md` + Claude `MEMORY.md` so future sessions inherit the new truth.

### D. Cleaning Up Clutter (Every 3–4 Weeks)
Open a fresh session and run:
> *"Run Phase 1 (Dry Run only) of `docs/agent_workflows/housekeeping_archive_sweep.md`. Do not move any files yet."*

Review the proposed move table, then reply *"Approve moves"* (or adjust) so the agent runs `git mv`, checks for broken links, and updates `AGENTS.md` and `index.md`.

### E. Literature Search or Adding Papers ###
Add papers: "Run Mode A of docs/agent_workflows/literature_pipeline.md on [DOI/URL or files in docs/papers/uploads/]."

New literature search: "Run Mode B of docs/agent_workflows/literature_pipeline.md for [your topic/question]."

Audit & upgrade preprints: "Run Mode C of docs/agent_workflows/literature_pipeline.md."

---

## 3. Copy-Paste Commands for Safe Local Runs

**Hide verdict/memory files before a Stage 1 Blind Audit (PowerShell, repo root):**
```powershell
Move-Item AGENTS.md "$env:TEMP\AGENTS.md.stage1hold"
Rename-Item "$env:USERPROFILE\.claude\projects\C--Miscellaneous-Coding-Projects-Python-mri-processing-processing-madi-gpu-Custom-MADI\memory" memory.stage1hold
```

**Restore immediately after Stage 1 finishes:**
```powershell
Move-Item "$env:TEMP\AGENTS.md.stage1hold" AGENTS.md
Rename-Item "$env:USERPROFILE\.claude\projects\C--Miscellaneous-Coding-Projects-Python-mri-processing-processing-madi-gpu-Custom-MADI\memory.stage1hold" memory
```
*(Fallback if `%TEMP%` is ever cleared: `git restore AGENTS.md`.)*

**Clean-tree Python & pytest (prevents `__pycache__` and `.pytest_cache` dirt):**
```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
python -B <script.py>
python -m pytest -q -p no:cacheprovider <test_path>
```

**Safe branch pattern for audits, reconciliations, or reorganizations:**
```powershell
git checkout -b <type>/<short-name>-YYYY-MM
# Commit audit/reconciliation files on the branch first.
# Merge to main only after you verify and accept:
git checkout main
git merge --no-ff <type>/<short-name>-YYYY-MM
```

---

## 4. Five Rules That Protect the Science

1. **Numbers before prose:** Never trust an agent's summary report (`final.md`, `README.md`) without a standalone script recomputing headline metrics from raw files.
2. **Preregistered vs. exploratory stays split:** Exploratory follow-ups can nominate a challenger for a fresh test, never retroactively flip a preregistered outcome.
3. **Primary papers beat distilled notes:** Treat `docs/literature/distilled/master_distilled.md` as a search index only. Any literature claim that justifies a major pivot must be checked directly against `docs/papers/extracted/` or `docs/papers/raw_fetched/`.
4. **Always check for false success:** For any winning method, ask *"how could this look good in-bank while failing on real or shifted data?"* (e.g., memorizing dictionary nodes, selection bias, shared nuisances, or uncancelled MC error).
5. **Sync memory after every major decision:** Whenever `research_decision_record.md` changes, update the short state summary in `AGENTS.md` and Claude's `MEMORY.md` in the same session so future agents don't revert to stale conclusions.

---

## 5. What Agents Do vs. What Only You Decide

* **Delegate freely to agents:** Writing/running analysis and verification scripts, drafting `STATUS.md` and `PI_BRIEFING.md`, auditing raw numbers, checking primary papers, proposing RDR diffs, and preparing archive dry-runs.
* **Keep strictly as PI decisions:** Choosing the scientific target/claim and error tolerances, judging whether a mathematical counterexample is biologically realistic, authorizing significant cluster/scanner compute, accepting `research_decision_record.md` updates, and merging governance branches to `main`.