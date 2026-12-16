# PI Quick Guide — running research with agents in this repo

One-page cheat sheet. Full routing: [`AGENTS.md`](AGENTS.md). Workflows: [`docs/agent_workflows/`](docs/agent_workflows/README.md).

## 1. Where everything lives

| Zone | Path | Who edits it |
|---|---|---|
| **Governance** | [`research_decision_record.md`](research_decision_record.md) (RDR), [`pi_briefs/`](pi_briefs/) (dated briefings), [`AGENTS.md`](AGENTS.md) / [`CLAUDE.md`](CLAUDE.md), [`docs/agent_workflows/`](docs/agent_workflows/README.md), [`docs/INDEX.md`](docs/INDEX.md) | Agents draft; **only you approve** RDR changes (you reply `apply`) |
| **Active exploration** | `analysis/<YYYY-MM-DD_slug>/` with a `STATUS.md` (formal investigations) | Agents, inside their assigned folder |
| ↳ **Sandbox** (un-audited) | `analysis/sandbox/<YYYY-MM-DD_slug>/` on branch `sandbox/<slug>-YYYY-MM` (Track 0 sprints; Class 2 only, never enters the RDR) | Agents, freely, inside the sprint folder |
| **Archive** | `archive/` (+ legacy dirs listed in `AGENTS.md`) | Only through an approved housekeeping sweep |

Agents never read `data/subjects/**`, `**/truth_secret/**`, `**/truth_cache/**` (`.claude/settings.json`), nor `analysis/adaptive_protocol/node_modules/`.

## 2. Trigger phrases

Say these in a fresh session at the repo root. Anything else (questions, discussion, ideas) gets a
normal direct answer — no workflow.

| Say | What happens |
|---|---|
| `start the next test` | Make sure to create new branch and commit after run (see commands below). Runs the experiment the latest PI ruling authorizes, up to its cap; stops and asks if the cap or scope is unclear; pauses for `approved, run` before cluster/scanner use or agent-chosen specs; ends with a briefing (written by a fresh subagent) in `pi_briefs/` and a go/no-go question |
| `record PI ruling: <your ruling>` | Drafts a dated `### PI rulings` block for the RDR; applies only after you reply `apply`; syncs `AGENTS.md` and memory |
| `accept RDR update` | Stage 3 sign-off: re-verifies the new calculations, shows the diff flipping `status: proposed` → `status: accepted`; applies only after `apply` |
| `refresh PI briefing` | Writes a new dated plain-English briefing in `pi_briefs/` |
| `run Stage 1 blind audit on <folder>` | Blind evidence audit of a finished study (hide context first, §3) |
| `run Stage 2 reconciliation on <folder>` | Reconciles the blind audit with the plan; writes a dossier + `proposed_rdr_patch.diff` |
| `run housekeeping dry run` | Proposes archive moves only; reply `Approve moves` to execute |
| `run literature pipeline Mode A on <DOIs/URLs or docs/papers/uploads/>` | Adds papers (full text only) |
| `run literature pipeline Mode B on <question>` | Grounds a question in the primary literature |
| `run literature pipeline Mode C` | Audits the corpus and upgrades preprints |
| `start exploratory sprint: <topic> [cap/budget]` | Opens (or continues) a Track 0 sandbox in `analysis/sandbox/<YYYY-MM-DD_slug>/` on `sandbox/<slug>-YYYY-MM`: fast local probes, each with an inline physics sanity check, logged in `LAB_NOTES.md`. Local CPU, no new production MC, no cluster/scanner unless your trigger says so. No RDR impact |
| `summarize sprint` | Writes the ≤1-page `TRIAGE_MEMO.md`: Kill / Park / 1–2 candidates for graduation |

**Which track? (3-tier research ladder)**

| Track | Situation | Route |
|---|---|---|
| **0 · Exploratory sprint** | Hypothesis generation, toy physics, estimator prototyping; local and lightweight | `start exploratory sprint: <topic>` → `summarize sprint`. No audit, no briefing per probe, **no RDR impact**. Winners graduate only via `record PI ruling: ...` → `start the next test` in a fresh folder ([`exploratory_sprint.md`](docs/agent_workflows/exploratory_sprint.md)). |
| **1 · Operational check-in** | A benchmark or intermediate block inside an accepted plan (costs, convergence, one capped block) | Briefing (`start the next test` writes one; else `refresh PI briefing`) → `record PI ruling: ...`. No blind audit. |
| **2 · Major phase / milestone** | Adopting or killing a claim, closing a gate, fitting held-out human data, or pivoting the RDR | `run Stage 1 blind audit on <folder>` → `run Stage 2 reconciliation on <folder>` (ideally different model families) → fresh briefing → `accept RDR update`. |

Never let the agent that ran an experiment decide what it means.

## 3. Commands (PowerShell, repo root)

```powershell
.\docs\agent_workflows\blind_audit_toggle.ps1 -Hide      # before Stage 1: hides AGENTS.md, CLAUDE.md, Claude memory
.\docs\agent_workflows\blind_audit_toggle.ps1 -Status    # check current state
.\docs\agent_workflows\blind_audit_toggle.ps1 -Restore   # right after Stage 1; prints git status
```

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
python -m pytest -q -p no:cacheprovider <test_path>
```

```powershell
git checkout main
git merge --no-ff <branch>    # only after you have verified and accepted the branch
```

```
Run git checkout -b exp/<slug>-YYYY-MM before typing start the next test
(or git checkout -b sandbox/<slug>-YYYY-MM before typing start exploratory sprint).

Run git status --short and git commit yourself when the agent finishes (or have the agent print the exact commit command for you).
```

## 4. Five rules that protect the science

1. **Numbers before prose:** trust a result only when a standalone `verify_*.py` recomputes it from raw files.
2. **Preregistered vs. exploratory stays split** (Class 1 / 2 / 3 in each study's `MANIFEST.md`).
   Sandbox probes (Track 0) are encouraged for fast discovery, each with an inline physics sanity check,
   but they are Class 2 only and enter the RDR solely by graduating through a clean confirmatory re-run.
3. **Primary papers beat distilled notes:** `docs/literature/master_distilled.md` is a search index only;
   check decisive claims in `docs/papers/extracted/` or `docs/papers/raw_fetched/`.
4. **Always check for false success:** how could the winner look good in-bank yet fail on real data?
5. **Sync after every decision:** `pi_signoff_and_sync.md` updates `AGENTS.md` and memory in the same session.

## 5. What only you decide

The scientific target and tolerances, whether a counterexample is biologically realistic, compute caps
(cluster/scanner), accepting RDR updates (`apply`), and merging to `main`. Agents never push.
