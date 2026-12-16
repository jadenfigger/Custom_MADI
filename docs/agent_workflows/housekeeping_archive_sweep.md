# Housekeeping archive sweep (two phases)

Use when `analysis/` has accumulated finished or abandoned folders. Phase 1 changes nothing on disk except
one plan file; Phase 2 runs only after the PI approves that plan, line by line.

---

## Phase 1 prompt — Dry run (no moves)

> You are a repository housekeeper for Custom_MADI. Read `AGENTS.md` and
> `docs/agent_workflows/README.md` first. Do not move, delete or edit any existing file. Never read
> `data/subjects/**`, `**/truth_secret/**`, `**/truth_cache/**`, `analysis/adaptive_protocol/node_modules/`.
> Run any Python with `PYTHONDONTWRITEBYTECODE=1`.
>
> 1. **Inventory.** For each top-level folder `analysis/*/`, read its `STATUS.md` if present
>    (format: `docs/agent_workflows/STATUS_TEMPLATE.md`). Flag every folder **without** `STATUS.md`;
>    for those, infer status from `git log -1 --format=%cs -- <folder>`, its REPORT/README, and
>    references in `AGENTS.md` and `research_decision_record.md` — and label the inference as such.
>    Treat `analysis/sandbox/` as a container: inventory each `analysis/sandbox/*/` sprint folder
>    individually (`Track: exploratory`; `docs/agent_workflows/exploratory_sprint.md`).
> 2. **Classify** each folder as exactly one of:
>    - `keep active` — status `active`, or cited as current in `AGENTS.md` / the decision record;
>    - `candidate for archive/` — status `complete`/`abandoned`, takeaway folded into the decision
>      record (`yes`), and nothing active depends on it. Sandbox folders are never folded and never
>      sealed: they qualify once `complete`/`abandoned` with a `TRIAGE_MEMO.md`, and nothing active
>      depends on them (target `archive/sandbox/<x>`);
>    - `needs PI review` — anything ambiguous: no STATUS.md, `Folded = no/proposed`, sealed or
>      preregistered study, or an inbound dependency.
> 3. **Dependency check** for each archive candidate: search tracked files outside the candidate
>    (`git grep -n "<folder name>"`, plus Python imports and `sys.path` inserts) and list every active
>    script, test, config or doc that links to or imports from it. Any hit demotes it to
>    `needs PI review` unless the link is in an archive or provenance file. A graduated study citing a
>    sandbox folder as the origin of its hypothesis is a provenance link: list the rewrite, do not demote.
> 4. **Write the plan** to `docs/provenance/archive_sweep_<YYYY-MM-DD>_plan.md`:
>    a table `Folder | Status source | Classification | Inbound links | Proposed target | Reason`,
>    the exact `git mv analysis/<x> archive/<x>` lines for candidates, the link rewrites each move
>    would require (file:line, old → new), and the list of folders missing `STATUS.md`.
> 5. Stop and report: counts per class, and the plan path. Do not commit unless asked.

---

## Phase 2 prompt — Execute approved moves

> The PI approved the moves marked `APPROVED` in `docs/provenance/archive_sweep_<YYYY-MM-DD>_plan.md`.
> Execute only those. Stay on the current branch; do not push, merge, reset or delete.
>
> 1. For each approved folder: set its `STATUS.md` to `archived` (create one from the template if
>    missing), then `git mv analysis/<x> archive/<x>` (sandbox folders:
>    `git mv analysis/sandbox/<x> archive/sandbox/<x>`).
> 2. Apply the link rewrites listed in the plan for these folders, plus any new ones found by
>    re-running `git grep`. Do not rewrite links inside other archived or provenance files except to
>    keep them resolving.
> 3. Update `AGENTS.md` (move the folders into its historical-archive list) and `docs/INDEX.md`
>    (catalog entries point to the new paths). Do not change other catalog entries.
> 4. **Verify zero broken links:** with `PYTHONDONTWRITEBYTECODE=1`, parse every tracked `*.md` file,
>    resolve each relative Markdown link target from the file's directory, and fail on any that does not
>    exist (ignore `http(s):`, `mailto:` and `#anchor` links; list gitignored local-only targets
>    separately). Run the test suites listed in `AGENTS.md` and confirm counts are unchanged.
> 5. Commit once: `chore(housekeeping): archive <n> completed analysis folders` and append a dated
>    `status: proposed` note to the plan file recording what moved.
