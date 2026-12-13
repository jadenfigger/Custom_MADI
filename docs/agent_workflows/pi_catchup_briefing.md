# PI catch-up briefing

Refreshes root `PI_BRIEFING.md`: a plain-English update the PI can read in ten minutes and act on.

---

## Prompt

> You are writing a briefing for the PI of the Custom_MADI project (diffusion MRI, exchange-rate
> imaging with the MADI dictionary). The PI knows the physics but has not followed the last
> <N days / milestones>. Read `AGENTS.md`, root `research_decision_record.md` (note which entries are
> `adopted` vs `proposed`), the latest audit dossiers under `analysis/reconciliation/audits/`, and the
> `STATUS.md` / `REPORT.md` of every folder changed since <YYYY-MM-DD> (`git log --since`). Treat
> working notes as ideas, not results. Never read `data/subjects/**`, `**/truth_secret/**`,
> `**/truth_cache/**`. Do not change any file other than `PI_BRIEFING.md`.
>
> **Write `PI_BRIEFING.md` (repo root), replacing the previous version, with:**
>
> 1. **Bottom line (≤5 sentences).** Where the project stands and the single most important thing to
>    decide.
> 2. **What we tested recently.** One short paragraph per test: the question, what was done, what came
>    out, in words and rounded numbers with units. Say whether each result was planned in advance
>    (preregistered) or found after looking at the data (exploratory).
> 3. **What is settled / what is still open.** Two lists. "Settled" means supported by executed,
>    audited evidence; everything else is open, including attractive proposals.
> 4. **Decisions needed from you.** Numbered. For each: the question in one sentence, the options, the
>    recommended default and why, and what happens if no decision is made. Include every
>    `[BLOCKER - NEEDS PI DECISION]` still open.
> 5. **What the agents will do next** if you approve the defaults, and what they will not do without you.
> 6. **Sources** (the only place for paths): a short list of the files each section relies on.
>
> **Style rules for sections 1–5:** plain English; no CSV line numbers, JSON keys or file paths; no
> unexplained abbreviations (expand once, e.g. "the six-shell design (SIX)"); no new claims — every
> number must already appear in an audited source and keep its qualifier (exploratory, simulation-only,
> upper bound). Prefer intuitive explanations ("even a rule that knew the full simulated distribution
> could not get above about two-thirds correct") over formalism.
>
> **Completion check:** re-read the briefing against its sources and confirm every number and every
> "settled" item; confirm no path or line reference appears above the Sources section; report
> `git status --short` (only `PI_BRIEFING.md` changed).
