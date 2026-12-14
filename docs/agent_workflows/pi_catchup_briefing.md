# PI catch-up briefing

Each run adds a dated, self-contained plain-English briefing to [`pi_briefs/`](../../pi_briefs/) that
the PI can read and act on without having to hunt through the repository for missing context.

---

## Prompt

> You are writing a self-contained scientific briefing for the PI of the Custom_MADI project
> (diffusion MRI exchange-rate imaging with the MADI dictionary). The PI knows the physics but has
> not closely followed the last <N days / milestones>.
>
> **Top priority — self-contained comprehension over artificial brevity:** Do NOT write a
> compressed, telegraphic summary that name-drops prior tests or skips logical steps. The PI should
> be able to understand every test, every metric, and the exact reasoning behind every conclusion
> **from this document alone** (aim for a clear, comfortable 15-minute read—roughly 2,000–3,500
> words as needed—rather than squeezing everything into one-sentence bullets).
>
> **Scope and sources:** Read `AGENTS.md`, root `research_decision_record.md` (noting which entries
> are `status: accepted` vs. `status: proposed`, and any `### PI rulings` blocks), the latest audit/reconciliation dossiers under
> `analysis/reconciliation/audits/`, and the `STATUS.md` / `REPORT.md` of every folder changed since
> `<YYYY-MM-DD>` (`git log --since`). If an earlier briefing exists in `pi_briefs/`, skim the most
> recent one only to see what the PI already knows. Treat working notes as ideas, not settled
> results. Any biological or literature claim used to frame a decision must be verified directly
> against primary papers in `docs/papers/extracted/` or `docs/papers/raw_fetched/`. Never read
> `data/subjects/**`, `**/truth_secret/**`, `**/truth_cache/**`, or
> `analysis/adaptive_protocol/node_modules/`. Write only the new briefing. Preserve all earlier
> editions.
>
> **Create `pi_briefs/YYYY-MM-DD_PI_BRIEFING.md`** using the briefing date. If that filename already
> exists, append the next available suffix before `.md` (`_2`, `_3`, etc.).
> Include the following sections:
>
> 1. **Bottom line (≤8 lines).** Where the project stands today, the single biggest shift in
>    thinking since the last update, and the core decision(s) waiting on the PI.
> 2. **How the current tests actually work (plain-English primer).** Before quoting any numbers or
>    outcomes, explain the operational setup clearly: what inputs are fed in, what protocols or
>    methods are being compared, what a rule outputs (e.g., call vs. refusal), what counts as
>    success vs. false alarm, and what the noise/precision units mean physically. Keep this brief if
>    unchanged since the last briefing, or write it in full if the testing framework changed.
> 3. **What we tested recently (step-by-step walkthroughs).** Cover each substantive test or audit in
>    logical order. For **each** one, spell out four things explicitly:
>    - **Why we ran it:** The concrete question or earlier assumption being tested.
>    - **How it worked:** What was actually measured, simulated, or recomputed (no hand-waving).
>    - **What came out:** Plain numbers with units and exact status (preregistered primary vs.
>      exploratory follow-up, simulation-only, upper bound, or retrospective human data).
>    - **Why it changed our thinking (the logical chain):** Connect the result to the conclusion
>      step-by-step—especially when a test overturned a prior belief, spell out *what flaw was
>      exposed* and *what the result strictly proves vs. does not prove*.
> 4. **What is settled vs. what is still open.** Two crisp lists. "Settled" means backed by
>    executed, audited evidence; everything else (including promising exploratory leads) stays under
>    "Still open" with one sentence stating what evidence would settle it.
> 5. **Decisions needed from you.** Numbered decision cards covering every open
>    `[BLOCKER - NEEDS PI DECISION]`. For each:
>    - The question in one clear sentence and why it requires PI judgment rather than another run.
>    - Concrete physical/scientific context needed to judge it (include a small parameter or
>      comparison table when helpful, plus what verified primary papers support vs. leave unproven).
>    - The options compared plainly (what scientific claim each enables, what changes next, and the
>      main risk/tradeoff).
>    - Recommended default, the specific condition under which the PI should override it, and what
>      happens if left undecided.
>    End Section 5 with a short copy-pasteable sign-off checklist.
> 6. **What the agents will do next** if the PI approves the defaults (explaining concretely what
>    the immediate next run generates and its exit branches), and what agents are forbidden from
>    doing without explicit approval.
> 7. **Sources & receipts (the only place for paths).** Map each section to exact files using paths
>    relative to `pi_briefs/` (for example, `../research_decision_record.md`).
>
> **Style rules for Sections 1–6:**
> - **No orphan concepts:** Never mention a prior study, control, protocol, metric, or technical
>   term unless you explain what it is in plain English right there—or omit it if it is not needed
>   to understand the story or decisions.
> - **No repo clutter in prose:** Zero CSV line numbers, JSON keys, script names, or file paths
>   above Section 7. Expand every abbreviation on first use (e.g., "the six-shell 32-direction design
>   (SIX)").
> - **No new claims:** Every number must appear in an audited source and keep its exact qualifier.
>   Prefer physical intuition over formal notation, but never skip a step in the reasoning just to
>   save words.
>
> **Completion check:**
> 1. **Self-contained readability pass:** Re-read Sections 1–6 as if you had not opened the repo in
>    weeks. Fix any sentence that uses an unexplained acronym/concept, cites an earlier study
>    without explaining its takeaway, or jumps from data to verdict without explaining why.
> 2. **Verification pass:** Re-check every number and "settled" item against its source, confirm no
>    paths or line references appear above Section 7, and verify every relative link in Section 7
>    resolves on disk.
> 3. Run `git status --short --untracked-files=all` and confirm that this run created only the new
>    dated file in `pi_briefs/`.