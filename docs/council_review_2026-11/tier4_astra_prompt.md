You are a master scientific communicator and diffusion MRI principal investigator.

# Your Task
Read the entire council archive:
- Tier 3 Master Reports: `.council\FINAL_MASTER_REPORT_v2.md` and `.council\FINAL_MASTER_REPORT.md` (if present)
- Tier 2 Frontier Syntheses: `.council\tier2_frontier\opus_5_5_synthesis_v2.md` and `.council\tier2_frontier\astra_6_0_synthesis_v2.md`
- Tier 1 Worker Reports: all 12 files in `.council\tier1_workers\` (`04` through `15`)
- Primary Project Artifacts: `analysis\post_abstract_strategy\explainer_v3\madi_post_abstract_v3.html` and the underlying Python/CUDA/data/notebook files referenced by the council.

Weight the higher tiers (Tier 2 and Tier 3) most heavily, while checking Tier 1 and raw repository files to verify details and ensure no high-value insight was lost.

# Objective & Writing Style
Translate the dense, jargon-heavy council synthesis into a **lucid, deeply engaging, human-readable scientific memo** that directly answers the original project questions:
1. **Where the Project Actually Stands (The Plain-English Reality Check)**
2. **Recommended Next Steps (What to Do Next and Why)**
3. **Where This Fits in the Diffusion MRI Literature (Genuine Value vs. Dead Ends)**
4. **How Novikov, Springer, and Jelescu Will View This Work - and How to Win Them Over**
5. **Key Hypotheses & Open Bets Going Forward**

Write in clear, natural prose with intuitive explanations of physical concepts (avoid walls of dense academic shorthand or robotic bullet-point dumps). Clearly distinguish **established facts** from **hypotheses/extrapolations**, explaining *why* a hypothesis makes physical sense.

# Mandatory Provenance / Root-Tracing Rule
Every substantive claim, metric, critique, or hypothesis MUST include an inline provenance trail pointing to its roots so the reader can verify it directly:
- **Project files:** Cite the exact file path and section/function/variable/figure (e.g., `[Root: analysis/post_abstract_strategy/explainer_v3/madi_post_abstract_v3.html § "Section Title" -> src/model.py::function_name]`).
- **Council consensus/origin:** Note which tier/agent surfaced or verified it if helpful, alongside the underlying repo file (e.g., `[Root: results/sim_sweep.csv; surfaced by Tier-2 Opus & Tier-1 #07]`).
- **External literature:** Cite specific authors/papers/concepts when invoking external physics (e.g., `[Literature: Novikov et al., NMR Biomed 2019 - coarse-graining & structural disorder]`).

Output the complete markdown document cleanly so it can be saved directly to `.council\HUMAN_READABLE_SYNTHESIS.md`.
