# Residual-rank (E-RES): can two repeatable, agreeing fits both be wrong without warning? · 2026-12-16
- **Status:** `complete`
- **Track:** `exploratory`
- **Scientific question:** Does any observable warning (absolute misfit, cheap rival orderings via profiled residual cost, prediction error on unused shells) flag exchange-rate gaps that the V0 rule reports but the measurements do not require, including false gaps both arms reproduce?
- **Key inputs / code / dependencies:** `data/libraries/madi_cdmd_d8_D19-49.npz` (original, read-only); read-only import of `analysis/2026-12-14_cdmd_estimator_audit_v2/src/core.py` + `config/audit_config.json`; prompt `docs/research_campaigns/exchange_identifiability_2026-12/experiment_prompts/E-RES.md`. Cap: 75 min total local wall time, 1 process, ≤6 CPU threads, ≤6 GB RAM, ≤150 MB new disk. Synthetic only.
- **Current outcome / takeaway:** Preregistered: none. Exploratory (Class 2): V0 regional and voxel gaps at constant k are repeatable, agree across arms and draw no misfit or prediction warning; the data barely require any 10 s⁻¹ gap. A shared-k pooled profile recovers nulls/steps in-bank but fails silently under ≥2 % free water, baseline or mixture mismatch. See `TRIAGE_MEMO.md`.
- **Folded into `research_decision_record.md`?** `no (exploratory; never folded)`
- **Safe to archive?** `yes` — sprint closed; no other code imports from here
- **Owner / last updated:** Claude (agent) for PI · 2026-12-16 (complete)
