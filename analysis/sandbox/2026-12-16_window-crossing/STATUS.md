# Window crossing (E-WIN): where does ordering change between physical escape and a fitted rate? · 2026-12-16
- **Status:** `complete`
- **Track:** `exploratory`
- **Scientific question:** On the same saved sphere-lattice specimens (pure k = 0/10/30/60 s⁻¹ and noncommunicating mixtures), trace the ordering of specimen pairs from outward flux and disjoint-window first-exit escape through matched-b PGSE shell signals to a lattice-template fit and fixed-proxy / free-geometry Voronoi V0 fits, and find where it first changes or becomes unresolved (Class 2 hypotheses only).
- **Key inputs / code / dependencies:** cap: 60 min total local wall time, 1 process, ≤4 CPU threads, ≤4 GB RAM, ≤100 MB new disk (PI trigger). Read-only: `analysis/connected_cell_validation/sol_returns/unpacked/out/ccv_v1_merged.npz` (runs `lat_k{0,10,30,60}_D3`), `analysis/connected_cell_validation/ccv/{schema,simulate,units,engine,signals}.py`, `data/libraries/madi_cdmd_d8_D19-49.npz` (original), `analysis/2026-12-14_cdmd_estimator_audit_v2/{config/audit_config.json,src/core.py}` (imported, not edited). Prompt: `docs/research_campaigns/exchange_identifiability_2026-12/experiment_prompts/E-WIN.md`.
- **Current outcome / takeaway:** Preregistered: none. Exploratory (Class 2): order vs P30 flips at k60 share flux 0.40 → r(0–19) 0.52 ≈ Δ19 fits 0.53–0.55 → Δ49 fits 0.62–0.66 → cumulative 0–49 0.69 → r(19–49) 0.78; arms reverse from kinetic heterogeneity at fixed geometry, and the change sits in PGSE contrast, not inference (see `TRIAGE_MEMO.md`).
- **Folded into `research_decision_record.md`?** `no (exploratory; never folded)`
- **Safe to archive?** `yes` — sprint complete; nothing imports from here
- **Owner / last updated:** Claude (Opus 5.5) · 2026-12-16
