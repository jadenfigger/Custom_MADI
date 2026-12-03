# Post-Abstract Strategy (`analysis/post_abstract_strategy/`)

November 2026 deep-dive analyses, probes, figure suites, and presentation materials following abstract submission. Subdirectories cross-reference each other (especially `probes/` and `work/`) and are kept in their original relative layout.

## Directory Map

| Folder | Contents |
|---|---|
| `probes/` | Core reusable probe modules (`pas.py`, identifiability/exchange/prior diagnostics) imported by downstream scripts. |
| `work/` | Working scripts, intermediate caches, and numerical verification runs. |
| `alternative_substrate_comparison/` | Nov 18–20 comparison of alternative biophysical substrates (NEXI, sphere exchange, MADI) with `REPORT.md` (links to `docs/council_review_2026-11/`). |
| `lab_meeting_2026-11-20/` | Nov 20, 2026 lab meeting map generation (`make_maps.py`) and `review/` package (`make_magnitude_maps.py`, provenance notes, figures). |
| `explainer_v3/` | Visual and technical explainer materials (v3). |
| `paper/` | Manuscript/paper drafting assets and figure generators. |
| `agent_reports/` | Specialist audit reports (e.g., `R4_fisher_protocol_simulator.md`). |
| `cortical_decay_figures/`, `cortical_decay_figures_v2/` | Cortical signal decay curve figure sets. |
| `degeneracy_figures/` | Parameter degeneracy & ridge figure set. |
| `exchange_ambiguity_figures/` | Two-ridge exchange ambiguity figure set (`fig1_two_ridges.png`, etc.). |
| `prior_free_figures/` | Prior-free / likelihood-only comparison figures. |
| `sources/` | Supporting source extracts and reference tables. |

Related strategy memos live in `docs/strategy_2026-11/` and the multi-agent review lives in `docs/council_review_2026-11/`.
