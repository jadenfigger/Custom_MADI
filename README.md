# Custom_MADI — GPU-Accelerated Metabolic Activity Diffusion Imaging (MADI)

Monte Carlo simulation of water diffusion in contracted Voronoi cell ensembles with semipermeable membranes (Springer et al., *NMR in Biomedicine* 2023;36:e4781), accelerated with Numba CUDA and paired with Bayesian/MAP/AMICO fitting, Fisher/CRLB identifiability analysis, and multi-cohort neuroimaging pipelines.

Start with [docs/INDEX.md](docs/INDEX.md) for the full documentation map and provenance index.

---

## Repository Layout

```text
Custom_MADI/
├── madi/                        # Core Python package (physics, GPU walker, library I/O, fitters, Fisher/CRLB)
│   ├── config.py                # Grid presets, physical constants, valid (delta, Delta) pairs
│   ├── ensemble.py              # Voronoi geometry generation & SI contraction
│   ├── walker_gpu.py            # Numba CUDA & CPU Monte Carlo random-walk kernels
│   ├── signal.py                # PGSE phase accumulation & signal attenuation
│   ├── library.py               # Universal v5/v2 library read/write & protocol slicing
│   ├── fitters.py               # CPU MAP, Bayesian posterior (fixed-S0, s0_ref free-S0, Bretthorst), AMICO
│   ├── fitters_gpu.py           # GPU-accelerated fitting kernels (full CPU/GPU Bayes parity incl. derived & free-water)
│   ├── fisher_crlb.py           # Debiased Fisher information, marginal-S0 CRLB, ColumnDomain
│   └── identifiability.py       # Legacy finite-difference helper (superseded by madi/fisher_crlb.py)
├── scripts/                     # Core CLI entrypoints (kept at top level for provenance stability)
│   ├── fit_data.py              # Primary library builder & voxel-wise DWI fitter CLI
│   ├── prepare_protocol_library.py  # Slice/interpolate protocol-specific sub-libraries from v5 universal
│   ├── prepare_cdmd_inputs.py   # CDMD BIDS/derivative input preparation
│   ├── merge_shards.py          # Merge Sol cluster shards into a production library
│   ├── build_si_geometry_reference.py  # Build certified SI Voronoi geometry reference
│   ├── migrate_library.py       # Legacy library schema migration utility
│   ├── build_lib.sbatch         # Sol Slurm library build & golden-check script
│   ├── postprocess_v5_production.sbatch  # Sol Slurm shard merge & v5 validation
│   ├── fisher/                  # Fisher/CRLB Phases 1–4 runners, visualizers & identifiability scripts
│   ├── validation_v5/           # v5 remediation, exact-cache, golden-check & Slurm benchmark scripts
│   └── edema/                   # Edema cohort manifests, TumorSynth helpers, edema_figures/ & edema_summary/
├── analysis/                    # Active scientific studies & exploratory tools
│   ├── cdmd_cohort/             # CDMD human cohort fitting, NEXI/sphere-exchange/Springer comparisons
│   ├── cdmd_delta_comparison/   # Old vs remediated library & delta-subset comparisons on CDMD
│   ├── two_delta_hypotheses/    # Two-Delta identifiability & hypothesis testing
│   ├── adaptive_protocol/       # A-optimal / minimax adaptive PGSE protocol design
│   ├── fse_v184_testE/          # Preclinical FSE-DWI (11-03-2026) analysis
│   ├── post_abstract_strategy/  # Nov 2026 post-abstract strategy, probes, substrate comparison & lab meeting
│   ├── outputs/                 # Analysis-specific derived outputs (distinct from primary fits in data/outputs/)
│   ├── exploratory_notebooks/   # Phase-2 interactive Fisher notebooks & shard viewer
│   ├── fisher_and_manifold_plots/  # Standalone CRLB, decay-curve, and 3D error-landscape scripts
│   ├── v5_benchmarks/           # v5 CRN diagnostic, stencil probe, runtime & GPU verification scripts
│   └── method_probes/           # Interpolation-to-equation & Bretthorst marginalization probes
├── docs/                        # Specifications, phase records, strategy memos & provenance
│   ├── INDEX.md                 # Authoritative master index (CURRENT / PROVENANCE / STALE PLAN)
│   ├── universal_library.md     # Universal (delta, Delta, b) library design
│   ├── fitting_methods.md       # MAP, Bayesian, AMICO, free-water & S0 fitting reference
│   ├── deviations_from_paper.md # Deliberate departures & SI corrections from Springer et al.
│   ├── sol_package_guide.md     # ASU Sol HPC environment & batch-job rules
│   ├── fisher_phases/           # Fisher/CRLB plan, domain audit & executed Phase 0–4 records
│   ├── method_reviews/          # Methodological feasibility reviews & TumorSynth install guide
│   ├── strategy_2026-11/        # Nov 2026 post-abstract strategy & catch-up memos
│   ├── council_review_2026-11/  # Tiered multi-agent council review & final synthesis reports
│   ├── provenance/              # Immutable validation records, figures, bookkeeping & reorg manifests
│   ├── archive/                 # Superseded pre-v5 plans & scratch logs
│   └── papers/                  # Local reference PDFs/SI (gitignored)
├── data/                        # Local data & libraries (gitignored except certified SI geometry & subsets)
│   ├── libraries/               # Production v5 universal library, protocol slices & _archive_pre_v5/
│   ├── outputs/                 # Active post-remediation fits & _archive_pre_v5/
│   └── subjects/                # Raw & preprocessed subject BIDS/derivative trees (immutable paths)
├── tests/                       # Pytest suite (physics_audit/, manifold_explorer/, protocol library tests)
├── tools/                       # Interactive tools (tools/manifold_explorer/)
├── logs/                        # Local Slurm logs (logs/slurm/) & Sol benchmarks (logs/sol_benchmarks/)
└── archive/                     # Loose historical root scratch files (archive/root_scratch/)
```

---

## Environment Setup

```bash
pip install -r requirements.txt
```

An NVIDIA GPU with CUDA + Numba is used for Monte Carlo library generation and GPU fitting; CPU fitting (`--device cpu`) and analysis run without CUDA.

---

## Core CLI Workflows

### 1. Slice a Protocol-Specific Library from the v5 Universal Library
```bash
python scripts/prepare_protocol_library.py --help
```

### 2. Fit DWI Data (Bayesian / MAP / AMICO)
```bash
python scripts/fit_data.py --help

# Example multi-Delta Bayesian fit
python scripts/fit_data.py --fit \
    --method bayes \
    --library data/libraries/madi_cdmd_d8_D19-49.npz \
    --input 19:dwi_D19.nii.gz:dwi_D19.bval:dwi_D19.bvec \
            49:dwi_D49.nii.gz:dwi_D49.bval:dwi_D49.bvec \
    --mask brain_mask.nii.gz \
    --out data/outputs/my_fit
```

See [docs/fitting_methods.md](docs/fitting_methods.md) for `--method`, `--voxel-chunk`, `--include-free-water`, `--trust-floor`, `--fit-s0`, `--s0-posterior` (`fixed_sigma` / `bretthorst`), and Rician correction details.

### 3. Build / Merge Sharded Universal Libraries (Sol HPC)
```bash
python scripts/merge_shards.py --help
# Cluster jobs: scripts/build_lib.sbatch, scripts/postprocess_v5_production.sbatch
```

---

## Key Scientific & Audit Highlights

- **Fisher / CRLB Phases 1–4** ([docs/fisher_phases/fisher_phase3.md](docs/fisher_phases/fisher_phase3.md), [docs/fisher_phases/fisher_phase4.md](docs/fisher_phases/fisher_phase4.md)): Debiased Fisher analysis on the remediated 31,125-column v5 substrate established the constant-$v_i$ hyperbola degeneracy (median angle 2.95°), quantified single- vs. multi-$\Delta$ conditioning, and diagnosed unrealistic cell-volume pathologies on Mayo_Glioma `sub-125`.
- **CDMD & Connectome 2.0 Multi-$\Delta$ Audits** ([analysis/post_abstract_strategy/README.md](analysis/post_abstract_strategy/README.md)): Cross-cohort multi-$\Delta$ studies comparing CDMD ($\delta=8$, $\Delta=19/49\text{ ms}$) and Connectome 2.0 ($\delta=6$, $\Delta=13/30\text{ ms}$), including the Nov 18–20 post-council substrate comparison (`analysis/post_abstract_strategy/alternative_substrate_comparison/`), magnitude provenance review ([magnitude_cortical_provenance.md](analysis/post_abstract_strategy/lab_meeting_2026-11-20/review/magnitude_cortical_provenance.md)), and harmonized `mag none` + non-circular `T1w` cortical GM pipeline ([c2_sub01_prep_harmonized.py](analysis/post_abstract_strategy/probes/c2_sub01_prep_harmonized.py)).
- **Priority 0 Hygiene (2026-12-03):** Fixed the `--fit-s0` Bayesian likelihood by anchoring noise scale on candidate-independent `s0_ref` (adding optional `--s0-posterior bretthorst`), achieved exact float64 CPU/GPU parity for Bayesian derived product moments and `--include-free-water`, and synced the golden trajectory fixture schema ([golden_v1_schema_sync_2026-12-03.md](docs/provenance/golden_v1_schema_sync_2026-12-03.md)).

---

## Running Tests

```bash
pytest
```

- `tests/physics_audit/` — Physics, schema, Fisher/CRLB, GPU golden, and whole-map audit tests.
- `tests/test_prepare_protocol_library.py` — Synthetic v5 protocol-slicing tests.
- `tests/manifold_explorer/` — Interactive manifold explorer app tests.

---

## Output Directory Convention

- **`data/outputs/`** holds primary NIfTI parameter maps produced by `scripts/fit_data.py` (e.g., `madi_output_glioma_v4.0/`, `fisher_phase4_sub-125/`, `madi_output_psilocybin_v2.0/`, `FSE-DWI_11-03-2026_v184_testE*`), with pre-v5 audit runs quarantined in `data/outputs/_archive_pre_v5/`.
- **`analysis/outputs/`** holds derived diagnostic tables, JSON summaries, and figure caches generated by standalone analysis scripts (such as `edema_refit_rhoV2x/`, `crlb_vs_b/`, `interp_to_equation/`, `option1_bretthorst/`).
