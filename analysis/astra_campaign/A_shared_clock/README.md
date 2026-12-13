# A_shared_clock

Simulation-only study: *can one recovery time survive a change of diffusion filter?* The study brief is [../A_shared_clock.md](../A_shared_clock.md).

- Frozen design: [prereg.md](prereg.md) and [config/config.json](config/config.json)
- Results: [reports/final.md](reports/final.md)

## Layout

| Path | Contents |
|---|---|
| `src/ashared/physics.py` | reference generator (analytic Neumann cosine series, explicit tail bound) |
| `src/ashared/fv.py` | independent conservative finite-volume generator (verification) |
| `src/ashared/model.py` | tested model family and two-state null controls |
| `src/ashared/design.py` | case IDs, stage codes, task list |
| `src/ashared/inference.py` | joint rank-one shared-rate test, separate tests, diagnostics, withheld prediction |
| `src/ashared/inference_ref.py` | separately coded dense-search reference fitter (verification only) |
| `src/ashared/verify.py` | local gate checks V01–V24 |
| `src/ashared/run.py` | shards, atomic writes, SHA-256 sidecars, resume |
| `src/ashared/analysis.py` | integrity check, frozen analysis, bootstrap |
| `src/ashared/report.py` | figures |
| `gate/` | verification.json/csv, benchmark.json, GO.json, history of every attempt |
| `raw/run_*/` | shards (noiseless signal, noisy inputs, all fit outputs), state.json, manifest.json |
| `derived/` | outcomes.json, per_case.csv, null_sizes.csv, sensitivity.csv, secondary.csv, check.json |

## Replay

```
python cli.py env                    # lock environment (environment/)
python cli.py verify                 # local gate -> gate/verification.json
python cli.py profile                # 32-draw profile + 3x benchmark -> gate/benchmark.json
python cli.py go --decision GO       # refuses unless all checks pass and hashes match
python cli.py run --workers 4        # refuses without a matching GO; new raw/run_<stamp>/
python cli.py run --resume run_<stamp>   # completes missing shards only
python cli.py check                  # every case ID exactly once, hashes, shapes, recompute
python cli.py analyze                # refuses unless check passed
python cli.py report                 # figures/
python -m pytest tests               # same gate functions under pytest
```

Every random stream is `SeedSequence(614101, spawn_key=(stage, case, draw))`, so results do not depend on task order or worker count.
