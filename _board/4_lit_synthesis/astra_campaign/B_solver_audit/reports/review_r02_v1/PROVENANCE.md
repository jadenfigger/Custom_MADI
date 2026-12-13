# Provenance and run log: review_r02_v1 (2026-12-12, local Windows PC)

| Step | Command (working dir) | Exit | Log |
|---|---|---|---|
| Archive hash | SHA-256 of `incoming/B-return.zip` = `cdfd5762b08f2e6211ae4f7fdd4f79d8b56f15676c634f5830a55954c0469fd0`, equal to the sidecar's first token | ok | [../../incoming/B-return.sha256](../../incoming/B-return.sha256) |
| Zip inspection | 825 entries; no unsafe, duplicate, case-colliding, symlink or encrypted entries; `testzip` OK; 22.2 MB uncompressed, 37 GB free | ok | — |
| Extraction | Python `zipfile` into the new folder `work/r02` after a hash re-check and path-containment check | ok | [../../work/r02.EXTRACTED.json](../../work/r02.EXTRACTED.json) |
| Release verify | `python sol/control.py verify` (study root) | 0 | VERIFIED (GO digest `07263143…`) |
| Trusted-copy comparison | upload.json (33 files), operator/ vs B-Sol.zip, all 39 B-Sol members | ok | identical |
| Sealed check preserved | `work/r02/derived/check.json` copied before the driver overwrote it (hash `bbde95f6…`, equal to the `shards.ok` entry) | ok | [../../work/preserved_r02/derived_check_sol.json](../../work/preserved_r02/derived_check_sol.json) |
| Preflight | `python operator/ops.py preflight` (work/r02) | 0 | [01_preflight.log](../../work/logs_r02/01_preflight.log) |
| Return validation | `python sol/control.py return` (work/r02) | 0 | [02_return.log](../../work/logs_r02/02_return.log) |
| Driver | `python cli.py return-driver --run-id sol_prod` (work/r02), 24 s | 0 | [03_return_driver.log](../../work/logs_r02/03_return_driver.log), [exit_codes.txt](../../work/logs_r02/exit_codes.txt) |
| Independent integrity | separate script: seeds, pairing, seals, shapes, truth exposure | ok | [independent_integrity.json](../../work/logs_r02/independent_integrity.json) |
| Independent recompute | [scripts/independent_recompute.py](scripts/independent_recompute.py) | 0 | [04_independent_recompute.log](../../work/logs_r02/04_independent_recompute.log) |
| Replay and cost | [scripts/replay_and_cost.py](scripts/replay_and_cost.py) | 0 | [05_replay_and_cost.log](../../work/logs_r02/05_replay_and_cost.log) |
| Figures | [scripts/make_figures.py](scripts/make_figures.py) (matplotlib 3.9.2) | 0 | [06_make_figures.log](../../work/logs_r02/06_make_figures.log) |

- **Signed code.** It was not modified. GO code manifest `61d1b10a65ba477c2673f97cbdd85ac98c0a6f694bcfde5b44e87f114eecbb0f`. The driver outputs in `work/r02/{derived,reports,figures}` are copied unchanged into [generated_by_driver/](generated_by_driver/).
- **Originals left untouched.** The original local `raw/` (empty), `incoming/` and `archive/` were not changed.
- **Hashes.** Pre-report hashes of this directory are in [review_dir_hashes_pre_report.sha256](../../work/logs_r02/review_dir_hashes_pre_report.sha256).
- **Raw evidence.** Shards are in [../../work/r02/raw/sol_prod/shards/](../../work/r02/raw/sol_prod/shards/) and the truth table in [../../work/r02/raw/sol_prod/truth_secret/truth_table.npz](../../work/r02/raw/sol_prod/truth_secret/truth_table.npz). The seal is [../../work/r02/raw/shards.ok](../../work/r02/raw/shards.ok) and the requests are in [../../work/r02/raw/requests/](../../work/r02/raw/requests/).
- **Gate.** [../../work/r02/gate/verification.json](../../work/r02/gate/verification.json): 17/17 PASS. The tightest margins are V09 (1.02e-6 against 2e-6) and V12 (Jacobian excess −5.0e-5 ≤ 0).
