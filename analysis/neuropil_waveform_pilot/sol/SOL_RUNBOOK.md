# Sol runbook: neuropil waveform GPU pilot (Stage 1)

Placeholders used below:
- `<asurite>`: your ASU login name.
- Local repo root: `C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI`
- Sol repo root: `/scratch/<asurite>/madi/Custom_MADI`

Do not submit anything until `sim/run_shard.py` exists in the repo on Sol and the local tests pass.

## 0. Prerequisites

- A Sol checkout at `/scratch/<asurite>/madi/Custom_MADI` with the conda env `madiEnv` already built (`numba` with CUDA support, `numpy`).
- Local: `git` with push access to the remote, and Windows OpenSSH `scp` with access to `sol.asu.edu`.
- Local tests green:
  ```powershell
  cd C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI
  python -m pytest analysis\neuropil_waveform_pilot\tests\test_sol_package.py -q -p no:cacheprovider
  ```
- Do not run compute or installs on login nodes. Use an `interactive` session or an sbatch job.

## 1. Upload

Option A, git (preferred). The pilot folder is not committed yet. From the local repo root, commit only this
folder (the encodings `sim/encodings/encodings.npz` must be included; `outputs/` is git-ignored), then push:
```powershell
git add analysis/neuropil_waveform_pilot
git commit -m "Neuropil waveform pilot: Stage 1 simulation + Sol package"
git push origin main
```
Then on Sol:
```bash
cd /scratch/<asurite>/madi/Custom_MADI && git pull
```

Option B, scp of the package folder. From the local repo root in Windows PowerShell:
```powershell
scp -r .\analysis\neuropil_waveform_pilot <asurite>@sol.asu.edu:/scratch/<asurite>/madi/Custom_MADI/analysis/
```

Line-ending check of the launcher on Sol (must print `0`):
```bash
cd /scratch/<asurite>/madi/Custom_MADI
grep -c $'\r' analysis/neuropil_waveform_pilot/sol/run_neuropil_pilot.sbatch
```
If it does not print `0`, run `dos2unix analysis/neuropil_waveform_pilot/sol/run_neuropil_pilot.sbatch`. `file analysis/neuropil_waveform_pilot/sol/run_neuropil_pilot.sbatch` should report ASCII text with no CRLF.

Create the log directory once. Slurm does not create the `-o` / `-e` directory, so jobs will not start without it:
```bash
mkdir -p /scratch/<asurite>/madi/Custom_MADI/logs
```

## 2. Environment check

Start a short interactive session, then check the env. Do not install anything on a login node:
```bash
interactive -t 30 -p htc
cd /scratch/<asurite>/madi/Custom_MADI
module load mamba/latest
source activate madiEnv
python -c "import numba, numba.cuda; print(numba.__version__)"
```
If the env is missing or must be rebuilt, build it only in an `aux-interactive` (lightwork) session, never with heavy compute. Follow the Sol Mamba guide (`-c conda-forge` only, one `mamba create` call).

## 3. Smoke test (task 0)

From the Sol repo root:
```bash
sbatch -q debug -t 0-00:15:00 --array=0-0 analysis/neuropil_waveform_pilot/sol/run_neuropil_pilot.sbatch smoke
```
Inspect the logs (`<jobID>` is the number sbatch printed):
```bash
ls -l logs/neuropil_pilot_<jobID>_0.out logs/neuropil_pilot_<jobID>_0.err
tail -n 60 logs/neuropil_pilot_<jobID>_0.out
tail -n 20 logs/neuropil_pilot_<jobID>_0.err
ls -l analysis/neuropil_waveform_pilot/data/smoke_v2
```
Expected: the `python:` line ends in `/madiEnv/bin/python`, `nvidia-smi` lists an A30, and `data/smoke_v2/shard_00.npz` plus `shard_00.json` exist. If the job fails, fix it before the full run.

**Read the throughput.** Each point line prints `(<N> Msteps/s)`. Take the mean over the two smoke points as R and
project the per-task walltime with `hours ≈ 4.9e12 / (R·1e6) / 3600` (68 points + twin + explicit-3D pair per task):
- R ≥ 600 Msteps/s → under 2.3 h, submit the full array as is (2.5 h limit).
- 340–600 Msteps/s → submit with `-t 0-04:00:00` (htc allows ≤ 4 h).
- R < 340 → use `-G a100:1`, or `-p general -q public -t 0-08:00:00`.
A task that times out is safe to resubmit with the same command: finished points are checkpointed in
`data/shards_v2/shard_KK_parts/` and are skipped on restart.

## 4. Full array (16 tasks)

```bash
sbatch analysis/neuropil_waveform_pilot/sol/run_neuropil_pilot.sbatch
```

Monitoring:
```bash
myjobs
squeue -u <asurite>
thisjob <jobID>
seff <jobID>
```
Per-task logs: `logs/neuropil_pilot_<jobID>_<task>.out` and `.err`.

Per-shard extras (output_version 2): besides the 68 manifest points, each shard runs 4 replicate points with independent seeds and 2 CRN kappa-stencil points run at kappa ± 0.005 with the base point's seed, about 8 extra point runs. That adds roughly 4 min per shard on an A30, so about 33 min per shard; the 2:30 limit is ample.

Outputs: `analysis/neuropil_waveform_pilot/data/shards_v2/shard_KK.npz` and `shard_KK.json`.

Resubmit a failed task `k` (the mode argument is required to be explicit if you want smoke; `full` is the default):
```bash
sbatch --array=<k> analysis/neuropil_waveform_pilot/sol/run_neuropil_pilot.sbatch full
```

GPU overrides at submission time: `sbatch -G a100:1 ...` or `sbatch -G a100:1 -C a100_80 ...`. For a task longer than 4 hours, use `-p general -q public -t <d-hh:mm:ss>`.

## 5. Merge

Merging is cheap CPU work. Run it in a short interactive session:
```bash
interactive -t 30 -p htc
cd /scratch/<asurite>/madi/Custom_MADI
module load mamba/latest
source activate madiEnv
python analysis/neuropil_waveform_pilot/sol/merge_neuropil_pilot.py --shard-dir analysis/neuropil_waveform_pilot/data/shards_v2 --out-dir analysis/neuropil_waveform_pilot/data --reference-dir analysis/neuropil_waveform_pilot/data/shards
```
The `--reference-dir` option points at the old v1 shards (`data/shards`, if present). They are used only as a bit-for-bit regression reference: v2 must reproduce the v1 `S_mean` exactly for the same point ids, and the result is reported under `reference_match` in the QC file without affecting the status.
Exit code 0 means all checks passed. Exit code 1 means a check failed or shards are missing; read `hard_errors`, `missing_or_partial_shards` and `incomplete_notes` in `analysis/neuropil_waveform_pilot/data/neuropil_pilot_sol_qc.json`. Add `--allow-incomplete` only to inspect a partial run. The QC file then says `"complete": false`.

A task that ends `run_shard exit status: 3` with `nonfinite=['k_real']` (Slurm shows it as FAILED) has still written a complete shard. Each shard holds benchmark points with an empty compartment (free water, sticks, soma-only, corners), where k_se or k_ne is NaN by construction. The merger accepts NaN `k_real` only where θ makes that compartment empty, and counts it as `k_real_structural_nan` per shard. Any other NaN still fails the merge.

The equilibrium gate reports points with max |z| > 4 under `equilibrium.flagged_point_ids_gt_4`. It is diagnostic and does not change the exit code.

## 6. Download and verify

From the local repo root in Windows PowerShell:
```powershell
scp <asurite>@sol.asu.edu:/scratch/<asurite>/madi/Custom_MADI/analysis/neuropil_waveform_pilot/data/neuropil_pilot_merged.npz .\analysis\neuropil_waveform_pilot\data\
scp <asurite>@sol.asu.edu:/scratch/<asurite>/madi/Custom_MADI/analysis/neuropil_waveform_pilot/data/neuropil_pilot_sol_qc.json .\analysis\neuropil_waveform_pilot\data\
```
Verify the SHA-256 of the merged archive against the QC file:
```powershell
$qc = Get-Content .\analysis\neuropil_waveform_pilot\data\neuropil_pilot_sol_qc.json -Raw | ConvertFrom-Json
(Get-FileHash -Algorithm SHA256 .\analysis\neuropil_waveform_pilot\data\neuropil_pilot_merged.npz).Hash.ToLower()
$qc.merged_file.sha256
```
The two hash lines must match.

## 7. Next step

Tell Claude that the merged archive and QC file are downloaded and verified, so Stage 2 can proceed.

## Measured local timings and projected Sol walltime

Local RTX 2060 Max-Q (FP64 at 1/32 rate, so FP64-bound), ts = 1 µs, 340 ms, 152 columns, production walker count:

| point | Msteps/s | s per point (16 × 12,500) |
|---|---|---|
| cortical GM (0.70, 0.25, 6, 0.02, 2.0) | 138 | 492 |
| deep WM (0.80, 0.03, 4, 0.01, 2.3) | 127 | 535 |
| glioma core (0.85, 0.90, 7, 0.03, 1.8) | 84 | 813 |
| free water | 363 | 188 |
| explicit-3D packed (x3d 0) | 50 | ~1375 |

One task = 68 boundary-hit points + 1 twin + 1 explicit-3D point ≈ 4.9e12 boundary-hit-equivalent walker-steps,
≈ 10.4 h on the laptop. The A30 has full-rate FP64 (5.2 TFLOPS vs ~0.15 on the laptop) but 64-bit integer RNG
work speeds up only ~2×, so the A30 speed-up is bracketed at roughly 5–30×: about 0.35–2.1 h per task. That
range is why the smoke test's measured Msteps/s, not this table, decides the `-t` value (rule in step 3).
