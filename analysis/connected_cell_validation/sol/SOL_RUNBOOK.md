# Connected-cell validation: Sol runbook (Stage 1 → Stage 2)

Every command block is labelled **Windows PowerShell** (your PC) or **Sol shell** (after `ssh` to Sol). Run the blocks in order.

**Placeholders**
- `<asurite>` is your ASU login.
- `<JOBID>` is the number that `sbatch` prints.
- `<account>` is only needed if `myfairshare` lists more than one account. In that case, add `-A <account>` to **every** `sbatch` and `interactive` line.

Nothing here assumes a GPU model, partition limit, account, QoS, installed package or quota. Step 2 discovers them. Each operational choice cites its page in `RC_GUIDE_INDEX.md`.

**Rules (RC guides)**
- No compute on login nodes. Login nodes are used only for `ssh`, `scp`, `tar`, `sha256sum`, `sbatch`, `myjobs` and the like.
- No `sleep` inside jobs.
- Scripts must have LF line endings.
- `--export=NONE`, `module load mamba/latest` and `source activate madiEnv` are already inside every script.

**What is transferred:** a 60 KB checksummed archive of code, manifests and scripts (via git or scp). No participant data and no libraries.

## 0. What runs where

| Phase | Manifest | Runs | Slurm | Purpose |
|---|---|---|---|---|
| Preflight | `manifest/manifest_preflight.json` | 4 tiny runs | 1 GPU task, `debug` QoS, ≤ 15 min | Environment + CUDA + every run kind works on Sol |
| Pilot | `manifest/manifest_pilot.json` | 9 runs, 2–4 batches | 1 GPU task, htc, ≤ 2 h | Timing, throughput, batch variance, convergence/rotation inputs |
| Production | `manifest/manifest_v1.json` | 64 runs (16 × 65,536 walkers) | GPU array `0-11`, htc, ≤ 2 h each | The study data |

Preflight and pilot shards are **never** merged with production. Each phase has its own manifest (`phase` field), and the merger enforces this.

## Budget and sizing rule

**Cost unit.** One unit is 16 batches × 65,536 walkers × 57,000 steps = 5.98e10 walker-steps. A locality pair counts double, because two geometries are walked.

**Production size.** 96 units = 5.7e12 walker-steps, packed into 12 tasks of 8 units each.

**Measured locally** (RTX 2060 laptop GPU, through the real runner, including geometry build and host reduction):

| Run type | Rate (walker-steps/s) |
|---|---|
| Sphere | 3.5–3.6e8 |
| Process cells | 2.6–2.8e8 |
| Locality | 1.3–1.7e8 (per walker-step of both geometries) |
| Lattice | 0.9–2.7e8 (depends on batch size) |

At these rates, production would take about 8–15 GPU-h on that laptop GPU. **The Sol rate has not been measured.** The pilot measures it, and `ccv_check` prints the projection.

| Resource | Request / estimate |
|---|---|
| GPU-hours | Expected 3–15 GPU-h. Hard ceiling = 12 tasks × 2 h = 24 GPU-h. Preflight ≤ 0.25 h, pilot ≤ 2 h |
| Wall time | Each task requests 2 h; the runner stops cleanly at 100 min (exit 2) and resumes on resubmit. The longest single run (ts = 0.25 µs convergence, 4 units) is projected at 15–45 min |
| Memory | 24 GiB requested (RC default per GPU, stated explicitly). Host use per batch is < 2 GiB |
| Storage | Shards ≈ 0.27 GB, merged ≈ 0.27 GB, logs < 50 MB. About 0.6 GB in scratch. Check with `myquota` |
| CPU | `-c 4` per GPU task. The direction reduction uses numba threads and is bit-identical for any thread count |

**Sizing rule.**
- Task minutes ≈ 8 units × 5.98e10 / (pilot rate) / 60.
- Each **run** must fit in 100/2 = 50 min. `ccv_check` checks this.
- If a task exceeds 100 min, the runner exits 2 after finishing its current run; resubmitting the same command continues.
- If the pilot projects more than 24 GPU-h, or the SE check fails, **stop and send the pilot outputs to the lead**. Do not edit the manifest on Sol.

## 1. Transfer and checksum

The study code is on GitHub, branch **`connected-cell-validation`** of `jadenfigger/Custom_MADI`. That branch builds on `neuropil-waveform-pilot`.

The run folder on Sol is always `/scratch/<asurite>/madi/ccv`. It is unpacked from the checksummed transfer archive, so every later step is the same whichever option you use.

### Option A (recommended): git pull on Sol

**Sol shell** (login node; git and file operations only), in your existing checkout:

```bash
cd /scratch/<asurite>/madi/Custom_MADI
git status --short
```

If `git status` lists **modified tracked files** (lines starting with ` M` or `M `), stop. Do not discard them; tell the lead. Untracked outputs (`??`) are fine.

```bash
git fetch origin
git checkout connected-cell-validation
git pull --ff-only
git log -1 --format="%H %s"
```

Copy the committed archive into the run folder and verify it:

```bash
mkdir -p /scratch/<asurite>/madi/ccv
cd /scratch/<asurite>/madi/ccv
cp /scratch/<asurite>/madi/Custom_MADI/analysis/connected_cell_validation/sol/transfer/ccv_transfer_ccv-v1-production.tar.gz* .
sha256sum -c ccv_transfer_ccv-v1-production.tar.gz.sha256
grep -A2 '"transfer_archive"' /scratch/<asurite>/madi/Custom_MADI/analysis/connected_cell_validation/STAGE1_IDENTITY.json
```

The `sha256sum -c` line must end in `OK`, and the hash it checks must equal `sha256` in the identity file. Then continue at **Unpack** below.

### Option B: scp from your PC

**Windows PowerShell**, from the study folder:

```powershell
cd C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\analysis\connected_cell_validation
(Get-FileHash -Algorithm SHA256 .\sol\transfer\ccv_transfer_ccv-v1-production.tar.gz).Hash.ToLower()
Get-Content .\sol\transfer\ccv_transfer_ccv-v1-production.tar.gz.sha256
```

The two hashes must be identical, and must match `transfer_archive.sha256` in `STAGE1_IDENTITY.json`.

```powershell
ssh <asurite>@sol.asu.edu "mkdir -p /scratch/<asurite>/madi/ccv"
```

```powershell
scp .\sol\transfer\ccv_transfer_ccv-v1-production.tar.gz .\sol\transfer\ccv_transfer_ccv-v1-production.tar.gz.sha256 <asurite>@sol.asu.edu:/scratch/<asurite>/madi/ccv/
```

**Sol shell:**

```bash
cd /scratch/<asurite>/madi/ccv
sha256sum -c ccv_transfer_ccv-v1-production.tar.gz.sha256
```

### Unpack (both options)

**Sol shell** (login node; file operations only):

```bash
cd /scratch/<asurite>/madi/ccv
tar -xzf ccv_transfer_ccv-v1-production.tar.gz
sha256sum -c SHA256SUMS
grep -c $'\r' sol/*.sbatch
mkdir -p logs out
```

**Expected output:**
- Every `sha256sum -c` line ends in `OK`.
- `grep` prints `:0` for every script. If it doesn't, run `dos2unix sol/*.sbatch` (SBATCH p7).

From here on, every Sol command runs in `/scratch/<asurite>/madi/ccv`, **not** in the git checkout.

## 2. Hardware, account and environment discovery

**Sol shell** (login node; read-only queries):

```bash
myfairshare
myquota
sinfo -p htc -o "%P %a %l %D %G" | head
sinfo -o "%P %G" | grep -i gpu | sort -u
```

**Record:**
- your account(s)
- the htc time limit (it must be ≥ 2 h)
- which GPU types htc offers.

**GPU type.** The GPU array job requests a full A100 (`#SBATCH -G a100:1`, either the 40 or the 80 GB model). Check that `a100` appears in the htc GRES column:

```bash
sinfo -p htc -o "%P %G" | grep -i a100
```

If htc lists no `a100`, find the partition that does with `sinfo -o "%P %G" | grep -i a100`. Then add `-p <that partition>` to the GPU `sbatch` lines below, provided its time limit is ≥ 2 h. If no partition you can use lists `a100`, stop and tell the lead; do not fall back on a guess.

**Sol shell** (compute node: an interactive GPU session, about 20 min):

```bash
interactive -p htc -q public -G a100:1 -c 2 -t 0-00:20:00
```

Wait until the prompt changes from a login node to a compute node, then:

```bash
nvidia-smi --query-gpu=name,memory.total --format=csv
module load mamba/latest
source activate madiEnv
python -c "import sys, numpy, numba, scipy; from numba import cuda; print(sys.version.split()[0], numpy.__version__, numba.__version__, scipy.__version__, cuda.is_available()); print(cuda.get_current_device().name)"
exit
```

**Pass:** the last command prints `True` and a GPU name.
- If `madiEnv` is missing, rebuild it per `docs/sol_package_guide.md` (in a lightwork/aux-interactive session).
- The code needs only numpy, numba with CUDA, and scipy (the latter only for the lattice calibration). It ran locally with numpy 2.1 / numba 0.63; numpy 1.26 is **untested**.

## 3. Preflight (debug QoS, ≤ 15 min)

**Sol shell** (login node; submission only), from `/scratch/<asurite>/madi/ccv`:

```bash
sbatch -q debug -t 0-00:15:00 --array=0 sol/ccv_array.sbatch manifest/manifest_preflight.json out/preflight
```

When `myjobs` no longer lists it:

```bash
tail -n 25 logs/ccv_<JOBID>_0.out
cat logs/ccv_<JOBID>_0.err
sbatch -q debug -t 0-00:15:00 sol/ccv_check.sbatch manifest/manifest_preflight.json out/preflight out/preflight_merged.npz out/preflight_qc.json
```

Then, after the check job finishes:

```bash
tail -n 40 logs/ccv_check_<JOBID2>.out
```

**Pass:**
- the runner log ends with `runner exit status: 0`
- the check log ends with `ALL PASS`, with the GPU name printed on each run line.

**Fail:** send both logs to the lead. Exit codes: 125 = out of memory, 127 = command not found, 129–192 = signal (SBATCH p8).

## 4. Pilot (timing/convergence; separate from production)

**Sol shell:**

```bash
sbatch --array=0 sol/ccv_array.sbatch manifest/manifest_pilot.json out/pilot
```

After it finishes (a GPU-timed run, up to about 45 min):

```bash
tail -n 15 logs/ccv_<JOBID>_0.out
sbatch sol/ccv_check.sbatch manifest/manifest_pilot.json out/pilot out/pilot_merged.npz out/pilot_qc.json
```

```bash
tail -n 40 logs/ccv_check_<JOBID2>.out
seff <JOBID>_0
```

**Pass:**
- `ALL PASS`, which includes:
  - zero violations
  - lattice calibration
  - projected production SE ≤ σ_m/20
  - the sizing rule
- the printed `projected production` is ≤ 24 GPU-h.

**GPU check.** The `nvidia-smi` line near the top of `logs/ccv_<JOBID>_0.out`, and every run line of the check log, must name an **A100** (e.g. `NVIDIA A100-SXM4-80GB` or `-40GB`). Anything else means the request was not honoured: stop and tell the lead. The production projection assumes the pilot ran on the same GPU type as production.

**Decision point.** Production starts only after an `ALL PASS` pilot. If anything fails, stop and return the pilot files (step 8) to the lead.

## 5. Production array

**Sol shell:**

```bash
sbatch --array=0-11 sol/ccv_array.sbatch manifest/manifest_v1.json out/production
```

**A100 availability.** All 12 tasks request an A100. Slurm starts as many as there are free A100s, and queues the rest. Nothing needs throttling: each task is independent and resumable.

**Monitoring** (login node; cheap; Commands p1, Arrays p4):

```bash
myjobs
squeue -u <asurite>
thisjob <JOBID>
```

**Logs:**
- `logs/ccv_<JOBID>_<task>.out` and `.err`
- shards in `out/production/<run_id>.npz` plus `.json`

After the array finishes, to find the failed or stopped tasks:

```bash
grep -L "runner exit status: 0" logs/ccv_<JOBID>_*.out
seff <JOBID>_<task>
```

`grep -L` lists every task log that did **not** end with exit 0. Exit 2 means the task stopped at 100 min with more runs to do; it is not an error.

## 6. Rerun failed or stopped tasks

**Sol shell.** Example for tasks 3 and 7. Valid shards are skipped, so only the missing runs are recomputed, with identical seeds:

```bash
sbatch --array=3,7 sol/ccv_array.sbatch manifest/manifest_v1.json out/production
```

Repeat until every task log ends with `runner exit status: 0`.

Never resubmit a task while the same task is still queued or running (check `myjobs` first). Two jobs on the same run would race on its temporary files (audit note).

**Never** delete or hand-edit a shard. A corrupt shard is rejected by the merger; after you report it, the lead decides.

## 7. Merge and validate

**Sol shell:**

```bash
sbatch sol/ccv_merge.sbatch manifest/manifest_v1.json out/production out/ccv_v1_merged.npz out/ccv_v1_qc.json
```

After it finishes:

```bash
tail -n 5 logs/ccv_merge_<JOBID>.out
sha256sum out/ccv_v1_merged.npz
grep merged_sha256 out/ccv_v1_qc.json
```

**Pass:**
- `merge OK: merged=64/64 missing=0 errors=0 complete=True`
- the `sha256sum` matches `merged_sha256` in the QC file.

**Fail:** the QC json lists every error. Rerun the named tasks (step 6), or send the QC json to the lead.

## 8. Package and download the return files

**Sol shell** (login node; one tar of the outputs, logs and sidecars):

```bash
cd /scratch/<asurite>/madi/ccv
sha256sum out/ccv_v1_merged.npz out/ccv_v1_qc.json out/pilot_merged.npz out/pilot_qc.json out/preflight_merged.npz out/preflight_qc.json > out/ccv_return_members.sha256
tar -czf ccv_return.tar.gz out/ccv_v1_merged.npz out/ccv_v1_qc.json out/pilot_merged.npz out/pilot_qc.json out/preflight_merged.npz out/preflight_qc.json out/ccv_return_members.sha256 out/preflight/*.json out/pilot/*.json out/production/*.json logs
sha256sum ccv_return.tar.gz > ccv_return.tar.gz.sha256
cat ccv_return.tar.gz.sha256
```

**Windows PowerShell.** Exact local return directory: `analysis\connected_cell_validation\sol_returns\`.

```powershell
cd C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\analysis\connected_cell_validation
New-Item -ItemType Directory -Force .\sol_returns
```

```powershell
scp <asurite>@sol.asu.edu:/scratch/<asurite>/madi/ccv/ccv_return.tar.gz .\sol_returns\
```

```powershell
scp <asurite>@sol.asu.edu:/scratch/<asurite>/madi/ccv/ccv_return.tar.gz.sha256 .\sol_returns\
```

```powershell
(Get-FileHash -Algorithm SHA256 .\sol_returns\ccv_return.tar.gz).Hash.ToLower()
Get-Content .\sol_returns\ccv_return.tar.gz.sha256
```

The two hashes must be identical. Do **not** unpack the archive: Stage 2 unpacks it into its own folder and checks every member hash.

**Files to return:** `sol_returns\ccv_return.tar.gz` and `sol_returns\ccv_return.tar.gz.sha256`. The archive contains:
- the production, pilot and preflight merged files and their QC
- the member hashes
- every shard sidecar
- every Slurm log.

Then start Stage 2 with:

> Stage 2. Sol outputs are in C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\analysis\connected_cell_validation\sol_returns. Read STAGE2_HANDOFF.md, validate them and complete the study.

## Not verified before handoff

- Nothing has run on Sol, on an A100, A30 or MIG slice, or under Slurm. The sbatch scripts were checked for syntax and LF endings only.
- numpy 1.26 is untested; the code ran on numpy 2.1 / numba 0.63.
- `-G a100:1` and the `debug` QoS combination come from the RC pages, not from a test. Whether htc offers A100s to your account is checked in step 2.
