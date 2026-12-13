# Site handoff | blocked before connection

No job IDs and no remote receipts. [Site sources](guide-map.md) and [local sign-off](../status.md). The code is ready for site validation. No submission is authorized by this document. Resume from the first incomplete step only.

## 1. Local PowerShell, study root

```powershell
python sol/control.py verify
Get-FileHash sol/upload.json -Algorithm SHA256
Get-FileHash sol/study-B.zip -Algorithm SHA256
```

The first command checks the local gate, package manifest and source hashes. The upload manifest digest is `65581143c83b239b842711b6495e4abd3881b5bd06301d9b90d243cf4c978ee8`. The ZIP (`9040f3422711a5133f101fec24fe272d9e69d35772f5ea0f4eb3f2e6bc1b300e`) contains `sol/upload.json` and its 33 files.

## 2. Access, transfer and discovery

BLOCKED-SOL. The Interactive Shell guide p2 illustrates `ssh -X asurite@sol.asu.edu` with a placeholder. The user's identity and approved access have not been established. No guide gives transfer, extraction, remote storage selection or retrieval instructions. Obtain those instructions from RC before proceeding. Preserve the relative paths and exact bytes under a new approved submission directory. Do not reuse an old raw directory. The following commands assume an authorized session already in that directory.

Remote login shell, discovery only

```bash
myjobs
myacct
myfairshare
myquota
module avail mamba
```

Reconcile job IDs and logs in `raw/requests` before any launch. Verify the default account is the authorized public research account and verify the available allocation, allowable array indices (`1-128`), job caps, scratch quota and retention. No class or private account is assumed. Stop if an explicit `-A <account>` flag is required or the index range is unsupported. Follow `RC-Sol Partitions and QoS` pp5-6 with the actual account and reverify any changed scripts.

Remote lightweight setup session

```bash
interactive -p lightwork
module purge
module load mamba/latest
source activate scicomp
module list
python sol/control.py verify
```

BLOCKED-SOL if the documented prebuilt environment (`scicomp`, `RC-Slurm - SBATCH Job Scripts` pp5-6) lacks the locked CPU packages. Guides do not specify a compatible environment creation command. Do not guess one. Use the exact lock in `environment/requirements.lock.txt` with RC help. The canary enforces the package and numerical lock. A different package stack requires fresh verification. Return to the submission directory in the login session for submission only.

## 3. Canary, remote submission shell

After all preceding blocks clear, run once

```bash
bash sol/submit.sh canary
myjobs
```

Read `raw/requests/canary-single/job` for the ID. Use `thisjob <jobID>` while queued, `myacct` and `seff <jobID>` after completion, or `scancel <jobID>` to cancel a verified job. Replace angle brackets with the recorded ID. Inspect `slurm.<jobID>.out` and `.err`. A valid `raw/canary.ok` requires successful upload verification and the two local reference echoes (`INT_00` and `INT_15`, checking `DOP853`, `F*`, and scaled Jacobians) within `1e-10` under Linux Slurm (`-p htc -q debug -t 0-00:15:00 -N 1 -c 1 --mem=4G`). Inspect `raw/canary.json` for hardware, versions and timings. Missing, failed or divergent results block release. No server command here was executed locally, so shell syntax and Slurm behavior require site validation.

## 4. Guarded execution, remote submission shell

Only after the canary passes and resources are confirmed, use a single high-cost reference shard as the first production job. Index `1` is `T000`, a full primary + audit-stress shard (12-start primary + 48-start stress + expanded bounds + 70:30 mixture + `N_eff` + duplicate-`F*` negative control; locally projected conservative worst `2170 s` vs `#SBATCH -p htc -q public -t 0-03:00:00 --mem=4G`). Record `seff`, memory and time before the rest. Do not inspect scientific values. Stop for resizing if headroom is inadequate.

```bash
bash sol/submit.sh shards 1
myjobs
```

The remaining range below specifies complete 128-truth coverage (`T001`..`T127`, indices `2-128`; indices `2-16` are audit+primary shards and `17-128` are primary-only shards). Use only ranges allowed by the verified account, subdividing contiguous indices as needed. Do not paste all stages at once. Wait for completed receipts at each boundary. No simultaneous or queued job count is inferred. Full ranges are blocked until the site confirms its limits.

```bash
bash sol/submit.sh shards 2-128
```

After all 128 truth shards complete, run the numerical integrity and sentinel audit. A failure blocks return.

```bash
bash sol/submit.sh seal-shards
```

Wait for `raw/shards.ok`. Array logs use `slurm.<arrayID>_<index>.out` and `.err`. The one-based list in `sol/shards.txt` maps each index `1..128` to `T000`..`T127`. Run `myjobs`, `myacct` and `seff` as above. The `raw/requests` directory and per-key `.request` reservations guard against duplicate submissions. These locks deliberately survive failures. On interruption first reconcile scheduler state, logs, `shard_Txxx.npz` and `shard_Txxx.json`. Preserve the original request record, failed outputs and locks in a separate approved archive before releasing only confirmed failed keys. Never clear an active or ambiguous reservation. Retry only the failed index with `bash sol/submit.sh shards <index>` only if that specific shard failed. Do not resubmit a successful range. A changed solver, environment or script requires versioning, verification and a new release.

## 5. Return

BLOCKED-SOL until RC provides the retrieval method. Preserve the complete `raw/` tree including `raw/canary.json`, `raw/canary.ok`, `raw/shards.ok`, `raw/requests/`, `raw/sol_prod/`, scheduler logs (`slurm.*.out`, `slurm.*.err`) and job accounting. Copy back to a clean verified study tree. Keep failed attempts separately. Local PowerShell after retrieval

```powershell
python sol/control.py return
if ($LASTEXITCODE -ne 0) { throw 'Invalid return' }
python cli.py return-driver --run-id sol_prod
```

The driver rechecks all 128 truth IDs, SHA-256 hashes, finite values, dimensions, recomputed raw SSEs, and all 9 frozen `F*` production sentinels before running the 10,000-resample truth-cluster bootstrap analysis and generating `reports/final.md`, `reports/verdict.json`, and `figures/fig1..fig5`.
