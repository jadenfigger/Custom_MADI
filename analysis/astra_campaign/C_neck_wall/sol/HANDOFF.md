# Site handoff | blocked before connection

No job IDs and no remote receipts. [Site sources](guide-map.md) and [local sign-off](../status.md). The code is ready for site validation. No submission is authorized by this document. Resume from the first incomplete step only.

## 1. Local PowerShell, study root

```powershell
python sol/control.py verify
Get-FileHash sol/upload.json -Algorithm SHA256
Get-FileHash sol/study-C.zip -Algorithm SHA256
```

The first command checks the local gate, package manifest and source hashes. The upload manifest digest is e0db9aa94765fcaaa9572b6f483e5f744176bc9b0154bca5a3a05992529fd051. The ZIP contains that manifest and its 112 files. The deliberately damaged gate fixture is expected and covered by the outer receipt.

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

Reconcile job IDs and logs in raw/requests before any launch. Verify the default account is the authorized public research account and verify the available allocation, allowable array indices, job caps, scratch quota and retention. No class or private account is assumed. Stop if an explicit account is required or the index range is unsupported. Follow Partitions pp5-6 with the actual account and reverify any changed scripts.

Remote lightweight setup session

```bash
interactive -p lightwork
module purge
module load mamba/latest
source activate scicomp
module list
python sol/control.py verify
```

BLOCKED-SOL if the documented prebuilt environment lacks the locked CPU packages. Guides do not specify a compatible environment creation command. Do not guess one. Use the exact lock in environment/requirements.txt with RC help. The canary enforces the package lock. A different package stack requires fresh verification. Return to the submission directory in the login session for submission only.

## 3. Canary, remote submission shell

After all preceding blocks clear, run once

```bash
bash sol/submit.sh canary
myjobs
```

Read raw/requests/canary-single/job for the ID. Use `thisjob <jobID>` while queued, `myacct` and `seff <jobID>` after completion, or `scancel <jobID>` to cancel a verified job. Replace angle brackets with the recorded ID. Inspect slurm.<jobID>.out and .err. A valid raw/canary.ok requires successful upload verification and the two local reference echoes within 1e-10 under Linux Slurm. Inspect raw/canary.json for hardware, versions and timings. Missing, failed or divergent results block release. No server command here was executed locally. Git Bash's Windows runtime could not initialize in the sandbox, so shell syntax and Slurm behavior still require site validation.

## 4. Guarded execution, remote submission shell

Only after the canary passes and resources are confirmed, use a single high-cost reference shard as the first production job. This is test case 0, A x b=1. Record seff, memory and time before the rest. Do not inspect scientific values. Stop for resizing if headroom is inadequate.

```bash
bash sol/submit.sh signals 653
myjobs
```

The ranges below specify complete coverage. Use only ranges allowed by the verified account, subdividing contiguous indices as needed. Do not paste all stages at once. Wait for completed receipts at each boundary. No simultaneous or queued job count is inferred. Full ranges are blocked until the site confirms its limits.

```bash
bash sol/submit.sh signals 1-652
bash sol/submit.sh signals 654-4040
```

After all 4,040 signal tasks complete, run the numerical audit. A failure blocks calibration.

```bash
bash sol/submit.sh seal-signals
```

Wait for raw/signals.ok. Submit calibration within approved limits.

```bash
bash sol/submit.sh calibration 1-1280
```

After all 1,280 blocks complete, freeze empirical cutoffs.

```bash
bash sol/submit.sh seal-calibration
```

Wait for raw/calibration.ok and raw/thresholds.json, then run blind inference.

```bash
bash sol/submit.sh inference 1-2300
```

After all blind fits complete, seal the predictions.

```bash
bash sol/submit.sh seal-inference
```

Wait for raw/inference.ok. Array logs use slurm.<arrayID>_<index>.out and .err. The one-based lists in sol map each index to its output. Run myjobs, myacct and seff as above. The request directory and per-key reservation guard against duplicate submissions. These locks deliberately survive failures. On interruption first reconcile scheduler state, logs, .npz and .npz.json. Preserve the original request record, failed outputs and locks in a separate approved archive before releasing only confirmed failed keys. Never clear an active or ambiguous reservation. Retry only the failed index with the same stage and single index, for example `bash sol/submit.sh signals 653` only if that specific shard failed. Do not resubmit a successful range. A changed solver, environment or script requires versioning, verification and a new release.

## 5. Return

BLOCKED-SOL until RC provides the retrieval method. Preserve the complete raw tree including all stage seals, requests and hash receipts, scheduler logs and job accounting. Copy back to a clean verified study tree. Keep failed attempts separately. Local PowerShell after retrieval

```powershell
python sol/control.py return
if ($LASTEXITCODE -ne 0) { throw 'Invalid return' }
python return_driver.py logs/gate01 return01
```

The driver rechecks all keys, hashes, finite values, dimensions, calibration, refinement and a regenerated blind block before analysis. It uses reports/return01/final.md and refuses to replace an existing report. Preserve a failed analysis and use a new return ID for a clean retry.
