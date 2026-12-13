# Study B on Sol | manual runbook for Jaden

> **Release r02 (2026-12-12).** The r01 attempt (`/scratch/$USER/madi-b-614102-r01`) stopped at the first shard: a 1-ULP Linux/Windows difference in one frozen τ value tripped the bitwise truth-table hash. r02 ships the frozen truths as exact literals, and the canary now checks them. Leave the r01 folder untouched as a failed attempt. Start r02 in a new folder. The existing `madi_b_614102` environment can be reused (see step 4). Details: `prereg.md` §8 and `archive/r01_pre_linux_ulp_fix_2026-12-12/WHY.md`.

Use this guide in place of HANDOFF.md. No AI session is needed on Sol. You upload **B-Sol.zip** once, run a canary, one heavy shard, the remaining 127 shards and a seal job, then download **B-return.zip** and **B-return.sha256**. The next agent works on your PC ([FINISH_ON_PC.md](FINISH_ON_PC.md)).

B-Sol.zip contains every signed file from study-B.zip, unchanged, plus an `operator/` folder. The original `sol/*.sh` scripts point at the shared `scicomp` environment. The `operator/*.sh` launchers are identical except that they use a private environment built from the exact lock. `operator/files.json` hash-guards them.

Use a Windows PowerShell window and an SSH session. Each code block names its shell. Wait at each checkpoint and stop on any error. Never paste the whole page into a terminal. If you have already started, skip to "Reconnect" before you submit anything.

## 1. Windows PowerShell | verify your local copy

Connect to the ASU VPN and have Duo ready. Use your ASURITE username without @asu.edu. Keep this window open for the download.

```powershell
$study = 'C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\_board\4_lit_synthesis\astra_campaign\B_solver_audit'
Set-Location -LiteralPath $study
$asu = Read-Host 'ASURITE username'
$sol = "$asu@sol.asu.edu"
$remote = "/scratch/$asu/madi-b-614102-r02"
$hash = '9c355b88799fb7e894a66e67b5cb1364cad7dbdde89b175a082c07c562dc587c'
if ((Get-FileHash .\sol\B-Sol.zip -Algorithm SHA256).Hash -ne $hash) { throw 'Wrong upload archive' }
python sol/control.py verify
if ($LASTEXITCODE -ne 0) { throw 'Local release verification failed' }
ssh $sol
```

After SSH authenticates you are typing on Sol.

## 2. Sol login shell | check your account and create a fresh folder

```bash
whoami
myfairshare
sacctmgr show user "$USER" format=user,defaultaccount
myquota
myjobs
myacct
ls -ld "/scratch/$USER"
```

Check that your username matches, that your scratch directory exists, and that your default account is a research account allowed to use the public QoS. If it is class-only, ambiguous or belongs to the wrong lab, stop and ask RC. The measured projection is about 19 CPU-core-hours, and output is well under 1 GB. Scratch is not backed up, and files not accessed for 90 days are purged, so bring the return home promptly.

```bash
mkdir "/scratch/$USER/madi-b-614102-r02"
```

If the folder already exists, stop and reconcile the earlier run. If the command succeeds, leave SSH.

```bash
exit
```

## 3. Windows PowerShell | upload one file and reconnect

```powershell
scp .\sol\B-Sol.zip "${sol}:${remote}/B-Sol.zip"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed' }
ssh $sol
```

## 4. Sol | create the exact environment once

From the **login shell**, request a lightweight interactive session. RC lists environment creation as a lightwork task.

```bash
cd "/scratch/$USER/madi-b-614102-r02" && interactive -p lightwork
```

Wait until the prompt moves off the login node. Then, in the **lightwork shell**, run:

```bash
cd "/scratch/$USER/madi-b-614102-r02" || exit 1
pwd
echo '9c355b88799fb7e894a66e67b5cb1364cad7dbdde89b175a082c07c562dc587c  B-Sol.zip' | sha256sum -c -
```

Require `B-Sol.zip: OK`. Then run:

```bash
module purge
module load mamba/latest
mamba info --envs
```

If an environment named madi_b_614102 already exists from r01, reuse it: skip `mamba create` and the `pip install` line below (it already holds the exact lock). Still run `pip check` and preflight. Reuse it only if it is yours for this study and passes preflight. Never modify a shared environment. On first setup, create it and answer y when Mamba prompts you.

```bash
mamba create -n madi_b_614102 -c conda-forge python=3.11.9 pip
```

Activate it and unpack once. Do not re-extract over a working run.

```bash
source activate madi_b_614102
export PYTHONNOUSERSITE=1
python --version
python -m zipfile -e B-Sol.zip .
mkdir -p raw accounting failed
python -m pip install -r environment/requirements.lock.txt
python -m pip check
```

Require Python 3.11.9 and a successful install. These are the same package versions that passed the local gate on Windows. The canary checks that the Linux builds agree numerically. If an exact version is unavailable, stop and keep the error text. Do not use `--user`, change the lock or substitute scicomp.

```bash
python -m pip freeze > accounting/python-freeze.txt
module list > accounting/setup-modules.txt 2>&1
for f in operator/*.sh sol/*.sh; do bash -n "$f" || exit 1; done
python operator/ops.py preflight
```

Require `PASS: environment and both manifests`. If it fails, save the error and resolve it before continuing. Exit the interactive session once to return to the login shell.

```bash
exit
```

## 5. Sol login shell | submit the canary

Use **operator/submit.sh** for every submission. Do not edit either release.

```bash
cd "/scratch/$USER/madi-b-614102-r02" || exit 1
bash operator/submit.sh canary
myjobs
```

Expect "Submitted batch job" and a number. Once the job leaves `myjobs`, inspect it:

```bash
jid=$(awk '{print $NF}' raw/requests/canary-single/job)
seff "$jid" | tee accounting/canary-seff.txt
cat "slurm.$jid.out" "slurm.$jid.err"
cat raw/canary.json
test -s raw/canary.ok && echo 'CANARY PASSED'
```

Proceed only if the job completed, the JSON shows `"passed": true` and the last line prints CANARY PASSED. The canary recomputes the reference ODE, F★ signals and scaled Jacobians for fixtures INT_00 and INT_15, and requires agreement with the local values within 1e-10. It runs on htc with the debug QoS (15 minutes; one running debug job per user). If it fails, do not submit any arrays.

## 6. Sol login shell | run the heaviest shard first

Index 1 is T000, a full audit shard (primary fits plus 48-start stress, expanded bounds, 70:30 mixture and the duplicate-F★ negative control). Locally its conservative worst case was about 2,232 s. The limits are 3 h and 4 GB.

```bash
bash operator/submit.sh shards 1
myjobs
```

When it finishes, check its resource use and files:

```bash
jid=$(awk '{print $NF}' raw/requests/shards-1/job)
seff "${jid}_1" | tee accounting/first-shard-seff.txt
cat "slurm.${jid}_1.err"
test -s raw/sol_prod/shards/shard_T000.npz && test -s raw/sol_prod/shards/shard_T000.json && test ! -e raw/sol_prod/shards/shard_T000.lock && echo 'FIRST SHARD PRESENT'
```

Require completion, FIRST SHARD PRESENT and comfortable headroom below 4 GB and 3 h. If either is close, stop for a resource review. Do not examine scientific values. This index is real production work and is excluded below.

## 7. Sol login shell | remaining shards and seal

Indices 2–16 are audit shards (T001–T015, similar cost to T000). Indices 17–128 are primary-only shards (about 5 minutes each). If your account has smaller limits, split the range into contiguous, non-overlapping pieces (for example 2-16, then 17-128) and wait between pieces. Submit each index once. You may log out after you receive the job ID.

```bash
bash operator/submit.sh shards 2-128
myjobs
```

Wait until the array has finished (use `python operator/ops.py status` from the "Reconnect" section if unsure). All 128 must be present. Then submit the seal as its own job. It runs the numerical integrity check and the frozen F★ sentinels.

```bash
bash operator/submit.sh seal-shards
myjobs
```

After it finishes, run:

```bash
test -s raw/shards.ok && echo 'SHARDS PASSED'
myacct > accounting/jobs-final.txt
```

Wait for SHARDS PASSED. A sentinel or integrity failure blocks the return even if all files exist. Make sure all study jobs have ended.

## 8. Sol | package the return on a compute node

From the login shell:

```bash
interactive -p htc -c 1 --mem=4G
```

When the compute prompt appears:

```bash
cd "/scratch/$USER/madi-b-614102-r02" || exit 1
module purge
module load mamba/latest
source activate madi_b_614102
export PYTHONNOUSERSITE=1
python operator/ops.py status
python operator/ops.py pack
```

Wait for **RETURN READY** with a byte count and SHA-256. The packer reruns preflight, checks the canary receipt and every hash in `raw/shards.ok`, requires all 128 shard pairs with no locks, checks ZIP integrity, and refuses to replace an existing archive. If it fails, preserve the error and all files. Do not send a partial ZIP.

```bash
cat B-return.sha256
exit
```

Run `exit` once more to leave SSH.

## 9. Windows PowerShell | bring back exactly two files

If you closed PowerShell, rerun step 1 up to and including the `$remote` line. The destination folder must be new.

```powershell
Set-Location -LiteralPath $study
New-Item -ItemType Directory -Path .\incoming -ErrorAction Stop
scp "${sol}:${remote}/B-return.sha256" .\incoming\
if ($LASTEXITCODE -ne 0) { throw 'Checksum download failed' }
scp "${sol}:${remote}/B-return.zip" .\incoming\
if ($LASTEXITCODE -ne 0) { throw 'Archive download failed' }
$expected = ((Get-Content .\incoming\B-return.sha256 -Raw).Trim() -split '\s+')[0]
$actual = (Get-FileHash .\incoming\B-return.zip -Algorithm SHA256).Hash
if ($actual -ne $expected) { throw 'Checksum mismatch. Keep the Sol copy.' }
Write-Host 'Verified return. Ready for the PC agent.'
```

For a large or interrupted transfer, ASU recommends Globus: choose the official ASURC Sol collection and your Globus Connect Personal collection, transfer the same two files into `incoming`, then rerun the last four PowerShell lines. Keep the Sol copy until the PC agent has validated and archived the run. Then give the PC agent [FINISH_ON_PC.md](FINISH_ON_PC.md).

## Reconnect, monitor and recover

From Windows, run `ssh $sol` after restoring the variables. On the login node:

```bash
cd "/scratch/$USER/madi-b-614102-r02" || exit 1
myjobs
myacct
grep -H . raw/requests/*/job
ls -l raw/*.ok
```

Use `thisjob 12345` (your real ID) for a queued job, `seff 12345_7` for a completed array element, and `scancel 12345` only for a confirmed unwanted job. An array parent ID cancels the entire array. The seal job uses the worker's array-style log name, so match it with `ls slurm.12345*`.

For progress counts, request `interactive -p lightwork`, then on the compute node:

```bash
cd "/scratch/$USER/madi-b-614102-r02" || exit 1
module load mamba/latest
source activate madi_b_614102
export PYTHONNOUSERSITE=1
python operator/ops.py status
exit
```

Incomplete indices include pending tasks. Never retry just because a file is absent. If a task fails, save its logs, `seff` output and request ID, and confirm in `myacct` and `myjobs` that the exact task failed and is no longer active. Stop for review if a complete pair exists, `raw/shards.ok` exists, a request lacks a job ID, or the failure is numerical. Never clear reservations in bulk.

For a confirmed transient failure with **neither output file** and no seal, this example preserves a single failed reservation and lock. Set `i` to the failed one-based index, then check the displayed key and job:

```bash
i=7
key=$(sed -n "${i}p" sol/shards.txt)
echo "$key"
cat "raw/requests/$key.request"
cat "$(cat "raw/requests/$key.request")/job"
myjobs
myacct
```

Only after confirming the failure, run:

```bash
(
  set -e
  test -n "$key"
  test ! -e raw/shards.ok
  test ! -e "raw/sol_prod/shards/shard_$key.npz"
  test ! -e "raw/sol_prod/shards/shard_$key.json"
  keep="failed/$key-$(date +%s)"
  mkdir "$keep"
  mv "raw/requests/$key.request" "$keep/"
  if test -e "raw/sol_prod/shards/shard_$key.lock"; then mv "raw/sol_prod/shards/shard_$key.lock" "$keep/"; fi
  if test -d "raw/requests/shards-$i"; then mv "raw/requests/shards-$i" "$keep/"; fi
  bash operator/submit.sh shards "$i"
)
```

If you cannot recover safely, keep Sol intact and bring the relevant logs, manifests and error text back to a PC agent. Do not change acceptance criteria.

## Sources and verification boundary

The local study passed its gate ([gate/GO.json](../gate/GO.json), 17/17). This runbook uses [the downloaded RC guide map](guide-map.md) plus the official ASU pages for [transfer (VPN, scp, Globus)](https://docs.rc.asu.edu/transferring-to-supercomputer/), [Mamba](https://docs.rc.asu.edu/mamba/), [Python package installation](https://docs.rc.asu.edu/python-package-installation/), [scratch storage](https://docs.rc.asu.edu/scratch/), [partitions and QoS](https://docs.rc.asu.edu/partitions-and-qos/) and [array examples](https://docs.rc.asu.edu/slurm-job-array-examples/), and it follows the study C runbook pattern. The run-directory and environment names are study choices.

**r02 tested on Linux (WSL Ubuntu, glibc 2.39, numpy 2.1.0, scipy 1.14.1, psutil 6.0.0):** `control.py verify`, then the canary with the truth-table check (passed: reference diff 0, F★ 1.1e-16, Jacobian 3.3e-16), then the T000 production shard that failed on Sol (completed in 21 min 42 s on one core, both outputs written).

**Tested locally (2026-12-12, r01 bundle):** extraction of B-Sol.zip into a clean folder, `bash -n` on all launchers, preflight, the tamper check, and the canary, one real primary shard (T127, 4 min 15 s) and the return packer. These ran through `operator/submit.sh` with stand-ins for `sbatch`, `module` and `activate`. The duplicate canary, duplicate shard, overlapping range and out-of-range submissions were refused by the identical guard code in `sol/submit.sh`. `operator/submit.sh` differs only in the launcher paths.

**Not tested:** Sol access, package availability on Sol, real Slurm behavior and the transfer.
