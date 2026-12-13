# Study C on Sol | manual runbook for Jaden

Use this guide in place of HANDOFF.md for the operator bundle. No AI session is needed on Sol. You upload **C-Sol.zip** once, run three stages with checks between them, then download **C-return.zip** and **C-return.sha256**. The next agent works on your PC.

Use a Windows PowerShell window and a separate SSH window. Each code block below names its shell. Wait at each checkpoint. Stop on an error. Never paste the whole page into a terminal. If you have already started, skip to “Reconnect” before issuing any submissions.

## 1. Windows PowerShell | verify your local copy

Connect to the ASU VPN and have Duo ready. Use your ASURITE username without @asu.edu. Keep this window open for the download.

```powershell
$study = 'C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing\madi_gpu\Custom_MADI\_board\4_lit_synthesis\astra_campaign\C_neck_wall'
Set-Location -LiteralPath $study
$asu = Read-Host 'ASURITE username'
$sol = "$asu@sol.asu.edu"
$remote = "/scratch/$asu/madi-c-614103-r01"
$hash = '344d8e057452db70dc2a8c6c065c5dcdcb818541e12b631f0e7175348e741f81'
if ((Get-FileHash .\sol\C-Sol.zip -Algorithm SHA256).Hash -ne $hash) { throw 'Wrong upload archive' }
python sol/control.py verify
if ($LASTEXITCODE -ne 0) { throw 'Local release verification failed' }
ssh $sol
```

After SSH authenticates you are typing on Sol. The original study-C.zip lacks the private launchers. Use C-Sol.zip for this guide. It contains all the original signed files, unchanged, plus an operator folder.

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

Check that your username matches the PowerShell entry, your scratch directory exists and you have a research account allowed to use public QoS. The commands below use your **default account**. If it is class-only, ambiguous, or the wrong lab, stop and ask RC to confirm the right allocation. Do not charge an unrelated group. The provisional compute budget is about 600 CPU-core-hours. Check available quota for several GB of output, another full copy for the ZIP and tens of thousands of files. Allow roughly 15 GB free as planning headroom. Scratch is temporary.

```bash
mkdir "/scratch/$USER/madi-c-614103-r01"
```

If the folder exists, stop and reconcile the earlier run. If the command succeeds, return to the same PC PowerShell window.

```bash
exit
```

## 3. Windows PowerShell | upload one file and reconnect

```powershell
scp .\sol\C-Sol.zip "${sol}:${remote}/C-Sol.zip"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed' }
ssh $sol
```

## 4. Sol | create the exact environment once

From the **login shell** request a lightweight interactive compute session.

```bash
cd "/scratch/$USER/madi-c-614103-r01" && interactive -p lightwork
```

Wait until the prompt moves off the login node. In the **lightwork shell** run

```bash
cd "/scratch/$USER/madi-c-614103-r01" || exit 1
pwd
echo '344d8e057452db70dc2a8c6c065c5dcdcb818541e12b631f0e7175348e741f81  C-Sol.zip' | sha256sum -c -
```

Require `C-Sol.zip: OK`. Then run

```bash
module purge
module load mamba/latest
mamba info --envs
```

If there is already an environment named madi_c_614103, reuse only if it is yours for this study and passes preflight. Never modify a shared environment. On first setup create it and answer y when Mamba prompts to proceed.

```bash
mamba create -n madi_c_614103 -c conda-forge python=3.11.9 pip
```

Activate it and unpack once. Do not re-extract over a working run.

```bash
source activate madi_c_614103
export PYTHONNOUSERSITE=1
python --version
python -m zipfile -e C-Sol.zip .
mkdir -p raw accounting failed
python -m pip install -r environment/requirements.txt
python -m pip check
```

Require Python 3.11.9 and a successful install. If an exact version is unavailable, stop and keep the error text. Do not use --user, change the lock or substitute scicomp. The private environment must be visible in your future batch jobs.

```bash
python -m pip freeze > accounting/python-freeze.txt
module list > accounting/setup-modules.txt 2>&1
for f in operator/*.sh; do bash -n "$f" || exit 1; done
python operator/ops.py preflight
```

Require `PASS: environment and both manifests`. On a failure, save the error and resolve it before continuing. Exit the interactive session once to return to the login shell.

```bash
exit
```

## 5. Sol login shell | submit the canary

Use **operator/submit.sh** for every submission. It uses the private environment. The original sol/submit.sh still points to scicomp. Do not edit either release.

```bash
cd "/scratch/$USER/madi-c-614103-r01" || exit 1
bash operator/submit.sh canary
myjobs
```

Expect “Submitted batch job” and a number. A submission message only means the scheduler accepted it. Once that job leaves myjobs, inspect its results.

```bash
jid=$(awk '{print $NF}' raw/requests/canary-single/job)
seff "$jid" | tee accounting/canary-seff.txt
cat "slurm.$jid.out" "slurm.$jid.err"
cat raw/canary.json
test -s raw/canary.ok && echo 'CANARY PASSED'
```

Proceed only if completed successfully, the JSON shows passed true and the final line prints CANARY PASSED. The code compares local and site echoes within 1e-10. The debug time limit is 15 minutes. If it fails, do not submit any arrays.

## 6. Sol login shell | run one production task first

```bash
bash operator/submit.sh signals 653
myjobs
```

When finished, check the actual resource use and files.

```bash
jid=$(awk '{print $NF}' raw/requests/signals-653/job)
seff "${jid}_653" | tee accounting/first-signal-seff.txt
cat "slurm.${jid}_653.err"
test -s raw/test-000-12.npz && test -s raw/test-000-12.npz.json && test ! -e raw/test-000-12.lock && echo 'FIRST SIGNAL PRESENT'
```

Require completion, FIRST SIGNAL PRESENT and comfortable headroom below 8 GiB and four hours. If memory or runtime is close to either limit, stop for a resource review. Do not examine signal values or tune the design. This index is real production work and is excluded below.

## 7. Sol login shell | three stages

ASU lists a 50,000-task maximum per array. Your account can have additional limits. The commands assume these ranges fit your authorized allocation. If you need smaller batches, split the listed ranges into contiguous nonoverlapping pieces and wait between pieces. For example, 1-652 can become 1-300, 301-600 and 601-652. Submit each index once. The submission wrapper creates reservation files and can take a while. Do not interrupt it. You may log out after receipt of the job IDs.

### A. Generate all remaining signals

```bash
bash operator/submit.sh signals 1-652
bash operator/submit.sh signals 654-4040
myjobs
```

Wait for both arrays to finish. Use the progress check below if unsure. Expect 4,040 pairs including 653. Then submit the stage check as its own job.

```bash
bash operator/submit.sh seal-signals
myjobs
```

After the check finishes run

```bash
test -s raw/signals.ok && echo 'SIGNALS PASSED'
```

Wait for SIGNALS PASSED. A numerical refinement failure blocks the next stage even if all files exist.

### B. Calibrate on independent sealed simulations

```bash
bash operator/submit.sh calibration 1-1280
myjobs
```

Wait until all 1,280 pairs are complete. Then run

```bash
bash operator/submit.sh seal-calibration
myjobs
```

After this job finishes run

```bash
test -s raw/calibration.ok && test -s raw/thresholds.json && echo 'CALIBRATION PASSED'
```

Wait for CALIBRATION PASSED. This freezes the cutoffs before inference.

### C. Fit the blinded data

```bash
bash operator/submit.sh inference 1-2300
myjobs
```

Wait for all 2,300 pairs. Then run

```bash
bash operator/submit.sh seal-inference
myjobs
```

After this job finishes run

```bash
test -s raw/inference.ok && echo 'INFERENCE PASSED'
myacct > accounting/jobs-final.txt
```

Wait for INFERENCE PASSED. Ensure all study jobs have ended. The seals are JSON files even though their names end in .ok.

## 8. Sol | package the return on a compute node

From the login shell request a compute session. Packaging checks and reads several GB.

```bash
interactive -p htc -c 1 --mem=8G
```

When the compute prompt appears

```bash
cd "/scratch/$USER/madi-c-614103-r01" || exit 1
module purge
module load mamba/latest
source activate madi_c_614103
export PYTHONNOUSERSITE=1
python operator/ops.py status
python operator/ops.py pack
```

Wait for **RETURN READY** with a byte count and SHA-256. The packer checks the canary, all stage hashes, all 7,620 paired files and receipts, and ZIP integrity. It refuses to replace an existing archive. If it fails, preserve the error and all files. Do not send a partial ZIP as a complete return.

```bash
cat C-return.sha256
exit
```

That exits the compute session. Run `exit` once more to leave SSH if using the same PowerShell window.

## 9. Windows PowerShell | bring back exactly two files

Use the original PowerShell variables. If you closed PowerShell, rerun the variable assignments and Set-Location from step 1 through the $remote line only. The destination folder must be new.

```powershell
Set-Location -LiteralPath $study
New-Item -ItemType Directory -Path .\incoming -ErrorAction Stop
scp "${sol}:${remote}/C-return.sha256" .\incoming\
if ($LASTEXITCODE -ne 0) { throw 'Checksum download failed' }
scp "${sol}:${remote}/C-return.zip" .\incoming\
if ($LASTEXITCODE -ne 0) { throw 'Archive download failed' }
$expected = ((Get-Content .\incoming\C-return.sha256 -Raw).Trim() -split '\s+')[0]
$actual = (Get-FileHash .\incoming\C-return.zip -Algorithm SHA256).Hash
if ($actual -ne $expected) { throw 'Checksum mismatch. Keep the Sol copy.' }
Write-Host 'Verified return. Ready for the PC agent.'
```

For a large or interrupted download, ASU recommends Globus. In Globus File Manager choose the ASURC Sol collection and your computer's Globus Connect Personal collection. Transfer the same two files from the directory in step 4 to incoming. Run the last four PowerShell lines to check the hash. Preserve an incomplete earlier transfer under a different name. Keep Sol outputs until the PC agent has validated and archived the run.

The archive contains the signed study tree, private launchers, **all of raw/** (including job requests, canary, seals, frozen cutoffs, 7,620 NPZs and 7,620 sidecars), accounting, failed attempts kept in failed/, and slurm.*.out and slurm.*.err. No environment directory from your home folder, other project data or LLM session is needed. Do not extract into the original study. Give the PC agent [FINISH_ON_PC.md](FINISH_ON_PC.md).

## Reconnect, monitor and recover

From Windows use `ssh $sol` after restoring the variables. On the login node run

```bash
cd "/scratch/$USER/madi-c-614103-r01" || exit 1
myjobs
myacct
grep -H . raw/requests/*/job
ls -l raw/*.ok
```

Use `thisjob 12345` with your real ID for a queued task. Use `seff 12345_653` for a completed array element. To cancel only a confirmed unwanted job, use `scancel 12345` with the actual ID. An array parent ID can cancel the entire array. For seal logs, match the ID with `ls slurm.12345*` since seal jobs use the worker's array-style log template.

For counts, request `interactive -p lightwork`, then on the compute node run

```bash
cd "/scratch/$USER/madi-c-614103-r01" || exit 1
module load mamba/latest
source activate madi_c_614103
python operator/ops.py status
exit
```

Incomplete indices include pending tasks. Never retry merely because a file is absent. If a job fails, save its logs, seff output and request ID. Confirm in myacct and myjobs that the exact task failed and is no longer active. If a complete pair exists, a seal has already passed, a request lacks a job ID, or the failure is numerical, stop for review. Never clear reservations in bulk.

For a confirmed transient failure with **neither output file** and no downstream seal, the following login-shell example preserves a single failed reservation and lock. Set the stage and index to the actual failed task. Check the displayed key and job before running the second block.

```bash
stage=signals
i=653
key=$(sed -n "${i}p" "sol/$stage.txt")
echo "$key"
cat "raw/requests/$key.request"
cat "$(cat "raw/requests/$key.request")/job"
myjobs
myacct
```

Only after confirming the failure, run the block below. It preserves the parent record for a multi-index array. If either file exists or the command stops, leave everything in place for diagnosis.

```bash
(
  set -e
  test -n "$key"
  test ! -e "raw/$stage.ok"
  test ! -e "raw/$key.npz"
  test ! -e "raw/$key.npz.json"
  keep="failed/$key-$(date +%s)"
  mkdir "$keep"
  mv "raw/requests/$key.request" "$keep/"
  if test -e "raw/$key.lock"; then mv "raw/$key.lock" "$keep/"; fi
  if test -d "raw/requests/$stage-$i"; then mv "raw/requests/$stage-$i" "$keep/"; fi
  bash operator/submit.sh "$stage" "$i"
)
```

If you cannot recover safely, keep Sol intact and bring the relevant logs, manifests and error text back to a PC agent. Do not change acceptance criteria.

## Sources and verification boundary

The original local study passed its gate. This guide uses [the downloaded RC guide map](guide-map.md) plus the official ASU pages for [SSH](https://docs.rc.asu.edu/terminal-clients/), [VPN, SCP and Globus](https://docs.rc.asu.edu/transferring-to-supercomputer/), [Mamba](https://docs.rc.asu.edu/mamba/), [Python package installation](https://docs.rc.asu.edu/python-package-installation/), [partitions](https://docs.rc.asu.edu/partitions-and-qos/), [account and array limits](https://docs.rc.asu.edu/fairshare/) and [array tasks](https://docs.rc.asu.edu/slurm-job-array-examples/). The run directory and environment names are study choices. The additional operator scripts use a private environment and the same verified Python code. Windows archive extraction, checksum verification, private-launcher file hashes and empty-return rejection have been checked locally. Site access, package availability, shell scripts, jobs and transfer remain untested on Sol.
