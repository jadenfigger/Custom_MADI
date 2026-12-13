# Study C • Windows return audit, review 01

12 December 2026. All computation here used local files. The original [status](../../status.md) and [state](../../state.json) predate transfer. Neither was updated. The signed project, returned raw files, failed attempts and generated report remain in place. All links assume the study tree stays together.

## Chain of custody

| Evidence | SHA-256 |
|---|---|
| [Return ZIP](../../incoming/C-return.zip) and [sidecar](../../incoming/C-return.sha256) | 579285eea63cdeefc0a59cef846428eb7e4923c3589e7dbc265637402e8d14bb |
| [Trusted upload list](../../sol/upload.json) and [returned copy](../../work/r01/sol/upload.json) | e0db9aa94765fcaaa9572b6f483e5f744176bc9b0154bca5a3a05992529fd051 |
| [Operator release](../../sol/C-Sol.zip) | 344d8e057452db70dc2a8c6c065c5dcdcb818541e12b631f0e7175348e741f81 |
| [Gate receipt](../../work/r01/logs/gate01/receipt.json) and [GO](../../work/r01/logs/gate01/GO) | ee912bf432dcd7542f6754fde9bdc2e12c81e56f2d35b2d70ec50c29549a61ca |

The [extractor](../../work/unpack.py) checked the first sidecar token, Windows paths, collisions, symlinks, available space and full CRC before extracting to a fresh work/r01 using the extended path prefix. [Log](../../work/unpack.log). The ZIP held 38,259 files, 1,130,738,532 bytes uncompressed with 38,574,702,592 bytes available. Verified all 112 signed entries and five operator files before returned code execution. The deliberately damaged NPZ belongs to the gate corruption test. Only raw/ counts toward the 7,620 production keys.

All [83 checks](../../work/r01/logs/gate01/verification.csv) passed their recorded limits. See [measurements](../../work/r01/logs/gate01/evidence.json), [manifest](../../work/r01/logs/gate01/manifest.json) and [test definitions](../../work/r01/tests/checks.py). The initial uniform mesh missed spatial convergence in [sealed](../../logs/probe0.txt) and [permeable](../../logs/probe1.txt) pilots. Grading near the slit tips resolved it. Earlier cache hard-link trouble and the correction removing test width 2 from the dense grid preceded production. See [implementation history](../../config/numerics.md). No replay tolerance was changed.

## Job reconciliation

[All request IDs and stderr counts](jobs.csv) • [Reconciliation](../../work/reconcile.log) • [Requests](../../work/r01/raw/requests/) • [Preserved failures](../../work/r01/failed/)

Archive timestamps have two-second resolution and carry no timezone. Extraction timestamps are irrelevant. All stage outputs follow their requests and precede or coincide with their seal. All active reservations map to the expected one-based index and matching log pair. The 7,628 stderr files comprise 7,623 standard module messages, one socket cleanup diagnostic and four tracebacks. The only nonempty stdout is the [canary preflight](../../work/r01/slurm.3824088.out).

| Event | ZIP time | Evidence |
|---|---|---|
| Canary 3824088 | 10:37:22 | [Receipt](../../work/r01/raw/canary.json) matches [seal](../../work/r01/raw/canary.ok). Both echo discrepancies 6.94 × 10⁻¹⁷, limit 10⁻¹⁰. |
| Signal outputs | 10:53:36–12:23:12 | 4,040 keys, including pilot 653, then [seal](../../work/r01/raw/signals.ok) at 12:25:10, job 3829768 |
| Calibration outputs | 12:26:16–12:47:34 | 1,280 keys. [Thresholds](../../work/r01/raw/thresholds.json) and [seal](../../work/r01/raw/calibration.ok) at 12:59:30, job 3833825 |
| Inference request 3833988 | 13:01:04 | [Submission receipt](../../work/r01/raw/requests/inference-1-2300/job) after calibration |
| Inference outputs | 13:01:36–14:22:40 | 2,300 keys, [seal](../../work/r01/raw/inference.ok) at 14:43:46, job 3839618 |

- Signal 2273, train-037-12, encountered an [existing lock](../../work/r01/slurm.3824808_2273.err). The early [signal seal](../../work/r01/slurm.3829671_4294967294.err) failed on the missing sidecar. The old request and lock remain in failed/. [Retry 3829757](../../work/r01/slurm.3829757_2273.err) produced the single accepted [pair receipt](../../work/r01/raw/train-037-12.npz.json). The origin of the lock is unconfirmed.
- [3829727](../../work/r01/slurm.3829727_4294967294.err) and [3833638](../../work/r01/slurm.3833638_4294967294.err) were premature inference **seal** jobs. Both stopped at the calibration guard. Neither ran inference.
- Signal 1105, test-011-24, had a [Slurm socket unlink message](../../work/r01/slurm.3824808_1105.err). My first supplementary [log comparison](../../work/check.log) stopped on the extra line. After inspection I classified that specific message separately in [reconciliation](../../work/reconcile.py). The [pair](../../work/r01/raw/test-011-24.npz.json) passed the same hash, finite, shape and seal checks as every other signal. No scientific criterion changed.
- No duplicate keys, missing sidecars, active locks or unsealed stages remain. The [key map](../../work/r01/sol/jobs.json) and [worker](../../work/r01/operator/worker.sh) identify the work. The signed [estimator](../../work/r01/decoder.py) receives only library, observations and SD. Case indices drive regeneration outside the fit. This is code-level blinding without a separate access-control barrier.

## Environment and cost

[Windows host](../../environment/host.json) used Python 3.11.9, MSC 1938, AMD64 Family 23 Model 96, 16 logical cores reported. [Requirements](../../environment/requirements.txt) match [Sol freeze](../../work/r01/accounting/python-freeze.txt). [Setup](../../work/r01/accounting/setup-modules.txt) used mamba/latest. The canary reports Linux x86_64 on scc003, conda-forge Python 3.11.9 built with GCC 12.3.0, NumPy 2.1.0, SciPy 1.14.1 and memory reading 106,799,104 bytes. The Linux benchmark falls back to current RSS. No fleet CPU model or fleet peak RSS is established. One CPU requested per worker, numerical thread caps set to one. [First signal](../../work/r01/accounting/first-signal-seff.txt) completed in 627 wall seconds, 619 CPU seconds, 1.71 GB of 8 GB.

[Stage times](stages.csv) and [detailed times](cost_detail.csv) sum 3,752,257.35 elapsed shard seconds or 1,042.29 shard-hours. Signals contributed 204.91 h, calibration 92.05 h and inference 745.33 h. The timer includes per-shard setup and waiting inside execution and ends before the output write. It excludes failed runs, queue, preflight, sealing and packaging. The earlier [600 core-hour estimate](../../status.md) was provisional. [Final accounting](../../work/r01/accounting/jobs-final.txt) is empty. Total CPU use, allocation charges and scheduler efficiency cannot be recovered from this return. Raw NPZs occupy 1,122,809,127 bytes.

## Commands and independent replay

The following signed commands each exited 0 in sequence. Original study root first, then extracted root. The driver used the unused name return01 and its checked subprocesses completed check, analyze and report. [Preflight](../../work/preflight.log) • [Return](../../work/return.log) • [Driver](../../work/driver.log) • [Generated report](../../work/r01/reports/return01/final.md).

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:MPLCONFIGDIR="$pwd\work\mpl"
$env:OPENBLAS_NUM_THREADS='1'
python sol/control.py verify
if ($LASTEXITCODE) { throw 'Local verification' }
Set-Location work/r01
python operator/ops.py preflight
if ($LASTEXITCODE) { throw 'Preflight' }
python sol/control.py return
if ($LASTEXITCODE) { throw 'Return' }
python return_driver.py logs/gate01 return01
if ($LASTEXITCODE) { throw 'Driver' }
```

For a fresh driver replay choose an unused report ID. Keep this review intact. The following additional Python scripts run from work/r01 with the above environment in a **separate study copy** if regenerating review01. They write derived files under work and reports/review01. They never launch production. The scan reads archive bytes independently of the extracted files. All stages completed with exit 0.

| Script in execution order | Evidence |
|---|---|
| [../scan.py](../../work/scan.py) | [NPZs, attempts, regenerated data](../../work/scan.log) |
| [../stats.py](../../work/stats.py) | [Calibration and paired bootstrap](../../work/stats.log) |
| [../diag.py](../../work/diag.py) | [Diagnostics](../../work/diag.log). The preliminary scan output cost.csv pools both shift groups. Use cost_detail.csv for separate stages. |
| [../plots.py](../../work/plots.py) and [../exhibits.py](../../work/exhibits.py) | [Profile check](../../work/plots.log) and supplementary figures |
| [../compare.py](../../work/compare.py) | [Cross-check against signed results](../../work/compare.log) |
| [../extra.py](../../work/extra.py) | [Sensitivity and cost checks](../../work/extra.log) |

[Back to review](final.md)

