# ASU Research Computing (Sol) guide index

Read in full by the lead on 2026-12-06. Every page of every unique file was read as extracted text (PyMuPDF).
Pages containing images were also rendered and inspected. Nothing below is assumed beyond these pages, the
two local runbooks, and the discovery commands at the end.

## Inventory and reconciliation

Location: `C:\Users\jaden\Downloads`. Selection: file name begins with `RC`, created 2026-06-05 in Arizona time.
The machine's zone is *US Mountain Standard Time* (UTC−7, no daylight saving).

**Result: 14 PDFs, 11 distinct SHA-256 hashes.** This matches your inventory. No other `RC*` file exists in Downloads.

| Check | Finding |
|---|---|
| Creation time | All 14 were created between 13:45:47 and 13:48:20 MST on 5 June 2026. |
| Modification time | Equals creation time to within 1 s in every case. |
| Filename stamp `050626-HHMMSS` | `05 06 26` is 5 June 2026 (day-month-year). `HHMMSS` is UTC export time. For example, `204532` is 20:45:32 UTC, which is 13:45:32 MST. The file was created 15 s later, consistent with an export followed by a download. |
| Duplicates | Each `(1)` copy is byte-identical to its original (full SHA-256 below). They were created about 75 s after the originals with the same export stamp. Each pair was read once. |
| Content discrepancy | *Software Available on Sol* has a different hash from *Using Software Modules*, but its body text is the same modules page (TOC, `module avail`, Aspect example). It contains **no list of installed software**. Installed software must be discovered with `module avail` (see discovery commands). |
| Missing topic | No Mamba/Python-environment page is in this set. Environment steps rely on the local `docs/sol_package_guide.md`, which states it was condensed from the RC Mamba pages, and on the commands verified by the neuropil pilot run. |

| File (Downloads) | SHA-256 | Pages | Read |
|---|---|---:|---|
| RC-Sol Hardware - How to Request-050626-204532.pdf | `c0ce192093aeb72ea0b85f16e1799f10c1f33db2d81ea0b63b32b5ed9b5f061d` | 6 | 1–6; p3 rendered (image = alert icon) |
| RC-Sol Partitions and QoS-050626-204546.pdf | `b8c45312f1146adc903d1c1fef9c954d80680df5faf1aef619e83fa655041771` | 6 | 1–6 |
| RC-Software Available on Sol-050626-204631.pdf | `1552ad75eddd7fdeeff445c597beb6a65b700a0f75575205bac3e43a92d64976` | 3 | 1–3; p1–3 rendered |
| RC-Software Available on Sol-050626-204631 (1).pdf | same as above (identical) | 3 | via hash identity |
| RC-Compiling MPI Software on Sol-050626-204625.pdf | `f316334aab5efaa0579f913fa278409348374f1cf10009d3059625a5b948b4dc` | 4 | 1–4 |
| RC-Compiling MPI Software on Sol-050626-204625 (1).pdf | same as above (identical) | 4 | via hash identity |
| RC-Running MPI Software on Sol-050626-204624.pdf | `bf4e1a7c20c5917ff403ac9cb7b2f89560cc3fd6a2c93bf32e2b599f21f699b0` | 2 | 1–2 |
| RC-Running MPI Software on Sol-050626-204624 (1).pdf | same as above (identical) | 2 | via hash identity |
| RC-Using Software Modules-050626-204718.pdf | `1a7c796a7998d31e29cee3e96d5d59b7d65c56b0d01fa1cb21cb99592de12af5` | 3 | 1–3 |
| RC-Using Slurm to Submit Jobs-050626-204734.pdf | `5c4a5ee582aad28c4403f55ca1d76a09fdcc0a54216d3e41ae4c54ea8fcd12eb` | 1 | 1 (index page only) |
| RC-Slurm - Interactive Shell-050626-204736.pdf | `3d12e101192d19f8999dca412dd25e9c7b5109c0c481c59c099a3a811977605e` | 3 | 1–3 |
| RC-Slurm - SBATCH Job Scripts-050626-204743.pdf | `5fa91c523d83bc00e372a2b434827c7c04505716aa6e902007019b0fa5068025` | 8 | 1–8; p7 rendered (image = example histogram) |
| RC-Slurm Job Array Examples-050626-204746.pdf | `174e6f6dc6b84f33f47c7159427aae66e613215262d9e13aa2c8d79929847540` | 7 | 1–7; p1, p5, p6 rendered (images = workflow diagrams, no commands) |
| RC-Helpful Slurm Commands-050626-204755.pdf | `ea6164248cfa9df85cc07e573ef2b611aeee8d53fdae49308d37ad6d037815cc` | 2 | 1–2 |

Unique pages read: 45. Pages including duplicate copies: 54.

## Decisions and their sources

| Decision in this study | Source page |
|---|---|
| Run independent Slurm **array tasks**. Do **not** use MPI: walkers are independent and MPI adds no value. | Arrays p1–4; SBATCH p4 (arrays vs MPI tasks); Running MPI p1 (MPI launch is stack-specific) |
| `$SLURM_ARRAY_TASK_ID` selects the manifest task. Logs use `%A_%a`. | SBATCH p4–5; Arrays p2 |
| Benchmark one array element first (`sbatch -a 0 …`). Rerun only failed elements (`sbatch -a X …`). | Arrays p3–4 |
| Every script starts `#!/bin/bash`, has `#SBATCH --export=NONE`, then `module load mamba/latest` and `source activate <env>`. | SBATCH p3, p5, p8 |
| Scripts are shipped with LF endings and checked with `grep -c $'\r'`. `dos2unix` is the documented fix. | SBATCH p7 |
| **No `sleep`** inside batch jobs (stated as policy; jobs are purged). No polling loops in scripts. | SBATCH p3 |
| Default partition/QoS is `htc` / `public`, max 4 h. Tasks are sized well under that. | Partitions p1–2; Interactive p1 |
| Preflight uses the `debug` QoS (`-q debug -t 0-00:15:00`). It works with `general` and `htc`, up to 15 min. | Partitions p3–4; SBATCH p2 (overriding headers at submission) |
| GPU request **`-G a100:1`** (a full A100, 40 or 80 GB; user's choice 2026-12-06, since A30s are shared and only about 2 can be allocated at a time). `-G 1` would take the first available GPU of any type. Specific type with `-G a100:1`, and `-C a100_80` / `a100_40` for A100 memory size. GPU names in the table: `a100`, `a30`, `1g.20gb`, `2g.20gb`, `h100` (private), `mi200` (not CUDA). | Hardware p3–4 |
| Do not use MI200 (not CUDA-compatible; needs a license) or the Grace Hopper ARM node. | Hardware p4–6 |
| Request `--mem=24G` explicitly. The default is 2 GiB per core or 24 GiB per GPU. | Hardware p3 |
| `-N 1 -c 4` for one serial task with host-side reduction. | Hardware p2–3 |
| Use `lightwork` / `aux-interactive` only for environment creation or light tests (max 8 cores, 1 day). Never run compute on login nodes. | Partitions p2; Interactive p1 |
| `general` + `private` QoS is preemptable. Not used. `long` QoS is not needed. | Partitions p4–5 |
| Check accounts with `myfairshare`. Add `-A <account>` only if more than one is listed. | Partitions p5–6 |
| Monitoring: `myjobs`, `sq`, `thisjob <id>`, `seff <id>` (completed jobs only), `myacct`, `scancel`, `scontrol update job`. | Commands p1; SBATCH p2; Arrays p4 |
| Scratch quota with `myquota`. | Commands p1 |
| Slurm exit codes: 0 success, 125 out of memory, 127 command not found, 129–192 signal. | SBATCH p8 |
| `Invalid feature specification` means a bad partition, QoS or constraint. | SBATCH p8 |
| Modules: none are loaded at login; `module purge` gives a clean environment in batch scripts. | Modules p1–2 |

## Reconciliation with the local runbooks

1. **`docs/sol_package_guide.md` uses `-p public -q public -G a100:1` for GPU work.** Partitions p1 describes `public` as the Research Computing-owned **CPU** nodes. It does not say whether GPUs are in `public`. The neuropil pilot instead used the default `htc` with `-G 1` and was allocated an A30 (`analysis/neuropil_waveform_pilot/sol/SOL_RUNBOOK.md` §3). This study uses `htc`/`public` with ≤ 2 h tasks, and makes you confirm GPU availability with `sinfo` before submitting.
2. **The RC array example uses `-p serial -q normal`** (Arrays p2). Neither name appears on the Partitions page. They are treated as legacy and not used.
3. **The RC SBATCH examples use `-p general -q public`.** Partitions p1 says `general/public` is remapped to `public/public`. Not used here.
4. **`-G 1` may return an A30 or a MIG slice (`1g.20gb`, `2g.20gb`).** The Hardware table lists slices as allocatable GPUs. This study therefore requests `-G a100:1`. The runbook makes you confirm in step 2 that the partition offers `a100`, and the logs print the GPU name. If the pilot shows a slice and low throughput, resubmit with `-G a100:1` or `-G a30:1`. The `-G a30:1` form follows the documented `-G a100:1` pattern and the table name `a30`; confirm it with `sinfo` first.
5. **The MPI page is internally inconsistent** (an "mpich 4.1.2" heading with `module load mpich/4.2.2`). It is irrelevant because no MPI is used.
6. **Environment.** The existing `madiEnv` (`python=3.11 numpy=1.26 scipy matplotlib nibabel numba cudatoolkit=11.8 tqdm`, built per the local guide) already ran the neuropil pilot's numba-CUDA kernels on Sol (`neuropil_pilot_sol_qc.json`: 16 shards, median 13.4 s per point). This study needs only numpy and numba (CUDA) on Sol, so `madiEnv` is reused and nothing is installed.

## Discovery commands (run on Sol; nothing here is assumed)

```bash
# login node (cheap, read-only queries)
myfairshare                                   # accounts; add -A only if several
myquota                                       # scratch quota
sinfo -p htc -o "%P %a %l %D %G" | head       # htc limits and GPU gres
scontrol show partition htc | head -20
sinfo -o "%P %G" | grep -i gpu | sort -u      # which partitions carry which GPU types
module avail mamba 2>&1 | tail -5
ls -d ~/.conda/envs/madiEnv                    # env present?
```

```bash
# compute node only (inside `interactive -p htc -q public -G a100:1 -c 2 -t 0-00:20:00`)
nvidia-smi --query-gpu=name,memory.total --format=csv
module load mamba/latest && source activate madiEnv
python -c "import numpy, numba; from numba import cuda; print(numpy.__version__, numba.__version__, cuda.is_available())"
```
