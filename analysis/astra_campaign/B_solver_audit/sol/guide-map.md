# Sol Guide Map & Site Audit (`B_solver_audit`)

## Status: `BLOCKED-SOL`

Per `00_campaign.md` ("Mandatory first step for any Sol work") and `B_solver_audit.md` ("Mandatory Sol procedure"), the user's Windows shell `Downloads` folder was resolved via `HKCU:\Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders` (`{374DE290-123F-4565-9164-39C4925E467B}` -> `C:\Users\jaden\Downloads`), and all **14 files matching `RC*`** (all placed on **2026-06-05**, export suffix `050626-*`) were read in full, including all tables, code listings, callout boxes, and workflow diagrams.

Because the `6-5-2026` guide set omits instructions for **file transfer and retrieval**, **mamba/Python environment creation**, and **authoritative scratch/storage paths**—and because this local Windows environment has no authorized SSH session to `sol.asu.edu` to run documented account/quota discovery (`myfairshare`, `myquota`)—Sol deployment is marked **`BLOCKED-SOL`** rather than guessing undocumented commands or paths. Independent local verification proceeds in full.

---

## 1. Complete Inventory of `RC*` Guides Read in Full

All 14 `RC*` files in `C:\Users\jaden\Downloads` (11 unique documents + 3 byte-for-byte duplicate `(1)` downloads):

| # | Filename (`C:\Users\jaden\Downloads\...`) | Bytes | Pages | Export Code | SHA-256 |
|---|---|---:|---:|---|---|
| 1 | `RC-Sol Partitions and QoS-050626-204546.pdf` | 498,381 | 6 | `050626-204546` | `B8C45312F1146ADC903D1C1FEF9C954D80680DF5FAF1AEF619E83FA655041771` |
| 2 | `RC-Sol Hardware - How to Request-050626-204532.pdf` | 778,728 | 6 | `050626-204532` | `C0CE192093AEB72EA0B85F16E1799F10C1F33DB2D81EA0B63B32B5ED9B5F061D` |
| 3 | `RC-Slurm - SBATCH Job Scripts-050626-204743.pdf` | 908,569 | 8 | `050626-204743` | `5FA91C523D83BC00E372A2B434827C7C04505716AA6E902007019B0FA5068025` |
| 4 | `RC-Slurm Job Array Examples-050626-204746.pdf` | 763,339 | 7 | `050626-204746` | `174E6F6DC6B84F33F47C7159427AAE66E613215262D9E13AA2C8D79929847540` |
| 5 | `RC-Helpful Slurm Commands-050626-204755.pdf` | 120,018 | 2 | `050626-204755` | `EA6164248CFA9DF85CC07E573EF2B611AEEE8D53FDAE49308D37AD6D037815CC` |
| 6 | `RC-Slurm - Interactive Shell-050626-204736.pdf` | 279,600 | 3 | `050626-204736` | `3D12E101192D19F8999DCA412DD25E9C7B5109C0C481C59C099A3A811977605E` |
| 7 | `RC-Using Slurm to Submit Jobs-050626-204734.pdf` | 70,732 | 1 | `050626-204734` | `5C4A5EE582AAD28C4403F55CA1D76A09FDCC0A54216D3E41AE4C54EA8FCD12EB` |
| 8 | `RC-Using Software Modules-050626-204718.pdf` | 307,719 | 3 | `050626-204718` | `1A7C796A7998D31E29CEE3E96D5D59B7D65C56B0D01FA1CB21CB99592DE12AF5` |
| 9 | `RC-Software Available on Sol-050626-204631.pdf` | 333,337 | 3 | `050626-204631` | `1552AD75EDDD7FDEEFF445C597BEB6A65B700A0F75575205BAC3E43A92D64976` |
| 10 | `RC-Software Available on Sol-050626-204631 (1).pdf` | 333,337 | 3 | `050626-204631` | `1552AD75EDDD7FDEEFF445C597BEB6A65B700A0F75575205BAC3E43A92D64976` (byte-identical to #9) |
| 11 | `RC-Compiling MPI Software on Sol-050626-204625.pdf` | 271,041 | 4 | `050626-204625` | `F316334AAB5EFAA0579F913FA278409348374F1CF10009D3059625A5B948B4DC` |
| 12 | `RC-Compiling MPI Software on Sol-050626-204625 (1).pdf` | 271,041 | 4 | `050626-204625` | `F316334AAB5EFAA0579F913FA278409348374F1CF10009D3059625A5B948B4DC` (byte-identical to #11) |
| 13 | `RC-Running MPI Software on Sol-050626-204624.pdf` | 112,187 | 2 | `050626-204624` | `BF4E1A7C20C5917FF403AC9CB7B2F89560CC3FD6A2C93BF32E2B599F21F699B0` |
| 14 | `RC-Running MPI Software on Sol-050626-204624 (1).pdf` | 112,187 | 2 | `050626-204624` | `BF4E1A7C20C5917FF403AC9CB7B2F89560CC3FD6A2C93BF32E2B599F21F699B0` (byte-identical to #13) |

---

## 2. Strictly Derived Sol Settings & Exact Citations

| Requirement | Documented Setting / Command | Exact Guide Source | Notes / Constraints |
|---|---|---|---|
| **Standard CPU hardware** | `Standard Compute`: 128 Cores (`2x AMD EPYC 7713 Zen3`, `x86_64`), 512 GiB RAM, no GPU | `RC-Sol Hardware - How to Request-050626-204532.pdf` p. 1 (Hardware table), p. 6 (`x86_64`) | `B_solver_audit` is CPU-only (`no GPU assumed`). |
| **Partitions (<= 4 h tasks)** | `#SBATCH -p htc` | `RC-Sol Partitions and QoS-050626-204546.pdf` p. 1–2 | Max walltime `0-04:00:00` (4 h). Scheduling advantage across RC-owned and privately-owned nodes; runs *without risk of pre-emption*; **must** use `-q public`. |
| **Partitions (> 4 h CPU tasks)** | `#SBATCH -p public` | `RC-Sol Partitions and QoS-050626-204546.pdf` p. 1 | Preferable partition for RC-owned CPU jobs, free from pre-emption. Submissions to `general/public` are automatically changed to `public/public`; guide asks scripts to use `public/public` directly. *(Note internal doc drift below.)* |
| **Auxiliary / build partition** | `lightwork` (`interactive -p lightwork --mem=10G` or `aux-interactive`) | `RC-Sol Partitions and QoS-050626-204546.pdf` p. 2–3 | Max 1 day (`1-00:00:00`), max 8 CPUs/node. Intended for creating mamba environments, compiling software, or basic tests. Sustained >99% CPU compute jobs are prohibited and subject to cancellation. |
| **QoS (production & canary)** | `#SBATCH -q public` (production/htc); `#SBATCH -q debug -t 0-00:15:00` (canary/troubleshooting <= 15 min on `htc` or `general`) | `RC-Sol Partitions and QoS-050626-204546.pdf` p. 3–4 | `debug` QoS works with `general` and `htc` up to 15 minutes (`0-00:15:00`) for pipeline/syntax pre-compute verification. |
| **Account selection & discovery** | Discovery: `myfairshare`; flag: `#SBATCH -A <account>` | `RC-Sol Partitions and QoS-050626-204546.pdf` p. 5–6; `RC-Helpful Slurm Commands-050626-204755.pdf` p. 1 | Required when user holds both course (`class_*`) and research (`grp_*`) accounts. Account value is user-specific and must be queried on Sol with `myfairshare`. |
| **CPU & node directives** | `#SBATCH -N 1` and `#SBATCH -c <cores>` | `RC-Sol Hardware - How to Request-050626-204532.pdf` p. 2–3; `RC-Slurm - SBATCH Job Scripts-050626-204743.pdf` p. 3–4 | Non-MPI jobs should include `-N 1` and allocate cores with `-c`. |
| **Memory directives** | `#SBATCH --mem=<N>G` (default if omitted: `2GiB` per CPU core) | `RC-Sol Hardware - How to Request-050626-204532.pdf` p. 3 | Cores and memory are decoupled up to 512 GiB on standard nodes. |
| **Walltime format** | `#SBATCH -t d-hh:mm:ss` (e.g. `#SBATCH -t 0-04:00:00` or `#SBATCH -t 0-00:15:00`) | `RC-Sol Partitions and QoS-050626-204546.pdf` p. 2, 4; `RC-Slurm - SBATCH Job Scripts-050626-204743.pdf` p. 3 | Never use `sleep` inside `sbatch` scripts (against RC policy; job will be purged, `RC-Slurm - SBATCH Job Scripts` p. 3). |
| **Environment hygiene & formatting** | First line `#!/bin/bash`, UNIX `\n` line endings (`dos2unix` if edited on Windows), `#SBATCH --export=NONE`, `module purge` | `RC-Slurm - SBATCH Job Scripts-050626-204743.pdf` p. 3, 7; `RC-Using Software Modules-050626-204718.pdf` p. 1–2 | No modules are loaded by default in new sessions; `--export=NONE` + `module purge` ensures clean environment isolation. |
| **Job arrays & logs** | `#SBATCH --array=1-N` (or `sbatch -a 1-N`), `#SBATCH -o slurm.%A_%a.out`, `#SBATCH -e slurm.%A_%a.err` | `RC-Slurm - SBATCH Job Scripts-050626-204743.pdf` p. 4–5; `RC-Slurm Job Array Examples-050626-204746.pdf` p. 2–4, 7 | Benchmark 1 task first via `sbatch -a 1 ...`, check completed task efficiency with `seff <jobID>_1`, then submit full array; rerun failed indices individually via `sbatch -a X ...` (p. 3–4). Note `getline` in RC examples is non-standard and replaceable by `sed` (p. 3). |
| **Modules & Python activation** | `module load mamba/latest` followed by `source activate <envName>` | `RC-Slurm - SBATCH Job Scripts-050626-204743.pdf` p. 3, 5, 6; `RC-Slurm Job Array Examples-050626-204746.pdf` p. 2, 7 | Documented for *activating* an existing environment only. |
| **Login endpoint** | `sol.asu.edu` via SSH (`<asurite>@sol.asu.edu`) | `RC-Slurm - Interactive Shell-050626-204736.pdf` p. 2 (`ssh -X asurite@sol.asu.edu`, where `-X` is specifically for X11 forwarding) | Compute must not run on `login*` nodes (`RC-Slurm - Interactive Shell` p. 1; `RC-Compiling MPI Software on Sol` p. 3). |
| **Monitoring & cancellation** | `myjobs`, `sq -u <user>`, `thisjob <jobID>`, `myacct`, `seff <jobID>` (completed jobs only), `scancel <jobID>`, `scontrol update job <jobID> ...` | `RC-Helpful Slurm Commands-050626-204755.pdf` p. 1; `RC-Slurm - SBATCH Job Scripts-050626-204743.pdf` p. 2–3; `RC-Slurm Job Array Examples-050626-204746.pdf` p. 4 | `seff` does not produce reliable results on running jobs; run only after completion (`RC-Slurm Job Array Examples` p. 4). |

---

## 3. Documented Cross-Guide Conflicts Noted

1. **`public` vs `general` vs `serial` in older example scripts**:
   - `RC-Sol Partitions and QoS-050626-204546.pdf` (p. 1) explicitly states that Research Computing CPU nodes were moved from `general` to `public`, that `general/public` is automatically rewritten to `public/public`, and instructs: *"Where possible, make this change in your own scripts for clarity of use."*
   - Older sample scripts in `RC-Slurm - SBATCH Job Scripts-050626-204743.pdf` (p. 3–5) and `RC-Slurm Job Array Examples-050626-204746.pdf` (p. 7) still show `#SBATCH -p general` with `#SBATCH -q public`, and Case 1 in `RC-Slurm Job Array Examples` (p. 2) shows `#SBATCH -p serial` and `#SBATCH -q normal` (legacy non-Sol names that are not valid Sol partitions/QoS per `RC-Sol Partitions and QoS`).
   - Note: For shard runtimes well under 4 hours (see `profile` measurements), `#SBATCH -p htc` + `#SBATCH -q public` + `#SBATCH -t 0-04:00:00` (or shorter) avoids this drift altogether and is explicitly recommended on `RC-Sol Partitions and QoS` p. 1–2.

---

## 4. Blocking Gaps (`BLOCKED-SOL`)

Per `B_solver_audit.md` (*"Never guess or import defaults for Slurm partitions, QOS, accounts, flags, CPU/GPU requests, memory directives, time limits, modules, environment activation, login endpoints, scratch or storage paths, transfer, monitoring, cancellation or retrieval... If access, readability, conflicts or missing instructions prevent an exact answer, mark BLOCKED-SOL with the precise gap. Continue independent local verification. Do not fabricate a script, bypass access controls or substitute a heavy local sweep."*), Sol execution and final batch script emission are **blocked** by four concrete gaps:

1. **Missing Data Transfer & Retrieval Guide (`transfer`, `retrieval`)**:
   - None of the 14 `RC*` PDFs documents how to upload files to Sol or retrieve results from Sol (`scp`, `rsync`, `sftp`, `Globus`, or Web Portal), nor whether ASU Sol enforces a dedicated Data Transfer Node (DTN) hostname separate from `sol.asu.edu` login nodes.
2. **Missing Mamba / Python Environment Creation Guide (`environment activation / creation`)**:
   - While `RC-Sol Partitions and QoS` (p. 2) notes that creating mamba environments is an appropriate `lightwork` task (`aux-interactive`) and `RC-Slurm - SBATCH Job Scripts` (p. 3, 5, 6) shows `module load mamba/latest` + `source activate <envName>`, **none of the `RC*` guides documents the site-approved command to create a new mamba environment on Sol** (e.g., `mamba create -n ...` vs `-p ...` on scratch/home, channel flags, or pip/lockfile rules).
3. **Missing Storage / Scratch Filesystem Guide (`scratch or storage paths`)**:
   - None of the 14 `RC*` PDFs defines Sol's storage tiers, user scratch path template, environment variables, or retention/purge policies. Only incidental example paths (`cd ~/myResearchDir/test01` in `RC-Slurm - SBATCH Job Scripts` p. 3; `/scratch/spock/dataset/...` and `/scratch/name/...` in `RC-Slurm Job Array Examples` p. 2; and `myquota` "View your SCRATCH Quota" in `RC-Helpful Slurm Commands` p. 1) appear.
4. **No Live Remote Shell / User Account Discovery (`accounts`, `login`)**:
   - This workspace has no authorized remote SSH session to `sol.asu.edu`, so `<asurite>` and the user's eligible Slurm account(s) from `myfairshare` / scratch quota from `myquota` cannot be queried automatically.

### Required to Unblock Sol Execution
Provide the missing `RC*` Confluence PDF guides for:
- **Data Transfer** (upload/retrieval commands and transfer hostname/DTN policy),
- **Mamba / Python Environments on Sol** (exact creation & storage location rules), and
- **Sol Storage / Scratch Filesystems** (exact working/scratch path rules),
along with either authorized shell access or the output of `myfairshare` and `myquota` on Sol.
