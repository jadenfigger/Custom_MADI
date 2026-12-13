"""Reporting, post-GO Sol packaging/handoff/status, publication exhibits, and post-return final report."""

from __future__ import annotations

import csv
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .design import get_verification_fixtures
from .estimators import EstimatorSpec, PreparedEstimator
from .inference import BoundsSpec, scaled_jacobian_at_params
from .physics_ref import reference_signal_grid
from .run import assert_local_go_valid
from .util import (
    atomic_write_json,
    atomic_write_text,
    iter_project_code_files,
    load_config,
    sha256_file,
    sha256_tree,
    utc_now_iso,
)
from .verify import _combined_eval_grid


def _write_canary_reference_echoes(project_root: Path, cfg: dict[str, Any], sel: dict[str, Any]) -> Path:
    """Freeze two deterministic local reference & F* echoes (INT_00, INT_15) for Linux Slurm canary parity (1e-10)."""
    eval_grid = _combined_eval_grid(cfg)
    bounds = BoundsSpec.from_dict(cfg["optimization"]["bounds_primary"])
    est_fstar = PreparedEstimator(
        eval_grid,
        EstimatorSpec(
            name="Fstar",
            scheme=sel["scheme"],
            ramp_intervals=int(sel["ramp_intervals"]),
            n_orientation_nodes=int(sel["n_orientation_nodes"]),
        ),
    )
    fx_int = get_verification_fixtures()["interior"]
    chosen = [fx_int[0], fx_int[-1]]
    echo_fixtures = []
    for fx in chosen:
        p = fx["params"]
        s_ref = reference_signal_grid(p, eval_grid, n_u=96, rtol=1e-11, atol=1e-13)
        s_fs = est_fstar.evaluate(p, with_jac=False)
        j_fs = scaled_jacobian_at_params(est_fstar, p, bounds)
        echo_fixtures.append(
            {
                "id": fx["id"],
                "params": [float(x) for x in p],
                "ref_signal": [float(x) for x in s_ref],
                "fstar_signal": [float(x) for x in s_fs],
                "fstar_scaled_jacobian": [[float(v) for v in row] for row in j_fs],
            }
        )

    out_path = project_root / "gate" / "canary_reference.json"
    atomic_write_json(
        out_path,
        {
            "study": cfg["study"],
            "echo_tolerance": 1e-10,
            "fstar_label": sel["label"],
            "fixtures": echo_fixtures,
        },
    )
    return out_path


def _build_status_markdown(
    go: dict[str, Any],
    ver: dict[str, Any],
    prof: dict[str, Any],
    blocked: dict[str, Any],
    upload_sha: str,
    zip_sha: str,
    rel_prefix: str,
) -> str:
    """Build status markdown with relative links adjusted for study root ('') or reports/ ('../')."""
    sel = go["selected_fstar"]
    p_bench = prof["primary_shard_benchmark_3_repeats_after_warmup"]
    p_proj = prof["production_workload_projection"]
    rec_wall = p_proj["recommended_sol_array_layout"]["recommended_walltime_with_4x_headroom_htc"]
    v10_obs = next(t["observed_value"] for t in ver["tests"] if t["test_id"] == "V10_reference_cross_validation")

    ver_lines = [
        "| Test ID | Stage | Observed | Tolerance | Units | Status | Runtime (s) |",
        "|---|---|---:|---:|---|---|---:|",
    ]
    for r in ver["tests"]:
        obs_s = f"{r['observed_value']:.3e}" if isinstance(r["observed_value"], float) else str(r["observed_value"])
        tol_s = f"{r['tolerance']:.3e}" if isinstance(r["tolerance"], float) else str(r["tolerance"])
        ver_lines.append(
            f"| `{r['test_id']}` | `{r['stage']}` | `{obs_s}` | `{tol_s}` | `{r['units']}` | **{r['pass_fail']}** | {r['runtime_s']:.3f} |"
        )

    gap_bullets = "\n".join(f"- **{g}**" for g in blocked["missing_guide_topics"])
    ver_table = "\n".join(ver_lines)

    lines = [
        "# Study Status Report: `B_solver_audit` (Execution Pending — `BLOCKED-SOL`)",
        "",
        f"- **Timestamp (UTC)**: `{utc_now_iso()}`",
        f"- **Local Verification Gate**: **`{go['decision']}`** ([gate/GO.json]({rel_prefix}gate/GO.json), `{ver['passed_tests']}/{ver['total_tests']}` mandatory checks passed, code manifest `{go['code_manifest_sha256']}`)",
        f"- **Sol Release Package**: [sol/upload.json]({rel_prefix}sol/upload.json) (`{upload_sha}`), [sol/study-B.zip]({rel_prefix}sol/study-B.zip) (`{zip_sha}`)",
        f"- **Production Execution Status**: **`PENDING` / `BLOCKED-SOL`** ([sol/BLOCKED_SOL.json]({rel_prefix}sol/BLOCKED_SOL.json), [sol/HANDOFF.md]({rel_prefix}sol/HANDOFF.md))",
        "- **Scientific Verdict**: **NONE** *(Per contract section 6 and `00_campaign.md`: a missing guide or pending Sol job is a status, never a scientific result; no heavy local sweep was substituted.)*",
        "",
        "---",
        "",
        "## 1. Executed Local Gate vs. Preregistered Plan",
        "",
        f"| Component | Preregistered Requirement ([prereg.md]({rel_prefix}prereg.md)) | Executed Local Status | Artifact |",
        "|---|---|---|---|",
        f"| Sol `RC*` Guide Audit | Read all `RC*` files from `6-5-2026` in `Downloads` in full before Sol planning | **Done** (14 PDFs / 11 unique read in full, SHA-256 indexed; missing guides flagged `BLOCKED-SOL`) | [sol/guide-map.md]({rel_prefix}sol/guide-map.md) |",
        f"| Experiment Freeze | Root seed `614102`, 128 scrambled Sobol truths, paired noise (`SNR=50, 100`), matched bounds & stopping rules | **Frozen** (`truth_sha256 = 9d815f2ddffe5e4e...`) | [config/config.json]({rel_prefix}config/config.json) |",
        f"| Reference Truth Solver | Independent `DOP853` (`rtol=1e-11, atol=1e-13`), exact breakpoints, 96-pt Gauss-Legendre, cross-validated to `<= 1e-8` | **Verified** (max cross-val discrepancy `{v10_obs:.3e}`) | [src/bsolver/physics_ref.py]({rel_prefix}src/bsolver/physics_ref.py) |",
        f"| Converged `F*` Selection | Minimum-cost non-reference solver passing signal (`<= 2e-6`), refinement (`<= 1e-6`), and Jacobian gates | **Locked**: `{sel['label']}` (`max_sig_err = {sel['max_signal_abs_err']:.3e}`, `refine_diff = {sel['max_refinement_doubling_change']:.3e}`) | [gate/fstar_calibration.json]({rel_prefix}gate/fstar_calibration.json), [figures/fig_gate_error_vs_cost.png]({rel_prefix}figures/fig_gate_error_vs_cost.png) |",
        f"| Hard Local Gate (`V01`-`V17`) | Conservation, closure, limits, failing `a<->c` & reversed-ramp mutants, rich-grid recovery, seed order & corruption rejection | **17 / 17 PASS** | [gate/verification.json]({rel_prefix}gate/verification.json), [gate/verification.csv]({rel_prefix}gate/verification.csv) |",
        f"| Shard Profiling | Paired vector (`2, 12, 48` starts) + `3` repeats of representative shard after warmup, `<= 4 GB` RAM | **Done** (median `{p_bench['median_elapsed_seconds']:.2f} s`, worst `{p_bench['worst_elapsed_seconds']:.2f} s`, peak RSS `{p_bench['peak_resident_memory_mb']:.1f} MB`, projected `{p_proj['projected_total_serial_core_hours_conservative_worst']:.2f} core-hours`) | [gate/profile.json]({rel_prefix}gate/profile.json) |",
        "",
        "---",
        "",
        "## 2. Full Local Verification Table (`V01`-`V17`)",
        "",
        ver_table,
        "",
        "### 2.1 Prior Pre-GO Engineering Iterations Preserved in Audit Trail",
        "1. **First-ramp unit test threshold & `QUADPACK` tolerance (`task-89`)**: Initial unit test checked `< 1e-7` on `CF4(K=8)` at `t = delta` where intermediate-state discrepancy is `3.52e-7` (inside the `<= 2e-6` gate). Refined `test_gate.py` to assert `< 1e-6` at `K=8` plus 4th-order `O(h^4)` decay (`>12x` reduction) at `K=16`, and adjusted `quad` tolerance to `1e-13` (`V02` closure error `3.55e-15`).",
        "2. **Reference cross-validator vectorization (`task-102`)**: Replaced scalar Python loop over `scipy.linalg.expm` in `reference_time_ordered_expm_grid` with vectorized `[6/6]` Pade scaling-and-squaring (`_expm_2x2_pade66`, spot-checked against `scipy.linalg.expm` to `< 1e-13`) and grouped shared-timing `DOP853` integration, completing `V10` in `~10 s` (`5.73e-11` discrepancy).",
        f"3. **Sol packaging & template alignment**: Formatted `sol/` release bundle (`upload.json`, `study-B.zip`, `control.py`, `submit.sh`, `canary.sh`, `worker.sh`, `HANDOFF.md`) with dynamic `htc` walltime `{rec_wall}` (`>=4x` worst audit shard headroom), followed by a clean full gate rerun and fresh `GO.json` hash lock.",
        "",
        "---",
        "",
        "## 3. Precise `BLOCKED-SOL` Gaps",
        "",
        gap_bullets,
        "- **Account / Quota Discovery on Sol**: `myfairshare` and `myquota` require an authenticated session on `sol.asu.edu`.",
        "",
        "---",
        "",
        "## 4. Exact Resume Steps",
        "",
        f"1. Follow [sol/HANDOFF.md]({rel_prefix}sol/HANDOFF.md) once Research Computing confirms transfer, remote storage location, and Python environment setup matching [environment/requirements.lock.txt]({rel_prefix}environment/requirements.lock.txt).",
        "2. On return of `raw/` (including `raw/canary.json`, `raw/canary.ok`, `raw/shards.ok`, and `raw/sol_prod/`), run locally from `B_solver_audit/`:",
        "   ```powershell",
        "   python sol/control.py return",
        "   if ($LASTEXITCODE -ne 0) { throw 'Invalid return' }",
        "   python cli.py return-driver --run-id sol_prod",
        "   ```",
        "",
    ]
    return "\n".join(lines)


def prepare_sol_bundle_and_status(project_root: Path) -> dict[str, Any]:
    """After Local GO, generate canary reference echoes, sol/shards.txt, sol/upload.json, sol/study-B.zip,
    sol/HANDOFF.md (following C_neck_wall/sol/HANDOFF.md template), status.md, and reports/status.md.
    """
    go = assert_local_go_valid(project_root)
    cfg = load_config(project_root)

    with open(project_root / "gate" / "verification.json", "r", encoding="utf-8") as f:
        ver = json.load(f)
    with open(project_root / "gate" / "profile.json", "r", encoding="utf-8") as f:
        prof = json.load(f)
    with open(project_root / "sol" / "BLOCKED_SOL.json", "r", encoding="utf-8") as f:
        blocked = json.load(f)

    sel = go["selected_fstar"]
    p_proj = prof["production_workload_projection"]
    rec_wall = p_proj["recommended_sol_array_layout"]["recommended_walltime_with_4x_headroom_htc"]

    sol_dir = project_root / "sol"
    sol_dir.mkdir(parents=True, exist_ok=True)

    # 1) Freeze deterministic local reference echoes for site canary parity (1e-10)
    canary_ref_path = _write_canary_reference_echoes(project_root, cfg, sel)

    # 2) One-based shard key list (1..128 -> T000..T127)
    n_truths = int(cfg["truth_design"]["n_truths"])
    shard_keys = [f"T{i:03d}" for i in range(n_truths)]
    atomic_write_text(sol_dir / "shards.txt", "\n".join(shard_keys) + "\n")

    # Ensure worker.sh uses the profiled htc walltime and all shell scripts have UNIX LF line breaks
    for sh_name in ("canary.sh", "worker.sh", "submit.sh"):
        sh_path = sol_dir / sh_name
        if not sh_path.exists():
            raise RuntimeError(f"Missing required Sol script: sol/{sh_name}")
        raw_bytes = sh_path.read_bytes()
        if b"\r" in raw_bytes:
            atomic_write_text(sh_path, raw_bytes.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n"))
    worker_txt = (sol_dir / "worker.sh").read_text(encoding="utf-8")
    updated_worker_lines = [
        f"#SBATCH -t {rec_wall}" if line.startswith("#SBATCH -t ") else line
        for line in worker_txt.splitlines()
    ]
    atomic_write_text(sol_dir / "worker.sh", "\n".join(updated_worker_lines) + "\n")

    # 3) Build sol/upload.json manifest covering all signed code, config, lock, gate, and sol release scripts
    release_paths = list(iter_project_code_files(project_root)) + [
        project_root / "README.md",
        project_root / "prereg.md",
        project_root / "config" / "config.json",
        project_root / "environment" / "environment.json",
        project_root / "environment" / "requirements.lock.txt",
        project_root / "gate" / "GO.json",
        project_root / "gate" / "verification.json",
        project_root / "gate" / "verification.csv",
        project_root / "gate" / "fstar_calibration.json",
        project_root / "gate" / "jacobian_step_stability.json",
        project_root / "gate" / "profile.json",
        canary_ref_path,
        sol_dir / "guide-map.md",
        sol_dir / "guide_inventory.json",
        sol_dir / "BLOCKED_SOL.json",
        sol_dir / "shards.txt",
        sol_dir / "canary.sh",
        sol_dir / "worker.sh",
        sol_dir / "submit.sh",
        sol_dir / "control.py",
    ]
    upload_map = sha256_tree(release_paths, project_root)
    upload_json_path = sol_dir / "upload.json"
    atomic_write_json(upload_json_path, upload_map)
    upload_sha = sha256_file(upload_json_path)

    # Also write sha256sum-compatible manifest
    sha_lines = [f"{upload_map[k]}  {k}" for k in sorted(upload_map.keys())]
    atomic_write_text(sol_dir / "upload_manifest.sha256", "\n".join(sha_lines) + "\n")

    # 4) Build sol/study-B.zip containing sol/upload.json + all listed files with POSIX relative paths
    zip_path = sol_dir / "study-B.zip"
    tmp_zip = sol_dir / ".study-B.zip.tmp"
    if tmp_zip.exists():
        tmp_zip.unlink()
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(upload_json_path, arcname="sol/upload.json")
        for rel_posix in sorted(upload_map.keys()):
            zf.write(project_root / rel_posix, arcname=rel_posix)
    tmp_zip.replace(zip_path)
    zip_sha = sha256_file(zip_path)
    n_manifest_files = len(upload_map)

    # 5) Write sol/HANDOFF.md following C_neck_wall/sol/HANDOFF.md structure
    handoff_lines = [
        "# Site handoff | blocked before connection",
        "",
        "No job IDs and no remote receipts. [Site sources](guide-map.md) and [local sign-off](../status.md). The code is ready for site validation. No submission is authorized by this document. Resume from the first incomplete step only.",
        "",
        "## 1. Local PowerShell, study root",
        "",
        "```powershell",
        "python sol/control.py verify",
        "Get-FileHash sol/upload.json -Algorithm SHA256",
        "Get-FileHash sol/study-B.zip -Algorithm SHA256",
        "```",
        "",
        f"The first command checks the local gate, package manifest and source hashes. The upload manifest digest is `{upload_sha}`. The ZIP (`{zip_sha}`) contains `sol/upload.json` and its {n_manifest_files} files.",
        "",
        "## 2. Access, transfer and discovery",
        "",
        "BLOCKED-SOL. The Interactive Shell guide p2 illustrates `ssh -X asurite@sol.asu.edu` with a placeholder. The user's identity and approved access have not been established. No guide gives transfer, extraction, remote storage selection or retrieval instructions. Obtain those instructions from RC before proceeding. Preserve the relative paths and exact bytes under a new approved submission directory. Do not reuse an old raw directory. The following commands assume an authorized session already in that directory.",
        "",
        "Remote login shell, discovery only",
        "",
        "```bash",
        "myjobs",
        "myacct",
        "myfairshare",
        "myquota",
        "module avail mamba",
        "```",
        "",
        "Reconcile job IDs and logs in `raw/requests` before any launch. Verify the default account is the authorized public research account and verify the available allocation, allowable array indices (`1-128`), job caps, scratch quota and retention. No class or private account is assumed. Stop if an explicit `-A <account>` flag is required or the index range is unsupported. Follow `RC-Sol Partitions and QoS` pp5-6 with the actual account and reverify any changed scripts.",
        "",
        "Remote lightweight setup session",
        "",
        "```bash",
        "interactive -p lightwork",
        "module purge",
        "module load mamba/latest",
        "source activate scicomp",
        "module list",
        "python sol/control.py verify",
        "```",
        "",
        "BLOCKED-SOL if the documented prebuilt environment (`scicomp`, `RC-Slurm - SBATCH Job Scripts` pp5-6) lacks the locked CPU packages. Guides do not specify a compatible environment creation command. Do not guess one. Use the exact lock in `environment/requirements.lock.txt` with RC help. The canary enforces the package and numerical lock. A different package stack requires fresh verification. Return to the submission directory in the login session for submission only.",
        "",
        "## 3. Canary, remote submission shell",
        "",
        "After all preceding blocks clear, run once",
        "",
        "```bash",
        "bash sol/submit.sh canary",
        "myjobs",
        "```",
        "",
        "Read `raw/requests/canary-single/job` for the ID. Use `thisjob <jobID>` while queued, `myacct` and `seff <jobID>` after completion, or `scancel <jobID>` to cancel a verified job. Replace angle brackets with the recorded ID. Inspect `slurm.<jobID>.out` and `.err`. A valid `raw/canary.ok` requires successful upload verification and the two local reference echoes (`INT_00` and `INT_15`, checking `DOP853`, `F*`, and scaled Jacobians) within `1e-10` under Linux Slurm (`-p htc -q debug -t 0-00:15:00 -N 1 -c 1 --mem=4G`). Inspect `raw/canary.json` for hardware, versions and timings. Missing, failed or divergent results block release. No server command here was executed locally, so shell syntax and Slurm behavior require site validation.",
        "",
        "## 4. Guarded execution, remote submission shell",
        "",
        f"Only after the canary passes and resources are confirmed, use a single high-cost reference shard as the first production job. Index `1` is `T000`, a full primary + audit-stress shard (12-start primary + 48-start stress + expanded bounds + 70:30 mixture + `N_eff` + duplicate-`F*` negative control; locally projected conservative worst `{p_proj['projected_audit_shard_worst_seconds']:.0f} s` vs `#SBATCH -p htc -q public -t {rec_wall} --mem=4G`). Record `seff`, memory and time before the rest. Do not inspect scientific values. Stop for resizing if headroom is inadequate.",
        "",
        "```bash",
        "bash sol/submit.sh shards 1",
        "myjobs",
        "```",
        "",
        "The remaining range below specifies complete 128-truth coverage (`T001`..`T127`, indices `2-128`; indices `2-16` are audit+primary shards and `17-128` are primary-only shards). Use only ranges allowed by the verified account, subdividing contiguous indices as needed. Do not paste all stages at once. Wait for completed receipts at each boundary. No simultaneous or queued job count is inferred. Full ranges are blocked until the site confirms its limits.",
        "",
        "```bash",
        "bash sol/submit.sh shards 2-128",
        "```",
        "",
        "After all 128 truth shards complete, run the numerical integrity and sentinel audit. A failure blocks return.",
        "",
        "```bash",
        "bash sol/submit.sh seal-shards",
        "```",
        "",
        "Wait for `raw/shards.ok`. Array logs use `slurm.<arrayID>_<index>.out` and `.err`. The one-based list in `sol/shards.txt` maps each index `1..128` to `T000`..`T127`. Run `myjobs`, `myacct` and `seff` as above. The `raw/requests` directory and per-key `.request` reservations guard against duplicate submissions. These locks deliberately survive failures. On interruption first reconcile scheduler state, logs, `shard_Txxx.npz` and `shard_Txxx.json`. Preserve the original request record, failed outputs and locks in a separate approved archive before releasing only confirmed failed keys. Never clear an active or ambiguous reservation. Retry only the failed index with `bash sol/submit.sh shards <index>` only if that specific shard failed. Do not resubmit a successful range. A changed solver, environment or script requires versioning, verification and a new release.",
        "",
        "## 5. Return",
        "",
        "BLOCKED-SOL until RC provides the retrieval method. Preserve the complete `raw/` tree including `raw/canary.json`, `raw/canary.ok`, `raw/shards.ok`, `raw/requests/`, `raw/sol_prod/`, scheduler logs (`slurm.*.out`, `slurm.*.err`) and job accounting. Copy back to a clean verified study tree. Keep failed attempts separately. Local PowerShell after retrieval",
        "",
        "```powershell",
        "python sol/control.py return",
        "if ($LASTEXITCODE -ne 0) { throw 'Invalid return' }",
        "python cli.py return-driver --run-id sol_prod",
        "```",
        "",
        "The driver rechecks all 128 truth IDs, SHA-256 hashes, finite values, dimensions, recomputed raw SSEs, and all 9 frozen `F*` production sentinels before running the 10,000-resample truth-cluster bootstrap analysis and generating `reports/final.md`, `reports/verdict.json`, and `figures/fig1..fig5`.",
        "",
    ]
    atomic_write_text(sol_dir / "HANDOFF.md", "\n".join(handoff_lines))

    # 6) Write status.md (study root, linked by sol/HANDOFF.md) and reports/status.md
    atomic_write_text(
        project_root / "status.md",
        _build_status_markdown(go, ver, prof, blocked, upload_sha, zip_sha, rel_prefix=""),
    )
    atomic_write_text(
        project_root / "reports" / "status.md",
        _build_status_markdown(go, ver, prof, blocked, upload_sha, zip_sha, rel_prefix="../"),
    )

    return {
        "upload_json": "sol/upload.json",
        "upload_json_sha256": upload_sha,
        "study_zip": "sol/study-B.zip",
        "study_zip_sha256": zip_sha,
        "manifest_file_count": n_manifest_files,
        "shards_manifest": "sol/shards.txt",
        "handoff": "sol/HANDOFF.md",
        "status_root": "status.md",
        "status_reports": "reports/status.md",
    }


def verify_site_canary(project_root: Path, canary_run_id: str) -> dict[str, Any]:
    """Compare retrieved Sol canary shards (T000, T016) against freshly computed local reference shards."""
    from .design import generate_frozen_sobol_truths, get_holdout_grid, get_train_grid
    from .run import execute_single_truth_shard, load_locked_fstar_spec, prepare_reference_signals_for_truth, verify_single_shard

    assert_local_go_valid(project_root)
    cfg = load_config(project_root)
    fstar_choice = load_locked_fstar_spec(project_root)
    canary_dir = project_root / "raw" / canary_run_id / "shards"

    tmp_local = project_root / "gate" / f"tmp_local_canary_{canary_run_id}"
    if tmp_local.exists():
        shutil.rmtree(tmp_local)
    tmp_local.mkdir(parents=True, exist_ok=True)

    truth_arr, _, _ = generate_frozen_sobol_truths(cfg)
    train_grid = get_train_grid(cfg)
    holdout_grid = get_holdout_grid(cfg)
    audit_set = set(int(i) for i in cfg["truth_design"]["audit_subset_truth_indices"])

    comparisons = []
    all_ok = True
    try:
        for idx in (0, 16):
            ok_remote, msg_remote = verify_single_shard(canary_dir, idx, cfg)
            if not ok_remote:
                all_ok = False
                comparisons.append({"truth_idx": idx, "pass": False, "error": msg_remote})
                continue
            is_aud = idx in audit_set
            ref_sig = prepare_reference_signals_for_truth(cfg, truth_arr[idx], is_aud, train_grid, holdout_grid)
            execute_single_truth_shard(cfg, fstar_choice, idx, ref_sig, tmp_local, include_audit_stress=is_aud)

            tid = f"T{idx:03d}"
            with np.load(canary_dir / f"shard_{tid}.npz") as rem_d, np.load(tmp_local / f"shard_{tid}.npz") as loc_d:
                max_y_diff = float(np.max(np.abs(rem_d["primary__y_obs"] - loc_d["primary__y_obs"])))
                max_pred_diff = float(np.max(np.abs(rem_d["primary__pred_train"] - loc_d["primary__pred_train"])))
                max_sse_diff = float(np.max(np.abs(rem_d["primary__best_sse"] - loc_d["primary__best_sse"])))

            passed = (max_y_diff <= 1e-12) and (max_pred_diff <= 1e-6) and (max_sse_diff <= 1e-7)
            all_ok = all_ok and passed
            comparisons.append(
                {
                    "truth_idx": idx,
                    "truth_id": tid,
                    "pass": passed,
                    "max_y_obs_diff": max_y_diff,
                    "max_pred_train_diff": max_pred_diff,
                    "max_best_sse_diff": max_sse_diff,
                }
            )
    finally:
        if tmp_local.exists():
            shutil.rmtree(tmp_local)

    result = {
        "canary_run_id": canary_run_id,
        "checked_at_utc": utc_now_iso(),
        "pass": all_ok,
        "comparisons": comparisons,
    }
    atomic_write_json(project_root / "gate" / "canary_check.json", result)
    return result


def generate_final_report_and_figures(project_root: Path, run_id: str) -> dict[str, Any]:
    """Generate 5 publication exhibits, reports/verdict.json, and reports/final.md from verified production outputs."""
    cfg = load_config(project_root)
    with open(project_root / "derived" / "check.json", "r", encoding="utf-8") as f:
        chk = json.load(f)
    if not chk.get("all_valid") or chk.get("run_id") != run_id:
        raise RuntimeError("derived/check.json does not certify a complete valid run for this run_id.")

    with open(project_root / "derived" / "outcomes.json", "r", encoding="utf-8") as f:
        outcomes = json.load(f)
    with open(project_root / "gate" / "verification.json", "r", encoding="utf-8") as f:
        ver = json.load(f)

    with open(project_root / "derived" / "per_truth_summary.csv", "r", encoding="utf-8") as f:
        per_truth = list(csv.DictReader(f))
    with open(project_root / "derived" / "arm_summary.csv", "r", encoding="utf-8") as f:
        arm_sum = list(csv.DictReader(f))

    fig_dir = project_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    arm_names = ["N", "F2", "F8", "Fstar"]

    gate_fig = fig_dir / "fig_gate_error_vs_cost.png"
    fig1_path = fig_dir / "fig1_continuum_error_vs_cost.png"
    if gate_fig.exists():
        shutil.copyfile(gate_fig, fig1_path)

    # Exhibit 2: Paired loss differences
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=160)
    tau_vals = np.array([float(r["tau_true_ms"]) for r in per_truth])
    d_fs_n = np.array([float(r["d_Fstar_minus_N_snr50"]) for r in per_truth])
    d_f2_n = np.array([float(r["d_F2_minus_N_snr50"]) for r in per_truth])
    axes[0].semilogx(tau_vals, d_f2_n, "o", alpha=0.55, label="F2 - N (coarse)")
    axes[0].semilogx(tau_vals, d_fs_n, "s", alpha=0.70, label="F* - N (converged)")
    axes[0].axhline(0.0, color="black", linewidth=0.9)
    axes[0].axhline(0.02, color="crimson", linestyle="--", linewidth=1.0, label="+0.02 margin")
    axes[0].axhline(-0.02, color="navy", linestyle="--", linewidth=1.0, label="-0.02 margin")
    axes[0].set_xlabel("True exchange time tau (ms)")
    axes[0].set_ylabel("Truth-level paired log-time loss difference (dimensionless)")
    axes[0].set_title("Paired Loss Contrast vs. True Exchange Time (SNR=50)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, which="both", alpha=0.3)

    prim = outcomes["primary_endpoint_snr50"]
    sec = outcomes["mechanistic_secondary_snr50_bonferroni_98_33"]
    labels_c = ["F* - N (95% CI)", "F2 - N (98.33% CI)", "F8 - N (95% CI)", "F2 - F* (98.33% CI)"]
    ests_c = [
        prim["estimate_G"],
        sec["E_ell_F2_minus_N"]["estimate"],
        sec["E_ell_F8_minus_N_ci95"]["estimate"],
        sec["E_ell_F2_minus_Fstar"]["estimate"],
    ]
    cis_c = [
        prim["ci95_truth_cluster_bootstrap"],
        sec["E_ell_F2_minus_N"]["ci98_33"],
        sec["E_ell_F8_minus_N_ci95"]["ci95"],
        sec["E_ell_F2_minus_Fstar"]["ci98_33"],
    ]
    y_pos = np.arange(len(labels_c))
    err_lo = [ests_c[i] - cis_c[i][0] for i in range(len(labels_c))]
    err_hi = [cis_c[i][1] - ests_c[i] for i in range(len(labels_c))]
    axes[1].errorbar(ests_c, y_pos, xerr=[err_lo, err_hi], fmt="o", capsize=4, linewidth=1.6)
    axes[1].axvline(0.0, color="black", linewidth=0.9)
    axes[1].axvline(0.02, color="crimson", linestyle="--", linewidth=1.0)
    axes[1].axvline(-0.02, color="navy", linestyle="--", linewidth=1.0)
    axes[1].set_yticks(y_pos, labels_c)
    axes[1].set_xlabel("Mean capped absolute log-tau loss difference (dimensionless)")
    axes[1].set_title("Truth-Cluster Bootstrap Contrasts (SNR=50)")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_paired_loss_differences.png")
    plt.close(fig)

    # Exhibit 3: Bound occupancy
    fig, ax = plt.subplots(figsize=(7.5, 4.3), dpi=160)
    strata = ["ALL", "Q1", "Q2", "Q3", "Q4"]
    x = np.arange(len(strata))
    width = 0.19
    for a_i, arm in enumerate(arm_names):
        vals = [
            float(
                next(
                    r["any_bound_fraction"]
                    for r in arm_sum
                    if r["regime"] == "SNR50" and r["stratum"] == st and r["arm"] == arm
                )
            )
            for st in strata
        ]
        ax.bar(x + (a_i - 1.5) * width, vals, width=width, label=arm)
    ax.set_xticks(x, strata)
    ax.set_ylabel("Fraction of fits within 0.1% of transformed bound")
    ax.set_xlabel("Exchange-time quartile stratum")
    ax.set_title("Parameter-Box Bound Occupancy at Primary SNR=50")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_bound_occupancy.png")
    plt.close(fig)

    # Exhibit 4: Held-out timing prediction
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    ho_vals = [
        float(
            next(
                r["holdout_rmse_over_sigma"]
                for r in arm_sum
                if r["regime"] == "SNR50" and r["stratum"] == "ALL" and r["arm"] == arm
            )
        )
        for arm in arm_names
    ]
    axes[0].bar(arm_names, ho_vals, color=["#4c72b0", "#dd8452", "#55a868", "#c44e52"])
    axes[0].set_ylabel("Mean held-out noiseless RMSE / sigma (dimensionless)")
    axes[0].set_title("Held-Out Timing Prediction (Delta=34 ms, delta=4,12 ms; SNR=50)")
    axes[0].grid(True, axis="y", alpha=0.3)

    mix_ho = outcomes["audit_subset_diagnostics_snr50"]["mixture_70_30_mean_holdout_rmse"]
    axes[1].bar(arm_names, [mix_ho[a] / 0.02 for a in arm_names], color=["#4c72b0", "#dd8452", "#55a868", "#c44e52"])
    axes[1].set_ylabel("Mixture held-out RMSE / sigma (dimensionless)")
    axes[1].set_title("70:30 Heterogeneous Mixture Prediction (Audit Subset, SNR=50)")
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_holdout_timing_prediction.png")
    plt.close(fig)

    # Exhibit 5: Alternate minima / branch tau profile
    adverse_idx = int(np.argmax(d_fs_n))
    adverse_tid = per_truth[adverse_idx]["truth_id"]
    shard_adv = project_root / "raw" / run_id / "shards" / f"shard_{adverse_tid}.npz"
    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=160)
    with np.load(shard_adv) as sd:
        t_grid = sd["primary__profile_tau_grid"][3, 1]
        p_sse = sd["primary__profile_sse"][3, 1]
        ax.semilogx(t_grid, p_sse[0] / (0.02 ** 2), "o-", label="F* branch Dn >= De")
        ax.semilogx(t_grid, p_sse[1] / (0.02 ** 2), "s--", label="F* branch Dn <= De")
    ax.axvline(float(per_truth[adverse_idx]["tau_true_ms"]), color="black", linestyle=":", label="True tau")
    ax.set_xlabel("Profiled exchange time tau (ms)")
    ax.set_ylabel("Profile chi^2 = SSE / sigma^2 (dimensionless)")
    ax.set_title(f"Plausible-Branch Profile Objective on Least-Favorable Case {adverse_tid}")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_profile_and_alt_minima.png")
    plt.close(fig)

    outcomes_sha = sha256_file(project_root / "derived" / "outcomes.json")
    check_sha = sha256_file(project_root / "derived" / "check.json")

    verdict_payload = {
        "study": cfg["study"],
        "run_id": run_id,
        "frozen_primary_decision": "G = E[ell_Fstar - ell_N] at SNR=50 over 128 scrambled Sobol truths (16 paired draws/truth), margin +/-0.02",
        "estimate_G": prim["estimate_G"],
        "ci95_truth_cluster_bootstrap": prim["ci95_truth_cluster_bootstrap"],
        "verdict": prim["verdict"],
        "subverdict": prim["subverdict"],
        "discretization_creates_apparent_advantage": sec["discretization_creates_apparent_advantage"],
        "validity_gates_pass": outcomes["validity_gates"]["all_validity_gates_pass"],
        "scope": "synthetic two-compartment isotropic stick + extracellular PGSE without relaxation contrast, Rician floor, or baseline fitting; no attribution to published software; no human cortex claim",
        "check_sha256": check_sha,
        "outcomes_sha256": outcomes_sha,
        "go_record": "gate/GO.json",
    }
    atomic_write_json(project_root / "reports" / "verdict.json", verdict_payload)

    neg_ctrl = outcomes["audit_subset_diagnostics_snr50"]["negative_control_duplicate_Fstar"]
    final_lines = [
        "# Final Report: `B_solver_audit` — Narrow-Pulse vs. Converged Finite-Pulse Exchange Inference",
        "",
        "## 1. Frozen Verdict",
        f"- **Primary estimand (`G = E[ell_Fstar - ell_N]` at `SNR=50`)**: **`{prim['estimate_G']:+.4f}`**, 95% truth-cluster bootstrap design-sensitivity CI **`[{prim['ci95_truth_cluster_bootstrap'][0]:+.4f}, {prim['ci95_truth_cluster_bootstrap'][1]:+.4f}]`**",
        f"- **Primary decision**: **`{prim['verdict']}`** (`{prim['subverdict']}`)",
        "- **Mechanistic discretization test (simultaneous Bonferroni 98.33% CIs)**:",
        f"  - `E[ell_F2 - ell_N]` = `{sec['E_ell_F2_minus_N']['estimate']:+.4f}`, 98.33% CI `[{sec['E_ell_F2_minus_N']['ci98_33'][0]:+.4f}, {sec['E_ell_F2_minus_N']['ci98_33'][1]:+.4f}]`",
        f"  - `E[ell_Fstar - ell_N]` = `{sec['E_ell_Fstar_minus_N']['estimate']:+.4f}`, 98.33% CI `[{sec['E_ell_Fstar_minus_N']['ci98_33'][0]:+.4f}, {sec['E_ell_Fstar_minus_N']['ci98_33'][1]:+.4f}]`",
        f"  - `E[ell_F2 - ell_Fstar]` = `{sec['E_ell_F2_minus_Fstar']['estimate']:+.4f}`, 98.33% CI `[{sec['E_ell_F2_minus_Fstar']['ci98_33'][0]:+.4f}, {sec['E_ell_F2_minus_Fstar']['ci98_33'][1]:+.4f}]`",
        f"  - Forward continuum max error `F8` (`{sec['deterministic_max_signal_err']['F8']:.3e}`) < `F2` (`{sec['deterministic_max_signal_err']['F2']:.3e}`): **`{sec['F8_signal_err_smaller_than_F2']}`**",
        f"  - Discretization creates apparent narrow-pulse advantage in this design: **`{sec['discretization_creates_apparent_advantage']}`**",
        "",
        "## 2. Provenance, Validity Gates & Negative Control",
        f"- **Run ID**: `raw/{run_id}` (`{chk['valid_shard_count']}/{chk['expected_n_truths']}` verified shards, `check_sha256 = {check_sha[:16]}...`)",
        f"- **Local GO record**: [gate/GO.json](../gate/GO.json) (`{ver['passed_tests']}/{ver['total_tests']}` verification checks passed)",
        f"- **Validity gates**: all passed = **`{outcomes['validity_gates']['all_validity_gates_pass']}`** (arm failure rates `{outcomes['validity_gates']['arm_failure_rates']}`, production sentinels pass = `{chk['sentinels_pass']}`, 48-start reversal = `{outcomes['validity_gates']['extra_48_starts_substantive_reversal']}`)",
        f"- **Duplicate-`F*` label-swap negative control (`T000`..`T015`, `SNR=50`)**: mean difference `{neg_ctrl['observed_mean_diff']:+.4f}`, 95% exact sign-flip null limits `{neg_ctrl['sign_flip_null_95_limits']}`, `p = {neg_ctrl['sign_flip_two_sided_p']:.4f}`",
        f"- **Least-favorable truth case for `F*` vs `N`**: `{adverse_tid}` (`tau = {float(per_truth[adverse_idx]['tau_true_ms']):.2f} ms`, `d_i = {d_fs_n[adverse_idx]:+.4f}`)",
        f"- **Model-mismatch (`70:30` heterogeneous mixture) held-out RMSE (`SNR=50`)**: `{outcomes['audit_subset_diagnostics_snr50']['mixture_70_30_mean_holdout_rmse']}`",
        "",
        "## 3. Exhibits & Tables",
        "- [figures/fig1_continuum_error_vs_cost.png](../figures/fig1_continuum_error_vs_cost.png)",
        "- [figures/fig2_paired_loss_differences.png](../figures/fig2_paired_loss_differences.png)",
        "- [figures/fig3_bound_occupancy.png](../figures/fig3_bound_occupancy.png)",
        "- [figures/fig4_holdout_timing_prediction.png](../figures/fig4_holdout_timing_prediction.png)",
        "- [figures/fig5_profile_and_alt_minima.png](../figures/fig5_profile_and_alt_minima.png)",
        "- Tidy tables: [derived/per_truth_summary.csv](../derived/per_truth_summary.csv), [derived/arm_summary.csv](../derived/arm_summary.csv), [derived/sensitivity.csv](../derived/sensitivity.csv), [derived/outcomes.json](../derived/outcomes.json), [reports/verdict.json](verdict.json)",
        "",
        "## 4. Scope Limits & Next Discriminating Action",
        "- **What this test cannot establish**: It does not inspect or replicate undocumented third-party benchmark code, does not model unequal T2, Rician magnitude bias, S0 nuisance estimation, soma/cylinder finite radii, or membrane permeability in living gray matter.",
        "- **Next discriminating action**: Audit the exact forward integrator and pulse-width regime in target benchmark software against the `DOP853` reference waveforms on these frozen 128 truth vectors, and extend timing support beyond two Delta separations when jointly estimating S0 and Rician noise.",
        "",
    ]
    atomic_write_text(project_root / "reports" / "final.md", "\n".join(final_lines))
    return verdict_payload
