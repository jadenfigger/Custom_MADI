"""Compute-node and local release guards for B_solver_audit. All paths are relative to study root."""

from __future__ import annotations

import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import scipy  # noqa: E402

from bsolver.analysis import check_production_run  # noqa: E402
from bsolver.design import generate_frozen_sobol_truths  # noqa: E402
from bsolver.estimators import EstimatorSpec, PreparedEstimator  # noqa: E402
from bsolver.inference import BoundsSpec, scaled_jacobian_at_params  # noqa: E402
from bsolver.physics_ref import reference_signal_grid  # noqa: E402
from bsolver.run import assert_local_go_valid, load_locked_fstar_spec  # noqa: E402
from bsolver.util import atomic_write_json, load_config, sha256_file, utc_now_iso  # noqa: E402
from bsolver.verify import _combined_eval_grid  # noqa: E402


def need(ok: bool, reason: str) -> None:
    if not ok:
        raise RuntimeError(f"sol/control.py guard failed: {reason}")


def verify() -> str:
    upload_path = ROOT / "sol" / "upload.json"
    need(upload_path.exists(), "missing sol/upload.json")
    manifest = json.loads(upload_path.read_text(encoding="utf-8"))
    for rel_path, expected_sha in manifest.items():
        fp = ROOT / rel_path
        need(fp.exists(), f"missing file {rel_path}")
        need(sha256_file(fp) == expected_sha, f"hash mismatch for {rel_path}")
    assert_local_go_valid(ROOT)
    return sha256_file(ROOT / "gate" / "GO.json")


def run_canary_echoes(go_digest: str) -> None:
    t0 = time.perf_counter()
    cfg = load_config(ROOT)
    ref_echo_path = ROOT / "gate" / "canary_reference.json"
    need(ref_echo_path.exists(), "missing gate/canary_reference.json")
    expected = json.loads(ref_echo_path.read_text(encoding="utf-8"))

    fstar_choice = load_locked_fstar_spec(ROOT)
    eval_grid = _combined_eval_grid(cfg)
    bounds = BoundsSpec.from_dict(cfg["optimization"]["bounds_primary"])
    est_fstar = PreparedEstimator(
        eval_grid,
        EstimatorSpec(
            name="Fstar",
            scheme=fstar_choice["scheme"],
            ramp_intervals=int(fstar_choice["ramp_intervals"]),
            n_orientation_nodes=int(fstar_choice["n_orientation_nodes"]),
        ),
    )

    max_ref_diff = 0.0
    max_fstar_diff = 0.0
    max_jac_diff = 0.0
    fixture_reports = []

    for fx in expected["fixtures"]:
        params = np.asarray(fx["params"], dtype=np.float64)
        s_ref = reference_signal_grid(params, eval_grid, n_u=96, rtol=1e-11, atol=1e-13)
        s_fs = est_fstar.evaluate(params, with_jac=False)
        j_fs = scaled_jacobian_at_params(est_fstar, params, bounds)

        d_ref = float(np.max(np.abs(s_ref - np.asarray(fx["ref_signal"], dtype=np.float64))))
        d_fs = float(np.max(np.abs(s_fs - np.asarray(fx["fstar_signal"], dtype=np.float64))))
        d_jac = float(np.max(np.abs(j_fs - np.asarray(fx["fstar_scaled_jacobian"], dtype=np.float64))))
        max_ref_diff = max(max_ref_diff, d_ref)
        max_fstar_diff = max(max_fstar_diff, d_fs)
        max_jac_diff = max(max_jac_diff, d_jac)
        fixture_reports.append(
            {"id": fx["id"], "ref_diff": d_ref, "fstar_diff": d_fs, "jac_diff": d_jac}
        )

    tol = float(expected["echo_tolerance"])
    try:
        generate_frozen_sobol_truths(cfg)
        truth_table_error = None
    except Exception as exc:  # recorded in raw/canary.json, then blocks the canary
        truth_table_error = f"{type(exc).__name__}: {exc}"
    passed = (max_ref_diff <= tol) and (max_fstar_diff <= tol) and (max_jac_diff <= tol) and truth_table_error is None

    payload = {
        "study": cfg["study"],
        "digest": go_digest,
        "passed": bool(passed),
        "echo_tolerance": tol,
        "max_ref_diff": max_ref_diff,
        "max_fstar_diff": max_fstar_diff,
        "max_jac_diff": max_jac_diff,
        "fixtures": fixture_reports,
        "truth_table_ok": truth_table_error is None,
        "truth_table_error": truth_table_error,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "elapsed_seconds": round(float(time.perf_counter() - t0), 4),
        "recorded_at_utc": utc_now_iso(),
    }
    atomic_write_json(ROOT / "raw" / "canary.json", payload)
    need(truth_table_error is None, f"frozen truth table check failed: {truth_table_error}")
    need(passed, f"canary echo drift exceeded {tol}: ref={max_ref_diff}, fstar={max_fstar_diff}, jac={max_jac_diff}")


def main() -> int:
    need(len(sys.argv) >= 2, "usage: python sol/control.py <verify|canary-run|canary|task|seal-shards|return>")
    mode = sys.argv[1]
    digest = verify()

    if mode == "verify":
        print(f"VERIFIED: upload manifest and local GO ({digest[:16]}...)")
        return 0

    if mode == "canary-run":
        run_canary_echoes(digest)
        print("CANARY ECHOES PASSED")
        return 0

    canary_json = ROOT / "raw" / "canary.json"
    need(canary_json.exists(), "missing raw/canary.json")
    site = json.loads(canary_json.read_text(encoding="utf-8"))
    need(site.get("digest") == digest and bool(site.get("passed")), "invalid or failed raw/canary.json")

    if mode == "canary":
        atomic_write_json(ROOT / "raw" / "canary.ok", {"receipt": sha256_file(canary_json), "sealed_at_utc": utc_now_iso()})
        print("CANARY SEALED")
        return 0

    canary_ok = ROOT / "raw" / "canary.ok"
    need(canary_ok.exists(), "missing raw/canary.ok")
    ok_rec = json.loads(canary_ok.read_text(encoding="utf-8"))
    need(ok_rec.get("receipt") == sha256_file(canary_json), "raw/canary.ok receipt mismatch")

    keys = (ROOT / "sol" / "shards.txt").read_text(encoding="utf-8").splitlines()

    if mode == "task":
        need(len(sys.argv) == 4 and sys.argv[2] == "shards", "usage: python sol/control.py task shards <Txxx>")
        need(sys.argv[3] in keys, f"{sys.argv[3]} not in sol/shards.txt")
        return 0

    if mode == "seal-shards":
        shards_dir = ROOT / "raw" / "sol_prod" / "shards"
        for key in keys:
            need(not (shards_dir / f"shard_{key}.lock").exists(), f"active lock remains for {key}")
        chk = check_production_run(ROOT, "sol_prod")
        need(bool(chk.get("all_valid")), f"check_production_run failed: {chk.get('missing_or_invalid', [])[:3]}")
        hashes: dict[str, str] = {}
        for key in keys:
            rel_npz = f"raw/sol_prod/shards/shard_{key}.npz"
            rel_json = f"raw/sol_prod/shards/shard_{key}.json"
            rel_ref = f"raw/sol_prod/truth_cache/{key}_ref.npz"
            hashes[rel_npz] = sha256_file(ROOT / rel_npz)
            hashes[rel_json] = sha256_file(ROOT / rel_json)
            hashes[rel_ref] = sha256_file(ROOT / rel_ref)
        hashes["raw/sol_prod/truth_secret/truth_table.npz"] = sha256_file(
            ROOT / "raw" / "sol_prod" / "truth_secret" / "truth_table.npz"
        )
        hashes["derived/check.json"] = sha256_file(ROOT / "derived" / "check.json")
        atomic_write_json(ROOT / "raw" / "shards.ok", hashes)
        print("SHARDS SEALED")
        return 0

    if mode == "return":
        seal_path = ROOT / "raw" / "shards.ok"
        need(seal_path.exists(), "missing raw/shards.ok")
        records = json.loads(seal_path.read_text(encoding="utf-8"))
        for key in keys:
            for rel in (
                f"raw/sol_prod/shards/shard_{key}.npz",
                f"raw/sol_prod/shards/shard_{key}.json",
                f"raw/sol_prod/truth_cache/{key}_ref.npz",
            ):
                need(rel in records and (ROOT / rel).exists(), f"missing {rel}")
                need(sha256_file(ROOT / rel) == records[rel], f"hash mismatch for {rel}")
        sec_rel = "raw/sol_prod/truth_secret/truth_table.npz"
        need(sec_rel in records and sha256_file(ROOT / sec_rel) == records[sec_rel], sec_rel)
        print("All stage receipt hashes match")
        return 0

    raise RuntimeError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    raise SystemExit(main())
