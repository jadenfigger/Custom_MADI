#!/usr/bin/env python3
"""Merge Sol neuropil-pilot shards into one archive plus a QC report.

Inputs (written by sim/run_shard.py): shard_KK.npz and shard_KK.json for
KK = 00 .. n_shards-1.

Outputs in --out-dir:
  neuropil_pilot_merged.npz    arrays sorted by point_id; cross-check arrays stacked per shard
  neuropil_pilot_sol_qc.json   QC report, written on every run

The merged archive is written only when no hard check fails and either every
shard and point is present or --allow-incomplete is given.

Equilibrium gate: for each point, z = (occ_mean[..., t] - occ_mean[..., 0]) /
sqrt(occ_se[..., t]^2 + occ_se[..., 0]^2) for t >= 1; per-point max |z| is
reported.  Components with zero denominator and equal means are skipped.
Points with max |z| > 4 are flagged in the QC report and on stdout; the flag
is diagnostic and does not change the exit code.

Non-finite values fail the merge. The exception is k_real (k_se, k_ne), which is NaN by construction where
theta leaves the soma (v_i*phi = 0) or neurite (v_i*(1-phi) = 0) compartment empty. That NaN is accepted and
counted per shard as k_real_structural_nan.

Exit codes: 0 pass, 1 a check failed, 2 the shard directory does not exist.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

MERGED_NAME = "neuropil_pilot_merged.npz"
QC_NAME = "neuropil_pilot_sol_qc.json"
MAX_MERGED_BYTES = 30_000_000
N_PARAMS = 5
N_K_REAL = 2

REQUIRED_JSON_KEYS = (
    "shard",
    "n_points",
    "npz_sha256",
    "runtime_total_s",
    "git_hash",
    "device",
    "gpu_name",
    "n_ens",
    "n_walkers",
    "ts_us",
)
PER_POINT = (
    "point_id",
    "theta",
    "S_mean",
    "S_se",
    "occ_mean",
    "occ_se",
    "k_real",
    "runtime_s",
)
CROSS = (
    "x3d_id",
    "x3d_theta_realised",
    "x3d_S_mean",
    "x3d_S_se",
    "x3d_occ_mean",
    "x3d_occ_se",
    "x3d_meta_json",
    "twin_theta",
    "twin_S_mean",
    "twin_S_se",
    "twin_occ_mean",
    "twin_occ_se",
)
GLOBAL = ("column_labels", "encoding_sha256")
REQUIRED_NPZ = PER_POINT + CROSS + GLOBAL
FLOAT_ARRAYS = (
    "theta",
    "S_mean",
    "S_se",
    "occ_mean",
    "occ_se",
    "k_real",
    "runtime_s",
    "x3d_theta_realised",
    "x3d_S_mean",
    "x3d_S_se",
    "x3d_occ_mean",
    "x3d_occ_se",
    "twin_theta",
    "twin_S_mean",
    "twin_S_se",
    "twin_occ_mean",
    "twin_occ_se",
)


class Report:
    """Collects hard failures (exit 1) and incompleteness notes (exit 1 unless allowed)."""

    def __init__(self) -> None:
        self.hard_errors: list[str] = []
        self.incomplete: list[str] = []

    def fail(self, message: str) -> None:
        self.hard_errors.append(message)
        print(f"FAIL: {message}")

    def missing(self, message: str) -> None:
        self.incomplete.append(message)
        print(f"MISSING: {message}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonable(value):
    """Convert numpy scalars/arrays and non-finite floats into plain JSON values."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        as_float = float(value)
        if math.isnan(as_float) or math.isinf(as_float):
            return str(as_float)
        return as_float
    return value


def check_shapes(data: dict, n_points: int) -> list[str]:
    """Return a list of shape problems for one shard (empty when consistent)."""
    point_id = data["point_id"]
    if point_id.ndim != 1:
        return ["point_id must be 1-D"]
    if not np.issubdtype(point_id.dtype, np.integer):
        return ["point_id must be an integer array"]
    n = point_id.shape[0]
    problems: list[str] = []
    if n_points != n:
        problems.append(f"json n_points={n_points} but point_id has {n} entries")
    if data["S_mean"].ndim != 2:
        return problems + ["S_mean must be 2-D"]
    if data["occ_mean"].ndim != 3:
        return problems + ["occ_mean must be 3-D"]
    n_cols = data["S_mean"].shape[1]
    occ_tail = data["occ_mean"].shape[1:]
    expected = {
        "theta": (n, N_PARAMS),
        "S_mean": (n, n_cols),
        "S_se": (n, n_cols),
        "occ_mean": (n,) + occ_tail,
        "occ_se": (n,) + occ_tail,
        "k_real": (n, N_K_REAL),
        "runtime_s": (n,),
        "column_labels": (n_cols,),
        "encoding_sha256": (),
        "x3d_id": (1,),
        "x3d_theta_realised": (1, N_PARAMS),
        "x3d_S_mean": (1, n_cols),
        "x3d_S_se": (1, n_cols),
        "x3d_occ_mean": (1,) + occ_tail,
        "x3d_occ_se": (1,) + occ_tail,
        "x3d_meta_json": (),
        "twin_theta": (1, N_PARAMS),
        "twin_S_mean": (1, n_cols),
        "twin_S_se": (1, n_cols),
        "twin_occ_mean": (1,) + occ_tail,
        "twin_occ_se": (1,) + occ_tail,
    }
    for name, shape in expected.items():
        if data[name].shape != shape:
            problems.append(f"{name} shape {data[name].shape}, expected {shape}")
    return problems


def load_shard(shard_dir: Path, index: int, report: Report):
    """Load and verify one shard.  Returns (arrays or None, record dict)."""
    stem = shard_dir / f"shard_{index:02d}"
    npz_path = stem.with_suffix(".npz")
    json_path = stem.with_suffix(".json")
    record: dict = {
        "shard": index,
        "status": "absent",
        "npz_sha256_file": None,
        "npz_sha256_json": None,
        "sha_ok": None,
        "n_points": None,
        "runtime_total_s": None,
        "device": None,
        "gpu_name": None,
        "git_hash": None,
        "nonfinite": {},
    }
    if not npz_path.exists() and not json_path.exists():
        report.missing(f"shard {index:02d} has no output files")
        return None, record
    if not (npz_path.exists() and json_path.exists()):
        record["status"] = "partial"
        report.missing(
            f"shard {index:02d} partial output (npz present={npz_path.exists()}, "
            f"json present={json_path.exists()})"
        )
        return None, record

    record["status"] = "error"
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        report.fail(f"shard {index:02d} json unreadable: {exc}")
        return None, record
    if not isinstance(meta, dict):
        report.fail(f"shard {index:02d} json is not an object")
        return None, record
    absent_keys = [key for key in REQUIRED_JSON_KEYS if key not in meta]
    if absent_keys:
        report.fail(f"shard {index:02d} json missing keys {absent_keys}")
        return None, record
    if meta["shard"] != index:
        report.fail(f"shard {index:02d} json says shard {meta['shard']}")
        return None, record
    try:
        runtime_total = float(meta["runtime_total_s"])
        n_points_json = int(meta["n_points"])
    except (TypeError, ValueError):
        report.fail(f"shard {index:02d} json runtime_total_s or n_points is not numeric")
        return None, record
    record.update(
        n_points=n_points_json,
        runtime_total_s=runtime_total,
        device=meta["device"],
        gpu_name=meta["gpu_name"],
        git_hash=meta["git_hash"],
        npz_sha256_json=meta["npz_sha256"],
        n_ens=meta.get("n_ens"),
        n_walkers=meta.get("n_walkers"),
    )

    file_sha = sha256_file(npz_path)
    record["npz_sha256_file"] = file_sha
    record["sha_ok"] = file_sha == meta["npz_sha256"]
    if not record["sha_ok"]:
        report.fail(
            f"shard {index:02d} SHA-256 mismatch: file {file_sha} vs json {meta['npz_sha256']}"
        )
        return None, record

    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            data = {name: np.asarray(archive[name]) for name in archive.files}
    except Exception as exc:  # zip CRC, truncated file, pickle refusal, etc.
        report.fail(f"shard {index:02d} npz unreadable: {exc}")
        return None, record

    absent_arrays = [name for name in REQUIRED_NPZ if name not in data]
    if absent_arrays:
        report.fail(f"shard {index:02d} npz missing arrays {absent_arrays}")
        return None, record

    shape_problems = check_shapes(data, n_points_json)
    for problem in shape_problems:
        report.fail(f"shard {index:02d} {problem}")
    if shape_problems:
        return None, record

    nonfinite = {}
    # k_real = (k_se, k_ne) is undefined (NaN by construction) when theta leaves that compartment empty
    # (free water, sticks, soma-only and corner benchmarks): f_s = v_i*phi = 0 -> col 0, f_n = v_i*(1-phi) = 0 -> col 1.
    theta_pts = np.asarray(data["theta"], np.float64)
    k_structural = np.stack([theta_pts[:, 0] * theta_pts[:, 1] == 0.0,
                             theta_pts[:, 0] * (1.0 - theta_pts[:, 1]) == 0.0], axis=1)
    record["k_real_structural_nan"] = int((np.isnan(data["k_real"]) & k_structural).sum())
    for name in FLOAT_ARRAYS:
        arr = data[name]
        if name == "k_real":
            arr = np.where(k_structural, 0.0, arr)
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        if n_nan or n_inf:
            nonfinite[name] = {"nan": n_nan, "inf": n_inf}
    record["nonfinite"] = nonfinite
    if nonfinite:
        report.fail(f"shard {index:02d} non-finite values: {nonfinite}")
        return None, record

    record["status"] = "ok"
    return data, record


def equilibrium_target(theta: np.ndarray) -> np.ndarray:
    """Equilibrium occupancy (ECS, SOMA, NEURITE) implied by theta = (v_i, phi_soma, R_s, kappa_m, D_i): (n, 3)."""
    v = theta[:, 0].astype(np.float64)
    phi = theta[:, 1].astype(np.float64)
    return np.stack([1.0 - v, v * phi, v * (1.0 - phi)], axis=1)


def equilibrium_max_abs_z(occ_mean: np.ndarray, occ_se: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
    """Per-point max |z| over classes and time points (shape (n,)).

    With ``target`` (n, 3): z = (occ(t) - target) / se(t) at every recorded time (SPEC gate). Without it
    (legacy): z = (occ(t) - occ(0)) / sqrt(se(t)^2 + se(0)^2) for t >= 1.
    """
    mean = occ_mean.astype(np.float64)
    se = occ_se.astype(np.float64)
    n = mean.shape[0]
    if n == 0 or mean.shape[-1] < 2:
        return np.zeros(n)
    if target is not None:
        diff = mean - target[:, :, None]
        denom = se
    else:
        diff = mean[..., 1:] - mean[..., :1]
        denom = np.sqrt(se[..., 1:] ** 2 + se[..., :1] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.abs(diff) / denom
    # Zero denominator: a compartment that is empty (or the only one) has exactly zero spread; skip when the
    # deviation is at float32 rounding level, otherwise treat as infinite.
    z = np.where(denom > 0, z, np.where(np.abs(diff) < 1e-6, 0.0, np.inf))
    return z.reshape(n, -1).max(axis=1)


def equilibrium_summary(point_ids: np.ndarray, max_abs_z: np.ndarray):
    if max_abs_z.size == 0:
        return None
    gt_25 = max_abs_z > 2.5
    gt_4 = max_abs_z > 4.0
    return {
        "thresholds": [2.5, 4.0],
        "n_points": int(max_abs_z.size),
        "max_abs_z_overall": float(max_abs_z.max()),
        "median_max_abs_z": float(np.median(max_abs_z)),
        "fraction_gt_2p5": float(gt_25.mean()),
        "fraction_gt_4": float(gt_4.mean()),
        "flagged_point_ids_gt_4": [int(p) for p in point_ids[gt_4]],
        "flag": bool(gt_4.any()),
        "fatal": False,
        "per_point_max_abs_z": {str(int(p)): float(z) for p, z in zip(point_ids, max_abs_z)},
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge Sol neuropil pilot shards.")
    parser.add_argument("--shard-dir", required=True, help="directory holding shard_KK.npz/json")
    parser.add_argument("--out-dir", required=True, help="directory for the merged npz and QC json")
    parser.add_argument("--n-shards", type=int, default=16)
    parser.add_argument("--expect-points", type=int, default=1088)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="write outputs and exit 0 when shards or points are missing (hard checks still apply)",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    shard_dir = Path(args.shard_dir)
    out_dir = Path(args.out_dir)
    if not shard_dir.is_dir():
        print(f"ERROR: shard directory does not exist: {shard_dir}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    report = Report()
    records: list[dict] = []
    loaded: list[tuple[int, dict, dict]] = []
    for index in range(args.n_shards):
        data, record = load_shard(shard_dir, index, report)
        records.append(record)
        if data is not None:
            loaded.append((index, data, record))

    labels_consistent = True
    encoding_sha = None
    if loaded:
        ref_index, ref_data, _ = loaded[0]
        ref_labels = ref_data["column_labels"].tolist()
        encoding_sha = str(ref_data["encoding_sha256"][()])
        ref_occ_tail = ref_data["occ_mean"].shape[1:]
        kept = []
        for index, data, record in loaded:
            same = (
                data["column_labels"].tolist() == ref_labels
                and str(data["encoding_sha256"][()]) == encoding_sha
                and data["occ_mean"].shape[1:] == ref_occ_tail
            )
            if same:
                kept.append((index, data, record))
            else:
                labels_consistent = False
                record["status"] = "error"
                report.fail(
                    f"shard {index:02d} column_labels, encoding_sha256 or occupancy shape "
                    f"differ from shard {ref_index:02d}"
                )
        loaded = kept
    else:
        report.fail("no valid shards were loaded")

    point_ids = (
        np.concatenate([d["point_id"] for _, d, _ in loaded]).astype(np.int64)
        if loaded
        else np.zeros(0, dtype=np.int64)
    )
    shard_of_point = (
        np.concatenate([np.full(d["point_id"].shape[0], idx, dtype=np.int64) for idx, d, _ in loaded])
        if loaded
        else np.zeros(0, dtype=np.int64)
    )
    if point_ids.size:
        values, counts = np.unique(point_ids, return_counts=True)
        duplicates = values[counts > 1]
        if duplicates.size:
            report.fail(f"duplicate point_id values: {duplicates[:20].tolist()}")
    out_of_range = point_ids[(point_ids < 0) | (point_ids >= args.expect_points)]
    if out_of_range.size:
        report.fail(
            f"point_id outside 0..{args.expect_points - 1}: {out_of_range[:20].tolist()}"
        )
    present = set(point_ids.tolist())
    missing_points = [pid for pid in range(args.expect_points) if pid not in present]
    if missing_points:
        report.missing(
            f"{len(missing_points)} of {args.expect_points} point ids absent "
            f"(first: {missing_points[:10]})"
        )

    order = np.argsort(point_ids, kind="stable")
    merged: dict = {}
    equilibrium = None
    runtimes = None
    if loaded:
        for name in PER_POINT:
            merged[name] = np.concatenate([d[name] for _, d, _ in loaded], axis=0)[order]
        merged["point_shard"] = shard_of_point[order]
        target = equilibrium_target(merged["theta"])
        n_walk = np.array([float(r.get("n_ens") or 0) * float(r.get("n_walkers") or 0) for _, _, r in loaded])
        n_of_point = np.concatenate([np.full(d["point_id"].shape[0], n, dtype=np.float64)
                                     for (_, d, _), n in zip(loaded, n_walk)])[order]
        if np.all(n_of_point > 0):
            # b=0 walkers are independent: exact binomial SE of each occupancy fraction
            se_binom = np.sqrt(target * (1.0 - target) / n_of_point[:, None])[:, :, None] * np.ones_like(merged["occ_se"])
            max_z = equilibrium_max_abs_z(merged["occ_mean"], se_binom, target)
        else:
            max_z = equilibrium_max_abs_z(merged["occ_mean"], merged["occ_se"], target)
        merged["equilibrium_max_abs_z"] = max_z
        equilibrium = equilibrium_summary(merged["point_id"], max_z)
        if equilibrium and equilibrium["flag"]:
            print(
                f"WARNING: equilibrium gate flagged {len(equilibrium['flagged_point_ids_gt_4'])} "
                "point(s) with max|z| > 4 (diagnostic, not fatal)"
            )
        for name in CROSS:
            parts = [np.asarray(d[name]) for _, d, _ in loaded]
            merged[name] = np.stack(parts, axis=0) if parts[0].ndim == 0 else np.concatenate(parts, axis=0)
        merged["cross_shard_index"] = np.array([idx for idx, _, _ in loaded], dtype=np.int64)
        shard_runtimes = np.array([r["runtime_total_s"] for _, _, r in loaded], dtype=np.float64)
        merged["shard_runtime_total_s"] = shard_runtimes
        merged["column_labels"] = np.asarray(loaded[0][1]["column_labels"])
        merged["encoding_sha256"] = np.asarray(encoding_sha)
        per_point_rt = merged["runtime_s"]
        runtimes = {
            "per_shard_total_s": {str(idx): r["runtime_total_s"] for idx, _, r in loaded},
            "per_point_sum_s": float(per_point_rt.sum()),
            "per_point_median_s": float(np.median(per_point_rt)) if per_point_rt.size else None,
            "per_point_max_s": float(per_point_rt.max()) if per_point_rt.size else None,
        }

    merged_info = None
    write_allowed = bool(loaded) and not report.hard_errors and (
        not report.incomplete or args.allow_incomplete
    )
    merged_path = out_dir / MERGED_NAME
    if write_allowed:
        np.savez_compressed(merged_path, **merged)
        size = merged_path.stat().st_size
        merged_info = {
            "name": MERGED_NAME,
            "sha256": sha256_file(merged_path),
            "size_bytes": size,
            "limit_bytes": MAX_MERGED_BYTES,
            "within_limit": size < MAX_MERGED_BYTES,
        }
        if size >= MAX_MERGED_BYTES:
            report.fail(f"merged file is {size} bytes, limit {MAX_MERGED_BYTES}")
    elif merged_path.exists():
        merged_path.unlink()
        print(f"removed stale {merged_path} (this run did not produce a merged archive)")

    if report.hard_errors:
        status = "FAIL"
    elif report.incomplete and not args.allow_incomplete:
        status = "FAIL_INCOMPLETE"
    elif report.incomplete:
        status = "PASS_INCOMPLETE_ALLOWED"
    else:
        status = "PASS"

    nan_total = sum(v["nan"] for r in records for v in r["nonfinite"].values())
    inf_total = sum(v["inf"] for r in records for v in r["nonfinite"].values())
    qc = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "status": status,
        "complete": not report.incomplete,
        "n_shards_expected": args.n_shards,
        "n_shards_loaded": len(loaded),
        "missing_or_partial_shards": [
            r["shard"] for r in records if r["status"] in ("absent", "partial")
        ],
        "expect_points": args.expect_points,
        "n_points_merged": int(point_ids.size),
        "missing_point_ids": missing_points,
        "shards": records,
        "sha_checks": {
            "all_passed": not any(r["sha_ok"] is False for r in records),
            "per_shard": {str(r["shard"]): r["sha_ok"] for r in records},
        },
        "nonfinite_counts": {"nan_total": int(nan_total), "inf_total": int(inf_total)},
        "column_labels_consistent": labels_consistent,
        "encoding_sha256": encoding_sha,
        "equilibrium": equilibrium,
        "runtimes": runtimes,
        "merged_file": merged_info,
        "hard_errors": report.hard_errors,
        "incomplete_notes": report.incomplete,
    }
    qc_path = out_dir / QC_NAME
    qc_path.write_text(json.dumps(jsonable(qc), indent=2) + "\n", encoding="utf-8")
    print(f"status: {status}")
    print(f"QC report: {qc_path}")
    if merged_info:
        print(f"merged: {merged_path} ({merged_info['size_bytes']} bytes)")
    return 0 if status.startswith("PASS") else 1


if __name__ == "__main__":
    sys.exit(main())
