#!/usr/bin/env python3
"""Merge Sol neuropil-pilot shards (output_version 2) into one archive plus a QC report.

Inputs (written by sim/run_shard.py): shard_KK.npz and shard_KK.json for
KK = 00 .. n_shards-1.  Only output_version 2 shards are accepted; a v1 shard fails the merge.

Per-point arrays (sorted by point_id): S_mean, S_se (likelihood-ratio signal over the ensemble),
S_ens (n, n_ens, C) per-ensemble signals, dSdk_mean / dSdk_se (kappa score derivative),
score_absz_max, occ_mean / occ_se, k_real, theta, runtime_s.
Replicates (rep_*, sorted by rep_point_id): points re-simulated with an independent seed; rep_point_id
is the base point they replicate.
Stencil (sten_*, sorted by sten_point_id): points run at kappa +- dkappa with the base point's seed
(common random numbers) for a wide-stencil finite-difference check of dS/dkappa.

Outputs in --out-dir:
  neuropil_pilot_merged.npz    arrays sorted by point_id; cross-check and replicate/stencil arrays stacked per shard
  neuropil_pilot_sol_qc.json   QC report, written on every run

The merged archive is written only when no hard check fails and either every
shard and point is present or --allow-incomplete is given.

Equilibrium gate: for each point, z = (occ_mean[..., t] - occ_mean[..., 0]) /
sqrt(occ_se[..., t]^2 + occ_se[..., 0]^2) for t >= 1; per-point max |z| is
reported.  Components with zero denominator and equal means are skipped.
Points with max |z| > 4 are flagged in the QC report and on stdout; the flag
is diagnostic and does not change the exit code.

QC diagnostics (never change the status or exit code):
  score_check   max and count (> 5) of the per-point score_absz_max
  replicates    z = (S_mean[base] - rep_S_mean) / sqrt(S_se^2 + rep_S_se^2) over columns with both SEs > 0;
                z_std should be about 1
  stencil       fd = (S_plus_ens - S_minus_ens) / (2 dkappa) per ensemble, compared with the base point's
                dSdk_mean / dSdk_se (z over columns with a positive denominator)
  reference_match (--reference-dir)  bit-for-bit comparison of S_mean with old v1 shards for matching point ids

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
OUTPUT_VERSION = 2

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
    "S_ens",
    "dSdk_mean",
    "dSdk_se",
    "score_absz_max",
    "occ_mean",
    "occ_se",
    "k_real",
    "runtime_s",
)
REPLICATE = (
    "rep_point_id",
    "rep_S_mean",
    "rep_S_se",
    "rep_S_ens",
    "rep_dSdk_mean",
    "rep_dSdk_se",
)
STENCIL = (
    "sten_point_id",
    "sten_dkappa",
    "sten_S_plus_ens",
    "sten_S_minus_ens",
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
REQUIRED_NPZ = PER_POINT + REPLICATE + STENCIL + CROSS + GLOBAL
FLOAT_ARRAYS = (
    "theta",
    "S_mean",
    "S_se",
    "S_ens",
    "dSdk_mean",
    "dSdk_se",
    "score_absz_max",
    "occ_mean",
    "occ_se",
    "k_real",
    "runtime_s",
    "rep_S_mean",
    "rep_S_se",
    "rep_S_ens",
    "rep_dSdk_mean",
    "rep_dSdk_se",
    "sten_dkappa",
    "sten_S_plus_ens",
    "sten_S_minus_ens",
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


def _lead(arr: np.ndarray) -> int:
    """Length of a 1-D array, or -1 so that a wrongly shaped array fails the shape comparison."""
    return int(arr.shape[0]) if arr.ndim == 1 else -1


def check_shapes(data: dict, n_points: int, n_ens: int) -> list[str]:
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
    for name in ("rep_point_id", "sten_point_id"):
        if not np.issubdtype(data[name].dtype, np.integer):
            problems.append(f"{name} must be an integer array")
    if data["S_mean"].ndim != 2:
        return problems + ["S_mean must be 2-D"]
    if data["occ_mean"].ndim != 3:
        return problems + ["occ_mean must be 3-D"]
    n_cols = data["S_mean"].shape[1]
    occ_tail = data["occ_mean"].shape[1:]
    n_rep = _lead(data["rep_point_id"])
    n_sten = _lead(data["sten_point_id"])
    expected = {
        "theta": (n, N_PARAMS),
        "S_mean": (n, n_cols),
        "S_se": (n, n_cols),
        "S_ens": (n, n_ens, n_cols),
        "dSdk_mean": (n, n_cols),
        "dSdk_se": (n, n_cols),
        "score_absz_max": (n,),
        "occ_mean": (n,) + occ_tail,
        "occ_se": (n,) + occ_tail,
        "k_real": (n, N_K_REAL),
        "runtime_s": (n,),
        "rep_point_id": (n_rep,),
        "rep_S_mean": (n_rep, n_cols),
        "rep_S_se": (n_rep, n_cols),
        "rep_S_ens": (n_rep, n_ens, n_cols),
        "rep_dSdk_mean": (n_rep, n_cols),
        "rep_dSdk_se": (n_rep, n_cols),
        "sten_point_id": (n_sten,),
        "sten_dkappa": (n_sten,),
        "sten_S_plus_ens": (n_sten, n_ens, n_cols),
        "sten_S_minus_ens": (n_sten, n_ens, n_cols),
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
    if meta.get("output_version") != OUTPUT_VERSION:
        report.fail(
            f"shard {index:02d} is from the old v1 format (json output_version="
            f"{meta.get('output_version', 'absent')}, need {OUTPUT_VERSION}); re-run sim/run_shard.py"
        )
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
        n_ens_json = int(meta["n_ens"])
    except (TypeError, ValueError):
        report.fail(f"shard {index:02d} json runtime_total_s, n_points or n_ens is not numeric")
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
        n_rep=meta.get("n_rep"),
        n_stencil=meta.get("n_stencil"),
        stencil_dk=meta.get("stencil_dk"),
        score_absz_max=meta.get("score_absz_max"),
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

    shape_problems = check_shapes(data, n_points_json, n_ens_json)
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


def merge_sorted(loaded: list, names: tuple, key: str) -> dict:
    """Concatenate ``names`` over shards along axis 0, ordered by the integer array ``key``."""
    keys = np.concatenate([np.asarray(d[key]) for _, d, _ in loaded]).astype(np.int64)
    order = np.argsort(keys, kind="stable")
    return {
        name: np.concatenate([np.asarray(d[name]) for _, d, _ in loaded], axis=0)[order]
        for name in names
    }


def score_check(merged: dict) -> dict:
    """Diagnostic: largest per-point |score| z (kappa score dS/dkappa / SE) over the merged points."""
    values = merged.get("score_absz_max")
    if values is None or values.size == 0:
        return {"max_score_absz": None, "n_points_gt_5": 0}
    values = values.astype(np.float64)
    return {"max_score_absz": float(values.max()), "n_points_gt_5": int((values > 5.0).sum())}


def replicate_check(merged: dict) -> dict:
    """Diagnostic: replicate-vs-base z over columns where both standard errors are positive."""
    rep_ids = merged.get("rep_point_id", np.zeros(0, dtype=np.int64))
    n_total = int(rep_ids.size)
    empty = {"n": n_total, "n_with_base_present": 0, "n_columns_used": 0, "z_mean": None, "z_std": None}
    if n_total == 0 or "point_id" not in merged or merged["point_id"].size == 0:
        return empty
    pid = merged["point_id"]
    present = np.isin(rep_ids, pid)
    base_rows = np.searchsorted(pid, rep_ids[present])
    base_mean = merged["S_mean"][base_rows].astype(np.float64)
    base_se = merged["S_se"][base_rows].astype(np.float64)
    rep_mean = merged["rep_S_mean"][present].astype(np.float64)
    rep_se = merged["rep_S_se"][present].astype(np.float64)
    use = (base_se > 0) & (rep_se > 0)
    denom = np.sqrt(base_se ** 2 + rep_se ** 2)
    z = (base_mean - rep_mean)[use] / denom[use]
    return {
        "n": n_total,
        "n_with_base_present": int(present.sum()),
        "n_columns_used": int(use.sum()),
        "z_mean": float(z.mean()) if z.size else None,
        "z_std": float(z.std()) if z.size else None,
    }


def stencil_check(merged: dict) -> dict:
    """Diagnostic: CRN kappa-stencil finite difference vs the base point's dSdk_mean, per stencil point."""
    sten_ids = merged.get("sten_point_id", np.zeros(0, dtype=np.int64))
    n_total = int(sten_ids.size)
    per_point: list[dict] = []
    if n_total and "point_id" in merged and merged["point_id"].size:
        pid = merged["point_id"]
        for i, point in enumerate(sten_ids.tolist()):
            pos = int(np.searchsorted(pid, point))
            if pos >= pid.size or int(pid[pos]) != point:
                continue  # base point not in this (possibly incomplete) merge
            dk = float(merged["sten_dkappa"][i])
            plus = merged["sten_S_plus_ens"][i].astype(np.float64)
            minus = merged["sten_S_minus_ens"][i].astype(np.float64)
            n_ens = plus.shape[0]
            with np.errstate(divide="ignore", invalid="ignore"):
                fd_ens = (plus - minus) / (2.0 * dk)
                fd = fd_ens.mean(axis=0)
                if n_ens > 1:
                    fd_se = fd_ens.std(axis=0, ddof=1) / math.sqrt(n_ens)
                else:
                    fd_se = np.full(fd.shape, np.nan)
                score = merged["dSdk_mean"][pos].astype(np.float64)
                score_se = merged["dSdk_se"][pos].astype(np.float64)
                denom = np.sqrt(fd_se ** 2 + score_se ** 2)
                use = np.isfinite(denom) & (denom > 0)
                z = np.abs(fd - score)[use] / denom[use]
            if z.size == 0:
                per_point.append({"point_id": point, "dkappa": dk, "max_abs_z": None,
                                  "median_abs_z": None, "frac_abs_z_gt_3": None})
            else:
                per_point.append({
                    "point_id": point,
                    "dkappa": dk,
                    "max_abs_z": float(z.max()),
                    "median_abs_z": float(np.median(z)),
                    "frac_abs_z_gt_3": float((z > 3.0).mean()),
                })
    values = [p["max_abs_z"] for p in per_point if p["max_abs_z"] is not None]
    return {
        "n": n_total,
        "n_with_base_present": len(per_point),
        "per_point": per_point,
        "max_abs_z": max(values) if values else None,
    }


def reference_check(reference_dir: Path, merged: dict, n_shards: int) -> dict:
    """Diagnostic: bit-for-bit comparison of S_mean with old (v1) shards for the same point ids."""
    info: dict = {
        "reference_dir": str(reference_dir),
        "n_reference_shards": 0,
        "n_points_compared": 0,
        "max_abs_dS": None,
        "n_bit_identical": 0,
    }
    ref_rows: dict[int, np.ndarray] = {}
    for k in range(n_shards):
        path = reference_dir / f"shard_{k:02d}.npz"
        if not path.exists():
            continue
        try:
            with np.load(path, allow_pickle=False) as archive:
                pids = np.asarray(archive["point_id"])
                s_mean = np.asarray(archive["S_mean"])
        except Exception as exc:
            info.setdefault("errors", []).append(f"shard {k:02d} unreadable: {exc}")
            continue
        info["n_reference_shards"] += 1
        for i, p in enumerate(pids.tolist()):
            ref_rows[int(p)] = s_mean[i]
    if not ref_rows or "point_id" not in merged:
        return info
    max_abs = 0.0
    for j, p in enumerate(merged["point_id"].tolist()):
        ref = ref_rows.get(int(p))
        if ref is None:
            continue
        row = merged["S_mean"][j]
        if ref.shape != row.shape:
            continue
        info["n_points_compared"] += 1
        if np.array_equal(row, ref):
            info["n_bit_identical"] += 1
        max_abs = max(max_abs, float(np.max(np.abs(row.astype(np.float64) - ref.astype(np.float64)))))
    if info["n_points_compared"]:
        info["max_abs_dS"] = max_abs
    return info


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
    parser.add_argument(
        "--reference-dir",
        default=None,
        help="optional directory of old v1 shards; S_mean is compared bit-for-bit (diagnostic only)",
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
        merged.update(merge_sorted(loaded, REPLICATE, "rep_point_id"))
        merged.update(merge_sorted(loaded, STENCIL, "sten_point_id"))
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

    diag_score = score_check(merged)
    diag_rep = replicate_check(merged)
    diag_sten = stencil_check(merged)
    print(f"replicates: n={diag_rep['n']} z_mean={diag_rep['z_mean']} z_std={diag_rep['z_std']}")
    print(f"stencil: n={diag_sten['n']} with base={diag_sten['n_with_base_present']} "
          f"max_abs_z={diag_sten['max_abs_z']}")
    reference_info = None
    if args.reference_dir is not None:
        reference_info = reference_check(Path(args.reference_dir), merged, args.n_shards)
        print(f"reference_match: compared={reference_info['n_points_compared']} "
              f"bit_identical={reference_info['n_bit_identical']} max_abs_dS={reference_info['max_abs_dS']}")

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
        "output_version": OUTPUT_VERSION,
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
        "score_check": diag_score,
        "replicates": diag_rep,
        "stencil": diag_sten,
        "reference_match": reference_info,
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
