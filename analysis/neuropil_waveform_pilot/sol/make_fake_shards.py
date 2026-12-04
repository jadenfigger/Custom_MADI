#!/usr/bin/env python3
"""Write fake shard_KK.npz / shard_KK.json pairs in the Sol output format.

Test helper for merge_neuropil_pilot.py.  Shard k holds point ids k, k+n, k+2n, ...
(n = n_shards), matching the production layout.  Values are random; nothing here
is physics.

Example:
  python make_fake_shards.py --out-dir /tmp/fake --n-shards 2 --points-per-shard 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

OCC_TIME = 35


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_fake_shards(
    out_dir,
    n_shards: int = 2,
    points_per_shard: int = 3,
    n_columns: int = 12,
    seed: int = 0,
    occ_time: int = OCC_TIME,
) -> list[Path]:
    """Write n_shards fake shard pairs into out_dir and return the npz paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    labels = np.array([f"fake_col_{i:02d}" for i in range(n_columns)])
    encoding_sha = np.array(hashlib.sha256(b"fake-encoding-v0").hexdigest())
    npz_paths: list[Path] = []
    for k in range(n_shards):
        n = points_per_shard
        point_id = k + n_shards * np.arange(n, dtype=np.int64)
        arrays = {
            "point_id": point_id,
            "theta": rng.uniform(0.1, 1.0, size=(n, 5)),
            "S_mean": rng.uniform(0.05, 1.0, size=(n, n_columns)),
            "S_se": rng.uniform(1e-4, 1e-2, size=(n, n_columns)).astype(np.float32),
            "occ_mean": rng.uniform(0.0, 1.0, size=(n, 3, occ_time)).astype(np.float32),
            "occ_se": rng.uniform(1e-3, 1e-2, size=(n, 3, occ_time)).astype(np.float32),
            "k_real": rng.uniform(0.0, 5.0, size=(n, 2)),
            "runtime_s": rng.uniform(10.0, 100.0, size=n),
            "x3d_id": np.array([k], dtype=np.int64),
            "x3d_theta_realised": rng.uniform(0.1, 1.0, size=(1, 5)),
            "x3d_S_mean": rng.uniform(0.05, 1.0, size=(1, n_columns)),
            "x3d_S_se": rng.uniform(1e-4, 1e-2, size=(1, n_columns)),
            "x3d_occ_mean": rng.uniform(0.0, 1.0, size=(1, 3, occ_time)).astype(np.float32),
            "x3d_occ_se": rng.uniform(1e-3, 1e-2, size=(1, 3, occ_time)).astype(np.float32),
            "x3d_meta_json": np.array(json.dumps({"shard": k, "kind": "fake_x3d"})),
            "twin_theta": rng.uniform(0.1, 1.0, size=(1, 5)),
            "twin_S_mean": rng.uniform(0.05, 1.0, size=(1, n_columns)),
            "twin_S_se": rng.uniform(1e-4, 1e-2, size=(1, n_columns)),
            "twin_occ_mean": rng.uniform(0.0, 1.0, size=(1, 3, occ_time)).astype(np.float32),
            "twin_occ_se": rng.uniform(1e-3, 1e-2, size=(1, 3, occ_time)).astype(np.float32),
            "column_labels": labels,
            "encoding_sha256": encoding_sha,
        }
        stem = out_dir / f"shard_{k:02d}"
        npz_path = stem.with_suffix(".npz")
        np.savez_compressed(npz_path, **arrays)
        meta = {
            "shard": k,
            "n_points": n,
            "npz_sha256": _sha256_file(npz_path),
            "runtime_total_s": float(arrays["runtime_s"].sum()),
            "git_hash": "fakehash0000000",
            "device": "cpu",
            "gpu_name": "none",
            "n_ens": 16,
            "n_walkers": 12500,
            "ts_us": 1.0,
        }
        stem.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        npz_paths.append(npz_path)
    return npz_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Write fake Sol neuropil shards for merger tests.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-shards", type=int, default=16)
    parser.add_argument("--points-per-shard", type=int, default=4)
    parser.add_argument("--n-columns", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    paths = write_fake_shards(
        args.out_dir,
        n_shards=args.n_shards,
        points_per_shard=args.points_per_shard,
        n_columns=args.n_columns,
        seed=args.seed,
    )
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
