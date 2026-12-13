"""Shared utilities: paths, atomic IO, hashing, seeds."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "config.json"


def load_config(path: Path | None = None) -> dict:
    with open(path or CONFIG_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hash(paths: list[Path]) -> str:
    """Deterministic hash over sorted relative paths and contents."""
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda q: str(q.relative_to(ROOT)).replace("\\", "/")):
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        h.update(rel.encode())
        h.update(b"\0")
        h.update(sha256_file(p).encode())
        h.update(b"\n")
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return sha256_bytes(data)


def atomic_write_json(path: Path, obj) -> str:
    return atomic_write_bytes(path, json.dumps(obj, indent=2, sort_keys=True, default=_json_default).encode())


def atomic_write_text(path: Path, text: str) -> str:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_npz(path: Path, **arrays) -> str:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return atomic_write_bytes(path, buf.getvalue())


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def draw_rng(root_seed: int, stage: int, case_index: int, draw: int) -> np.random.Generator:
    ss = np.random.SeedSequence(root_seed, spawn_key=(int(stage), int(case_index), int(draw)))
    return np.random.Generator(np.random.PCG64(ss))


def draw_normals(root_seed: int, stage: int, case_index: int, draws, shape) -> np.ndarray:
    """Independent standard normal blocks per draw, keyed only by (stage, case, draw)."""
    out = np.empty((len(draws),) + tuple(shape))
    for n, d in enumerate(draws):
        out[n] = draw_rng(root_seed, stage, case_index, d).standard_normal(shape)
    return out
