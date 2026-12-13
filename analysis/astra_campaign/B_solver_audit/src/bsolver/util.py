"""Deterministic utilities: atomic I/O, SHA-256 manifests, SeedSequence streams, environment lock."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(paths: Sequence[Path], base_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(paths, key=lambda x: x.as_posix()):
        if p.is_file():
            rel = p.relative_to(base_dir).as_posix()
            out[rel] = sha256_file(p)
    return out


def combined_manifest_sha256(file_hashes: dict[str, str]) -> str:
    lines = [f"{k}:{file_hashes[k]}" for k in sorted(file_hashes.keys())]
    return sha256_bytes("\n".join(lines).encode("utf-8"))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    atomic_write_text(path, text)


def atomic_write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(fieldnames), lineterminator="\n")
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def atomic_write_npz(path: Path, compressed: bool = True, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".npz")
    os.close(fd)
    try:
        if compressed:
            np.savez_compressed(tmp_name, **arrays)
        else:
            np.savez(tmp_name, **arrays)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def seed_words_from_key(*parts: Any) -> list[int]:
    canonical = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(canonical.encode("utf-8")).digest()
    return [int(w) for w in np.frombuffer(digest, dtype="<u4")]


def rng_from_key(*parts: Any) -> np.random.Generator:
    words = seed_words_from_key(*parts)
    ss = np.random.SeedSequence(words)
    return np.random.Generator(np.random.PCG64(ss))


def load_config(project_root: Path) -> dict[str, Any]:
    cfg_path = project_root / "config" / "config.json"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def capture_environment(project_root: Path) -> dict[str, Any]:
    import matplotlib
    import scipy

    opt_pkgs = {}
    for name in ("numpy", "scipy", "matplotlib", "pytest", "psutil", "numba", "joblib"):
        try:
            m = __import__(name)
            opt_pkgs[name] = getattr(m, "__version__", "installed")
        except ImportError:
            opt_pkgs[name] = None

    thread_env = {
        k: os.environ.get(k)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    }

    env_info = {
        "captured_at_utc": utc_now_iso(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "packages": opt_pkgs,
        "numpy_blas_opt_info": str(getattr(np.__config__, "show", lambda *a, **k: "")(mode="dicts") if hasattr(np.__config__, "show") else ""),
        "thread_env": thread_env,
    }
    env_dir = project_root / "environment"
    atomic_write_json(env_dir / "environment.json", env_info)

    # Also write deterministic lock file of core scientific dependencies + pip freeze snapshot if available
    req_lines = [
        f"# Locked scientific runtime captured {env_info['captured_at_utc']}",
        f"# Python {platform.python_version()} ({platform.machine()})",
    ]
    for pkg in ("numpy", "scipy", "matplotlib", "psutil", "pytest"):
        if opt_pkgs.get(pkg):
            req_lines.append(f"{pkg}=={opt_pkgs[pkg]}")
    atomic_write_text(env_dir / "requirements.lock.txt", "\n".join(req_lines) + "\n")

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            atomic_write_text(env_dir / "pip_freeze.txt", proc.stdout)
    except Exception:
        pass

    return env_info


def iter_project_code_files(project_root: Path) -> Iterable[Path]:
    yield project_root / "cli.py"
    for p in sorted((project_root / "src").rglob("*.py")):
        yield p
    for p in sorted((project_root / "tests").rglob("*.py")):
        yield p
