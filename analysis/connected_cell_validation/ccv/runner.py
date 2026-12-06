"""Task runner for connected-cell validation shards (Role 3, Sol packaging).

    python -m ccv.runner --manifest M --task K --out-dir DIR --device gpu|cpu
                         [--runs id1,id2] [--scale f] [--max-minutes X] [--list]

Each run writes ``DIR/<run_id>.npz`` (arrays + ``meta_json``) and ``DIR/<run_id>.json`` (sidecar), both
via temp file + fsync + ``os.replace``. A run is skipped when its shard validates: sidecar npz_sha256 equals
the file, sidecar manifest_sha256 equals the current manifest, sidecar run_id and scale match.

Exit codes: 0 = every selected run valid at the end; 1 = error (a traceback is printed, the remaining
runs still execute); 2 = stopped by ``--max-minutes`` before every selected run was valid (resubmit to resume).
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import hashlib
import importlib
import importlib.metadata as _md
import json
import os
import re
import socket
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from . import schema as S

# One manifest per phase; preflight and pilot shards are never merged with production (lead amendment A1).
MANIFEST_VERSIONS = {"preflight": "ccv-v1-preflight", "pilot": "ccv-v1-pilot", "production": "ccv-v1-production"}
MANIFEST_VERSION = MANIFEST_VERSIONS["production"]
MANIFEST_PHASE = "production"
EXIT_OK, EXIT_ERROR, EXIT_STOPPED = 0, 1, 2
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
PKG_DIR = Path(__file__).resolve().parent
META_KEY = "meta_json"
SLURM_KEYS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
              "SLURM_JOB_PARTITION", "SLURM_JOB_QOS")


class ManifestError(ValueError):
    pass


# ----------------------------------------------------------------------------- shared helpers
def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def code_sha256(pkg_dir=PKG_DIR) -> str:
    """sha256 over every ``ccv/*.py`` file, sorted by name; CRLF normalised to LF.

    Each file contributes ``relpath NUL len NUL bytes`` so the digest is unambiguous.
    """
    pkg_dir = Path(pkg_dir)
    h = hashlib.sha256()
    for p in sorted(pkg_dir.glob("*.py"), key=lambda q: q.name):
        data = p.read_bytes().replace(b"\r\n", b"\n")
        h.update(f"{pkg_dir.name}/{p.name}".encode("utf-8"))
        h.update(b"\0")
        h.update(str(len(data)).encode("ascii"))
        h.update(b"\0")
        h.update(data)
    return h.hexdigest()


def jsonable(obj):
    """json.dumps default hook for numpy scalars/arrays and paths."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def validate_manifest(m) -> None:
    if not isinstance(m, dict):
        raise ManifestError("manifest is not a JSON object")
    phase = m.get("phase")
    if phase not in MANIFEST_VERSIONS:
        raise ManifestError(f"phase {phase!r} not in {sorted(MANIFEST_VERSIONS)}")
    if m.get("manifest_version") != MANIFEST_VERSIONS[phase]:
        raise ManifestError(f"manifest_version {m.get('manifest_version')!r} != {MANIFEST_VERSIONS[phase]!r}")
    if m.get("schema_version") != S.SCHEMA_VERSION:
        raise ManifestError(f"schema_version {m.get('schema_version')!r} != {S.SCHEMA_VERSION}")
    n_tasks = m.get("n_tasks")
    if not _is_int(n_tasks) or n_tasks < 1:
        raise ManifestError("n_tasks must be a positive int")
    runs = m.get("runs")
    if not isinstance(runs, list):
        raise ManifestError("runs must be a list")
    seen = set()
    for r in runs:
        if not isinstance(r, dict):
            raise ManifestError("run entry is not an object")
        rid = r.get("run_id")
        if not isinstance(rid, str) or not RUN_ID_RE.match(rid):
            raise ManifestError(f"bad run_id {rid!r}")
        if rid in seen:
            raise ManifestError(f"duplicate run_id {rid!r}")
        seen.add(rid)
        if not _is_int(r.get("task")) or not (0 <= r["task"] < n_tasks):
            raise ManifestError(f"{rid}: task {r.get('task')!r} outside 0..{n_tasks - 1}")
        if r.get("kind") not in S.SCHEMA:
            raise ManifestError(f"{rid}: unknown kind {r.get('kind')!r}")
        if not _is_int(r.get("n_batches")) or r["n_batches"] < 1:
            raise ManifestError(f"{rid}: n_batches must be a positive int")


def load_manifest(path):
    """Return ``(manifest_dict, sha256_of_file_bytes)``. Raises ManifestError / ValueError."""
    raw = Path(path).read_bytes()
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ManifestError(f"manifest is not valid JSON: {e}") from e
    validate_manifest(manifest)
    return manifest, sha256_bytes(raw)


def expected_spec(kind: str, nb: int) -> dict:
    """{name: (np.dtype, shape)} from ``schema.SCHEMA[kind]`` with ``nb`` substituted."""
    out = {}
    for name, (dt, shape) in S.SCHEMA[kind].items():
        out[name] = (np.dtype(dt), tuple(int(nb) if d == "nb" else int(d) for d in shape))
    return out


def check_arrays(kind: str, nb: int, arrays: dict) -> list:
    """Return a list of human-readable schema violations (empty list = valid)."""
    errs = []
    spec = expected_spec(kind, nb)
    keys = set(arrays)
    if keys != set(spec):
        errs.append(f"array keys mismatch: missing={sorted(set(spec) - keys)} "
                    f"extra={sorted(keys - set(spec))}")
    for name in sorted(set(spec) & keys):
        dt, shp = spec[name]
        a = arrays[name]
        if not isinstance(a, np.ndarray):
            errs.append(f"{name}: not an ndarray ({type(a).__name__})")
            continue
        if a.dtype != dt:
            errs.append(f"{name}: dtype {a.dtype} != {dt}")
        if a.shape != shp:
            errs.append(f"{name}: shape {a.shape} != {shp}")
            continue
        if a.dtype.kind in "fiu" and a.size and not bool(np.all(np.isfinite(a))):
            n_bad = int(np.count_nonzero(~np.isfinite(a)))
            errs.append(f"{name}: {n_bad} non-finite values")
    return errs


def _same_scale(a, b) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def shard_problem(out_dir, run: dict, manifest_sha: str, scale: float):
    """None if ``out_dir`` holds a valid shard for ``run``; otherwise a reason string."""
    rid = run["run_id"]
    npz = Path(out_dir) / f"{rid}.npz"
    side_path = Path(out_dir) / f"{rid}.json"
    if not npz.is_file():
        return "npz missing"
    if not side_path.is_file():
        return "sidecar missing"
    try:
        side = json.loads(side_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return f"sidecar unreadable: {e}"
    if not isinstance(side, dict):
        return "sidecar is not an object"
    if side.get("run_id") != rid:
        return "sidecar run_id mismatch"
    if side.get("npz_sha256") != sha256_file(npz):
        return "npz sha256 mismatch"
    if side.get("manifest_sha256") != manifest_sha:
        return "manifest sha256 mismatch"
    if not _same_scale(side.get("scale"), scale):
        return f"scale mismatch (sidecar {side.get('scale')!r}, requested {scale!r})"
    return None


def remove_stale_tmp(out_dir, rid: str) -> list:
    removed = []
    for pattern in (f"{rid}.npz.tmp*", f"{rid}.json.tmp*"):
        for p in Path(out_dir).glob(pattern):
            if p.is_file():
                p.unlink()
                removed.append(p.name)
    return removed


def _pkg_version(name: str):
    try:
        return _md.version(name)
    except _md.PackageNotFoundError:
        return None


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, indent=2, sort_keys=True, default=jsonable)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


# ----------------------------------------------------------------------------- one run
def run_one(run: dict, *, manifest_sha: str, manifest_version: str, out_dir: Path, device: str,
            scale: float, code_sha: str, log=print) -> dict:
    """Simulate one run and write its shard atomically. Returns the sidecar dict."""
    rid = run["run_id"]
    kind = run["kind"]
    nb = int(run["n_batches"])
    t0 = time.perf_counter()
    started = utc_now()

    sim = importlib.import_module("ccv.simulate")  # lazy: tests monkeypatch sim.simulate_run
    arrays, info = sim.simulate_run(copy.deepcopy(run), device, scale=scale, log=log)
    if not isinstance(info, dict):
        raise TypeError(f"{rid}: simulate_run returned info of type {type(info).__name__}")
    problems = check_arrays(kind, nb, arrays)
    if problems:
        raise ValueError(f"{rid}: schema violations: " + "; ".join(problems))

    meta = {"run": run, "info": info, "manifest_sha256": manifest_sha, "code_sha256": code_sha,
            "schema_version": S.SCHEMA_VERSION, "scale": float(scale)}
    payload = dict(arrays)
    payload[META_KEY] = np.array(json.dumps(meta, sort_keys=True, default=jsonable))

    npz_final = Path(out_dir) / f"{rid}.npz"
    npz_tmp = Path(out_dir) / f"{rid}.npz.tmp.{os.getpid()}"
    try:
        with open(npz_tmp, "wb") as f:
            np.savez(f, **payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(npz_tmp, npz_final)
    except BaseException:
        if npz_tmp.exists():
            npz_tmp.unlink()
        raise

    elapsed = time.perf_counter() - t0
    ws = info.get("walker_steps")
    rate = float(ws) / elapsed if (ws is not None and elapsed > 0) else None
    side = {
        "run_id": rid,
        "kind": kind,
        "manifest_sha256": manifest_sha,
        "manifest_version": manifest_version,
        "code_sha256": code_sha,
        "schema_version": S.SCHEMA_VERSION,
        "scale": float(scale),
        "npz_sha256": sha256_file(npz_final),
        "npz_bytes": npz_final.stat().st_size,
        "started_utc": started,
        "finished_utc": utc_now(),
        "elapsed_s": elapsed,
        "walker_steps": ws,
        "walker_steps_per_s": rate,
        "host": socket.gethostname(),
        "device": device,
        "gpu_name": info.get("gpu_name"),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "numba": _pkg_version("numba"),
    }
    for k in SLURM_KEYS:
        if k in os.environ:
            side[k] = os.environ[k]
    _write_json_atomic(Path(out_dir) / f"{rid}.json", side)
    return side


# ----------------------------------------------------------------------------- CLI
def select_runs(manifest: dict, task: int, runs_arg):
    by_id = {r["run_id"]: r for r in manifest["runs"]}
    if runs_arg:
        ids = [s.strip() for s in runs_arg.split(",") if s.strip()]
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            return [], f"--runs not in manifest: {unknown}"
        selected, seen = [], set()
        for i in ids:
            if i not in seen:
                seen.add(i)
                selected.append(by_id[i])
        return selected, None
    return [r for r in manifest["runs"] if r["task"] == task], None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m ccv.runner", description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", choices=["gpu", "cpu"], default=None)
    ap.add_argument("--runs", default=None, help="comma-separated run_ids (must be in the manifest)")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--list", action="store_true")
    return ap


def main(argv=None) -> int:
    t_start = time.monotonic()
    args = build_parser().parse_args(argv)
    try:
        manifest, msha = load_manifest(args.manifest)
    except Exception:
        traceback.print_exc()
        return EXIT_ERROR
    selected, err = select_runs(manifest, args.task, args.runs)
    if err:
        print(err, file=sys.stderr, flush=True)
        return EXIT_ERROR
    if args.list:
        for r in selected:
            print(f"{r['run_id']}\t{r['kind']}\ttask={r['task']}", flush=True)
        return EXIT_OK
    if not args.out_dir or not args.device:
        print("--out-dir and --device are required to run", file=sys.stderr, flush=True)
        return EXIT_ERROR
    if not selected:
        print(f"no runs for task {args.task} in manifest", file=sys.stderr, flush=True)
        return EXIT_ERROR
    if not (np.isfinite(args.scale) and args.scale > 0):
        print(f"--scale must be a positive finite number, got {args.scale}", file=sys.stderr, flush=True)
        return EXIT_ERROR

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    code_sha = code_sha256()
    version = manifest["manifest_version"]
    n_errors = 0
    n_skip = 0
    n_done = 0
    stopped = False

    for run in selected:
        rid = run["run_id"]
        removed = remove_stale_tmp(out_dir, rid)
        for name in removed:
            print(f"removed stale temp file {name}", flush=True)
        if shard_problem(out_dir, run, msha, args.scale) is None:
            print(f"SKIP {rid}: valid shard present", flush=True)
            n_skip += 1
            continue
        if args.max_minutes is not None and (time.monotonic() - t_start) / 60.0 >= args.max_minutes:
            print(f"STOP: --max-minutes {args.max_minutes:g} reached before {rid}; "
                  f"resubmit to resume", flush=True)
            stopped = True
            break
        try:
            side = run_one(run, manifest_sha=msha, manifest_version=version, out_dir=out_dir,
                           device=args.device, scale=args.scale, code_sha=code_sha,
                           log=lambda *a, **k: print(*a, flush=True, **k))
        except Exception:
            n_errors += 1
            print(f"ERROR {rid}", flush=True)
            traceback.print_exc()
            continue
        n_done += 1
        rate = side["walker_steps_per_s"]
        rate_s = f"{rate:.3e} walker-steps/s" if rate is not None else "n/a walker-steps/s"
        print(f"DONE {rid} kind={run['kind']} elapsed={side['elapsed_s']:.1f}s {rate_s}", flush=True)

    invalid = [r["run_id"] for r in selected if shard_problem(out_dir, r, msha, args.scale) is not None]
    print(f"summary task={args.task} selected={len(selected)} done={n_done} skipped={n_skip} "
          f"errors={n_errors} invalid_at_end={len(invalid)}", flush=True)
    if invalid:
        print(f"invalid or missing at end: {invalid}", flush=True)
    if n_errors:
        return EXIT_ERROR
    if stopped:
        return EXIT_STOPPED
    if invalid:
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
