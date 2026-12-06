"""Strict merger for connected-cell shards (Role 3).

    python -m ccv.merge --manifest M --shard-dir DIR --out FILE [--qc QC_JSON] [--allow-incomplete]

Rejects: missing runs (unless --allow-incomplete), unknown or partial shards, duplicate run claims in
meta_json, sidecar/npz sha256 or size mismatches, manifest sha256 mismatch, run dict != manifest run,
inconsistent code_sha256 / schema_version, scale != 1 (unless --allow-incomplete), schema violations
(keys, dtype, shape, non-finite), nonzero zero-invariants, locality diverged > enc_count, and repeated
batch_seed values across the whole merge.

Output: one npz with arrays ``<run_id>__<name>`` (and ``<run_id>__meta_json``) plus ``manifest_json`` and ``qc_json`` (the QC dict as it
stood before the merged file was hashed; the sha256 of the merged file is in the external QC json).
Written atomically. On any error nothing is written to --out; the QC json (if requested) is still written.
Exit 0 on success (complete may be false with --allow-incomplete), 1 on any error.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

from . import schema as S
from .runner import (META_KEY, check_arrays, jsonable, load_manifest, sha256_file)


def _new_report(args, msha) -> dict:
    return {
        "manifest": str(args.manifest),
        "manifest_sha256": msha,
        "shard_dir": str(args.shard_dir),
        "allow_incomplete": bool(args.allow_incomplete),
        "schema_version": S.SCHEMA_VERSION,
        "code_sha256": None,
        "complete": False,
        "n_expected": None,
        "n_merged": 0,
        "missing_runs": [],
        "unknown_files": [],
        "errors": [],
        "warnings": [],
        "runs": {},
        "merged_file": None,
        "merged_sha256": None,
    }


def _zero_invariant_errors(rid: str, kind: str, arrays: dict) -> list:
    errs = []
    for name, key in S.ZERO_INVARIANTS.get(kind, []):
        a = arrays[name]
        if key is None:
            bad = int(np.count_nonzero(a))
            if bad:
                errs.append(f"{rid}: {name} has {bad} nonzero entries (must be 0)")
        else:
            idx = S.CELL_COUNTERS.index(key)
            col = a[:, idx]
            bad = int(np.count_nonzero(col))
            if bad:
                errs.append(f"{rid}: {name}[{key}] nonzero in {bad} batches (sum {int(col.sum())}, must be 0)")
    return errs


def _physical_errors(rid: str, run: dict, kind: str, arrays: dict, scale: float) -> list:
    """Lead amendment A9 (audit m2): a shard must be the run it claims, physically.
    n_walkers = expected walkers; batch_seed = schema.batch_seed(seed, b); every walker made n_steps proposals;
    lattice steps add up; powder signals lie in [-1, 1]."""
    errs = []
    if not np.isfinite(scale) or scale <= 0:
        return errs
    nb = int(run["n_batches"])
    n_exp = S.expected_walkers(run["walkers_per_batch"], scale)
    nw = arrays["n_walkers"]
    if not np.all(nw == n_exp):
        errs.append(f"{rid}: n_walkers {sorted(set(nw.tolist()))} != expected {n_exp}")
    want = np.array([S.batch_seed(run["seed"], b) for b in range(nb)], dtype=np.int64)
    if not np.array_equal(arrays["batch_seed"], want):
        errs.append(f"{rid}: batch_seed values are not those of run seed {run['seed']}")
    steps = S.n_steps(run["ts_us"])
    pidx = S.CELL_COUNTERS.index("proposals")
    for name in ("counters", "counters_A", "counters_B"):
        if name in arrays and kind != "lattice":
            if not np.array_equal(arrays[name][:, pidx], nw * steps):
                errs.append(f"{rid}: {name}[proposals] != n_walkers x {steps} steps")
    if kind == "lattice":
        T = arrays["lattice_tallies"]
        ti = {k: i for i, k in enumerate(S.LATTICE_TALLIES)}
        if not np.array_equal(T[:, ti["proposals"]], nw * steps):
            errs.append(f"{rid}: lattice proposals != n_walkers x {steps}")
        if not np.array_equal(T[:, ti["steps_inside"]] + T[:, ti["steps_outside"]], nw * steps):
            errs.append(f"{rid}: lattice steps_inside + steps_outside != n_walkers x {steps}")
        if np.any(T[:, ti["n_start_inside"]] > nw) or np.any(T < 0):
            errs.append(f"{rid}: lattice tallies out of range")
    for name in [k for k in arrays if k.startswith("S_powder")]:
        if np.any(np.abs(arrays[name]) > 1.0 + 1e-12):
            errs.append(f"{rid}: {name} outside [-1, 1]")
    return errs


def _check_run(run: dict, npz_path: Path, json_path: Path, manifest_sha: str, manifest_version: str,
               allow_incomplete: bool):
    """Return (errors, sidecar, arrays). ``arrays`` is None unless the npz loaded."""
    rid, kind, nb = run["run_id"], run["kind"], int(run["n_batches"])
    errs = []
    try:
        side = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"{rid}: sidecar unreadable: {e}"], None, None
    if not isinstance(side, dict):
        return [f"{rid}: sidecar is not an object"], None, None

    actual = sha256_file(npz_path)
    if side.get("npz_sha256") != actual:
        errs.append(f"{rid}: npz sha256 mismatch (sidecar {side.get('npz_sha256')}, file {actual})")
    if side.get("npz_bytes") != npz_path.stat().st_size:
        errs.append(f"{rid}: npz size {npz_path.stat().st_size} != sidecar npz_bytes {side.get('npz_bytes')}")
    if side.get("manifest_sha256") != manifest_sha:
        errs.append(f"{rid}: sidecar manifest_sha256 does not match the manifest")
    if side.get("run_id") != rid:
        errs.append(f"{rid}: sidecar run_id is {side.get('run_id')!r}")
    if side.get("kind") != kind:
        errs.append(f"{rid}: sidecar kind {side.get('kind')!r} != manifest kind {kind!r}")
    if side.get("manifest_version") != manifest_version:
        errs.append(f"{rid}: sidecar manifest_version {side.get('manifest_version')!r} mismatch")
    if side.get("schema_version") != S.SCHEMA_VERSION:
        errs.append(f"{rid}: sidecar schema_version {side.get('schema_version')!r} != {S.SCHEMA_VERSION}")

    scale = side.get("scale")
    try:
        scale_f = float(scale)
    except (TypeError, ValueError):
        scale_f = float("nan")
    if not np.isfinite(scale_f) or scale_f <= 0:
        errs.append(f"{rid}: sidecar scale {scale!r} invalid")
    elif scale_f != 1.0 and not allow_incomplete:
        errs.append(f"{rid}: scale {scale_f} != 1.0 (use --allow-incomplete to merge reduced-scale shards)")

    try:
        with np.load(npz_path, allow_pickle=False) as z:
            meta = json.loads(str(z[META_KEY][()]))
            arrays = {k: z[k] for k in z.files if k != META_KEY}
    except Exception as e:  # corrupt zip, bad json, missing meta
        errs.append(f"{rid}: npz unreadable: {e}")
        return errs, side, None

    if not isinstance(meta, dict):
        errs.append(f"{rid}: meta_json is not an object")
        return errs, side, None
    if meta.get("run") != run:
        errs.append(f"{rid}: meta_json run dict differs from the manifest run")
    if meta.get("manifest_sha256") != manifest_sha:
        errs.append(f"{rid}: meta_json manifest_sha256 does not match the manifest")
    if meta.get("code_sha256") != side.get("code_sha256"):
        errs.append(f"{rid}: code_sha256 differs between npz meta and sidecar")
    if meta.get("schema_version") != S.SCHEMA_VERSION:
        errs.append(f"{rid}: meta_json schema_version {meta.get('schema_version')!r} mismatch")
    if meta.get("scale") != side.get("scale"):
        errs.append(f"{rid}: scale differs between npz meta ({meta.get('scale')!r}) and sidecar")

    shape_errs = check_arrays(kind, nb, arrays)
    errs.extend(f"{rid}: {m}" for m in shape_errs)
    if not shape_errs:
        errs.extend(_zero_invariant_errors(rid, kind, arrays))
        errs.extend(_physical_errors(rid, run, kind, arrays, scale_f))
        if kind == "locality_pair":
            enc, div = arrays["enc_count"], arrays["diverged"]
            if (enc < 0).any() or (div < 0).any():
                errs.append(f"{rid}: negative enc_count or diverged")
            n_bad = int(np.count_nonzero(div > enc))
            if n_bad:
                errs.append(f"{rid}: diverged > enc_count in {n_bad} (batch, pair) entries")
    return errs, side, arrays


def _counter_sums(arrays: dict) -> dict:
    out = {}
    for name in ("counters", "counters_A", "counters_B"):
        if name in arrays:
            sums = arrays[name].sum(axis=0)
            out[name] = {k: int(sums[i]) for i, k in enumerate(S.CELL_COUNTERS)}
    return out


def _write_atomic(path: Path, writer) -> None:
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def _finish(rep: dict, qc_path, code: int) -> int:
    rep["exit_code"] = code
    if qc_path:
        qc = Path(qc_path)
        qc.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(qc, lambda f: f.write((json.dumps(rep, indent=2, sort_keys=True, default=jsonable)
                                              + "\n").encode("utf-8")))
    for e in rep["errors"]:
        print(f"ERROR {e}", file=sys.stderr, flush=True)
    for w in rep["warnings"]:
        print(f"WARNING {w}", flush=True)
    status = "OK" if code == 0 else "FAILED"
    print(f"merge {status}: merged={rep['n_merged']}/{rep['n_expected']} missing={len(rep['missing_runs'])} "
          f"errors={len(rep['errors'])} complete={rep['complete']}", flush=True)
    if rep["merged_file"]:
        print(f"merged file: {rep['merged_file']}  sha256={rep['merged_sha256']}", flush=True)
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ccv.merge", description="strict shard merger")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--shard-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--qc", default=None)
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args(argv)

    rep = _new_report(args, None)

    def err(msg: str) -> None:
        rep["errors"].append(msg)

    try:
        manifest, msha = load_manifest(args.manifest)
    except Exception as e:
        rep["errors"].append(f"manifest: {e}")
        return _finish(rep, args.qc, 1)
    rep["manifest_sha256"] = msha
    manifest_version = manifest["manifest_version"]
    rep["phase"] = manifest["phase"]
    manifest_text = Path(args.manifest).read_bytes().decode("utf-8")
    runs = manifest["runs"]
    by_id = {r["run_id"]: r for r in runs}
    rep["n_expected"] = len(runs)

    try:
        shard = Path(args.shard_dir)
        if not shard.is_dir():
            err(f"shard dir does not exist: {shard}")
            return _finish(rep, args.qc, 1)

        npz_paths = {p.stem: p for p in shard.glob("*.npz") if p.is_file()}
        json_paths = {p.stem: p for p in shard.glob("*.json") if p.is_file()}
        for stem in sorted((set(npz_paths) | set(json_paths)) - set(by_id)):
            rep["unknown_files"].append(stem)
            err(f"unknown shard run_id {stem!r} (not in manifest)")
        for p in sorted(shard.iterdir()):
            if p.is_file() and p.suffix not in (".npz", ".json"):
                rep["warnings"].append(f"ignored file {p.name}")

        # Pass 1: every npz must claim exactly the run_id of its own file name, and no run_id twice.
        claims = collections.defaultdict(list)
        for stem, p in sorted(npz_paths.items()):
            try:
                with np.load(p, allow_pickle=False) as z:
                    claimed = json.loads(str(z[META_KEY][()]))["run"]["run_id"]
            except Exception as e:
                err(f"{stem}.npz: cannot read meta_json: {e}")
                continue
            claims[claimed].append(stem)
            if claimed != stem:
                err(f"{stem}.npz claims run_id {claimed!r} in meta_json")
        for rid, stems in sorted(claims.items(), key=lambda kv: str(kv[0])):
            if len(stems) > 1:
                err(f"duplicate claim for run_id {rid!r} by files {sorted(stems)}")

        # Pass 2: full checks per manifest run.
        loaded = {}
        for run in runs:
            rid, kind = run["run_id"], run["kind"]
            rep["runs"][rid] = {"kind": kind, "ok": False}
            has_npz, has_json = rid in npz_paths, rid in json_paths
            if not has_npz and not has_json:
                rep["missing_runs"].append(rid)
                if not args.allow_incomplete:
                    err(f"missing shard for run {rid}")
                continue
            if not (has_npz and has_json):
                err(f"{rid}: incomplete shard (npz={has_npz}, json={has_json})")
                continue
            errs, side, arrays = _check_run(run, npz_paths[rid], json_paths[rid], msha, manifest_version,
                                            args.allow_incomplete)
            if errs:
                rep["errors"].extend(errs)
                continue
            loaded[rid] = (run, side, arrays)
            rep["runs"][rid].update({
                "ok": True,
                "n_batches": int(run["n_batches"]),
                "scale": float(side["scale"]),
                "npz_bytes": side["npz_bytes"],
                "npz_sha256": side["npz_sha256"],
                "walker_steps": side.get("walker_steps"),
                "elapsed_s": side.get("elapsed_s"),
                "host": side.get("host"),
                "device": side.get("device"),
                "gpu_name": side.get("gpu_name"),
                "counters_sum": _counter_sums(arrays),
            })

        if not loaded:
            err("no valid shards loaded")

        # Cross-run checks on the loaded set.
        codes = {}
        for rid, (run, side, _) in loaded.items():
            codes.setdefault(side["code_sha256"], []).append(rid)
        if len(codes) > 1:
            err(f"code_sha256 inconsistent across shards: {({k: v[:3] for k, v in codes.items()})}")
        elif codes:
            rep["code_sha256"] = next(iter(codes))

        seeds = {}
        for rid, (_, _, arrays) in loaded.items():
            for i, s in enumerate(arrays["batch_seed"].tolist()):
                seeds.setdefault(s, []).append(f"{rid}[{i}]")
        dups = {s: v for s, v in seeds.items() if len(v) > 1}
        if dups:
            sample = list(dups.items())[:5]
            err(f"{len(dups)} batch_seed values repeat across the merge, e.g. {sample}")

        scales_ok = all(float(side["scale"]) == 1.0 for _, side, _ in loaded.values())
        complete = (not rep["missing_runs"]) and scales_ok and not rep["errors"]
        rep["complete"] = bool(complete)
        rep["n_merged"] = len(loaded)

        if rep["errors"]:
            return _finish(rep, args.qc, 1)

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {}
        for rid in (r["run_id"] for r in runs if r["run_id"] in loaded):
            for name, a in loaded[rid][2].items():
                payload[f"{rid}__{name}"] = a
            # lead amendment A6: carry the shard's meta (geometry ground truth, timings) into the merge
            with np.load(shard / f"{rid}.npz", allow_pickle=False) as z:
                payload[f"{rid}__{META_KEY}"] = np.array(str(z[META_KEY][()]))
        payload["manifest_json"] = np.array(manifest_text)
        payload["qc_json"] = np.array(json.dumps(rep, sort_keys=True, default=jsonable))
        _write_atomic(out, lambda f: np.savez(f, **payload))
        rep["merged_file"] = str(out.resolve())
        rep["merged_sha256"] = sha256_file(out)
        return _finish(rep, args.qc, 0)
    except Exception:
        rep["errors"].append("unexpected exception:\n" + traceback.format_exc())
        return _finish(rep, args.qc, 1)


if __name__ == "__main__":
    sys.exit(main())
