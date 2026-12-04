"""Run one shard of the exchanging-neuropil pilot (SPEC section 6).

python -m analysis.neuropil_waveform_pilot.sim.run_shard --shard K --n-shards 16 --out-dir DIR
    [--n-ens 16] [--n-walkers 12500] [--ts-us 1.0] [--device gpu|cpu] [--points-limit N]
    [--x3d-n-walkers N] [--skip-x3d] [--axis-mode fresh|memory]

Each point is checkpointed to DIR/shard_KK_parts/<tag>.npz as soon as it finishes, keyed by a hash of the run
configuration, so a timed-out Slurm task resubmitted with the same arguments resumes where it stopped.
Occupancy class order everywhere: (ECS, SOMA, NEURITE).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from analysis.neuropil_waveform_pilot.sim import manifest as M
from analysis.neuropil_waveform_pilot.sim import walker_neuropil as wn
from analysis.neuropil_waveform_pilot.sim.waveforms import EncodingSet

PILOT = Path(__file__).resolve().parents[1]
ENC_PATH = PILOT / "sim" / "encodings" / "encodings.npz"
SEED_POINT, SEED_X3D, SEED_TWIN = 0, 100000, 200000


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=PILOT,
                              timeout=20).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def gpu_name(device: str) -> str:
    if device != "gpu":
        return "cpu"
    from numba import cuda
    n = cuda.get_current_device().name
    return n.decode() if isinstance(n, bytes) else str(n)


def point_seed(offset: int, pid: int) -> int:
    return M.SEED * 1_000_000 + offset + int(pid)


def _save_part(path: Path, arrays: dict):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def _occ_f4(a):
    return np.asarray(a, dtype=np.float32)


def run_bh(theta, enc, args, seed):
    r = wn.run_point(theta, enc, args.n_ens, args.n_walkers, seed, ts=args.ts_us * 1e-3, device=args.device,
                     axis_mode=args.axis_mode, T_max_ms=wn.N_STRIDES * wn.H_STRIDE, full_duration=True,
                     max_threads=args.max_threads)
    return dict(S_mean=np.asarray(r["S_mean"], np.float64), S_se=np.asarray(r["S_se"], np.float32),
                occ_mean=_occ_f4(r["occ_mean"]), occ_se=_occ_f4(r["occ_se"]),
                k_real=np.asarray(r["k_real"], np.float64) * 1.0, runtime_s=np.float64(r["runtime_s"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--n-shards", type=int, default=M.N_SHARDS)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-ens", type=int, default=16)
    ap.add_argument("--n-walkers", type=int, default=12500)
    ap.add_argument("--x3d-n-walkers", type=int, default=None)
    ap.add_argument("--ts-us", type=float, default=1.0)
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--points-limit", type=int, default=None)
    ap.add_argument("--skip-x3d", action="store_true")
    ap.add_argument("--axis-mode", choices=["fresh", "memory"], default="fresh")
    ap.add_argument("--max-threads", type=int, default=200000)
    ap.add_argument("--encodings", default=str(ENC_PATH))
    args = ap.parse_args(argv)
    if args.n_shards != M.N_SHARDS:
        raise SystemExit(f"manifest is partitioned into {M.N_SHARDS} shards; got --n-shards {args.n_shards}")
    k = args.shard
    t0 = time.time()
    out = Path(args.out_dir)
    parts = out / f"shard_{k:02d}_parts"
    parts.mkdir(parents=True, exist_ok=True)

    enc = EncodingSet.from_npz(args.encodings)
    enc_sha = sha256_file(args.encodings)
    labels = np.array([c.get("label", f"col{i}") for i, c in enumerate(enc.columns)], dtype="U96")
    if len(labels) != enc.n_cols:
        raise SystemExit("encoding metadata/column count mismatch")
    man = M.build_manifest()
    ids = M.shard_points(k)
    if args.points_limit is not None:
        ids = ids[: args.points_limit]
    cfg = dict(n_ens=args.n_ens, n_walkers=args.n_walkers, ts_us=args.ts_us, axis_mode=args.axis_mode,
               enc=enc_sha, seed=M.SEED, n_strides=wn.N_STRIDES)
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    dev = gpu_name(args.device)
    print(f"[shard {k}] {len(ids)} points, device={dev}, cfg={cfg_hash}, C={enc.n_cols}", flush=True)

    rows = []
    for j, pid in enumerate(ids):
        part = parts / f"p{pid:04d}_{cfg_hash}.npz"
        if part.exists():
            z = np.load(part)
            rows.append({key: z[key] for key in z.files})
            print(f"[shard {k}] point {pid} resumed from checkpoint", flush=True)
            continue
        theta = man["theta"][pid]
        res = run_bh(theta, enc, args, point_seed(SEED_POINT, pid))
        res["point_id"] = np.int64(pid)
        res["theta"] = np.asarray(theta, np.float64)
        _save_part(part, res)
        rows.append(res)
        el = time.time() - t0
        steps = args.n_ens * args.n_walkers * wn.N_STRIDES * round(wn.H_STRIDE / (args.ts_us * 1e-3))
        rate = steps / max(float(res["runtime_s"]), 1e-9)
        left = (len(ids) - j - 1) * el / (j + 1)
        print(f"[shard {k}] {j + 1}/{len(ids)} point {pid} ({man['label'][pid]}) {res['runtime_s']:.1f} s "
              f"({rate / 1e6:.0f} Msteps/s); elapsed {el / 60:.1f} min, ~{left / 60:.0f} min left for BH points; "
              f"S(b_last)={res['S_mean'][-1]:.4f}", flush=True)

    arrays = {
        "point_id": np.array([r["point_id"] for r in rows], np.int64),
        "theta": np.stack([r["theta"] for r in rows]),
        "S_mean": np.stack([r["S_mean"] for r in rows]).astype(np.float64),
        "S_se": np.stack([r["S_se"] for r in rows]).astype(np.float32),
        "occ_mean": np.stack([r["occ_mean"] for r in rows]).astype(np.float32),
        "occ_se": np.stack([r["occ_se"] for r in rows]).astype(np.float32),
        "k_real": np.stack([r["k_real"] for r in rows]).astype(np.float64),
        "runtime_s": np.array([float(r["runtime_s"]) for r in rows], np.float64),
        "column_labels": labels,
        "encoding_sha256": np.array(enc_sha),
    }

    x3d_meta = {}
    if not args.skip_x3d:
        from analysis.neuropil_waveform_pilot.sim import explicit_3d_crosscheck as X
        x3 = man["x3d"][k]
        x3_theta = np.asarray(x3["theta"], np.float64)
        nwx = args.x3d_n_walkers or args.n_walkers
        part = parts / f"x3d_{k:02d}_{cfg_hash}_{nwx}.npz"
        if part.exists():
            z = np.load(part)
            xr = {key: z[key] for key in z.files}
            x3d_meta = json.loads(str(xr["meta_json"]))
        else:
            r = X.run_x3d_point(x3_theta, enc, args.n_ens, nwx, point_seed(SEED_X3D, k), ts=args.ts_us * 1e-3,
                                device=args.device)
            th_real = np.asarray(r["theta_realised"], np.float64)
            x3d_meta = dict(r.get("geometry", {}), x3d_id=int(k), source_point_id=int(x3.get("point_id", -1)),
                            theta_target=x3_theta.tolist(), theta_realised=th_real.tolist(),
                            k_real=np.asarray(r["k_real"]).tolist(), runtime_s=float(r["runtime_s"]))
            twin = run_bh(th_real, enc, args, point_seed(SEED_TWIN, k))
            xr = dict(x3d_S_mean=np.asarray(r["S_mean"], np.float64), x3d_S_se=np.asarray(r["S_se"], np.float32),
                      x3d_occ_mean=_occ_f4(r["occ_mean"]), x3d_occ_se=_occ_f4(r["occ_se"]),
                      x3d_theta_realised=th_real, twin_theta=th_real, twin_S_mean=twin["S_mean"],
                      twin_S_se=twin["S_se"], twin_occ_mean=twin["occ_mean"], twin_occ_se=twin["occ_se"],
                      meta_json=np.array(json.dumps(x3d_meta, default=float)))
            _save_part(part, xr)
        for key in ("x3d_S_mean", "x3d_S_se", "x3d_occ_mean", "x3d_occ_se", "x3d_theta_realised", "twin_theta",
                    "twin_S_mean", "twin_S_se", "twin_occ_mean", "twin_occ_se"):
            arrays[key] = np.asarray(xr[key])[None, ...]
        arrays["x3d_id"] = np.array([k], np.int64)
        arrays["x3d_meta_json"] = np.array(json.dumps(x3d_meta, default=float))

    bad = [key for key, v in arrays.items() if v.dtype.kind == "f" and not np.all(np.isfinite(v))]
    npz = out / f"shard_{k:02d}.npz"
    np.savez(npz, **arrays)
    info = dict(shard=k, n_points=int(len(rows)), npz_sha256=sha256_file(npz), runtime_total_s=time.time() - t0,
                git_hash=git_hash(), device=args.device, gpu_name=dev, host=socket.gethostname(),
                n_ens=args.n_ens, n_walkers=args.n_walkers, x3d_n_walkers=args.x3d_n_walkers or args.n_walkers,
                ts_us=args.ts_us, axis_mode=args.axis_mode, cfg_hash=cfg_hash, encoding_sha256=enc_sha,
                n_columns=int(enc.n_cols), nonfinite_arrays=bad, skip_x3d=bool(args.skip_x3d),
                python=sys.version.split()[0])
    (out / f"shard_{k:02d}.json").write_text(json.dumps(info, indent=2))
    print(f"[shard {k}] wrote {npz} ({npz.stat().st_size / 1e6:.2f} MB) in {info['runtime_total_s'] / 60:.1f} min; "
          f"nonfinite={bad}", flush=True)
    return 0 if not bad else 3


if __name__ == "__main__":
    sys.exit(main())
