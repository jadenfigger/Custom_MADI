"""Run one shard of the exchanging-neuropil pilot (SPEC section 6).

python -m analysis.neuropil_waveform_pilot.sim.run_shard --shard K --n-shards 16 --out-dir DIR
    [--n-ens 16] [--n-walkers 12500] [--ts-us 1.0] [--device gpu|cpu] [--points-limit N]
    [--x3d-n-walkers N] [--skip-x3d] [--axis-mode fresh|memory] [--n-rep 4] [--n-stencil 2] [--stencil-dk 0.005]

Per shard, besides the 68 manifest points: n_rep Sobol points re-simulated with an independent seed (replicates for
the noise floor) and n_stencil Sobol points re-run at kappa +- dk with the SAME seed as the base run (common random
numbers) for a wide-stencil finite-difference check of the likelihood-ratio dS/dkappa.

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
SEED_POINT, SEED_X3D, SEED_TWIN, SEED_REP = 0, 100000, 200000, 300000
OUTPUT_VERSION = 2  # v2: per-ensemble signals, kappa score derivative, replicates, CRN kappa stencil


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
    sz = np.abs(r["score_mean"]) / np.where(r["score_se"] > 0, r["score_se"], np.inf)
    return dict(S_mean=np.asarray(r["S_mean"], np.float64), S_se=np.asarray(r["S_se"], np.float32),
                S_ens=np.asarray(r["S_ens"], np.float32),
                dSdk_mean=np.asarray(r["dSdk_mean"], np.float32), dSdk_se=np.asarray(r["dSdk_se"], np.float32),
                score_absz_max=np.float32(np.max(sz) if sz.size else 0.0),
                occ_mean=_occ_f4(r["occ_mean"]), occ_se=_occ_f4(r["occ_se"]),
                k_real=np.asarray(r["k_real"], np.float64) * 1.0, runtime_s=np.float64(r["runtime_s"]),
                _S_ens64=np.asarray(r["S_ens"], np.float64))


def replicate_ids(k, n_rep):
    """Replicate Sobol points of shard k: shard positions 0, 16, 32, 48 (point ids k, k+256, k+512, k+768)."""
    return [int(k + 16 * j) for j in (0, 16, 32, 48)[:n_rep]]


def stencil_ids(k, n_sten, theta, dk):
    """CRN-stencil Sobol points of shard k: first points at/after shard positions 8, 40 with kappa in [2dk, 0.06-2dk]."""
    out = []
    for start in (8, 40)[:n_sten]:
        for j in range(start, 64):
            pid = int(k + 16 * j)
            if 2 * dk <= theta[pid][3] <= M.RANGES["kappa_m"][1] - 2 * dk and pid not in out:
                out.append(pid)
                break
    return out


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
    ap.add_argument("--n-rep", type=int, default=4)
    ap.add_argument("--n-stencil", type=int, default=2)
    ap.add_argument("--stencil-dk", type=float, default=0.005)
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
               enc=enc_sha, seed=M.SEED, n_strides=wn.N_STRIDES, output_version=OUTPUT_VERSION)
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
        res.pop("_S_ens64")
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
        "S_ens": np.stack([r["S_ens"] for r in rows]).astype(np.float32),
        "dSdk_mean": np.stack([r["dSdk_mean"] for r in rows]).astype(np.float32),
        "dSdk_se": np.stack([r["dSdk_se"] for r in rows]).astype(np.float32),
        "score_absz_max": np.array([float(r["score_absz_max"]) for r in rows], np.float32),
        "runtime_s": np.array([float(r["runtime_s"]) for r in rows], np.float64),
        "column_labels": labels,
        "encoding_sha256": np.array(enc_sha),
    }

    # ---- replicates: independent seed, same theta
    rep_rows = []
    for pid in replicate_ids(k, args.n_rep):
        part = parts / f"rep{pid:04d}_{cfg_hash}.npz"
        if part.exists():
            z = np.load(part)
            rep_rows.append({key: z[key] for key in z.files})
            continue
        r = run_bh(man["theta"][pid], enc, args, point_seed(SEED_REP, pid))
        r.pop("_S_ens64")
        r["point_id"] = np.int64(pid)
        _save_part(part, r)
        rep_rows.append(r)
        print(f"[shard {k}] replicate of point {pid} done ({float(r['runtime_s']):.1f} s)", flush=True)
    n_c = int(enc.n_cols)
    arrays["rep_point_id"] = np.array([int(r["point_id"]) for r in rep_rows], np.int64)
    arrays["rep_S_mean"] = np.array([r["S_mean"] for r in rep_rows], np.float64).reshape(-1, n_c)
    arrays["rep_S_se"] = np.array([r["S_se"] for r in rep_rows], np.float32).reshape(-1, n_c)
    arrays["rep_S_ens"] = np.array([r["S_ens"] for r in rep_rows], np.float32).reshape(-1, args.n_ens, n_c)
    arrays["rep_dSdk_mean"] = np.array([r["dSdk_mean"] for r in rep_rows], np.float32).reshape(-1, n_c)
    arrays["rep_dSdk_se"] = np.array([r["dSdk_se"] for r in rep_rows], np.float32).reshape(-1, n_c)

    # ---- CRN kappa stencil: base point's seed, kappa +- dk
    dk = float(args.stencil_dk)
    sten_ids = stencil_ids(k, args.n_stencil, man["theta"], dk)
    sp, sm = [], []
    for pid in sten_ids:
        for sign, store in ((+1, sp), (-1, sm)):
            part = parts / f"sten{pid:04d}_{'p' if sign > 0 else 'm'}_{cfg_hash}_{dk:g}.npz"
            if part.exists():
                store.append(np.load(part)["S_ens"])
                continue
            th = np.array(man["theta"][pid], np.float64)
            th[3] += sign * dk
            r = run_bh(th, enc, args, point_seed(SEED_POINT, pid))
            _save_part(part, dict(S_ens=r["_S_ens64"], theta=th))
            store.append(r["_S_ens64"])
            print(f"[shard {k}] stencil point {pid} kappa{'+' if sign > 0 else '-'}{dk:g} done "
                  f"({float(r['runtime_s']):.1f} s)", flush=True)
    arrays["sten_point_id"] = np.array(sten_ids, np.int64)
    arrays["sten_dkappa"] = np.full(len(sten_ids), dk, np.float64)
    arrays["sten_S_plus_ens"] = np.array(sp, np.float64).reshape(-1, args.n_ens, n_c)
    arrays["sten_S_minus_ens"] = np.array(sm, np.float64).reshape(-1, args.n_ens, n_c)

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

    # k_real is NaN by construction where theta leaves the soma / neurite compartment empty (benchmarks)
    th_pts = arrays["theta"]
    k_struct = np.stack([th_pts[:, 0] * th_pts[:, 1] == 0.0, th_pts[:, 0] * (1.0 - th_pts[:, 1]) == 0.0], axis=1)
    chk = dict(arrays, k_real=np.where(k_struct, 0.0, arrays["k_real"]))
    bad = [key for key, v in chk.items() if v.dtype.kind == "f" and not np.all(np.isfinite(v))]
    npz = out / f"shard_{k:02d}.npz"
    np.savez(npz, **arrays)
    info = dict(shard=k, n_points=int(len(rows)), npz_sha256=sha256_file(npz), runtime_total_s=time.time() - t0,
                git_hash=git_hash(), device=args.device, gpu_name=dev, host=socket.gethostname(),
                n_ens=args.n_ens, n_walkers=args.n_walkers, x3d_n_walkers=args.x3d_n_walkers or args.n_walkers,
                ts_us=args.ts_us, axis_mode=args.axis_mode, cfg_hash=cfg_hash, encoding_sha256=enc_sha,
                n_columns=int(enc.n_cols), nonfinite_arrays=bad, skip_x3d=bool(args.skip_x3d),
                output_version=OUTPUT_VERSION, n_rep=len(rep_rows), n_stencil=len(sten_ids), stencil_dk=dk,
                k_real_structural_nan=int((np.isnan(arrays["k_real"]) & k_struct).sum()),
                score_absz_max=float(arrays["score_absz_max"].max()),
                python=sys.version.split()[0])
    (out / f"shard_{k:02d}.json").write_text(json.dumps(info, indent=2))
    print(f"[shard {k}] wrote {npz} ({npz.stat().st_size / 1e6:.2f} MB) in {info['runtime_total_s'] / 60:.1f} min; "
          f"nonfinite={bad}", flush=True)
    return 0 if not bad else 3


if __name__ == "__main__":
    sys.exit(main())
