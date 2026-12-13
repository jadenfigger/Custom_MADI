"""Run orchestration: shards, atomic outputs, SHA-256 sidecars, resume."""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import design, inference as I, util

UNITS = {"times": "ms", "logk": "log10(1/ms)", "T_*": "chi2 (noise units)", "Y": "signal units", "sigma": "signal units"}


def matched_signal(cfg, case):
    """Noiseless best joint rank-one shared-rate approximant (all 9 channels) of a case's noiseless signal."""
    t = np.asarray(cfg["times_ms"], float)
    M, _ = design.tube_signal(cfg, case)
    Y = M.reshape(1, 9, -1)
    S = np.ones((3, t.size))
    rp = cfg["rate_profile"]
    fit = I.fit_batch(Y, S, t, rp["log10_k_min"], rp["log10_k_max"], rp["n_grid"], rp["refine_iters"], withheld=False, diagnostics=False)
    lk = fit["logk_joint_raw"]
    O = I.offset_dirs(S)
    U = I.exp_dirs(lk, S, O, t)[0]  # (3, T)
    a = (Y[0] * U[I.DET]).sum(axis=1).reshape(3, 3)
    u_, s_, vt = np.linalg.svd(a)
    a1 = s_[0] * np.outer(u_[:, 0], vt[0])
    mean = Y[0].mean(axis=1).reshape(3, 3)
    Mm = mean[:, :, None] + a1[:, :, None] * U[None, :, :]  # channel (i,j) uses detector-j direction
    return Mm, float(10 ** lk[0]), float(fit["T_joint"][0])


def _fit(cfg, Y, S, rng_key=None, wide=False, withheld=True):
    rp = cfg["rate_profile"]
    t = np.asarray(cfg["times_ms"], float)
    lo, hi = rp["log10_k_min"], rp["log10_k_max"]
    if wide:
        lo, hi = lo - np.log10(rp["wide_factor"]), hi + np.log10(rp["wide_factor"])
    return I.fit_batch(Y, S, t, lo, hi, rp["n_grid"], rp["refine_iters"], withheld=withheld)


def compute_shard(cfg, task, draws=None):
    t = np.asarray(cfg["times_ms"], float)
    T = t.size
    stage = task["stage"]
    case = task["case"]
    M0 = design.noiseless(cfg, stage, case).reshape(9, T)
    draws = np.arange(task["n_draws"]) if draws is None else np.asarray(draws)
    code = design.STAGES[stage]
    Z = util.draw_normals(cfg["root_seed"], code, case["case_index"], draws, (9, T))
    sigma = task["sigma"]
    res = {"draws": draws, "noiseless": M0, "stage_code": np.int64(code), "case_index": np.int64(case["case_index"]), "sigma": np.float64(sigma), "times": t}
    if task["variant"] == "homo":
        Y = M0[None] + sigma * Z
        res["Y"] = Y
        out = _fit(cfg, Y, I.homoscedastic_S(sigma, T))
        res.update(out)
        if stage == "production":
            nw = min(250, len(draws))
            w = _fit(cfg, Y[:nw], I.homoscedastic_S(sigma, T), wide=True, withheld=False)
            for k in ("T_joint", "logk_joint", "joint_reason", "T_sep_max", "logk_sep", "sep_at_bound"):
                res["wide_" + k] = w[k]
    else:
        Tdet = np.asarray(cfg["relaxation"]["T_detector_ms"], float)
        R = np.exp(-t[None, :] / Tdet[:, None])  # (3, T) per detector
        Yraw = (M0 * R[I.DET])[None] + sigma * Z
        res["Y"] = Yraw
        u = _fit(cfg, Yraw, I.homoscedastic_S(sigma, T), withheld=False)
        for k, v in u.items():
            res["unc_" + k] = v
        Yc = Yraw / R[I.DET][None]
        c = _fit(cfg, Yc, I.relaxation_S(sigma, t, Tdet), withheld=False)
        for k, v in c.items():
            res["cmp_" + k] = v
    return res


def shard_paths(run_dir: Path, shard_id: str):
    d = run_dir / "shards"
    return d / f"{shard_id}.npz", d / f"{shard_id}.json"


def execute_task(args):
    cfg, task, run_dir = args
    run_dir = Path(run_dir)
    npz, side = shard_paths(run_dir, task["shard_id"])
    t0 = time.perf_counter()
    res = compute_shard(cfg, task)
    elapsed = time.perf_counter() - t0
    digest = util.atomic_write_npz(npz, **res)
    meta = {
        "shard_id": task["shard_id"],
        "stage": task["stage"],
        "stage_code": design.STAGES[task["stage"]],
        "case_id": task["case"]["case_id"],
        "case_index": task["case"]["case_index"],
        "n_draws": int(task["n_draws"]),
        "sigma": task["sigma"],
        "variant": task["variant"],
        "sha256": digest,
        "file": npz.name,
        "shapes": {k: list(np.shape(v)) for k, v in res.items()},
        "units": UNITS,
        "elapsed_s": elapsed,
    }
    util.atomic_write_json(side, meta)
    return task["shard_id"], elapsed


def prepare_tasks(cfg):
    tasks = design.task_list(cfg)
    matched = {}
    for t in tasks:
        if t["stage"] == "matched_null":
            cid = t["case"]["case_id"]
            if cid not in matched:
                matched[cid] = matched_signal(cfg, t["case"])
            t["case"] = dict(t["case"], matched_signal=matched[cid][0], matched_k=matched[cid][1], matched_T_noiseless=matched[cid][2])
    return tasks


def valid_sidecar(run_dir: Path, shard_id: str) -> bool:
    npz, side = shard_paths(run_dir, shard_id)
    if not (npz.exists() and side.exists()):
        return False
    meta = json.loads(side.read_text())
    return meta.get("sha256") == util.sha256_file(npz)


def run_all(cfg, run_dir: Path, workers: int, only_stages=None, log=print):
    run_dir.mkdir(parents=True, exist_ok=True)
    tasks = prepare_tasks(cfg)
    if only_stages:
        tasks = [t for t in tasks if t["stage"] in only_stages]
    pending = [t for t in tasks if not valid_sidecar(run_dir, t["shard_id"])]
    state = {"run_dir": str(run_dir), "expected": [t["shard_id"] for t in tasks], "pending": [t["shard_id"] for t in pending],
             "next_command": f"python cli.py run --resume {run_dir.name}"}
    util.atomic_write_json(run_dir / "state.json", state)
    log(f"{len(tasks)} tasks, {len(pending)} pending, workers={workers}")
    t0 = time.perf_counter()
    done = []
    if workers <= 1:
        for t in pending:
            done.append(execute_task((cfg, t, str(run_dir))))
            _update_state(run_dir, state, done)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for sid, el in ex.map(execute_task, [(cfg, t, str(run_dir)) for t in pending], chunksize=1):
                done.append((sid, el))
                if len(done) % 20 == 0:
                    log(f"  {len(done)}/{len(pending)} shards, {time.perf_counter() - t0:.1f}s")
                    _update_state(run_dir, state, done)
    _update_state(run_dir, state, done)
    wall = time.perf_counter() - t0
    log(f"done {len(done)} shards in {wall:.1f}s")
    return {"n_shards": len(done), "wall_s": wall, "shard_cpu_s": float(sum(e for _, e in done))}


def _update_state(run_dir, state, done):
    finished = {s for s, _ in done}
    state["pending"] = [s for s in state["pending"] if s not in finished]
    state["next_command"] = (f"python cli.py run --resume {run_dir.name}" if state["pending"] else f"python cli.py check --run {run_dir.name}")
    util.atomic_write_json(run_dir / "state.json", state)
