"""A_shared_clock single CLI: verify | profile | go | run | check | analyze | report | env."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import datetime as _dt
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from ashared import analysis, design, run, util, verify  # noqa: E402

GATE = ROOT / "gate"
LOGS = ROOT / "logs"


def log_to(name):
    LOGS.mkdir(exist_ok=True)
    path = LOGS / f"{name}_{_dt.datetime.now().strftime('%Y%m%dT%H%M%S')}.log"
    fh = open(path, "a", encoding="utf-8")

    def _log(msg):
        line = f"[{_dt.datetime.now().isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True)
        fh.write(line + "\n")
        fh.flush()
    return _log, path


def gated_hashes():
    src = sorted((ROOT / "src").rglob("*.py"))
    tests = sorted((ROOT / "tests").rglob("*.py"))
    env = sorted((ROOT / "environment").glob("*"))
    return {
        "code": util.tree_hash(src + [ROOT / "cli.py"]),
        "tests": util.tree_hash(tests) if tests else None,
        "config": util.sha256_file(ROOT / "config" / "config.json"),
        "prereg": util.sha256_file(ROOT / "prereg.md"),
        "environment": util.tree_hash(env) if env else None,
        "verification": util.sha256_file(GATE / "verification.json") if (GATE / "verification.json").exists() else None,
    }


def cmd_env(args):
    env_dir = ROOT / "environment"
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    util.atomic_write_text(env_dir / "requirements.lock.txt", freeze)
    import psutil
    import scipy
    info = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "processor": platform.processor(),
            "machine": platform.machine(), "logical_cpus": os.cpu_count(), "ram_bytes": psutil.virtual_memory().total,
            "numpy": np.__version__, "scipy": scipy.__version__, "blas": "scipy-openblas 0.3.27 (numpy wheel)",
            "threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "compiler": platform.python_compiler()}
    util.atomic_write_json(env_dir / "environment.json", info)
    print(json.dumps(info, indent=2))


def cmd_verify(args):
    log, lp = log_to("verify")
    cfg = util.load_config()
    t0 = time.perf_counter()
    recs = verify.run_all(cfg, log=log)
    allpass = all(r["pass"] for r in recs)
    out = {"records": recs, "all_pass": allpass, "n": len(recs), "n_fail": sum(not r["pass"] for r in recs), "elapsed_s": time.perf_counter() - t0,
           "code_hash": gated_hashes()["code"], "log": str(lp.relative_to(ROOT))}
    stamp = _dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    util.atomic_write_json(GATE / "history" / f"verification_{stamp}.json", out)  # preserve every attempt
    util.atomic_write_json(GATE / "verification.json", out)
    analysis._csv(GATE / "verification.csv", [{**r, "observed": json.dumps(r["observed"], default=str), "expected": json.dumps(r["expected"], default=str)} for r in recs])
    log(f"verification: {len(recs) - out['n_fail']}/{len(recs)} pass in {out['elapsed_s']:.1f}s")
    return 0 if allpass else 1


def cmd_profile(args):
    """Profile a 32-draw shard and benchmark a representative 1000-draw shard (3 repeats after warmup)."""
    import psutil
    log, _ = log_to("profile")
    cfg = util.load_config()
    proc = psutil.Process()
    task = [t for t in design.task_list(cfg) if t["stage"] == "production"][17]
    import cProfile
    import io
    import pstats
    pr = cProfile.Profile()
    pr.enable()
    run.compute_shard(cfg, dict(task, n_draws=cfg["verification"]["profile_shard_draws"]))
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(15)
    util.atomic_write_text(LOGS / "profile_32draw.txt", s.getvalue())
    run.compute_shard(cfg, dict(task, n_draws=64))  # warmup
    times, rss = [], []
    for _ in range(3):
        t0 = time.perf_counter()
        res = run.compute_shard(cfg, task)
        times.append(time.perf_counter() - t0)
        rss.append(proc.memory_info().rss)
    peak = getattr(proc.memory_info(), "peak_wset", max(rss))
    import io as _io
    buf = _io.BytesIO()
    np.savez(buf, **res)
    bytes_shard = len(buf.getvalue())
    # parallel efficiency: 4 identical-size shards serial vs 4 workers
    from concurrent.futures import ProcessPoolExecutor
    tasks4 = [t for t in design.task_list(cfg) if t["stage"] == "production"][:4]
    t0 = time.perf_counter()
    for t in tasks4:
        run.compute_shard(cfg, t)
    serial = time.perf_counter() - t0
    t0 = time.perf_counter()
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(run.compute_shard, [cfg] * 4, tasks4))
    par = time.perf_counter() - t0
    all_tasks = design.task_list(cfg)
    total_draws = sum(t["n_draws"] * (2 if t["variant"] == "relax" else 1) for t in all_tasks)
    per_draw = float(np.median(times)) / task["n_draws"]
    bench = {"shard": task["shard_id"], "n_draws": task["n_draws"], "elapsed_s": times, "median_s": float(np.median(times)), "worst_s": float(max(times)),
             "peak_rss_bytes": int(peak), "bytes_per_case_shard": bytes_shard, "serial_4_s": serial, "parallel_4w_s": par,
             "parallel_efficiency": serial / (4 * par), "n_tasks": len(all_tasks), "total_draw_fits": total_draws,
             "serial_projection_s": per_draw * total_draws * 1.3, "projection_note": "x1.3 for withheld/wide extras"}
    util.atomic_write_json(GATE / "benchmark.json", bench)
    log(json.dumps(bench, indent=1))


def cmd_go(args):
    v = json.loads((GATE / "verification.json").read_text())
    b = GATE / "benchmark.json"
    h = gated_hashes()
    if v["code_hash"] != h["code"]:
        print("NO-GO: code changed since verification; rerun verify")
        decision = "NO-GO"
    elif not v["all_pass"] or not b.exists():
        decision = "NO-GO"
    else:
        decision = args.decision
    rec = {"decision": decision, "signed_by": "lead agent", "note": args.note, "time": _dt.datetime.now().isoformat(timespec="seconds"), "hashes": h,
           "verification_pass": v["all_pass"], "n_tests": v["n"]}
    util.atomic_write_json(GATE / "history" / f"GO_{_dt.datetime.now().strftime('%Y%m%dT%H%M%S')}.json", rec)
    util.atomic_write_json(GATE / ("GO.json" if decision == "GO" else "NO-GO.json"), rec)
    print(json.dumps(rec, indent=2))
    return 0 if decision == "GO" else 1


def enforce_go():
    p = GATE / "GO.json"
    if not p.exists():
        sys.exit("refused: no local GO record (gate/GO.json)")
    rec = json.loads(p.read_text())
    h = gated_hashes()
    bad = [k for k in ("code", "tests", "config", "prereg", "environment", "verification") if rec["hashes"].get(k) != h.get(k)]
    if rec["decision"] != "GO" or bad:
        sys.exit(f"refused: GO record does not match current {bad}; rerun verify and go")
    return rec


def cmd_run(args):
    go = enforce_go()
    cfg = util.load_config()
    log, _ = log_to("run")
    name = args.resume or f"run_{_dt.datetime.now().strftime('%Y%m%dT%H%M%S')}"
    rd = ROOT / "raw" / name
    if not args.resume and rd.exists():
        sys.exit("refusing to overwrite an existing run")
    rd.mkdir(parents=True, exist_ok=True)
    util.atomic_write_json(rd / "run_meta.json", {"go_hashes": go["hashes"], "started": _dt.datetime.now().isoformat(timespec="seconds"),
                                                    "command": " ".join(sys.argv), "workers": args.workers})
    stats = run.run_all(cfg, rd, args.workers, log=log)
    util.atomic_write_json(rd / f"run_stats_{_dt.datetime.now().strftime('%Y%m%dT%H%M%S')}.json", stats)


def _latest_run(name):
    if name:
        return ROOT / "raw" / name
    runs = sorted((ROOT / "raw").glob("run_*"))
    return runs[-1]


def cmd_check(args):
    cfg = util.load_config()
    rd = _latest_run(args.run)
    tasks = design.task_list(cfg)
    res = analysis.integrity(rd, [t["shard_id"] for t in tasks])
    sel = [t["shard_id"] for t in tasks if t["stage"] in ("production", "null_test", "sensitivity")][::9]
    res["recompute_selected_max_abs"] = analysis.recompute_selected(cfg, rd, sel) if res["ok"] else None
    res["recompute_ok"] = res["ok"] and res["recompute_selected_max_abs"] <= 1e-9
    res["ok"] = res["ok"] and res["recompute_ok"]
    res["run"] = rd.name
    util.atomic_write_json(rd / "manifest.json", res["manifest"])
    util.atomic_write_json(ROOT / "derived" / "check.json", {k: v for k, v in res.items() if k != "manifest"} | {"manifest_sha256": util.sha256_file(rd / "manifest.json")})
    print(json.dumps({k: v for k, v in res.items() if k != "manifest"}, indent=2, default=str)[:3000])
    return 0 if res["ok"] else 1


def cmd_analyze(args):
    cfg = util.load_config()
    chk = json.loads((ROOT / "derived" / "check.json").read_text())
    rd = _latest_run(args.run)
    if not chk["ok"] or chk["run"] != rd.name:
        sys.exit("refused: integrity check missing or failed for this run")
    res, *_ = analysis.analyze(cfg, rd, ROOT / "derived")
    print(json.dumps(res["primary"], indent=2))
    print(json.dumps(res["size_gate"], indent=2))


def cmd_report(args):
    from ashared import report
    cfg = util.load_config()
    report.build(cfg, ROOT, _latest_run(args.run))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("env")
    sp.add_parser("verify")
    sp.add_parser("profile")
    g = sp.add_parser("go")
    g.add_argument("--decision", default="GO", choices=["GO", "NO-GO"])
    g.add_argument("--note", default="")
    r = sp.add_parser("run")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--resume", default=None)
    for name in ("check", "analyze", "report"):
        q = sp.add_parser(name)
        q.add_argument("--run", default=None)
    a = p.parse_args()
    fn = {"env": cmd_env, "verify": cmd_verify, "profile": cmd_profile, "go": cmd_go, "run": cmd_run, "check": cmd_check,
          "analyze": cmd_analyze, "report": cmd_report}[a.cmd]
    sys.exit(fn(a) or 0)


if __name__ == "__main__":
    main()
