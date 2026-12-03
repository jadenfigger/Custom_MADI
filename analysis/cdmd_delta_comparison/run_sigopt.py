"""Rerun Bayes fits for A8 and the matched-shell arms at the decided sigma_m.

Reuses run_arms.build_command / PeakMem; only --sigma-m changes (read from
outputs/sigma_m_decision.json).  Outputs go to <arm>_bayes_sigopt (old folders untouched).
Run from repo root:  PYTHONUTF8=1 python analysis/cdmd_delta_comparison/run_sigopt.py

Optional (defaults reproduce the original behaviour exactly):
  --library PATH     sub-library to fit against (default: run_arms.LIBRARY)
  --suffix SUF       appended to the output folder name (default "")
  --method bayes|map (default bayes; folder <arm>_bayes_sigopt<SUF> or <arm>_map<SUF>)
  --arms A8_all ...  subset of ARMS
  --extra ...        extra fit_data.py args appended verbatim (e.g. --vi-max 0.78 --rho-max 3e6)
  --sub/--ses/--part session to fit (default sub-001 / ses-01 / real; part mag -> folders mag_<arm>_...)
  --sigma-decision P sigma_m_decision-style JSON to read sigma_m from (default outputs/sigma_m_decision.json)
With --suffix/--library, a folder with a finished timing.json is never overwritten.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_arms as ra  # noqa: E402

ARMS = ["A8_all", "A1_D19", "A2_D49", "A3_mixA", "A4_mixB"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default=None)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--method", choices=["bayes", "map"], default="bayes")
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--sub", default="sub-001")
    ap.add_argument("--ses", default="ses-01")
    ap.add_argument("--part", choices=["real", "mag"], default="real")
    ap.add_argument("--sigma-decision", default=None)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()
    if args.library:
        ra.LIBRARY = Path(args.library).resolve()
    method = args.method
    sess = ra.Session(args.sub, args.ses, args.part)
    dec = Path(args.sigma_decision) if args.sigma_decision else HERE / "outputs/sigma_m_decision.json"
    sig = json.loads(dec.read_text())["sigma_m"]
    sig = float(f"{sig:.5g}")
    ra.SIGMA_M = sig
    for arm in args.arms:
        base = f"{arm}_bayes_sigopt" if method == "bayes" else f"{arm}_map"
        out_dir = sess.fit_dir(f"{base}{args.suffix}")
        if (args.suffix or args.library) and (out_dir / "timing.json").exists():
            sys.exit(f"refusing to overwrite finished fit: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = ra.build_command(arm, method, out_dir, sess) + list(args.extra)
        (out_dir / "command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        t0 = time.time()
        print(f"[run ] {arm} sigma_m={sig}", flush=True)
        with open(out_dir / "driver_stdout_stderr.log", "w", encoding="utf-8") as lf:
            p = subprocess.Popen(cmd, cwd=ra.REPO, env=env, stdout=lf, stderr=subprocess.STDOUT)
            with ra.PeakMem(p.pid) as pm:
                rc = p.wait()
        wall = time.time() - t0
        rec = {"arm": arm, "method": method, "library": ra.rel(ra.LIBRARY), "sigma_m": sig if method == "bayes" else None, "returncode": rc,
               "wall_time_s": round(wall, 1), "peak_rss_gb": round(pm.peak / 1e9, 3), "command": cmd}
        (out_dir / "timing.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(f"[done] {arm} rc={rc} wall={wall:.1f}s peak={rec['peak_rss_gb']}GB", flush=True)
        if rc != 0:
            sys.exit(rc)


if __name__ == "__main__":
    main()
