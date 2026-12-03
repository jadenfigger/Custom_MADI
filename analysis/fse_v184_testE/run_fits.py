"""Driver: MAP fit -> adaptive sigma_m -> Bayes fit for the three FSE-DWI (v184 testE) arms.

Arms: D15 (Delta 15 only), D40 (Delta 40 only), all (both).  Library data/libraries/madi_fse_d5_D15-40_rhoV2x.npz.
Per arm writes, under <out-root>/fits/ (default data/outputs/FSE-DWI_11-03-2026_v184_testE/):
  <arm>_map/ , <arm>_bayes/  (each: command.txt, driver_stdout_stderr.log, timing.json incl. returncode)
  <arm>_sigma.json
A fit whose timing.json has returncode 0 is skipped.  Run from the repo root:
  PYTHONUTF8=1 python analysis/fse_v184_testE/run_fits.py [--out-root <dir>]
Uncertainty/ambiguity maps: uncertainty_ambiguity.py; QC figures: make_qc_figures.py.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import sigma_rule  # noqa: E402

TAG = "FSE-DWI_11-03-2026_v184_testE"
DEFAULT_ROOT = REPO / "data/outputs" / TAG
P = DEFAULT_ROOT / "prep"
O = DEFAULT_ROOT / "fits"


def set_root(root) -> None:
    """Point the prep/ and fits/ paths at another output root (default: the as-acquired root)."""
    global P, O
    root = Path(root).resolve()
    P, O = root / "prep", root / "fits"


def add_root_arg(ap) -> None:
    ap.add_argument("--out-root", type=Path, default=DEFAULT_ROOT,
                    help="output root holding prep/, fits/, figures/ (default: the as-acquired root)")
LIB = "data/libraries/madi_fse_d5_D15-40_rhoV2x.npz"
SMALL_DELTA = 5
INPUTS = {15: "fse_v184_testE_delta15_shellavg", 40: "fse_v184_testE_delta40_shellavg"}
ARMS = {"D15": [15], "D40": [40], "all": [15, 40]}


def rel(p: Path) -> str:
    return Path(p).resolve().relative_to(REPO).as_posix()


def sigma_noise() -> float:
    j = json.loads((P / "fse_v184_testE_shellavg.json").read_text(encoding="utf-8"))
    return float(j["implied_shell_mean_noise_over_S0"])


def input_specs(arm: str) -> list[str]:
    return [f"{SMALL_DELTA},{D}:{rel(P / (INPUTS[D] + '.nii.gz'))}:{rel(P / (INPUTS[D] + '.bval'))}"
            for D in ARMS[arm]]


def command(arm: str, method: str, out_dir: Path, sigma_m: float | None = None) -> list[str]:
    cmd = [sys.executable, "scripts/fit_data.py", "--fit", "--device", "cpu", "--library", LIB,
           "--direction-scheme", "prescanner_averaged", "--mask", rel(P / "brain_mask.nii.gz"),
           "--input", *input_specs(arm), "--method", method]
    if method == "bayes":
        cmd += ["--sigma-m", f"{sigma_m:g}"]
    cmd += ["--out", rel(out_dir)]
    return cmd


def run_fit(arm: str, method: str, sigma_m: float | None = None) -> dict:
    out_dir = O / f"{arm}_{method}"
    tj = out_dir / "timing.json"
    if tj.exists():
        rec = json.loads(tj.read_text(encoding="utf-8"))
        if rec.get("returncode") == 0:
            print(f"[skip] {arm} {method}", flush=True)
            return rec
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = command(arm, method, out_dir, sigma_m)
    (out_dir / "command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    log = out_dir / "driver_stdout_stderr.log"
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT).wait()
    wall = time.time() - t0
    text = log.read_text(encoding="utf-8", errors="replace")
    warn = sorted({ln.strip() for ln in text.splitlines()
                   if any(k in ln for k in ("⚠", "WARNING", "warning", "dropp", "discard"))})
    rec = {"arm": arm, "method": method, "returncode": rc, "wall_time_s": round(wall, 1),
           "sigma_m": sigma_m, "command": cmd, "warnings": warn}
    tj.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] {arm} {method} rc={rc} wall={wall:.1f}s warnings={len(warn)}", flush=True)
    if rc != 0:
        sys.exit(f"fit failed: {out_dir}")
    return rec


def main():
    import argparse
    ap = argparse.ArgumentParser()
    add_root_arg(ap)
    set_root(ap.parse_args().out_root)
    O.mkdir(parents=True, exist_ok=True)
    s_noise = sigma_noise()
    print(f"sigma_noise = {s_noise:.6g}", flush=True)
    for arm in ARMS:
        run_fit(arm, "map")
        rec = sigma_rule.compute(O / f"{arm}_map", P, s_noise)
        (O / f"{arm}_sigma.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(f"  {arm}: n_cols {rec['n_cols']} dof {rec['dof']} sigma_res {rec['sigma_res']:.5f} "
              f"cdmd_form {rec['cdmd_form']:.5f} branch {rec['branch']} sigma_m {rec['sigma_m']}", flush=True)
        run_fit(arm, "bayes", rec["sigma_m"])


if __name__ == "__main__":
    main()
