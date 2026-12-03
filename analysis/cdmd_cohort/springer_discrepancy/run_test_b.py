"""Test B: refit sub-001 ses-01 part-real A8_all and A2_D49 (Bayes) with --fit-s0 / --include-free-water / both.

Settings are copied verbatim from <arm>_bayes_sigopt/command.txt (library, inputs, brain mask,
prescanner_averaged, --device cpu, --method bayes, --sigma-m 0.010934); only the extra flag(s) differ.
Fits run one at a time.  A folder that already exists is never touched (skipped if its timing.json has
returncode 0, otherwise reported and left alone).  Each new folder gets command.txt, driver_stdout_stderr.log
and timing.json (same keys the cohort driver writes).

    python analysis/cdmd_cohort/springer_discrepancy/run_test_b.py [--dry-run]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
FITS = Path("data/subjects/cdmd/derivatives/madi-fits/sub-001/ses-01")
ARMS_DIR = "data/subjects/cdmd/derivatives/madi-prep/sub-001/ses-01/dwi/arms"
MASK = "data/subjects/cdmd/derivatives/cdmd/sub-001/ses-01/dwi/sub-001_ses-01_part-real_space-dwi_desc-brain_mask.nii.gz"
SIGMA_M = "0.010934"

ARM_INPUTS = {
    "A8_all": [19, 49],
    "A2_D49": [49],
}
VARIANTS = {          # folder suffix -> extra flags
    "fits0": ["--fit-s0"],
    "fw": ["--include-free-water"],
    "fits0fw": ["--fit-s0", "--include-free-water"],
}


def inputs_for(arm: str) -> list[str]:
    out = []
    for D in ARM_INPUTS[arm]:
        stem = f"{ARMS_DIR}/sub-001_ses-01_part-real_arm-{arm}_acq-delta{D}_dwi"
        out.append(f"8,{D}:{stem}.nii.gz:{stem}.bval")
    return out


def command(arm: str, extra: list[str], out: Path) -> list[str]:
    return [sys.executable, "scripts/fit_data.py", "--fit",
            "--library", "data/libraries/madi_cdmd_d8_D19-49.npz",
            "--input", *inputs_for(arm),
            "--mask", MASK,
            "--direction-scheme", "prescanner_averaged",
            "--device", "cpu", "--method", "bayes", "--sigma-m", SIGMA_M,
            *extra,
            "--out", out.as_posix()]


def peak_rss_gb(pid: int) -> float | None:
    try:
        import psutil
        return psutil.Process(pid).memory_info().rss / 1e9
    except Exception:
        return None


def run_one(cmd: list[str], out: Path, dry: bool, meta: dict) -> int:
    """Run one fit into a new folder (never touches an existing one).  Returns 1 on failure, else 0."""
    if (REPO / out).exists():
        t = REPO / out / "timing.json"
        rc = json.loads(t.read_text(encoding="utf-8")).get("returncode") if t.is_file() else None
        print(f"[skip] {out} exists (returncode={rc})", flush=True)
        return int(rc != 0)
    print(f"[run ] {out}\n       {' '.join(cmd)}", flush=True)
    if dry:
        return 0
    (REPO / out).mkdir(parents=True)
    (REPO / out / "command.txt").write_text(" ".join(cmd), encoding="utf-8")
    t0 = time.time()
    peak = 0.0
    with open(REPO / out / "driver_stdout_stderr.log", "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, cwd=REPO, stdout=lf, stderr=subprocess.STDOUT,
                             env={**os.environ, "PYTHONUTF8": "1"})
        while p.poll() is None:
            r = peak_rss_gb(p.pid)
            peak = max(peak, r or 0.0)
            time.sleep(2)
    wall = time.time() - t0
    timing = dict(**meta, returncode=p.returncode, wall_time_s=round(wall, 1),
                  peak_rss_gb=round(peak, 3) if peak else None, command=cmd)
    (REPO / out / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(f"[done] {out} rc={p.returncode} wall={wall:.0f}s", flush=True)
    return int(p.returncode != 0)


def main(dry: bool) -> int:
    # sanity: baseline command must equal ours minus the extra flags
    for arm in ARM_INPUTS:
        base = (REPO / FITS / f"{arm}_bayes_sigopt" / "command.txt").read_text(encoding="utf-8").split()
        ours = command(arm, [], FITS / f"{arm}_bayes_sigopt")
        assert base[1:] == [str(x) for x in ours[1:]], (arm, base, ours)
    n_fail = 0
    for arm in ARM_INPUTS:
        for suf, extra in VARIANTS.items():
            out = FITS / f"{arm}_bayes_sigopt_{suf}"
            cmd = command(arm, extra, out)
            n_fail += run_one(cmd, out, dry, dict(arm=arm, method="bayes", variant=suf, sigma_m=float(SIGMA_M)))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main("--dry-run" in sys.argv))
