"""Entry point: runs all cohort-analysis steps on whatever fits exist (skips / notes what is missing).

    export PYTHONUTF8=1
    python analysis/cdmd_cohort/scripts/run_analysis.py [--skip voxelwise qc figures] [--force] [--subs sub-001 ...]

Steps: 1 region medians -> (validation) -> 2-6 regional statistics -> 3b/3c prior shrinkage, agreement with A8, discriminability -> 7 voxelwise test-retest (registration) -> 8 QC ->
       9 figures -> 10 report.  Outputs go to analysis/cdmd_cohort/{outputs,figures,report.md}.
Never fits models and never writes under data/.  Re-runnable: step 1 re-reads only fits whose timing.json changed.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

STEPS = ["medians", "validate", "stats", "info", "voxelwise", "qc", "figures", "report"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", nargs="*", default=[], choices=STEPS)
    ap.add_argument("--force", action="store_true", help="recompute all regional medians")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--subs", nargs="*", default=None, help="restrict voxelwise step to these subjects")
    a = ap.parse_args()
    t_all = time.time()
    times = {}

    def step(name, fn):
        if name in a.skip:
            print(f"-- skipping {name}")
            return None
        t0 = time.time()
        print(f"== {name}", flush=True)
        try:
            r = fn()
        except Exception:  # one failing step must not stop the others
            traceback.print_exc()
            print(f"!! step '{name}' FAILED (continuing)", flush=True)
            r = None
        times[name] = time.time() - t0
        return r

    import s00_validate, s01_region_medians, s02_regional_stats, s03_prior_agreement, s04_information, s07_voxelwise, s08_qc, s09_figures, s10_report
    step("medians", lambda: s01_region_medians.run(force=a.force))
    step("validate", s00_validate.run)
    step("stats", lambda: s02_regional_stats.run(n_boot=a.n_boot))
    step("info", lambda: (s03_prior_agreement.run(force=a.force), s04_information.run()))
    step("voxelwise", lambda: s07_voxelwise.run(a.subs))
    step("qc", s08_qc.run)
    step("figures", s09_figures.run)
    step("report", s10_report.run)
    print("== timing (s): " + ", ".join(f"{k} {v:.0f}" for k, v in times.items()) + f"; total {time.time() - t_all:.0f}")


if __name__ == "__main__":
    main()
