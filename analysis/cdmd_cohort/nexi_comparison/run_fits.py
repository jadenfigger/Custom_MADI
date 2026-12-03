"""Run the voxelwise SMEX fit (fit_nexi.py --variant smex) for the 14 part-real ses-01 sessions, then the 7 ses-02.

Existing outputs are skipped by fit_nexi.py.  One log per session in logs/.

    python analysis/cdmd_cohort/nexi_comparison/run_fits.py [--variant smex]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="smex")
    a = ap.parse_args()
    sess = [(f"sub-{i:03d}", "ses-01") for i in range(1, 15)] + [(f"sub-{i:03d}", "ses-02") for i in range(1, 8)]
    (HERE / "logs").mkdir(exist_ok=True)
    for sub, ses in sess:
        log = HERE / "logs" / f"fit_{sub}_{ses}_real_{a.variant}.log"
        if (HERE / "outputs" / "fits" / f"{sub}_{ses}_real_{a.variant}" / "summary.json").exists():
            print(f"[skip] {sub} {ses}", flush=True)
            continue
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.call([sys.executable, str(HERE / "fit_nexi.py"), "--sub", sub, "--ses", ses,
                                  "--variant", a.variant], stdout=fh, stderr=subprocess.STDOUT)
        print(f"{sub} {ses} rc={rc}", flush=True)


if __name__ == "__main__":
    main()
