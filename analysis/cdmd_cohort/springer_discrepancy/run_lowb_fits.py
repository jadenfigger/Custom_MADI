"""Low-b fits: sub-001 ses-01 part-real arms that add the b < 1500 shells (make_lowb_arms.py) against the low-b
library (build_lowb_library.py).  Same settings as the production *_bayes_sigopt / *_map fits (prescanner_averaged,
--device cpu, fixed S0, no free water, sigma_m 0.010934); only the library and the arm inputs differ.
Output folders: data/subjects/cdmd/derivatives/madi-fits/sub-001/ses-01/<arm>_{bayes_sigopt,map} (arm names start
with "L", so nothing existing is touched; existing folders are skipped, never overwritten).

    python analysis/cdmd_cohort/springer_discrepancy/run_lowb_fits.py [--dry-run]
"""
from __future__ import annotations

import sys

from run_test_b import FITS, MASK, SIGMA_M, run_one

LIB = "analysis/cdmd_cohort/springer_discrepancy/libraries/madi_cdmd_d8_D19-49_lowb.npz"
ARMS_DIR = "data/subjects/cdmd/derivatives/madi-prep-lowb/sub-001/ses-01/dwi/arms"
ARM_DELTAS = {"L8_all": [19, 49], "L2_D49": [49], "L8_noB50": [19, 49]}
RUNS = [("L8_all", "bayes"), ("L8_all", "map"), ("L2_D49", "bayes"), ("L2_D49", "map"), ("L8_noB50", "bayes")]


def command(arm, method, out):
    inputs = []
    for D in ARM_DELTAS[arm]:
        stem = f"{ARMS_DIR}/sub-001_ses-01_part-real_arm-{arm}_acq-delta{D}_dwi"
        inputs.append(f"8,{D}:{stem}.nii.gz:{stem}.bval")
    cmd = [sys.executable, "scripts/fit_data.py", "--fit", "--library", LIB, "--input", *inputs,
           "--mask", MASK, "--direction-scheme", "prescanner_averaged", "--device", "cpu", "--method", method]
    if method == "bayes":
        cmd += ["--sigma-m", SIGMA_M]
    return cmd + ["--out", out.as_posix()]


def main(dry):
    n_fail = 0
    for arm, method in RUNS:
        out = FITS / f"{arm}_{'bayes_sigopt' if method == 'bayes' else 'map'}"
        n_fail += run_one(command(arm, method, out), out, dry,
                          dict(arm=arm, method=method, library=LIB,
                               sigma_m=float(SIGMA_M) if method == "bayes" else None))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main("--dry-run" in sys.argv))
