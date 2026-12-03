"""Check that aggregate.region_stats reproduces pi_update/sd_region_medians_allrois.csv when fed the original fit maps.

For sub-001 and sub-002 (ses-01), all seven arms: load data/subjects/cdmd/derivatives/madi-fits/<sub>/ses-01/
<arm>_bayes_sigopt/{kio,rho,V}_{mean,std}.nii.gz in canonical RAS, take the values at the five GM region indices
(common.Geom.region_idx), run region_stats and compare the statistics per region with the CSV (relative 1e-5; the CSV
holds 6 significant digits). Also compares region_medians with abstract/table1_retest_medians.csv and, for the first
finished fit of each session in finegrid/fits, checks that its ras_idx / region layout equals the Geom's.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/finegrid/test_aggregate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
import aggregate as A  # noqa: E402
import common as C  # noqa: E402

SUBS = ["sub-001", "sub-002"]
RTOL = 1e-5


def original_maps(sub, arm, idx):
    f = C.fit_folder(sub, "ses-01", "real", arm, "bayes")
    assert C.fit_ok(f), f
    means, sds = {}, {}
    for p in A.PARAMS:
        m = C.load_ras(f / f"{p}_mean.nii.gz")[0].ravel()
        s = C.load_ras(f / f"{p}_std.nii.gz")[0].ravel()
        means[p], sds[p] = m[idx], s[idx]
    return means, sds


def main():
    ref = pd.read_csv(A.PI / "sd_region_medians_allrois.csv").set_index(["sub", "arm", "region"])
    rt = pd.read_csv(A.ABSTRACT / "table1_retest_medians.csv").set_index(["sub", "ses", "arm", "region"])
    worst = 0.0
    n = 0
    for sub in SUBS:
        reg = C.get_geom(sub, "ses-01", "real").region_idx()
        idx = np.concatenate([reg[r] for r in A.GM])
        region = np.concatenate([np.full(len(reg[r]), i, np.int8) for i, r in enumerate(A.GM)])
        for arm in A.ARMS:
            means, sds = original_maps(sub, arm, idx)
            st = A.region_stats(idx, region, means, sds)
            med = A.region_medians(region, means)
            wa = 0.0
            for name in A.GM:
                for key, v in st[name].items():
                    r = float(ref.loc[(sub, arm, name), key])
                    wa = max(wa, abs(v - r) / abs(r))
                    n += 1
                for p in A.PARAMS:
                    r = float(rt.loc[(sub, "ses-01", arm, name), p])
                    wa = max(wa, abs(med[name][p] - r) / abs(r))
                    n += 1
            worst = max(worst, wa)
            print(f"{sub} {arm:11s} max relative difference vs csv: {wa:.2e}")
    print(f"{n} values compared; worst relative difference {worst:.2e} (tolerance {RTOL:.0e})")
    assert worst < RTOL, "region_stats does not reproduce sd_region_medians_allrois.csv"
    seen = set()
    for f in sorted(A.FITS.glob("*.npz")):
        sub, ses, _ = f.stem.split("_", 2)
        if (sub, ses) in seen:
            continue
        seen.add((sub, ses))
        reg = C.get_geom(sub, ses, "real").region_idx()
        z = np.load(f)
        assert np.array_equal(z["ras_idx"], np.concatenate([reg[r] for r in A.GM])), f
        assert np.array_equal(z["region"], np.concatenate([np.full(len(reg[r]), i) for i, r in enumerate(A.GM)])), f
        print(f"layout of {f.name} equals the Geom region indices")
    print("PASS")


if __name__ == "__main__":
    main()
