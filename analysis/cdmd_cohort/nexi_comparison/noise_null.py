"""Noise-only null for the voxelwise MADI-vs-NEXI correlations.

MADI k_io and the NEXI parameters are estimated from the same 9 numbers per voxel, so noise alone can make them
correlate across voxels.  For each region of sub-001 ses-01 the region-mean S/S0 is taken as the truth and 4000
noisy copies are drawn (Gaussian, per-shell SD = sigma_b0/S0 / sqrt(n_dir) from the prep JSON: 32 directions for
Delta19 b=1500, 64 otherwise), then fitted with the MADI Bayes estimator (re-implementation in crossmodel.py,
validated against production) and with the SMEX estimator of fit_nexi.py.  The Spearman correlations across the
noisy copies are the correlations expected with NO true voxel-to-voxel variation.

    python analysis/cdmd_cohort/nexi_comparison/noise_null.py
Output: outputs/noise_null.csv (not overwritten).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
import crossmodel as CM  # noqa: E402
import fit_nexi as F  # noqa: E402
from common import REGIONS, get_geom, prep_file  # noqa: E402

OUT = HERE / "outputs" / "noise_null.csv"
REGS = ["cortical_GM", "cerebral_WM", "caudate", "putamen", "thalamus", "hippocampus"]
N = 4000


def main():
    if OUT.exists():
        print(f"[skip] {OUT} exists")
        return
    sub, ses = "sub-001", "ses-01"
    js = json.loads(Path(str(prep_file(sub, ses, "real", 19)).replace(".nii.gz", ".json")).read_text(encoding="utf-8"))
    imp = js["b0_noise"]["implied_shell_mean_noise_over_S0"]
    sd = np.array([imp["n_dir_32"]] + [imp["n_dir_64"]] * 8)
    L, X, cell, _ = CM.load_library()
    g = get_geom(sub, ses, "real")
    Y, b, Dl, _, _ = F.load_signals(sub, ses, "real", "smex", g.keep)
    reg = g.regid[g.keep]
    rng = np.random.default_rng(20261017)
    rows = []
    for rname in REGS:
        k = list(REGIONS).index(rname) + 1
        y0 = Y[reg == k].mean(0)
        Yn = y0[None, :] + rng.normal(size=(N, len(y0))) * sd[None, :]
        kio = CM.madi_bayes(Yn, X[cell], L["weights"][cell], L["kios"][cell])
        A = CM.nexi_fit(Yn, b, Dl)
        r = dict(region=rname, n=N, kio_mean=float(kio.mean()), kio_sd=float(kio.std()))
        # partial Spearman k_io vs post_rex | post_f
        rk, rx, rf = (rankdata(v) for v in (kio, A.post_rex.values, A.post_f.values))
        for est, x in [("post_rie", A.post_rie), ("post_rex", A.post_rex), ("rie", A.rie), ("rex", A.rex),
                       ("one_minus_f", 1 - A.f), ("post_one_minus_f", 1 - A.post_f)]:
            r[est] = float(spearmanr(kio, x)[0])
        res = lambda u: u - np.polyval(np.polyfit(rf, u, 1), rf)
        r["post_rex_partial_f"] = float(np.corrcoef(res(rk), res(rx))[0, 1])
        rows.append(r)
        print(r, flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
