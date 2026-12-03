"""NEXI/SMEX fits of region-mean signals (noise averaged before fitting), all variants, plus MADI A8 k_io medians.

For each session x region, S/S0 is averaged over the region's inclusion-mask voxels and fitted by multi-start
bounded least squares (scipy, 12 starts), with the same model, bounds and normalisation as fit_nexi.py.
Variants: smex (primary), narrow, smex_s0 for every session; smex_lowb for sub-001 ses-01 (only session with a
low-b prep).  Also fits with Di fixed at 2.0 / 3.0 (smex) to show that t_ex does not hinge on the Di bound.

    python analysis/cdmd_cohort/nexi_comparison/regional_fits.py
Output: outputs/regional_fits.csv (not overwritten).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
import fit_nexi as F  # noqa: E402
import nexi_model as nm  # noqa: E402
from common import DERIV, REGIONS, get_geom, load_ras  # noqa: E402

OUT = HERE / "outputs" / "regional_fits.csv"


def fit_one(y, b, Dfit, dfit, free_s0=False, Di_fixed=None):
    lo = [np.log(nm.LO[0]), nm.LO[1], nm.LO[2], nm.LO[3]]
    hi = [np.log(nm.HI[0]), nm.HI[1], nm.HI[2], nm.HI[3]]

    def model(p):
        Di = Di_fixed if Di_fixed is not None else p[1]
        De, f = (p[1], p[2]) if Di_fixed is not None else (p[2], p[3])
        return nm.smex_signal(np.exp(p[0]), Di, De, f, b, Dfit, dfit, nm.XI, nm.WXI, nm.N_RAMP)

    def res(p):
        m = model(p)
        s0 = np.dot(m, y) / np.dot(m, m) if free_s0 else 1.0
        return s0 * m - y

    if Di_fixed is not None:
        lo, hi = [lo[0], lo[2], lo[3]], [hi[0], hi[2], hi[3]]
    best = None
    for t0 in (3.0, 15.0, 50.0, 120.0):
        for f0 in (0.25, 0.5, 0.75):
            x0 = [np.log(t0), 2.5, 0.8, f0] if Di_fixed is None else [np.log(t0), 0.8, f0]
            r = least_squares(res, x0, bounds=(lo, hi), x_scale="jac")
            if best is None or r.cost < best.cost:
                best = r
    p = best.x
    tex = float(np.exp(p[0]))
    Di = Di_fixed if Di_fixed is not None else float(p[1])
    De, f = (float(p[1]), float(p[2])) if Di_fixed is not None else (float(p[2]), float(p[3]))
    m = model(p)
    s0 = float(np.dot(m, y) / np.dot(m, m)) if free_s0 else 1.0
    return dict(tex=tex, Di=Di, De=De, f=f, rex=1000 / tex, rie=1000 * (1 - f) / tex,
                rms=float(np.sqrt(np.mean((s0 * m - y) ** 2))), s0scale=s0, tex_at_upper=tex > 0.999 * nm.HI[0],
                De_gt_Di=De > Di)


def main():
    if OUT.exists():
        print(f"[skip] {OUT} exists")
        return
    sess = [(f"sub-{i:03d}", "ses-01") for i in range(1, 15)] + [(f"sub-{i:03d}", "ses-02") for i in range(1, 8)]
    rows = []
    for sub, ses in sess:
        g = get_geom(sub, ses, "real")
        reg = g.regid[g.keep]
        kio = load_ras(DERIV / f"madi-fits/{sub}/{ses}/A8_all_bayes_sigopt/kio_mean.nii.gz")[0][g.keep]
        variants = ["smex", "narrow", "smex_s0"] + (["smex_lowb"] if (sub, ses) == ("sub-001", "ses-01") else [])
        for variant in variants:
            Y, b, Dl, _, _ = F.load_signals(sub, ses, "real", "smex_lowb" if variant == "smex_lowb" else "smex",
                                            g.keep)
            Dfit, dfit = (Dl - F.DELTA_SMALL / 3, 1e-3) if variant == "narrow" else (Dl, F.DELTA_SMALL)
            fixes = [None, 2.0, 3.0] if variant == "smex" else [None]
            for k, rname in enumerate(REGIONS, start=1):
                sel = reg == k
                if sel.sum() < 20:
                    continue
                y = Y[sel].mean(0)
                for dfix in fixes:
                    r = fit_one(y, b, Dfit, dfit, free_s0=variant == "smex_s0", Di_fixed=dfix)
                    rows.append(dict(sub=sub, ses=ses, region=rname, variant=variant + (f"_Di{dfix:g}" if dfix else ""),
                                     n_vox=int(sel.sum()), kio_madi_median=float(np.nanmedian(kio[sel])), **r))
        print(f"{sub} {ses} done", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
