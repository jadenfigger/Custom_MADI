"""Model-free Delta check: S(Delta 49) / S(Delta 19) at matched b, by region.

The two Deltas have no common b, so each Delta's log S/S0 is interpolated along b (PCHIP on the shell values,
b >= 1500; linear interpolation of log S as a check) to the other Delta's shells that fall inside its range:
b = 2300 and 4250 (Delta 19 interpolated, Delta 49 measured) and b = 2400, 3450, 4750, 6000 (Delta 49 interpolated,
Delta 19 measured).  Two estimators per region:
  regmean : ratio of the region-mean S/S0 signals (noise averaged first; primary)
  voxmed  : median over voxels of the voxelwise ratio (PCHIP on voxel log S, voxels with any S <= 0 dropped)
Interpretation: Gaussian sticks without exchange give a Delta-independent powder signal at fixed b (ratio 1);
exchange lowers the long-Delta signal (ratio < 1); restriction/time-dependent D raises it (ratio > 1).

    python analysis/cdmd_cohort/nexi_comparison/delta_ratio.py            # 14 part-real ses-01 + 7 ses-02
Output: outputs/delta_ratio.csv (not overwritten).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from common import REGIONS, get_geom, load_ras, prep_file  # noqa: E402

OUT = HERE / "outputs" / "delta_ratio.csv"
B_MATCH = {2300: 19, 4250: 19, 2400: 49, 3450: 49, 4750: 49, 6000: 49}   # b -> which Delta is interpolated


def sessions():
    s = [(f"sub-{i:03d}", "ses-01") for i in range(1, 15)]
    return s + [(f"sub-{i:03d}", "ses-02") for i in range(1, 8)]


def load(sub, ses, keep):
    out = {}
    for D in (19, 49):
        f = prep_file(sub, ses, "real", D)
        bv = np.loadtxt(str(f).replace(".nii.gz", ".bval")).ravel()
        d = load_ras(f, None, np.float64)[0]
        s0 = d[..., 0][keep]
        out[D] = (bv[1:], np.stack([d[..., j][keep] for j in range(1, len(bv))], 1) / s0[:, None])
    return out


def interp_log(bs, S, bq, kind):
    """S (..., nb) -> S at bq, interpolating log S along b."""
    L = np.log(S)
    if kind == "pchip":
        return np.exp(PchipInterpolator(bs, L, axis=-1)(bq))
    return np.exp(np.apply_along_axis(lambda r: np.interp(bq, bs, r), -1, L))


def ratio_at(data, b, kind, Ssel):
    """Ratio S49/S19 at b for signal arrays Ssel = {19: (..., nb19), 49: (..., nb49)}."""
    Dint = B_MATCH[b]
    Dmeas = 49 if Dint == 19 else 19
    bmeas = data[Dmeas][0]
    j = int(np.flatnonzero(np.isclose(bmeas, b))[0])
    s_meas = Ssel[Dmeas][..., j]
    s_int = interp_log(data[Dint][0], Ssel[Dint], b, kind)
    return s_meas / s_int if Dmeas == 49 else s_int / s_meas


def main():
    if OUT.exists():
        print(f"[skip] {OUT} exists")
        return
    rows = []
    for sub, ses in sessions():
        g = get_geom(sub, ses, "real")
        data = load(sub, ses, g.keep)
        reg = g.regid[g.keep]
        for k, rname in enumerate(REGIONS, start=1):
            sel = reg == k
            if sel.sum() < 20:
                continue
            mean = {D: data[D][1][sel].mean(0) for D in (19, 49)}
            vox = {D: data[D][1][sel] for D in (19, 49)}
            ok = (vox[19] > 0).all(1) & (vox[49] > 0).all(1)
            vox = {D: v[ok] for D, v in vox.items()}
            for b in B_MATCH:
                rows.append(dict(sub=sub, ses=ses, region=rname, b=b, interpolated_delta=B_MATCH[b],
                                 n_vox=int(sel.sum()), n_vox_pos=int(ok.sum()),
                                 regmean=float(ratio_at(data, b, "pchip", mean)),
                                 regmean_linear=float(ratio_at(data, b, "linear", mean)),
                                 voxmed=float(np.median(ratio_at(data, b, "pchip", vox)))))
        print(f"{sub} {ses} done", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
