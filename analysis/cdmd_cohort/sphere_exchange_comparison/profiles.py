"""Profile of the region-mean fit cost along the exchange parameter (others re-fitted at each fixed value).

sx: k_io grid; smex / sandix: t_ex grid.  9-shell and 11-shell data, all 14 ses-01 sessions, four regions.
Output: outputs/profiles.csv (never overwritten): sub, region, model, shells, x (k_io [1/s] or t_ex [ms]), rms, and the
re-fitted nuisance parameters.

    python analysis/cdmd_cohort/sphere_exchange_comparison/profiles.py [--workers 7]
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_regional as FR  # noqa: E402
from fit_regional import M, nm, DELTA, DS, REGIONS, PREP, HIGHB, get_geom  # noqa: E402

OUT = HERE / "outputs" / "profiles.csv"
REG = ["cortical_GM", "caudate", "cerebellar_cortex", "cerebral_WM"]
KIO_GRID = np.array([0, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 100, 130, 170, 250, 400], float)
TEX_GRID = np.geomspace(1.0, 150.0, 16)


def prof_sx(y, b, Dl, kio):
    def res(p):
        return FR.sx_model(p[0], p[1], p[2], kio, b, Dl) - y
    best = None
    for d0 in (4.0, 8.0, 12.0, 20.0):
        for v0 in (0.2, 0.5, 0.85):
            r = least_squares(res, [d0, v0, 0.8], bounds=([1.0, 0.05, 0.1], [30.0, 0.99, 3.0]), x_scale="jac")
            if best is None or r.cost < best.cost:
                best = r
    return dict(rms=float(np.sqrt(np.mean(best.fun ** 2))), d=best.x[0], vin=best.x[1], Dex=best.x[2])


def prof_tex(y, b, Dl, tex, soma):
    if soma:
        lo, hi = FR.SD_LO[1:], FR.SD_HI[1:]

        def res(p):
            return M.sandix_signal(tex, p[0], p[1], p[2], p[3], p[4], DS, b, Dl, DELTA, nm.XI, nm.WXI, M.MU,
                                   nm.N_RAMP) - y
        starts = [[2.5, 0.8, f0, fs0, rs0] for f0 in (0.3, 0.6) for fs0 in (0.05, 0.3) for rs0 in (4.0, 8.0)]
    else:
        lo, hi = nm.LO[1:], nm.HI[1:]

        def res(p):
            return nm.smex_signal(tex, p[0], p[1], p[2], b, Dl, DELTA, nm.XI, nm.WXI, nm.N_RAMP) - y
        starts = [[2.5, 0.8, f0] for f0 in (0.25, 0.5, 0.75)]
    best = None
    for x0 in starts:
        r = least_squares(res, x0, bounds=(lo, hi), x_scale="jac", max_nfev=3000)
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    out = dict(rms=float(np.sqrt(np.mean(best.fun ** 2))), Di=p[0], De=p[1], f=p[2],
               rie=1000 * (1 - p[2]) / tex)
    if soma:
        out.update(fs=p[3], rs=p[4])
    return out


def run(args):
    sub, ses = args
    t0 = time.time()
    g = get_geom(sub, ses, "real")
    reg = g.regid[g.keep]
    rows = []
    for shells, root in ((9, PREP), (11, HIGHB)):
        Y, b, Dl = FR.load(sub, ses, g.keep, root)
        for rname in REG:
            k = list(REGIONS).index(rname) + 1
            y = Y[reg == k].mean(0)
            base = dict(sub=sub, ses=ses, region=rname, shells=shells)
            for kio in KIO_GRID:
                rows.append(dict(base, model="sx", x=kio, **prof_sx(y, b, Dl, kio)))
            for tex in TEX_GRID:
                rows.append(dict(base, model="smex", x=tex, **prof_tex(y, b, Dl, tex, False)))
                rows.append(dict(base, model="sandix", x=tex, **prof_tex(y, b, Dl, tex, True)))
    print(f"{sub} done in {time.time() - t0:.0f} s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--sessions", type=int, default=14)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        print(f"[skip] {out} exists")
        return
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run, FR.SESSIONS[:a.sessions]):
            rows += r
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
