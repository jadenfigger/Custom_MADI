"""Sensitivity of sphere + exchange k_io to the GPD approximation: replace S_sphere by Monte Carlo.

Stage 1: Monte Carlo PGSE signal of impermeable spheres (models.mc_sphere_signal, D_in 3.0, 40k walkers,
dt 0.01 ms, one seed shared by all radii so the noise is smooth in R) on R = 1.5..12 um (step 0.25) at the 9
acquired shells -> outputs/mc_sphere_table.npz.  ln S is smoothed in R per shell by a cubic smoothing spline
(s = n * SE^2 of ln S).
Stage 2: region-mean fits of variant `sx` with ADC_in = -ln S_MC(R) / b (spline on R <= 9 um, so d bounded to
3-18 um; at larger R the Delta 49, b 9850 MC signal is lost in noise), all 14 sessions
-> outputs/regional_fits_mc.csv.  Never overwrites.

    python analysis/cdmd_cohort/sphere_exchange_comparison/mc_sensitivity.py [--workers 7]
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.interpolate import UnivariateSpline
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_regional as FR  # noqa: E402
from fit_regional import M, nm, DELTA, DIN, REGIONS, PREP, get_geom  # noqa: E402

TABLE = HERE / "outputs" / "mc_sphere_table.npz"
OUT = HERE / "outputs" / "regional_fits_mc.csv"
R_GRID = np.arange(1.5, 12.0001, 0.25)
B9 = np.array([1.5, 2.4, 3.45, 4.75, 6.0, 2.3, 4.25, 6.75, 9.85])
D9 = np.array([19.0] * 5 + [49.0] * 4)
R_FIT_MAX = 9.0     # fits use d <= 18 um (see Sin)
N_WALK = 40000
DT = 0.01


def _mc_one(R):
    return M.mc_sphere_signal(R, DIN, B9, D9, DELTA, N_WALK, DT, 11)


def build_table(workers):
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        S = np.array(list(ex.map(_mc_one, R_GRID)))
    gp = np.array([M.sphere_signal(R, DIN, B9, D9, DELTA, M.MU) for R in R_GRID])
    np.savez(TABLE, R=R_GRID, b=B9, Delta=D9, S_mc=S, S_gpd=gp, n_walk=N_WALK, dt=DT, Din=DIN)
    print(f"MC table {S.shape} in {time.time() - t0:.0f} s; max |MC-GPD| {np.abs(S - gp).max():.4f}", flush=True)


class Sin:
    """Smoothed ln S_MC(R) per shell."""

    def __init__(self):
        z = np.load(TABLE)
        keep = z["R"] <= R_FIT_MAX             # beyond R 9 um the Delta49 b 9850 signal is < 3 SE of MC noise
        self.R, S = z["R"][keep], z["S_mc"][keep]
        se = np.sqrt(np.clip(1 - S ** 2, 1e-6, None) / 2 / float(z["n_walk"])) / S   # SE of ln S
        self.sp = [UnivariateSpline(self.R, np.log(S[:, j]), w=1 / se[:, j], k=3, s=len(self.R))
                   for j in range(S.shape[1])]

    def ln(self, R):
        return np.array([sp(R) for sp in self.sp]).ravel()


@njit(cache=True)
def sx_from_lnsin(lnsin, vin, Dex, kio, b, Dl, delta, n_ramp):
    out = np.empty(b.shape[0])
    koi = kio * vin / (1.0 - vin)
    for i in range(b.shape[0]):
        q2 = b[i] / (Dl[i] - delta / 3.0)
        out[i] = M._karger_pgse(-lnsin[i] / b[i], Dex, kio, koi, vin, q2, Dl[i], delta, n_ramp)
    return out


def fit_mc(y, b, Dl, sin):
    assert np.allclose(b, B9) and np.allclose(Dl, D9)

    def res(p):
        return sx_from_lnsin(sin.ln(p[0] / 2), p[1], p[2], p[3] / 1000.0, b, Dl, DELTA, nm.N_RAMP) - y

    lo, hi = [3.0, 0.05, 0.1, 0.0], [2 * R_FIT_MAX, 0.99, 3.0, 500.0]
    best = None
    for k0 in (0.0, 20.0, 60.0, 150.0):
        for d0 in (6.0, 10.0, 15.0):
            for v0 in (0.5, 0.85):
                r = least_squares(res, [d0, v0, 0.8, k0], bounds=(lo, hi), x_scale="jac", max_nfev=2000)
                if best is None or r.cost < best.cost:
                    best = r
    d, vin, Dex, kio = best.x
    return dict(d=d, vin=vin, Dex=Dex, kio=kio, rms=float(np.sqrt(np.mean(best.fun ** 2))),
                d_at_bound=bool(d < 3.01 or d > 2 * R_FIT_MAX - 0.01))


def run_session(args):
    sub, ses = args
    t0 = time.time()
    sin = Sin()
    g = get_geom(sub, ses, "real")
    reg = g.regid[g.keep]
    Y, b, Dl = FR.load(sub, ses, g.keep, PREP)
    rows = []
    for k, rname in enumerate(REGIONS, start=1):
        sel = reg == k
        if sel.sum() < 20:
            continue
        rows.append(dict(sub=sub, ses=ses, region=rname, variant="sx_mc", **fit_mc(Y[sel].mean(0), b, Dl, sin)))
    print(f"{sub} done in {time.time() - t0:.0f} s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    if not TABLE.exists():
        build_table(a.workers)
    if OUT.exists():
        print(f"[skip] {OUT} exists")
        return
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run_session, FR.SESSIONS):
            rows += r
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
