"""Region-mean fits of sphere + Kärger exchange ("analytic MADI") and SANDIX to the CDMD part-real data.

Inputs: same as nexi_comparison/regional_fits.py and MADI A8: S/S0 (S0 = b0 mean) of the 9 shells b >= 1500 (prep
madi-prep), averaged over each region's inclusion-mask voxels (brain & b0 > 0 & ADC(b1500) <= 1.5 um^2/ms), 14
part-real ses-01 sessions.  `*_highb` variants add Delta 49 b = 13500 and 17800 from madi-prep-highb (identical
b0 and common shells).  Multi-start bounded least squares (scipy TRF), S0 fixed (part-real: Gaussian noise, no
Rician floor).

Variants (rates reported in 1/s):
  sx            sphere d, v_in, D_ex, k_io free; D_in fixed 3.0 (MADI D0); exact PGSE waveform     [primary]
  sx_Din        as sx with D_in free (0.5-3.0)
  sx_narrow     as sx with narrow-pulse Kärger, t = Delta - delta/3 (Jiang 2022's assumption)
  sx_k0         as sx with k_io = 0 (impermeable spheres + Gaussian extracellular)
  sx_madigeom   d and v_in fixed to the session's MADI A8 regional medians (d = (6 V / pi)^(1/3)); D_ex, k_io free
  sx_madivi     v_in fixed to the MADI median v_i; d, D_ex, k_io free ("MADI's definition of inside")
  sx_highb      as sx, 11 shells
  smex          NEXI/SMEX re-fit (check against nexi_comparison/outputs/regional_fits.csv)
  smex_highb    SMEX, 11 shells
  sandix        SANDIX: SMEX + impermeable soma sphere (f_s, r_s; D_s fixed 3.0)
  sandix_highb  SANDIX, 11 shells

    python analysis/cdmd_cohort/sphere_exchange_comparison/fit_regional.py [--workers 7]
Output: outputs/regional_fits.csv (never overwritten).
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
sys.path.insert(0, str(HERE.parent / "scripts"))
import models as M  # noqa: E402
from models import nm  # noqa: E402
from common import DERIV, OUTPUTS, PREP, REGIONS, get_geom, load_ras  # noqa: E402

OUT = HERE / "outputs" / "regional_fits.csv"
HIGHB = DERIV / "madi-prep-highb"
DELTA = 8.0
DIN = 3.0          # MADI D0 (library build_metadata D0_um2_ms)
DS = 3.0           # SANDI/SANDIX soma diffusivity convention
SESSIONS = [(f"sub-{i:03d}", "ses-01") for i in range(1, 15)]
B_REF = 4.25       # matched b for the k_io = 0 ratio diagnostic

# bounds
SX_LO = dict(d=1.0, vin=0.05, Dex=0.1, kio=0.0, Din=0.5)
SX_HI = dict(d=30.0, vin=0.99, Dex=3.0, kio=500.0, Din=3.0)
SD_LO = np.array([np.log(1.0), 0.1, 0.1, 0.1, 0.0, 1.0])     # log tex, Di, De, f, fs, rs
SD_HI = np.array([np.log(150.0), 3.5, 3.5, 0.9, 0.9, 12.0])


def load(sub, ses, keep, root):
    ys, bs, Ds = [], [], []
    s0_ref = None
    for D in (19, 49):
        f = root / sub / ses / "dwi" / f"{sub}_{ses}_part-real_acq-delta{D}_desc-shellavg_dwi.nii.gz"
        bv = np.loadtxt(str(f).replace(".nii.gz", ".bval")).ravel()
        data = load_ras(f, None, np.float64)[0]
        if s0_ref is None:
            s0_ref = data[..., 0]
        else:
            assert np.array_equal(data[..., 0], s0_ref)
        for j in np.flatnonzero(bv > 0):
            ys.append(data[..., j][keep])
            bs.append(bv[j] / 1000.0)
            Ds.append(float(D))
    return np.stack(ys, 1) / s0_ref[keep][:, None], np.array(bs), np.array(Ds)


# ------------------------------------------------------------------------------------------- sphere + exchange
def sx_model(d, vin, Dex, kio_s, b, Dl, Din=DIN, narrow=False, delta=DELTA):
    return M.sphere_exchange_signal(d, vin, Din, Dex, kio_s / 1000.0, b, Dl, delta, M.MU, nm.N_RAMP, narrow)


def fit_sx(y, b, Dl, variant, geom=None):
    names = ["d", "vin", "Dex", "kio"]
    fixed = {}
    if variant == "sx_Din":
        names = names + ["Din"]
    if variant == "sx_k0":
        names = ["d", "vin", "Dex"]
        fixed["kio"] = 0.0
    if variant == "sx_madigeom":
        names = ["Dex", "kio"]
        fixed.update(geom)
    if variant == "sx_madivi":
        names = ["d", "Dex", "kio"]
        fixed["vin"] = geom["vin"]
    narrow = variant == "sx_narrow"
    lo = [SX_LO[n] for n in names]
    hi = [SX_HI[n] for n in names]

    def full(p):
        q = dict(fixed, Din=DIN)
        q.update(zip(names, p))
        return q

    def res(p):
        q = full(p)
        return sx_model(q["d"], q["vin"], q["Dex"], q["kio"], b, Dl, q["Din"], narrow) - y

    starts = []
    for kio0 in (0.0, 20.0, 60.0, 150.0):
        for d0 in (6.0, 12.0, 20.0):
            for v0 in (0.5, 0.85):
                st = dict(d=d0, vin=v0, Dex=0.8, kio=kio0, Din=2.0)
                starts.append([min(max(st[n], l + 1e-6), h - 1e-6) for n, l, h in zip(names, lo, hi)])
    starts = [list(s) for s in {tuple(s) for s in starts}]
    best = None
    for x0 in starts:
        r = least_squares(res, x0, bounds=(lo, hi), x_scale="jac", max_nfev=2000)
        if best is None or r.cost < best.cost:
            best = r
    q = full(best.x)
    rms = float(np.sqrt(np.mean(best.fun ** 2)))
    # diagnostics: model ratio S(D49)/S(D19) at b 4.25 at the fitted parameters and with k_io = 0
    bb, DD = np.array([B_REF, B_REF]), np.array([19.0, 49.0])
    s = sx_model(q["d"], q["vin"], q["Dex"], q["kio"], bb, DD, q["Din"], narrow)
    s0 = sx_model(q["d"], q["vin"], q["Dex"], 0.0, bb, DD, q["Din"], narrow)
    tau = 1000.0 / q["kio"] if q["kio"] > 0 else np.inf
    t_diff_lim = q["d"] ** 2 / (60.0 * q["Din"])          # Jiang: tau_in = d/(6 P) + d^2/(60 D_in)
    P = q["d"] / (6.0 * (tau - t_diff_lim)) if np.isfinite(tau) and tau > t_diff_lim else np.nan   # um/ms
    at = {n: (abs(q[n] - SX_LO[n]) < 1e-3 * (SX_HI[n] - SX_LO[n]) and "lo") or
          (abs(q[n] - SX_HI[n]) < 1e-3 * (SX_HI[n] - SX_LO[n]) and "hi") or "" for n in names}
    return dict(d=q["d"], V_pL=np.pi * q["d"] ** 3 / 6 / 1000.0, vin=q["vin"], Din=q["Din"], Dex=q["Dex"],
                kio=q["kio"], tau_in=tau, Pm_um_s=P * 1000.0 if np.isfinite(P) else np.nan,
                ratio_fit=s[1] / s[0], ratio_k0=s0[1] / s0[0], rms=rms, n_starts=len(starts),
                at_bound=";".join(f"{k}:{v}" for k, v in at.items() if v))


# ------------------------------------------------------------------------------------------------- SMEX/SANDIX
def fit_smex(y, b, Dl):
    lo = [np.log(nm.LO[0]), nm.LO[1], nm.LO[2], nm.LO[3]]
    hi = [np.log(nm.HI[0]), nm.HI[1], nm.HI[2], nm.HI[3]]

    def res(p):
        return nm.smex_signal(np.exp(p[0]), p[1], p[2], p[3], b, Dl, DELTA, nm.XI, nm.WXI, nm.N_RAMP) - y

    best = None
    for t0 in (3.0, 15.0, 50.0, 120.0):
        for f0 in (0.25, 0.5, 0.75):
            r = least_squares(res, [np.log(t0), 2.5, 0.8, f0], bounds=(lo, hi), x_scale="jac")
            if best is None or r.cost < best.cost:
                best = r
    tex, Di, De, f = np.exp(best.x[0]), *best.x[1:]
    return dict(tex=tex, Di=Di, De=De, f=f, fs=0.0, rs=np.nan, rie=1000 * (1 - f) / tex, rex=1000 / tex,
                rms=float(np.sqrt(np.mean(best.fun ** 2))), tex_at_upper=tex > 0.999 * nm.HI[0])


def fit_sandix(y, b, Dl):
    def res(p):
        return M.sandix_signal(np.exp(p[0]), p[1], p[2], p[3], p[4], p[5], DS, b, Dl, DELTA, nm.XI, nm.WXI, M.MU,
                               nm.N_RAMP) - y

    best = None
    n = 0
    for t0 in (3.0, 15.0, 50.0, 120.0):
        for f0 in (0.3, 0.6):
            for fs0 in (0.05, 0.3):
                for rs0 in (4.0, 8.0):
                    n += 1
                    r = least_squares(res, [np.log(t0), 2.5, 0.8, f0, fs0, rs0], bounds=(SD_LO, SD_HI),
                                      x_scale="jac", max_nfev=3000)
                    if best is None or r.cost < best.cost:
                        best = r
    p = best.x
    tex = float(np.exp(p[0]))
    names = ["tex", "Di", "De", "f", "fs", "rs"]
    at = [nme + (":lo" if abs(v - l) < 1e-3 * (h - l) else ":hi") for nme, v, l, h in zip(names, p, SD_LO, SD_HI)
          if min(abs(v - l), abs(v - h)) < 1e-3 * (h - l)]
    return dict(tex=tex, Di=p[1], De=p[2], f=p[3], fs=p[4], rs=p[5], rie=1000 * (1 - p[3]) / tex, rex=1000 / tex,
                rms=float(np.sqrt(np.mean(best.fun ** 2))), tex_at_upper=tex > 0.999 * 150.0, n_starts=n,
                at_bound=";".join(at))


# ------------------------------------------------------------------------------------------------------ driver
def madi_geom():
    rm = pd.read_csv(OUTPUTS / "region_medians.csv")
    rm = rm[(rm.part == "real") & (rm.arm == "A8_all") & (rm.method == "bayes")]
    return {(r["sub"], r.ses, r.region): r for _, r in rm.iterrows()}


def run_session(args):
    sub, ses = args
    t0 = time.time()
    g = get_geom(sub, ses, "real")
    reg = g.regid[g.keep]
    data = {"std": load(sub, ses, g.keep, PREP), "highb": load(sub, ses, g.keep, HIGHB)}
    mg = madi_geom()
    rows = []
    for k, rname in enumerate(REGIONS, start=1):
        sel = reg == k
        if sel.sum() < 20:
            continue
        r_m = mg[(sub, ses, rname)]
        geom = dict(d=(6.0 * r_m.med_V * 1000.0 / np.pi) ** (1 / 3), vin=min(float(r_m.med_vi), 0.99))
        base = dict(sub=sub, ses=ses, region=rname, n_vox=int(sel.sum()), madi_kio=r_m.med_kio, madi_V=r_m.med_V,
                    madi_vi=r_m.med_vi, madi_rho=r_m.med_rho)
        for variant in ["sx", "sx_Din", "sx_narrow", "sx_k0", "sx_madigeom", "sx_madivi", "sx_highb", "smex", "smex_highb",
                        "sandix", "sandix_highb"]:
            Y, b, Dl = data["highb" if variant.endswith("highb") else "std"]
            y = Y[sel].mean(0)
            v = variant.replace("_highb", "")
            if v.startswith("sx"):
                r = fit_sx(y, b, Dl, v, geom)
            elif v == "smex":
                r = fit_smex(y, b, Dl)
            else:
                r = fit_sandix(y, b, Dl)
            rows.append(dict(base, variant=variant, n_shells=len(b), **r))
    print(f"{sub} {ses} done in {time.time() - t0:.0f} s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--sessions", type=int, default=len(SESSIONS), help="debug: first N sessions")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        print(f"[skip] {out} exists")
        return
    sess = SESSIONS[:a.sessions]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run_session, sess):
            rows += r
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
