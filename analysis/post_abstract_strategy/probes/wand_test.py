"""WAND (delta 7 ms; Delta 18/30/42/55 ms; two b per Delta; magnitude; one scanner, one session, one TE): within-subject check of
the diffusion-time dependence and of whether the fitted cell size depends on which diffusion times are used.
Needs work/wand_<sub>_maps.npz from multi_run_prep.py.  Run: PYTHONUTF8=1 python .../wand_test.py sub-00395 [sub-01187]
Caveats: no b = 50 shell, so the per-volume noise comes from the odd/even split of the Delta 18, b = 2200 shell (inflated by
anisotropy) and is cross-checked against the magnitude floor in CSF; raw data (no eddy/distortion correction).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas
from window_test import corrections

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
lib = pas.Lib(pas.WORK / "lib_d7_D18-30-42-55_allb_rhoV2x.npz"); libC = pas.Lib(pas.WORK / "lib_d8_D19-49_allb_rhoV2x.npz")
SH = [(18., 2200.), (18., 4400.), (30., 4000.), (30., 8000.), (42., 5800.), (42., 11600.), (55., 7750.), (55., 15500.)]
TT = {18.: 18 - 7 / 3, 30.: 30 - 7 / 3, 42.: 42 - 7 / 3, 55.: 55 - 7 / 3}
FITS = {"all 7 (b<=11600)": [0, 1, 2, 3, 4, 5, 6], "Delta 18+30 (4)": [0, 1, 2, 3], "Delta 30+42+55 (5)": [2, 3, 4, 5, 6], "Delta 18+42 (4)": [0, 1, 4, 5],
        "Delta 30+55 (3)": [2, 3, 6], "no b>8000: 18+30+42lo+55 (6)": [0, 1, 2, 3, 4, 6]}
rows = []; mf = []
for sub in sys.argv[1:] or ["sub-00395"]:
    z = np.load(pas.WORK / f"wand_{sub}_maps.npz"); sh = [tuple(x) for x in z["shells"]]; key = {(round(D), round(b / 50) * 50): i for i, (D, b) in enumerate(sh)}
    ix = [key[(round(D), round(b / 50) * 50)] for D, b in SH]
    b0 = z["b0"]; mask = ndi.binary_erosion(ndi.binary_fill_holes(b0 > 0.3 * np.percentile(b0, 98)), iterations=2); idx = np.flatnonzero(mask.ravel())
    n = int(z["n_dirs"][ix[0]]); sigmap = np.sqrt(ndi.uniform_filter(z["halfdiff"][ix[0]].astype(float) ** 2, 5)) * np.sqrt(n) / 2
    mean = z["mean"][ix].reshape(8, -1)[:, idx].astype(float); msq = z["msq"][ix].reshape(8, -1)[:, idx].astype(float); sg = sigmap.ravel()[idx]
    csf = (mean[0] < 0.06) & (b0.ravel()[idx] > np.percentile(b0.ravel()[idx], 80))
    sig_csf = np.median(mean[5][csf]) / 1.2533 if csf.sum() > 50 else np.nan
    print(f"\n=== {sub}: shells {sh}; shifts (mm) {np.round(z['shifts'], 2).tolist()}; {mask.sum()} mask voxels ===")
    print(f"   per-volume sigma: half-split of D18 b2200, median in mask {np.median(sg):.4f}; CSF floor estimate (relative to CSF b0) {sig_csf:.4f} from {int(csf.sum())} voxels")
    for scale, lab in ((1.0, "sigma as estimated"), (0.8, "sigma x0.8 (anisotropy-deflated)")):
        cor = corrections(mean, msq, sg * scale)
        v = cor["2nd-moment"]; r = (v[1] > 0.045) & (v[1] < 0.12) & (v[0] > 0.15) & (v[0] < 0.30)
        for cname in ("2nd-moment", "rice-mean", "none"):
            m = np.median(cor[cname][:, r], 1)
            s18 = lambda b: float(np.exp(np.interp(b, [2200., 4400.], np.log(m[0:2])))); s30 = lambda b: float(np.exp(np.interp(b, [4000., 8000.], np.log(m[2:4]))))
            s42 = lambda b: float(np.exp(np.interp(b, [5800., 11600.], np.log(m[4:6]))))
            nu1 = -np.log(m[2] / s18(4000.)) / np.log(TT[30.] / TT[18.]); nu2 = -np.log(m[4] / s30(5800.)) / np.log(TT[42.] / TT[30.])
            nu3 = -np.log(m[6] / s30(7750.)) / np.log(TT[55.] / TT[30.]); nu4 = -np.log(m[6] / s42(7750.)) / np.log(TT[55.] / TT[42.])
            mf.append(dict(sub=sub, sigma=lab, correction=cname, n_vox=int(r.sum()), **{f"D{int(D)}b{int(b)}": m[i] for i, (D, b) in enumerate(SH)},
                           nu_18to30_b4000=nu1, nu_30to42_b5800=nu2, nu_30to55_b7750=nu3, nu_42to55_b7750=nu4))
            for fname, cols in FITS.items():
                shf = [SH[i] for i in cols]; L = lib.signals(shf)
                for mode, amp in (("a=1", None), ("a free", (0.8, 1.25))):
                    c, i, a = pas.profile_chi2(m[cols][None, :], L, np.full(len(cols), pas.SIGMA_M), amp)
                    tg = np.sqrt(np.prod([TT[D] for D in sorted({D for D, _ in shf})][::max(1, len({D for D, _ in shf}) - 1)]))
                    rows.append(dict(sub=sub, sigma=lab, correction=cname, fit=fname, mode=mode, t_geo=tg, kio=lib.kio[i[0]], rho=lib.rho[i[0]], V=lib.V[i[0]], vi=lib.vi[i[0]],
                                     amp=a[0], chi2=c[0]))
M = pd.DataFrame(mf); M.to_csv(pas.WORK / "wand_modelfree.csv", index=False)
print("\n=== class-median signals and power-law exponents nu (S ~ t^-nu at fixed b) ==="); print(M.round(4).to_string(index=False))
F = pd.DataFrame(rows); F.to_csv(pas.WORK / "wand_fits.csv", index=False)
print("\n=== library fits by subset of diffusion times (class median; sigma as estimated) ===")
for cname in ("2nd-moment", "rice-mean"):
    for mode in ("a=1", "a free"):
        d = F[(F.correction == cname) & (F["mode"] == mode) & (F.sigma == "sigma as estimated")]
        print(f"\n--- correction {cname}, {mode} ---"); print(d[["sub", "fit", "t_geo", "kio", "rho", "V", "vi", "amp", "chi2"]].round(3).to_string(index=False))
d = F[(F.correction == "2nd-moment") & (F["mode"] == "a=1")].pivot_table(index=["sub", "sigma"], columns="fit", values="V", sort=False)
print("\n--- fitted V (pL) by subset; tracking predicts V(18+30)/V(30+42+55) ~ (20.8/38.2)^1.5 = 0.40 ---"); print(d.round(3).to_string())
