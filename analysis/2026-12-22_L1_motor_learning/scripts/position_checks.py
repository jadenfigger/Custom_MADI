import sys, os, glob, json, numpy as np, pandas as pd, nibabel as nib, statsmodels.api as sm
from scipy import stats, ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_rois import HERE, R, path, masks
from predict import nets
F = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(HERE + "/work/raw/*.npz"))}; S = list(F); good = np.array([F[s]["r_rigid"].min() >= .85 for s in S])
C_ = HERE + "/work/position_cache.npz"
if not os.path.exists(C_):
    def pos(a):
        s, k = a; z = np.load(f"{R}/shells/{s}_ses-0{k}.npz"); x = z["S"][1]; af = z["affine"]; g = ndi.gaussian_filter(x, 1.5); m = g > .35 * np.percentile(g, 98)
        l, n = ndi.label(ndi.binary_erosion(m, iterations=2)); m = l == 1 + np.argmax(ndi.sum(m, l, range(1, n + 1))); area = m.sum((0, 1)) * 4.
        top = np.flatnonzero(area > 2000).max()                      # most superior slice with > 20 cm2 of tissue: vertex landmark, no registration used
        return top * af[2, 2] + af[2, 3], af[2, 3]
    J = [(s, k) for s in S for k in (1, 2, 3)]
    with ThreadPoolExecutor(3) as ex: V = np.array(list(ex.map(pos, J))).reshape(len(S), 3, 2)
    M, _ = masks(); gm = nib.load(glob.glob(R + "/diffusion/diff/brain_mask/*")[0]); aff = gm.affine; gmd = ndi.binary_dilation(np.asarray(gm.dataobj) > 0, iterations=2); ii = np.indices(gmd.shape); xyz = [aff[a, a] * ii[a] + aff[a, 3] for a in range(3)]; del ii
    box = lambda zlo, zhi, xlo, xhi, ylo, yhi: (xyz[2] > zlo) & (xyz[2] < zhi) & (np.abs(xyz[0]) > xlo) & (np.abs(xyz[0]) < xhi) & (xyz[1] > ylo) & (xyz[1] < yhi) & ~gmd
    T = {"WM superior": box(28, 50, 18, 32, -45, 15), "WM inferior": box(-12, 6, 22, 42, -65, -10), "Ventricle": box(8, 24, 2, 22, -40, 25)}
    def tis(s):
        X = np.stack([np.asarray(nib.load(path("MD", s, k)).dataobj, np.float32) * 1000 for k in (1, 2, 3)]); r = []
        for n, q in T.items():
            v = X[:, q]; sel = (v > 2.2).all(0) if n == "Ventricle" else ((v > .45) & (v < .85)).all(0); r.append(np.median(v[:, sel], 1) if sel.sum() > 50 else [np.nan] * 3)
        return r
    TI = np.array([tis(s) for s in S]); np.savez(C_, V=V, TI=TI, names=list(T))
Z = np.load(C_); V, TI = Z["V"], Z["TI"]; rz = np.stack([F[s]["rot"][:, 5] for s in S]); out = {"n": len(S), "n_good": int(good.sum())}
vz = V[..., 0] - V[:, :1, 0]
out["vertex displacement vs registration dz (r), 30min, 24h (good rigid)"] = [float(np.corrcoef(vz[good, k], rz[good, k])[0, 1]) for k in (1, 2)]
out["vertex height above isocentre mm, mean by session"] = V[..., 0].mean(0).tolist(); out["header z origin varies"] = float(V[..., 1].std())
d = pd.read_csv(HERE + "/work/roi_long.csv"); rows = []
def reg(y, x, lab, meth, k):
    ok = np.isfinite(y) & np.isfinite(x); f = sm.OLS(y[ok], sm.add_constant(x[ok])).fit(); ci = f.conf_int(); q = stats.ttest_1samp(y[ok], 0); r, p = stats.spearmanr(x[ok], y[ok])
    rows.append(dict(measure=lab, session=("30min", "24h", "24h-30min")[k], position=meth, n=ok.sum(), raw=y[ok].mean(), raw_p=q.pvalue, rho=r, rho_p=p, slope_per_10mm=10 * f.params[1], at_zero=f.params[0], lo=ci[0][0], hi=ci[0][1], p_at_zero=f.pvalues[0], R2=f.rsquared))
def Y(mp, r):
    P = d[d["map"] == mp].pivot(index="subject", columns=["mri_ses", "roi"], values="median").loc[S]
    if r in ("motor", "control", "motor-control"): N = [nets(P[k]) for k in (1, 2, 3)]; return np.column_stack([{"motor": m, "control": c, "motor-control": m - c}[r] for m, c in N])
    return np.column_stack([P[k][r] for k in (1, 2, 3)])
L = [("MD", r) for r in ("motor", "control", "motor-control", "published:fig_2c/m1:B", "published:fig_2c/parietal:B", "published:fig_2c/precuneus:B", "published:fig_2c/hippocampus:B")] + [(m, r) for m in ("FNEURITE", "FSOMA") for r in ("motor", "motor-control", "published:fig_2c/m1:B", "published:fig_2c/parietal:B", "published:fig_2c/precuneus:B", "published:fig_2c/hippocampus:B")]
SER = [(f"{m} {r.replace('published:fig_2c/', 'cluster ').replace(':B', '')}", (100 * Y(m, r) / Y(m, "motor" if r == "motor-control" else r)[:, :1]) if m == "MD" else 100 * Y(m, r)) for m, r in L] + [(f"MD {n}", 100 * TI[:, i] / TI[:, i, :1]) for i, n in enumerate(Z["names"])]
for lab, y in SER:
    for k, (a, b) in enumerate(((1, 0), (2, 0), (2, 1))):
        reg((y[:, a] - y[:, b])[good], (rz[:, a] - rz[:, b])[good], lab, "registration", k); reg(y[:, a] - y[:, b], vz[:, a] - vz[:, b], lab, "vertex landmark", k)
T = pd.DataFrame(rows); T.to_csv(HERE + "/results/position_checks.csv", index=False); json.dump(out, open(HERE + "/results/position_checks.json", "w"), indent=1)
pd.options.display.width = 250; print(json.dumps(out, indent=1)); print("MD in % of baseline, fractions in points"); print(T[T.session != "24h-30min"].round(3).to_string(index=False)); print(T[(T.session == "24h-30min") & T.measure.str.startswith("MD") & (T.position == "vertex landmark")].round(3).to_string(index=False))
