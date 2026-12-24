"""Gate 2. Expected effect. Physics (coil field) against L1's saved parcel MD (400 parcels, 26 people, 3 sessions) and saved vertex heights. No CDMD signal."""
import json, glob, os
from p1common import *
from coil import bscale
from scipy import ndimage as ndi
from skimage.morphology import convex_hull_image
import pandas as pd
O = {}; rng = np.random.default_rng(0)
print("coil b-scale on axis (x=y=0):", {int(z): round(float(bscale(np.array([[0., 0, z]]))[0]), 3) for z in range(0, 121, 10)}); O["bscale_on_axis"] = {int(z): float(bscale(np.array([[0., 0, z]]))[0]) for z in range(0, 121, 10)}
g = np.array([[x, y, z] for x in (-50, 0, 50) for y in (-60, 0, 60) for z in np.arange(0, 100, 5.)]); lb = np.log(bscale(g)); A = np.column_stack([np.ones(len(g)), g[:, 2]**2, g[:, 0]**2 + g[:, 1]**2]); co = np.linalg.lstsq(A, lb, rcond=None)[0]; O["c_z2_per_mm2"], O["c_rho2_per_mm2"] = float(co[1]), float(co[2]); O["R2_quadratic"] = float(1 - ((lb - A @ co)**2).sum()/((lb - lb.mean())**2).sum()); print("ln b ~ z^2:", co[1:], "R2", O["R2_quadratic"])
# L1 geometry
AT = REPO/"data/external/griffa_zenodo_20527091/atlases"; t = pd.read_csv(AT/"Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.Centroid_RAS.csv"); xyz = t[["R", "A", "S"]].values.astype(float)
im = nib.load(str(AT/"Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.nii.gz")); at = np.asarray(im.dataobj) > 0; ar = [convex_hull_image(at[:, :, k]).sum() if at[:, :, k].sum() > 50 else 0 for k in range(at.shape[2])]; Stop = float(np.flatnonzero(np.array(ar) > 2000).max()*im.affine[2, 2] + im.affine[2, 3]); O["MNI_top_20cm2"] = Stop
Z = np.load(L1/"work/position_cache.npz"); V = Z["V"][..., 0]; F = sorted(glob.glob(str(L1/"work/raw/*.npz"))); S = [os.path.basename(f)[:-4] for f in F]; P = np.load(L1/"work/parcels.npz"); subs = list(P["subs"]); MD = P["MD"][[subs.index(s) for s in S]]; lm = np.log(MD); print("n", len(S), "MNI top", Stop, "L1 vertex heights", V.min().round(1), V.max().round(1))
def pred(scale=.93, yoff=0., xs=.93):
    p = np.zeros((26, 3, 400))
    for i in range(26):
        for k in range(3): r = np.column_stack([xyz[:, 0]*xs, xyz[:, 1]*xs + yoff, V[i, k] - scale*(Stop - xyz[:, 2])]); p[i, k] = np.log(bscale(r))
    return p
def slope(p, y, k, icpt, sel=slice(None)):
    a, b = p[:, k][:, sel] - p[:, 0][:, sel], y[:, k][:, sel] - y[:, 0][:, sel]; ok = np.isfinite(b)
    a = np.where(ok, a, np.nan); b = np.where(ok, b, np.nan)
    if icpt: a, b = a - np.nanmean(a, 1, keepdims=True), b - np.nanmean(b, 1, keepdims=True)
    return a, b
def boot(a, b, n=4000):
    x, y = np.nansum(a*a, 1), np.nansum(a*b, 1); e = y.sum()/x.sum(); j = rng.integers(0, len(x), (n, len(x))); q = y[j].sum(1)/x[j].sum(1); return [float(e), *np.percentile(q, [2.5, 97.5]).tolist(), float(q.std())]
p0 = pred(); R = {}
for nm, k in (("30min", 1), ("24h", 2)):
    for ic in (True, False): R[f"{nm} intercept={ic}"] = boot(*slope(p0, lm, k, ic))
A_, B_ = zip(*(slope(p0, lm, k, True) for k in (1, 2))); R["both, intercept"] = boot(np.hstack(A_), np.hstack(B_)); 
A2, B2 = zip(*(slope(p0, lm, k, False) for k in (1, 2))); R["both, no intercept"] = boot(np.hstack(A2), np.hstack(B2))
for lab, kw in (("yoff+20", dict(yoff=20)), ("yoff-20", dict(yoff=-20)), ("zscale .85", dict(scale=.85)), ("zscale 1.0", dict(scale=1.))): q = pred(**kw); a, b = zip(*(slope(q, lm, k, True) for k in (1, 2))); R["both, intercept, " + lab] = boot(np.hstack(a), np.hstack(b))
O["beta_L1 (MD change per predicted ln b change)"] = R; [print(k, np.round(v, 3)) for k, v in R.items()]
# height dependence seen directly in L1: slope of MD change on dz within parcel-height bands, against the coil
dz = np.concatenate([V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]]); D = np.concatenate([lm[:, 1] - lm[:, 0], lm[:, 2] - lm[:, 0]]); PP = np.concatenate([p0[:, 1] - p0[:, 0], p0[:, 2] - p0[:, 0]]); hm = (V.mean() - .93*(Stop - xyz[:, 2])); ed = [-40, -10, 10, 30, 45, 60, 75, 100]; bands = []
for lo, hi in zip(ed[:-1], ed[1:]):
    m = (hm >= lo) & (hm < hi)
    if m.sum() < 8: continue
    s = np.polyfit(dz, np.nanmean(D[:, m], 1), 1); c = np.polyfit(dz, PP[:, m].mean(1), 1); bands.append([float(hm[m].mean()), int(m.sum()), float(1000*s[0]), float(1000*c[0])])
O["L1_height_bands [height mm, n parcels, observed %/10mm, coil %/10mm]"] = bands; print("height  n  L1 %/10mm  coil %/10mm"); [print(np.round(b, 2)) for b in bands]
O["L1_vertex_mean"] = float(V.mean()); O["L1_vertex_range"] = [float(V.min()), float(V.max())]
json.dump(O, open(RES/"expected_effect.json", "w"), indent=1)
