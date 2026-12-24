"""Voxel statistics + labels -> parcel tables for one visit. Usage: python -B parcels.py <study> <sub> <ses>"""
import sys, json, warnings
import numpy as np, nibabel as nib
from scipy.ndimage import binary_erosion
sys.path.insert(0, __file__.rsplit("scripts", 1)[0] + "scripts")
from common import *
from extract_visit import sh_basis
warnings.filterwarnings("ignore", category=RuntimeWarning)
study, s, e = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); t = tag(s, e)
Z = np.load(f"{study}/work/{t}_stats.npz"); keys = [tuple(k) for k in Z["keys"]]; K = {k: i for i, k in enumerate(keys)}
idx, shape = Z["idx"], tuple(Z["shape"]); n = idx.size
# volumes were streamed in Fortran order
sub = np.stack(np.unravel_index(idx, shape, order="F")); pos = -np.ones(int(np.prod(shape)), np.int64); pos[idx] = np.arange(n)
at = lambda vol: vol[sub[0], sub[1], sub[2]]
lp, lsrc = label_path(s, e, "dwi"); Li, L = load_int(lp); lab = at(L)
tp, tsrc = label_path(s, e, "t1"); Ti, T1 = load_int(tp); X, xsrc = vox2t1world(s, e); Tinv = np.linalg.inv(Ti.affine)
nlab_total = int(((L >= 1000) & (L < 3000)).sum()); cover = float(((lab >= 1000) & (lab < 3000)).sum() / nlab_total)
S0, b0D, mean = Z["S0"].astype(float), Z["b0D"], Z["mean"].astype(float)
s0 = {D: S0[b0D == D].mean(0) for D in (12, 15, 20, 27, 45)}; s0p = S0.mean(0)
s0nf = {D: (S0[b0D == D][1:] if (b0D == D).sum() > 1 else S0[b0D == D]).mean(0) for D in s0}
sh0 = Z["sh"][:, 0].astype(float) / np.sqrt(4 * np.pi); half = Z["half"].astype(float)
ln = lambda x: np.log(np.where(x > 0, x, np.nan))
# ventricular floor: voxels whose whole 6-neighbourhood is lateral ventricle
V = np.isin(L, VENT); Ve = binary_erosion(V); vent_n = int(Ve.sum()); vsel = at(Ve) if vent_n >= 10 else at(V)
floor = np.array([mean[i][vsel].mean() for i in range(len(keys))]); ventS0 = float(s0p[vsel].mean())
Lb = np.stack([ln(mean[i]) - ln(s0[k[0]]) for i, k in enumerate(keys)])
BT = [b for b in (1000, 2500, 5000, 7500, 10000) if (27, b) in K and (45, b) in K]
def tmap(sig, base): return {b: ln(sig[K[45, b]]) - ln(base[45]) - ln(sig[K[27, b]]) + ln(base[27]) for b in BT}
fl = np.array([f if k[1] >= 2500 else 0.0 for f, k in zip(floor, keys)])
TV = {"base": tmap(mean, s0), "C2": tmap(mean, {27: s0p, 45: s0p}), "C3": tmap(mean, s0nf), "C4": tmap(sh0, s0), "C5": tmap(mean - fl[:, None], s0),
      "half0": tmap(half[0], s0), "half1": tmap(half[1], s0)}
valid = np.all([v > 0 for v in s0.values()], 0) & np.all([np.isfinite(Lb[K[D, b]]) for D in (27, 45) for b in (1000, 2500, 5000) if (D, b) in K], 0)
adc = -(Lb[K[27, 1000]] + Lb[K[45, 1000]]) / 2 / 1.0  # um2/ms at b=1 ms/um2
# directional power (l=2), noise-debiased, relative to l=0
bv, bb, dd = np.loadtxt(dwi_base(s, e) + ".bvec"), np.loadtxt(dwi_base(s, e) + ".bval"), np.loadtxt(dwi_base(s, e) + ".delta")
R2 = np.full((len(keys), n), np.nan)
for i, k in enumerate(keys):
    B = sh_basis(bv[:, (dd == k[0]) & (bb == k[1])], 2 if Z["ndir"][i] < 30 else 4); G = B.T @ B; p = B.shape[1]; c = Z["sh"][i, :p].astype(float)
    sse = Z["sq"][i] * len(B) - np.einsum("iv,ij,jv->v", c, G, c); var = np.clip(sse, 0, None) / (len(B) - p)
    R2[i] = ((c[1:6] ** 2).sum(0) - var * np.diag(np.linalg.inv(G))[1:6].sum()) / c[0] ** 2
# tissue fractions from T1w labels, 5x5x5 points per voxel, with optional shift (mm, T1w world)
g = (np.arange(5) - 2) / 5; off = np.stack(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1)
near = np.flatnonzero(lab > 0)
def carried(shift=(0, 0, 0)):
    P = X[:3, :3] @ sub + X[:3, 3:] + np.array(shift, float)[:, None]; return lookup(T1, Tinv, P)
def fractions():
    gm, wm, cs = (np.full(n, np.nan) for _ in range(3)); acc = np.zeros((3, near.size))
    for o in off.T:
        v = lookup(T1, Tinv, X[:3, :3] @ (sub[:, near] + o[:, None]) + X[:3, 3:])
        acc += [(v >= 1000) & (v < 3000), np.isin(v, WM), np.isin(v, CSF)]
    gm[near], wm[near], cs[near] = acc / off.shape[1]; return gm, wm, cs
gm, wm, cs = fractions(); pure = (gm >= 0.7) & (wm <= 0.1)
H = [(h, c) for h in (1, 2) for c in CODES]; rows = {}
def parc(vals, l, mask, f=np.nanmedian):
    out = np.full(len(H), np.nan)
    for j, (h, c) in enumerate(H):
        q = (l == h * 1000 + c) & mask
        if q.any(): out[j] = f(vals[q]) if np.isfinite(vals[q]).any() else np.nan
    return out
def put(name, l, mask, tv): rows[name] = np.stack([parc(tv[b], l, mask) if b in tv else np.full(len(H), np.nan) for b in (1000, 2500, 5000, 7500, 10000)], 1)
for v in TV: put(v, lab, valid, TV[v])
put("C6", lab, valid & pure, TV["base"]); put("C7", lab, valid & (adc < 1.2), TV["base"])
put("T1lab", carried(), valid, TV["base"])
for a in range(3):
    for sg in (-1, 1):
        sft = [0, 0, 0]; sft[a] = sg; put(f"C9_{'xyz'[a]}{'+' if sg>0 else '-'}", carried(sft), valid, TV["base"])
c10 = np.full((len(H), 5), np.nan)
for j, (h, c) in enumerate(H):
    q = (lab == h * 1000 + c) & valid
    if q.any():
        for bi, b in enumerate((1000, 2500, 5000, 7500, 10000)):
            if b in BT: c10[j, bi] = np.log(mean[K[45, b]][q].mean() / s0[45][q].mean()) - np.log(mean[K[27, b]][q].mean() / s0[27][q].mean())
rows["C10"] = c10
cnt = lambda m, l=lab: np.array([((l == h * 1000 + c) & m).sum() for h, c in H])
Lp = np.stack([parc(Lb[i], lab, valid) for i in range(len(keys))], 1); R2p = np.stack([parc(R2[i], lab, valid) for i in range(len(keys))], 1)
npos = np.stack([np.array([(mean[i][lab == h * 1000 + c] <= 0).mean() for h, c in H]) for i in range(len(keys))], 1)
nposdir = np.array([Z["npos"][i][(lab >= 1000) & (lab < 3000)].mean() / Z["ndir"][i] for i in range(len(keys))])
aff = Ti.affine; zf = np.abs(np.linalg.det(aff[:3, :3])) ** (1 / 3); thick = np.full(len(H), np.nan); cen = np.full((len(H), 3), np.nan); iswm = np.isin(T1, (2, 41))
for j, (h, c) in enumerate(H):
    m = T1 == h * 1000 + c
    if not m.any(): continue
    ii = np.argwhere(m); cen[j] = nib.affines.apply_affine(aff, ii.mean(0)); lo, hi = np.maximum(ii.min(0) - 1, 0), ii.max(0) + 2
    sl = tuple(slice(x, y) for x, y in zip(lo, hi)); mm, ww = m[sl], iswm[sl]; faces = 0
    for ax in range(3):
        a0 = [slice(None)] * 3; a1 = [slice(None)] * 3; a0[ax] = slice(None, -1); a1[ax] = slice(1, None); a0, a1 = tuple(a0), tuple(a1)
        faces += (mm[a0] & ww[a1]).sum() + (mm[a1] & ww[a0]).sum()
    thick[j] = m.sum() * zf / max(faces, 1)
b0rel = np.stack([parc(s0[D] / s0[45], lab, valid) for D in (12, 15, 20, 27, 45)], 1)
first = {str(D): (float(np.median((S0[b0D == D][0] / S0[b0D == D][1:].mean(0))[valid & (lab >= 1000) & (lab < 3000)])) if (b0D == D).sum() > 1 else None) for D in s0}
ctxT = {k: [float(np.nanmedian(TV["base"][b][np.isin(lab, v) & valid])) if b in BT else None for b in (1000, 2500, 5000, 7500, 10000)] for k, v in CONTEXT.items()}
extra = {}
np_ = f"{deriv(s,e)}dwi/{t}_desc-noisemap_dwi.nii.gz"
if os.path.exists(np_): extra["sigma"] = parc(at(np.asarray(nib.load(np_).dataobj, float)), lab, valid); extra["s0"] = parc(s0p, lab, valid)
np.savez(f"{study}/work/{t}_parcels.npz", **{f"T_{k}": v for k, v in rows.items()}, L=Lp, R2=R2p, keys=np.array(keys), n=cnt(valid), n_label=cnt(np.ones(n, bool)), n_pure=cnt(valid & pure),
         n_adc=cnt(valid & (adc < 1.2)), gm=parc(gm, lab, valid, np.nanmean), wm=parc(wm, lab, valid, np.nanmean), csf=parc(cs, lab, valid, np.nanmean), adc=parc(adc, lab, valid),
         s0=parc(s0p, lab, valid), b0rel=b0rel, npos=npos, thick=thick, cen=cen, floor=floor, **{f"x_{k}": v for k, v in extra.items()})
json.dump(dict(visit=t, dwi_labels=lsrc, t1_labels=tsrc, transform=xsrc, mask_label_coverage=cover, vent_eroded_voxels=vent_n, vent_S0=ventS0,
               floor_fraction_of_cortical_S0={f"b{k[1]}_D{k[0]}": round(float(f / np.median(s0p[(lab >= 1000) & (lab < 3000) & valid])), 5) for k, f in zip(keys, floor)},
               nonpositive_single_image_fraction={f"b{k[1]}_D{k[0]}": round(float(x), 5) for k, x in zip(keys, nposdir)}, first_b0_ratio=first, context_T=ctxT),
          open(f"{study}/work/{t}_qc.json", "w"), indent=1)
print(t, lsrc, tsrc, xsrc, "coverage", round(cover, 4), "min n", cnt(valid).min(), "vent", vent_n)
