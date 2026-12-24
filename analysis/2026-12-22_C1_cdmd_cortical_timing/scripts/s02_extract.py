"""One streaming pass per 4D image. Saves (a) voxel shell means for two balanced direction halves, all brain voxels, signed values kept;
(b) per-volume mean raw signal in each primary parcel mask, plus ventricle / deep WM / air masks.
usage: s02_extract.py k n     (k-th of n interleaved job lists)"""
import sys, json, time, numpy as np, nibabel as nib
from c1common import *
sys.path.insert(0, str(REPO / "scripts"))
from prepare_cdmd_inputs import iter_volumes

def sh4(v):
    x, y, z = v; r = [np.ones_like(x), x*y, x*z, y*z, x*x-y*y, 3*z*z-1]
    r += [x**4+y**4-6*x*x*y*y, x*y*(x*x-y*y), z*x*(x*x-3*y*y), z*y*(3*x*x-y*y), (7*z*z-1)*(x*x-y*y), (7*z*z-1)*x*y, z*x*(7*z*z-3), z*y*(7*z*z-3), 35*z**4-30*z*z+3]
    r = np.array(r); r[1:] /= np.sqrt((r[1:]**2).mean(1, keepdims=True)); return r

def halves(v, rng, tries=3000):
    n = v.shape[1]; Y = sh4(v)[1:]; w = np.r_[np.full(5, 3.), np.ones(9)][:, None]; best = (1e9, None)
    for _ in range(tries):
        h = np.zeros(n, bool); h[rng.permutation(n)[:n//2]] = True
        c = (((Y[:, h].mean(1) - Y[:, ~h].mean(1))[:, None] * w)**2).sum()
        if c < best[0]: best = (c, h)
    return best[1]

def primary_mask(a, part):
    """parcel index 1..NP or 0: released DWI label = dominant parcel, own-parcel fraction>=.5, brain, >=2 voxels inside the lateral slab edge"""
    seg, fd, dom, fc = a[part+"_seg"], a[part+"_fd"], a[part+"_dom"], a[part+"_fc"]; shp = a[part+"_shape"]
    x = np.broadcast_to(np.arange(shp[0])[:, None, None], tuple(shp)).reshape(-1)
    ok = (seg > 0) & (seg == dom) & (fd >= .5) & (x >= 2) & (x < shp[0] - 2)
    return np.where(ok, seg, 0), x

def main(s, e, part):
    fo = WORK / f"sig_{s}_{e}_{part}.npz"
    if fo.exists(): return
    t0 = time.time(); a = np.load(WORK / f"anat_{s}_{e}.npz"); p = dwi_path(s, e, part); img = nib.load(str(p)); shp = img.shape[:3]
    st = str(p)[:-7]; b = np.loadtxt(st+".bval").ravel(); D = np.loadtxt(st+".delta").ravel(); v = np.loadtxt(st+".bvec")
    key = [(0, 0) if x < 50 else (int(d), int(round(x/50)*50)) for x, d in zip(b, D)]
    sid = np.array([SHELLS.index(k) for k in key]); half = np.zeros(len(b), int); w0 = np.zeros(len(b))
    rng = np.random.default_rng(7)
    for k in range(17):
        i = np.flatnonzero(sid == k)
        if k == 0: half[i[1::2]] = 1; w0[i] = 1/len(i); continue
        u = v[:, i] / np.linalg.norm(v[:, i], axis=0); half[i[halves(u, rng)]] = 1
        w0[i] = np.linalg.pinv(sh4(u).T)[0]          # least-squares l=0 (powder) weights, lmax 4
    bm, _ = load_lab(DER/s/e/"dwi"/f"{s}_{e}_{pre(part)}space-dwi_desc-brain_mask.nii.gz")
    g = {k: a[f"{part}_{k}"] for k in ("fg", "fw", "fc", "fo", "fv", "fd")}
    keep = (bm.reshape(-1) > 0) | (g["fg"] > 0); vox = np.flatnonzero(keep)
    pm, x = primary_mask(a, part); pm = np.where(bm.reshape(-1) > 0, pm, 0)
    cols = [np.flatnonzero(pm == q + 1) for q in range(NP)]
    vent = np.flatnonzero(g["fv"] >= .99); dwm = np.flatnonzero(g["fw"] >= .99)
    air = np.flatnonzero((bm.reshape(-1) == 0) & (g["fg"] + g["fw"] + g["fo"] == 0) & (np.indices(shp)[2].reshape(-1) > shp[2]*.85))
    cols += [vent, dwm, air]
    acc = np.zeros((2, 17, len(vox)), np.float64); n = np.zeros((2, 17)); ser = np.full((len(b), NP+3), np.nan); neg = np.zeros((17, NP+3))
    b0s = np.zeros(len(vox)); b0s2 = np.zeros(len(vox))
    for i, vol in iter_volumes(img):
        f = np.asarray(vol, np.float32).reshape(-1)      # C order, matches anatomy arrays
        z = f[vox]; acc[half[i], sid[i]] += z; n[half[i], sid[i]] += 1
        if sid[i] == 0: b0s += z; b0s2 += z.astype(np.float64)**2
        for q, c in enumerate(cols):
            if len(c): ser[i, q] = f[c].mean(dtype=np.float64); neg[sid[i], q] += (f[c] < 0).mean()
    n0 = n[:, 0].sum(); sd0 = np.sqrt(np.maximum(b0s2/n0 - (b0s/n0)**2, 0)*n0/(n0-1))
    np.savez(fo, vox=vox, half=(acc/n[:, :, None]).astype(np.float32), n=n, ser=ser, sid=sid, hv=half, w0=w0, pm=pm[vox], sd0=sd0.astype(np.float32),
             nvox=np.array([len(c) for c in cols]), neg=neg / n.sum(0)[:, None], bvec=v)
    print(s, e, part, "ok %.0fs" % (time.time()-t0), flush=True)

if __name__ == "__main__":
    k, m = int(sys.argv[1]), int(sys.argv[2])
    jobs = [(s, e, p) for p in ("real", "mag") for s, e in SESSIONS]
    for j in jobs[k::m]: main(*j)
