"""Gate 2, blinded. Same-tissue 16 mm blocks in both sessions (defined in ses-01 space, carried by the rigid transform); per-volume block means.
SAVED: geometry, tissue fractions and RELATIVE residuals within each shell (each shell divided by its own mean). No MD, no shell mean, nothing comparable between sessions.
usage: a5_blocks_noise.py k n"""
import sys, gzip, json
from p1common import *
from coil import bscale
CUBE = 16.; TH = dict(ctx=("fg", .6), wm=("fw", .9), vent=("fv", .9)); MINV = dict(ctx=25, wm=40, vent=15)
def geom(s):
    """voxel sets per block for both sessions: [(tissue, i,j,k)], voxel index and block id"""
    Td = np.array(json.load(open(RES/f"shift_{s}.json"))["DWI_ses1_to_ses2"]); G = []
    for q, e in enumerate(SES):
        a = np.load(C1W/f"anat_{s}_{e}.npz"); sh, aff = a["real_shape"], a["real_aff"]; ijk = np.stack(np.meshgrid(*[np.arange(n) for n in sh], indexing="ij"), -1).reshape(-1, 3); r = ijk @ aff[:3, :3].T + aff[:3, 3]
        r1 = r if q == 0 else (r - Td[:3, 3]) @ Td[:3, :3]            # inverse rigid: position in ses-01 space
        edge = (ijk[:, 0] >= 2) & (ijk[:, 0] < sh[0] - 2) & (ijk[:, 2] >= 2) & (ijk[:, 2] < sh[2] - 2); G.append((r, np.floor(r1/CUBE).astype(int), {t: (a["real_" + f] >= th) & edge for t, (f, th) in TH.items()}, a["real_fg"], a["real_fw"], a["real_fc"] + a["real_fv"], sh))
    keys = []; ids = [np.full(len(G[q][0]), -1) for q in (0, 1)]
    for t in TH:
        c = [dict(zip(*map(lambda v: list(map(tuple, v)) if v.ndim > 1 else v.tolist(), np.unique(G[q][1][G[q][2][t]], axis=0, return_counts=True)))) if G[q][2][t].any() else {} for q in (0, 1)]
        for b in sorted(set(c[0]) & set(c[1])):
            if min(c[0][b], c[1][b]) >= MINV[t]: keys.append((t, *b))
        if t == "vent" and not any(k[0] == "vent" for k in keys): pass
    for q in (0, 1):
        look = {k: i for i, k in enumerate(keys)}
        for t in TH:
            v = np.flatnonzero(G[q][2][t]); ids[q][v] = [look.get((t, *b), -1) for b in map(tuple, G[q][1][v])]
    return keys, ids, G
def bmean(x, id_, n): m = id_ >= 0; return np.bincount(id_[m], x[m], n)/np.bincount(id_[m], minlength=n)
def main(s):
    keys, ids, G = geom(s); n = len(keys); out = dict(tissue=np.array([k[0] for k in keys]), cube=np.array([k[1:] for k in keys]))
    for q, e in enumerate(SES):
        r = G[q][0]; m = ids[q] >= 0; lb = np.zeros(len(r)); lb[m] = np.log(bscale(r[m])); out[f"lb{q}"] = bmean(lb, ids[q], n); out[f"r{q}"] = np.stack([bmean(r[:, j], ids[q], n) for j in range(3)], 1); out[f"nv{q}"] = np.bincount(ids[q][m], minlength=n)
        out[f"z2{q}"] = bmean(r[:, 2]**2, ids[q], n)
        for f, v in zip(("fg", "fw", "fc"), G[q][3:6]): out[f"{f}{q}"] = bmean(v, ids[q], n)
        p = dwi(s, e); b = np.loadtxt(str(p).replace(".nii.gz", ".bval")).ravel(); d = np.loadtxt(str(p).replace(".nii.gz", ".delta")).ravel(); bv = np.loadtxt(str(p).replace(".nii.gz", ".bvec")); bv = bv if bv.shape[0] == 3 else bv.T
        use = [(0, 0), (19, 50), (19, 350), (19, 800), (49, 200), (49, 950)]; want = np.zeros(len(b), bool)
        for D_, B_ in use: want |= (b == B_) & ((d == D_) | (B_ == 0))
        last = np.flatnonzero(want).max(); nv = int(np.prod(G[q][6])); Y = np.full((len(b), n), np.nan)
        with gzip.open(p, "rb") as g:
            h = nib.Nifti1Header.from_fileobj(g, check=False); g.read(int(h["vox_offset"]) - g.tell()); assert h.get_data_dtype() == np.float32
            for v in range(last + 1):
                buf = g.read(nv*4)
                if want[v]: Y[v] = bmean(np.frombuffer(buf, "<f4").reshape(G[q][6], order="F").reshape(-1).astype(float), ids[q], n)
        for D_, B_ in use:
            i = np.flatnonzero((b == B_) & ((d == D_) | (B_ == 0))); y = Y[i]/Y[i].mean(0)
            if B_: g_ = bv[:, i].T; X = np.column_stack([np.ones(len(i)), g_[:, 0]**2 - 1/3, g_[:, 1]**2 - 1/3, g_[:, 0]*g_[:, 1], g_[:, 0]*g_[:, 2], g_[:, 1]*g_[:, 2]])
            else: X = np.ones((len(i), 1))
            e_ = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]; out[f"res{q}_{D_}_{B_}"] = (e_*np.sqrt(len(i)/(len(i) - X.shape[1]))).astype(np.float32)
    np.savez_compressed(WORK/f"noise_{s}.npz", **out); print(s, {t: int((out["tissue"] == t).sum()) for t in TH}, "relative SE of b=800 mean, median %", {t: round(100*float(np.median(out["res0_19_800"][:, out["tissue"] == t].std(0)/32**.5)), 2) for t in TH if (out["tissue"] == t).any()}, flush=True)
if __name__ == "__main__":
    k, n = map(int, sys.argv[1:3]); [main(s) for s in SUBS[k::n]]
