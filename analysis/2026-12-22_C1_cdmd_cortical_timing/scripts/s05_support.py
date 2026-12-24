"""Parcel sphere centroids, proxy validation on the one participant with surfaces (sub-002), and a b-vector rotation motion proxy. No diffusion intensities."""
import json, numpy as np, nibabel as nib, pandas as pd
from scipy.spatial.transform import Rotation as Ro
from c1common import *
FS = RAW/"derivatives/fastsurfer/sub-002"; A, Aa = load_lab(seg_t1("sub-002", "ses-01")); iA = np.linalg.inv(Aa)
xyz = np.full((NP, 3), np.nan); rows = []; sm = {}
an = np.load(WORK/"anat_sub-002_ses-01.npz")
from s03_parcels import thickness
tp = thickness("sub-002", "ses-01")
for hi, h in enumerate(("lh", "rh")):
    w, f, info = nib.freesurfer.read_geometry(str(FS/f"surf/{h}.white"), read_metadata=True); pi = nib.freesurfer.read_geometry(str(FS/f"surf/{h}.pial"))[0]
    sp = nib.freesurfer.read_geometry(str(FS/f"surf/{h}.sphere.reg"))[0]; th = nib.freesurfer.read_morph_data(str(FS/f"surf/{h}.thickness")); cu = nib.freesurfer.read_morph_data(str(FS/f"surf/{h}.curv"))
    votes = []
    for fr in (.3, .5, .7):
        q = np.round((w+fr*(pi-w)+info["cras"]) @ iA[:3, :3].T+iA[:3, 3]).astype(int); votes.append(A[q[:, 0], q[:, 1], q[:, 2]])
    lab = np.zeros(len(w), int)
    for v in votes[::2]+votes[1:2]: k = np.isin(v, LABELS) & (v//1000 == hi+1); lab[k] = v[k]
    sm[h] = lab; u = sp/np.linalg.norm(sp, axis=1, keepdims=True)
    lb = {n: np.isin(np.arange(len(w)), nib.freesurfer.read_label(str(FS/f"label/{h}.{n}_exvivo.thresh.label"))) for n in ("V1", "V2", "BA3a", "BA3b", "BA1", "BA2", "BA4a", "BA4p", "BA6")}
    for p in np.flatnonzero(HEMI == "LR"[hi]):
        m = lab == LABELS[p]; c = u[m].mean(0); xyz[p] = c/np.linalg.norm(c)
        rows.append((HEMI[p], NAME[p], int(m.sum()), th[m].mean(), tp[p], cu[m].mean(), an["curv"][p], *[float(lb[n][m].mean()) for n in lb]))
d = pd.DataFrame(rows, columns=["hemi", "parcel", "n_vertices", "fs_thickness", "proxy_thickness", "fs_curv", "proxy_curv"]+[f"frac_{n}" for n in lb]); d.to_csv(TAB/"sub002_proxy_validation.csv", index=False)
print("thickness r", d.fs_thickness.corr(d.proxy_thickness), "curv r", d.fs_curv.corr(d.proxy_curv)); print(d[d.parcel.isin(["pericalcarine", "postcentral", "precentral"])].round(2).to_string())
np.savez(WORK/"centroids.npz", xyz=xyz, lh=sm["lh"], rh=sm["rh"])
bv = {}
for s, e in SESSIONS: bv[f"{s}_{e}"] = np.loadtxt(str(dwi_path(s, e, "real"))[:-7]+".bvec")
b = np.loadtxt(str(dwi_path("sub-001", "ses-01", "real"))[:-7]+".bval"); dl = np.loadtxt(str(dwi_path("sub-001", "ses-01", "real"))[:-7]+".delta")
full = {t: v for t, v in bv.items() if v.shape[1] == 850}; ref = full["sub-001_ses-01"]; mo = {}
for _ in range(3): 
    al = [(Ro.align_vectors(ref[:, b >= 50].T, v[:, b >= 50].T)[0].as_matrix() @ v) for v in full.values()]; ref = np.median(al, 0); ref /= np.maximum(np.linalg.norm(ref, axis=0), 1e-9)
for t, v in full.items():
    r0 = Ro.align_vectors(ref[:, b >= 50].T, v[:, b >= 50].T)[0]; x = r0.as_matrix() @ v; c = np.clip((x*ref).sum(0)[b >= 50], -1, 1); mo[t] = float(np.degrees(np.sqrt(np.mean(np.arccos(c)**2))))
print(mo); (WORK/"motion.json").write_text(json.dumps(mo))
