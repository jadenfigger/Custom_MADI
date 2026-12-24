"""Independent check. Shares no analysis code with s02-s04: starts from the shell averages written in October by a different script (madi-prep-allb,
14 baseline scans), rebuilds masks, a hand-written spline, T, D, sign-flip p and reliability, and compares with the tables."""
import json, numpy as np, nibabel as nib, pandas as pd
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]; ROOT = Path(__file__).resolve().parents[1]; DV = REPO/"data/subjects/cdmd/derivatives"
tab = pd.read_csv(ROOT/"tables/parcel_session_T.csv"); res = json.load(open(ROOT/"tables/results.json"))

def notaknot(x, y, t):
    n = len(x); h = np.diff(x); A = np.zeros((n, n)); r = np.zeros(n)          # second-derivative form, solved densely
    for i in range(1, n-1): A[i, i-1:i+2] = h[i-1], 2*(h[i-1]+h[i]), h[i]; r[i] = 6*((y[i+1]-y[i])/h[i]-(y[i]-y[i-1])/h[i-1])
    A[0, :3] = h[1], -(h[0]+h[1]), h[0]; A[-1, -3:] = h[-1], -(h[-2]+h[-1]), h[-2]; m = np.linalg.solve(A, r)
    i = np.searchsorted(x, t)-1; a, b = x[i+1]-t, t-x[i]
    return m[i]*a**3/6/h[i]+m[i+1]*b**3/6/h[i]+(y[i]/h[i]-m[i]*h[i]/6)*a+(y[i+1]/h[i]-m[i+1]*h[i]/6)*b

err, frac_same = [], []; mine = {}
for n in range(1, 15):
    s = f"sub-{n:03d}"; p = DV/f"madi-prep-allb/{s}/ses-01/dwi/{s}_ses-01_part-real_acq-delta"
    seg = np.rint(nib.load(DV/f"cdmd/{s}/ses-01/dwi/{s}_ses-01_part-real_space-dwi_desc-aparcaseg_dseg.nii.gz").get_fdata()).astype(int)
    bm = nib.load(DV/f"cdmd/{s}/ses-01/dwi/{s}_ses-01_part-real_space-dwi_desc-brain_mask.nii.gz").get_fdata() > 0
    t1 = nib.load(DV/f"cdmd/{s}/ses-01/anat/{s}_ses-01_desc-aparcaseg_dseg.nii.gz"); L = np.rint(t1.get_fdata()).astype(int)
    M = np.load(ROOT/f"work/anat_{s}_ses-01.npz")["real_M"]; vols = {}
    for d in (19, 49):
        im = nib.load(f"{p}{d}_desc-shellavg_dwi.nii.gz"); vols[d] = im.get_fdata(dtype=np.float32), np.loadtxt(f"{p}{d}_desc-shellavg_dwi.bval")
    G = np.linalg.inv(t1.affine) @ M @ im.affine; o = (np.arange(5)-2)/5
    for lab in tab.dk_label.unique():
        idx = np.argwhere((seg == lab) & bm); idx = idx[(idx[:, 0] >= 2) & (idx[:, 0] < seg.shape[0]-2)]
        cnt = []
        pts = idx[:, None]+np.array([(a, b, c) for a in o for b in o for c in o])[None]
        q = np.rint(pts @ G[:3, :3].T+G[:3, 3]).astype(int); inside = np.all((q >= 0) & (q < L.shape), -1); q = np.clip(q, 0, np.array(L.shape)-1)
        v = np.where(inside, L[q[..., 0], q[..., 1], q[..., 2]], 0); k = idx[(v == lab).mean(1) >= .5]      # own fraction >= .5 implies (near) dominance
        T = []
        for b in (2.5, 5.):
            z = []
            for d in (19, 49):
                V, bv = vols[d]; S = V[k[:, 0], k[:, 1], k[:, 2]].astype(float).mean(0); u = bv <= 10000
                z.append(notaknot(np.log1p(bv[u]/1000), np.log(S[u]/S[0]), np.log1p(b)))
            T.append(z[1]-z[0])
        mine[n, lab] = T; r = tab[(tab.participant == s) & (tab.session == "ses-01") & (tab.part == "real") & (tab.dk_label == lab)].sort_values("b_s_mm2")
        err.append(np.abs(np.array(T)-r["T"].values)); frac_same.append(len(k) == r.n_vox.values[0])
err = np.array(err); print("max |T_mine - T_table| per b:", err.max(0), " median", np.median(err, 0), " identical voxel counts:", np.mean(frac_same))
# primary D from the table alone, with loops
t = tab[(tab.part == "real") & (tab.session == "ses-01")]; el = t[t.eligible]
sc = {b: np.mean([g["T"].std(ddof=1) for _, g in el[el.b_s_mm2 == b].groupby("participant")]) for b in (2500, 5000)}
P = t.set_index(["participant", "hemi", "parcel", "b_s_mm2"]); D = []
for s in sorted(t.participant.unique()):
    x = 0
    for h in "LR":
        for sign, r in ((1, "precentral"), (-1, "pericalcarine")):
            for b in (2500, 5000):
                f = lambda c: P.loc[(s, h, r, b), c]-P.loc[(s, h, "postcentral", b), c]; x += sign*f("T_halfA")*f("T_halfB")/sc[b]**2/2
    D.append(x)
D = np.array(D); perm = np.array([abs(np.mean(D*np.where((k >> np.arange(14)) & 1, 1, -1))) for k in range(2**14)]); pv = np.mean(perm >= abs(D.mean())-1e-12)
R0 = res["primary"]["D"]; print("D mean", D.mean(), "table", R0["mean"], "| p", pv, "table", R0["p_signflip"], "| scale", sc, res["scale_s_2500_5000"])
ok = err.max() < 1e-3 and abs(D.mean()-R0["mean"]) < 1e-8 and abs(pv-R0["p_signflip"]) < 1e-9
# rescan reliability from the table
q = tab[(tab.part == "real") & tab.eligible & tab.participant.isin([f"sub-{i:03d}" for i in range(1, 8)])]
for k, b in enumerate((2500, 5000)):
    r = [np.corrcoef(*[g[g.session == e].sort_values("dk_label")["T"].values for e in ("ses-01", "ses-02")])[0, 1] for _, g in q[q.b_s_mm2 == b].groupby("participant")]
    ref = res["reliability"]["T_prim"][str(k)]["rescan_r_mean"]; print("rescan r", b, np.mean(r), "table", ref); ok &= abs(np.mean(r)-ref) < 1e-9
print("VERDICT", "PASS" if ok else "FAIL")
