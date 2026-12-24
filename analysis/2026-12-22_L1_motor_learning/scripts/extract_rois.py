"""Atlas-region medians from released MNI maps. Writes work/roi_long.csv and work/rois.npz (label masks)."""
import glob, os, sys, numpy as np, pandas as pd, nibabel as nib
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.abspath(HERE + "/../../data/external/griffa_zenodo_20527091"); D = R + "/diffusion/diff/"
MOTOR = {"SMC": ["SomMotA"], "PMd": ["DorsAttnB_FEF"], "SMA": ["SalVentAttnA_FrMed"], "SPL": ["DorsAttnA_SPL", "DorsAttnB_PostC"]}
CONTROL = {"OCC": ["VisCent_", "VisPeri_"], "STS": ["TempPar"], "DMPFC": ["DefaultB_PFCd"]}
EXTRA = {"PCUN": ["DefaultA_pCunPCC", "ContC_pCun"], "FACE": ["SomMotB_Cent"]}
MAPS = ["MD", "FNEURITE", "FSOMA"]
SUBS = [f"sub-{s}" for s in "003 004 006 007 009 010 011 012 013 014 017 018 019 021 022 024 025 026 027 028 029 030 031 032 033 034 035 036".split()]
def masks():
    """cached copy of build_masks() (technical change after freeze, see AMENDMENTS.md T1)"""
    c = HERE + "/work/masks.npz"
    if not os.path.exists(c):
        m, parc = build_masks(); np.savez_compressed(c, parc=parc.astype(np.int16), names=np.array(list(m)), **{f"i{j}": np.flatnonzero(v) for j, v in enumerate(m.values())})
    z = np.load(c); parc = z["parc"]; m = {}
    for j, n in enumerate(z["names"]):
        q = np.zeros(parc.size, bool); q[z[f"i{j}"]] = True; m[str(n)] = q.reshape(parc.shape)
    return m, parc
def build_masks():
    gm = nib.load(glob.glob(D + "brain_mask/*")[0]).get_fdata() > 0
    at = np.asarray(nib.load(R + "/atlases/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.nii.gz").dataobj).astype(int)
    t = pd.read_csv(R + "/atlases/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.Centroid_RAS.csv")
    t["net"] = t["ROI Name"].str.replace("17Networks_", ""); m = {}
    for grp, dd in (("motor", MOTOR), ("control", CONTROL), ("extra", EXTRA)):
        for r, pats in dd.items():
            for h in "LR":
                ids = t.loc[t.net.apply(lambda n: any(n.startswith(f"{h}H_{p}" + ("" if p.endswith("_") else "_")) for p in pats)), "ROI Label"]
                assert len(ids); m[f"{grp}:{r}:{h}"] = gm & np.isin(at, ids)
    m["global:GM:B"] = gm & (at > 0)
    for f in sorted(glob.glob(D + "dti_rois_fig_2_3/*/*.nii.gz")):
        m[f"published:{f.replace(os.sep,'/').split('/')[-2]}/{os.path.basename(f)[:-7]}:B"] = nib.load(f).get_fdata() > 0
    parc = np.where(gm, at, 0)
    return m, parc
def path(mp, s, k): return D + f"normalized_dti_sandi_maps_mni_space/{mp}/{s}_ses-0{k}_{mp}_warped2MNI152_T1_1mm_smooth4mmFWHM.nii.gz"
def job(s):
    m, parc = masks(); out, P = [], {}
    for mp in MAPS:
        X = [np.asanyarray(nib.load(path(mp, s, k)).dataobj).astype(np.float32, copy=False) for k in (1, 2, 3)]
        ok = np.all([np.isfinite(x) & (x > 0) for x in X], 0)
        for n, q in m.items():
            v = q & ok
            for k in (0, 1, 2): out.append((s, k + 1, mp, n, np.median(X[k][v]) if v.any() else np.nan, X[k][v].mean() if v.any() else np.nan, v.sum(), v.sum() / q.sum()))
        idx = parc.ravel(); o = np.argsort(idx, kind="stable"); si = idx[o]; ed = np.searchsorted(si, np.arange(1, 402)); okr = ok.ravel()[o]
        A = np.full((3, 400), np.nan)
        for k in range(3):
            xr = X[k].ravel()[o]
            for i in range(400):
                a = slice(ed[i], ed[i + 1]); z = xr[a][okr[a]]
                if len(z) > 20: A[k, i] = np.median(z)
        P[mp] = A
    return out, P
if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: r = list(ex.map(job, SUBS))
    df = pd.DataFrame([x for o, _ in r for x in o], columns="subject mri_ses map roi median mean nvox coverage".split())
    df.to_csv(HERE + "/work/roi_long.csv", index=False)
    np.savez(HERE + "/work/parcels.npz", subs=SUBS, **{mp: np.stack([p[mp] for _, p in r]) for mp in MAPS})
    c = df[df["map"] == "FNEURITE"].groupby("roi")[["nvox", "coverage"]].agg(["mean", "min"]); print(c.round(3).to_string())
