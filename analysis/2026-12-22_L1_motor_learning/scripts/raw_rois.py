"""Native shell means -> MNI region medians of ln S(b)/S0 and b0 drift. Isolated venv (ANTs).
Per person: sessions 2,3 rigidly aligned to session 1 (MD contrast); the three-session mean MD is warped once (affine + SyN) to that person's
mean released MNI MD map; all sessions share this warp, so warp error cannot create session differences.
usage: raw_rois.py [sub-XXX]   Output work/raw/{sub}.npz (regions, parcels, QC)"""
import os, sys, glob, tempfile, shutil, numpy as np, nibabel as nib
os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "4")
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_rois import masks, path, SUBS, R, HERE
from scipy import ndimage as ndi
def brain(S):
    """cortical shell from median-Otsu, completed by its convex hull (keeps dark deep and inferior brain)"""
    from dipy.segment.mask import median_otsu
    from skimage.morphology import convex_hull_image
    _, k = median_otsu(S[1].astype(np.float32), median_radius=3, numpass=3); k = ndi.binary_erosion(k, iterations=3); l, n = ndi.label(k)
    k = l == 1 + np.argmax(ndi.sum(k, l, range(1, n + 1))); k = ndi.binary_dilation(k, iterations=3)
    h = convex_hull_image(k) & (S[0] > .04 * np.percentile(S[0], 99)); return ndi.binary_fill_holes(k | h) & (S[0] > 0)
def job(s):
    import ants
    tmp = tempfile.mkdtemp()
    def img(x, a):
        p = tmp + "/a.nii.gz"; nib.save(nib.Nifti1Image(np.asarray(x, np.float32), a), p); return ants.image_read(p)
    D, qc = [], []
    for k in (1, 2, 3):
        z = np.load(f"{R}/shells/{s}_ses-0{k}.npz"); S = z["S"]; mk = brain(S); b0 = z["b0"]; b = z["b"]; tm = np.flatnonzero(b == 0) / (len(b) - 1.)
        g = np.array([np.median(v[mk]) for v in b0]); A = np.column_stack([np.ones_like(tm), tm]); co = np.linalg.pinv(A) @ b0.reshape(len(b0), -1)
        drift = (co[1] / np.maximum(S[0].ravel(), 1e-3)).reshape(S[0].shape); res = b0[:, mk] - (A @ co)[:, mk.ravel()]
        with np.errstate(all="ignore"): Y = {f"lnS{int(q)}": np.nan_to_num(np.log(S[i] / S[0])) * mk for i, q in enumerate(z["shells"]) if i}
        Y["drift"] = np.clip(np.nan_to_num(drift), -1, 1) * 100 * mk; Y["b0"] = S[0] / np.median(S[0][mk]) * mk
        md = np.clip(-Y["lnS1200"] / 1.2, 0, 3); D.append((md, mk, z["affine"], Y))
        com = np.array(ndi.center_of_mass(mk)) * 2; qc.append([mk.sum() * .008, np.polyfit(tm, g / g.mean(), 1)[0] * 100, np.median(res.std(0) / S[0][mk]) * 100, *g / g[0]])
    I = [img(ndi.gaussian_filter(d[0], .5), d[2]) for d in D]; tf = [[]]; al = [I[0].numpy()]; rot = [np.zeros(6)]
    for k in (1, 2):
        g = ants.registration(I[0], I[k], type_of_transform="Rigid", random_seed=1); f = tmp + f"/r{k}.mat"; shutil.copy(g["fwdtransforms"][0], f); tf.append([f])
        al.append(ants.apply_transforms(I[0], I[k], [f]).numpy()); p = ants.read_transform(f).parameters; rot.append(np.r_[np.degrees(np.arcsin(np.clip([p[7], -p[6], p[3]], -1, 1))), p[9:12]])
    m = D[0][1]; rr = [np.corrcoef(a[m], al[0][m])[0, 1] for a in al]
    F = [np.clip(np.nan_to_num(np.asarray(nib.load(path("MD", s, k)).dataobj)) * 1000, 0, 3) for k in (1, 2, 3)]; ref = ants.image_read(path("MD", s, 1)); fn = np.mean(F, 0).astype(np.float32)
    fix = ants.from_numpy(fn, origin=ref.origin, spacing=ref.spacing, direction=ref.direction); f2 = ants.resample_image(fix, (2, 2, 2), False, 0); mv = I[0].new_image_like(np.mean(al, 0).astype(np.float32))
    g0 = ants.registration(f2, mv, type_of_transform="Affine", random_seed=1); g = ants.registration(f2, mv, initial_transform=g0["fwdtransforms"][0], type_of_transform="SyN", syn_metric="mattes", reg_iterations=(60, 40, 20), random_seed=1)
    M, parc = masks(); idx = parc.ravel(); o = np.argsort(idx, kind="stable"); ed = np.searchsorted(idx[o], np.arange(1, 402)); gm = M["global:GM:B"]; names = list(M); meas = list(D[0][3])
    RO = np.full((3, len(names), len(meas)), np.nan); PA = np.full((3, 400, len(meas)), np.nan); r = np.corrcoef(ndi.gaussian_filter(ants.apply_transforms(fix, mv, g["fwdtransforms"]).numpy(), 1.69)[gm], fn[gm])[0, 1]
    W = [{y: ants.apply_transforms(fix, img(D[k][3][y], D[k][2]), g["fwdtransforms"] + tf[k]).numpy() for y in meas} for k in range(3)]
    ok = np.all([w["b0"] > .2 for w in W], 0)  # same voxels in all sessions
    for k in range(3):
        for j, y in enumerate(meas):
            v = W[k][y]; vo, oo = v.ravel()[o], ok.ravel()[o]
            for i, n in enumerate(names): RO[k, i, j] = np.median(v[M[n] & ok]) if (M[n] & ok).any() else np.nan
            for i in range(400):
                q = vo[ed[i]:ed[i+1]][oo[ed[i]:ed[i+1]]]
                if len(q) > 20: PA[k, i, j] = np.median(q)
    os.makedirs(HERE + "/work/raw", exist_ok=True)
    np.savez(f"{HERE}/work/raw/{s}.npz", roi=RO, parcel=PA, names=names, meas=meas, qc=np.array(qc), rot=np.array(rot), r_rigid=rr, r_mni=r, cover=[(M[n] & ok).sum() / M[n].sum() for n in names])
    shutil.rmtree(tmp, ignore_errors=True); return s, r, rr, [round(q[0]) for q in qc], [round(q[1], 2) for q in qc]
if __name__ == "__main__":
    todo = [s for s in (sys.argv[1:] or SUBS) if not os.path.exists(f"{HERE}/work/raw/{s}.npz") and all(os.path.exists(f"{R}/shells/{s}_ses-0{k}.npz") for k in (1, 2, 3))]
    with ProcessPoolExecutor(min(2, max(1, len(todo)))) as ex:
        for x in ex.map(job, todo): print(x, flush=True)
