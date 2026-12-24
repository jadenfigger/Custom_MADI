"""Stream one preprocessed DWI and accumulate label-free per-voxel statistics.
Refuses to run unless the plan and config still match PLAN_LOCK.json.
Usage: python -I -B extract_visit.py <dataset> <study_dir> <sub> <ses>"""
import gzip, hashlib, json, os, sys, time
import numpy as np, nibabel as nib
from scipy.special import sph_harm

def sph_harm_y(l, m, polar, azimuth):
    return sph_harm(m, l, azimuth, polar)

def sh_basis(v, lmax):
    """Real orthonormal even SH; columns ordered l=0, l=2 (5), l=4 (9)."""
    th = np.arccos(np.clip(v[2], -1, 1)); ph = np.arctan2(v[1], v[0]); cols = []
    for l in range(0, lmax + 1, 2):
        for m in range(-l, l + 1):
            y = sph_harm_y(l, abs(m), th, ph)
            cols.append(y.real if m == 0 else np.sqrt(2) * (y.real if m > 0 else y.imag))
    return np.stack(cols, 1)

def main():
    root, study, s, ses = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    lock = json.load(open(f"{study}/PLAN_LOCK.json"))
    for f, h in lock["sha256"].items():
        assert hashlib.sha256(open(f"{study}/{f}", "rb").read()).hexdigest() == h, f"{f} changed after lock"
    t = f"sub-{s:02d}_ses-{ses:02d}"; p = f"{root}/derivatives/preproc/sub-{s:02d}/ses-{ses:02d}/dwi/{t}_desc-preproc_dwi"
    b, d, v = np.loadtxt(p + ".bval"), np.loadtxt(p + ".delta"), np.loadtxt(p + ".bvec")
    h = nib.load(p + ".nii.gz"); shape, nv = h.shape[:3], h.shape[3]; n = int(np.prod(shape))
    assert h.get_data_dtype() == np.float32 and len(b) == nv == len(d) == v.shape[1]
    keys = [(int(D), int(B)) for D in sorted(set(d)) for B in sorted(set(b[d == D])) if B > 0]
    plan = {}
    for i, k in enumerate(keys):
        idx = np.flatnonzero((d == k[0]) & (b == k[1])); X = sh_basis(v[:, idx], 2 if len(idx) < 30 else 4)
        pinv = np.linalg.pinv(X)
        for j, q in enumerate(idx): plan[q] = (i, j, pinv[:, j], len(idx))
    t0 = time.time()
    with gzip.open(p + ".nii.gz", "rb") as f:
        assert h.dataobj.offset >= 352; f.read(int(h.dataobj.offset))  # header field is zeroed by nibabel after load
        for q in range(nv):
            x = np.frombuffer(f.read(4 * n), "<f4")
            assert x.size == n
            if q == 0:
                assert b[0] == 0
                idx = np.flatnonzero(x > 0.03 * np.percentile(x[x > 0], 99)); m = idx.size
                S0 = []; b0D = []
                mean = np.zeros((len(keys), m)); sq = np.zeros_like(mean); half = np.zeros((2, len(keys), m)); nh = np.zeros((2, len(keys)))
                npos = np.zeros((len(keys), m), np.int16); sh = np.zeros((len(keys), 15, m), np.float32)
            y = x[idx].astype(np.float64)
            if b[q] == 0: S0.append(y.astype(np.float32)); b0D.append(int(d[q])); continue
            i, j, w, nd = plan[q]
            mean[i] += y / nd; sq[i] += y * y / nd; half[j % 2, i] += y; nh[j % 2, i] += 1; npos[i] += y <= 0
            sh[i, : len(w)] += (w[:, None] * y).astype(np.float32)
        assert not f.read(1)
    np.savez(f"{study}/work/{t}_stats.npz", idx=idx, shape=shape, affine=h.affine, keys=np.array(keys), S0=np.stack(S0), b0D=np.array(b0D),
             mean=mean.astype("f4"), sq=sq.astype("f4"), half=(half / nh[:, :, None]).astype("f4"), npos=npos, sh=sh, ndir=np.array([plan[np.flatnonzero((d == k[0]) & (b == k[1]))[0]][3] for k in keys]))
    print(t, "voxels", m, "nonfinite", int((~np.isfinite(mean)).sum()), f"{time.time()-t0:.0f}s")
if __name__ == "__main__": main()
