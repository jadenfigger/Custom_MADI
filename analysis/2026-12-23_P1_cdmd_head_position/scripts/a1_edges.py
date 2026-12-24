"""Zero-run depth at the six faces of each released T1 volume (left by the authors' gradient-distortion warp). usage: a1_edges.py k n"""
import sys
from p1common import *
k0, n0 = map(int, sys.argv[1:3])
for s, e in JOBS[k0::n0]:
    im = nib.load(str(t1(s, e))); x = np.asarray(im.dataobj, np.float32); a = im.affine; out = dict(aff=a, shape=np.array(x.shape)); Z = x == 0
    for ax in range(3):
        for side in (0, 1):
            z = np.moveaxis(Z, ax, 0); z = z[::-1] if side else z
            out[f"r{ax}{side}"] = np.where(z[:25].all(0), 25, np.argmin(z[:25], 0)).astype(np.int16)     # zeros before first nonzero voxel
    np.savez_compressed(WORK/f"edges_{s}_{e}.npz", **out); print(s, e, {q: int(v.max()) for q, v in out.items() if q[0] == "r"}, flush=True)
