"""Whole-brain per-shell maps for CDMD sub-002 ses-01, in the same npz format as multi_run_prep.py.

Single run, so no registration.  Volumes are read sequentially with iter_volumes (the 4D file is never loaded whole).
Shells are the distinct exact (delta, b) pairs with b >= 50; b0 volumes are b < 25 (multi_run_prep convention).
Per shell: direction mean, mean of squares, odd/even-ordinal half difference (ordinal = order of appearance in the shell),
each divided by the b0 mean (mean^2 for msq); where b0 <= 0 the map is 0.

  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/cdmd_maps_prep.py            (both inputs)
  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/cdmd_maps_prep.py mag        (magnitude only)
  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/cdmd_maps_prep.py real       (real-valued only)
"""
import sys, time
from pathlib import Path
import numpy as np, nibabel as nib
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas
sys.path.insert(0, str(pas.REPO / "scripts"))
from prepare_cdmd_inputs import iter_volumes   # noqa

DWI = pas.REPO / "data/subjects/cdmd/sub-002/ses-01/dwi"
INPUTS = {"mag": ("sub-002_ses-01_dwi", "cdmdmag_sub-002_maps.npz"),
          "real": ("sub-002_ses-01_part-real_dwi", "cdmdreal_sub-002_maps.npz")}


def prep(kind):
    t0 = time.time()
    stem, outname = INPUTS[kind]
    img = nib.load(str(DWI / (stem + ".nii.gz")))
    bval = np.loadtxt(str(DWI / (stem + ".bval"))).ravel()
    delta = np.loadtxt(str(DWI / (stem + ".delta"))).ravel()
    assert len(bval) == len(delta) == img.shape[3], (len(bval), len(delta), img.shape)
    pairs = sorted({(float(d), float(b)) for d, b in zip(delta, bval) if b >= 50})
    sidx = {p: i for i, p in enumerate(pairs)}
    nsh = len(pairs)
    print(f"[{kind}] {stem}: shape {img.shape}, volumes {len(bval)}, b0 volumes {int((bval < 25).sum())}")
    print(f"[{kind}] shells (Delta, b) with n:")
    for p in pairs:
        print(f"    Delta {p[0]:4.0f}  b {p[1]:7.0f}  n {int(((delta == p[0]) & (bval == p[1])).sum())}")
    shp = img.shape[:3]
    S = np.zeros((nsh,) + shp); Q = np.zeros_like(S); H = np.zeros((nsh, 2) + shp); NH = np.zeros((nsh, 2), int); N = np.zeros(nsh, int)
    b0s = np.zeros(shp); n0 = 0
    for v, vol in iter_volumes(img):
        x = np.asarray(vol, np.float64)
        if bval[v] < 25:
            b0s += x; n0 += 1
            continue
        s = sidx[(float(delta[v]), float(bval[v]))]
        H[s, N[s] % 2] += x; NH[s, N[s] % 2] += 1
        S[s] += x; Q[s] += x * x; N[s] += 1
        if v % 100 == 0:
            print(f"    volume {v}  t={time.time()-t0:.0f}s", flush=True)
    assert n0 == int((bval < 25).sum()) and (N == np.bincount(
        [sidx[(float(delta[v]), float(bval[v]))] for v in range(len(bval)) if bval[v] >= 50], minlength=nsh)).all()
    print(f"[{kind}] n per shell (direction count): {N.tolist()}")
    print(f"[{kind}] odd/even counts per shell: {NH.tolist()}")
    b0 = b0s / n0
    ok = b0 > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        den = np.where(ok, b0, 1.0)
        mean = np.where(ok[None], S / N[:, None, None, None] / den, 0)
        msq = np.where(ok[None], Q / N[:, None, None, None] / den ** 2, 0)
        hd = np.where(ok[None], H[:, 0] / NH[:, 0, None, None, None] / den - H[:, 1] / NH[:, 1, None, None, None] / den, 0)
    shells = np.array(pairs, np.float64)
    out = pas.WORK / outname
    np.savez_compressed(out, shells=shells, n_dirs=N.astype(np.int64), mean=mean.astype(np.float32), msq=msq.astype(np.float32),
                        halfdiff=hd.astype(np.float32), b0=np.where(ok, b0, 0).astype(np.float32), affine=img.affine, shifts=np.array([0.0]))
    print(f"[{kind}] b0 > 0 in {int(ok.sum())} of {ok.size} voxels; median b0 (ok voxels) {np.median(b0[ok]):.4g}")
    print(f"[{kind}] wrote {out}  total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    kinds = sys.argv[1:] or ["mag", "real"]
    for k in kinds:
        prep(k)
