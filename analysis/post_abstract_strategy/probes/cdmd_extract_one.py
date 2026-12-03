"""One-subject CDMD shell extraction with control tissues, for real-valued and magnitude data.

Voxels: the 2 Nov grey-matter sample (5 regions x 120, identical seeds) + cerebral white matter (200) + thalamus (100)
+ eroded lateral-ventricle CSF (<= 200).  For every (Delta, b) shell: direction mean, odd/even half means, and mean of
squares (for a Rician second-moment correction of magnitude data); for b0: mean, half means, temporal SD.
Read-only on data/; writes analysis/post_abstract_strategy/work/cdmd_<sub>_<ses>_<part>.npz.
Run from repo root: PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/cdmd_extract_one.py sub-002 ses-01 real
"""
import sys
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage as ndi

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "analysis/two_delta_hypotheses"))
import core as K                      # noqa
import s2_extract_shells as S2        # noqa
sys.path.insert(0, str(REPO / "scripts"))
from prepare_cdmd_inputs import iter_volumes   # noqa

WORK = REPO / "analysis/post_abstract_strategy/work"
TISSUES = K.GM + ["cerebral_WM", "thalamus", "CSF"]


def voxel_sets(sub, ses):
    g = K.C.get_geom(sub, ses, "real")
    gm = K.sample_voxels(sub, ses, 120)
    rng = np.random.default_rng(20261112)
    idx = g.region_idx()
    out = {r: gm[r] for r in K.GM}
    for r, n in (("cerebral_WM", 200), ("thalamus", 100)):
        ids = idx[r]
        out[r] = np.sort(rng.choice(ids, n, replace=False)) if len(ids) > n else ids
    vent = np.isin(g.seg, [4, 43]) & g.mask & g.b0pos
    core = ndi.binary_erosion(vent, structure=ndi.generate_binary_structure(3, 1), iterations=1)
    ids = np.flatnonzero(core.ravel())
    out["CSF"] = np.sort(rng.choice(ids, 200, replace=False)) if len(ids) > 200 else ids
    return out


def run(sub, ses, part):
    stem = f"{sub}_{ses}_part-real_dwi" if part == "real" else f"{sub}_{ses}_dwi"
    raw = REPO / f"data/subjects/cdmd/{sub}/{ses}/dwi/{stem}"
    img = nib.load(str(raw) + ".nii.gz")
    bval = np.loadtxt(str(raw) + ".bval"); delta = np.loadtxt(str(raw) + ".delta")
    vs = voxel_sets(sub, ses)
    ras = np.concatenate([vs[t] for t in TISSUES])
    tis = np.concatenate([np.full(len(vs[t]), i) for i, t in enumerate(TISSUES)])
    nat = S2.native_of_ras(img, ras)
    ijk = np.unravel_index(nat, img.shape[:3], order="C")
    shells = sorted({(float(d), float(b)) for d, b in zip(delta, bval) if b >= 50})
    key = {s: i for i, s in enumerate(shells)}
    n = len(ras)
    S = np.zeros((len(shells), 2, n)); S2m = np.zeros((len(shells), n)); N = np.zeros((len(shells), 2))
    b0 = []; seen = {}
    for v, vol in iter_volumes(img):
        x = vol[ijk].astype(np.float64)
        if bval[v] < 50:
            b0.append(x); continue
        s = key[(float(delta[v]), float(bval[v]))]
        h = seen.get(s, 0) % 2; seen[s] = seen.get(s, 0) + 1
        S[s, h] += x; N[s, h] += 1; S2m[s] += x * x
    b0 = np.array(b0)
    b0m = b0.mean(0)
    out = WORK / f"cdmd_{sub}_{ses}_{part}.npz"
    np.savez_compressed(out, shells=np.array(shells), n_dirs=N, tissue=tis, tissues=np.array(TISSUES), ras=ras,
                        full=S.sum(1) / N.sum(1)[:, None] / b0m, half=S / N[:, :, None] / b0m,
                        msq=S2m / N.sum(1)[:, None] / b0m ** 2, b0_mean=b0m, b0_sd=b0.std(0, ddof=1), n_b0=len(b0))
    print(f"{sub} {ses} {part}: {n} voxels {dict(zip(TISSUES, np.bincount(tis)))}; {len(shells)} shells; n_b0 {len(b0)}; "
          f"median b0 SNR (temporal) GM {np.median((b0m / b0.std(0, ddof=1))[tis < 5]):.1f}", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3])
