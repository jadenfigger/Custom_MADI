"""Extract, for the Tier-1 voxel sample, every shell of the raw part-real DWI as full and odd/even half averages.

One sequential pass over each raw 4D image (scripts/prepare_cdmd_inputs.iter_volumes). For every (Delta, b) shell
including the low-b (50-950) and high-b (13500, 17800) shells excluded from the abstract, and for the b0 volumes:
  full mean, mean over even-ordinal and over odd-ordinal volumes (ordinal within the shell, acquisition order).
Signals are normalised by the matching b0 mean (full by all 50 b0, half A by even b0, half B by odd b0), so the two
halves are statistically independent repeats with no registration. The full average reproduces madi-prep's shell
averages (checked here on the fitted shells).
Writes outputs/shells_<sub>_<ses>.npz.  Run: PYTHONUTF8=1 python analysis/two_delta_hypotheses/s2_extract_shells.py
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys

import nibabel as nib
import numpy as np

import core as K

sys.path.insert(0, str(K.REPO / "scripts"))
from prepare_cdmd_inputs import iter_volumes  # noqa: E402


def native_of_ras(img, ras_flat):
    shape = img.shape[:3]
    idx_native = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape, order="C")
    can = nib.as_closest_canonical(nib.Nifti1Image(idx_native.astype(np.float64), img.affine))
    idx_ras = np.rint(np.asanyarray(can.dataobj)).astype(np.int64).ravel()
    return idx_ras[ras_flat]


def run(sub, ses, nvox):
    raw = K.REPO / f"data/subjects/cdmd/{sub}/{ses}/dwi/{sub}_{ses}_part-real_dwi"
    img = nib.load(str(raw) + ".nii.gz")
    bval = np.loadtxt(str(raw) + ".bval")
    delta = np.loadtxt(str(raw) + ".delta")
    vox = K.sample_voxels(sub, ses, nvox)
    ras = np.concatenate([vox[r] for r in K.GM])
    reg = np.concatenate([np.full(len(vox[r]), i) for i, r in enumerate(K.GM)])
    nat = native_of_ras(img, ras)
    flat_c = np.unravel_index(nat, img.shape[:3], order="C")   # (i, j, k)
    shells = sorted({(float(d), float(b)) for d, b in zip(delta, bval) if b >= 50})
    key = {s: i for i, s in enumerate(shells)}
    ordinal = np.zeros(len(bval), int)
    seen = {}
    for v, (d, b) in enumerate(zip(delta, bval)):
        k = ("b0",) if b < 50 else (float(d), float(b))
        ordinal[v] = seen.get(k, 0)
        seen[k] = ordinal[v] + 1
    n = len(ras)
    S = np.zeros((len(shells), 2, n))
    N = np.zeros((len(shells), 2))
    B0 = np.zeros((2, n))
    NB0 = np.zeros(2)
    for v, vol in iter_volumes(img):
        x = vol[flat_c].astype(np.float64)
        h = ordinal[v] % 2
        if bval[v] < 50:
            B0[h] += x
            NB0[h] += 1
        else:
            s = key[(float(delta[v]), float(bval[v]))]
            S[s, h] += x
            N[s, h] += 1
    b0_full = B0.sum(0) / NB0.sum()
    b0_half = B0 / NB0[:, None]
    full = S.sum(1) / N.sum(1)[:, None] / b0_full[None, :]
    half = S / N[:, :, None] / b0_half[None, :, :]
    out = K.OUT / f"shells_{sub}_{ses}.npz"
    np.savez_compressed(out, shells=np.array(shells), n_dirs=N, full=full, half=half, b0_full=b0_full,
                        b0_half=b0_half, ras=ras, region=reg)
    # check against madi-prep on the A8 shells
    with contextlib.redirect_stdout(io.StringIO()):
        m8, trip = K.measured_for(sub, ses, "A8_all", ras)
    cols = [key[(float(D), float(b))] for _, D, b in trip]
    err = np.max(np.abs(full[cols].T - m8))
    print(f"{sub} {ses}: {n} voxels, {len(shells)} shells, max |full - madi-prep| = {err:.2e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subs", nargs="*", default=K.SUBS)
    ap.add_argument("--ses", default="ses-01")
    ap.add_argument("--nvox", type=int, default=120)
    a = ap.parse_args()
    for sub in a.subs:
        if (K.OUT / f"shells_{sub}_{a.ses}.npz").is_file():
            continue
        run(sub, a.ses, a.nvox)


if __name__ == "__main__":
    main()
