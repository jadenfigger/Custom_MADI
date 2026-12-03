"""Minimal preparation of raw multi-run magnitude diffusion data into per-shell maps (no eddy/distortion correction).

For each run: mean b0, temporal SD of b0, and per shell the direction mean and mean of squares.  Runs are rigidly
registered (mean b0 to the reference run's mean b0, dipy mutual information) and their maps resampled to the reference.
Shell maps are normalised by the run's own mean b0.  Writes work/<dataset>_<sub>_maps.npz.

  python multi_run_prep.py c2 sub-02        (OpenNeuro ds007739: delta 6 ms, Delta 13/30 ms)
  python multi_run_prep.py wand sub-00395   (WAND ses-02 AxCaliber1-4: delta 7 ms, Delta 18/30/42/55 ms)
"""
import sys, json, time
from pathlib import Path
import numpy as np, nibabel as nib
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas
sys.path.insert(0, str(pas.REPO / "scripts"))
from prepare_cdmd_inputs import iter_volumes   # noqa
from dipy.align.imaffine import AffineRegistration, MutualInformationMetric, transform_centers_of_mass
from dipy.align.transforms import RigidTransform3D

C2_NOM = {"01": (30., [4250., 6750., 9850., 13500., 17800.]), "03": (30., [200., 950., 2300.]),
          "04": (13., [2400., 3450., 4750., 6000.]), "05": (13., [50., 350., 800., 1500.])}


def runs_for(dataset, sub):
    if dataset == "c2":
        d = pas.REPO / f"data/subjects/connectome2_ds007739/{sub}/dwi"
        return [(d / f"{sub}_run-{r}_dwi", D, nom) for r, (D, nom) in C2_NOM.items()], "04"
    d = pas.REPO / f"data/subjects/wand/{sub}/ses-02/dwi"
    out = []
    for k in "1234":
        stem = d / f"{sub}_ses-02_acq-AxCaliber{k}_dir-AP_part-mag_dwi"
        j = json.loads(Path(str(stem) + ".json").read_text())
        D = float(j.get("t_bdel", [18, 30, 42, 55][int(k) - 1]))
        b = np.loadtxt(str(stem) + ".bval"); bb = b[b > 100]
        lo = np.median(bb[bb < np.median(bb) * 1.2]) if (bb < np.median(bb) * 1.2).any() else bb.min()
        nom = sorted({float(round(x / 50) * 50) for x in (np.median(bb[bb < 0.75 * bb.max()]), np.median(bb[bb >= 0.75 * bb.max()]))})
        out.append((stem, D, nom))
    return out, 0


def accumulate(stem, nom):
    img = nib.load(str(stem) + ".nii.gz"); bval = np.loadtxt(str(stem) + ".bval")
    nom = np.array(nom)
    S = np.zeros((len(nom),) + img.shape[:3], np.float64); Q = np.zeros_like(S); N = np.zeros(len(nom), int)
    H = np.zeros((len(nom), 2) + img.shape[:3], np.float64); NH = np.zeros((len(nom), 2), int)
    b0s = 0.0; b0q = 0.0; n0 = 0
    for v, vol in iter_volumes(img):
        x = np.asarray(vol, np.float64)
        if bval[v] < 25:
            b0s = b0s + x; b0q = b0q + x * x; n0 += 1
        else:
            s = int(np.argmin(np.abs(nom - bval[v])))
            assert abs(nom[s] - bval[v]) < 0.06 * nom[s] + 60, (nom, bval[v])
            H[s, N[s] % 2] += x; NH[s, N[s] % 2] += 1
            S[s] += x; Q[s] += x * x; N[s] += 1
    b0 = b0s / n0
    b0sd = np.sqrt(np.clip(b0q / n0 - b0 * b0, 0, None) * n0 / max(n0 - 1, 1))
    hd = H[:, 0] / NH[:, 0, None, None, None] - H[:, 1] / NH[:, 1, None, None, None]      # odd/even half difference per shell
    return img.affine, b0, b0sd, n0, S / N[:, None, None, None], Q / N[:, None, None, None], N, hd


def main(dataset, sub):
    t0 = time.time()
    runs, ref_key = runs_for(dataset, sub)
    acc = []
    for stem, D, nom in runs:
        acc.append(accumulate(stem, nom)); print(f"  read {stem.name}: Delta {D}, shells {nom}, n {acc[-1][6].tolist()}, n_b0 {acc[-1][3]}  t={time.time()-t0:.0f}s", flush=True)
    iref = [i for i, (stem, D, nom) in enumerate(runs) if (dataset == "c2" and stem.name.endswith(f"run-{ref_key}_dwi"))] or [0]
    iref = iref[0]
    aff_ref, b0_ref = acc[iref][0], acc[iref][1]
    reg = AffineRegistration(metric=MutualInformationMetric(nbins=32, sampling_proportion=0.2), level_iters=[200, 50, 10],
                             sigmas=[3.0, 1.0, 0.0], factors=[4, 2, 1], verbosity=0)
    shells, mean, msq, ndir, hdiff = [], [], [], [], []
    b0sd_rel = []; b0_stack = []; shifts = []
    for i, ((stem, D, nom), (aff, b0, b0sd, n0, S, Q, N, HD)) in enumerate(zip(runs, acc)):
        if i == iref:
            tf = lambda a: a
            shifts.append(0.0)
        else:
            c = transform_centers_of_mass(b0_ref, aff_ref, b0, aff)
            m = reg.optimize(b0_ref, b0, RigidTransform3D(), None, aff_ref, aff, starting_affine=c.affine)
            tf = lambda a, m=m: m.transform(a)
            T = np.linalg.inv(aff) @ m.affine @ aff_ref
            shifts.append(float(np.linalg.norm((T - np.eye(4))[:3, 3]) * abs(np.linalg.det(aff[:3, :3])) ** (1 / 3)))
        b0r = tf(b0); b0_stack.append(b0r)
        with np.errstate(divide="ignore", invalid="ignore"):
            b0sd_rel.append(np.where(b0r > 0, tf(b0sd) / b0r, 0))
            for s, b in enumerate(nom):
                shells.append((D, b)); ndir.append(int(N[s]))
                mean.append(np.where(b0r > 0, tf(S[s]) / b0r, 0)); msq.append(np.where(b0r > 0, tf(Q[s]) / b0r ** 2, 0))
                hdiff.append(np.where(b0r > 0, tf(HD[s]) / b0r, 0))
        print(f"  registered run {i}: shift {shifts[-1]:.2f} mm  t={time.time()-t0:.0f}s", flush=True)
    out = pas.WORK / f"{dataset}_{sub}_maps.npz"
    np.savez_compressed(out, shells=np.array(shells), n_dirs=np.array(ndir), mean=np.array(mean, np.float32), msq=np.array(msq, np.float32),
                        halfdiff=np.array(hdiff, np.float32),
                        b0=np.mean(b0_stack, 0).astype(np.float32), b0_runs=np.array(b0_stack, np.float32),
                        b0sd_rel=np.sqrt(np.mean(np.array(b0sd_rel) ** 2, 0)).astype(np.float32), affine=aff_ref, shifts=np.array(shifts))
    print(f"wrote {out.name}: shells {shells}; run shifts (mm) {np.round(shifts, 2).tolist()}; total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
