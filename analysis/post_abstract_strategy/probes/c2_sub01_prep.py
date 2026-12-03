"""Per-shell maps for Connectome 2.0 ds006181 sub-01, RAW and PREPROCESSED, in the multi_run_prep.py npz format.

  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/c2_sub01_prep.py raw   -> work/c2raw_sub-01_maps.npz
  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/c2_sub01_prep.py pre   -> work/c2pre_sub-01_maps.npz

raw: the four AP runs go through multi_run_prep.main unchanged (accumulate, rigid b0 registration to the Delta-13 high-b
     run, normalisation by each run's own mean b0), exactly as ds007739 sub-02/sub-03 (whose reference was run-04, the
     Delta-13 high-b run).  The reverse-phase-encoded b0 run is not used.
pre: the merged preprocessed file is read once, sequentially; volumes are assigned to the four AP run blocks (index
     ranges verified against the raw bval/bvec files in agent report P2 and re-asserted here from the bvals); each block
     is normalised by its own mean b0; no registration (eddy already aligned the volumes).  Odd/even halves are by order
     of appearance within each shell, as in multi_run_prep.accumulate.
"""
import sys, time
from pathlib import Path
import numpy as np, nibabel as nib
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas
import multi_run_prep as mrp
from multi_run_prep import iter_volumes

DS = pas.REPO / "data/subjects/connectome2_ds006181"
RAW = DS / "sub-01/dwi"
PRE = DS / "derivatives/preprocessed_dwi/sub-01"
# (acq label, Delta, nominal shells); order: reference run (Delta 13 high b) first
RUNS = [("D13d6highb64dirs", 13., [2400., 3450., 4750., 6000.]), ("D13d6lowb32dirs", 13., [50., 350., 800., 1500.]),
        ("D30d6highb64dirs", 30., [4250., 6750., 9850., 13500., 17800.]), ("D30d6lowb32dirs", 30., [200., 950., 2300.])]
# index ranges [start, end) of each run inside the preprocessed file (report P2)
BLOCKS = {"D30d6lowb32dirs": (10, 125), "D30d6highb64dirs": (125, 470), "D13d6highb64dirs": (470, 746), "D13d6lowb32dirs": (746, 896)}


def raw():
    runs = [(RAW / f"sub-01_acq-{a}_dir-AP_dwi", D, nom) for a, D, nom in RUNS]
    mrp.runs_for = lambda dataset, sub: (runs, "none")          # dataset != "c2" -> reference = runs[0]
    mrp.main("c2raw", "sub-01")


def pre():
    t0 = time.time()
    img = nib.load(str(PRE / "sub-01_preprocessed_dwi.nii.gz"))
    bval = np.loadtxt(PRE / "sub-01_preprocessed_dwi.bval").ravel()
    dt = np.loadtxt(PRE / "sub-01_preprocessed.diffusionTime").ravel()
    pe = np.loadtxt(PRE / "sub-01_preprocessed.phaseEncoding").ravel()
    assert len(bval) == len(dt) == len(pe) == img.shape[3] == 896
    assert (pe[:10] == -1).all() and (pe[10:] == 1).all() and (bval[:10] < 25).all()
    shp = img.shape[:3]
    st = {}
    for a, D, nom in RUNS:
        s, e = BLOCKS[a]
        assert (dt[s:e] == D).all(), a
        rb = np.loadtxt(RAW / f"sub-01_acq-{a}_dir-AP_dwi.bval").ravel()
        nomz = np.array([0.] + nom)
        snap = lambda b: nomz[np.argmin(np.abs(nomz[None, :] - b[:, None]), 1)]
        pb = np.where(bval[s:e] == 2401, 2400, bval[s:e])
        assert len(rb) == e - s and (snap(rb) == snap(pb)).all(), a      # same shell sequence as the raw run
        k = len(nom)
        st[a] = dict(nom=np.array(nom), S=np.zeros((k,) + shp), Q=np.zeros((k,) + shp), N=np.zeros(k, int), H=np.zeros((k, 2) + shp),
                     NH=np.zeros((k, 2), int), b0s=np.zeros(shp), b0q=np.zeros(shp), n0=0)
    owner = np.full(896, "", object)
    for a, (s, e) in BLOCKS.items():
        owner[s:e] = a
    for v, vol in iter_volumes(img):
        a = owner[v]
        if a == "":
            continue
        x = np.asarray(vol, np.float64); r = st[a]
        if bval[v] < 25:
            r["b0s"] += x; r["b0q"] += x * x; r["n0"] += 1
        else:
            b = 2400. if bval[v] == 2401 else bval[v]
            s = int(np.argmin(np.abs(r["nom"] - b)))
            assert abs(r["nom"][s] - b) < 1, (a, b)
            r["H"][s, r["N"][s] % 2] += x; r["NH"][s, r["N"][s] % 2] += 1
            r["S"][s] += x; r["Q"][s] += x * x; r["N"][s] += 1
    shells, mean, msq, ndir, hdiff, b0sd_rel, b0_stack = [], [], [], [], [], [], []
    for a, D, nom in RUNS:
        r = st[a]; n0 = r["n0"]; N = r["N"]
        b0 = r["b0s"] / n0
        b0sd = np.sqrt(np.clip(r["b0q"] / n0 - b0 * b0, 0, None) * n0 / max(n0 - 1, 1))
        hd = r["H"][:, 0] / r["NH"][:, 0, None, None, None] - r["H"][:, 1] / r["NH"][:, 1, None, None, None]
        print(f"  block {a}: Delta {D}, shells {nom}, n {N.tolist()}, n_b0 {n0}; whole-volume b0 mean {b0.mean():.3f}", flush=True)
        b0_stack.append(b0)
        with np.errstate(divide="ignore", invalid="ignore"):
            b0sd_rel.append(np.where(b0 > 0, b0sd / b0, 0))
            for s, b in enumerate(nom):
                shells.append((D, b)); ndir.append(int(N[s]))
                mean.append(np.where(b0 > 0, r["S"][s] / N[s] / b0, 0)); msq.append(np.where(b0 > 0, r["Q"][s] / N[s] / b0 ** 2, 0))
                hdiff.append(np.where(b0 > 0, hd[s] / b0, 0))
    out = pas.WORK / "c2pre_sub-01_maps.npz"
    np.savez_compressed(out, shells=np.array(shells), n_dirs=np.array(ndir), mean=np.array(mean, np.float32), msq=np.array(msq, np.float32),
                        halfdiff=np.array(hdiff, np.float32), b0=np.mean(b0_stack, 0).astype(np.float32), b0_runs=np.array(b0_stack, np.float32),
                        b0sd_rel=np.sqrt(np.mean(np.array(b0sd_rel) ** 2, 0)).astype(np.float32), affine=img.affine, shifts=np.zeros(4))
    print(f"wrote {out.name}: shells {shells}; total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    {"raw": raw, "pre": pre}[sys.argv[1]]()
