"""Red-team rebuild of the preprocessed sub-01 shell maps, independent of c2_sub01_prep.py.

Reads the shipped preprocessed 4D NIfTI one volume at a time (never whole), assigns volumes to acquisitions by matching the
per-run bval files (not by the hard-coded BLOCKS table), and accumulates per-run, per-shell direction means, mean squares and
odd/even half differences normalised by the run's own mean b0.  Compares every array with work/c2pre_sub-01_maps.npz.

Outputs: a log to stdout (redirect to work/redteam_preproc_maps.log) and the rebuilt maps to the scratchpad (not the repo).

  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/redteam_preproc_maps.py > analysis/post_abstract_strategy/work/redteam_preproc_maps.log 2>&1
"""
import sys, time
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage as ndi

REPO = Path(__file__).resolve().parents[3]
DS = REPO / "data/subjects/connectome2_ds006181"
PRE = DS / "derivatives/preprocessed_dwi/sub-01"
RAW = DS / "sub-01/dwi"
WORK = REPO / "analysis/post_abstract_strategy/work"
SCR = Path(r"C:\Users\jaden\AppData\Local\Temp\claude\bc0c40d605d0c298\d7ce3aa7-e7fd-4f5a-a11e-8c80b0d97319\scratchpad")
ACQ = ["D13d6highb64dirs", "D13d6lowb32dirs", "D30d6highb64dirs", "D30d6lowb32dirs"]
DELTA = {"D13": 13.0, "D30": 30.0}
t0 = time.time()

# ---------------------------------------------------------------- 1. header-level facts
img = nib.load(str(PRE / "sub-01_preprocessed_dwi.nii.gz"))
print("pre NIfTI shape", img.shape, "dtype", img.get_data_dtype(), "zooms", img.header.get_zooms())
bval = np.loadtxt(PRE / "sub-01_preprocessed_dwi.bval").ravel()
bvec = np.loadtxt(PRE / "sub-01_preprocessed_dwi.bvec")
if bvec.shape[0] != 3:
    bvec = bvec.T
dt = np.loadtxt(PRE / "sub-01_preprocessed.diffusionTime").ravel()
pe = np.loadtxt(PRE / "sub-01_preprocessed.phaseEncoding").ravel()
N = img.shape[3]
print("pre volumes", N, "bval", len(bval), "bvec", bvec.shape, "dt", len(dt), "pe", len(pe))
print("pre unique bval (count):", {float(k): int(c) for k, c in zip(*np.unique(np.round(bval), return_counts=True))})
print("pre unique dt:", {float(k): int(c) for k, c in zip(*np.unique(dt, return_counts=True))})
print("pre unique pe:", {float(k): int(c) for k, c in zip(*np.unique(pe, return_counts=True))})

# ---------------------------------------------------------------- 2. map each raw acquisition onto the preprocessed index range
raw = {}
for a in ACQ:
    rb = np.loadtxt(RAW / f"sub-01_acq-{a}_dir-AP_dwi.bval").ravel()
    rv = np.loadtxt(RAW / f"sub-01_acq-{a}_dir-AP_dwi.bvec")
    if rv.shape[0] != 3:
        rv = rv.T
    raw[a] = (rb, rv)
    print(f"raw {a}: n {len(rb)}, unique b (count) {({float(k): int(c) for k, c in zip(*np.unique(np.round(rb / 50) * 50, return_counts=True))})}")

# Raw b-values jitter by up to ~50 s/mm^2 around a nominal shell (e.g. 3400/3450/3500) while the preprocessed file carries
# nominal values; both are snapped to the nearest nominal value from the preprocessed file's own set of DW values.
NOMSET = np.array([50., 200., 350., 800., 950., 1500., 2300., 2400., 3450., 4250., 4750., 6000., 6750., 9850., 13500., 17800.])
snap = lambda b: NOMSET[np.argmin(np.abs(NOMSET[None, :] - b[:, None]), 1)]
pb_norm = np.where(bval < 25, 0.0, snap(np.maximum(bval, 1.0)))
owner = np.full(N, "", dtype=object); start = {}
for a in ACQ:
    rb, rv = raw[a]
    n = len(rb)
    rb_norm = np.where(rb < 25, 0.0, snap(np.maximum(rb, 1.0)))
    hits = []
    for s in range(0, N - n + 1):
        seg = pb_norm[s:s + n]
        if np.all(seg == rb_norm):
            # direction agreement on the diffusion-weighted volumes (eddy may rotate bvecs slightly)
            dw = rb > 25
            dots = np.abs(np.sum(bvec[:, s:s + n][:, dw] * rv[:, dw], 0))
            hits.append((s, float(np.median(dots)), float(np.mean(dots > 0.9))))
    print(f"raw {a}: exact bval-sequence matches in preprocessed file at start indices {[(h[0], round(h[1], 4), round(h[2], 3)) for h in hits]}")
    assert len(hits) == 1, (a, hits)
    s = hits[0][0]; start[a] = (s, s + n); owner[s:s + n] = a
    print(f"   -> preprocessed indices [{s},{s + n}) assigned to {a}; bvec |dot| median {hits[0][1]:.4f}, fraction > 0.9: {hits[0][2]:.3f}")
unassigned = np.flatnonzero(owner == "")
print("unassigned preprocessed indices:", unassigned.tolist(), "bval there:", bval[unassigned].tolist(), "pe there:", pe[unassigned].tolist())
for a in ACQ:
    s, e = start[a]
    assert (dt[s:e] == DELTA[a[:3]]).all(), a
    assert (pe[s:e] == 1).all(), a
print("Delta (diffusionTime) and phase-encoding checks inside each assigned block: OK")

# ---------------------------------------------------------------- 3. one pass over the 4D file, volume by volume
nom = {}
for a in ACQ:
    rb, _ = raw[a]
    nom[a] = np.unique(snap(rb[rb > 25]))
shape3 = img.shape[:3]
acc = {}
for a in ACQ:
    k = len(nom[a])
    acc[a] = dict(b0=np.zeros(shape3), b0n=0, S=np.zeros((k,) + shape3), Q=np.zeros((k,) + shape3), H0=np.zeros((k,) + shape3),
                  H1=np.zeros((k,) + shape3), Ncnt=np.zeros(k, int), n0=np.zeros(k, int), c_half=np.zeros(k, int))
for v in range(N):
    a = owner[v]
    if a == "":
        continue
    x = np.asanyarray(img.dataobj[..., v], dtype=np.float64)
    r = acc[a]
    if bval[v] < 25:
        r["b0"] += x; r["b0n"] += 1
    else:
        sn = int(np.flatnonzero(nom[a] == pb_norm[v])[0])
        r["S"][sn] += x; r["Q"][sn] += x * x
        half = r["Ncnt"][sn] % 2                       # odd/even by order of appearance within this shell of this run
        (r["H0"] if half == 0 else r["H1"])[sn] += x
        r["Ncnt"][sn] += 1
print(f"pass complete: {time.time() - t0:.0f}s", flush=True)

# ---------------------------------------------------------------- 4. normalise, own mask, own sigma
b0_run = {}
for a in ACQ:
    r = acc[a]; b0_run[a] = r["b0"] / r["b0n"]
    print(f"{a}: b0 volumes {r['b0n']}, shell counts {r['Ncnt'].tolist()}, mean b0 {b0_run[a].mean():.3f}")
b0_all = np.mean([b0_run[a] for a in ACQ], 0)
mask = b0_all > 0.3 * np.percentile(b0_all, 98)
mask = ndi.binary_erosion(ndi.binary_fill_holes(mask), iterations=2)
print("own mask voxels:", int(mask.sum()))

keys = []; MEAN = []; MSQ = []; HD = []; NDIR = []; SIG = {}
for a in ACQ:
    r = acc[a]; b0 = b0_run[a]; D = DELTA[a[:3]]
    for sn, bn in enumerate(nom[a]):
        n = int(r["Ncnt"][sn]); h0 = n // 2 + n % 2; h1 = n // 2
        with np.errstate(divide="ignore", invalid="ignore"):
            m = np.where(b0 > 0, r["S"][sn] / n / b0, 0.0)
            q = np.where(b0 > 0, r["Q"][sn] / n / b0 ** 2, 0.0)
            hd = np.where(b0 > 0, (r["H0"][sn] / h0 - r["H1"][sn] / h1) / b0, 0.0)
        keys.append((D, float(bn))); MEAN.append(m); MSQ.append(q); HD.append(hd); NDIR.append(n)
        if (D, float(bn)) == (13.0, 50.0):
            n50 = n; hd50 = hd
with np.errstate(invalid="ignore"):
    sig = np.sqrt(ndi.uniform_filter(hd50 ** 2, 5)) * np.sqrt(n50) / 2
np.savez_compressed(SCR / "redteam_preproc_rebuilt.npz", keys=np.array(keys), mean=np.array(MEAN, np.float32), msq=np.array(MSQ, np.float32),
                    halfdiff=np.array(HD, np.float32), n=np.array(NDIR), b0=b0_all.astype(np.float32), sigma=sig.astype(np.float32), mask=mask)

# ---------------------------------------------------------------- 5. compare with the existing npz (work/c2pre_sub-01_maps.npz)
z = np.load(WORK / "c2pre_sub-01_maps.npz", allow_pickle=True)
zs = [(float(d), float(b)) for d, b in z["shells"]]
print("\ncomparison with work/c2pre_sub-01_maps.npz (shell by shell, over own mask):")
print(f"  b0 max|diff| {np.max(np.abs(z['b0'] - b0_all)):.3g}; mask identical: n_old {int((ndi.binary_erosion(ndi.binary_fill_holes(z['b0'] > 0.3 * np.percentile(z['b0'], 98)), iterations=2)).sum())}")
mx = 0.0
for i, kk in enumerate(keys):
    j = zs.index(kk)
    dm = np.max(np.abs(z["mean"][j][mask] - np.array(MEAN[i])[mask]))
    dq = np.max(np.abs(z["msq"][j][mask] - np.array(MSQ[i])[mask]))
    dh = np.max(np.abs(z["halfdiff"][j][mask] - np.array(HD[i])[mask]))
    mx = max(mx, dm, dq, dh)
    print(f"  {kk}: n {NDIR[i]} (npz {int(z['n_dirs'][j])}); max|diff| mean {dm:.2e} msq {dq:.2e} halfdiff {dh:.2e}; mean-signal median over mask {np.median(np.array(MEAN[i])[mask]):.4f}")
print(f"overall max abs difference in any shell map over mask: {mx:.3e}")
sg_old = None
i50 = zs.index((13.0, 50.0))
with np.errstate(invalid="ignore"):
    sg_old = np.sqrt(ndi.uniform_filter(z["halfdiff"][i50].astype(float) ** 2, 5)) * np.sqrt(int(z["n_dirs"][i50])) / 2
print(f"sigma map max|diff| vs npz-derived sigma over mask: {np.nanmax(np.abs(sg_old[mask] - sig[mask])):.3e}")
print(f"done {time.time() - t0:.0f}s")
