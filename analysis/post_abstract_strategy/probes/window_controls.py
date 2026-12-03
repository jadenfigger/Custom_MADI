"""Window-tracking controls (X3, 12 Nov 2026).  Reuses pas.py and window_test.py; writes only under work/.

Control 1: whole-brain CDMD sub-002 grey-matter-like class from the prepared real-valued shell averages (sanity check against
           the 379-voxel sample in work/window_test_signals.csv).
Control 2: class-median signals from work/window_test_signals.csv refitted on 9, 8 (no long b9850) and 7 shells (also no short b6000).
Control 3: Connectome 2.0 second-moment noise map x 0.7 / 1.0 / 1.3, class voxel set fixed at factor 1.0.
Run from repo root:  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/window_controls.py > analysis/post_abstract_strategy/work/window_controls.log
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas
from window_test import BS, BL, class_rule, corrections

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
SH_C = [(19., b) for b in BS] + [(49., b) for b in BL]     # CDMD shells
SH_2 = [(13., b) for b in BS] + [(30., b) for b in BL]     # Connectome 2.0 shells
LAB = [f"b{int(b)} short" for b in BS] + [f"b{int(b)} long" for b in BL]
PREP = pas.REPO / "data/subjects/cdmd/derivatives/madi-prep/sub-002/ses-01/dwi"
libC = pas.Lib(pas.WORK / "lib_d8_D19-49_allb_rhoV2x.npz"); lib2 = pas.Lib(pas.WORK / "lib_d6_D13-30_allb_rhoV2x.npz")
ref = pd.read_csv(pas.WORK / "window_test_signals.csv", index_col=0).loc[LAB]
rows = []


def fit(ctrl, label, med, lib, shells):
    """Class-median signal -> profile fit with sigma = SIGMA_M, amplitude fixed (a=1) and free (0.8-1.25). Appends two rows."""
    L = lib.signals(shells); s = np.full(len(shells), pas.SIGMA_M)
    for mode, amp in (("a=1", None), ("a free", (0.8, 1.25))):
        c, i, a = pas.profile_chi2(np.asarray(med, float)[None, :], L, s, amp)
        rows.append(dict(control=ctrl, label=label, mode=mode, n_shells=len(shells), kio=lib.kio[i[0]], rho=lib.rho[i[0]],
                         V=lib.V[i[0]], vi=lib.vi[i[0]], amp=a[0], chi2=c[0]))


def load_shellavg(d):
    stem = PREP / f"sub-002_ses-01_part-real_acq-delta{d}_desc-shellavg_dwi"
    img = nib.load(str(stem) + ".nii.gz"); bv = np.loadtxt(str(stem) + ".bval")
    return img.get_fdata(), bv


# ------------------------------------------------------------------ Control 1: whole-brain class
print("=== Control 1. whole-brain CDMD sub-002 class (real-valued shell averages) ===")
A, bvA = load_shellavg("19"); B, bvB = load_shellavg("49")
assert np.allclose(bvA, [0] + BS) and np.allclose(bvB, [0] + BL) and A.shape[:3] == B.shape[:3], (bvA, bvB)
v0 = A[..., 0]
mask = ndi.binary_erosion(ndi.binary_fill_holes(v0 > 0.3 * np.percentile(v0, 98)), iterations=2)
mA, mB = A[mask], B[mask]
keep = (mA[:, 0] > 0) & (mB[:, 0] > 0)
S_short = mA[keep, 1:] / mA[keep, :1]          # b 1500, 2400, 3450, 4750, 6000 normalised by own volume 0
S_long = mB[keep, 1:] / mB[keep, :1]           # b 2300, 4250, 6750, 9850
S9 = np.hstack([S_short, S_long])
rule = class_rule(S9[:, 0], S9[:, 3])
print(f"mask voxels {int(mask.sum())}; with positive b0 in both files {int(keep.sum())}; class voxels {int(rule.sum())}")
med1 = np.median(S9[rule], 0)
cmp = pd.DataFrame({"whole-brain class median": med1, "CDMD real (379-voxel sample)": ref["CDMD real"].values}, index=LAB)
cmp["ratio"] = cmp.iloc[:, 0] / cmp.iloc[:, 1]
print(cmp.round(4).to_string())
print(f"max |ratio - 1| = {np.abs(cmp['ratio'] - 1).max():.4f}; within 5%: {bool(np.abs(cmp['ratio'] - 1).max() <= 0.05)}")
fit("C1 whole-brain CDMD real", "class median", med1, libC, SH_C)
print("sample-based reference (work/window_test_fits.csv, CDMD sub-002 (rule voxels), real, class median):")
fr = pd.read_csv(pas.WORK / "window_test_fits.csv")
print(fr[(fr.set == "CDMD sub-002 (rule voxels)") & (fr.data == "real") & (fr.level == "class median")][["mode", "n", "kio", "rho", "V", "vi", "amp", "chi2"]].round(4).to_string(index=False))

# ------------------------------------------------------------------ Control 2: fewer shells (class medians from work/window_test_signals.csv)
print("\n=== Control 2. class-median signals with the highest-b shells dropped ===")
SETS = {"9 shells": [], "8 shells (no long b9850)": [8], "7 shells (no long b9850, short b6000)": [8, 4]}
COLS = [("CDMD real", libC, SH_C), ("CDMD mag 2nd-moment", libC, SH_C),
        ("C2 sub-02 mag 2nd-moment", lib2, SH_2), ("C2 sub-03 mag 2nd-moment", lib2, SH_2)]
for name, drop in SETS.items():
    keep_i = [i for i in range(9) if i not in drop]
    for col, lib, shells in COLS:
        fit(f"C2 {name}", col, ref[col].values[keep_i], lib, [shells[i] for i in keep_i])

# ------------------------------------------------------------------ Control 3: Connectome 2.0 noise-map factor
print("\n=== Control 3. Connectome 2.0 noise-map factor (2nd-moment correction; class voxels fixed at factor 1.0) ===")
sig_tab = {}
for sub in ("sub-02", "sub-03"):
    z = np.load(pas.WORK / f"c2_{sub}_maps.npz")
    k2 = {tuple(x): i for i, x in enumerate(z["shells"])}
    b0 = z["b0"]
    m3 = ndi.binary_erosion(ndi.binary_fill_holes(b0 > 0.3 * np.percentile(b0, 98)), iterations=2)
    n50 = int(z["n_dirs"][k2[(13., 50.)]]); hd = z["halfdiff"][k2[(13., 50.)]].astype(float)
    sigmap = np.sqrt(ndi.uniform_filter(hd ** 2, 5)) * np.sqrt(n50) / 2
    idx = np.flatnonzero(m3.ravel()); c9 = [k2[x] for x in SH_2]
    mean = z["mean"][c9].reshape(9, -1)[:, idx].astype(float); msq = z["msq"][c9].reshape(9, -1)[:, idx].astype(float)
    sg = sigmap.ravel()[idx]
    cor1 = corrections(mean, msq, sg)["2nd-moment"]
    r = class_rule(cor1[0], cor1[3])
    print(f"{sub}: class voxels (factor 1.0) {int(r.sum())}")
    for f in (0.7, 1.0, 1.3):
        med = np.median(corrections(mean, msq, f * sg)["2nd-moment"][:, r], 1)
        sig_tab[f"{sub} x{f}"] = med
        fit(f"C3 {sub} factor {f}", "class median", med, lib2, SH_2)
    chk = np.abs(sig_tab[f"{sub} x1.0"] - ref[f"C2 {sub} mag 2nd-moment"].values).max()
    print(f"   check: factor 1.0 signals vs window_test_signals.csv column 'C2 {sub} mag 2nd-moment': max abs diff {chk:.2e}")
print("class-median nine-shell signals:")
print(pd.DataFrame(sig_tab, index=LAB).round(4).to_string())

# ------------------------------------------------------------------ tables
df = pd.DataFrame(rows)
df.to_csv(pas.WORK / "window_controls.csv", index=False)
print("\n=== all fits (work/window_controls.csv) ===")
print(df.round(4).to_string(index=False))


def row(ctrl, label, mode):
    return df[(df.control == ctrl) & (df.label == label) & (df["mode"] == mode)].iloc[0]


print("\n=== Control 2 ratios: C2 mag 2nd-moment / CDMD mag 2nd-moment (class median) ===")
out = []
for name in SETS:
    for mode in ("a=1", "a free"):
        cd = row(f"C2 {name}", "CDMD mag 2nd-moment", mode)
        for sub in ("sub-02", "sub-03"):
            c2 = row(f"C2 {name}", f"C2 {sub} mag 2nd-moment", mode)
            out.append(dict(shells=name, mode=mode, sub=sub, V_ratio=c2.V / cd.V, k_ratio=c2.kio / cd.kio))
print(pd.DataFrame(out).round(3).to_string(index=False))

print("\n=== Control 3 ratios to CDMD mag 2nd-moment (9 shells, class median) ===")
out = []
for sub in ("sub-02", "sub-03"):
    for f in (0.7, 1.0, 1.3):
        for mode in ("a=1", "a free"):
            cd = row("C2 9 shells", "CDMD mag 2nd-moment", mode); x = row(f"C3 {sub} factor {f}", "class median", mode)
            out.append(dict(sub=sub, factor=f, mode=mode, V_ratio=x.V / cd.V, k_ratio=x.kio / cd.kio))
print(pd.DataFrame(out).round(3).to_string(index=False))
