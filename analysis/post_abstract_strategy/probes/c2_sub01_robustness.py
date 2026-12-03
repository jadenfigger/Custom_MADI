"""Robustness of the preprocessed-data verdict (lead, 13 Nov 2026).  Answers the points the red team (T5) raised or left open.

Class-median fits only (pas.profile_chi2), preprocessed and raw sub-01 maps.
 1. P-rawsig with R = 0.958 (median voxelwise ratio) instead of 0.926 (ratio of medians).
 2. Floor ratio F on the SAME voxels in raw and preprocessed images (intersection of the two CSF-core sets; grids identical).
 3. Shell subsets: without the two highest long-Delta shells; only b <= 4750.
 4. Class-rule thresholds perturbed.  5. Left/right and superior/inferior halves.  6. sigma x 0.7 / 1.3.
 7. Flatness: minimum chi2 over library entries with V >= 0.64 pL (a = 1) and V >= 0.75 pL (a free), versus the global minimum.
 8. Same-correction denominators (CDMD 'none' V = 0.8153) next to the fixed ones.

  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/c2_sub01_robustness.py > work/c2_sub01_robustness.log
"""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas
import window_test as wt

BS, BL = wt.BS, wt.BL
SH = [(13., b) for b in BS] + [(30., b) for b in BL]
lib = pas.Lib(pas.WORK / "lib_d6_D13-30_allb_rhoV2x.npz")
LALL = lib.signals(SH)
VC = {"a=1": 0.7539, "a free": 0.8822}; KC = {"a=1": 75., "a free": 60.}


def load(fn):
    z = np.load(pas.WORK / fn)
    key = {(float(d), float(b)): i for i, (d, b) in enumerate(z["shells"])}
    b0 = z["b0"]; filled = ndi.binary_fill_holes(b0 > 0.3 * np.percentile(b0, 98)); mask = ndi.binary_erosion(filled, iterations=2)
    hd = z["halfdiff"][key[(13., 50.)]].astype(float); n50 = int(z["n_dirs"][key[(13., 50.)]])
    with np.errstate(invalid="ignore"):
        sig = np.sqrt(ndi.uniform_filter(hd ** 2, 5)) * np.sqrt(n50) / 2
    c9 = [key[x] for x in SH]
    S350, S800 = z["mean"][key[(13., 350.)]].astype(float), z["mean"][key[(13., 800.)]].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        d2 = -np.log(np.clip(S800 / np.clip(S350, 1e-6, None), 1e-6, None)) / 0.45
    core = ndi.binary_erosion(filled & (d2 > 2.5) & (S350 > 0.2), iterations=1)
    floor = np.mean([z["mean"][key[(30., b)]].astype(float) for b in (6750., 9850., 13500., 17800.)], 0)
    return dict(mask=mask, sig=sig, mean=z["mean"][c9].astype(float), msq=z["msq"][c9].astype(float), core=core, floor=floor)


def fit(med, keep=None, label=""):
    keep = list(range(9)) if keep is None else keep
    L = LALL[:, keep]; s = np.full(len(keep), pas.SIGMA_M); m = med[keep][None]
    out = []
    for mode, amp in (("a=1", None), ("a free", (0.8, 1.25))):
        c, i, a = pas.profile_chi2(m, L, s, amp)
        X = m[0] / s; Y = L / s
        aa = np.ones(len(L)) if amp is None else np.clip((Y @ X) / (Y ** 2).sum(1), *amp)
        chi = ((X[None] - aa[:, None] * Y) ** 2).sum(1)
        thr = 0.64 if mode == "a=1" else 0.75
        out.append(f"{mode}: V {lib.V[i[0]]:.4f} (ratio {lib.V[i[0]]/VC[mode]:.3f}) k_io {lib.kio[i[0]]:.0f} (ratio {lib.kio[i[0]]/KC[mode]:.2f}) chi2 {c[0]:.2f}; "
                   f"min chi2 with V>={thr}: {chi[lib.V >= thr].min():.2f}")
    print(f"   {label:58s} " + " | ".join(out))


def med9(d, sel, kind="2nd", sscale=1.0):
    m = d["mean"][:, sel]; q = d["msq"][:, sel]; s = d["sig"][sel] * sscale
    if kind == "2nd":
        return np.median(np.sqrt(np.clip(q - 2 * s[None] ** 2, 0, None)), 1)
    if kind == "rice":
        return np.median(wt.rice_invert(m, s[None]), 1)
    return np.median(m, 1)


def rule(d, lo_d=0.55, hi_d=0.95, lo_s=0.04, hi_s=0.115, sscale=1.0):
    s2 = np.sqrt(np.clip(d["msq"] - 2 * (d["sig"] * sscale)[None] ** 2, 0, None))
    dd = -np.log(np.clip(s2[0], 1e-6, None)) / 1.5
    return d["mask"] & (dd >= lo_d) & (dd <= hi_d) & (s2[3] < hi_s) & (s2[3] > lo_s)


P = load("c2pre_sub-01_maps.npz"); R = load("c2raw_sub-01_maps.npz")
print("=== 2. floor ratio F on identical voxels (intersection of raw and preprocessed CSF-core sets) ===")
both = P["core"] & R["core"]
print(f"   CSF core: pre {int(P['core'].sum())}, raw {int(R['core'].sum())}, intersection {int(both.sum())}")
if both.sum() >= 5:
    print(f"   mean long-Delta b>=6750 signal on the intersection: pre {P['floor'][both].mean():.5f}, raw {R['floor'][both].mean():.5f}, F = {P['floor'][both].mean()/R['floor'][both].mean():.3f}")
for nm, m in (("pre core", P["core"]), ("raw core", R["core"])):
    print(f"   on the {nm} voxels ({int(m.sum())}): pre {P['floor'][m].mean():.5f}, raw {R['floor'][m].mean():.5f}, F = {P['floor'][m].mean()/R['floor'][m].mean():.3f}")

for name, d in (("PRE", P), ("RAW", R)):
    r = rule(d)
    print(f"\n=== {name}: class voxels {int(r.sum())} ===")
    fit(med9(d, r, "2nd"), label="reference: 2nd-moment, own sigma, nine shells")
    fit(med9(d, r, "none"), label="no floor correction, nine shells")
    if name == "PRE":
        fit(med9(d, r, "rice", 1 / 0.926405), label="1. P-rawsig, R = 0.926 (as run)")
        fit(med9(d, r, "rice", 1 / 0.958332), label="1. P-rawsig, R = 0.958 (median voxelwise ratio)")
    for kind in ("2nd", "none"):
        m = med9(d, r, kind)
        fit(m, [0, 1, 2, 3, 4, 5, 6], f"3. {kind}: without long-Delta b 6750, 9850 (7 shells)")
        fit(m, [0, 1, 2, 3, 5, 6], f"3. {kind}: only b <= 4750 (6 shells)")
        fit(m, [0, 1, 2, 5], f"3. {kind}: only b <= 2400 (4 shells)")
    for kw, lab in ((dict(lo_s=0.05, hi_s=0.10), "s4750 window 0.05-0.10"), (dict(lo_d=0.6, hi_d=0.9), "diffusivity window 0.6-0.9"),
                    (dict(lo_s=0.03, hi_s=0.13, lo_d=0.5, hi_d=1.0), "wider: s4750 0.03-0.13, diffusivity 0.5-1.0")):
        rr = rule(d, **kw)
        fit(med9(d, rr, "2nd"), label=f"4. rule {lab} (n {int(rr.sum())})")
    idx = np.argwhere(d["mask"]); c = idx.mean(0)
    X, Y, Z = np.meshgrid(*[np.arange(n) for n in d["mask"].shape], indexing="ij")
    for lab, half in (("x < centre", X < c[0]), ("x >= centre", X >= c[0]), ("z < centre (inferior)", Z < c[2]), ("z >= centre (superior)", Z >= c[2]),
                      ("y < centre", Y < c[1]), ("y >= centre", Y >= c[1])):
        rr = r & half
        fit(med9(d, rr, "2nd"), label=f"5. half {lab} (n {int(rr.sum())})")
    for sc in (0.7, 1.3):
        rr = rule(d, sscale=sc)
        fit(med9(d, rr, "2nd", sc), label=f"6. sigma x {sc} in rule and correction (n {int(rr.sum())})")
print("\n=== 8. same-correction denominators for the 'none' variants: CDMD mag none V = 0.8153 (a=1) and 0.8154 (a free), from window_test_matched_fits.csv ===")
print(f"   pre P-none V 0.3717 -> ratio {0.3717/0.8153:.3f} (a=1), {0.3717/0.8154:.3f} (a free); raw none V 0.4020 -> {0.4020/0.8153:.3f}, {0.4020/0.8154:.3f}")
