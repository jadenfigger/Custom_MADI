"""Lead's own checks for the preprocessed-data test (12 Nov 2026 evening).  Independent of window_test_preproc.py.

 1. CSF b-scale and noise floor on a usable pure-CSF voxel set.  The subagent's ventricle mask (brain mask eroded a
    further 8 voxels) left 1-6 voxels.  Here: CSF-like voxels (ADC 350->800 > 2.5 and S350 > 0.2) inside the FILLED,
    UN-ERODED brain mask, then eroded one voxel (6-neighbourhood), so every kept voxel is surrounded by CSF-like voxels.
 2. Class-median fit recomputed from the maps with pas.profile_chi2 only (no window_test_matched.process).

  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/c2_sub01_lead_checks.py > work/c2_sub01_lead_checks.log
"""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas
import window_test as wt

BS, BL = wt.BS, wt.BL
FILES = {"C2 sub-01raw": "c2raw_sub-01_maps.npz", "C2 sub-01pre": "c2pre_sub-01_maps.npz", "C2 sub-02": "c2_sub-02_maps.npz", "C2 sub-03": "c2_sub-03_maps.npz"}
lib2 = pas.Lib(pas.WORK / "lib_d6_D13-30_allb_rhoV2x.npz")
sh2 = [(13., b) for b in BS] + [(30., b) for b in BL]
L = lib2.signals(sh2); sig9 = np.full(9, pas.SIGMA_M)
out = {}
for lab, fn in FILES.items():
    z = np.load(pas.WORK / fn)
    key = {(float(d), float(b)): i for i, (d, b) in enumerate(z["shells"])}
    M = lambda D, b: z["mean"][key[(D, b)]].astype(float)
    b0 = z["b0"]
    filled = ndi.binary_fill_holes(b0 > 0.3 * np.percentile(b0, 98))
    mask = ndi.binary_erosion(filled, iterations=2)
    hd = z["halfdiff"][key[(13., 50.)]].astype(float); n50 = int(z["n_dirs"][key[(13., 50.)]])
    sigmap = np.sqrt(ndi.uniform_filter(hd ** 2, 5)) * np.sqrt(n50) / 2
    S50, S350, S800, S200, S950 = M(13., 50.), M(13., 350.), M(13., 800.), M(30., 200.), M(30., 950.)
    with np.errstate(divide="ignore", invalid="ignore"):
        d2 = -np.log(np.clip(S800 / np.clip(S350, 1e-6, None), 1e-6, None)) / 0.45
    csf = filled & (d2 > 2.5) & (S350 > 0.2)
    core = ndi.binary_erosion(csf, iterations=1)
    lab3, n3 = ndi.label(core)
    print(f"\n=== {lab}: filled mask {int(filled.sum())}, eroded mask {int(mask.sum())}, CSF-like {int(csf.sum())}, CSF core (eroded 1) {int(core.sum())} in {n3} components ===")
    for nm, m in (("CSF core", core), ("CSF core inside eroded brain mask", core & mask)):
        if m.sum() < 5:
            print(f"   {nm}: only {int(m.sum())} voxels"); continue
        b = np.array([0.05, 0.35, 0.8]); Y = np.log(np.clip(np.stack([S50[m], S350[m], S800[m]]), 1e-6, None))
        slope = -np.polyfit(b, Y, 1)[0]
        dl = -np.log(np.clip(S950[m] / np.clip(S200[m], 1e-6, None), 1e-6, None)) / 0.75
        mm = lambda a: -np.polyfit(b, np.log([S50[m].mean(), S350[m].mean(), S800[m].mean()]), 1)[0]
        print(f"   {nm}: n {int(m.sum())}; short-Delta D (LS b50/350/800) median {np.median(slope):.3f} [IQR {np.percentile(slope,25):.3f}-{np.percentile(slope,75):.3f}], from voxel-mean signals {mm(0):.3f}; "
              f"two-point 350->800 median {np.median(d2[m]):.3f}; long-Delta D (200->950) median {np.median(dl):.3f} [IQR {np.percentile(dl,25):.3f}-{np.percentile(dl,75):.3f}], "
              f"from means {-np.log(S950[m].mean()/S200[m].mean())/0.75:.3f}")
        s = sigmap[m].mean()
        print(f"      sigma (b50 split) mean over these voxels {s:.5f}; floor table: shell, mean signal m, m/sigma (Rayleigh 1.2533), sqrt(mean msq)/sigma (1.4142)")
        fl = []
        for D, bb in ((13., 6000.), (30., 6750.), (30., 9850.), (30., 13500.), (30., 17800.)):
            mval = M(D, bb)[m].mean(); q = np.sqrt(z["msq"][key[(D, bb)]].astype(float)[m].mean())
            print(f"      D{int(D)} b{int(bb):5d}: m {mval:.5f}  m/sigma {mval/s:.3f}  rms/sigma {q/s:.3f}")
            if D == 30.: fl.append(mval)
        out[(lab, nm)] = dict(n=int(m.sum()), floor=float(np.mean(fl)), sigma=float(s))
    # noise level summaries
    print(f"   sigma map: median over eroded mask {np.median(sigmap[mask]):.5f}; b0 temporal SD/b0 median {np.median(z['b0sd_rel'][mask]):.5f}")
    out[(lab, "sig")] = float(np.median(sigmap[mask]))
    # independent class-median fit (2nd-moment correction with own sigma; and no correction)
    idx = np.flatnonzero(mask.ravel()); sg = sigmap.ravel()[idx]
    c9 = [key[x] for x in sh2]
    mean = z["mean"][c9].reshape(9, -1)[:, idx].astype(float); msq = z["msq"][c9].reshape(9, -1)[:, idx].astype(float)
    sm = np.sqrt(np.clip(msq - 2 * sg[None] ** 2, 0, None))
    r = wt.class_rule(sm[0], sm[3])
    for tag, arr in (("2nd-moment", sm), ("none", mean)):
        med = np.median(arr[:, r], 1)[None]
        for mode, amp in (("a=1", None), ("a free", (0.8, 1.25))):
            c, i, a = pas.profile_chi2(med, L, sig9, amp)
            # second and third best distinct-V entries, to see how flat the minimum is across the V grid
            X = med / sig9; Yl = L / sig9
            aa = np.ones(len(L)) if amp is None else np.clip((Yl @ X[0]) / (Yl ** 2).sum(1), *amp)
            chi = ((X - aa[:, None] * Yl) ** 2).sum(1)
            Vs = np.unique(np.round(lib2.V, 4)); prof = np.array([chi[np.isclose(lib2.V, v, atol=1e-4)].min() for v in Vs])
            sel = (Vs > 0.25) & (Vs < 1.0)
            print(f"   class n {int(r.sum())}; {tag:10s} {mode:6s}: V {lib2.V[i[0]]:.4f} k_io {lib2.kio[i[0]]:.0f} rho {lib2.rho[i[0]]:.4f} v_i {lib2.vi[i[0]]:.4f} a {a[0]:.4f} chi2 {c[0]:.4f}"
                  f" | chi2 profile over V: " + ", ".join(f"{v:.3f}:{p:.2f}" for v, p in zip(Vs[sel], prof[sel])))
    del z
print("\n=== summary: R_sigma and floor ratio F on the CSF-core voxel sets ===")
print(f"   R_sigma (ratio of mask medians) = {out[('C2 sub-01pre','sig')]/out[('C2 sub-01raw','sig')]:.4f}")
for nm in ("CSF core", "CSF core inside eroded brain mask"):
    if ("C2 sub-01pre", nm) in out and ("C2 sub-01raw", nm) in out:
        p, q = out[("C2 sub-01pre", nm)], out[("C2 sub-01raw", nm)]
        print(f"   {nm}: F = {p['floor']/q['floor']:.3f} (pre floor {p['floor']:.5f} on {p['n']} voxels; raw floor {q['floor']:.5f} on {q['n']} voxels); "
              f"floor/sigma raw {q['floor']/q['sigma']:.3f}, pre {p['floor']/p['sigma']:.3f}")
