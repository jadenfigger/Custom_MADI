"""Comparison QC: as-acquired recon vs the fixed (pvecho) recon of FSE-DWI_11-03-2026_v184_testE.

Inputs : the two raw NIfTIs, the two output roots (prep/ + fits/), the reused brain mask (NEW/prep/brain_mask.nii.gz).
Outputs: <new-root>/figures/compare/
  ratio_per_direction_before_after.png   single-direction S(D40)/S(D15), Rician-uncorrected, b = 1000 and 2500
  ratio_dorsal_ventral_table.csv         dorsal (y>64) / ventral (y<58) median ratio per direction and b
  pe_profiles.png                        y-profiles (mean over x 45-75), log scale
  ghost_floor.csv                        ghost/background RMS per DW volume
  maps_compare_means.png, maps_compare_unc_amb.png
  compare_summary.csv, compare_dorsal_ventral.csv
Run from the repo root:  PYTHONUTF8=1 python analysis/fse_v184_testE/compare_recons.py
Crop x 30-90, y 38-80 (plot .T, origin='lower').  Volume numbers in titles are 1-based acquisition rows.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TAG = "FSE-DWI_11-03-2026_v184_testE"
EXPDIR = Path(r"C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing"
              r"\DWI-FSE-Sequence\experiments") / TAG
X0, X1, Y0, Y1 = 30, 90, 38, 80
ARMS = ("D15", "D40", "all")
PARAMS = ("kio", "rho", "V")
SCALE = {"kio": 1.0, "rho": 1e-6, "V": 1.0}
LABEL = {"kio": "k_io (1/s)", "rho": "rho (1e6 cells/uL)", "V": "V (pL)"}
BS_TAB = (1000, 2500, 4000, 6000)
BS_FIG = (1000, 2500)
DORS, VENT = 64, 58

ap = argparse.ArgumentParser()
ap.add_argument("--orig-raw", type=Path, default=EXPDIR / f"{TAG}.nii.gz")
ap.add_argument("--new-raw", type=Path, default=EXPDIR / f"{TAG}_pvecho.nii.gz")
ap.add_argument("--orig-root", type=Path, default=REPO / "data/outputs" / TAG)
ap.add_argument("--new-root", type=Path, default=REPO / "data/outputs" / f"{TAG}_pvecho")
args = ap.parse_args()
OUT = args.new_root / "figures" / "compare"
OUT.mkdir(parents=True, exist_ok=True)
ROOTS = {"as-acquired": args.orig_root, "pvecho": args.new_root}
RECONS = list(ROOTS)

# ---- acquisition ----------------------------------------------------------------------------------------------
rows = list(csv.DictReader(open(EXPDIR / "acquisition_rows.csv")))
b_acq = np.array([float(r["acq_b"]) for r in rows])
g_acq = np.array([[float(r["acq_x"]), float(r["acq_y"]), float(r["acq_z"])] for r in rows]) / 1000.0
D_acq = np.array([float(r["acq_deltas_us"]) for r in rows]) / 1000.0
raw = {"as-acquired": np.asarray(nib.load(str(args.orig_raw)).dataobj, dtype=np.float64)[:, :, 0, :],
       "pvecho": np.asarray(nib.load(str(args.new_raw)).dataobj, dtype=np.float64)[:, :, 0, :]}
mask = np.asarray(nib.load(str(args.new_root / "prep/brain_mask.nii.gz")).dataobj)[:, :, 0] > 0
mask_o = np.asarray(nib.load(str(args.orig_root / "prep/brain_mask.nii.gz")).dataobj)[:, :, 0] > 0
assert np.array_equal(mask, mask_o), "the two roots do not share the same brain mask"
yy = np.broadcast_to(np.arange(128)[None, :], (128, 128))
dorsal, ventral = mask & (yy > DORS), mask & (yy < VENT)
print(f"mask voxels {int(mask.sum())}; dorsal (y>{DORS}) {int(dorsal.sum())}; ventral (y<{VENT}) {int(ventral.sum())}")

# direction list: unique non-b0 directions in the order of first appearance among (D15, b=1000)
dirs = []
for i in np.where((b_acq == 1000) & (D_acq == 15))[0]:
    dirs.append(g_acq[i])
dirs = np.array(dirs)
dirs = dirs[np.argsort(-dirs[:, 1])]          # descending g_y


def vol_index(D, b, g):
    hit = np.where((D_acq == D) & (b_acq == b) & np.all(np.abs(g_acq - g) < 1e-6, axis=1))[0]
    assert len(hit) == 1, (D, b, g, hit)
    return int(hit[0])


IDX = {(d, b): (vol_index(15, b, dirs[d]), vol_index(40, b, dirs[d])) for d in range(len(dirs)) for b in BS_TAB}


def ratio_map(recon, d, b):
    i15, i40 = IDX[(d, b)]
    s = raw[recon]
    return s[:, :, i40] / s[:, :, i15]


def dlabel(g):
    return f"({g[0]:+.2f}, {g[1]:+.2f}, {g[2]:+.2f})"


# ---- 1. ratio per direction figure + dorsal/ventral table ------------------------------------------------------
cmap = plt.get_cmap("RdBu_r").copy()
cmap.set_bad("0.85")
crop = lambda a: a[X0:X1, Y0:Y1].T  # noqa: E731
nd = len(dirs)
fig, axes = plt.subplots(2 * len(BS_FIG), nd, figsize=(2.15 * nd + 1.0, 1.75 * 2 * len(BS_FIG) + 1.0),
                         constrained_layout=True, squeeze=False)
for bi, b in enumerate(BS_FIG):
    for ri, recon in enumerate(RECONS):
        for d in range(nd):
            ax = axes[2 * bi + ri, d]
            r = np.where(mask, ratio_map(recon, d, b), np.nan)
            im = ax.imshow(crop(r), origin="lower", cmap=cmap, vmin=0.6, vmax=1.4, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if 2 * bi + ri == 0:
                ax.set_title(f"{dlabel(dirs[d])}\ng_y = {dirs[d][1]:+.2f}", fontsize=8)
            if d == 0:
                ax.set_ylabel(f"b = {b}\n{recon}", fontsize=9)
fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01, label="S(D40) / S(D15), single direction, no Rician correction")
fig.suptitle("Single-direction S(D40)/S(D15): as-acquired vs pvecho recon (brain mask, RdBu_r 0.6-1.4)", fontsize=10)
fig.savefig(OUT / "ratio_per_direction_before_after.png", dpi=150)
plt.close(fig)

print("\nDorsal (y>64) / ventral (y<58) median S(D40)/S(D15), Rician-uncorrected, per direction")
hdr = f"{'direction':>22s} {'g_y':>6s} {'b':>5s} | {'orig dors':>9s} {'orig vent':>9s} {'pve dors':>9s} {'pve vent':>9s}"
print(hdr)
tab_rows, logdv = [], {r: [] for r in RECONS}
for d in range(nd):
    for b in BS_TAB:
        rec = {}
        for recon in RECONS:
            r = ratio_map(recon, d, b)
            rec[recon] = (float(np.median(r[dorsal])), float(np.median(r[ventral])))
            if b in BS_FIG:
                logdv[recon].append(np.log(rec[recon][0] / rec[recon][1]))
        print(f"{dlabel(dirs[d]):>22s} {dirs[d][1]:6.2f} {b:5d} | {rec['as-acquired'][0]:9.3f} {rec['as-acquired'][1]:9.3f} "
              f"{rec['pvecho'][0]:9.3f} {rec['pvecho'][1]:9.3f}")
        tab_rows.append(dict(dir_x=dirs[d][0], dir_y=dirs[d][1], dir_z=dirs[d][2], g_y=dirs[d][1], b=b,
                             orig_dorsal=rec["as-acquired"][0], orig_ventral=rec["as-acquired"][1],
                             pvecho_dorsal=rec["pvecho"][0], pvecho_ventral=rec["pvecho"][1]))
with open(OUT / "ratio_dorsal_ventral_table.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(tab_rows[0]))
    w.writeheader(); w.writerows(tab_rows)
rms = {r: float(np.sqrt(np.mean(np.square(logdv[r])))) for r in RECONS}
print(f"\nRMS over 6 directions x b in {BS_FIG} of log(dorsal/ventral): as-acquired {rms['as-acquired']:.4f}, "
      f"pvecho {rms['pvecho']:.4f}")
rms_b = {(r, b): float(np.sqrt(np.mean([np.log(t[f'{k}_dorsal'] / t[f'{k}_ventral']) ** 2
                                        for t in tab_rows if t["b"] == b])))
         for r, k in (("as-acquired", "orig"), ("pvecho", "pvecho")) for b in BS_TAB}
print("  RMS by b (all 6 directions): " + "; ".join(f"b{b}: {rms_b[('as-acquired', b)]:.4f} -> {rms_b[('pvecho', b)]:.4f}"
                                                  for b in BS_TAB))

# ---- 2. PE profiles --------------------------------------------------------------------------------------------
b0_idx = np.where(b_acq == 0)[0]
panels = [("b = 1000", 21, 7), ("b = 1000", 43, 24), ("b = 2500", 25, 20), ("b = 2500", 29, 2)]   # 1-based rows
prof = lambda s, i: s[45:76, :, i].mean(0)  # noqa: E731
y = np.arange(128)
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True, sharex=True)
for ax, (bl, v15, v40) in zip(axes.ravel(), panels):
    assert D_acq[v15 - 1] == 15 and D_acq[v40 - 1] == 40 and b_acq[v15 - 1] == b_acq[v40 - 1]
    gy = g_acq[v15 - 1][1]
    for recon, ls, lw in (("as-acquired", "--", 1.2), ("pvecho", "-", 1.6)):
        ax.semilogy(y, prof(raw[recon], v15 - 1), ls, color="tab:red", lw=lw, label=f"vol {v15} (D15) {recon}")
        ax.semilogy(y, prof(raw[recon], v40 - 1), ls, color="tab:blue", lw=lw, label=f"vol {v40} (D40) {recon}")
    b0p = raw["pvecho"][45:76][:, :, b0_idx].mean((0, 2))
    ref = prof(raw["pvecho"], v40 - 1)
    sc = ref[43:74].sum() / b0p[43:74].sum()
    ax.semilogy(y, b0p * sc, ":", color="0.35", lw=1.4, label="mean b0 (pvecho), scaled to vol %d over y 43-73" % v40)
    ax.set_title(f"{bl}, direction {dlabel(g_acq[v15 - 1])}, g_y = {gy:+.2f}", fontsize=10)
    ax.set_xlim(0, 127)
    ax.set_ylabel("mean over x 45-75 (a.u.)")
    ax.axvspan(43, 73, color="0.93", zorder=0)
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_, hi_ * 8)                       # headroom above the profiles for the legend
    ax.legend(fontsize=7, loc="upper right", ncol=1)
for ax in axes[1]:
    ax.set_xlabel("y (phase encode)")
fig.suptitle("Phase-encode profiles, as-acquired (dashed) vs pvecho (solid); grey band = brain mask y range", fontsize=10)
fig.savefig(OUT / "pe_profiles.png", dpi=150)
plt.close(fig)

# ---- 3. ghost floor --------------------------------------------------------------------------------------------
gh = np.zeros((128, 128), bool)
gh[40:80, :30] = True
gh[40:80, 90:] = True
bg = np.zeros((128, 128), bool)
bg[6:22, :] = True
bg[111:122, :] = True
dw = np.where(b_acq > 0)[0]
ghost = {r: np.array([np.sqrt(np.mean(raw[r][..., i][gh] ** 2)) / np.sqrt(np.mean(raw[r][..., i][bg] ** 2)) for i in dw])
         for r in RECONS}
with open(OUT / "ghost_floor.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["row_1based", "b", "Delta_ms", "g_y", "ghost_over_bg_asacquired", "ghost_over_bg_pvecho"])
    for k, i in enumerate(dw):
        w.writerow([i + 1, int(b_acq[i]), int(D_acq[i]), f"{g_acq[i][1]:.3f}", f"{ghost['as-acquired'][k]:.4f}",
                    f"{ghost['pvecho'][k]:.4f}"])
print("\nGhost floor: ghost-region RMS / background RMS per DW volume (ghost: x40-79, y<30 or y>=90; bg: x6-21 & 111-121)")
print(f"{'Delta':>6s} {'group':>12s} {'n':>3s} | {'as-acq mean (min-max)':>26s} | {'pvecho mean (min-max)':>26s}")
gy_dw = np.abs(g_acq[dw][:, 1])
ghost_summary = []
for D in (15, 40):
    for name, sel in (("|g_y|>0.8", gy_dw > 0.8), ("|g_y|<0.5", gy_dw < 0.5)):
        s = sel & (D_acq[dw] == D)
        a, p = ghost["as-acquired"][s], ghost["pvecho"][s]
        print(f"{D:6d} {name:>12s} {int(s.sum()):3d} | {a.mean():8.2f} ({a.min():5.2f}-{a.max():5.2f})      | "
              f"{p.mean():8.2f} ({p.min():5.2f}-{p.max():5.2f})")
for name, sel in (("all DW", np.ones(len(dw), bool)),):
    print(f"   all {name:>12s} {int(sel.sum()):3d} | {ghost['as-acquired'].mean():8.2f}                    | "
          f"{ghost['pvecho'].mean():8.2f}")
b0g = [np.sqrt(np.mean(raw[r][..., b0_idx].mean(-1)[gh] ** 2)) / np.sqrt(np.mean(raw[r][..., b0_idx].mean(-1)[bg] ** 2))
       for r in RECONS]
print(f"   (mean-b0 image ghost/bg: as-acquired {b0g[0]:.2f}, pvecho {b0g[1]:.2f})")

# ---- 4. fit maps -----------------------------------------------------------------------------------------------


def vol3(path):
    a = np.asarray(nib.load(str(path)).dataobj).astype(np.float64)
    return a[..., 0] if a.ndim == 3 else a


def fitmap(recon, arm, name, scale=1.0):
    return vol3(ROOTS[recon] / "fits" / f"{arm}_bayes" / f"{name}.nii.gz") * scale


def grid_compare(fname, title, cols, labels, getter, lim):
    nr = len(ARMS) * len(RECONS)
    fig, axes = plt.subplots(nr, len(cols), figsize=(3.0 * len(cols) + 1.0, 1.95 * nr + 0.7),
                             constrained_layout=True, squeeze=False)
    for j, c in enumerate(cols):
        data = {(a, r): getter(r, a, c) for a in ARMS for r in RECONS}
        lo, hi = lim(c, data)
        for i, (a, r) in enumerate((a, r) for a in ARMS for r in RECONS):
            ax = axes[i, j]
            im = ax.imshow(crop(np.where(mask, data[(a, r)], np.nan)), origin="lower", cmap="viridis" if lim.__name__ == "lim_means" else "magma",
                           vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(labels[j], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{a}\n{r}", fontsize=9)
        fig.colorbar(im, ax=axes[:, j], shrink=0.8, pad=0.02)
    fig.suptitle(title, fontsize=10)
    fig.savefig(OUT / fname, dpi=150)
    plt.close(fig)


def lim_means(c, data):
    v = np.concatenate([d[mask & np.isfinite(d)] for d in data.values()])
    return tuple(np.percentile(v, [2, 98]))


def lim_unc(c, data):
    v = np.concatenate([d[mask & np.isfinite(d)] for d in data.values()])
    return 0.0, float(np.percentile(v, 98))


grid_compare("maps_compare_means.png", "Bayes posterior means: as-acquired vs pvecho (colour limits shared per column, 2-98 pct)",
             PARAMS, [LABEL[p] for p in PARAMS], lambda r, a, p: fitmap(r, a, f"{p}_mean", SCALE[p]), lim_means)
grid_compare("maps_compare_unc_amb.png", "Uncertainty (IQR/prior range) and ambiguity (FWHM/prior range): as-acquired vs pvecho "
             "(0 to 98th pct, shared per column)",
             ("unc_kio", "amb_kio", "unc_V", "amb_V"), ("unc_kio", "amb_kio", "unc_V", "amb_V"),
             lambda r, a, c: fitmap(r, a, c), lim_unc)

# ---- 5. summary CSV --------------------------------------------------------------------------------------------
sig = {(a, r): json.loads((ROOTS[r] / "fits" / f"{a}_sigma.json").read_text()) for a in ARMS for r in RECONS}
neffs = {(a, r): fitmap(r, a, "n_eff") for a in ARMS for r in RECONS}
q = {}
for r in RECONS:
    for a in ARMS:
        for p in PARAMS:
            q[(r, a, f"{p}_mean")] = fitmap(r, a, f"{p}_mean", SCALE[p])
            for k in ("relsd", "unc", "amb"):
                q[(r, a, f"{k}_{p}")] = fitmap(r, a, f"{k}_{p}")
names = [f"{p}_mean" for p in PARAMS] + [f"{k}_{p}" for k in ("relsd", "unc", "amb") for p in PARAMS]
summary = []
for a in ARMS:
    for r in RECONS:
        cls = np.rint(vol3(ROOTS[r] / "prep/tissue_class.nii.gz")).astype(int)
        for cname, cl in (("1 GM-like", (1,)), ("2 WM-like", (2,)), ("3 intermediate", (3,)), ("all tissue (1-3)", (1, 2, 3))):
            sel = mask & np.isin(cls, cl)
            row = dict(arm=a, recon=r, tissue_class=cname, n=int(sel.sum()), sigma_m=sig[(a, r)]["sigma_m"],
                       branch=sig[(a, r)]["branch"], n_eff=float(np.median(neffs[(a, r)][sel])))
            for nme in names:
                v = q[(r, a, nme)][sel]
                row[nme] = float(np.nanmedian(v[np.isfinite(v)]))
            summary.append(row)
with open(OUT / "compare_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0]))
    w.writeheader(); w.writerows(summary)
print("\nCompare summary (medians; class maps are each recon's own tissue_class)")
for row in summary:
    print(f"{row['arm']:4s} {row['recon']:11s} {row['tissue_class']:17s} n={row['n']:4d} sig_m={row['sigma_m']:.5f} {row['branch']:8s}| "
          + " ".join(f"{k}={row[k]:.3g}" for k in names) + f" | n_eff={row['n_eff']:.1f}")

dv = []
for a in ARMS:
    for r in RECONS:
        row = dict(arm=a, recon=r, sigma_m=sig[(a, r)]["sigma_m"], branch=sig[(a, r)]["branch"])
        for p in PARAMS:
            v = q[(r, a, f"{p}_mean")]
            row[f"{p}_dorsal"] = float(np.median(v[dorsal]))
            row[f"{p}_ventral"] = float(np.median(v[ventral]))
            row[f"{p}_dorsal_minus_ventral"] = row[f"{p}_dorsal"] - row[f"{p}_ventral"]
        dv.append(row)
with open(OUT / "compare_dorsal_ventral.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(dv[0]))
    w.writeheader(); w.writerows(dv)
print("\nDorsal (y>64) minus ventral (y<58) median of posterior means (whole brain mask)")
for row in dv:
    print(f"{row['arm']:4s} {row['recon']:11s} " + "  ".join(
        f"{p}: {row[f'{p}_dorsal']:.3g}-{row[f'{p}_ventral']:.3g} = {row[f'{p}_dorsal_minus_ventral']:+.3g}" for p in PARAMS))
print("\nwrote", OUT)
