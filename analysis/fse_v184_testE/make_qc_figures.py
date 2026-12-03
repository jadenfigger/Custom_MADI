"""QC figures and summary table for the FSE-DWI (v184 testE) MADI fits (arms D15, D40, all).

Writes data/outputs/FSE-DWI_11-03-2026_v184_testE/fits/figures_qc/{maps_means,maps_uncertainty,maps_ambiguity,
maps_relsd,maps_map_vs_bayes}.png (brain crop x 30-90, y 38-80, data[:, :, 0].T, origin='lower', masked) and
fits/summary_table.csv (+ printed).  Run from the repo root:  PYTHONUTF8=1 python analysis/fse_v184_testE/make_qc_figures.py [--out-root <dir>]
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import run_fits as RF  # noqa: E402
from run_fits import ARMS  # noqa: E402
O = P = mask = cls = None   # set in main() from --out-root

X0, X1, Y0, Y1 = 30, 90, 38, 80
PARAMS = ("kio", "rho", "V")
LABEL = {"kio": "k_io (1/s)", "rho": "rho (1e6 cells/uL)", "V": "V (pL)"}
SCALE = {"kio": 1.0, "rho": 1e-6, "V": 1.0}
CLASSES = {"1-3": (1, 2, 3), "GM-like (1)": (1,), "WM-like (2)": (2,), "intermediate (3)": (3,)}


def vol(path):
    return np.asarray(nib.load(str(path)).dataobj).astype(np.float64)[..., 0] if \
        nib.load(str(path)).ndim == 3 else np.asarray(nib.load(str(path)).dataobj).astype(np.float64)



def get(arm, name, method="bayes", scale=1.0):
    return vol(O / f"{arm}_{method}" / f"{name}.nii.gz") * scale


def crop(a):
    return a[X0:X1, Y0:Y1].T


def grid_figure(fname, title, getter, cols, labels, cmap, limits, sharedrows=True):
    arms = list(ARMS)
    fig, axes = plt.subplots(len(arms), len(cols), figsize=(3.4 * len(cols) + 0.8, 2.6 * len(arms) + 0.6),
                             squeeze=False, constrained_layout=True)
    for j, c in enumerate(cols):
        data = {a: getter(a, c) for a in arms}
        lo, hi = limits(c, data)
        for i, a in enumerate(arms):
            ax = axes[i, j]
            d = np.where(mask, data[a], np.nan)
            im = ax.imshow(crop(d), origin="lower", cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(labels[j], fontsize=10)
            if j == 0:
                ax.set_ylabel(a, fontsize=11)
        fig.colorbar(im, ax=axes[:, j], shrink=0.8, pad=0.02)
    fig.suptitle(title, fontsize=11)
    (O / "figures_qc").mkdir(exist_ok=True)
    fig.savefig(O / "figures_qc" / fname, dpi=150)
    plt.close(fig)


def pct_limits(lo_p=2, hi_p=98, floor=None):
    def f(c, data):
        v = np.concatenate([d[mask & np.isfinite(d)] for d in data.values()])
        lo, hi = np.percentile(v, [lo_p, hi_p])
        return (floor if floor is not None else lo), hi
    return f


def main():
    global O, P, mask, cls
    import argparse
    ap = argparse.ArgumentParser()
    RF.add_root_arg(ap)
    RF.set_root(ap.parse_args().out_root)
    O, P = RF.O, RF.P
    mask = vol(P / "brain_mask.nii.gz") > 0
    cls = np.rint(vol(P / "tissue_class.nii.gz")).astype(int)
    lab = [LABEL[p] for p in PARAMS]
    grid_figure("maps_means.png", "Bayes posterior means (shared colour limits per column, 2-98 percentile)",
                lambda a, p: get(a, f"{p}_mean", scale=SCALE[p]), PARAMS, lab, "viridis", pct_limits())
    for kind, nm in (("unc", "uncertainty (IQR / prior range)"), ("amb", "ambiguity (FWHM / prior range)"),
                     ("relsd", "relative posterior SD (SD / mean)")):
        fn = {"unc": "maps_uncertainty.png", "amb": "maps_ambiguity.png", "relsd": "maps_relsd.png"}[kind]
        grid_figure(fn, f"{nm}, shared colour limits per column", lambda a, p, k=kind: get(a, f"{k}_{p}"),
                    PARAMS, [f"{kind}_{p}" for p in PARAMS], "magma", pct_limits(2, 98, floor=0.0))

    # MAP vs Bayes kio
    arms = list(ARMS)
    fig, axes = plt.subplots(len(arms), 2, figsize=(7.6, 2.6 * len(arms) + 0.6), squeeze=False,
                             constrained_layout=True)
    for i, a in enumerate(arms):
        for j, (nm, meth, name) in enumerate((("MAP kio", "map", "kio_map"), ("Bayes kio mean", "bayes", "kio_mean"))):
            d = np.where(mask, get(a, name, meth), np.nan)
            im = axes[i, j].imshow(crop(d), origin="lower", cmap="viridis", vmin=0, vmax=130, interpolation="nearest")
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(nm, fontsize=10)
            if j == 0:
                axes[i, j].set_ylabel(a, fontsize=11)
    fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02, label="k_io (1/s)")
    fig.suptitle("MAP vs Bayes k_io (0-130 1/s)", fontsize=11)
    fig.savefig(O / "figures_qc" / "maps_map_vs_bayes.png", dpi=150)
    plt.close(fig)

    # ---- summary table ----
    rows = []
    summ = json.loads((O / "uncertainty_ambiguity_summary.json").read_text(encoding="utf-8"))
    quantities = {}
    for a in arms:
        for p in PARAMS:
            quantities[(a, f"{p}_mean")] = get(a, f"{p}_mean", scale=SCALE[p])
            for k in ("relsd", "unc", "amb", "fwhm_trunc"):
                quantities[(a, f"{k}_{p}")] = get(a, f"{k}_{p}")
        quantities[(a, "n_eff")] = get(a, "n_eff")
    names = [f"{p}_mean" for p in PARAMS] + [f"{k}_{p}" for k in ("relsd", "unc", "amb") for p in PARAMS]
    for a in arms:
        for cname, cl in CLASSES.items():
            sel = mask & np.isin(cls, cl)
            row = {"arm": a, "class": cname, "n": int(sel.sum())}
            for nme in names:
                v = quantities[(a, nme)][sel]
                row[nme] = float(np.nanmedian(v[np.isfinite(v)]))
            row["n_eff"] = float(np.median(quantities[(a, "n_eff")][sel]))
            for p in PARAMS:
                row[f"fwhm_trunc_frac_{p}"] = float(np.mean(quantities[(a, f"fwhm_trunc_{p}")][sel]))
            rows.append(row)
    for a in arms:      # whole mask (incl. class 4 / 0 inside mask), for n_eff and truncation
        sel = mask
        row = {"arm": a, "class": "whole mask", "n": int(sel.sum())}
        for nme in names:
            v = quantities[(a, nme)][sel]
            row[nme] = float(np.nanmedian(v[np.isfinite(v)]))
        row["n_eff"] = float(np.median(quantities[(a, "n_eff")][sel]))
        for p in PARAMS:
            row[f"fwhm_trunc_frac_{p}"] = float(np.mean(quantities[(a, f"fwhm_trunc_{p}")][sel]))
        rows.append(row)
    with open(O / "summary_table.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['arm']:4s} {r['class']:17s} n={r['n']:4d} | " + " ".join(f"{k}={r[k]:.3g}" for k in names)
              + f" | n_eff={r['n_eff']:.2f} | trunc " + "/".join(f"{r[f'fwhm_trunc_frac_{p}']:.3f}" for p in PARAMS))


if __name__ == "__main__":
    main()
