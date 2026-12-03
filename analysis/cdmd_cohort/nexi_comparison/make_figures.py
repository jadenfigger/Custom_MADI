"""Figures for the NEXI vs MADI comparison (cDMD cohort): regional scatter, cross-model predictions, example maps.

Usage: python make_figures.py [--force]
Writes PNGs (200 dpi) to analysis/cdmd_cohort/nexi_comparison/figures/; refuses to overwrite unless --force.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from common import REGIONS, REGION_COLOR, REGION_PRETTY, load_ras, get_geom, DERIV  # noqa: E402

OUT = HERE / "outputs"
FIG = HERE / "figures"
DPI = 200
B_SHOW = 4250
NAMES = ("fig1_regional.png", "fig2_crossmodel.png", "fig3_maps_sub001.png")

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelsize": 10.5, "legend.frameon": False, "figure.dpi": 100})


def save(fig, name, force, **kw):
    p = FIG / name
    if p.exists() and not force:
        raise SystemExit(f"{p} exists; pass --force to overwrite")
    fig.savefig(p, dpi=DPI, bbox_inches="tight", **kw)
    plt.close(fig)
    print("wrote", p)


# ------------------------------------------------------------------------------------------ figure 1
def scatter_panel(ax, df, xc, yc, xlabel, ylabel, tag):
    for reg in REGIONS:
        s = df[df.region == reg]
        col = REGION_COLOR[reg]
        op = s.tex_at_upper.astype(bool)
        ax.scatter(s.loc[~op, xc], s.loc[~op, yc], s=14, color=col, alpha=0.35, lw=0, zorder=2)
        ax.scatter(s.loc[op, xc], s.loc[op, yc], s=16, facecolors="none", edgecolors=col, alpha=0.6, lw=0.8, zorder=2)
    med = df.groupby("region")[[xc, yc]].median().reindex(list(REGIONS))
    for reg, r in med.iterrows():
        ax.scatter(r[xc], r[yc], s=95, color=REGION_COLOR[reg], edgecolors="black", linewidths=1.1, zorder=4)
    rho, p = spearmanr(med[xc], med[yc])
    ax.text(0.04, 0.96, f"Spearman $\\rho$ = {rho:.2f}\n(9 region medians)", transform=ax.transAxes, va="top", ha="left", fontsize=9.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(tag, loc="left", fontweight="bold")
    return rho


def fig1(reg, ratio, force):
    d = reg[(reg.variant == "smex") & (reg.ses == "ses-01")].copy()
    d["rie_nexi"] = d["rie"]
    r = ratio[(ratio.ses == "ses-01") & (ratio.b == B_SHOW)][["sub", "region", "regmean"]].copy()
    r["x_ratio"] = 1.0 - r["regmean"]
    d = d.merge(r, on=["sub", "region"], how="left")
    assert d.region.nunique() == 9 and d["sub"].nunique() == 14, (d.region.nunique(), d["sub"].nunique())
    kl = r"MADI $k_{io}$ (s$^{-1}$)"
    xl = rf"$1 - S(\Delta49)/S(\Delta19)$ at $b$ = {B_SHOW} s/mm$^2$"
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    rs = [scatter_panel(axs[0], d, "rie_nexi", "kio_madi_median", r"NEXI $r_{ie} = (1-f)/t_{ex}$ (s$^{-1}$)", kl, "a"),
          scatter_panel(axs[1], d, "x_ratio", "kio_madi_median", xl, kl, "b"),
          scatter_panel(axs[2], d, "x_ratio", "rie_nexi", xl, r"NEXI $r_{ie}$ (s$^{-1}$)", "c")]
    handles = [Line2D([], [], marker="o", ls="", color=REGION_COLOR[k], markeredgecolor="black", markersize=7, label=REGION_PRETTY[k]) for k in REGIONS]
    handles += [Line2D([], [], marker="o", ls="", color="0.5", alpha=0.5, markersize=4, label="session"),
                Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor="0.4", markersize=5, label=r"session, $t_{ex}$ at 150 ms bound"),
                Line2D([], [], marker="o", ls="", color="0.7", markeredgecolor="black", markersize=8, label="median of 14 sessions")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)
    fig.tight_layout()
    save(fig, "fig1_regional.png", force)
    return d, rs


# ------------------------------------------------------------------------------------------ figure 2
def nearest_node(lib, rho, V):
    nodes = lib[["rho", "V"]].drop_duplicates()
    dist = np.abs(np.log(nodes.rho / rho)) + np.abs(np.log(nodes.V / V))
    n = nodes.loc[dist.idxmin()]
    return lib[(lib.rho == n.rho) & (lib.V == n.V)].sort_values("kio"), n.rho, n.V


def fig2(lib, n2m, ratio, force):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axs[0]
    r = ratio[(ratio.ses == "ses-01") & (ratio.b == B_SHOW)]
    for key in ("cortical_GM", "cerebral_WM"):
        col = REGION_COLOR[key]
        v = r[r.region == key].regmean
        q1, q3 = np.percentile(v, [25, 75])
        ax.axhspan(q1, q3, color=col, alpha=0.3, lw=0, label=f"observed {REGION_PRETTY[key]} (IQR, 14 sessions)")
        print(f"observed ratio {key}: IQR {q1:.3f}-{q3:.3f}")
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.text(128, 1.03, r"no $\Delta$-dependence (NEXI without exchange)", ha="right", va="bottom", fontsize=8.5)
    info = {}
    for lab, rho, V, key in [("GM-like cells", 1.16, 0.757, "cortical_GM"), ("WM-like cells", 1.20, 0.518, "cerebral_WM")]:
        s, rr, vv = nearest_node(lib, rho, V)
        info[lab] = (rr, vv)
        ax.plot(s.kio, s.ratio4250, "-o", ms=3, lw=1.8, color=REGION_COLOR[key], label=f"{lab} ($\\rho$={rr:.2f}, $V$={vv:.2f} pL)")
    ax.set_xlim(0, 130)
    ax.set_xlabel(r"MADI $k_{io}$ (s$^{-1}$)")
    ax.set_ylabel(rf"$S(\Delta49)/S(\Delta19)$ at $b$ = {B_SHOW} s/mm$^2$")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title("a", loc="left", fontweight="bold")

    ax = axs[1]
    INF_X = 300
    cmap = plt.get_cmap("viridis")
    fs = sorted(n2m.f.unique())
    for i, f in enumerate(fs):
        s = n2m[n2m.f == f]
        fin = s[s.tex < 1e5].sort_values("tex")
        col = cmap(i / max(len(fs) - 1, 1) * 0.9)
        ax.plot(fin.tex, fin.kio_madi, "-o", ms=3.5, lw=1.6, color=col, label=f"f = {f:g}")
        inf = s[s.tex >= 1e5]
        if len(inf):
            ax.plot([INF_X], inf.kio_madi.iloc[0], "s", ms=7, color=col)
            ax.plot([fin.tex.iloc[-1], INF_X], [fin.kio_madi.iloc[-1], inf.kio_madi.iloc[0]], ":", color=col, lw=1)
    ax.set_xscale("log")
    ticks = [5, 10, 20, 50, 100, 200, INF_X]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["5", "10", "20", "50", "100", "200", "∞"])
    ax.minorticks_off()
    ax.set_xlabel(r"NEXI $t_{ex}$ (ms)")
    ax.set_ylabel(r"MADI $k_{io}$ returned (s$^{-1}$)")
    ax.set_title("b  MADI $k_{io}$ of noise-free NEXI signals (Di 3.5, De 0.85 µm²/ms)", loc="left", fontsize=10, fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    save(fig, "fig2_crossmodel.png", force)
    return info


# ------------------------------------------------------------------------------------------ figure 3
def fig3(force):
    sub, ses = "sub-001", "ses-01"
    mask = get_geom(sub, ses, "real").tissue_show
    nd = HERE / "outputs/fits" / f"{sub}_{ses}_real_smex"
    maps = [("MADI $k_{io}$", DERIV / "madi-fits" / sub / ses / "A8_all_bayes_sigopt/kio_mean.nii.gz", (0, 120), r"s$^{-1}$", "magma"),
            ("NEXI $r_{ie}$ (posterior)", nd / "post_rie.nii.gz", (0, 60), r"s$^{-1}$", "magma"),
            ("NEXI $t_{ex}$ (NLS)", nd / "tex.nii.gz", (0, 150), "ms", "viridis"),
            ("NEXI $f$ (NLS)", nd / "f.nii.gz", (0, 1), "unitless", "cividis")]
    nz = mask.shape[2]
    cnt = mask.sum(axis=(0, 1))
    lo, hi = int(np.ceil(0.4 * (nz - 1))), int(np.floor(0.7 * (nz - 1)))
    z = lo + int(np.argmax(cnt[lo:hi + 1]))
    print(f"slice z={z} of {nz} ({cnt[z]} tissue voxels)")
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.6), facecolor="black")
    for ax, (title, path, (vmin, vmax), unit, cm) in zip(axs, maps):
        d, _, _ = load_ras(path)
        assert d.shape == mask.shape, (path, d.shape, mask.shape)
        sl = np.where(mask[:, :, z], d[:, :, z], np.nan)
        cmap = plt.get_cmap(cm).copy()
        cmap.set_bad("black")
        im = ax.imshow(np.ma.masked_invalid(np.rot90(sl)), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_facecolor("black")
        ax.axis("off")
        ax.set_title(title, color="white", fontsize=11)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label(unit, color="white")
        cb.ax.yaxis.set_tick_params(color="white", labelcolor="white")
        cb.outline.set_edgecolor("0.5")
        v = sl[np.isfinite(sl)]
        print(f"  {title}: median {np.median(v):.3g}, frac > vmax {np.mean(v > vmax):.2f}")
    fig.suptitle(f"{sub} {ses}, axial slice {z}", color="white", fontsize=11, y=0.98)
    fig.tight_layout()
    save(fig, "fig3_maps_sub001.png", force, facecolor="black")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite existing PNGs")
    a = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    ex = [n for n in NAMES if (FIG / n).exists()]
    if ex and not a.force:
        raise SystemExit(f"{ex} exist; pass --force to overwrite")
    reg = pd.read_csv(OUT / "regional_fits.csv")
    ratio = pd.read_csv(OUT / "delta_ratio.csv")
    lib = pd.read_csv(OUT / "crossmodel_madi_to_nexi.csv")
    n2m = pd.read_csv(OUT / "crossmodel_nexi_to_madi.csv")
    d, rs = fig1(reg, ratio, a.force)
    print("Spearman (a,b,c):", [round(x, 3) for x in rs])
    print("n at upper bound:", int(d.tex_at_upper.sum()), "of", len(d))
    print("nearest nodes:", fig2(lib, n2m, ratio, a.force))
    fig3(a.force)


if __name__ == "__main__":
    main()
