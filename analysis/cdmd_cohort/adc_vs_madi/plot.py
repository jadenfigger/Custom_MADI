"""Figures from compute.py's cache (sub-002 ses-01). Writes to adc_vs_madi/figures/:

adc_pdfs_sub-002.png          ADC posteriors of the four single-Δ protocols: region-averaged cortex and putamen signals
                              and Fig. 2's single cortical voxel (the MADI equivalents are figures_v3/
                              fig2_posteriors_rhoV2x.png and fig2_posteriors_voxel_rhoV2x.png)
adc_slice_sub-002.png         one axial slice: MAP ADC, uncertainty, ambiguity; rows = single-Δ protocols
madi_slice_<p>_sub-002.png    the same for MADI k_io, rho, V; rows = all seven protocols
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/adc_vs_madi/plot.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "abstract"))
import make_abstract_v3_figures as A  # noqa: E402  (colours, labels, cortex colour map, common)

CACHE, OUT = HERE / "cache", HERE / "figures"
SINGLE = ["A1_D19", "A6_D19_all", "A2_D49", "A7_D49_all"]
UNC_CMAP, AMB_CMAP = "magma", "viridis"


def load(arm):
    return dict(np.load(CACHE / f"slice_{arm}.npz"))


def image(d, v):
    """Values on the slice's display voxels -> 2D array (x = R, y = A), NaN elsewhere."""
    shape = tuple(d["shape"])
    x, y, _ = np.unravel_index(d["ras_idx"], shape)
    img = np.full(shape[:2], np.nan)
    img[x, y] = v
    return img


def bbox(d, pad=3):
    x, y, _ = np.unravel_index(d["ras_idx"], tuple(d["shape"]))
    return slice(max(x.min() - pad, 0), x.max() + pad + 1), slice(max(y.min() - pad, 0), y.max() + pad + 1)


def slice_grid(rows, cols, title, name):
    """rows: [(label, d)]; cols: [(header, key, norm, cmap, scale, unit)]. One colour bar per column."""
    nr, nc = len(rows), len(cols)
    bx, by = bbox(rows[0][1])
    aspect = (by.stop - by.start) / (bx.stop - bx.start)
    cw = 2.25
    fig = plt.figure(figsize=(0.95 + nc * cw, 0.75 + nr * cw * aspect + 0.75), facecolor="black")
    W, H = fig.get_size_inches()
    gs = fig.add_gridspec(nr, nc, left=0.95 / W, right=1 - 0.05 / W, top=1 - 0.75 / H, bottom=0.75 / H,
                          wspace=0.03, hspace=0.03)
    for c, (header, key, norm, cmap, k, unit) in enumerate(cols):
        for r, (label, d) in enumerate(rows):
            ax = fig.add_subplot(gs[r, c])
            ax.set_facecolor("black")
            if key in d:
                im = ax.imshow((image(d, d[key]) * k)[bx, by].T, origin="lower", cmap=cmap, norm=norm,
                               interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c == 0:
                ax.text(-0.04, 0.5, label, transform=ax.transAxes, rotation=90, ha="right", va="center",
                        color="white", fontsize=9.5, fontweight="bold")
            if r == 0:
                ax.set_title(header, color="white", fontsize=10, pad=4)
        pos = ax.get_position()
        cax = fig.add_axes([pos.x0 + 0.1 * pos.width, 0.42 / H, 0.8 * pos.width, 0.09 / H])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.outline.set_visible(False)
        if isinstance(norm, LogNorm):
            cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            cb.ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        cb.ax.tick_params(colors="white", labelsize=7.5, length=2)
        cb.set_label(unit, color="white", fontsize=8, labelpad=1)
    fig.text(0.95 / W, 1 - 0.3 / H, title, color="white", fontsize=11, fontweight="bold", va="center")
    fig.text(1 - 0.1 / W, 1 - 0.3 / H, "sub-002, axial slice, R on right", color="#aaaaaa", fontsize=8,
             va="center", ha="right")
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=200, facecolor="black")
    plt.close(fig)
    print("wrote", OUT / name)


def pct(v):
    return f"{100 * np.nanmedian(v):.2g}%"


def main():
    data = {a: load(a) for a in A.ARMS7}
    for a, d in data.items():   # numbers for the text
        line = [f"{A.TICK[a]:12s}"]
        if "adc_map" in d:
            line.append(f"ADC MAP {np.median(d['adc_map']):.3f} unc {pct(d['adc_unc'])} amb {pct(d['adc_amb'])} |")
        for p in ("kio", "rho", "V"):
            line.append(f"{p} unc {pct(d[f'madi_unc_{p}'])} amb {pct(d[f'madi_amb_{p}'])}")
        print("  slice medians", " ".join(line))

    # ADC slice
    adc_unc_hi = max(np.nanpercentile(data[a]["adc_unc"], 99) for a in SINGLE) * 100
    adc_amb_hi = max(np.nanpercentile(data[a]["adc_amb"], 99) for a in SINGLE) * 100
    slice_grid([(A.TICK[a], data[a]) for a in SINGLE],
               [("MAP ADC", "adc_map", Normalize(0, 1.2), A.S.CORTEX_CMAP, 1, "µm²/ms"),
                ("uncertainty (IQR)", "adc_unc", Normalize(0, adc_unc_hi), UNC_CMAP, 100, "% of prior range (0–3)"),
                ("ambiguity (FWHM)", "adc_amb", Normalize(0, adc_amb_hi), AMB_CMAP, 100, "% of prior range (0–3)")],
               "ADC, S/S0 = exp(−b·ADC)", "adc_slice_sub-002.png")

    # MADI slices, one figure per parameter
    madi = {"kio": ("$k_{io}$", Normalize(0, 130), 1, "s$^{-1}$"),
            "rho": (r"$\rho$", LogNorm(0.2, 10), 1e-6, "10$^6$ cells/µL"),
            "V": ("$V$", LogNorm(0.05, 5), 1, "pL")}
    for p, (sym, norm, k, unit) in madi.items():
        slice_grid([(A.TICK[a], data[a]) for a in A.ARMS7],
                   [(f"MAP {sym}", f"madi_map_{p}", norm, A.S.CORTEX_CMAP, k, unit),
                    ("uncertainty (IQR)", f"madi_unc_{p}", Normalize(0, 50), UNC_CMAP, 100, "% of prior range"),
                    ("ambiguity (FWHM)", f"madi_amb_{p}", Normalize(0, 100), AMB_CMAP, 100, "% of prior range")],
                   f"MADI {sym}" + (" (ρ, V: IQR / FWHM in log10)" if p != "kio" else ""),
                   f"madi_slice_{p}_sub-002.png")

    adc_pdfs(np.load(CACHE / "adc_pdfs.npz"))


def adc_pdfs(z):
    edges = z["edges"]
    centre, step = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
    rows = [("cortex", "Cortical GM\n(average signal)"), ("putamen", "Putamen\n(average signal)"),
            ("voxel", "Cortical GM\n(one voxel)")]
    fig = plt.figure(figsize=(7.2, 7.4))
    gs = fig.add_gridspec(len(rows), 1, hspace=0.42, left=0.2, right=0.97, top=0.93, bottom=0.12)
    for r, (key, label) in enumerate(rows):
        sub = gs[r].subgridspec(2, 1, height_ratios=[2.0, 1.2], hspace=0.05)
        ax, axi = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
        lo, hi, top = np.inf, -np.inf, 0
        for i, arm in enumerate(SINGLE):
            w = z[f"{arm}|{key}"]
            dens = w / step
            c = np.cumsum(w)
            q05, q50, q95 = np.interp([0.05, 0.5, 0.95], c, edges[1:])
            lo, hi, top = min(lo, np.interp(0.001, c, edges[1:])), max(hi, np.interp(0.999, c, edges[1:])), \
                max(top, dens.max())
            rms = float(z[f"{arm}|{key}|rms_over_sigma"])
            ax.plot(np.repeat(edges, 2)[1:-1], np.repeat(dens, 2), color=A.COLOR[arm], lw=1.5,
                    label=f"{A.TICK[arm]}: fit RMS = {rms:.1f} σ")
            yy = len(SINGLE) - 1 - i
            axi.hlines(yy, q05, q95, color=A.COLOR[arm], lw=3.0)
            axi.plot(q50, yy, "o", ms=3.8, color="white", mec=A.COLOR[arm], mew=1.3, zorder=3)
            print(f"  ADC pdf {key} {arm}: median {q50:.4f}, 90% [{q05:.4f}, {q95:.4f}] µm²/ms, fit RMS {rms:.1f} σ")
        pad = 0.08 * (hi - lo)
        for a in (ax, axi):
            a.set_xlim(lo - pad, hi + pad)
            a.set_yticks([])
            for s in ("top", "right", "left"):
                a.spines[s].set_visible(False)
        ax.set_ylim(0, top * 1.08)
        ax.tick_params(labelbottom=False, length=0)
        ax.legend(frameon=False, fontsize=7, loc="upper right", handlelength=1.2)
        axi.set_ylim(-0.7, len(SINGLE) - 0.3)
        axi.grid(axis="x", color=A.GRID, lw=0.6)
        axi.set_axisbelow(True)
        axi.set_yticks(range(len(SINGLE)))
        axi.set_yticklabels([A.TICK[a] for a in SINGLE[::-1]], fontsize=7)
        axi.tick_params(axis="y", length=0, pad=2)
        axi.set_xlabel("ADC (µm²/ms)", fontsize=9)
        ax.text(-0.2, 0.2, label, transform=ax.transAxes, ha="center", va="center", rotation=90, fontsize=10,
                fontweight="bold")
    fig.suptitle("ADC posteriors, sub-002 (flat prior 0–3 µm²/ms, off scale; axis zoomed per row)", fontsize=10)
    fig.savefig(OUT / "adc_pdfs_sub-002.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "adc_pdfs_sub-002.png")


if __name__ == "__main__":
    main()
