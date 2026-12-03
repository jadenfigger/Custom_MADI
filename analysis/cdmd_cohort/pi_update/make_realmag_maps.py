"""sub-001 maps, part-real vs magnitude: t_ex = (1 - v_i) / k_io, k_io, rho and V for every protocol arm (ses-01, Bayes).

One axial slice through the thalamus (the slice with most thalamus voxels in the part-real segmentation). Each row is
shown inside its own part's display mask (inclusion mask, labelled tissue, no CSF); the magnitude / part-real ratio is
shown where both masks overlap. Grey-scale limits for k_io, rho, V follow the existing map figures
(cdmd_delta_comparison fig_maps limits); t_ex uses a log scale.

Writes pi_update/maps_sub-001_realmag_{tex,kio,rho,V}.png (rows: part-real, magnitude, ratio; columns: arms) and
pi_update/maps_sub-001_realmag_all9.png (All 9 shells only; rows: parameters; columns: part-real, magnitude, ratio).
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/make_realmag_maps.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402
from make_model_boxstrips import ARMS, ARM_TICK  # noqa: E402

SUB, SES = "sub-001", "ses-01"
PARTS = ["real", "mag"]
PART_LAB = {"real": "part-real", "mag": "magnitude", "ratio": "mag / real"}
LIM = json.loads(C.LIMITS_JSON.read_text())["limits"]
# key: (label, unit, norm)
PARAMS = {
    "tex": ("$t_{ex}$", "ms", LogNorm(1.0, 50.0)),
    "kio": ("$k_{io}$", "s$^{-1}$", Normalize(*LIM["kio"])),
    "rho": ("$\\rho$", "10$^6$/µL", Normalize(*LIM["rho"])),
    "V": ("$V$", "pL", Normalize(*LIM["V"])),
}
RATIO_NORM = LogNorm(0.5, 2.0)
RATIO_CMAP = "RdBu_r"


def load(part, arm, key):
    f = C.fit_folder(SUB, SES, part, arm, "bayes")
    rd = lambda s: C.load_ras(f / f"{s}.nii.gz")[0].astype(np.float64)  # noqa: E731
    if key == "tex":
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1000.0 * (1.0 - rd("vi_map")) / rd("kio_mean")
    if key == "rho":
        return rd("rho_mean") / C.RHO_SCALE
    return rd({"kio": "kio_mean", "V": "V_mean"}[key])


def setup():
    geoms = {p: C.get_geom(SUB, SES, p) for p in PARTS}
    seg = geoms["real"].seg
    z = int(np.argmax([np.isin(seg[:, :, k], C.REGIONS["thalamus"]).sum() for k in range(seg.shape[2])]))
    show = {p: geoms[p].tissue_show[:, :, z] for p in PARTS}
    show["ratio"] = show["real"] & show["mag"]
    ys, xs = np.nonzero((show["real"] | show["mag"]).T)
    crop = (max(ys.min() - 2, 0), ys.max() + 3, max(xs.min() - 2, 0), xs.max() + 3)  # tissue can touch the FOV edge
    return z, show, crop


def draw(ax, sl, mask, crop, norm, cmap):
    y0, y1, x0, x1 = crop
    im = np.where(mask & np.isfinite(sl) & (sl > 0 if isinstance(norm, LogNorm) else True), sl, np.nan).T[y0:y1, x0:x1]
    ax.set_facecolor("black")
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("black")
    ax.imshow(np.ma.masked_invalid(im), cmap=cm, norm=norm, origin="lower", interpolation="nearest")
    ax.set_axis_off()


def colorbar(fig, slot, norm, cmap, label):
    holder = fig.add_subplot(slot)
    holder.set_axis_off()
    cax = holder.inset_axes([0, 0.12, 1, 0.76])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors="white", labelsize=7, length=2, which="both")
    if isinstance(norm, LogNorm):
        ticks = [0.5, 1, 2] if norm is RATIO_NORM else [1, 2, 5, 10, 20, 50]
        cb.ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        cb.set_ticks(ticks)
        cb.ax.set_yticklabels([f"{t:g}" for t in ticks])
    else:
        cb.set_ticks([norm.vmin, norm.vmax])
        cb.ax.set_yticklabels([f"{norm.vmin:g}", f"{norm.vmax:g}"])
    cb.set_label(label, color="white", fontsize=7, labelpad=1)


def figure(nr, nc, crop):
    y0, y1, x0, x1 = crop
    cell = 1.25
    fig = plt.figure(figsize=(nc * cell * (x1 - x0) / (y1 - y0) + 1.3, nr * cell + 0.45), facecolor="black")
    gs = fig.add_gridspec(nr, nc + 1, width_ratios=[1] * nc + [0.06], wspace=0.03, hspace=0.05,
                          left=0.09, right=0.92, top=0.90, bottom=0.01)
    return fig, gs


def fig_param(key, z, show, crop):
    lab, unit, norm = PARAMS[key]
    vals = {p: {arm: load(p, arm, key)[:, :, z] for arm in ARMS} for p in PARTS}
    fig, gs = figure(3, len(ARMS), crop)
    for r, row in enumerate(PARTS + ["ratio"]):
        for c, arm in enumerate(ARMS):
            ax = fig.add_subplot(gs[r, c])
            if row == "ratio":
                with np.errstate(divide="ignore", invalid="ignore"):
                    sl = vals["mag"][arm] / vals["real"][arm]
                draw(ax, sl, show["ratio"], crop, RATIO_NORM, RATIO_CMAP)
            else:
                draw(ax, vals[row][arm], show[row], crop, norm, "gray")
            if r == 0:
                ax.set_title(ARM_TICK[arm], color="white", fontsize=9, pad=3)
            if c == 0:
                ax.text(-0.06, 0.5, PART_LAB[row], color="white", fontsize=9, transform=ax.transAxes,
                        ha="right", va="center", rotation=90)
        if row == "ratio":
            colorbar(fig, gs[r, len(ARMS)], RATIO_NORM, RATIO_CMAP, "ratio")
        else:
            colorbar(fig, gs[r, len(ARMS)], norm, "gray", unit)
    fig.suptitle(f"{lab}  {SUB}, part-real vs magnitude (axial slice z = {z})", color="white", fontsize=10.5, y=0.985)
    out = HERE / f"maps_{SUB}_realmag_{key}.png"
    fig.savefig(out, dpi=220, facecolor="black")
    plt.close(fig)
    print("wrote", out)


def fig_all9(z, show, crop):
    fig, gs = figure(len(PARAMS), 3, crop)
    for r, (key, (lab, unit, norm)) in enumerate(PARAMS.items()):
        v = {p: load(p, "A8_all", key)[:, :, z] for p in PARTS}
        with np.errstate(divide="ignore", invalid="ignore"):
            v["ratio"] = v["mag"] / v["real"]
        for c, col in enumerate(PARTS + ["ratio"]):
            ax = fig.add_subplot(gs[r, c])
            if col == "ratio":
                draw(ax, v[col], show[col], crop, RATIO_NORM, RATIO_CMAP)
            else:
                draw(ax, v[col], show[col], crop, norm, "gray")
            if r == 0:
                ax.set_title(PART_LAB[col], color="white", fontsize=9, pad=3)
            if c == 0:
                ax.text(-0.06, 0.5, lab, color="white", fontsize=11, transform=ax.transAxes, ha="right", va="center")
        # one value colour bar per row (the ratio colour bar is shared and described in the title)
        colorbar(fig, gs[r, 3], norm, "gray", unit)
    fig.suptitle(f"{SUB}, All 9 shells: part-real vs magnitude\nratio colour scale 0.5-2 (log), blue = lower in "
                 "magnitude", color="white", fontsize=9, y=0.995)
    out = HERE / f"maps_{SUB}_realmag_all9.png"
    fig.savefig(out, dpi=220, facecolor="black")
    plt.close(fig)
    print("wrote", out)


def main():
    z, show, crop = setup()
    for key in PARAMS:
        fig_param(key, z, show, crop)
    fig_all9(z, show, crop)


if __name__ == "__main__":
    main()
