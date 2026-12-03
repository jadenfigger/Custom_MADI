"""What the fitted contracted-Voronoi geometry looks like in a few regions (All 9 shells, part-real cohort medians).

Geometry follows madi/ensemble.py (MADI I SI Eqs. S2, S4-S5, S7a): Poisson seeds at density rho; each cell is its
Voronoi cell with every facet shifted inward by the cell's annulus alpha_i = min(alpha*, 0.9 d_nn / 2), where
alpha* comes from madi.ensemble.alpha_star_from_vi(v_i, rho). A point is intracellular when its signed distance to
every facet of its nearest seed's cell is >= alpha_i. One random realization per column (same seed for all columns).

Each column uses the cohort median (14 part-real subjects, All 9 shells) of rho and v_i; the geometry is set by
(rho, v_i), so the mean cell volume shown is v_i / rho. A MADI II cortex column (Springer 2023, Table 2:
rho = 0.11e6 /uL, V = 6.0 pL, v_i = rho V = 0.66) is added for scale.

Top row: a 2D cross-section (z = 0) through a 3D realization, cells coloured, extracellular space white. Bottom row:
a 15 um zoom on its centre, where the extracellular gaps (width set by alpha*) are visible. All columns use the same
seed realization, so differences between the three study columns come from v_i (gap width) and rho only.

Writes pi_update/figure_geometry_regions.png.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/make_geometry_figure.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402
from madi.ensemble import alpha_star_from_vi  # noqa: E402

FOV = 60.0        # 2D cross-section side [um]
BOX = 110.0       # seed box side [um]; > FOV + several MADI II cell spacings
N_PIX = 520
K_NEAR = 48       # candidate facets per point / cell (checked against the exact d1 + 2 alpha1 bound)
ZOOM = 15.0       # zoomed cross-section side [um], centred in the main field of view
INK, MUTED = "#222222", "#6b6b6b"
REGION_COLS = ["cortical_GM", "putamen", "cerebral_WM"]


def columns():
    T = pd.read_csv(HERE / "tex_region_medians.csv")
    L = pd.read_csv(C.OUTPUTS / "region_medians.csv")
    L = L[(L.part == "real") & (L.ses == "ses-01") & (L.method == "bayes") & (L.arm == "A8_all")]
    M = (T[T.arm == "A8_all"].merge(L[["sub", "region", "med_rho"]], on=["sub", "region"])
         .groupby("region")[["med_rho", "med_vi", "med_kio", "med_tex"]].median())
    cols = []
    for r in REGION_COLS:
        m = M.loc[r]
        cols.append(dict(title=C.REGION_PRETTY[r] + " (this study)", rho=m.med_rho * 1e6, vi=m.med_vi,
                         kio=m.med_kio, tex=m.med_tex))
    cols.append(dict(title="Cortex, MADI II (Springer 2023)", rho=0.11e6, vi=0.11 * 6.0, kio=6.6, tex=None))
    return cols


def realization(rho_per_uL, vi, rng):
    rho_um3 = rho_per_uL / 1e9
    n = rng.poisson(rho_um3 * BOX ** 3)
    seeds = rng.uniform(-BOX / 2, BOX / 2, size=(n, 3))
    tree = cKDTree(seeds)
    nn = tree.query(seeds, k=2)[0][:, 1]
    a_star = alpha_star_from_vi(vi, rho_per_uL)
    annulus = np.minimum(a_star, 0.9 * nn / 2.0)
    return seeds, tree, annulus, a_star


def classify(points, seeds, tree, annulus):
    """SI Eq. S2 full-facet rule, vectorised over the K_NEAR nearest seeds (exactness checked)."""
    k = min(K_NEAR, len(seeds))
    d, ids = tree.query(points, k=k)
    s1, d1 = ids[:, 0], d[:, 0]
    a1 = annulus[s1]
    if np.any(d[:, -1] < d1 + 2.0 * a1):
        raise RuntimeError("K_NEAR too small for the exact facet bound; increase it")
    sep = np.linalg.norm(seeds[ids[:, 1:]] - seeds[s1][:, None, :], axis=2)
    margin = (d[:, 1:] ** 2 - d1[:, None] ** 2) / (2.0 * sep)
    inside = np.all(margin >= a1[:, None], axis=1)
    return s1, inside


def palette(n, rng):
    base = plt.get_cmap("tab20")(np.linspace(0, 1, 20))[:, :3]
    soft = 0.55 * base + 0.45  # pastel so the white gaps stay visible
    return soft[rng.integers(0, 20, size=n)]


def main():
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK})
    cols = columns()
    nc = len(cols)
    fig = plt.figure(figsize=(3.1 * nc, 7.4))
    gs = fig.add_gridspec(2, nc, hspace=0.10, wspace=0.08, left=0.02, right=0.98, top=0.86, bottom=0.12)
    xs = np.linspace(-FOV / 2, FOV / 2, N_PIX)
    gx, gy = np.meshgrid(xs, xs)
    plane = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    for c, col in enumerate(cols):
        rng = np.random.default_rng(20261022)
        seeds, tree, annulus, a_star = realization(col["rho"], col["vi"], rng)
        colors = palette(len(seeds), np.random.default_rng(7))
        V_pL = col["vi"] / col["rho"] * 1e9 / 1e3

        # ---- 2D cross-section (top) and a zoom on its centre (bottom)
        s1, inside = classify(plane, seeds, tree, annulus)
        img = np.ones((N_PIX * N_PIX, 3))
        img[inside] = colors[s1[inside]]
        img = img.reshape(N_PIX, N_PIX, 3)
        zs = np.linspace(-ZOOM / 2, ZOOM / 2, N_PIX)
        zx, zy = np.meshgrid(zs, zs)
        zs1, zin = classify(np.column_stack([zx.ravel(), zy.ravel(), np.zeros(zx.size)]), seeds, tree, annulus)
        zimg = np.ones((N_PIX * N_PIX, 3))
        zimg[zin] = colors[zs1[zin]]
        for r, (im, side, bar) in enumerate(((img, FOV, 10.0), (zimg.reshape(N_PIX, N_PIX, 3), ZOOM, 2.0))):
            ax2 = fig.add_subplot(gs[r, c])
            ax2.imshow(im, origin="lower", extent=(-side / 2, side / 2, -side / 2, side / 2), interpolation="nearest")
            ax2.set_xticks([])
            ax2.set_yticks([])
            for s in ax2.spines.values():
                s.set_color("#bbbbbb")
            x0, y0 = -side / 2 + 0.05 * side, -side / 2 + 0.05 * side
            ax2.plot([x0, x0 + bar], [y0, y0], color=INK, lw=2.4, solid_capstyle="butt")
            ax2.text(x0 + bar / 2, y0 + 0.022 * side, f"{bar:g} µm", ha="center", va="bottom", fontsize=7.5,
                     color=INK)
            if r == 0:
                ax2.set_title(col["title"], fontsize=9.5, pad=5)
                ax2.add_patch(plt.Rectangle((-ZOOM / 2, -ZOOM / 2), ZOOM, ZOOM, fill=False, ec=INK, lw=1.0,
                                            ls=(0, (3, 2))))
        vi_slice = float(np.mean(inside))
        tex = f"   t$_{{ex}}$ {col['tex']:.1f} ms" if col["tex"] is not None else \
            f"   t$_{{ex}}$ {1000 * (1 - col['vi']) / col['kio']:.0f} ms"
        ax2.text(0.5, -0.05,
                 f"ρ {col['rho'] / 1e6:.2f}×10$^6$/µL   V {V_pL:.2f} pL   v$_i$ {col['vi']:.2f}\n"
                 f"spacing {(col['rho'] / 1e9) ** (-1 / 3):.1f} µm   wall gap 2α* {2 * a_star:.2f} µm\n"
                 f"k$_{{io}}$ {col['kio']:.0f} s$^{{-1}}${tex}   (slice v$_i$ {vi_slice:.2f})",
                 transform=ax2.transAxes, ha="center", va="top", fontsize=7.4, color=MUTED, linespacing=1.35)
        print(f"  {col['title']}: {len(seeds)} seeds, alpha* {a_star:.3f} um, slice v_i {vi_slice:.3f}", flush=True)

    fig.suptitle("Contracted-Voronoi cell geometry implied by the fitted parameters (All 9 shells, cohort medians)",
                 fontsize=11, x=0.5, y=0.975)
    fig.text(0.5, 0.905, "Top: 2D cross-section through one 3D realization (60 µm field of view; dashed box = zoom).  "
             "Bottom: 15 µm zoom.  White = extracellular space.  Same seed realization and scale in every column.",
             ha="center", fontsize=8, color=MUTED)
    out = HERE / "figure_geometry_regions.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
