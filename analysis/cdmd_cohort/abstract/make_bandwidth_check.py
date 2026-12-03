"""How the kernel bandwidth shapes the k_io curves of Fig. 2 (sub-002, region-averaged cortex and putamen signals).

The library's k_io values lie on a 51-point grid (0-30 s^-1 in steps of 1, 35-130 in steps of 5), so each posterior
is a set of point masses. Fig. 2 draws them as a weighted Gaussian kernel density with bandwidth 4.5 s^-1. Columns:
  bandwidth 4.5 s^-1 (Fig. 2), bandwidth 1.5 s^-1, and no smoothing: the posterior mass of each grid value divided
  by its grid cell width (1 below 30 s^-1, 5 above), i.e. a density with the same area as the kernel curves.
Posteriors are computed as in Fig. 2 (make_posterior_narrowing.compute). Also prints the effective number of library
entries carrying each posterior, n_eff = 1 / sum(w^2), and writes the unsmoothed masses to
abstract/cache/kio_posterior_mass_sub-002.csv.

Writes abstract/figures_v3/figS_kio_bandwidth.png; with --fine the posteriors use the 2x rho/V interpolated library
(finegrid/build_interp_library.py) and the outputs get the suffix _rhoV2x; --fine-k uses the library also refined in k_io
(finegrid/build_kio_refine.py, suffix _rhoV2x_k2x).
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/abstract/make_bandwidth_check.py [--fine | --fine-k]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pi_update"))
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402
import make_posterior_narrowing as MPN  # noqa: E402
from make_abstract_v3_figures import ARMS7, COLOR, GRID, INK2, REP, TICK, save  # noqa: E402

REGIONS = ["cortical_GM", "putamen"]
BANDWIDTHS = [4.5, 1.5, 0.0]


def cell_edges(nodes):
    """Midpoint cells of the k_io grid, closed at 0 and 130 (as the library quadrature does)."""
    e = np.r_[nodes[0], 0.5 * (nodes[1:] + nodes[:-1]), nodes[-1]]
    return e


def main(fine=False, fine_k=False):
    if fine or fine_k:
        MPN.PE.LIB = C.REPO / ("data/libraries/madi_cdmd_d8_D19-49_rhoV2x_k2x.npz" if fine_k
                               else "data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz")
    tag = "_rhoV2x_k2x" if fine_k else "_rhoV2x" if fine else ""
    MPN.REGIONS = REGIONS
    MPN.PE.SUB = REP
    MPN.PE.ARMS_DIR = C.PREP / REP / "ses-01" / "dwi" / "arms"
    par, prior, post = MPN.compute(ARMS7)
    k = par["kio"]
    nodes = np.unique(k)
    edges = cell_edges(nodes)
    width = np.diff(edges)
    idx = np.searchsorted(nodes, k)
    grid = np.linspace(0, 130, 1301)
    rows = []
    fig, axs = plt.subplots(len(REGIONS), len(BANDWIDTHS), figsize=(12.6, 6.2), sharex=True)
    for r, region in enumerate(REGIONS):
        for c, bw in enumerate(BANDWIDTHS):
            ax = axs[r, c]
            curves = [("prior", prior / prior.sum(), "#9a9a9a")] + [(a, post[(a, region)], COLOR[a]) for a in ARMS7]
            top = 0
            for name, w, col in curves:
                if bw > 0:
                    d = MPN.kde(k, w, grid, bw)
                    x, y = grid, d
                else:
                    mass = np.bincount(idx, weights=w, minlength=len(nodes))
                    dens = mass / width
                    x = np.repeat(edges, 2)[1:-1]
                    y = np.repeat(dens, 2)
                    if c == 0 or name == "prior":
                        pass
                    if name != "prior" and r is not None:
                        rows += [dict(region=region, arm=name, kio=float(n), mass=float(m)) for n, m in zip(nodes, mass)]
                top = max(top, y.max()) if name != "prior" else top
                if name == "prior":
                    ax.fill_between(x, y, color=col, alpha=0.2, lw=0)
                    ax.plot(x, y, color=col, lw=1.0, ls=(0, (3, 2)))
                else:
                    ax.plot(x, y, color=col, lw=2.0 if name == "A8_all" else 1.3, zorder=3 + (name == "A8_all"))
            ax.set_ylim(0, top * 1.05)
            ax.set_xlim(0, 130)
            ax.set_yticks([])
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.grid(axis="x", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            if r == 0:
                ax.set_title({4.5: "bandwidth 4.5 s$^{-1}$ (Fig. 2)", 1.5: "bandwidth 1.5 s$^{-1}$",
                              0.0: "no smoothing (mass / grid cell width)"}[bw], fontsize=10)
            if r == len(REGIONS) - 1:
                ax.set_xlabel(r"$k_{io}$ (s$^{-1}$)")
            if c == 0:
                ax.text(-0.06, 0.5, C.REGION_PRETTY[region], transform=ax.transAxes, rotation=90, ha="right",
                        va="center", fontsize=10.5, fontweight="bold")
            if bw == 0:
                for n in nodes[nodes > 30]:
                    ax.axvline(n, color="#f0f0f0", lw=0.5, zorder=0)
    handles = [Line2D([], [], color=COLOR[a], lw=2, label=TICK[a]) for a in ARMS7]
    handles.append(matplotlib.patches.Patch(facecolor="#9a9a9a", alpha=0.35, label="prior"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.055, f"{REP}, region-averaged signal. Library k_io grid: 0–30 s⁻¹ in steps of 1, 35–130 in steps of "
             "5 (light lines in the right column). Each panel has unit area; y-axes differ between columns.",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save(fig, f"figS_kio_bandwidth{tag}.png")
    pd.DataFrame(rows).to_csv(HERE / "cache" / f"kio_posterior_mass_{REP}{tag}.csv", index=False, float_format="%.5g")
    print("effective number of library entries per posterior, n_eff = 1/sum(w^2):")
    for region in REGIONS:
        print("  " + region + ": " + ", ".join(f"{TICK[a]} {1 / np.sum(post[(a, region)] ** 2):.0f}" for a in ARMS7))
    m = pd.DataFrame(rows)
    for region in REGIONS:
        g = m[(m.region == region) & (m.arm == "A8_all")].set_index("kio").mass
        print(f"  {region} All 9 k_io mass by grid value (>= 2%): " +
              ", ".join(f"{int(kk)}: {v:.2f}" for kk, v in g[g >= 0.02].items()))


if __name__ == "__main__":
    main(fine="--fine" in sys.argv, fine_k="--fine-k" in sys.argv)
