"""FIG3 Connectome 2.0 figures: same layout and style as plots.py fig3, plus a side-by-side CDMD vs C2 comparison.

Run fig3c2_compute.py first (it writes fig3c2_*.csv). Reads the CDMD CSVs as they are; writes only new PNG/PDF files:
fig3c2_information_count.{png,pdf} and fig3both_information_count.{png,pdf}.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compute as C  # noqa: E402  (colours, SIGMA_M, rcParams not imported; set below to match plots.py)

C19, C49, C9 = "#1b3a6b", "#7fb2e5", "#4a4a4a"
RED = "#b03a2e"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
                     "font.family": "DejaVu Sans"})
DPI = 300
SIG = C.SIGMA_M
YLIM = (3e-3, 80)


def save(fig, stem):
    fig.savefig(HERE / f"{stem}.png", dpi=DPI)
    fig.savefig(HERE / f"{stem}.pdf")
    plt.close(fig)


def load(prefix):
    pca = pd.read_csv(HERE / f"{prefix}_library_pca_gm_box.csv")
    nest = pd.read_csv(HERE / f"{prefix}_inset_nested_shells.csv")
    return pca, nest


def series_specs(names):
    """names = (short_set_label, long_set_label, all_set_label) as they appear in the CSV 'set' column."""
    return [(names[0], C19, "Delta%s only (5 shells)" % names[3], "o"),
            (names[1], C49, "Delta%s only (4 shells)" % names[4], "s"),
            (names[2], C9, "all nine shells", "D")]


def draw_series(ax, pca, specs):
    counts, third = {}, {}
    for name, col, lab, mk in specs:
        r = pca[pca.set == name].iloc[0]
        n = int(r.n_shells)
        vals = [r[f"sd{i}_over_sigma"] for i in range(1, n + 1)]
        ax.plot(range(1, n + 1), vals, color=col, marker=mk, ms=6, lw=1.6, label=lab,
                markeredgecolor="white", markeredgewidth=0.6)
        counts[name] = int(r.n_gt_sigma)
        third[name] = vals[2] if n >= 3 else np.nan
    ax.axhline(1.0, color=RED, lw=1.2, ls="--")
    ax.set_yscale("log"); ax.set_ylim(*YLIM); ax.set_xticks(range(1, 10))
    return counts, third


def c2_single(pca, nest, names):
    fig = plt.figure(figsize=(9.2, 6.2), constrained_layout=True)
    ax = fig.add_subplot(111)
    counts, third = draw_series(ax, pca, series_specs(names))
    ax.text(9.25, 1.08, "sigma_m = 0.010934", color=RED, fontsize=8, ha="right")
    ax.set_xlabel("component index (singular value rank of library signal matrix)")
    ax.set_ylabel("component SD / sigma_m (log)")
    txt = (f"components above sigma_m: Delta13 = {counts[names[0]]}, Delta30 = {counts[names[1]]}, "
           f"nine shells = {counts[names[2]]}\n"
           f"3rd component / sigma_m: Delta13 = {third[names[0]]:.2f}, Delta30 = {third[names[1]]:.2f}, "
           f"nine shells = {third[names[2]]:.2f}")
    ax.text(0.02, 0.97, txt, transform=ax.transAxes, fontsize=8, va="top", ha="left")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.0))

    ins = ax.inset_axes([0.62, 0.03, 0.24, 0.19])
    for name, col in [(names[5], C19), (names[6], C49)]:
        s = nest[nest.set == name]
        ins.plot(s.n_shells, s.n_gt_sigma, color=col, marker="o", ms=4, lw=1.2)
    ins.set_xticks(range(1, 6)); ins.set_yticks([1, 2, 3, 4]); ins.set_ylim(0.5, 4.5)
    ins.set_ylabel("count > sigma_m", fontsize=6.5, labelpad=1)
    ins.tick_params(labelsize=6, pad=1)
    ins.set_title("inset: shells (x) vs count", fontsize=6.5, pad=2)
    ins.patch.set_alpha(0.9)

    ax.set_title(f"Connectome 2.0 (delta 6 ms): each diffusion time alone has {counts[names[0]]} components above sigma_m, "
                 f"nine shells have {counts[names[2]]}", loc="left", fontweight="bold", fontsize=10)
    save(fig, "fig3c2_information_count")


def both(cdmd, c2):
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 6.0), sharey=True, constrained_layout=True)
    panels = [(axs[0], cdmd, ("D19 (5 shells)", "D49 (4 shells)", "All 9 shells", "19", "49"),
               "CDMD, delta 8 ms (Delta19 / Delta49)"),
              (axs[1], c2, ("D13 (5 shells)", "D30 (4 shells)", "All 9 shells", "13", "30"),
               "Connectome 2.0, delta 6 ms (Delta13 / Delta30)")]
    for ax, (pca, nest), names, title in panels:
        specs = [(names[0], C19, "Delta%s only (5 shells)" % names[3], "o"),
                 (names[1], C49, "Delta%s only (4 shells)" % names[4], "s"),
                 (names[2], C9, "all nine shells", "D")]
        counts, third = draw_series(ax, pca, specs)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("component index (singular value rank)")
        txt = (f"above sigma_m: {counts[names[0]]} / {counts[names[1]]} / {counts[names[2]]}\n"
               f"3rd component / sigma_m: {third[names[0]]:.2f} / {third[names[1]]:.2f} / {third[names[2]]:.2f}")
        ax.text(0.97, 0.97, txt, transform=ax.transAxes, fontsize=8, va="top", ha="right")
        ax.text(9.25, 1.08, "sigma_m", color=RED, fontsize=8, ha="right")
    axs[0].set_ylabel("component SD / sigma_m (log)")
    axs[0].legend(frameon=False, loc="lower left")
    fig.suptitle("Single diffusion times give two components above sigma_m in both protocols; "
                 "nine shells give four (CDMD) vs three (Connectome 2.0)", fontsize=10, fontweight="bold")
    save(fig, "fig3both_information_count")


def main():
    cdmd_pca, cdmd_nest = load("fig3")
    c2_pca, c2_nest = load("fig3c2")
    # the CDMD file uses 'D19 (5 shells)' etc.; c2 uses 'D13 (5 shells)' etc.
    cdmd_pca_s = cdmd_pca
    names_c2 = ("D13 (5 shells)", "D30 (4 shells)", "All 9 shells", "13", "30", "D13", "D30")
    c2_single(c2_pca, c2_nest, names_c2)
    both((cdmd_pca_s, cdmd_nest), (c2_pca, c2_nest))
    print("done")


if __name__ == "__main__":
    main()
