"""Model-free S(Delta49) / S(Delta19) without interpolation: three pairs of the nearest measured shells.

Pairs (b in s/mm^2):  Delta49 2300 / Delta19 2400,  Delta49 4250 / Delta19 4750,  Delta49 6750 / Delta19 6000.
Per subject and region: ratio of the region-mean S/S0 (same inclusion mask, regions and shell averages as
nexi_comparison/delta_ratio.py and the MADI fits; S0 = the shared b0 volume). 14 part-real subjects, ses-01.

The b-values are not matched, so each ratio also contains a pure b effect: the Delta49 shell has the lower b in the
first two pairs (pushes the ratio up) and the higher b in the third (pushes it down).

Writes pi_update/figure_delta_ratio_nointerp.png and pi_update/delta_ratio_nointerp.csv.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/make_delta_ratio_nointerp.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

PAIRS = [(2300, 2400), (4250, 4750), (6750, 6000)]   # (b at Delta49, b at Delta19)
SUBS = [f"sub-{n:03d}" for n in range(1, C.N_REAL + 1)]
SHORT = {"cortical_GM": "Cortex", "caudate": "Caudate", "hippocampus": "Hippocampus", "putamen": "Putamen",
         "cerebellar_cortex": "Cerebellar cortex", "thalamus": "Thalamus", "cerebellar_WM": "Cerebellar WM",
         "brainstem": "Brainstem", "cerebral_WM": "White matter"}
INK, MUTED, GRID, DOT = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
CSV = HERE / "delta_ratio_nointerp.csv"


def shell(sub, D, b, keep):
    f = C.prep_file(sub, "ses-01", "real", D)
    bv = np.loadtxt(str(f).replace(".nii.gz", ".bval")).ravel()
    j = int(np.flatnonzero(np.isclose(bv, b, atol=1.0))[0])
    d = C.load_ras(f, None, np.float64)[0]
    return d[..., j][keep], d[..., 0][keep]


def compute() -> pd.DataFrame:
    if CSV.is_file():
        return pd.read_csv(CSV)
    rows = []
    for sub in SUBS:
        g = C.get_geom(sub, "ses-01", "real")
        reg = g.regid[g.keep]
        for b49, b19 in PAIRS:
            s49, s0a = shell(sub, 49, b49, g.keep)
            s19, s0b = shell(sub, 19, b19, g.keep)
            assert np.array_equal(s0a, s0b), "b0 differs between the Delta files"
            for k, region in enumerate(C.REGION_NAMES, start=1):
                sel = reg == k
                rows.append(dict(sub=sub, region=region, b49=b49, b19=b19, n_vox=int(sel.sum()),
                                 ratio=float((s49[sel] / s0a[sel]).mean() / (s19[sel] / s0a[sel]).mean())))
        print("  ", sub, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(CSV, index=False, float_format="%.6g")
    return df


def main():
    D = compute()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    mid = D[D.b49 == PAIRS[1][0]]
    order = mid.groupby("region").ratio.median().sort_values().index.tolist()   # same order in every panel
    lo = min(0.78, D.ratio.min() - 0.01)
    hi = max(1.08, D.ratio.max() + 0.01)
    fig, axs = plt.subplots(1, 3, figsize=(13.0, 4.3), sharey=True)
    rng = np.random.default_rng(3)
    for ax, (b49, b19) in zip(axs, PAIRS):
        P = D[D.b49 == b49]
        for i, r in enumerate(order):
            y = P.loc[P.region == r, "ratio"].to_numpy(float)
            ax.scatter(i + rng.uniform(-0.15, 0.15, y.size), y, s=14, color=DOT, edgecolor="white", lw=0.5, zorder=3)
            ax.hlines(np.median(y), i - 0.3, i + 0.3, color=INK, lw=1.8, zorder=4)
        ax.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.set_xticks(range(len(order)), [SHORT[r] for r in order], rotation=35, ha="right", rotation_mode="anchor",
                      fontsize=8)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        lower = "Δ49" if b49 < b19 else "Δ19"
        ax.set_title(f"S(Δ49, b = {b49}) / S(Δ19, b = {b19})", fontsize=10, color=INK, pad=14)
        ax.text(0.5, 1.01, f"Δb = {b49 - b19:+d} s/mm²  ({lower} shell has the lower b)", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=7.8, color=MUTED)
    axs[0].set_ylabel("S(Δ49) / S(Δ19)  (region-mean S/S$_0$)")
    axs[0].set_ylim(lo, hi)
    fig.text(0.5, 0.005, "Measured shells only, no interpolation; 14 part-real subjects (ses-01), points are subjects, "
             "bars are medians.  The b-values differ within each pair, so the ratio mixes the Δ effect with a b effect.",
             ha="center", va="bottom", fontsize=7.8, color=MUTED)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out = HERE / "figure_delta_ratio_nointerp.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote", out)
    print(D.groupby(["b49", "region"]).ratio.median().unstack(0).loc[order].round(3).to_string())


if __name__ == "__main__":
    main()
