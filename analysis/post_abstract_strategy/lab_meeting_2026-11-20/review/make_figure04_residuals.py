"""Add signal-unit residual panels to the archived Figure 4 example.

Reads archived tables only: no simulation, fitting, or source-figure changes.
Residual convention is target minus prediction. Lines connect sampled shells.
Run from any directory with Python; outputs are beside this script.
"""
from pathlib import Path
from io import BytesIO
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent.parent / "alternative_substrate_comparison"
BLUE, PURPLE = "#007A9D", "#8054A2"


def main():
    cfg = json.loads((SOURCE / "config.json").read_text(encoding="utf-8"))
    sigma = cfg["madi"]["sigma_m"]
    b_short, b_long = cfg["b_short_s_mm2"], cfg["b_long_s_mm2"]
    shells = [f"short b{b}" for b in b_short] + [f"long b{b}" for b in b_long]
    fits = pd.read_csv(SOURCE / "tables/primary_fits.csv")
    pairs = pd.read_csv(SOURCE / "tables/primary_pairs.csv")
    signals = pd.read_csv(SOURCE / "tables/synthetic_signals.csv")
    transfers = pd.read_csv(SOURCE / "tables/transfer_residuals.csv")
    fit = fits[(fits.tissue_id == 15) & (fits.amp_mode == "a_fixed")].set_index("protocol")
    pair = pairs[(pairs.tissue_id == 15) & (pairs.amp_mode == "a_fixed")]
    target_rows = signals[(signals.tissue_id == 15) & (signals.protocol == "C2")]
    transfer_rows = transfers[(transfers.tissue_id == 15)
                              & (transfers.amp_mode == "a_fixed")
                              & (transfers.direction == "CDMD->C2")].set_index("shell")
    assert len(fit) == 2 and fit.index.is_unique
    assert len(pair) == len(target_rows) == 1
    assert len(transfer_rows) == len(shells) and transfer_rows.index.is_unique
    target = target_rows[shells].iloc[0].to_numpy(float)
    own_sigma = fit.loc["C2", [f"res[{s}]" for s in shells]].to_numpy(float)
    frozen_sigma = transfer_rows.loc[shells, "resid_sigma_m"].to_numpy(float)
    own_residual, frozen_residual = sigma * own_sigma, sigma * frozen_sigma
    own, frozen = target - own_residual, target - frozen_residual
    np.testing.assert_allclose(own_sigma @ own_sigma, fit.loc["C2", "chi2"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(frozen_sigma @ frozen_sigma, pair.iloc[0].chi2_tr_CDMDtoC2,
                               rtol=0, atol=1e-9)
    np.testing.assert_allclose(own_sigma @ own_sigma, 6.228024986, rtol=0, atol=1e-8)
    np.testing.assert_allclose(frozen_sigma @ frozen_sigma, 50.130919, rtol=0, atol=5e-7)
    np.testing.assert_allclose(target - own, own_residual, rtol=0, atol=1e-16)
    np.testing.assert_allclose(target - frozen, frozen_residual, rtol=0, atol=1e-16)
    assert np.isfinite(np.r_[target, own, frozen, own_residual, frozen_residual]).all()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14,
                         "axes.labelsize": 15, "axes.titlesize": 19,
                         "xtick.labelsize": 14, "ytick.labelsize": 13,
                         "pdf.fonttype": 42, "figure.facecolor": "white",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharex="col",
                             gridspec_kw={"height_ratios": [2, 1], "hspace": .10,
                                          "wspace": .21})
    fig.subplots_adjust(left=.075, right=.97, top=.93, bottom=.16)
    b_all = np.array(b_short + b_long) / 1000
    residual_limit = .05
    assert max(abs(own_residual).max(), abs(frozen_residual).max()) < residual_limit
    for col, (indices, title) in enumerate(((np.arange(len(b_short)), r"$\Delta=13$ ms"),
                                            (np.arange(len(b_short), len(shells)), r"$\Delta=30$ ms"))):
        signal_ax, residual_ax = axes[:, col]
        b = b_all[indices]
        signal_ax.scatter(b, target[indices], color="#17252D", s=65, zorder=4, label="Target")
        signal_ax.plot(b, own[indices], "-", color=BLUE, lw=2.7, label="Shorter fit")
        signal_ax.plot(b, frozen[indices], "--", color=PURPLE, lw=3, label="Frozen longer fit")
        signal_ax.set_title(title, pad=14)
        signal_ax.set_ylim(0, .32)
        signal_ax.set_yticks([0, .1, .2, .3])
        residual_ax.axhline(0, color="#6E7B81", lw=1, zorder=1)
        residual_ax.plot(b, own_residual[indices], "o-", color=BLUE, lw=2.2, ms=6, zorder=3)
        residual_ax.plot(b, frozen_residual[indices], "o--", color=PURPLE, lw=2.4, ms=6, zorder=3)
        residual_ax.set_ylim(-residual_limit, residual_limit)
        residual_ax.set_yticks([-.04, -.02, 0, .02, .04])
        residual_ax.set_xlabel(r"$b$ ($10^3$ s/mm$^2$)", labelpad=10)
        for ax in (signal_ax, residual_ax):
            ax.grid(axis="y", color="#E1E6E8", linewidth=.8)
            ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Normalized signal", labelpad=10)
    axes[1, 0].set_ylabel("Target − fit", labelpad=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .025),
               ncol=3, frameon=False, fontsize=15, handlelength=2.4, columnspacing=3)
    for ext in ("png", "pdf"):
        buffer = BytesIO()
        fig.savefig(buffer, format=ext, dpi=300, facecolor="white")
        (HERE / f"figure04_example.{ext}").write_bytes(buffer.getvalue())
    plt.close(fig)
    pd.DataFrame({"tissue_id": 15, "amp_mode": "a_fixed", "protocol": "C2",
                  "shell": shells, "b_s_mm2": b_short + b_long,
                  "sigma_m": sigma, "target_signal": target,
                  "own_fit_signal": own, "frozen_transfer_signal": frozen,
                  "own_residual_signal": own_residual, "frozen_residual_signal": frozen_residual,
                  "own_residual_sigma_m": own_sigma, "frozen_residual_sigma_m": frozen_sigma,
                  }).to_csv(HERE / "figure04_residual_values.csv", index=False)
    print(f"Shorter fit squared residual score: {own_sigma @ own_sigma:.12f}")
    print(f"Frozen transfer squared residual score: {frozen_sigma @ frozen_sigma:.12f}")
    print(f"Largest absolute signal residual: {max(abs(own_residual).max(), abs(frozen_residual).max()):.12f}")
    print("Saved figure04_example.png (4800 × 3300), figure04_example.pdf, and figure04_residual_values.csv")


if __name__ == "__main__":
    main()
