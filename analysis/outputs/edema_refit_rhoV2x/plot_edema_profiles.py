"""Plot signal fits and likelihood profiles for the paired edema ROIs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


INK = "#142e43"
MUTED = "#526c7b"
GRID = "#dce6eb"
TISSUES = {"edema": ("Edema", "#bb452b", "o"), "contra": ("Contralateral", "#006f9d", "s")}
PARAMETERS = (
    ("nominal_kios", r"Exchange rate $k_{\rm io}$ (s$^{-1}$)", 1.0, None),
    ("nominal_rhos", r"Cell density $\rho$ ($10^6$ cells/$\mu$L)", 1e-6, (0.01, 0.1, 1, 10)),
    ("nominal_Vs", r"Cell volume $V$ (pL)", 1.0, (0.1, 1, 10, 100)),
)
SUBJECTS = ("sub-001", "sub-003", "sub-187")


def compute_profiles(library, rows):
    eligible = (~library["is_free_water"]) & (library["vis"] >= 0.40) & (library["vis"] <= 0.99)
    simulated = library["vectors"][eligible]
    if np.any(simulated[:, library["b_values"] > 0] > 1):
        raise ValueError("Use the validated edema library with nonphysical interpolants removed")
    groups = {
        param: np.unique(library[param][eligible], return_inverse=True)
        for param, *_ in PARAMETERS
    }
    results = {}
    for row in rows:
        key = row["subject"], row["tissue"]
        b = np.asarray(row["bvalues"], dtype=float)
        columns = np.searchsorted(library["b_values"], b)
        np.testing.assert_array_equal(b, library["b_values"][columns])
        predictions = simulated[:, columns]
        observed = np.asarray(row["signal"], dtype=float)
        sigma = float(row["sigma_m"])
        if observed.shape != b.shape or not np.isfinite(observed).all() or not sigma > 0:
            raise ValueError(f"Invalid observation or likelihood scale for {key}")
        chi2 = np.square((predictions - observed) / sigma).sum(axis=1)
        best = int(np.argmin(chi2))
        curves = {}
        for param, _, scale, _ in PARAMETERS:
            nodes, inverse = groups[param]
            minima = np.full(nodes.shape, np.inf)
            np.minimum.at(minima, inverse, chi2)
            likelihood = np.exp(-0.5 * (minima - chi2[best]))
            if not np.isclose(likelihood.max(), 1):
                raise ValueError(f"Profile maximum missing for {key} {param}")
            curves[param] = nodes * scale, likelihood
        results[key] = dict(b=b, observed=observed, prediction=predictions[best], sigma=sigma,
                            n=row["n_voxels"], chi2_min=chi2[best], curves=curves)
    return results


def make_figure(profiles, path):
    expected = {(subject, tissue) for subject in SUBJECTS for tissue in TISSUES}
    if set(profiles) != expected:
        raise ValueError(f"Missing profiles: {expected - set(profiles)}")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": "#a9bbc4", "axes.linewidth": 0.7,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3, "pdf.fonttype": 42, "mathtext.default": "it",
    })
    fig = plt.figure(figsize=(13.6, 9), facecolor="white")
    axes = fig.subplots(3, 4, sharex="col", gridspec_kw={"width_ratios": [1.12, 1, 1, 1]})
    fig.subplots_adjust(left=0.091, right=0.975, top=0.771, bottom=0.172,
                        wspace=0.29, hspace=0.48)
    fig.text(0.058, 0.948, "Edema cohort  /  MADI refit", size=10.5, weight="bold", color=MUTED)
    fig.text(0.058, 0.899, "Signal fits and likelihood profiles", size=25, weight="bold")
    fig.text(0.058, 0.864,
             "Paired, manually drawn edema and contralateral ROIs  •  "
             "Remediated cell library with 2× interpolation in density and volume",
             size=10.8, color=MUTED)
    handles = [
        Line2D([], [], color=color, linewidth=2, label=label)
        for label, color, _ in TISSUES.values()
    ]
    handles.extend([
        Line2D([], [], marker="o", markersize=4.5, color=MUTED, linestyle="None",
               markerfacecolor="white", label="Observed shell median"),
        Line2D([], [], color="#8d9da6", linestyle=(0, (3, 2)), linewidth=0.9,
               label=r"$\Delta\chi^2 = 3.84$"),
    ])
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.054, 0.820),
               ncols=4, frameon=False, handletextpad=0.65, columnspacing=1.7, fontsize=9.3)
    yvalues = np.concatenate([
        np.concatenate((p["observed"], p["prediction"])) for p in profiles.values()
    ])
    gap = max(0.025, 0.10 * np.ptp(yvalues))
    bvalues = np.unique(np.concatenate([p["b"] for p in profiles.values()]))
    for i, subject in enumerate(SUBJECTS):
        for j, ax in enumerate(axes[i]):
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.tick_params(axis="both", length=3)
            ax.tick_params(axis="x", which="minor", length=1.8)
            if j > 0:
                ax.set_ylim(-0.035, 1.06)
                ax.set_yticks([0, 0.5, 1])
                ax.axhline(np.exp(-3.84 / 2), color="#8d9da6", linewidth=0.9,
                           linestyle=(0, (3, 2)), zorder=1)
                if j != 1:
                    ax.tick_params(labelleft=False)
        decay = axes[i, 0]
        decay.set_ylim(min(yvalues) - gap, max(yvalues) + gap)
        decay.yaxis.set_major_locator(MaxNLocator(4))
        decay.set_xticks(bvalues)
        decay.set_xlim(bvalues[0] - 100, bvalues[-1] + 100)
        bbox = decay.get_position()
        edema, contra = (profiles[subject, tissue] for tissue in TISSUES)
        if edema["sigma"] != contra["sigma"]:
            raise ValueError(f"Tissue likelihood scales differ in {subject}")
        fig.text(bbox.x0, bbox.y1 + 0.016, subject, size=10, weight="bold")
        fig.text(bbox.x0 + 0.062, bbox.y1 + 0.016,
                 rf"{edema['n']:,} / {contra['n']:,} voxels  ·  $\sigma_m$ = {edema['sigma']:.4g}",
                 size=8.4, color=MUTED)
        for tissue, (_, color, marker) in TISSUES.items():
            result = profiles[subject, tissue]
            decay.plot(result["b"], result["prediction"], color=color, linewidth=1.8)
            decay.scatter(result["b"], result["observed"], edgecolor=color, facecolor="white",
                          marker=marker, linewidth=1.25, s=27, zorder=4)
            for j, (parameter, _, _, ticks) in enumerate(PARAMETERS, start=1):
                ax = axes[i, j]
                x, y = result["curves"][parameter]
                if ticks is not None:
                    ax.set_xscale("log")
                    ax.set_xticks([tick for tick in ticks if x.min() * 0.90 <= tick <= x.max() * 1.1])
                    ax.set_xlim(x.min() * 0.91, x.max() * 1.10)
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
                else:
                    ax.set_xticks([0, 30, 60, 90, 120])
                    ax.set_xlim(-3, x.max() + 3)
                ax.plot(x, y, color=color, linewidth=1.65, zorder=3)
        decay.set_ylabel(r"$S/S_0$", labelpad=7)
        axes[i, 1].set_ylabel("Relative likelihood", labelpad=6)

    axes[-1, 0].set_xlabel(r"$b$ (s/mm$^2$)")
    for j, (_, label, _, _) in enumerate(PARAMETERS, start=1):
        axes[-1, j].set_xlabel(label)
    fig.text(0.058, 0.103,
             r"Acquisition  •  $\delta$ = 20 ms, $\Delta$ = 50 ms.  Fixed $b$ = 0 baseline; "
             r"scan-specific Gaussian $\sigma_m$; cellular support $0.40 \leq v_i \leq 0.99$.",
             size=9, color=MUTED)
    fig.text(0.058, 0.074,
             "Each profile uses the best dictionary entry at each nominal grid value after optimizing over "
             "the other two parameters. Each curve peaks at 1.",
             size=9, color=MUTED)
    fig.text(0.058, 0.045,
             "The dashed guide is the nominal one-parameter likelihood-ratio cutoff. "
             "The profiles summarize ROI-median signals; the Bayesian maps are fitted voxel by voxel.",
             size=9, color=MUTED)
    fig.savefig(path, metadata={"Title": "MADI edema refit likelihood profiles",
                                "Subject": "Fixed-S0 profiles of paired edema and contralateral ROIs"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("roi_signals", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.roi_signals.read_text(encoding="utf-8"))
    with np.load(args.library) as library:
        profiles = compute_profiles(library, rows)
    make_figure(profiles, args.output)
    for key, result in profiles.items():
        print(key, "voxels", result["n"], "min_chi2", round(result["chi2_min"], 3),
              {param: float(x[np.argmax(y)]) for param, (x, y) in result["curves"].items()})


if __name__ == "__main__":
    main()
