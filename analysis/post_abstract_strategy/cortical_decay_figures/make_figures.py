"""Reproduce the matched-shell figures using read-only MADI inputs."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
STRATEGY = OUT.parent
WORK = STRATEGY / "work"

sys.dont_write_bytecode = True
sys.path[:0] = [str(STRATEGY / "probes"), str(REPO / "analysis/cdmd_cohort/scripts")]


def main():
    with TemporaryDirectory(prefix="figure_cache_", dir=OUT) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        os.environ["NUMBA_CACHE_DIR"] = cache
        os.environ["MPLBACKEND"] = "Agg"
        for name in ("TMP", "TEMP", "TMPDIR"):
            os.environ[name] = cache
        build()


def build():
    import contextlib
    import io

    import nibabel as nib
    import numpy as np
    import pandas as pd
    from scipy import ndimage as ndi
    from scipy.special import softmax

    import common
    import pas
    import window_test as window
    import window_test_matched as matched

    # Import the established model definitions and bounds without running its CLI.
    with contextlib.redirect_stdout(io.StringIO()):
        import matched_models_preproc as models

    short_and_long = (slice(0, 5), slice(5, 9))
    ids = ("CDMD", "Connectome 2.0")
    names = ("CDMD sub-002", "Connectome 2.0 sub-01")
    b = models.BVALS
    sigma = pas.SIGMA_M
    model_ids = ("M1", "M2", "M3")
    pair = "CDMD + C2 sub-01pre"

    def load_roi(filename, shells, anatomical):
        with np.load(WORK / filename) as maps:
            available = maps["shells"].tolist()
            ix = [matched.find(available, delta, bval) for delta, bval in shells]
            b0 = maps["b0"]
            if anatomical:
                geom = common.get_geom("sub-002", "ses-01", "real")
                native = nib.orientations.io_orientation(maps["affine"])
                ras = nib.orientations.axcodes2ornt(("R", "A", "S"))
                ras_to_native = nib.orientations.ornt_transform(ras, native)
                native_affine = geom.affine @ nib.orientations.inv_ornt_aff(ras_to_native, geom.shape)
                np.testing.assert_allclose(native_affine, maps["affine"], atol=1e-5)
                cortex = np.zeros(geom.shape, dtype=bool)
                cortex.flat[geom.region_idx()["cortical_GM"]] = True
                mask = nib.orientations.apply_orientation(cortex, ras_to_native)
                assert mask.shape == b0.shape and np.all(b0[mask] > 0)
                signal = maps["mean"][ix][:, mask].astype(float)
            else:
                mask = b0 > 0.3 * np.percentile(b0, 98)
                mask = ndi.binary_erosion(ndi.binary_fill_holes(mask), iterations=2)
                noise_ix = matched.find(available, shells[0][0], 50.)
                hd = maps["halfdiff"][noise_ix].astype(float)
                local_variance = ndi.uniform_filter(hd**2, 5).clip(min=0)
                local_sigma = np.sqrt(local_variance[mask] * maps["n_dirs"][noise_ix]) / 2
                msq = maps["msq"][ix][:, mask].astype(float)
                signal = np.sqrt(np.clip(msq - 2 * local_sigma**2, 0, None))
        if not anatomical:
            tail_lo, tail_hi, _ = matched.TAILS[0]
            select = window.class_rule(signal[0], signal[3])
            select &= (signal[3] >= tail_lo) & (signal[3] < tail_hi)
            signal = signal[:, select]
        assert signal.shape[1] > 0 and np.all(np.isfinite(signal))
        return np.median(signal, axis=1), signal.shape[1]

    datasets = []
    for i, (maps, shells, library, delta, pulse, column) in enumerate((
        ("cdmdreal_sub-002_maps.npz", models.SH_C, models.libC, models.DEL_C, 8, models.REAL),
        ("c2pre_sub-01_maps.npz", models.SH_2, models.lib2, models.DEL_2, 6,
         "C2 sub-01pre mag 2nd-moment [cortex-like tail]"),
    )):
        data = models.make_ds(ids[i], column, library, shells, delta, pulse)
        data["m"], data["n_voxels"] = load_roi(maps, shells, anatomical=(i == 0))
        data["shells"] = shells
        datasets.append(data)
    np.testing.assert_allclose(datasets[1]["m"], models.S[datasets[1]["col"]], atol=1e-12)
    assert datasets[1]["n_voxels"] == 15901

    separate = {model: [models.fit_any(model, [ds], "fixed") for ds in datasets] for model in model_ids}
    joint = {model: models.fit_any(model, datasets, "fixed") for model in model_ids}
    transferred = {model: [models.oos_any(model, fit, ds, "fixed")
                           for fit, ds in zip(reversed(separate[model]), datasets)] for model in model_ids}

    def signal_grid(ds, fit, bvals, delta):
        if fit["idx"] is None:
            grid = {**ds, "bms": bvals / 1000, "Delta": np.full(len(bvals), delta, dtype=float)}
            return models.smex_pred((fit["tex"], fit["f"], fit["Di"], fit["De"]), grid)
        p = int(np.flatnonzero(ds["lib"].pD == delta)[0])
        cell = np.exp(ds["lib"].itp[p](bvals)[fit["idx"]])
        x = models.DA * bvals / 1000
        stick = np.sqrt(np.pi / (4 * x)) * models.erf(np.sqrt(x))
        return (1 - fit["f"]) * cell + fit["f"] * stick

    def shell_interval(ds):
        ll = pas.loglik(ds["m"][None], ds["L"], sigma)[0]
        log_prior = np.full_like(ds["lib"].q, -np.inf)
        np.log(ds["lib"].q, out=log_prior, where=ds["lib"].q > 0)
        weights = softmax(ll + log_prior)
        bounds = []
        for column in ds["L"].T:
            order = np.argsort(column)
            cdf = np.cumsum(weights[order])
            bounds.append(column[order[np.searchsorted(cdf, [0.025, 0.975])]])
        return np.array(bounds).T

    intervals = [shell_interval(ds) for ds in datasets]
    np.testing.assert_allclose(separate["M1"][1]["idx"], 68437)
    np.testing.assert_allclose(separate["M3"][1]["chi2"], 0.2624783305426833, atol=1e-7)

    summary = pd.DataFrame({model: [sum(f["chi2"] for f in separate[model]), joint[model]["chi2"],
                                    transferred[model][1]["chi2"], transferred[model][0]["chi2"]]
                            for model in model_ids}, index=["Separate", "Joint", "CDMD to C2", "C2 to CDMD"])
    recorded = pd.read_csv(WORK / "matched_models_preproc.csv")
    recorded = recorded[recorded["amp"] == "fixed"]

    def archived_score(model, block, dataset):
        rows = recorded[(recorded["voxel_set"] == "all class voxels")
                        & (recorded["model"] == model) & (recorded["block"] == block)
                        & (recorded["dataset"] == dataset)]
        if dataset != "CDMD":
            rows = rows[rows["pair"] == pair]
        return float(rows["chi2_sigma_m"].item())

    archived = pd.DataFrame({model: [
        archived_score(model, "separate", "CDMD") + archived_score(model, "separate", "C2 sub-01pre"),
        archived_score(model, "joint", "joint CDMD + C2 sub-01pre"),
        archived_score(model, "oos", "CDMD -> C2 sub-01pre"),
        archived_score(model, "oos", "C2 sub-01pre -> CDMD"),
    ] for model in model_ids}, index=summary.index)

    records = []
    for i, ds in enumerate(datasets):
        for j, (delta, bval) in enumerate(ds["shells"]):
            row = dict(dataset=names[i], n_voxels=ds["n_voxels"], b_s_per_mm2=bval, Delta_ms=delta,
                       pulse_ms=ds["delta"], observed=ds["m"][j],
                       cell_q025=intervals[i][0, j], cell_q975=intervals[i][1, j])
            for model in model_ids:
                for kind, fit, residuals in (
                    ("separate", separate[model][i], separate[model][i]["res"][0]),
                    ("joint", joint[model], joint[model]["res"][i]),
                    ("transfer", separate[model][1-i], transferred[model][i]["res"]),
                ):
                    prefix = f"{model}_{kind}"
                    predicted = signal_grid(ds, fit, np.array([bval]), delta)[0]
                    np.testing.assert_allclose(ds["m"][j] - predicted, residuals[j] * sigma, atol=1e-12)
                    row[prefix + "_signal"] = predicted
                    row[prefix + "_residual_sigma_m"] = residuals[j]
            records.append(row)
    pd.DataFrame(records).to_csv(OUT / "shell_signals_and_residuals.csv", index=False)
    pd.concat({"Cortex comparison": summary, "Archived whole-brain comparison": archived},
              names=["voxel_selection", "evaluation"]).to_csv(OUT / "model_scores.csv")

    parameters = []
    for model in model_ids:
        for dataset, fit in zip((*names, "Joint"), (*separate[model], joint[model])):
            parameters.append(dict(dataset=dataset, model=model, chi2=fit["chi2"],
                                   entry_index=fit["idx"], k_io_per_s=fit["kio"], rho_million_per_uL=fit["rho"],
                                   V_pL=fit["V"], v_i=fit["vi"], f=fit["f"] if model != "M1" else None,
                                   t_ex_ms=fit["tex"], D_i_um2_per_ms=fit["Di"], D_e_um2_per_ms=fit["De"],
                                   bound_flag=fit["flag"]))
    parameter_frame = pd.DataFrame(parameters)
    parameter_frame.to_csv(OUT / "fit_parameters.csv", index=False)
    write_roi_table(parameter_frame, recorded, names, pair, models.DA)
    print(parameter_frame.to_string(index=False))
    print(summary.round(3).to_string())
    print(archived.round(3).to_string())
    print([(ds["name"], ds["n_voxels"], ds["m"].round(4).tolist()) for ds in datasets])

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MultipleLocator

    ink = "#192b3b"
    muted = "#496173"
    grid_color = "#e5ecf0"
    blue = "#14689f"
    orange = "#a64b22"
    teal = "#137864"
    grey = "#778b9b"
    subjects = (blue, orange)
    model_colors = (blue, grey, teal)
    series_names = ("CDMD sub-002 · anatomical cortex", "Connectome 2.0 sub-01 · cortex-like voxels")
    b_label = r"$b$ ($10^3$ s/mm$^2$)"
    plt.rcParams.update({
        "font.family": ["DejaVu Sans"], "font.size": 10, "text.color": ink,
        "axes.labelcolor": ink, "axes.edgecolor": "#b6c4ce", "axes.spines.top": False,
        "axes.spines.right": False, "axes.titleweight": "semibold", "axes.titlesize": 11,
        "axes.labelsize": 10, "axes.axisbelow": True, "xtick.color": muted, "ytick.color": muted,
        "legend.frameon": False, "legend.fontsize": 9, "savefig.facecolor": "white",
    })

    def heading(fig, title, subtitle):
        fig.text(0.092, 0.967, title, fontsize=18, weight="bold", va="top")
        fig.text(0.092, 0.899 if fig.get_figheight() < 5 else 0.918,
                 subtitle, fontsize=9.5, color=muted, va="top")

    def format_axis(ax, xmax=10.25):
        ax.set_xlim(1.1, xmax)
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.grid(axis="y", color=grid_color, lw=0.8)
        ax.tick_params(length=3)

    def signal_axis(ax, lower=0.012):
        ax.set_yscale("log")
        ax.set_ylim(lower, 0.39)
        ticks = [0.02, 0.04, 0.08, 0.16, 0.32]
        if lower < 0.01:
            ticks.insert(0, 0.01)
        ax.set_yticks(ticks, [f"{t:.2f}" for t in ticks])
        ax.minorticks_off()

    def handle(color, label, ls="-", marker=None, **kwargs):
        return Line2D([], [], color=color, label=label, ls=ls, marker=marker, lw=2, ms=5, **kwargs)

    def legend(fig, handles):
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.535, 0.022),
                   ncol=len(handles), columnspacing=1.8, handlelength=2.5)

    def save(fig, filename):
        fig.savefig(OUT / filename, dpi=300)
        plt.close(fig)

    markers = ("o", "s")
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4.5), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.975, bottom=0.23, top=0.775, wspace=0.16)
    heading(fig, "Diffusion signal at matched b-values", "Shell medians · CDMD ses-01 and preprocessed Connectome 2.0")
    for j, (ax, block) in enumerate(zip(axes, short_and_long)):
        ax.set_title(("Short Δ · 19 and 13 ms", "Long Δ · 49 and 30 ms")[j], loc="left", pad=10)
        format_axis(ax, xmax=(6.32, 10.25)[j])
        signal_axis(ax)
        for ds, color, marker in zip(datasets, subjects, markers):
            ax.plot(b[block] / 1000, ds["m"][block], color=color, marker=marker, ms=6,
                    lw=1.6, markerfacecolor=color if marker == "o" else "none",
                    markeredgecolor="white" if marker == "o" else color, markeredgewidth=1.1)
        ax.set_xlabel(b_label)
    axes[0].set_ylabel(r"Normalised signal $S/S_0$")
    legend(fig, [handle(color, name, marker=marker, markerfacecolor=color if marker == "o" else "none")
                 for color, name, marker in zip(subjects, series_names, markers)])
    save(fig, "01_matched_decay.png")

    def curves_and_residuals(transfer):
        fig, axes = plt.subplots(2, 2, figsize=(9.7, 6.45), sharex="col",
                                 gridspec_kw={"height_ratios": (2.1, 1)})
        fig.subplots_adjust(left=0.095, right=0.975, bottom=0.16, top=0.82, hspace=0.15, wspace=0.16)
        if transfer:
            heading(fig, "Prediction across diffusion-time pairs",
                    "Each model is fitted to the other subject, then evaluated at the target timings")
        else:
            heading(fig, "Separate fits to the nine matched shells",
                    "One parameter set per subject · both diffusion times fitted together")
        ylabel = r"$(S_{\rm obs}-S_{\rm model})/\sigma_m$"
        axes[0, 0].set_ylabel(r"Normalised signal $S/S_0$")
        axes[1, 0].set_ylabel(ylabel)
        all_r = [transferred[model][i]["res"] if transfer else separate[model][i]["res"][0]
                 for model in ("M1", "M3") for i in range(2)]
        limit = max(1.25, np.ceil(max(np.abs(r).max() for r in all_r) * 2) / 2 + 0.15)
        for i, (top, bot) in enumerate(zip(axes[0], axes[1])):
            ds = datasets[i]
            timing_handles = []
            top.set_title(series_names[i], loc="left", pad=10)
            format_axis(top)
            format_axis(bot)
            signal_axis(top, lower=0.0075)
            bot.set_ylim(-limit, limit)
            bot.yaxis.set_major_locator(MultipleLocator(1))
            bot.axhline(0, color="#758d9d", lw=0.9)
            bot.set_xlabel(b_label)
            if i == 1:
                top.tick_params(labelleft=False)
                bot.tick_params(labelleft=False)
            for block, marker, color in zip(short_and_long, markers, (blue, orange)):
                x = b[block]
                delta = ds["Delta"][block][0]
                timing_handles.append(handle(color, f"Δ = {delta:g} ms", marker=marker))
                dense_b = np.linspace(x[0], x[-1], 101)
                if not transfer:
                    qlo, qhi = intervals[i][:, block]
                    top.vlines(x / 1000, qlo, qhi, lw=4, alpha=0.31, color=color, zorder=1)
                top.plot(x / 1000, ds["m"][block], ls="none", marker=marker, color=ink,
                         ms=5.2, markeredgecolor="white", markeredgewidth=0.55, zorder=5)
                for model, style in (("M1", "-"), ("M3", "--")):
                    fit = separate[model][1-i if transfer else i]
                    res = transferred[model][i]["res"] if transfer else fit["res"][0]
                    top.plot(dense_b / 1000, signal_grid(ds, fit, dense_b, delta), color=color, ls=style, lw=1.8)
                    bot.plot(x / 1000, res[block], marker=marker, color=color, ls=style, lw=1.3, ms=3.7,
                             markeredgecolor="white", markeredgewidth=0.4)
            top.legend(handles=timing_handles, loc="upper right", ncol=2, columnspacing=1.2,
                       handlelength=1.7, borderaxespad=0.8)
            source = 1 - i if transfer else i
            entry = separate["M1"][source]
            label = f"Cell entry from {names[source]}" if transfer else "Cell entry"
            values = (rf"$k_{{io}}$ = {entry['kio']:g} s$^{{-1}}$  ·  $V$ = {entry['V']:.3f} pL" "\n"
                      rf"$\rho$ = {entry['rho']:.3f} × 10$^6$ cells/µL")
            top.text(0.97, 0.86, f"{label}\n{values}", transform=top.transAxes, ha="right",
                     va="top", color=muted, fontsize=8.4, linespacing=1.45)
        handles = [handle(ink, "Observed", "none", "o"), handle(ink, "Cell library"),
                   handle(ink, "SMEX", "--")]
        if not transfer:
            handles.append(Patch(facecolor=grey, alpha=0.31, label="95% cell credible interval"))
        legend(fig, handles)
        save(fig, "03_transfer_predictions.png" if transfer else "02_separate_fits.png")

    curves_and_residuals(transfer=False)
    curves_and_residuals(transfer=True)

    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4.65), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.975, bottom=0.22, top=0.76, wspace=0.15)
    heading(fig, "Model fit and transfer error",
            "Separate and joint scores sum over 18 shells · transfer scores use 9 target shells")
    x = np.arange(4)
    for ax, table, title in zip(axes, (summary, archived), ("Cortical ROI / cortex-like subset", "Archived whole-brain classes")):
        ax.set_title(title, loc="left", pad=10)
        ax.grid(axis="y", color=grid_color, lw=0.8)
        ax.set_ylim(0, 42)
        for i, (model, color) in enumerate(zip(model_ids, model_colors)):
            ax.bar(x + (i - 1) * 0.24, table[model], width=0.21, color=color)
        ax.set_xticks(x, ["Separate", "Joint", "CDMD → C2", "C2 → CDMD"], fontsize=8.5)
    axes[0].set_ylabel(r"Sum of squared residuals ($\chi^2$)")
    legend(fig, [Patch(facecolor=color, label=label) for color, label in zip(
        model_colors, ("Cell library", "Cell + non-exchanging stick", "SMEX"))])
    save(fig, "04_model_comparison.png")


def write_roi_table(parameters, archived, names, pair, stick_diffusivity):
    import pandas as pd

    model_names = {"M1": "Cell library", "M2": "Cell + stick", "M3": "SMEX"}
    bound_labels = {"D_i@hi": "Dᵢ at upper bound", "ln t_ex@lo": "tₑₓ at lower bound"}
    column_names = ("Dataset", "Model", "kᵢₒ (s⁻¹)", "ρ (10⁶ cells/µL)", "V (pL)", "vᵢ", "Stick fraction",
                    "tₑₓ (ms)", "Dᵢ (µm²/ms)", "Dₑ (µm²/ms)", "χ²", "Fit bound")
    numeric_fields = ("k_io_per_s", "rho_million_per_uL", "V_pL", "v_i", "f", "t_ex_ms",
                      "D_i_um2_per_ms", "D_e_um2_per_ms", "chi2")
    archive_columns = dict(k_io="k_io_per_s", rho="rho_million_per_uL", V="V_pL", v_i="v_i",
                           t_ex_ms="t_ex_ms", D_i="D_i_um2_per_ms", D_e="D_e_um2_per_ms",
                           chi2_sigma_m="chi2", at_bound="bound_flag")
    short_names = {"CDMD": names[0], "C2 sub-01pre": names[1]}

    def markdown_row(values):
        return "| " + " | ".join(values) + " |"

    def format_table(frame):
        lines = [markdown_row(column_names), markdown_row(("---", "---", *(["---:"] * 9), "---"))]
        assert len(frame) == 6 and not frame.duplicated(["dataset", "model"]).any()
        for name in names:
            for model in model_names:
                row = frame[(frame["dataset"] == name) & (frame["model"] == model)].iloc[0]
                numbers = ["—" if pd.isna(row[key]) else format(row[key], spec) for key, spec in zip(
                    numeric_fields, (".0f", ".3f", ".3f", ".3f", ".3f", ".2f", ".3f", ".3f", ".3f"))]
                flag = row["bound_flag"]
                lines.append(markdown_row((name, model_names[model], *numbers, bound_labels.get(flag, "—"))))
        return lines

    lines = [
        "# Model parameters by voxel selection", "",
        "All rows are separate fits to the nine matched shell medians with amplitude fixed at one. "
        "χ² is the sum of squared residuals after dividing by σₘ = 0.010934.", "",
        "## Voxel selections in figures 2 and 3", "",
        "CDMD uses the anatomical cortical ROI (60,786 voxels, phase-corrected real-valued data). "
        "Connectome 2.0 uses the preprocessed, signal-selected cortex-like subset "
        "(15,901 voxels, second-moment-corrected magnitude data).", "",
        *format_table(parameters[parameters["dataset"].isin(names)]), "",
    ]
    for selection, heading, description in (
        ("striatum-like tail", "Archived striatum-like subsets",
         "Signal-selected subsets contain 14,426 CDMD and 17,480 Connectome 2.0 voxels."),
        ("all class voxels", "Archived whole-brain classes",
         "Signal-selected classes contain 36,743 CDMD and 33,381 Connectome 2.0 voxels."),
    ):
        rows = archived[(archived["voxel_set"] == selection) & (archived["block"] == "separate")
                        & (archived["dataset"].isin(short_names)) & (archived["pair"].isin(("-", pair)))]
        rows = rows.rename(columns=archive_columns).assign(dataset=lambda d: d["dataset"].map(short_names))
        lines.extend((f"## {heading}", "", description + " Both datasets use second-moment-corrected magnitude data.",
                      "", *format_table(rows), ""))
    lines.extend(("## Parameter definitions", "",
                  "kᵢₒ is the cell-library exchange-out rate, ρ is cell density, V is cell volume, "
                  "and vᵢ is the derived intracellular volume fraction of the cell entry. "
                  f"The non-exchanging stick uses a fixed axial diffusivity of {stick_diffusivity:g} µm²/ms. "
                  "SMEX fits the neurite signal fraction, exchange time tₑₓ and intra- and extra-neurite "
                  "diffusivities Dᵢ and Dₑ. A dash denotes a parameter outside the model or an unflagged fit bound.", ""))
    (OUT / "roi_model_parameters.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
