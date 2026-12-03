"""Slide figures from archived minimum-error fits; no simulation or refitting.

Run from any directory: python <path>/make_substrate_figures.py
Only writes the six figure files, substrate_values.csv and substrate_plot_notes.md
next to this script. Ratio inputs come from primary_fits, checked against pairs.
"""
from pathlib import Path
from io import BytesIO
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "alternative_substrate_comparison"
CFG = json.loads((SOURCE / "config.json").read_text(encoding="utf-8"))
SIG = CFG["madi"]["sigma_m"]
B_SHORT = CFG["b_short_s_mm2"]
B_LONG = CFG["b_long_s_mm2"]
SHELLS = [f"short b{b}" for b in B_SHORT] + [f"long b{b}" for b in B_LONG]
MODES = ["a_fixed", "a_profiled"]
TEX = CFG["tissue_grid"]["tex_ms"]
BLUE, PURPLE = "#007A9D", "#8054A2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14,
                     "axes.labelsize": 15, "axes.titlesize": 18,
                     "xtick.labelsize": 14, "ytick.labelsize": 13,
                     "pdf.fonttype": 42, "figure.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False})
CMAP = LinearSegmentedColormap.from_list("ratio", ["#5283A0", "#ACCAD9", "#FFFFFF", "#DFB9AA", "#B37664"])
VALUES = []


def rec(figure, quantity, value, **kw):
    VALUES.append(dict(figure=figure, quantity=quantity, value=value, **kw))


def save(fig, name):
    # Preserve an exact 16:9 canvas.
    for ext in ("png", "pdf"):
        buffer = BytesIO()
        fig.savefig(buffer, format=ext, dpi=240, facecolor="white")
        target = HERE / f"{name}.{ext}"
        temporary = HERE / f"{name}.tmp.{ext}"
        temporary.write_bytes(buffer.getvalue())
        temporary.replace(target)
    plt.close(fig)


def read_checked():
    fits = pd.read_csv(SOURCE / "tables/primary_fits.csv")
    pairs = pd.read_csv(SOURCE / "tables/primary_pairs.csv")
    keys = ["tissue_id", "amp_mode"]
    assert len(fits) == 288 and not fits.duplicated(keys + ["protocol"]).any()
    assert len(pairs) == 144 and not pairs.duplicated(keys).any()
    short = fits[fits.protocol == "C2"].set_index(keys).sort_index()
    long = fits[fits.protocol == "CDMD"].set_index(keys).sort_index()
    reference = pairs.set_index(keys).sort_index()
    assert short.index.equals(long.index) and short.index.equals(reference.index)
    out = short[["f", "Di", "De", "tex", "r_ie_s"]].copy()
    for col in ("f", "Di", "De", "tex", "r_ie_s"):
        np.testing.assert_array_equal(short[col], long[col])
    for field in ("V", "kio", "vi", "a", "chi2", "flags"):
        out[field + "_shorter"] = short[field]
        out[field + "_longer"] = long[field]
    assert (long.V > 0).all() and (long.kio >= CFG["declared_thresholds"]["unstable_kio_denominator_s"]).all()
    out["V_ratio"] = short.V / long.V
    out["kio_ratio"] = short.kio / long.kio
    for field in ("V_ratio", "kio_ratio"):
        np.testing.assert_allclose(out[field], reference[field], rtol=1e-12, atol=1e-12)
    # Confirm every saved flag against the exact boundary rules in asc.py.
    bounds = json.loads((SOURCE / "tables/library_checks.json").read_text())
    for row in fits.itertuples():
        expected = []
        if row.kio <= bounds["kio_min"]: expected.append("kio@lo")
        if row.kio >= bounds["kio_max"]: expected.append("kio@hi")
        if row.vi <= CFG["madi"]["vi_min"] + 0.01: expected.append("vi@lo")
        if row.vi >= CFG["madi"]["vi_max"] - 0.01: expected.append("vi@hi")
        if row.V <= bounds["V_min"] * 1.0001: expected.append("V@lo")
        if row.V >= bounds["V_max"] * 0.9999: expected.append("V@hi")
        if row.amp_mode == "a_profiled":
            for value, label in zip(CFG["madi"]["amplitude_interval"], ("a@lo", "a@hi")):
                if abs(row.a - value) < 1e-9: expected.append(label)
        assert row.flags == (";".join(expected) if expected else "-")
    assert set(fits["flags"]) <= {"-", "kio@hi", "kio@hi;vi@hi", "vi@hi", "a@hi"}
    return fits, out.reset_index(), pairs


def marker(row):
    flags = str(row.flags_shorter) + ";" + str(row.flags_longer)
    return "".join(letter for flag, letter in (("kio@", "K"), ("vi@", "P"), ("a@", "A")) if flag in flags)




def heatmap(pairs, quantity, stem):
    is_v = quantity == "V_ratio"
    gate = CFG["declared_thresholds"]["V_ratio_gate" if is_v else "kio_ratio_gate"]
    combos = pairs[["f", "Di", "De"]].drop_duplicates().sort_values(["f", "Di", "De"])
    fig = plt.figure(figsize=(16, 9))
    norm = TwoSlopeNorm(vmin=.4 if is_v else .7, vcenter=1, vmax=1.8 if is_v else 2.1)
    axes = [fig.add_axes([.175, .035, .365, .89]), fig.add_axes([.56, .035, .365, .89])]
    # Shared parameter columns keep the data panels adjacent and full-height.
    for x, label in zip((.040, .092, .143), (r"$f$", r"$D_i$", r"$D_e$")):
        fig.text(x, .946, label, ha="center", va="center", fontsize=16)
    for i, combo in enumerate(combos.itertuples()):
        y = .925 - (i + .5) * .89 / 18
        for x, value in zip((.040, .092, .143), (f"{combo.f:.2f}", f"{combo.Di:.1f}", f"{combo.De:.1f}")):
            fig.text(x, y, value, ha="center", va="center", fontsize=15)
    for ax, mode in zip(axes, MODES):
        q = pairs[pairs.amp_mode == mode]
        vals = np.empty((18, 4))
        rows = {}
        for i, combo in enumerate(combos.itertuples()):
            for j, tex in enumerate(TEX):
                row = q[(q.f == combo.f) & (q.Di == combo.Di) & (q.De == combo.De) & (q.tex == tex)].iloc[0]
                vals[i, j], rows[i, j] = row[quantity], row
        assert np.isfinite(vals).all()
        assert vals.min() >= norm.vmin and vals.max() <= norm.vmax
        image = ax.imshow(vals, cmap=CMAP, norm=norm, aspect="auto")
        mode_label = r"Amplitude $a=1$" if mode == "a_fixed" else r"Profiled $a\in[0.80,1.25]$"
        fig.text(ax.get_position().x0 + .1825, .991, mode_label,
                 ha="center", va="top", fontsize=17, weight="bold")
        ax.set_xticks(range(4), [r"$t_{\rm ex}=10$", "30", "70", r"$10^6$ ms"])
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=8, labelsize=15)
        ax.set_yticks([])
        ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 18, 1), minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="#E5E7E8", linewidth=.55)
        for i in range(18):
            for j in range(4):
                row, value = rows[i, j], vals[i, j]
                failed = value >= gate if is_v else value <= gate
                rgba = CMAP(norm(value))
                color = "white" if sum(np.array(rgba[:3]) * [.2126, .7152, .0722]) < .51 else "#18252B"
                ax.text(j, i+.045, f"{value:.2f}", ha="center", va="center", fontsize=16, color=color)
                boundary = marker(row)
                if boundary:
                    ax.text(j+.27, i-.21, boundary, fontsize=8, ha="left", va="center", color=color)
                metadata = {k: row[k] for k in ("tissue_id", "amp_mode", "f", "Di", "De", "tex")}
                for key in (quantity, "V_shorter", "V_longer", "kio_shorter", "kio_longer", "a_shorter", "a_longer"):
                    rec(stem, key, row[key], **metadata, boundary_shorter=row.flags_shorter,
                        boundary_longer=row.flags_longer, fails_gate=bool(failed))
        for i in (5.5, 11.5): ax.axhline(i, color="#9AA5AA", lw=1)
        for spine in ax.spines.values(): spine.set_visible(False)
    cax = fig.add_axes([.947, .10, .012, .75])
    cb = fig.colorbar(image, cax=cax)
    cb.set_ticks([.4, 1, 1.8] if is_v else [.7, 1, 2.1])
    cb.set_label(r"$V$ ratio" if is_v else r"$k_{io}$ ratio", fontsize=13, labelpad=5)
    cb.ax.axhline(1, color="#3B4449", lw=1)
    cb.ax.tick_params(labelsize=12, length=3)
    cb.outline.set_visible(False)
    save(fig, stem)


def example(fits, pairs):
    stem = "figure04_example"
    tid, mode = 15, "a_fixed"
    sy = pd.read_csv(SOURCE / "tables/synthetic_signals.csv")
    tr = pd.read_csv(SOURCE / "tables/transfer_residuals.csv")
    fit = fits[(fits.tissue_id == tid) & (fits.amp_mode == mode)].set_index("protocol")
    row = pairs[(pairs.tissue_id == tid) & (pairs.amp_mode == mode)].iloc[0]
    fig = plt.figure(figsize=(16, 9))
    target = sy[(sy.tissue_id == tid) & (sy.protocol == "C2")][SHELLS].iloc[0].to_numpy(float)
    own_res = fit.loc["C2", [f"res[{s}]" for s in SHELLS]].to_numpy(float)
    transfer = tr[(tr.tissue_id == tid) & (tr.amp_mode == mode) & (tr.direction == "CDMD->C2")].set_index("shell").loc[SHELLS, "resid_sigma_m"].to_numpy(float)
    own, frozen = target-SIG*own_res, target-SIG*transfer
    np.testing.assert_allclose(own_res @ own_res, fit.loc["C2", "chi2"], atol=1e-9)
    np.testing.assert_allclose(transfer @ transfer, row.chi2_tr_CDMDtoC2, atol=1e-9)
    axes = [fig.add_axes([.075, .15, .405, .78]), fig.add_axes([.565, .15, .405, .78])]
    for ax, inds, title in [(axes[0], np.arange(5), r"$\Delta=13$ ms"),
                             (axes[1], np.arange(5, 9), r"$\Delta=30$ ms")]:
        b = np.array(B_SHORT+B_LONG)[inds]/1000
        ax.scatter(b, target[inds], color="#17252D", s=65, zorder=4, label="Target")
        ax.plot(b, own[inds], "-", color=BLUE, lw=2.7, label="Shorter fit")
        ax.plot(b, frozen[inds], "--", color=PURPLE, lw=3, label="Frozen longer fit")
        ax.set_title(title, pad=14, fontsize=19)
        ax.set_xlabel(r"$b$ ($10^3$ s/mm$^2$)", labelpad=10)
        ax.set_ylim(0, .32)
        ax.set_yticks([0, .1, .2, .3])
        ax.grid(axis="y", color="#E1E6E8", linewidth=.8)
        ax.set_axisbelow(True)
        if ax is axes[0]: ax.set_ylabel("Normalized signal", labelpad=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .018),
               ncol=3, frameon=False, fontsize=15, handlelength=2.4, columnspacing=3)
    for p in ("CDMD", "C2"):
        for quantity in ("V", "kio", "a", "chi2"):
            rec(stem, quantity, fit.loc[p, quantity], tissue_id=tid, amp_mode=mode, protocol=p)
    for quantity in ("V_ratio", "kio_ratio", "chi2_tr_CDMDtoC2", "excess_tr_CDMDtoC2"):
        rec(stem, quantity, row[quantity], tissue_id=tid, amp_mode=mode)
    for i, shell in enumerate(SHELLS):
        for quantity, values in (("target_signal", target), ("own_fit_signal", own), ("frozen_transfer_signal", frozen),
                                 ("own_residual_sigma_m", own_res), ("frozen_residual_sigma_m", transfer)):
            rec(stem, quantity, values[i], tissue_id=tid, amp_mode=mode, protocol="C2", shell=shell)
    save(fig, stem)


def notes(fits, pairs):
    lines = ["# Substrate plot audit", "", "These are plots of saved results, with no new simulation or fitting. The primary estimator is the minimum-error library entry; posterior/Bayesian columns are not used.", "", "## Main findings", ""]
    for mode in MODES:
        q = pairs[pairs.amp_mode == mode]
        lines += [f"- {mode}: V ratio median {q.V_ratio.median():.6f}, range {q.V_ratio.min():.6f}-{q.V_ratio.max():.6f}; {(q.V_ratio < 1).sum()}/72 below 1; {(q.V_ratio < .65).sum()}/72 below the declared 0.65 gate. k_io ratio median {q.kio_ratio.median():.6f}, range {q.kio_ratio.min():.6f}-{q.kio_ratio.max():.6f}; {(q.kio_ratio > 1.3).sum()}/72 above the declared 1.3 gate."]
    lines += ["", "The generator has neurite sticks and freely diffusing extra-neurite water, with no closed somas. The generating tissue and signal fractions are identical at both timings. Thus a good timing-specific closed-cell fit does not establish recovered soma volume or membrane transport. This is a sufficiency/control demonstration, not a conclusion about human tissue.", "", "## Ratios, rows and audit", "", "Numerator: shorter window delta=6 ms, Delta=13/30 ms. Denominator: longer window delta=8 ms, Delta=19/49 ms. Dataset names C2 and CDMD are used only to locate source records. Each heatmap figure consists of two adjacent 18-row by four-column tables sharing f, Di and De labels. Columns are generating exchange times tex=10, 30, 70 and 10^6 ms; 72 tissues per amplitude panel. Di and De are in um^2/ms. tex=10^6 ms is practically, not exactly, non-exchanging.", "", "Both ratios are recomputed by joining primary_fits.csv on tissue_id and amp_mode, dividing the C2 best-entry V or kio by its CDMD counterpart, and cross-checked against primary_pairs.csv (relative and absolute tolerance 1e-12). All 288 source fits are present, unique, and paired. All kio denominators meet the declared stability cutoff (10 s^-1); no ratio is undefined. Fixed amplitude=1 and profiled amplitude in [0.80,1.25] are separate panels. Values shown to two decimals are archived at full precision in substrate_values.csv. Ratio=1 is white with a dark reference line on each compact colorbar. Every displayed ratio is finite and falls within its displayed color scale; these are asserted before plotting.", "", "The figures contain no explanatory captions, numerical summary tables, gate outlines, gate counts or footnotes. The declared pattern gates (volume ratio <0.65; exchange ratio >1.3) remain in the findings above and in the fails_gate audit field, but are not encoded on the heatmaps. These are pattern criteria, not numerical optimization failures. No failures, boundaries or outliers are masked. The scalar minimum-error entry is discrete and quantized; ratios should not be interpreted as continuously resolved estimates.", "", "## Boundary criteria", "", "Saved flags are independently recomputed from source fit values and library_checks.json using asc.py criteria. Tiny superscript-position letters indicate a boundary flag at either timing: K = kio at its admissible maximum, 130 s^-1; P = fitted packing vi >= vi_max-0.01 = 0.98; A = profiled amplitude at the upper endpoint 1.25 (absolute tolerance 1e-9). K and A are exact bounds; P is a near-boundary criterion. No low-bound or volume-bound flags occur in this table. Multiple letters are retained. Per-timing full flags accompany every heatmap value in substrate_values.csv.", ""]
    for flag, count in fits["flags"].value_counts().items(): lines += [f"- `{flag}`: {count} source fit rows."]
    fit = fits[(fits.tissue_id == 15) & (fits.amp_mode == "a_fixed")].set_index("protocol")
    row = pairs[(pairs.tissue_id == 15) & (pairs.amp_mode == "a_fixed")].iloc[0]
    # The example table is kept here so the figure contains only its two plots.
    lines += ["", "## Representative example", "", "Tissue 15, fixed amplitude=1, is an existing selected example, not a new search. Generating f=0.30, Di=2.0, De=1.0 and tex=10^6 ms give outward neurite rate 1000(1-f)/tex=0.0007 s^-1. This neurite rate differs in definition from MADI kio; they are not equated. The two target blocks both use the shorter-window acquisition: Delta=13 ms and Delta=30 ms (delta=6 ms for both). They are not different tissues or protocols.", "", "| Quantity | Longer-window fit | Shorter-window fit |", "|---|---:|---:|", f"| Volume (pL) | {fit.loc['CDMD', 'V']:.6f} | {fit.loc['C2', 'V']:.6f} |", f"| k_io (s^-1) | {fit.loc['CDMD', 'kio']:.0f} | {fit.loc['C2', 'kio']:.0f} |", f"| Own-fit score | {fit.loc['CDMD', 'chi2']:.6f} | {fit.loc['C2', 'chi2']:.6f} |", "", f"Volume ratio = {row.V_ratio:.6f}; exchange ratio = {row.kio_ratio:.6f}.", "", "Legend: Target = synthetic shorter-window signal; Shorter fit = independently fitted shorter-window minimum-error entry; Frozen longer fit = longer-window entry and amplitude transferred unchanged to the shorter-window acquisition.", "", "Frozen longer-to-shorter prediction score is 50.130919, excess 43.902894. Entry index and amplitude stay fixed; source and target libraries use corresponding entries. No example boundary flags occur in fixed-amplitude mode. Profiled tissue 15's longer-window fit reaches amplitude 1.25; that bound is shown in both heatmaps, but the example uses fixed amplitude.", "", "Signal curves are reconstructed exactly as prediction = saved synthetic signal - sigma_m x saved residual, using primary_fits.csv and transfer_residuals.csv. Scores are independently reconstructed from squared per-shell residuals and checked against the saved summary. Lines connect sampled shells; they are not new continuous forward-model curves. Frozen transfer uses the source entry and amplitude with no target fit. The score is a tolerance-scaled squared-residual sum with sigma_m=0.010934, not a calibrated chi-square statistic.", "", "b (s/mm^2): Delta=13 ms block 1500, 2400, 3450, 4750, 6000; Delta=30 ms block 2300, 4250, 6750, 9850.", "", "## Source provenance", "", "Source interpretation was checked against REPORT.md; config.json; asc.py; analysis/cdmd_cohort/nexi_comparison/nexi_model.py. The plotting script reads config.json, tables/primary_fits.csv, primary_pairs.csv, synthetic_signals.csv, transfer_residuals.csv and library_checks.json. The generating model uses rectangular finite PGSE pulses with an exact constant-q gap and a fourth-order Magnus pulse integrator. No model code was imported or changed by the plotting script.", ""]
    (HERE / "substrate_plot_notes.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    fits, paired, archived = read_checked()
    heatmap(paired, "V_ratio", "figure02_volume_ratio")
    heatmap(paired, "kio_ratio", "figure03_exchange_ratio")
    example(fits, archived)
    pd.DataFrame(VALUES).to_csv(HERE / "substrate_values.csv", index=False)
    notes(fits, paired)
    print("Saved three figure pairs and audited values/notes; no refit.")


if __name__ == "__main__":
    main()
