"""Version 2 of the cortical decay figures (Haiku 5.5 FIG2 pass, 16 Nov 2026).

Reads only the original folder's CSVs (read-only) and the refined libraries in analysis/post_abstract_strategy/work.
No Monte Carlo, no 4D image reads, no SMEX refits.  Run from the repository root:
    PYTHONUTF8=1 python analysis/post_abstract_strategy/cortical_decay_figures_v2/make_figures_v2.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402

HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
ORIG = STRAT / "cortical_decay_figures"
WORK = STRAT / "work"
sys.dont_write_bytecode = True
sys.path.insert(0, str(STRAT / "probes"))
import pas  # noqa: E402

SIGMA = pas.SIGMA_M
DS = {"CDMD": "CDMD sub-002", "C2": "Connectome 2.0 sub-01"}
OTHER = {"CDMD": "C2", "C2": "CDMD"}
LABEL = {"CDMD": "CDMD sub-002 · anatomical cortex", "C2": "Connectome 2.0 sub-01 · cortex-like voxels"}
COL = {"CDMD": "#14689f", "C2": "#a64b22"}
INK, MUTED, GRID = "#192b3b", "#496173", "#e5ecf0"
MODEL_COL = {"M1": "#14689f", "M2": "#778b9b", "M3": "#137864"}
MODEL_NAME = {"M1": "Cell library (M1)", "M2": "Cell + non-exchanging stick (M2)", "M3": "SMEX (M3)"}

# ---------------------------------------------------------------- inputs (read-only)
sig = pd.read_csv(ORIG / "shell_signals_and_residuals.csv")
fits = pd.read_csv(ORIG / "fit_parameters.csv")
scores = pd.read_csv(ORIG / "model_scores.csv")
rows = {k: sig[sig["dataset"] == v].reset_index(drop=True) for k, v in DS.items()}
for k in DS:
    assert len(rows[k]) == 9
m1 = {k: fits[(fits.dataset == v) & (fits.model == "M1")].iloc[0] for k, v in DS.items()}
entry = {k: int(m1[k]["entry_index"]) for k in DS}
LIB = {"CDMD": pas.Lib(WORK / "lib_d8_D19-49_allb_rhoV2x.npz"),   # delta 8 ms, Delta 19/49
       "C2": pas.Lib(WORK / "lib_d6_D13-30_allb_rhoV2x.npz")}     # delta 6 ms, Delta 13/30
assert np.allclose(LIB["CDMD"].pD, [19, 49]) and np.allclose(LIB["C2"].pD, [13, 30])
A, B = LIB["CDMD"], LIB["C2"]
assert A.N == B.N and all(np.allclose(getattr(A, a), getattr(B, a)) for a in ("kio", "rho", "V", "vi")), \
    "library grids differ: cross-protocol lookup by entry index is invalid"


def shells(k):
    return [(float(d), float(b)) for d, b in zip(rows[k].Delta_ms, rows[k].b_s_per_mm2)]


def short_long(k):
    d = rows[k].Delta_ms
    return float(d.min()), float(d.max())


def block(k, delta):
    return rows[k][rows[k].Delta_ms == delta]


def cell_curve(lib, i, delta, bgrid):
    """Cell-library signal for entry i at a protocol with diffusion time delta, PCHIP in b (same as the original)."""
    p = int(np.argmin(np.abs(lib.pD - delta)))
    assert abs(lib.pD[p] - delta) < 0.6
    return np.exp(lib.itp[p](np.asarray(bgrid, float)))[i]


def chi2_all(lib, shl, m):
    L = lib.signals(shl)
    return (((m[None, :] - L) / SIGMA) ** 2).sum(1)


# ---------------------------------------------------------------- checks against the original numbers
for k in DS:
    r = rows[k]
    own = np.array([cell_curve(LIB[k], entry[k], d, [b])[0] for d, b in shells(k)])
    tr = np.array([cell_curve(LIB[k], entry[OTHER[k]], d, [b])[0] for d, b in shells(k)])
    np.testing.assert_allclose(own, r.M1_separate_signal, atol=1e-8)
    np.testing.assert_allclose(tr, r.M1_transfer_signal, atol=1e-8)
    c = chi2_all(LIB[k], shells(k), r.observed.values)
    print(f"[check] {k}: chi2 at fitted entry {c[entry[k]]:.4f} (fit_parameters {m1[k]['chi2']:.4f}); "
          f"library minimum {c.min():.4f} at entry {int(c.argmin())}")
print("[check] cell curves reproduce the original CSV signals at all 36 shell predictions")

# ---------------------------------------------------------------- derived numbers (new, computed here)
ratio_rows = []
for k in DS:
    sD, lD = short_long(k)
    rs, rl = block(k, sD), block(k, lD)
    interp = PchipInterpolator(rs.b_s_per_mm2.values, np.log(rs.observed.values))
    for b in (2300.0, 4250.0):
        obs_long = float(rl.observed.values[rl.b_s_per_mm2.values == b][0])
        ratio_rows.append(dict(timings=DS[k], b_s_per_mm2=b, source="observed (interpolated short shells)",
                               ratio_long_over_short=obs_long / float(np.exp(interp(b)))))
        for src, name in ((k, "own cell entry"), (OTHER[k], "other subject's cell entry")):
            pl = cell_curve(LIB[k], entry[src], lD, [b])[0]
            ps = cell_curve(LIB[k], entry[src], sD, [b])[0]
            ratio_rows.append(dict(timings=DS[k], b_s_per_mm2=b, source=f"predicted: {name}",
                                   ratio_long_over_short=pl / ps))
ratios = pd.DataFrame(ratio_rows)
ratios.to_csv(HERE / "derived_timing_ratios.csv", index=False)
print(ratios.round(4).to_string(index=False))

LIBFILE = {"CDMD": "lib_d8_D19-49_allb_rhoV2x.npz", "C2": "lib_d6_D13-30_allb_rhoV2x.npz"}
profile_rows = []
for k in DS:
    z = np.load(WORK / LIBFILE[k])
    ok = (~z["is_free_water"]) & (z["vis"] >= 0.40) & (z["vis"] <= 0.99)   # same filter as pas.Lib
    nomV = z["nominal_Vs"][ok]
    assert len(nomV) == LIB[k].N
    chi = chi2_all(LIB[k], shells(k), rows[k].observed.values.astype(float))
    df = pd.DataFrame({"V_nominal_pL": nomV, "chi2": chi}).groupby("V_nominal_pL", as_index=False)["chi2"].min()
    df.insert(0, "dataset", DS[k])
    df["delta_chi2_vs_min"] = df["chi2"] - df["chi2"].min()
    df["within_min_plus_3.84"] = df["delta_chi2_vs_min"] <= 3.84
    profile_rows.append(df)
profile = pd.concat(profile_rows)
profile.to_csv(HERE / "derived_v_profile.csv", index=False)
print("[profile] nodes per dataset:", profile.groupby("dataset").size().to_dict())

# ---------------------------------------------------------------- style
plt.rcParams.update({
    "font.family": ["DejaVu Sans"], "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": "#b6c4ce", "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.labelsize": 9.5, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False, "legend.fontsize": 8.5,
    "savefig.facecolor": "white",
})
B_LABEL = r"$b$ ($10^3$ s/mm$^2$)"
RATIO_LABEL = "Connectome 2.0 ÷ CDMD"


def heading(fig, title, sub):
    fig.text(0.085, 0.975, title, fontsize=11.5, weight="bold", va="top", color=INK)
    fig.text(0.085, 0.93, sub, fontsize=8.4, color=MUTED, va="top")


def b_axis(ax, labelled=True):
    ax.set_xlim(1.0, 10.3)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    if labelled:
        ax.set_xlabel(B_LABEL)


def log_signal(ax, lo=0.0075, hi=0.4):
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ticks = [t for t in (0.01, 0.02, 0.04, 0.08, 0.16, 0.32) if t >= lo]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, lw=0.8)


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=300)
    fig.savefig(HERE / f"{name}.pdf")
    plt.close(fig)
    print("saved", name)


# residual scale shared by figures 02 and 03
all_res = []
for col in sig.columns:
    if col.endswith("_residual_sigma_m") and ("separate" in col or "transfer" in col):
        all_res.extend(sig[col].values)
RES_MAX = float(np.max(np.abs(all_res)))
RES_LIM = float(np.ceil(RES_MAX)) + 0.5
sep_max = max(abs(sig[c]).max() for c in sig.columns if c.endswith("_separate_residual_sigma_m"))
tr_max = max(abs(sig[c]).max() for c in sig.columns if c.endswith("_transfer_residual_sigma_m"))

# ---------------------------------------------------------------- figure 01: observed signals, matched b
def fig01():
    fig = plt.figure(figsize=(9.7, 6.5))
    gs = fig.add_gridspec(2, 2, height_ratios=(2.3, 1), left=0.085, right=0.975, top=0.80, bottom=0.13,
                          hspace=0.22, wspace=0.14)
    top = [fig.add_subplot(gs[0, j]) for j in (0, 1)]
    bot = [fig.add_subplot(gs[1, j]) for j in (0, 1)]
    titles = ("Short Δ: 19 ms (CDMD) and 13 ms (Connectome 2.0)", "Long Δ: 49 ms (CDMD) and 30 ms (Connectome 2.0)")
    all_ratio = []
    for j in (0, 1):
        ax, axr = top[j], bot[j]
        ax.set_title(titles[j], loc="left", pad=8)
        for k in DS:
            d = short_long(k)[j]
            r = block(k, d)
            ax.plot(r.b_s_per_mm2 / 1000, r.observed, color=COL[k], lw=1.6, ls="-",
                    marker="o" if j == 0 else "s", ms=5.5, mec="white", mew=0.6,
                    label=f"{DS[k]}: Δ = {d:g} ms, δ = {r.pulse_ms.iloc[0]:g} ms")
        log_signal(ax)
        b_axis(ax, labelled=False)
        ax.tick_params(labelbottom=False)
        if j == 0:
            ax.set_ylabel(r"Normalised signal $S/S_0$ (log)")
        else:
            ax.tick_params(labelleft=False)
        ax.legend(loc="lower left", fontsize=8)
        rc, rd = block("C2", short_long("C2")[j]), block("CDMD", short_long("CDMD")[j])
        assert np.array_equal(rc.b_s_per_mm2.values, rd.b_s_per_mm2.values)
        ratio = rc.observed.values / rd.observed.values
        all_ratio.append(ratio)
        axr.axhline(1, color="#758d9d", lw=0.9)
        axr.plot(rd.b_s_per_mm2 / 1000, ratio, color=INK, marker="o" if j == 0 else "s", ms=5, ls="-", lw=1.2,
                 mec="white", mew=0.5)
        axr.set_ylim(0.4, 1.15)
        axr.set_yticks([0.5, 0.75, 1.0])
        b_axis(axr)
        if j == 0:
            axr.set_ylabel(RATIO_LABEL)
        else:
            axr.tick_params(labelleft=False)
    s, l = all_ratio
    short_lo, short_hi = s.min(), s.max()
    title = (f"At matched b, Connectome 2.0 ÷ CDMD is {short_lo:.2f}-{short_hi:.2f} at short Δ, "
             f"{l[-1]:.2f} at b = 9850")
    heading(fig, title,
            "Shell medians, S/S₀. The datasets differ in subject, timing, pulse width, TE and ROI, so this gap "
            "is not a diffusion-time effect alone.")
    save(fig, "01_matched_decay_v2")
    return dict(short_ratio=(float(short_lo), float(short_hi)), long_ratio_9850=float(l[-1]))


# ---------------------------------------------------------------- figures 02 and 03: separate and transferred fits
def fits_figure(transfer):
    prefix = "transfer" if transfer else "separate"
    fig, axes = plt.subplots(2, 2, figsize=(9.7, 6.8), sharex="col", gridspec_kw={"height_ratios": (2.2, 1)})
    fig.subplots_adjust(left=0.1, right=0.975, bottom=0.165, top=0.8, hspace=0.12, wspace=0.14)
    for j, k in enumerate(("CDMD", "C2")):
        top, bot = axes[0, j], axes[1, j]
        src = OTHER[k] if transfer else k
        p = m1[src]
        sD, lD = short_long(k)
        top.set_title(LABEL[k], loc="left", pad=8)
        for d in (sD, lD):
            r = block(k, d)
            x = r.b_s_per_mm2.values
            mk = "o" if d == sD else "s"
            bd = np.linspace(x.min(), x.max(), 160)
            top.plot(bd / 1000, cell_curve(LIB[k], entry[src], d, bd), color=COL[k], lw=1.8)
            if not transfer:
                top.vlines(x / 1000, r.cell_q025, r.cell_q975, color=COL[k], alpha=0.28, lw=5, zorder=1)
            top.plot(x / 1000, r[f"M3_{prefix}_signal"], color=INK, ls="--", lw=1.3)
            top.plot(x / 1000, r.observed, ls="none", marker=mk, ms=5.5, color=COL[k], mec="white", mew=0.6, zorder=5)
            bot.plot(x / 1000, r[f"M1_{prefix}_residual_sigma_m"], color=COL[k], lw=1.2, marker=mk, ms=3.8,
                     mec="white", mew=0.4)
            bot.plot(x / 1000, r[f"M3_{prefix}_residual_sigma_m"], color=INK, ls="--", lw=1.0, marker=mk, ms=3.2,
                     mfc="white", mec=INK, mew=0.7)
        log_signal(top, lo=0.0075, hi=0.4)
        top.tick_params(labelbottom=False)
        bot.set_ylim(-RES_LIM, RES_LIM)
        bot.yaxis.set_major_locator(MultipleLocator(1))
        bot.axhline(0, color="#758d9d", lw=0.9)
        b_axis(bot)
        bot.set_xlabel(B_LABEL)
        note = (f"Source: {DS[src]} cell entry\n" if transfer else "Cell entry (this subject)\n") + \
               (f"k$_{{io}}$ = {p['k_io_per_s']:g} s$^{{-1}}$, V = {p['V_pL']:.3f} pL, "
                f"ρ = {p['rho_million_per_uL']:.3f}×10$^6$/µL")
        top.text(0.975, 0.04, note, transform=top.transAxes, ha="right", va="bottom", color=MUTED,
                 fontsize=7.8, linespacing=1.4)
        if j == 1:
            top.tick_params(labelleft=False)
            bot.tick_params(labelleft=False)
        else:
            top.set_ylabel(r"Normalised signal $S/S_0$ (log)")
            bot.set_ylabel(r"$(S_{\rm obs}-S_{\rm model})/\sigma_m$")
    handles = [Line2D([], [], ls="none", marker="o", color=INK, ms=5.5, label="Observed short Δ"),
               Line2D([], [], ls="none", marker="s", color=INK, ms=5.5, label="Observed long Δ"),
               Line2D([], [], color=INK, lw=1.8, label="Cell library (solid)"),
               Line2D([], [], color=INK, ls="--", lw=1.3, label="SMEX (dashed)")]
    if not transfer:
        handles.append(Patch(color=INK, alpha=0.28, label="95% cell interval"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.005), ncol=len(handles),
               columnspacing=1.0, handlelength=2.0, fontsize=8.2)
    if transfer:
        heading(fig, f"Transferred fits miss the other subject's shells by up to {tr_max:.1f} σₘ",
                "Each fit comes from the other subject, evaluated at this subject's timings, parameters fixed. "
                "Lower panels: residuals in σₘ.")
        save(fig, "03_transfer_predictions_v2")
    else:
        heading(fig, f"Separate fits: residuals stay within {sep_max:.1f} σₘ for both models",
                "One parameter set per subject, both diffusion times fitted together. Lower panels: residuals in σₘ units.")
        save(fig, "02_separate_fits_v2")


# ---------------------------------------------------------------- figure 04: model comparison per shell
def fig04():
    groups = ["Separate", "Joint", "CDMD to C2", "C2 to CDMD"]
    n_shell = np.array([18, 18, 9, 9])
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 5.0), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.975, bottom=0.3, top=0.78, wspace=0.12)
    for ax, sel, title in zip(axes, ("Cortex comparison", "Archived whole-brain comparison"),
                              ("Cortical ROI / cortex-like subset", "Archived whole-brain classes")):
        t = scores[scores["voxel_selection"] == sel].set_index("evaluation").loc[groups]
        ax.set_title(title, loc="left", pad=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for i, m in enumerate(("M1", "M2", "M3")):
            vals = t[m].values / n_shell
            xs = np.arange(4) + (i - 1) * 0.25
            ax.bar(xs, vals, width=0.23, color=MODEL_COL[m], label=MODEL_NAME[m])
            for xx, v in zip(xs, vals):
                ax.text(xx, v + 0.07, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.axhline(1, color=INK, lw=0.9, ls=":")
        ax.set_xticks(np.arange(4), ["Separate\n18 shells", "Joint\n18 shells", "CDMD → C2\n9 shells",
                                      "C2 → CDMD\n9 shells"], fontsize=8)
        ax.set_ylim(0, 5.3)
    axes[0].set_ylabel(r"$\chi^2$ per shell (1 = residual of one $\sigma_m$)")
    axes[0].text(-0.42, 1.07, "1 σₘ", fontsize=7.5, color=INK, ha="left")
    handles = [Patch(color=MODEL_COL[m], label=MODEL_NAME[m]) for m in ("M1", "M2", "M3")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.02), ncol=3, columnspacing=2,
               handlelength=1.2)
    heading(fig, "SMEX transfers best on whole-brain classes; on the cortex ROI the gain is small",
            "Chi-squared per shell: cortex transfer 2.61 to 2.29 and 2.95 to 2.70 (M1 to M3); archived whole-brain "
            "transfer 4.36 to 0.51 and 1.97 to 0.60.")
    fig.text(0.085, 0.2, "M2 equals M1 for separate and transfer scores because its fitted stick fraction is 0.\n"
             "M1 selects a discrete library entry; M3 fits four continuous parameters, so raw χ² is not a "
             "like-for-like complexity comparison.", fontsize=7.6, color=MUTED, va="top")
    save(fig, "04_model_comparison_v2")


# ---------------------------------------------------------------- new figure 05: signal across the four diffusion times
def fig05():
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 5.4), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.975, bottom=0.26, top=0.8, wspace=0.1)
    bd = np.linspace(1500, 9850, 220)
    for ax, src in zip(axes, ("CDMD", "C2")):
        for P in ("CDMD", "C2"):
            lib = LIB[P]
            sD, lD = short_long(P)
            for d, ls in ((sD, "-"), (lD, "--")):
                ax.plot(bd / 1000, cell_curve(lib, entry[src], d, bd), color=COL[P], ls=ls, lw=1.8)
        for k in DS:
            sD, lD = short_long(k)
            for d, mk in ((sD, "o"), (lD, "s")):
                r = block(k, d)
                ax.plot(r.b_s_per_mm2 / 1000, r.observed, ls="none", marker=mk, ms=5.2, color=COL[k],
                        mec="white", mew=0.6, zorder=5)
        ax.set_title(f"Cell entry fitted to {DS[src]}", loc="left", pad=8)
        log_signal(ax, lo=0.008, hi=0.4)
        b_axis(ax)
        ax.set_xlim(1.0, 10.3)
    axes[0].set_ylabel(r"Normalised signal $S/S_0$ (log)")
    handles = [Line2D([], [], color=COL["CDMD"], lw=1.8, label="CDMD timings (δ = 8 ms): Δ = 19 ms"),
               Line2D([], [], color=COL["CDMD"], lw=1.8, ls="--", label="CDMD timings: Δ = 49 ms"),
               Line2D([], [], color=COL["C2"], lw=1.8, label="Connectome 2.0 timings (δ = 6 ms): Δ = 13 ms"),
               Line2D([], [], color=COL["C2"], lw=1.8, ls="--", label="Connectome 2.0 timings: Δ = 30 ms"),
               Line2D([], [], ls="none", marker="o", color=INK, ms=5, label="Observed, short Δ"),
               Line2D([], [], ls="none", marker="s", color=INK, ms=5, label="Observed, long Δ")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.0), ncol=3, columnspacing=1.4,
               handlelength=2.2, fontsize=7.8)
    tr = ratios[ratios.source == "predicted: other subject's cell entry"]
    rise = tr[tr.timings == DS["C2"]].ratio_long_over_short.values
    fall = ratios[ratios.source == "observed (interpolated short shells)"]
    obs_c2 = fall[fall.timings == DS["C2"]].ratio_long_over_short.values
    heading(fig, f"CDMD-fitted cell: S(30)/S(13) = {rise.min():.2f}-{rise.max():.2f} at Connectome timings; "
            f"data {obs_c2.min():.2f}-{obs_c2.max():.2f}",
            "Lines: cell prediction at each protocol's timings (solid short Δ, dashed long Δ). "
            "Points: observed shell medians, coloured by dataset.")
    save(fig, "05_signal_vs_diffusion_time")


# ---------------------------------------------------------------- new figure 06: chi-squared profile over cell volume
def runs(v, mask):
    """Contiguous runs of True in mask, as (V_low, V_high) pairs on the nominal grid."""
    out, start = [], None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        if (not flag or i == len(mask) - 1) and start is not None:
            end = i if flag else i - 1
            out.append((float(v[start]), float(v[end])))
            start = None
    return out


def fig06():
    fig, ax = plt.subplots(figsize=(9.7, 4.9))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.25, top=0.8)
    minima, ranges = {}, {}
    for k in DS:
        pr = profile[profile["dataset"] == DS[k]].sort_values("V_nominal_pL")
        v, c = pr.V_nominal_pL.values, pr.chi2.values
        ax.plot(v, c, color=COL[k], lw=1.1, marker="o", ms=3, mec="none", label=f"{DS[k]} data, own timings")
        i = int(c.argmin())
        minima[k] = (float(v[i]), float(c[i]))
        ax.plot(v[i], c[i], marker="o", ms=8, color=COL[k], mec="white", mew=1, zorder=5)
        ax.annotate(f"{v[i]:.3f} pL", (v[i], c[i]), xytext=(8, -12 if k == "CDMD" else -14),
                    textcoords="offset points", color=COL[k], fontsize=8.5)
        thr = c.min() + 3.84
        ax.axhline(thr, color=COL[k], ls="--", lw=1)
        ranges[k] = runs(v, c <= thr)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.035, 110)
    ax.set_ylim(0.8, 300)
    ax.set_xticks([0.05, 0.1, 0.2, 0.4, 0.8, 2, 5, 10, 20, 50, 100],
                  ["0.05", "0.1", "0.2", "0.4", "0.8", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.grid(axis="both", color=GRID, lw=0.8)
    ax.set_xlabel("Cell volume V (pL), nominal grid node, log scale")
    ax.set_ylabel(r"Best $\chi^2$ at this V (sum over 9 shells, $\sigma_m$ units)")
    handles = [Line2D([], [], color=COL["CDMD"], marker="o", ms=3, lw=1.1, label="CDMD sub-002 data, own timings"),
               Line2D([], [], color=COL["C2"], marker="o", ms=3, lw=1.1, label="Connectome 2.0 sub-01 data, own timings"),
               Line2D([], [], color=INK, ls="--", lw=1, label="min χ² + 3.84 (per dataset, colour matched)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.0), ncol=3, columnspacing=1.2,
               handlelength=2.0, fontsize=8)
    cd, c2 = ranges["CDMD"], ranges["C2"]
    fmt = lambda rs: "; ".join(f"{a:.3g}-{b:.3g}" for a, b in rs)
    heading(fig, f"Two wells: best V 0.815 pL (CDMD) and 0.402 pL (Connectome 2.0)",
            f"Lowest χ² per nominal V node over all (k$_{{io}}$, ρ). V inside min+3.84: CDMD {fmt(cd)} pL; "
            f"Connectome 2.0 {fmt(c2)} pL.")
    save(fig, "06_cell_volume_profile")
    return minima, ranges


if __name__ == "__main__":
    s1 = fig01()
    fits_figure(transfer=False)
    fits_figure(transfer=True)
    fig04()
    fig05()
    minima, ranges = fig06()
    print("[numbers]", s1, minima, ranges)
    print("[numbers] separate max |res| sigma", round(sep_max, 3), "transfer max |res|", round(tr_max, 3))
