#!/usr/bin/env python
"""Figures 1-3 for the alternative-substrate comparison (plotting only).

Reads only CSV/JSON tables (plus the human window-test signal CSV). No fitting function is called.
Every plotted summary (medians, percentiles, counts, fractions, chi-squared sums) is recomputed here from
row-level tables. Writes figures/*.{png,pdf}, figures/figure_values.csv and logs/make_figures.log.

Run from repo root:
    PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/make_figures.py
"""
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TABLES = HERE / "tables"
FIGS = HERE / "figures"
LOGS = HERE / "logs"
HUMAN_SIG = REPO / "analysis/post_abstract_strategy/work/window_test_signals.csv"

# Constants mirrored from config.json (same values asc.py derives; asc.py itself is not imported so that
# no fitting code runs on import).
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
B_SHORT = [float(b) for b in CFG["b_short_s_mm2"]]
B_LONG = [float(b) for b in CFG["b_long_s_mm2"]]
B_ALL = np.array(B_SHORT + B_LONG)
SHELL_LABELS = [f"short b{int(b)}" for b in B_SHORT] + [f"long b{int(b)}" for b in B_LONG]
SIG = float(CFG["madi"]["sigma_m"])
THR = CFG["declared_thresholds"]
HLO, HHI = THR["human_V_ratio_range"]
GATE_V = THR["V_ratio_gate"]
GATE_K = THR["kio_ratio_gate"]
KIO_SUB = THR["substantial_kio_s"]
POOR = THR["poor_transfer_excess_chi2"]
DELTA = {p: (CFG["protocols"][p]["Delta_short_ms"], CFG["protocols"][p]["Delta_long_ms"])
         for p in ("CDMD", "C2")}
SUBJ = ["C2 sub-02", "C2 sub-03"]
NOISE_T = [36, 37, 38, 39, 1, 69]

C = dict(fix="#2a78d6", prof="#eb6834", cdmd="#6250d6", c2="#1baf7a", hum="#0b0b0b",
         band="#d9d9d6", grey="#9a9a9a")
TEX = [10.0, 30.0, 70.0, 1e6]
TEX_LAB = ["10 ms", "30 ms", "70 ms", "≈ no exchange\n(10⁶ ms)"]
TEX_SHORT = ["10 ms", "30 ms", "70 ms", "no exch. (10⁶ ms)"]
RAMP = ["#9ec5f4", "#5b9ee8", "#2a78d6", "#0d3d78"]
HATCH_FILL = [("#2a78d6", ""), ("#1baf7a", "//"), ("#eda100", ".."), ("#e87ba4", "xx")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.6, "axes.labelcolor": "#222222",
    "text.color": "#222222", "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42, "axes.unicode_minus": True,
})

LOG = []
VALS = []


def log(msg):
    print(msg)
    LOG.append(msg)


def rec(fig, panel, series, x, value):
    VALS.append(dict(figure=fig, panel=panel, series=series, x=str(x), value=float(value)))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9a9a9a")
        ax.spines[s].set_linewidth(0.6)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.6, colors="#444444", labelsize=8)


def panel_label(ax, letter, text):
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points",
                ha="left", va="bottom", fontsize=10, fontweight="bold")
    ax.annotate(text, xy=(0, 1), xycoords="axes fraction", xytext=(15, 5), textcoords="offset points",
                ha="left", va="bottom", fontsize=9)


def jit(tid, width=0.07):
    """Deterministic jitter from tissue id (no random numbers)."""
    return (((int(tid) * 37) % 17) / 16.0 - 0.5) * width


def pts(ax, x, y, color, marker, filled, z=3, size=24):
    ax.scatter(np.asarray(x, float), np.asarray(y, float), s=size, marker=marker,
               facecolors=color if filled else "white", edgecolors=color, linewidths=0.9, zorder=z)


def tex_group(t):
    for i, x in enumerate(TEX):
        if np.isclose(t, x, rtol=1e-9):
            return i
    raise ValueError(f"unexpected tex value {t}")


def fmt_f(f):
    return f"{f:.2f}".replace("0.", ".", 1)


def tex_txt(t):
    return "≈no ex." if t >= 1e6 else f"{int(round(t))}"


def tissue_tick(r):
    return f"f {fmt_f(r.f)}\nDi {r.Di:.1f} De {r.De:.1f}\ntex {tex_txt(r.tex)}"


def save(fig, stem):
    fig.savefig(FIGS / f"{stem}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(FIGS / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"saved figures/{stem}.png and .pdf")


# ------------------------------------------------------------------ load tables
pp = pd.read_csv(TABLES / "primary_pairs.csv")
hr = pd.read_csv(TABLES / "human_reference.csv")
nr = pd.read_csv(TABLES / "noise_realizations.csv")
pc = pd.read_csv(TABLES / "positive_controls.csv")
pf = pd.read_csv(TABLES / "primary_fits.csv")
tr = pd.read_csv(TABLES / "transfer_residuals.csv")
htr = pd.read_csv(TABLES / "human_transfer_residuals.csv")
sy = pd.read_csv(TABLES / "synthetic_signals.csv")
hs = pd.read_csv(HUMAN_SIG, index_col=0)
hs.index = [" ".join(str(s).split()[::-1]) for s in hs.index]  # "b1500 short" -> "short b1500"

log("Loaded tables: primary_pairs %s, human_reference %s, noise_realizations %s, positive_controls %s, "
    "primary_fits %s, transfer_residuals %s, human_transfer_residuals %s, synthetic_signals %s, "
    "window_test_signals %s" % (pp.shape, hr.shape, nr.shape, pc.shape, pf.shape, tr.shape, htr.shape,
                                sy.shape, hs.shape))
log(f"primary_pairs columns used: V_ratio, kio_CDMD, kio_C2, kio_ratio, postV_ratio, excess_tr_CDMDtoC2, "
    f"r_ie_s, tex, f, Di, De")
assert len(pp) == 144 and pp.tissue_id.nunique() == 72, "primary_pairs shape"
pp["tg"] = pp.tex.map(tex_group)
nr["tg"] = nr.tex.map(tex_group)
assert set(SHELL_LABELS) <= set(sy.columns), "synthetic_signals shell columns"
assert set(f"res[{s}]" for s in SHELL_LABELS) <= set(pf.columns), "primary_fits residual columns"
for c in SHELL_LABELS:
    assert c in hs.index, f"human signal shell {c} missing"
log("Row-count checks passed: 144 primary rows, 72 tissues, 4 tex groups.")
for mode in ("a_fixed", "a_profiled"):
    log(f"  {mode}: tissues per tex group = {pp[pp.amp_mode == mode].groupby('tg').size().tolist()}")

fx = pp[pp.amp_mode == "a_fixed"].set_index("tissue_id").sort_index()
pr = pp[pp.amp_mode == "a_profiled"].set_index("tissue_id").sort_index()
assert fx.index.equals(pr.index)

HUM = {"CDMD": hs.loc[SHELL_LABELS, "CDMD mag 2nd-moment"].values.astype(float),
       "C2": hs.loc[SHELL_LABELS, "C2 sub-02 mag 2nd-moment"].values.astype(float)}


def syn(tid, prot):
    r = sy[(sy.tissue_id == tid) & (sy.protocol == prot)]
    assert len(r) == 1, (tid, prot)
    return r[SHELL_LABELS].values[0].astype(float)


def own_res(tid, prot, amp):
    r = pf[(pf.tissue_id == tid) & (pf.protocol == prot) & (pf.amp_mode == amp)]
    assert len(r) == 1, (tid, prot, amp)
    return r[[f"res[{s}]" for s in SHELL_LABELS]].values[0].astype(float)


def trans_res(tid, amp, direction):
    r = tr[(tr.tissue_id == tid) & (tr.amp_mode == amp) & (tr.direction == direction)].set_index("shell")
    return np.array([r.loc[s, "resid_sigma_m"] for s in SHELL_LABELS], float)


def human_res(sub, amp, direction):
    r = htr[(htr.c2_subject == sub) & (htr.amp_mode == amp) & (htr.direction == direction)].set_index("shell")
    return np.array([r.loc[s, "resid_sigma_m"] for s in SHELL_LABELS], float)


def pct(x, q):
    return float(np.percentile(np.asarray(x, float), q))


# ------------------------------------------------------------------ FIGURE 1
def figure1():
    F = "fig1"
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.subplots_adjust(left=0.055, right=0.99, top=0.9, bottom=0.27, wspace=0.27)

    # ---- A volume ratio
    style(a)
    a.axhspan(HLO, HHI, color=C["band"], alpha=0.6, lw=0, zorder=0)
    a.axhline(1.0, color="#555555", lw=0.7, zorder=1)
    a.axhline(GATE_V, color="#777777", lw=0.9, ls="--", zorder=1)
    a.text(-0.55, 1.005, "no shift", fontsize=7.5, va="bottom", color="#444444")
    a.text(3.5, GATE_V + 0.01, "pre-registered\ngate 0.65", fontsize=7.5, va="bottom", color="#444444")
    ticks, tlabs = [], []
    for g in range(4):
        s = pp[pp.tg == g]
        for mode, dx, mk, col in [("a_fixed", -0.19, "o", C["fix"]), ("a_profiled", 0.19, "^", C["prof"])]:
            q = s[s.amp_mode == mode]
            x = g + dx + q.tissue_id.map(jit).values
            pts(a, x, q.V_ratio.values, col, mk, True)
            for tid, v in zip(q.tissue_id.values, q.V_ratio.values):
                rec(F, "A", f"V_ratio {mode} | {TEX_SHORT[g]}", tid, v)
        nf = int(((s.amp_mode == "a_fixed") & s.V_ratio.between(HLO, HHI)).sum())
        npf = int(((s.amp_mode == "a_profiled") & s.V_ratio.between(HLO, HHI)).sum())
        n = int((s.amp_mode == "a_fixed").sum())
        rec(F, "A", f"n in human range fixed | {TEX_SHORT[g]}", g, nf)
        rec(F, "A", f"n in human range profiled | {TEX_SHORT[g]}", g, npf)
        log(f"Fig1 A: {TEX_SHORT[g]}: n in human range fixed {nf}/{n}, profiled {npf}/{n}")
        ticks.append(g)
        tlabs.append(f"{TEX_LAB[g]}\nn in range:\nfixed {nf}/{n}\nprofiled {npf}/{n}")
    h = hr.reset_index(drop=True)
    for mode, dx, filled in [("a_fixed", -0.19, True), ("a_profiled", 0.19, False)]:
        for si, sub in enumerate(SUBJ):
            r = h[(h.amp_mode == mode) & (h.c2_subject == sub)].iloc[0]
            pts(a, 4 + dx + (-0.05 if si == 0 else 0.05), r.V_ratio, C["hum"], "D", filled, z=4, size=30)
            rec(F, "A", f"human V_ratio {mode}", sub, r.V_ratio)
    ticks.append(4)
    tlabs.append("human\n(2 subjects)")
    a.set_xticks(ticks)
    a.set_xticklabels(tlabs, fontsize=7.5)
    a.set_xlim(-0.6, 4.6)
    a.set_ylim(0.3, 1.8)
    a.set_ylabel("Fitted volume ratio V(C2)/V(CDMD)")
    panel_label(a, "A", "Fitted volume ratio, C2 / CDMD")

    # ---- B kio
    style(b)
    tlabs = []
    for g in range(4):
        s = pp[pp.tg == g]
        for key, prot, col, dx in [("kio_CDMD", "CDMD", C["cdmd"], -0.13), ("kio_C2", "C2", C["c2"], 0.13)]:
            for mode, filled in [("a_fixed", True), ("a_profiled", False)]:
                q = s[s.amp_mode == mode]
                x = g + dx + q.tissue_id.map(jit).values
                pts(b, x, q[key].values, col, "o", filled)
                for tid, v in zip(q.tissue_id.values, q[key].values):
                    rec(F, "B", f"{key} {mode} | {TEX_SHORT[g]}", tid, v)
        lo, hi = s.r_ie_s.min(), s.r_ie_s.max()
        if g == 3:
            rng = f"≈{lo:.4f}–{hi:.4f} s⁻¹"
        elif lo >= 10:
            rng = f"{lo:.0f}–{hi:.0f} s⁻¹"
        else:
            rng = f"{lo:.1f}–{hi:.1f} s⁻¹"
        rec(F, "B", f"r_ie min s-1 | {TEX_SHORT[g]}", g, lo)
        rec(F, "B", f"r_ie max s-1 | {TEX_SHORT[g]}", g, hi)
        log(f"Fig1 B: {TEX_SHORT[g]} generating r_ie range {lo:.4f}-{hi:.4f} s-1")
        tlabs.append(f"{TEX_LAB[g]}\nr_ie\n{rng}")
    # human segments at the right edge
    for key, prot, label in [("kio_CDMD", "CDMD", "human CDMD"), ("kio_C2", "C2", "human C2")]:
        vals = sorted(set(h[key].astype(float)))
        for v in vals:
            b.plot([4.2, 4.6], [v, v], color=C["hum"], lw=2.2, solid_capstyle="butt", zorder=4)
        lo, hi = min(vals), max(vals)
        b.text(4.4, hi + 4, f"{label}\n{lo:.0f}–{hi:.0f} s⁻¹", ha="center", va="bottom", fontsize=7.5)
        rec(F, "B", f"human {key} min", label, lo)
        rec(F, "B", f"human {key} max", label, hi)
    tlabs.append("human\n(2 subjects)")
    b.set_xticks(list(range(5)))
    b.set_xticklabels(tlabs, fontsize=7.2)
    b.set_xlim(-0.6, 4.9)
    b.set_ylim(0, 135)
    b.set_ylabel("MADI k_io (s⁻¹)")
    panel_label(b, "B", "Fitted MADI k_io vs generating exchange")

    # ---- C estimator check
    style(c)
    c.grid(True, axis="both", color="#e6e6e6", linewidth=0.6)
    c.plot([0.3, 2.0], [0.3, 2.0], ls="--", color="#777777", lw=0.8, zorder=1)
    c.axvspan(HLO, HHI, color=C["band"], alpha=0.6, lw=0, zorder=0)
    c.axhspan(HLO, HHI, color=C["band"], alpha=0.6, lw=0, zorder=0)
    for mode, mk, col in [("a_fixed", "o", C["fix"]), ("a_profiled", "^", C["prof"])]:
        q = pp[pp.amp_mode == mode]
        pts(c, q.V_ratio, q.postV_ratio, col, mk, True, size=20)
        for tid, x, y in zip(q.tissue_id, q.V_ratio, q.postV_ratio):
            rec(F, "C", f"V_ratio {mode}", tid, x)
            rec(F, "C", f"postV_ratio {mode}", tid, y)
    for mode, filled in [("a_fixed", True), ("a_profiled", False)]:
        for sub in SUBJ:
            r = h[(h.amp_mode == mode) & (h.c2_subject == sub)].iloc[0]
            pts(c, [r.V_ratio], [r.postV_ratio], C["hum"], "D", filled, z=4, size=30)
            rec(F, "C", f"human V_ratio {mode}", sub, r.V_ratio)
            rec(F, "C", f"human postV_ratio {mode}", sub, r.postV_ratio)
    c.set_xlim(0.4, 1.8)
    c.set_ylim(0.4, 1.8)
    c.set_xlabel("V ratio, best library entry")
    c.set_ylabel("V ratio, posterior mean")
    panel_label(c, "C", "Estimator check: posterior-mean vs best-entry ratio")

    handles = [
        Line2D([], [], marker="o", ls="", color=C["fix"], label="a fixed (filled circle)"),
        Line2D([], [], marker="^", ls="", color=C["prof"], label="a profiled (triangle)"),
        Line2D([], [], marker="o", ls="", color=C["cdmd"], label="CDMD k_io"),
        Line2D([], [], marker="o", ls="", color=C["c2"], label="C2 k_io"),
        Line2D([], [], marker="o", ls="", mfc="white", color="#444444", label="open = a profiled (panel B)"),
        Line2D([], [], marker="D", ls="", color=C["hum"], label="human (filled = a fixed, open = a profiled)"),
        Patch(color=C["band"], alpha=0.6, label="human range 0.42–0.58 (archived variants)"),
        Line2D([], [], ls="--", color="#777777", label="pre-registered gate 0.65 / identity"),
        Line2D([], [], color="#555555", label="no shift (1.0)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01), fontsize=8)
    save(fig, "fig1_volume_exchange")


# ------------------------------------------------------------------ FIGURE 2
def select_examples():
    cand = []
    for tid in fx.index:
        if not np.isclose(fx.at[tid, "tex"], 1e6):
            continue
        ok = all(HLO <= d.at[tid, "V_ratio"] <= HHI and d.at[tid, "kio_CDMD"] >= KIO_SUB
                 and d.at[tid, "excess_tr_CDMDtoC2"] >= POOR for d in (fx, pr))
        if not ok:
            continue
        chi = sum(float(np.sum(((HUM[p] - syn(tid, p)) / SIG) ** 2)) for p in ("CDMD", "C2"))
        cand.append((chi, int(tid)))
    cand.sort()
    if not cand:
        raise RuntimeError("no tissue meets the reproduced-example rule")
    log(f"Reproduced-example rule: {len(cand)} tex=1e6 tissues pass all criteria in both amplitude modes.")
    for chi, tid in cand[:5]:
        log(f"  candidate tissue {tid}: summed chi2 vs human signals = {chi:.2f}")
    repro = cand[0][1]
    fail = int(fx["V_ratio"].idxmax())
    log(f"Reproduced example selected: tissue {repro} (lowest summed chi2 {cand[0][0]:.2f}).")
    log(f"Failed example selected: tissue {fail} (largest V ratio on grid, a_fixed = "
        f"{fx.at[fail, 'V_ratio']:.4f}).")
    rec("fig2", "selection", "reproduced tissue_id", 0, repro)
    rec("fig2", "selection", "reproduced summed chi2 vs human", repro, cand[0][0])
    rec("fig2", "selection", "failed tissue_id", 0, fail)
    return repro, fail


def figure2(repro, fail):
    F = "fig2"
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.9, bottom=0.12, hspace=0.62, wspace=0.27)

    def tissue_desc(tid):
        r = fx.loc[tid]
        t = "no exchange" if r.tex >= 1e6 else f"tex {int(r.tex)} ms"
        return f"f {r.f:.2f}, Di {r.Di:.1f}, De {r.De:.1f} µm²/ms, {t}"

    rows = [
        dict(kind="syn", tid=repro,
             label=f"Mechanism reproduced: tissue {repro} ({tissue_desc(repro)})"),
        dict(kind="syn", tid=fail,
             label=f"Mechanism fails: tissue {fail} ({tissue_desc(fail)})"),
        dict(kind="hum", tid=None,
             label="Human reference: CDMD sub-002 class median + C2 sub-02 class median "
                   "(2nd-moment corrected magnitude)"),
    ]

    # shared y-limits for columns 2 and 3 across rows
    def row_data(row):
        if row["kind"] == "syn":
            tid = row["tid"]
            y_cd, y_c2 = syn(tid, "CDMD"), syn(tid, "C2")
            res_cd, res_c2 = own_res(tid, "CDMD", "a_fixed"), own_res(tid, "C2", "a_fixed")
            tr_c2 = trans_res(tid, "a_fixed", "CDMD->C2")
            tr_cd = trans_res(tid, "a_fixed", "C2->CDMD")
        else:
            y_cd, y_c2 = HUM["CDMD"], HUM["C2"]
            res_cd = human_res("C2 sub-02", "a_fixed", "CDMD own fit")
            res_c2 = human_res("C2 sub-02", "a_fixed", "C2 own fit")
            tr_c2 = human_res("C2 sub-02", "a_fixed", "CDMD->C2")
            tr_cd = human_res("C2 sub-02", "a_fixed", "C2->CDMD")
        return dict(y_cd=y_cd, y_c2=y_c2, res_cd=res_cd, res_c2=res_c2, tr_c2=tr_c2, tr_cd=tr_cd)

    data = [row_data(r) for r in rows]
    lim2 = max(max(np.max(np.abs(d["tr_c2"])), np.max(np.abs(d["res_c2"]))) for d in data)
    lim3 = max(max(np.max(np.abs(d["tr_cd"])), np.max(np.abs(d["res_cd"]))) for d in data)
    lim2 = float(np.ceil(lim2)) + 1.0
    lim3 = float(np.ceil(lim3)) + 1.0
    log(f"Fig2 shared residual y-limits: col2 +-{lim2}, col3 +-{lim3} (sigma_m)")

    col_titles = ["Signals and own MADI fits", "Source CDMD → target C2: residual of target (σ_m)",
                  "Source C2 → target CDMD: residual of target (σ_m)"]
    letters = [["A", "B", "C"], ["D", "E", "F"], ["G", "H", "I"]]
    for r, row in enumerate(rows):
        d = data[r]
        # ---- column 1: signals
        ax = axes[r][0]
        style(ax)
        ax.set_yscale("log")
        for vals, res, col, name in [(d["y_cd"], d["res_cd"], C["cdmd"], "CDMD"),
                                     (d["y_c2"], d["res_c2"], C["c2"], "C2")]:
            pred = vals - SIG * res
            for sl, mk, ls, lab in [(slice(0, 5), "o", "-", "short"), (slice(5, 9), "s", "--", "long")]:
                ax.plot(B_ALL[sl], pred[sl], ls=ls, color=col, lw=1.1, zorder=2)
                ax.plot(B_ALL[sl], vals[sl], ls="none", marker=mk, ms=4.2, color=col, mec=col, zorder=3)
                key = f"{name} {lab}"
                for b_, v_, p_ in zip(B_ALL[sl], vals[sl], pred[sl]):
                    rec(F, letters[r][0], f"{key} data", b_, v_)
                    rec(F, letters[r][0], f"{key} own-fit prediction", b_, p_)
        ax.set_xlabel("b (s/mm²)")
        ax.set_ylabel("normalised signal (log)")
        ax.set_xlim(1000, 10500)
        panel_label(ax, letters[r][0], col_titles[0])
        if r == 0:
            hands = [Line2D([], [], color=C["cdmd"], marker="o", ls="-", label=f"CDMD Δ{DELTA['CDMD'][0]:.0f}"),
                     Line2D([], [], color=C["cdmd"], marker="s", ls="--", label=f"CDMD Δ{DELTA['CDMD'][1]:.0f}"),
                     Line2D([], [], color=C["c2"], marker="o", ls="-", label=f"C2 Δ{DELTA['C2'][0]:.0f}"),
                     Line2D([], [], color=C["c2"], marker="s", ls="--", label=f"C2 Δ{DELTA['C2'][1]:.0f}"),
                     Line2D([], [], color="#444444", ls="-", label="line = own MADI fit"),
                     Line2D([], [], color="#444444", marker="o", ls="none", label="points = data")]
            ax.legend(handles=hands, loc="lower left", fontsize=7.5, ncol=2)

        # ---- columns 2 and 3: bars
        for ci, (own, trans, own_col, tr_col, own_lab, tr_lab, lim, own_prot, src) in enumerate([
            (d["res_c2"], d["tr_c2"], "#9a9a9a", C["cdmd"], "C2 own fit", "CDMD entry → C2", lim2, "C2", "CDMD->C2"),
            (d["res_cd"], d["tr_cd"], "#9a9a9a", C["c2"], "CDMD own fit", "C2 entry → CDMD", lim3, "CDMD",
             "C2->CDMD"),
        ]):
            ax = axes[r][ci + 1]
            style(ax)
            x = np.arange(9)
            ax.bar(x - 0.2, own, 0.38, color=own_col, edgecolor="#555555", linewidth=0.3, zorder=2,
                   label=own_lab)
            ax.bar(x + 0.2, trans, 0.38, color=tr_col, edgecolor="#333333", linewidth=0.3, zorder=2,
                   label=tr_lab)
            ax.axhline(0, color="#444444", lw=0.7, zorder=3)
            ax.axvline(4.5, color="#999999", lw=0.7, ls=":", zorder=1)
            ax.set_xticks(x)
            ax.set_xticklabels([f"short\n{int(b)}" for b in B_SHORT] + [f"long\n{int(b)}" for b in B_LONG],
                               fontsize=7.5)
            ax.set_ylim(-lim, lim)
            ax.set_xlim(-0.7, 8.7)
            chi_own = float(np.sum(own ** 2))
            chi_tr = float(np.sum(trans ** 2))
            ax.text(0.02, 0.97, f"own fit χ² {chi_own:.1f} · transfer χ² {chi_tr:.1f}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=7.8)
            ax.set_ylabel("residual (σ_m)")
            tag = "human" if row["kind"] == "hum" else f"tissue {row['tid']}"
            ser_own = f"{own_prot} own fit" if row["kind"] != "hum" else f"{own_prot} own fit (human)"
            rec(F, letters[r][ci + 1], f"{tag} {ser_own} residual", "9 shells", chi_own)
            rec(F, letters[r][ci + 1], f"{tag} {src} transfer residual", "9 shells", chi_tr)
            for j, (ov, tv) in enumerate(zip(own, trans)):
                rec(F, letters[r][ci + 1], f"{tag} own fit residual", SHELL_LABELS[j], ov)
                rec(F, letters[r][ci + 1], f"{tag} {src} transfer residual", SHELL_LABELS[j], tv)
            log(f"Fig2 {letters[r][ci + 1]} {tag} {src}: own chi2 {chi_own:.3f}, transfer chi2 {chi_tr:.3f}")
            panel_label(ax, letters[r][ci + 1], col_titles[ci + 1])
            if r == 0:
                ax.legend(loc="lower right", fontsize=7.5, ncol=2, handlelength=1.2)

    for r, row in enumerate(rows):
        pos = axes[r][0].get_position()
        fig.text(0.07, pos.y1 + 0.075 if r == 0 else pos.y1 + 0.05, row["label"], fontsize=9.5,
                 fontweight="bold", ha="left", va="bottom")
    fig.text(0.99, 0.985, "Amplitude mode: a_fixed (a = 1) only", fontsize=8.5, ha="right", va="top",
             style="italic")
    rule = ("Reproduced example: among tex = 10⁶ ms tissues meeting all of V ratio in 0.42–0.58, "
            "CDMD k_io ≥ 20 s⁻¹ and CDMD→C2 transfer excess ≥ 9 in both amplitude modes, the one closest "
            "to the human signals (lowest summed χ², amplitude 1). Failed example: largest V ratio on the "
            "grid (amplitude fixed).")
    fig.text(0.01, 0.01, textwrap.fill(rule, 190), fontsize=8, ha="left", va="bottom")
    LOG.append("Figure 2 footnote: " + rule)
    save(fig, "fig2_signals_transfer")


# ------------------------------------------------------------------ FIGURE 3
def figure3():
    F = "fig3"
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.95, bottom=0.14, hspace=0.6, wspace=0.27)
    ax_a, ax_b, ax_c, ax_d, ax_e, ax_f = axs.ravel()

    tick_labels = []
    for tid in NOISE_T:
        r = fx.loc[tid]
        tick_labels.append(f"f {fmt_f(r.f)}\nDi {r.Di:.1f}\nDe {r.De:.1f}\ntex {tex_txt(r.tex)}")
    th = nr[nr.level == "thermal"]
    il = nr[nr.level == "illustrative_sigma_m"]
    assert len(th) == 1200 and len(il) == 1200

    # ---- A volume ratio noise
    style(ax_a)
    ax_a.axhspan(HLO, HHI, color=C["band"], alpha=0.6, lw=0, zorder=0)
    ax_a.axhline(GATE_V, color="#777777", lw=0.9, ls="--", zorder=1)
    for i, tid in enumerate(NOISE_T):
        for amp, base, col, mk in [("a_fixed", -0.2, C["fix"], "o"), ("a_profiled", 0.2, C["prof"], "^")]:
            for lev, dx, lw, alpha, hollow in [("thermal", 0.0, 2.0, 1.0, False),
                                               ("illustrative_sigma_m", 0.07 * np.sign(base), 0.9, 0.45, True)]:
                v = nr[(nr.level == lev) & (nr.tissue_id == tid) & (nr.amp_mode == amp)].V_ratio.values
                p05, med, p95 = pct(v, 5), pct(v, 50), pct(v, 95)
                x = i + base + dx
                ax_a.plot([x, x], [p05, p95], color=col, lw=lw, alpha=alpha, solid_capstyle="butt", zorder=2)
                ax_a.scatter([x], [med], s=26, marker=mk, facecolors="white" if hollow else col,
                             edgecolors=col, linewidths=0.9, zorder=3)
                rec(F, "A", f"V_ratio median {lev} {amp}", tid, med)
                rec(F, "A", f"V_ratio p05 {lev} {amp}", tid, p05)
                rec(F, "A", f"V_ratio p95 {lev} {amp}", tid, p95)
            nfree = pp[(pp.tissue_id == tid) & (pp.amp_mode == amp)].V_ratio.values[0]
            ax_a.plot(i + base, nfree, marker="x", color="black", ms=5, mew=1.0, zorder=4, ls="none")
            rec(F, "A", f"V_ratio noise-free {amp}", tid, nfree)
    ax_a.set_xticks(range(6))
    ax_a.set_xticklabels(tick_labels, fontsize=7.2)
    ax_a.set_ylim(0.3, 1.6)
    ax_a.set_xlim(-0.6, 5.6)
    ax_a.set_ylabel("V ratio V(C2)/V(CDMD)")
    panel_label(ax_a, "A", "Noise: V ratio (thermal level)")

    # ---- B kio noise (fixed amplitude)
    style(ax_b)
    tick_b = []
    for i, tid in enumerate(NOISE_T):
        for key, col, dx in [("kio_CDMD", C["cdmd"], -0.15), ("kio_C2", C["c2"], 0.15)]:
            v = nr[(nr.level == "thermal") & (nr.tissue_id == tid) & (nr.amp_mode == "a_fixed")][key].values
            p05, med, p95 = pct(v, 5), pct(v, 50), pct(v, 95)
            x = i + dx
            ax_b.plot([x, x], [p05, p95], color=col, lw=2.0, solid_capstyle="butt", zorder=2)
            ax_b.scatter([x], [med], s=26, color=col, edgecolors=col, zorder=3)
            nfree = float(fx.at[tid, key])
            ax_b.plot(x, nfree, marker="x", color="black", ms=5, mew=1.0, ls="none", zorder=4)
            rec(F, "B", f"{key} median thermal fixed", tid, med)
            rec(F, "B", f"{key} p05 thermal fixed", tid, p05)
            rec(F, "B", f"{key} p95 thermal fixed", tid, p95)
            rec(F, "B", f"{key} noise-free fixed", tid, nfree)
        r_ie = float(fx.at[tid, "r_ie_s"])
        tex_val = float(fx.at[tid, "tex"])
        rtxt = "r_ie ≈0" if tex_val >= 1e6 else f"r_ie {r_ie:.0f} s⁻¹"
        tick_b.append(tick_labels[i] + f"\n{rtxt}")
    ax_b.set_xticks(range(6))
    ax_b.set_xticklabels(tick_b, fontsize=7.2)
    ax_b.set_xlim(-0.6, 5.6)
    ax_b.set_ylim(0, 150)
    ax_b.set_ylabel("MADI k_io (s⁻¹)")
    panel_label(ax_b, "B", "Noise: MADI k_io (thermal level, amplitude fixed)")

    # ---- C fractions of realisations meeting criteria (thermal, a_fixed)
    style(ax_c)
    fr_names = ["V ratio < 0.65", "k_io CDMD ≥ 20 s⁻¹", "transfer excess CDMD→C2 ≥ 9",
                "V < 0.65 and k_io ratio > 1.3"]
    offs = [-0.3, -0.1, 0.1, 0.3]
    for i, tid in enumerate(NOISE_T):
        q = nr[(nr.level == "thermal") & (nr.tissue_id == tid) & (nr.amp_mode == "a_fixed")]
        fracs = [float((q.V_ratio < GATE_V).mean()),
                 float((q.kio_CDMD >= KIO_SUB).mean()),
                 float((q.excess_tr_CDMDtoC2 >= POOR).mean()),
                 float(((q.V_ratio < GATE_V) & (q.kio_ratio > GATE_K)).mean())]
        for j, (fv, (fill, hat)) in enumerate(zip(fracs, HATCH_FILL)):
            ax_c.bar(i + offs[j], fv, 0.19, color=fill, hatch=hat, edgecolor="#333333", linewidth=0.4, zorder=2)
            rec(F, "C", f"fraction {fr_names[j]}", tid, fv)
        log(f"Fig3 C tissue {tid} fractions (fixed, thermal, n={len(q)}): " +
            ", ".join(f"{n_}={v:.2f}" for n_, v in zip(fr_names, fracs)))
    ax_c.set_xticks(range(6))
    ax_c.set_xticklabels(tick_labels, fontsize=7.2)
    ax_c.set_xlim(-0.6, 5.6)
    ax_c.set_ylim(0, 1.08)
    ax_c.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_ylabel("fraction of 100 realisations")
    panel_label(ax_c, "C", "Noise: fraction meeting each criterion (thermal, amplitude fixed)")

    # ---- D amplitude sensitivity V
    style(ax_d)
    ax_d.grid(True, color="#e6e6e6", lw=0.6)
    ax_d.plot([0.3, 2.0], [0.3, 2.0], ls="--", color="#777777", lw=0.8, zorder=1)
    for tid in fx.index:
        t = tex_group(fx.at[tid, "tex"])
        x, y = fx.at[tid, "V_ratio"], pr.at[tid, "V_ratio"]
        ax_d.scatter([x], [y], s=20, color=RAMP[t], edgecolors="#333333" if t == 3 else "none",
                     linewidths=0.3, zorder=3)
        rec(F, "D", "V_ratio a_fixed", tid, x)
        rec(F, "D", "V_ratio a_profiled", tid, y)
    for sub in SUBJ:
        rf = hr[(hr.amp_mode == "a_fixed") & (hr.c2_subject == sub)].iloc[0]
        rp = hr[(hr.amp_mode == "a_profiled") & (hr.c2_subject == sub)].iloc[0]
        ax_d.scatter([rf.V_ratio], [rp.V_ratio], marker="D", s=30, color=C["hum"], zorder=4)
        ax_d.annotate(sub.replace("C2 ", ""), (rf.V_ratio, rp.V_ratio),
                      xytext=(7, -4) if sub.endswith("02") else (-2, 8), ha="left" if sub.endswith("02") else "right",
                      textcoords="offset points", fontsize=7.2)
        rec(F, "D", f"human V_ratio a_fixed {sub}", sub, rf.V_ratio)
        rec(F, "D", f"human V_ratio a_profiled {sub}", sub, rp.V_ratio)
    ax_d.set_xlim(0.4, 1.8)
    ax_d.set_ylim(0.4, 1.8)
    ax_d.set_xlabel("V ratio, a fixed = 1")
    ax_d.set_ylabel("V ratio, a profiled")
    panel_label(ax_d, "D", "Amplitude sensitivity: V ratio")

    # ---- E amplitude sensitivity kio ratio
    style(ax_e)
    ax_e.grid(True, color="#e6e6e6", lw=0.6)
    ax_e.plot([0.4, 2.5], [0.4, 2.5], ls="--", color="#777777", lw=0.8, zorder=1)
    ax_e.axvline(GATE_K, color="#777777", lw=0.9, ls=":", zorder=1)
    ax_e.axhline(GATE_K, color="#777777", lw=0.9, ls=":", zorder=1)
    for tid in fx.index:
        t = tex_group(fx.at[tid, "tex"])
        x, y = fx.at[tid, "kio_ratio"], pr.at[tid, "kio_ratio"]
        ax_e.scatter([x], [y], s=20, color=RAMP[t], edgecolors="#333333" if t == 3 else "none",
                     linewidths=0.3, zorder=3)
        rec(F, "E", "kio_ratio a_fixed", tid, x)
        rec(F, "E", "kio_ratio a_profiled", tid, y)
    for sub in SUBJ:
        rf = hr[(hr.amp_mode == "a_fixed") & (hr.c2_subject == sub)].iloc[0]
        rp = hr[(hr.amp_mode == "a_profiled") & (hr.c2_subject == sub)].iloc[0]
        ax_e.scatter([rf.kio_ratio], [rp.kio_ratio], marker="D", s=30, color=C["hum"], zorder=4)
        ax_e.annotate(sub.replace("C2 ", ""), (rf.kio_ratio, rp.kio_ratio), xytext=(4, -9),
                      textcoords="offset points", fontsize=7.2)
        rec(F, "E", f"human kio_ratio a_fixed {sub}", sub, rf.kio_ratio)
        rec(F, "E", f"human kio_ratio a_profiled {sub}", sub, rp.kio_ratio)
    ax_e.set_xlim(0.5, 2.3)
    ax_e.set_ylim(0.5, 2.3)
    ax_e.set_xlabel("k_io ratio C2/CDMD, a fixed = 1")
    ax_e.set_ylabel("k_io ratio C2/CDMD, a profiled")
    panel_label(ax_e, "E", "Amplitude sensitivity: k_io ratio")
    n_out_e = int(((fx.kio_ratio > 2.3) | (pr.kio_ratio > 2.3)).sum())
    log(f"Fig3 E: tissues with kio_ratio above axis max 2.3: {n_out_e}")
    n_out_d = int(((fx.V_ratio > 1.8) | (pr.V_ratio > 1.8)).sum())
    log(f"Fig3 D: tissues with V_ratio above axis max 1.8: {n_out_d}")

    # ---- F positive controls
    style(ax_f)
    combos = [("CDMD", "a_fixed", C["cdmd"], True), ("CDMD", "a_profiled", C["cdmd"], False),
              ("C2", "a_fixed", C["c2"], True), ("C2", "a_profiled", C["c2"], False)]
    cofs = [-0.3, -0.1, 0.1, 0.3]
    ctrl_labels = []
    for g, ctrl in enumerate(pc.control.drop_duplicates().tolist()):
        q0 = pc[pc.control == ctrl].iloc[0]
        ctrl_labels.append(f"ρ={q0.truth_rho:.2f}\nV={q0.truth_V:.2f} pL\nk_io={q0.truth_kio:.0f}")
        for ci, (prot, amp, col, filled) in enumerate(combos):
            q = pc[(pc.control == ctrl) & (pc.protocol == prot) & (pc.amp_mode == amp)].iloc[0]
            rv = q.fitted_V / q.truth_V
            rk = q.fitted_kio / q.truth_kio
            x = g + cofs[ci]
            pts(ax_f, [x - 0.035], [rv], col, "o", filled, size=22)
            pts(ax_f, [x + 0.035], [rk], col, "s", filled, size=20)
            rec(F, "F", f"fitted_V/truth_V {prot} {amp}", ctrl, rv)
            rec(F, "F", f"fitted_kio/truth_kio {prot} {amp}", ctrl, rk)
    ax_f.axhline(1.0, color="#555555", lw=0.8)
    n_rec = int(pc.recovered.sum())
    n_all = len(pc)
    max_chi = float(pc.transfer_chi2.max())
    ax_f.text(0.02, 0.97, f"recovered {n_rec}/{n_all} · max transfer χ² = {max_chi:.2g}",
              transform=ax_f.transAxes, ha="left", va="top", fontsize=8)
    log(f"Fig3 F: recovered {n_rec}/{n_all}; max transfer chi2 = {max_chi:.3g}")
    ax_f.set_xticks(range(3))
    ax_f.set_xticklabels(ctrl_labels, fontsize=7.5)
    ax_f.set_xlim(-0.6, 2.6)
    ax_f.set_ylim(0.9, 1.1)
    ax_f.set_ylabel("fitted / truth")
    panel_label(ax_f, "F", "Positive controls (MADI-generated signals)")

    # ---- shared legend
    handles = [
        Patch(color=C["fix"], label="a fixed (blue)"),
        Patch(color=C["prof"], label="a profiled (orange)"),
        Line2D([], [], color="#444444", lw=2.0, label="thermal estimate (p05–p95, filled median)"),
        Line2D([], [], color="#444444", lw=0.9, alpha=0.5, marker="o", mfc="white",
               label="illustrative σ = 0.0109 (not measured)"),
        Line2D([], [], color="black", marker="x", ls="none", label="noise-free"),
        Patch(color=C["band"], alpha=0.6, label="human range 0.42–0.58 (archived variants)"),
        Line2D([], [], color="#777777", ls="--", label="gate 0.65 / rate gate 1.3 (dashed); identity"),
        Patch(color=C["cdmd"], label="CDMD"),
        Patch(color=C["c2"], label="C2"),
        Line2D([], [], marker="o", ls="none", color="#444444", label="circle = V, square = k_io (panel F)"),
        Line2D([], [], marker="o", ls="none", mfc="white", color="#444444", label="open = a profiled (F)"),
    ]
    handles += [Patch(facecolor=RAMP[k], label=f"tex {TEX_SHORT[k]} (D, E)") for k in range(4)]
    handles += [Patch(facecolor=f, hatch=h_, edgecolor="#333333", label=fr_names[k])
                for k, (f, h_) in enumerate(HATCH_FILL)]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01), fontsize=7.6)
    save(fig, "fig3_robustness_controls")


# ------------------------------------------------------------------ main
def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    figure1()
    repro, fail = select_examples()
    figure2(repro, fail)
    figure3()
    out = pd.DataFrame(VALS, columns=["figure", "panel", "series", "x", "value"])
    out.to_csv(FIGS / "figure_values.csv", index=False, encoding="utf-8")
    log(f"wrote figures/figure_values.csv ({len(out)} rows)")
    (LOGS / "make_figures.log").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    print(f"log written to {LOGS / 'make_figures.log'}")


if __name__ == "__main__":
    sys.exit(main())
