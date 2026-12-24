import sys, os, json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import *
INK, SEC, GRID, BL, OR, AQ = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": SEC, "axes.labelcolor": INK, "xtick.color": SEC, "ytick.color": SEC, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
F = HERE + "/figures/"; b = beh(); N = b.index
def f1():
    B = pd.read_csv(HERE + "/work/behavior_blocks.csv"); S = pd.read_csv(HERE + "/work/behavior_sequences.csv")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw=dict(width_ratios=[2, 2, 1.3]))
    for a, src, col, lab in ((ax[0], S, "iti", "Intertap interval (s), correct sequences"), (ax[1], B, "n_correct", "Correct sequences per block (max 12)")):
        for ses, off, c in (("ses-01", 0, BL), ("ses-02", 16, OR)):
            w = src[(src.beh_session == ses) & src.subject.isin(N)].groupby(["subject", "block"])[col].mean().unstack(); m, e = w.mean(), 1.96 * w.std() / np.sqrt(w.notna().sum()); xx = m.index + off
            a.fill_between(xx, m - e, m + e, color=c, alpha=.18, lw=0); a.plot(xx, m, color=c, lw=2, label="Training, day 1" if off == 0 else "Retest, day 2")
        a.axvspan(12.6, 15.4, color=GRID, zorder=0); a.axvspan(16.6, 19.4, color=GRID, zorder=0); a.set_xlabel("Block (shaded: outcome windows)"); a.set_title(lab); a.set_xticks([1, 5, 10, 15, 17, 24], ["1", "5", "10", "15", "1", "8"])
    ax[0].legend(frameon=False); a = ax[2]; a.scatter(b.iti_end, b.iti_ret, s=34, color=BL, edgecolor="white", lw=1); l = [.16, .52]; a.plot(l, l, color=SEC, lw=1, ls=":"); a.set_xlabel("End of training (s)"); a.set_ylabel("Early retest (s)"); a.set_title("Training level predicts retest")
    fig.tight_layout(); fig.savefig(F + "fig1_behavior.png", dpi=170); plt.close(fig)
def f2():
    T = pd.read_csv(HERE + "/results/temporal.csv"); reg = [("motor", r) for r in ("SMC", "PMd", "SMA", "SPL")] + [("control", r) for r in ("OCC", "STS", "DMPFC")]
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    for a, mp, sc, u in zip(ax, ("MD", "FNEURITE", "FSOMA"), (1, 100, 100), ("MD change (µm²/ms)", "Neurite signal fraction change (points)", "Soma signal fraction change (points)")):
        y = 0; yt, yl = [], []; t = T[T["map"] == mp].set_index("roi")
        for g, r in reg:
            for h, hn in (("R", "contra"), ("L", "ipsi")):
                q = t.loc[f"{g}:{r}:{h}"]
                for o, k, c, lb in ((-.17, "d30", BL, "30 min"), (.17, "d24", OR, "24 h")): a.errorbar(q[k] * sc, y + o, xerr=q[k + "_ci"] * sc, fmt="o", ms=5, color=c, elinewidth=1.5, label=lb if y == 0 else None)
                yt.append(y); yl.append(f"{r} {hn}"); y += 1
            if r == "SPL": a.axhline(y - .5 + .25, color=SEC, lw=.8); y += .5
        a.axvline(0, color=SEC, lw=1); a.set_yticks(yt, yl); a.set_xlabel(u); a.set_title({"MD": "Mean diffusivity", "FNEURITE": "FNEURITE (primary map)", "FSOMA": "FSOMA"}[mp])
    ax[0].invert_yaxis(); ax[0].legend(frameon=False, loc="lower left", fontsize=8); fig.text(.01, .005, "Mean change from baseline ± 95% CI, n = 28, uncorrected. Above the line: motor network; below: control network.", color=SEC, fontsize=8)
    fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(F + "fig2_regional_change.png", dpi=170); plt.close(fig)
def f3():
    m, c = nets(deltas("FNEURITE")); x = (m - c)[N].values; C, y = data(b); X = np.column_stack([np.ones(len(y)), C]); P = X @ np.linalg.pinv(X); rx, ry = (x - P @ x) * 100, (y - P @ y) * 100; J = json.load(open(HERE + "/results/primary.json"))
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw=dict(width_ratios=[1, 1.35])); a = ax[0]; a.scatter(rx, ry, s=36, color=BL, edgecolor="white", lw=1); k = np.polyfit(rx, ry, 1); q = np.array([rx.min(), rx.max()]); a.plot(q, np.polyval(k, q), color=INK, lw=1.5)
    i = list(N).index("sub-007"); a.annotate("sub-007 (lowest accuracy)", (rx[i], ry[i]), xytext=(6, 6), textcoords="offset points", fontsize=8, color=SEC)
    a.set_xlabel("Early motor-minus-control FNEURITE change\n(points, adjusted for training performance)"); a.set_ylabel("Retest slowness, adjusted (%)"); a.set_title(f"Primary test: ΔR² = {J['dR2_loo']:.3f}, p = {J['p_perm']:.2f}")
    R_ = pd.read_csv(HERE + "/results/secondary.csv"); a = ax[1]; L = [("PRIMARY: FNEURITE, 30 min", J["dR2_loo"], J["p_perm"], 1)] + [(f"{r.family.split()[0]} {'30 min ' if r.family.startswith('S1') else '24 h ' if r.family.startswith('S2') else ''}{r.analysis}", r.dR2_loo, r.p_perm, 0) for r in R_.itertuples()]
    for j, (n, d, p, pr) in enumerate(L): a.plot([0, d], [j, j], color=GRID, lw=2, zorder=1); a.scatter(d, j, s=40, color=OR if pr else BL, zorder=2); a.text(.135, j, f"p={p:.2f}", va="center", fontsize=7.5, color=SEC)
    a.set_yticks(range(len(L)), [l[0][:52] for l in L], fontsize=7.5); a.invert_yaxis(); a.axvline(0, color=SEC, lw=1); a.set_xlim(-.16, .17); a.set_xlabel("Change in held-out R² from adding imaging (right = better)"); a.set_title("No imaging measure improves prediction reliably")
    fig.tight_layout(); fig.savefig(F + "fig3_prediction.png", dpi=170); plt.close(fig)
def f4():
    P = np.load(HERE + "/work/parcels.npz"); cen = pd.read_csv(os.path.abspath(HERE + "/../../data/external/griffa_zenodo_20527091/atlases/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.Centroid_RAS.csv")); T = pd.read_csv(HERE + "/work/functional_parcels.csv")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6)); from matplotlib.colors import LinearSegmentedColormap as LC; cm = LC.from_list("d", ["#257de0", "#f0f0f0", "#ec4647"]); d = 100 * np.nanmean((P["MD"][:, 1] - P["MD"][:, 0]) / P["MD"][:, 0], 0)
    for a, h, tt in ((ax[0], cen.R < 0, "Left (ipsilateral)"), (ax[1], cen.R > 0, "Right (contralateral)")): s = a.scatter(cen.A[h], cen.S[h], c=d[h], cmap=cm, vmin=-5, vmax=5, s=38, edgecolor=SEC, lw=.3); a.set_title(tt); a.set_xlabel("Posterior to anterior (mm)"); a.set_ylabel("Inferior to superior (mm)"); a.set_aspect("equal")
    [fig.colorbar(s, ax=q, label="MD change (%)", shrink=.6) for q in ax[:2]]; a = ax[2]; k = T.task_T > 1; a.scatter(cen.S[~k], d[~k], s=16, color=BL, alpha=.6, lw=0, label="Not task-active"); a.scatter(cen.S[k], d[k], s=22, color=OR, lw=0, label="Task-active (group fMRI)"); a.axhline(0, color=SEC, lw=1); a.set_xlabel("Inferior to superior (mm)"); a.set_ylabel("MD change at 30 min (%)"); a.set_title("The MD fall follows height in the head"); a.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(F + "fig4_md_topography.png", dpi=170); plt.close(fig)
for f in (f1, f2, f3, f4): f()
def f5():
    T = pd.read_csv(HERE + "/results/position_checks.csv"); Z = np.load(HERE + "/work/position_cache.npz"); import glob; S = [os.path.basename(f)[:-4] for f in sorted(glob.glob(HERE + "/work/raw/*.npz"))]; V = Z["V"][..., 0]; d = pd.read_csv(HERE + "/work/roi_long.csv"); P = d[d["map"] == "MD"].pivot(index="subject", columns=["mri_ses", "roi"], values="median").loc[S]; M = np.column_stack([nets(P[k])[0] for k in (1, 2, 3)]); M = 100 * M / M[:, :1] - 100; W = 100 * Z["TI"][:, 2] / Z["TI"][:, 2, :1] - 100
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    for a, Y, t in ((ax[0], M, "Motor network cortex"), (ax[1], W, "Ventricular fluid (control)")):
        for k, c, l in ((1, BL, "30 min"), (2, OR, "24 h")): x = V[:, k] - V[:, 0]; a.scatter(x, Y[:, k], s=30, color=c, edgecolor="white", lw=.8, label=l)
        x = np.r_[V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]]; y = np.r_[Y[:, 1], Y[:, 2]]; ok = np.isfinite(y); q = np.array([x.min(), x.max()]); a.plot(q, np.polyval(np.polyfit(x[ok], y[ok], 1), q), color=INK, lw=1.3); a.axhline(0, color=SEC, lw=.8); a.axvline(0, color=SEC, lw=.8); a.set_xlabel("Head shift along the bore vs baseline (mm)"); a.set_ylabel("MD change (%)"); a.set_title(t)
    ax[0].legend(frameon=False, loc="upper right"); a = ax[2]; L = ["MD motor", "MD control", "MD motor-control", "MD cluster m1", "MD cluster parietal", "MD cluster precuneus", "MD cluster hippocampus", "MD WM superior", "MD Ventricle"]; t = T[(T.session == "30min") & (T.position == "vertex landmark")].set_index("measure").loc[L]
    a.scatter(t.raw, np.arange(len(L)) - .16, color=SEC, s=30, label="As measured"); a.errorbar(t.at_zero, np.arange(len(L)) + .16, xerr=[t.at_zero - t.lo, t.hi - t.at_zero], fmt="o", ms=5, color=AQ, elinewidth=1.5, label="Adjusted to zero head shift, 95% CI"); a.axvline(0, color=SEC, lw=1); a.set_yticks(range(len(L)), ["Motor network", "Control network", "Motor minus control", "Published M1", "Published PPC", "Published precuneus", "Published hippocampus", "Superior white matter", "Ventricular fluid"]); a.set_ylim(len(L) + .9, -.6); a.set_xlabel("MD change at 30 min (%)"); a.set_title("Effect before and after adjustment"); a.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(F + "fig5_head_position.png", dpi=170); plt.close(fig)
def f6():
    D = pd.read_csv(HERE + "/results/signal_change.csv"); D = D[D["data"] == "b0-drift corrected"]; fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for a, s, t in ((ax[0], "30min", "30 min minus baseline"), (ax[1], "24h", "24 h minus baseline")):
        for g, c, o in (("motor", BL, -60), ("control", OR, 60)): q = D[(D.network == g) & (D.session == s)]; a.errorbar(q.b + o, q.dlnS_pct, yerr=q.ci_pct, fmt="o-", ms=5, lw=2, elinewidth=1.2, color=c, label=g.capitalize() + " network")
        a.axhline(0, color=SEC, lw=1); a.set_title(t); a.set_xlabel("b-value (s/mm²)")
    ax[0].set_ylabel("Change in ln(signal / b=0) × 100"); ax[0].legend(frameon=False, loc="upper left"); fig.tight_layout(); fig.savefig(F + "fig6_signal_change.png", dpi=170); plt.close(fig)
f5(); f6()
