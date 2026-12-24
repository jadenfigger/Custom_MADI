"""Figures from exported tables. Usage: <venv python with nilearn> -B figures.py <study> <surf_dir>"""
import sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt; from matplotlib.colors import LinearSegmentedColormap; from nilearn import datasets, surface
st, sd = sys.argv[1:3]; R = json.load(open(f"{st}/outputs/results.json")); t = pd.read_csv(f"{st}/outputs/parcel_timing_long.csv"); g = pd.read_csv(f"{st}/outputs/parcel_signal_long.csv"); q = pd.read_csv(f"{st}/outputs/results_parcel_summary.csv")
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": "#c2c2c2", "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#666666", "text.color": "#191919", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False})
COL = {"V1": "#257de0", "S1": "#f47230", "M1": "#00b894"}; REG = {"V1": "pericalcarine", "S1": "postcentral", "M1": "precentral"}; div = LinearSegmentedColormap.from_list("d", ["#1757ac", "#6aabf1", "#efefef", "#f2918f", "#b3282a"])
# 1 surface maps
CODE = dict(zip(t.parcel, t.dkt_label % 1000)); fs = datasets.fetch_surf_fsaverage("fsaverage5"); ann = np.loadtxt(f"{sd}/aparc_fsa5.csv").astype(int); assert len(ann) == 20484
def shade(ax, h, view, vals, lim):
    side = "left" if h == "L" else "right"; m = surface.load_surf_mesh(fs[f"infl_{side}"]); xyz, tri = np.asarray(m.coordinates), np.asarray(m.faces); a = ann[:10242] if h == "L" else np.where(ann[10242:] > 0, ann[10242:] - 35, 0)
    v = np.array([vals.get((h, c), np.nan) for c in a]); s = 1 if (view == "lateral") == (h == "R") else -1
    n = np.cross(xyz[tri[:, 1]] - xyz[tri[:, 0]], xyz[tri[:, 2]] - xyz[tri[:, 0]]); n /= np.linalg.norm(n, axis=1)[:, None]; vis = n[:, 0] * s > 0; o = np.argsort(xyz[tri].mean(1)[:, 0] * s); o = o[vis[o]]
    fv = np.array([np.nan if np.isnan(v[f]).sum() > 1 else np.nanmedian(v[f]) for f in tri[o]]); c = div((fv + lim) / (2 * lim)); c[np.isnan(fv)] = (.78, .78, .78, 1); c[:, :3] *= (.72 + .28 * np.abs(n[o, 0]))[:, None]
    from matplotlib.collections import PolyCollection
    ax.add_collection(PolyCollection(xyz[tri[o]][:, :, 1:] * [s, 1], facecolors=c, edgecolors=c, linewidths=.2)); ax.autoscale(); ax.set_aspect("equal"); ax.axis("off")
def maps(col, lims, title, out):
    fig, ax = plt.subplots(len(col), 4, figsize=(11, 2.35 * len(col)), squeeze=False)
    for r, (c, l) in enumerate(zip(col, lims)):
        m = t[t.subject < 8].groupby(["hemisphere", "parcel"])[c].mean(); val = {(h, CODE[p]): x for (h, p), x in m.items()}
        for k, (h, v) in enumerate((("L", "lateral"), ("L", "medial"), ("R", "medial"), ("R", "lateral"))): shade(ax[r, k], h, v, val, l); ax[r, k].set_title(f"{h} {v}" if r == 0 else "", fontsize=9, color="#666666")
        ax[r, 0].text(-.12, .5, "b = " + c.split("_b")[1], rotation=90, va="center", transform=ax[r, 0].transAxes, fontsize=10); fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-l, l), div), ax=ax[r].tolist(), shrink=.75, pad=.01, label="T")
    fig.suptitle(title, x=.02, ha="left", fontsize=11); fig.savefig(out, dpi=170, bbox_inches="tight"); plt.close(fig)
maps(["T_b2500", "T_b5000", "T_b10000"], [.04, .10, .10], "Timing response T (45 vs 27 ms), mean of seven participants.  Blue: more attenuation at 45 ms.\nb = 10000 is close to the noise floor.  Display uses the DK surface atlas; grey = no DKT match.", f"{st}/figures/fig1_cortical_maps.png")
maps(["T_sh_b2500", "T_sh_b5000"], [.04, .10], "Same maps with direction-set differences removed (spherical-harmonic average, control C4)", f"{st}/figures/figS1_cortical_maps_sh.png")
# 2 regional curves
fig, ax = plt.subplots(1, 5, figsize=(14, 3.2)); s7 = g[g.subject < 8]
for a, b in zip(ax, (1000, 2500, 5000, 7500, 10000)):
    for r, p in REG.items():
        x = s7[(s7.parcel == p) & (s7.b == b)].groupby(["subject", "delta_ms"]).lnE_median.mean().unstack(); E = np.exp(x); a.errorbar(E.columns, E.mean(), E.std(ddof=1) / 7 ** .5, color=COL[r], lw=2, marker="o", ms=6, label=r, mec="white", mew=1)
    a.set_title(f"b = {b}", loc="left", fontsize=10); a.set_xlabel("Δ (ms)"); a.set_xticks([12, 20, 27, 45]); a.set_xlim(8, 49); a.yaxis.set_major_locator(plt.MaxNLocator(4))
ax[0].set_ylabel("normalized signal"); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper right"); fig.suptitle("Regional signal against diffusion time (mean ± SE, n = 7; each panel has its own scale)", x=.01, ha="left"); fig.tight_layout(); fig.savefig(f"{st}/figures/fig2_response_curves.png", dpi=160); plt.close(fig)
# 3 participant-level T
m = t[t.subject < 8].groupby(["subject", "parcel"])[[f"T_b{b}" for b in (1000, 2500, 5000, 7500, 10000)]].mean(); fig, ax = plt.subplots(1, 5, figsize=(14, 3.2))
for a, b in zip(ax, (1000, 2500, 5000, 7500, 10000)):
    a.axhline(0, color="#c2c2c2", lw=1); Y = np.array([m.xs(REG[r], level=1)[f"T_b{b}"].values for r in REG]); a.plot(range(3), Y, color="#c2c2c2", lw=.8, zorder=1)
    for i, r in enumerate(REG): a.scatter([i] * 7, Y[i], color=COL[r], s=34, edgecolor="white", lw=1, zorder=3); a.plot([i - .22, i + .22], [Y[i].mean()] * 2, color="#191919", lw=2, zorder=4)
    a.set_xticks(range(3), list(REG)); a.set_xlim(-.5, 2.5); a.set_title(f"b = {b}" + ("  (primary)" if b in (2500, 5000) else ""), loc="left", fontsize=10)
ax[0].set_ylabel("T"); fig.suptitle("Timing response per participant (dots, joined within person; bar = mean)", x=.01, ha="left"); fig.tight_layout(); fig.savefig(f"{st}/figures/fig3_participants.png", dpi=160); plt.close(fig)
# 4 parcel forest
fig, ax = plt.subplots(1, 2, figsize=(11, 7.2)); o = q[q.b == 5000].sort_values("T_mean").parcel.tolist(); inv = {v: k for k, v in REG.items()}
for a, b in zip(ax, (2500, 5000)):
    d = q[q.b == b].set_index("parcel").loc[o]; a.axvline(0, color="#c2c2c2", lw=1); y = np.arange(len(o)); c = [COL.get(inv.get(p), "#666666") for p in o]; a.hlines(y, d.T_ci95_lo, d.T_ci95_hi, color=c, lw=1.6); a.scatter(d.T_mean, y, color=c, s=30, zorder=3, edgecolor="white", lw=.8)
    a.set_yticks(y, [f"{p} ({inv[p]})" if p in inv else p for p in o] if a is ax[0] else [""] * len(o), fontsize=8); a.set_title(f"b = {b}", loc="left"); a.set_xlabel("T, mean and 95% CI (n = 7)")
fig.suptitle("All DKT parcels, ordered by T at b = 5000", x=.01, ha="left"); fig.tight_layout(); fig.savefig(f"{st}/figures/fig4_parcels.png", dpi=150); plt.close(fig)
# 5 floor sensitivity
F = json.load(open(f"{st}/outputs/rician_check.json")); lab = [("raw", "As measured"), ("vent", "Ventricular floor"), ("vent_balanced", "Ventricular, equal at both times"), ("local", "Regional worst case"), ("local_adverse", "Regional worst case + time imbalance")]; fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
for a, b in zip(ax, ("2500", "5000")):
    a.axvline(0, color="#c2c2c2", lw=1)
    for j, (c, k) in enumerate((("S1-V1", "#6a4ce2"), ("S1-M1", "#f2a600"))):
        for i, (n, _) in enumerate(lab): x = F[n][b][c]; a.plot(x[1:], [i + .16 * (2 * j - 1)] * 2, color=k, lw=2); a.scatter(x[0], i + .16 * (2 * j - 1), color=k, s=36, edgecolor="white", lw=1, zorder=3, label=c.replace("-", " − ") if i == 0 else None)
    a.set_title(f"b = {b}", loc="left"); a.set_xlabel("difference in T, mean and 97.5% CI"); a.set_yticks(range(5), [x[1] for x in lab])
ax[0].invert_yaxis(); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper right"); fig.suptitle("Do the regional contrasts survive noise-floor correction?", x=.01, ha="left"); fig.tight_layout(); fig.savefig(f"{st}/figures/fig5_floor.png", dpi=160); plt.close(fig); print("figures done")
