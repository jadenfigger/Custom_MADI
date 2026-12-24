import sys; from pathlib import Path; S = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(S / "scripts")); from engine import *
src = (S / "scripts/07_figures_stageA.py").read_text(encoding="utf8").split("m = np.load(")[0]; exec(src)   # reuse frozen surface renderer and style
B = STUDY / "stageB"; COL = {"C1": "#257de0", "C2": "#f47230"}; NAME = {"C1": "CDMD (C1), 19→49 ms, n = 14", "C2": "ds008771 (C2), 27→45 ms, n = 7"}
def pv(parc, df, col): return {H: np.array([dict(zip(df[df.hemi == H].region, df[df.hemi == H][col])).get(x, np.nan) for x in load_parc(parc, H)[:10242]], float) for H in "LR"}
rows = [(f"{NAME[k].split(',')[0]}\nsignal loss with\ndiffusion time, b = {b}", p, pd.read_csv(B / f"{v}{k}_parcels.csv"), "timing_rank") for b, v in (("2500", ""), ("5000", "b5000/")) for k, p in (("C1", "DK"), ("C2", "DKT"))]
g = refs("DKT"); g["q"] = rk(g.t1wt2w); rows.append(("T1w/T2w (HCP)\nmyelin-sensitive", "DKT", g, "q"))
fig, ax = plt.subplots(5, 4, figsize=(9, 9.5))
for i, (n, p, d, c) in enumerate(rows):
    x = pv(p, d, c)
    for j, (H, v) in enumerate((("L", "lat"), ("L", "med"), ("R", "med"), ("R", "lat"))): surf(ax[i, j], H, x[H], v, SEQ, Normalize(-1.7, 1.7))
    ax[i, 0].text(-.05, .5, n, transform=ax[i, 0].transAxes, ha="right", va="center")
for j, t in enumerate(("Left lateral", "Left medial", "Right medial", "Right lateral")): ax[0, j].set_title(t, fontsize=9, color=MUT)
fig.suptitle("Parcel ranks: dark = more signal loss at longer time (rows 1-4) or higher T1w/T2w (row 5). Grey = excluded.", fontsize=10, y=.99); fig.subplots_adjust(left=.22, right=.99, top=.93, bottom=.01, wspace=.02, hspace=.05); fig.savefig(F / "B1_timing_maps.png", dpi=170); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True); lab = {"H1a": "H1a layer IV", "H1b": "H1b staining", "H2": "H2 T1w/T2w", "H3": "H3 FC gradient"}
for a, (b, v) in zip(ax, (("2500 (primary)", ""), ("5000 (sensitivity)", "b5000/"))):
    for q, k in enumerate(("C1", "C2")):
        t = pd.read_csv(B / f"{v}{k}_primary.csv").query("adjust=='geom+conv'"); y = np.arange(4) + (q - .5) * .28; a.hlines(y, t.ci_lo, t.ci_hi, color=COL[k], lw=2); ok = np.maximum(t.p_spin_fwe, t.p_moran_fwe) < ALPHA
        a.scatter(t.r, y, s=55, color=[COL[k] if o else "white" for o in ok], edgecolor=COL[k], linewidth=1.8, zorder=3, label=NAME[k])
    a.axvline(0, color=INK, lw=.8); a.set_title(f"b = {b}", fontsize=10); a.set_xlabel("Partial rank correlation with signal loss over time"); a.set_yticks(range(4), lab.values())
ax[0].invert_yaxis(); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False); fig.suptitle("Adjusted for thickness, curvature and conventional diffusion. Filled = both nulls pass at 0.01; bars = 95% participant bootstrap", fontsize=9.5); fig.tight_layout(rect=(0, .08, 1, .98)); fig.savefig(F / "B2_hypothesis_comparison.png", dpi=170); plt.close(fig)
short = dict(pericalcarine="V1", precentral="M1", postcentral="S1", transversetemporal="A1", precuneus="precuneus", parahippocampal="parahipp.", entorhinal="entorhinal", superiorfrontal="sup. frontal", rostralmiddlefrontal="rostral mid. frontal", insula="insula", middletemporal="mid. temporal", inferiorparietal="inf. parietal")
fig, ax = plt.subplots(2, 2, figsize=(11, 9))
for i, (b, v) in enumerate((("2500", ""), ("5000", "b5000/"))):
    for j, (k, p) in enumerate((("C1", "DK"), ("C2", "DKT"))):
        d = pd.read_csv(B / f"{v}{k}_parcels.csv").merge(refs(p)); Z = np.column_stack([rk(d[c]) for c in GEOM]); d["x"] = resid(rk(d.t1wt2w)[None], Z)[0]; d["y"] = resid(rk(d.timing_rank)[None], Z)[0]; m = d.groupby("region")[["x", "y"]].mean(); a = ax[i, j]
        hi = [r in short for r in m.index]; a.scatter(m.x, m.y, s=34, color=[COL[k] if q else "#c9c9c9" for q in hi], zorder=2); s = np.polyfit(d.x, d.y, 1); xs = np.array([d.x.min(), d.x.max()]); a.plot(xs, np.polyval(s, xs), color=MUT, lw=1.2); a.axhline(0, color="#dddddd", lw=.8, zorder=0); a.axvline(0, color="#dddddd", lw=.8, zorder=0)
        for r in m.index[hi]: a.annotate(short[r], m.loc[r], xytext=(5, 4), textcoords="offset points", fontsize=8)
        a.set_title(f"{NAME[k]}, b = {b}", fontsize=10); a.set_xlabel("T1w/T2w (rank, geometry-adjusted)"); a.set_ylabel("Signal loss over time (rank, adjusted)")
fig.tight_layout(); fig.savefig(F / "B3_counterexamples.png", dpi=170); plt.close(fig)
T = pd.concat(map(pd.read_csv, sorted(glob.glob(str(B / "stress_*.csv"))))); T = T[T["var"] == "H2"]; o = [t for t in T.test.unique()]; fig, ax = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True)
for a, (b, n) in zip(ax, (("2500", "b = 2500"), ("5000", "b = 5000"), ("early", "Early: 12→27 ms, b = 2500 (C2 only)"))):
    for q, k in enumerate(("C1", "C2")):
        t = T[(T.data == k) & (T.b.astype(str) == b)]
        if len(t): ok = np.maximum(t.p_spin, t.p_moran) < .05; a.scatter(t.r, [o.index(i) + (q - .5) * .25 for i in t.test], s=48, color=[COL[k] if z_ else "white" for z_ in ok], edgecolor=COL[k], linewidth=1.8, zorder=3, label=NAME[k])
    a.axvline(0, color=INK, lw=.8); a.set_xlim(-.85, .1); a.set_title(n, fontsize=10); a.grid(axis="y", color="#eeeeee"); a.set_axisbelow(True)
ax[0].set_yticks(range(len(o)), o); ax[0].invert_yaxis(); ax[1].set_xlabel("Partial rank correlation of T1w/T2w with signal loss over time"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False); fig.suptitle("Exploratory stress tests of H2. Filled = both nulls p < 0.05, uncorrected", fontsize=10); fig.tight_layout(rect=(0, .07, 1, .98)); fig.savefig(F / "B4_stress_tests.png", dpi=170)
