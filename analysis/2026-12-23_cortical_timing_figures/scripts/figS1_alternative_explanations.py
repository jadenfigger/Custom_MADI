"""Figure S1. Anatomical and measurement explanations that compete for the visual contrast."""
from common import *
from verify import run_checks
from scipy.stats import spearmanr
AREA = PROXY | {"A1": "transversetemporal"}; CA = COL | {"A1": "#5a5a5a"}

def pts(ax, x, y, off, extra=()):
    m = pd.concat([x, y], axis=1, join="inner", keys=["x", "y"]).dropna(); p = m.index; o = ~p.isin(list(AREA.values())); v = p.isin(VISUAL) & o; u = p.isin(VULNERABLE)
    ax.scatter(m.x[o & ~v & ~u], m.y[o & ~v & ~u], s=13, color=OTH, lw=0); ax.scatter(m.x[u], m.y[u], s=12, facecolor="white", edgecolor=OTH, lw=.8); ax.scatter(m.x[v], m.y[v], s=17, facecolor="white", edgecolor=VIS, lw=1)
    for r, n in AREA.items():
        if n in p: ax.plot(m.x[n], m.y[n], "o", ms=5.2, color=CA[r], mec="white", mew=.6, zorder=5); ax.annotate(r, (m.x[n], m.y[n]), xytext=off.get(r, (0, 6)), textcoords="offset points", ha="center", color=CA[r], fontweight="bold", zorder=6)
    ax.text(.97, .97, f"ρ = {spearmanr(m.x, m.y)[0]:+.2f}, {len(m)} parcels".replace("-", "−"), transform=ax.transAxes, ha="right", va="top", fontsize=6.2, color=MUT); ax.margins(.08)
def main():
    B = bilateral(c2_signal()); e = losses(B, 2500)[0].groupby("parcel").mean(); tf = c2_timing().groupby("parcel")[["wm_fraction", "thickness_proxy_mm"]].mean()
    ref = {a: pd.read_csv(C3 / f"derived/parcels_{a}.csv").groupby("region").t1wt2w.mean() for a in ("DK", "DKT")}; W = -c1_T()[5000].xs("ses-01", level="session").mean(); both = W.groupby(level="parcel").count() == 2; c1 = W.groupby(level="parcel").mean()[both]
    fig = plt.figure(figsize=(180*MM, 128*MM)); g = fig.add_gridspec(1, 4, left=.075, right=.985, top=.925, bottom=.60, wspace=.38); ax = [fig.add_subplot(g[i]) for i in range(4)]
    pts(ax[0], tf.wm_fraction, e, dict(V1=(-7, 5), S1=(8, -8), M1=(-8, -8), A1=(0, 6))); pts(ax[1], tf.thickness_proxy_mm, e, dict(V1=(9, 0), S1=(-9, -2), M1=(-1, -11), A1=(9, -6))); pts(ax[2], ref["DKT"], e, dict(V1=(-9, 0), S1=(-7, -9), M1=(7, 5), A1=(-2, 6))); pts(ax[3], ref["DK"], c1, dict(V1=(9, -4), S1=(-8, -5), M1=(9, 3), A1=(-2, 6)))
    for q, x in zip(ax, ("White-matter fraction in parcel", "Thickness proxy (mm)", "T1w/T2w (reference group)", "T1w/T2w (reference group)")): q.set_xlabel(x); q.set_ylim(top=q.get_ylim()[1]*1.10)
    ax[0].set_ylabel("Log-signal loss"); [q.set_title(t, fontsize=6.5, pad=4) for q, t in zip(ax, ["Connectome 12→27 ms, b = 2,500"]*3+["CDMD 19→49 ms, b = 5,000"])]
    # e: saved control analyses
    ec, R = json.load(open(C2 / "outputs/early_controls.json")), c2_results(); rows = [("Main definition", "base", None), ("Spherical-harmonic mean", "sh", "C4"), ("Relative to b = 1,000", "rel1000", "C1"), ("b = 0 pooled across series", "pooled_b0", "C2"), ("Noise floor subtracted", "floor", "C5"), ("Pure grey-matter voxels only", "pure", "C6"), ("Regressed on thickness, white matter, CSF", None, "C11")]
    f1, f2 = fig.add_axes([.31, .095, .30, .36]), fig.add_axes([.665, .095, .32, .36])
    for i, (n, a, c) in enumerate(rows):
        E = ec[a]["S1-V1"] if a else None; q = R["P2"]["5000"]["S1-V1"] if c is None else R["controls"][c]["5000"]["S1-V1"]; Lt = [q["mean"], *q["ci975"]] if c is None else [q[0], *q[1]]
        for f, v in ((f1, E), (f2, Lt)):
            if v is None: f.text(.004, -i, "not run for this interval", fontsize=6, color=MUT, va="center", style="italic"); continue
            m, lo, hi = -v[0], -v[2], -v[1]; cc = INK if i < 5 else "#b0452a"; f.plot([lo, hi], [-i, -i], color=cc, lw=1.2); f.plot(m, -i, "o", ms=5, color=cc, mec="white", mew=.6)
    for f, t in ((f1, "12→27 ms, b = 2,500 s/mm²"), (f2, "27→45 ms, b = 5,000 s/mm²")): f.axvline(0, color="#888888", lw=.6); f.set_ylim(-6.6, .6); f.set_xlim(-.012, .078); f.set_yticks(range(0, -7, -1), [r[0] for r in rows] if f is f1 else []); f.tick_params(axis="y", length=0); f.set_title(t, fontsize=6.5, pad=4); f.grid(axis="x", color=GRID, lw=.6); f.set_axisbelow(True)
    fig.text(.645, .030, "V1 minus S1, Δln($S/S_0$)", ha="center")
    for x, y, s in ((.005, .985, "a"), (.262, .985, "b"), (.507, .985, "c"), (.752, .985, "d"), (.005, .50, "e")): letter(fig, x, y, s)
    save(fig, "FigureS1_alternative_explanations"); run_checks("figS1")
if __name__ == "__main__": main()
