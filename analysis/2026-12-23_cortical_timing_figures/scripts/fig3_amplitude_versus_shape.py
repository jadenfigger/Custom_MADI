"""Figure 3. Response amplitude versus temporal shape (C2). Exploratory. No model is fitted and no equivalence is tested."""
from common import *
from verify import run_checks
from scipy.interpolate import PchipInterpolator

def share(e, l): return e/(e+l)
def extras(B):
    """Printed only: sensitivity arithmetic quoted in FIGURES.md."""
    for b in (2500, 5000):
        ev, lv = losses(B, b); pe, pl = pooled_b0(B, b); fe, fl_ = floor_subtracted(B, b)
        for n, (x, y) in {"main": (ev, lv), "pooled b0": (pe, pl), "floor subtracted": (fe, fl_)}.items():
            P = pd.concat([x, y], axis=1, keys=["e", "l"]).groupby(level=["subject", "parcel"]).mean(); w = share(P.e, P.l).unstack("parcel"); g = P.groupby("parcel").mean()
            print(f"   b={b} {n}: share of group means " + ", ".join(f"{r} {share(g.e[p], g.l[p]):.3f}" for r, p in PROXY.items()) + f"; V1 share above both S1 and M1 in {int((w[PROXY['V1']] > w[[PROXY['S1'], PROXY['M1']]].max(axis=1)).sum())}/7 people, below both in {int((w[PROXY['V1']] < w[[PROXY['S1'], PROXY['M1']]].min(axis=1)).sum())}/7; r(early, late) over 31 parcels {np.corrcoef(g.e, g.l)[0, 1]:.2f}; share range {share(g.e, g.l).min():.2f}-{share(g.e, g.l).max():.2f}")
        l1 = lv.xs(PROXY["V1"], level="parcel"); print(f"   b={b}: V1 late loss negative in {int((l1 < 0).sum())}/14 visits; all parcels {int((lv < 0).sum())}/{len(lv)}")
def main():
    B = bilateral(c2_signal()); fig = plt.figure(figsize=(180*MM, 196*MM)); name = {v: k for k, v in PROXY.items()}
    GE = {b: tuple(z.groupby("parcel").mean() for z in losses(B, b)) for b in (2500, 5000)}; e, l = GE[2500]; ovis = [p for p in VISUAL if p != PROXY["V1"]]
    # a, b: curves
    a, n = fig.add_axes([.085, .725, .235, .215]), fig.add_axes([.405, .725, .235, .215]); X = [12, 27, 45]
    for p in e.index:
        c = COL[name[p]] if p in name else "#c4c4c4"; k = dict(color=c, lw=1.7 if p in name else .6, zorder=5 if p in name else 2, marker="o" if p in name else None, ms=4, mec="white", mew=.6)
        a.plot(X, [0, e[p], e[p]+l[p]], **k); n.plot(X, [0, share(e, l)[p], 1], **k)
    for q in (a, n): q.set_xticks(X); q.set_xlim(10, 47); q.set_xlabel("Pulse separation Δ (ms)")
    a.set_ylabel("Accumulated log-signal loss"); a.set_ylim(-.004, .125); n.set_ylabel("Fraction of the loss seen by 45 ms"); n.set_ylim(-.03, 1.13); n.set_yticks([0, .2, .4, .6, .8, 1])
    n.annotate("only this point\nis free to vary", (27.6, .70), (30.5, .34), fontsize=6.3, color=MUT, arrowprops=dict(arrowstyle="-", color=MUT, lw=.6), ha="left"); n.text(46.5, 1.045, "fixed at 1", fontsize=6.3, color=MUT, ha="right", va="bottom"); n.text(13.2, -.005, "fixed at 0", fontsize=6.3, color=MUT, va="center")
    a.set_title("b = 2,500 s/mm²", fontweight="bold", pad=4); n.set_title("b = 2,500 s/mm²", fontweight="bold", pad=4); s = share(e, l)
    fig.legend([plt.Line2D([], [], color=COL[r], lw=1.7, marker="o", ms=4, mec="white") for r in PROXY]+[plt.Line2D([], [], color="#c4c4c4", lw=.9)], ["V1 proxy", "S1 proxy", "M1 proxy", "28 other parcels"], loc="upper center", bbox_to_anchor=(.365, .998), ncol=4, columnspacing=1.5, handlelength=1.5, borderpad=0)
    # c: schematic
    bx = fig.add_axes([.688, .705, .305, .262]); bx.set_xticks([]); bx.set_yticks([]); bx.set_facecolor("#f3f1f7"); [sp.set(visible=True, color="#9a8fb5", linestyle=(0, (4, 3)), linewidth=.8) for sp in bx.spines.values()]
    bx.text(.5, .955, "SCHEMATIC, NOT DATA", transform=bx.transAxes, ha="center", va="top", fontsize=6.3, fontweight="bold", color="#6b5b95")
    t = np.linspace(0, 1, 200); f = PchipInterpolator([0, .2, .45, .7, 1], [1, .52, .23, .08, 0])(t); f2 = PchipInterpolator([0, .2, .45, .7, 1], [1, .84, .58, .30, 0])(t); p1, p2, p3 = "#6b5b95", "#a596c8", "#444444"
    s1 = fig.add_axes([.708, .737, .118, .175], facecolor="none"); s2 = fig.add_axes([.858, .737, .118, .175], facecolor="none")
    s1.plot(t, .62+.30*f, color=p2, lw=1.6); s1.plot(t, .18+.66*f, color=p1, lw=1.6); s1.plot(t, .40+.42*f2, color=p3, lw=1.1, ls=(0, (1, 1.2))); s1.set_ylim(0, 1.02)
    s1.text(1, .655, "large stable\npart", fontsize=5.6, color=p2, ha="right", va="bottom"); s1.text(1, .135, "small stable part", fontsize=5.6, color=p1, ha="right", va="top")
    s2.plot(t, 1-f, color=p2, lw=3.4); s2.plot(t, 1-f, color=p1, lw=1.2); s2.plot(t, 1-f2, color=p3, lw=1.1, ls=(0, (1, 1.2))); s2.set_ylim(-.04, 1.42); s2.text(1.0, .22, "different\ntime course", fontsize=5.6, color=p3, ha="right", va="center"); s2.text(.0, 1.38, "shared time course:\ncurves coincide", fontsize=5.6, color=p1, va="top")
    for q, tt in ((s1, "signal"), (s2, "fraction of change")): q.set_xticks([]); q.set_yticks([]); q.set_title(tt, fontsize=6.3, pad=2, color="#444444"); q.set_xlabel("diffusion time", fontsize=6, labelpad=2)
    # d, e: early against late, group means of all parcels
    for ax, b, lim in ((fig.add_axes([.085, .408, .385, .230]), 2500, (.105, .0385)), (fig.add_axes([.590, .408, .375, .230]), 5000, (.215, .0985))):
        e, l = GE[b]; xm, ym = lim
        for sh in (.6, .7, .8, .9):
            k = (1-sh)/sh; x1 = min(xm, ym/k); ax.plot([0, x1], [0, k*x1], color="#d5d5d5", lw=.7, zorder=0); at_top = x1 < xm
            ax.annotate(f"{sh:.1f}", (x1, k*x1), xytext=(0, 1.5) if at_top else (2, 0), textcoords="offset points", fontsize=6, color=MUT, ha="center" if at_top else "left", va="bottom" if at_top else "center", annotation_clip=False)
        oth = [p for p in e.index if p not in VISUAL+SENSORIMOTOR]; ax.scatter(e[oth], l[oth], s=15, color=OTH, lw=0, zorder=2); ax.scatter(e[ovis], l[ovis], s=20, facecolor="white", edgecolor=VIS, lw=1.1, zorder=3); ax.scatter(e["paracentral"], l["paracentral"], s=20, facecolor="white", edgecolor=SMC, lw=1.1, zorder=3)
        P = losses(B, b)
        for r, p in PROXY.items():
            pe, pl = (z.xs(p, level="parcel").groupby("subject").mean() for z in P); ax.errorbar(e[p], l[p], xerr=tci(pe), yerr=tci(pl), color=COL[r], lw=.8, zorder=4); ax.plot(e[p], l[p], "o", ms=5.5, color=COL[r], mec="white", mew=.6, zorder=6)
        off = {2500: dict(V1=(-8, 5), S1=(-7, 5), M1=(-8, -10)), 5000: dict(V1=(-8, 5), S1=(9, -10), M1=(-8, 5))}[b]
        for r, p in PROXY.items(): ax.annotate(r, (e[p], l[p]), xytext=off[r], textcoords="offset points", color=COL[r], fontweight="bold", fontsize=7, ha="center", zorder=7)
        for p, lb, o in (("lateraloccipital", "lateral occipital", (-4, -9) if b == 2500 else (21, -9)), ("cuneus", "cuneus", (9, -9) if b == 2500 else (14, 3)), ("lingual", "lingual", (0, 6))): ax.annotate(lb, (e[p], l[p]), xytext=o, textcoords="offset points", fontsize=5.8, color=VIS, ha="center")
        ax.set_xlim(0, xm); ax.set_ylim(-.05*ym, ym); ax.axhline(0, color="#888888", lw=.6, zorder=0); ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(.02 if b == 2500 else .05)); ax.set_xlabel(f"Early log-signal loss, {START[b]}→27 ms"); ax.set_ylabel("Late log-signal loss, 27→45 ms"); ax.set_title(f"b = {b:,} s/mm²", fontweight="bold", pad=11)
        u = .06*xm; cx, cy = .13*xm, .80*ym; ax.annotate("", (cx+u, cy-u), (cx-u, cy+u), arrowprops=dict(arrowstyle="<->", color=INK, lw=.8, shrinkA=0, shrinkB=0)); ax.text(cx+u*1.25, cy+.02*ym, "direction of error in\nthe shared 27 ms point", fontsize=5.8, color=INK, va="center")
    # f: individual visits, instability of the ratio
    f_ = fig.add_axes([.085, .062, .385, .225]); ev, lv = losses(B, 2500); T, S = ev+lv, share(ev, lv); par = T.index.get_level_values("parcel"); g = ~par.isin(list(PROXY.values())); lo, hi = .35, 1.45
    f_.scatter(T[g], S[g].clip(lo, hi), s=5, color="#cfcfcf", lw=0, zorder=1); f_.axhline(1, color="#888888", lw=.6, zorder=0)
    for r, p in PROXY.items(): f_.scatter(T[par == p], S[par == p], s=15, color=COL[r], alpha=.8, lw=0, zorder=3)
    f_.text(.158, 1.40, "above 1: signal rose from 27 to 45 ms", fontsize=6, color=MUT, ha="right", va="bottom"); f_.set_ylim(lo-.02, hi+.02); f_.set_xlim(0, .16); f_.set_xlabel("Total log-signal loss, 12→45 ms (single visits)"); f_.set_ylabel("Early share of the loss"); f_.set_title("b = 2,500 s/mm²", fontweight="bold", pad=4)
    noff = int(((S[g] < lo) | (S[g] > hi)).sum())
    # g: the same share, four ways
    h = fig.add_axes([.625, .062, .34, .200]); y = 0; yt, yl = [], []
    for b in (2500, 5000):
        ev, lv = losses(B, b); pe_, pl_ = pooled_b0(B, b); fe_, fl_ = floor_subtracted(B, b)
        for r, p in PROXY.items():
            pe, pl = (z.xs(p, level="parcel").groupby("subject").mean() for z in (ev, lv)); loo = [share(pe.drop(i).mean(), pl.drop(i).mean()) for i in pe.index]; c = COL[r]
            h.plot([min(loo), max(loo)], [y, y], color=c, lw=2.2, alpha=.45, solid_capstyle="butt"); h.plot(share(pe.mean(), pl.mean()), y, "o", ms=5.5, color=c, mec="white", mew=.6, zorder=4); h.plot(share(pe, pl).mean(), y, "D", ms=3.6, mfc="white", mec=c, mew=.9, zorder=3)
            h.plot(share(pe_.xs(p, level="parcel").mean(), pl_.xs(p, level="parcel").mean()), y, "x", ms=4.5, color=c, mew=1.2, zorder=5); h.plot(share(fe_.xs(p, level="parcel").mean(), fl_.xs(p, level="parcel").mean()), y, "^", ms=4.2, color=c, mec="white", mew=.4, zorder=5); yt.append(y); yl.append(r); y -= 1
        h.text(.425, y+3.62, f"b = {b:,}", fontsize=6.5, fontweight="bold", va="center"); y -= .9
    h.set_yticks(yt, yl); h.tick_params(axis="y", length=0); h.set_xlim(.42, 1.0); h.set_ylim(y+1.3, .95); h.set_xlabel("Early share of the loss"); h.grid(axis="x", color=GRID, lw=.6); h.set_axisbelow(True)
    k = [plt.Line2D([], [], marker="o", ls="-", lw=2.2, alpha=.9, ms=5, color="#666666"), plt.Line2D([], [], marker="D", ls="", ms=3.6, mfc="white", mec="#666666"), plt.Line2D([], [], marker="x", ls="", ms=4.5, color="#666666", mew=1.2), plt.Line2D([], [], marker="^", ls="", ms=4.2, color="#666666", mec="white", mew=.4)]
    h.legend(k, ["ratio of group means (leave-one-person-out range)", "mean of seven person ratios", "ratio of means, b = 0 pooled across series (approx.)", "ratio of means, noise floor subtracted (approx.)"], loc="lower left", bbox_to_anchor=(-.02, 1.0), labelspacing=.25, borderpad=0, handlelength=1.6)
    for x, yy, q in ((.005, .970, "a"), (.335, .970, "b"), (.660, .970, "c"), (.005, .675, "d"), (.51, .675, "e"), (.005, .335, "f"), (.51, .335, "g")): letter(fig, x, yy, q)
    save(fig, "Figure3_amplitude_versus_shape"); print(f"   grey visit points outside plotted share range (drawn at the edge): {noff} of {int(g.sum())}; minimum total loss {T.min():.4f}"); extras(B); run_checks("fig3")
if __name__ == "__main__": main()
