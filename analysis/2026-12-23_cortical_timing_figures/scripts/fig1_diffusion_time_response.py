"""Figure 1. Regional diffusion-time response, Connectome 2.0 (C2)."""
from common import *
from verify import run_checks

def compute():
    B = bilateral(c2_signal()); P = B.groupby(level=["subject", "parcel"]).mean()        # person = mean of two visits (log signal)
    return B, P

def main():
    B, P = compute(); x = {r: P.xs(p, level="parcel") for r, p in PROXY.items()}; xv = {r: B.xs(p, level="parcel") for r, p in PROXY.items()}
    fig = plt.figure(figsize=(180*MM, 178*MM)); L, Rr = .097, .985
    g1 = fig.add_gridspec(1, 3, left=L, right=Rr, top=.925, bottom=.715, wspace=.30); g2 = fig.add_gridspec(1, 3, left=L, right=Rr, top=.625, bottom=.415, wspace=.30)
    g3 = fig.add_gridspec(1, 4, left=L, right=Rr, top=.292, bottom=.062, wspace=.52, width_ratios=[1, 1, 1.12, 1.25])
    span = .62                                                                            # identical log range in every panel of row a
    for j, b in enumerate((1000, 2500, 5000)):
        D = [START[b], 27, 45]; a, c = fig.add_subplot(g1[j]), fig.add_subplot(g2[j]); allv = np.array([[x[r][(b, d)].mean() for d in D] for r in PROXY]); mid = (allv.max()+allv.min())/2
        for r in PROXY:
            Y = np.array([x[r][(b, d)].values for d in D]); m = Y.mean(1); Z = Y - Y[0]
            a.plot(D, np.exp(Y), color=COL[r], lw=.5, alpha=.32); a.plot(D, np.exp(m), "-o", color=COL[r], lw=1.6, ms=4, mec="white", mew=.6, zorder=5)
            c.plot(D, Z, color=COL[r], lw=.5, alpha=.32); c.plot(D, Z.mean(1), "-o", color=COL[r], lw=1.6, ms=4, mec="white", mew=.6, zorder=5)
        a.set_yscale("log"); a.set_ylim(np.exp(mid-span/2), np.exp(mid+span/2)); t = {1000: (.35, .4, .45, .5, .55), 2500: (.14, .16, .18, .2, .22), 5000: (.05, .06, .07, .08)}[b]
        a.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(t)); a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}")); a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        a.set_title(f"b = {b:,} s/mm²", pad=5, fontweight="bold"); c.axhline(0, color="#888888", lw=.6, zorder=0)
        c.set_ylim({1000: (-.024, .036), 2500: (-.135, .012), 5000: (-.28, .025)}[b])
        for q in (a, c): q.set_xlim(9, 48); q.set_xticks(D); q.yaxis.set_label_coords(-.225, .5)
        c.set_xlabel("Pulse separation Δ (ms)")
        if j == 0: a.set_ylabel("Normalized signal $S/S_0$\n(log axis, equal spans)"); c.set_ylabel("Change in ln($S/S_0$)\nsince the shortest Δ")
    h = [plt.Line2D([], [], color=COL[r], marker="o", ms=4, lw=1.6, mec="white", mew=.6) for r in PROXY]; fig.legend(h, LABEL.values(), loc="upper center", bbox_to_anchor=(.53, 1.0), ncol=3, columnspacing=2.2, handlelength=1.8)
    fig.text(.985, .643, "vertical scales differ between panels in b", ha="right", fontsize=6, color=MUT, style="italic")
    # c, d: interval change at b = 2500
    a, d_, e_, f_ = (fig.add_subplot(g3[k]) for k in range(4)); b = 2500; res = c2_results()["early_late"][str(b)]["regions"]
    for i, r in enumerate(PROXY):
        for k, (lo, hi) in enumerate(((12, 27), (27, 45))):
            v = (x[r][(b, hi)] - x[r][(b, lo)]).values; pos = k*4 + i; jit = np.linspace(-.24, .24, 7)
            pct = 100*(1-np.exp(v)); a.scatter(pos+jit, pct, s=7, color=COL[r], alpha=.45, lw=0); a.plot([pos-.34, pos+.34], [100*(1-np.exp(v.mean()))]*2, color=COL[r], lw=1.8, solid_capstyle="butt")
            rate = v/(hi-lo)*1e3; s = res[r][("early", "late")[k]]; d_.scatter(pos+jit, rate, s=7, color=COL[r], alpha=.45, lw=0)
            d_.errorbar(pos, s["mean"], yerr=[[s["mean"]-s["ci975"][0]], [s["ci975"][1]-s["mean"]]], color=COL[r], lw=1, capsize=0, zorder=4); d_.plot(pos, s["mean"], "o", ms=4, color=COL[r], mec="white", mew=.6, zorder=5)
    for q in (a, d_): q.set_xticks([1, 5], ["12→27 ms", "27→45 ms"]); q.tick_params(axis="x", length=0); q.axhline(0, color="#888888", lw=.6, zorder=0); q.set_xlim(-.7, 6.7)
    a.set_ylabel("Signal lost in the interval (%)"); d_.set_ylabel("Slope of ln($S/S_0$) ($10^{-3}$ ms$^{-1}$)"); a.set_ylim(-1.2, 9.8); d_.set_ylim(-6.6, .8)
    # e: repeat visits
    for r in PROXY:
        for (lo, hi), mk in (((12, 27), dict(color=COL[r], lw=0, alpha=.85)), ((27, 45), dict(facecolor="white", edgecolor=COL[r], linewidth=.9))):
            w = 100*(1-np.exp((xv[r][(b, hi)]-xv[r][(b, lo)]).unstack("session"))); e_.scatter(w[1], w[2], s=12, zorder=3, **mk)
    e_.plot([-1, 10], [-1, 10], color="#888888", lw=.6, zorder=0); e_.set_xlim(-1.2, 9.8); e_.set_ylim(-1.2, 9.8); e_.set_aspect("equal"); e_.set_xticks([0, 4, 8]); e_.set_yticks([0, 4, 8])
    e_.set_xlabel("Visit 1 loss (%)"); e_.set_ylabel("Visit 2 loss (%)"); hh = [plt.Line2D([], [], marker="o", ls="", ms=3.5, color="#666666", mec="none"), plt.Line2D([], [], marker="o", ls="", ms=3.5, mfc="white", mec="#666666")]
    e_.legend(hh, ["12→27 ms", "27→45 ms"], loc="upper left", bbox_to_anchor=(-.06, 1.17), handletextpad=.1, borderpad=0, labelspacing=.25, ncol=1)
    # f: contrast against b
    for j, bb in enumerate((1000, 2500, 5000)):
        for k, (lo, hi) in enumerate(((START[bb], 27), (27, 45))):
            q = {r: (x[r][(bb, hi)]-x[r][(bb, lo)])/(hi-lo)*1e3 for r in PROXY}; v = (q["V1"] - (q["S1"]+q["M1"])/2).values; pos = j + (k-.5)*.36
            f_.scatter(pos+np.linspace(-.09, .09, 7), v, s=7, color="#777777" if k == 0 else "white", edgecolor="#777777", linewidth=.5, alpha=.7, zorder=2)
            f_.errorbar(pos, v.mean(), yerr=tci(v), color=INK, lw=1, zorder=4); f_.plot(pos, v.mean(), "o", ms=4.4, color=INK, mfc=INK if k == 0 else "white", mew=.9, zorder=5)
    f_.axhline(0, color="#888888", lw=.6, zorder=0); f_.set_xticks(range(3), ["1,000", "2,500", "5,000"]); f_.set_xlabel("b (s/mm²)"); f_.set_ylabel("V1 minus mean of S1, M1\n(slope difference, $10^{-3}$ ms$^{-1}$)"); f_.set_xlim(-.5, 2.5); f_.set_ylim(-.9, 9)
    f_.legend([plt.Line2D([], [], marker="o", ls="", ms=4, color=INK), plt.Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec=INK)], ["first interval (to 27 ms)", "27→45 ms"], loc="upper left", bbox_to_anchor=(-.02, 1.1), handletextpad=.1, borderpad=0, labelspacing=.25)
    for q, (X, Y, s) in zip(range(6), ((.005, .965, "a"), (.005, .655, "b"), (.005, .345, "c"), (.262, .345, "d"), (.492, .345, "e"), (.735, .345, "f"))): letter(fig, X, Y, s)
    fig.text(.097, .322, "b = 2,500 s/mm²", fontsize=6.5, color=MUT); save(fig, "Figure1_diffusion_time_response"); run_checks("fig1")

if __name__ == "__main__": main()
