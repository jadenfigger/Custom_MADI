"""Figure S2. Repeatability of maps against repeatability of people, and the effect of the aggregation operation."""
from common import *
from verify import run_checks
def main():
    B = bilateral(c2_signal()); T = c2_timing().groupby(["subject", "session", "parcel"])[["T_b2500", "T_b5000"]].mean(); W = c1_T()
    M = [("Connectome 12→27 ms\nb = 2,500", "median, then difference", -losses(B, 2500)[0]), ("Connectome 27→45 ms\nb = 2,500", "median, then difference", -losses(B, 2500)[1]), ("Connectome 27→45 ms\nb = 2,500", "voxel difference, then median", T.T_b2500), ("Connectome 27→45 ms\nb = 5,000", "voxel difference, then median", T.T_b5000)]
    fig = plt.figure(figsize=(180*MM, 118*MM)); g = fig.add_gridspec(1, 4, left=.075, right=.985, top=.86, bottom=.565, wspace=.42)
    for i, (t, s, x) in enumerate(M):
        G = x.unstack("parcel").groupby("session").mean(); u = G.columns.isin(VULNERABLE); a = fig.add_subplot(g[i]); p = G.columns; o = ~p.isin(list(PROXY.values()))
        a.scatter(G.loc[1, o & ~u], G.loc[2, o & ~u], s=12, color=OTH, lw=0); a.scatter(G.loc[1, u], G.loc[2, u], s=13, facecolor="white", edgecolor="#555555", lw=.9, zorder=4)
        for r, q in PROXY.items(): a.plot(G.loc[1, q], G.loc[2, q], "o", ms=5, color=COL[r], mec="white", mew=.6, zorder=5)
        lo, hi = G.values.min(), G.values.max(); d = .08*(hi-lo); a.plot([lo-d, hi+d], [lo-d, hi+d], color="#888888", lw=.6, zorder=0); a.set_xlim(lo-d, hi+d); a.set_ylim(lo-d, hi+d); a.set_aspect("equal"); a.locator_params(nbins=4); a.set_xlabel("Visit 1"); r1, r2 = np.corrcoef(G)[0, 1], np.corrcoef(G.loc[:, ~u])[0, 1]
        a.set_title(t, fontsize=6.5, pad=14); a.text(.5, 1.03, s, transform=a.transAxes, ha="center", fontsize=6, color=MUT, style="italic"); a.text(.04, .97, f"r = {r1:.2f}\n({r2:.2f} without\nopen circles)", transform=a.transAxes, va="top", fontsize=6)
        if i == 0: a.set_ylabel("Visit 2, Δln($S/S_0$)")
    # e: maps against people
    pc = pd.read_csv(C2 / "outputs/results_parcel_summary.csv"); gm = pd.read_csv(C1 / "tables/parcel_group_map.csv"); gm = gm[gm.eligible]; a = fig.add_axes([.40, .10, .585, .315]); rng = np.random.default_rng(0); two = W.xs("ses-02", level="session").index
    R = []
    for b in (2500, 5000): x, y = W[b].xs("ses-01", level="session").loc[two].mean(), W[b].xs("ses-02", level="session").mean(); R.append((f"CDMD 19→49 ms, b = {b:,}", np.corrcoef(x, y)[0, 1], gm[f"ICC_individual_{b}"]))
    for b in (2500, 5000): x = T[f"T_b{b}"].unstack("parcel").groupby("session").mean(); R.append((f"Connectome 27→45 ms, b = {b:,}", np.corrcoef(x)[0, 1], pc[pc.b == b].ICC31))
    for i, (n, r, icc) in enumerate(R): a.scatter(icc, -i+rng.uniform(-.17, .17, len(icc)), s=7, color=OTH, lw=0, alpha=.9); a.plot([icc.median()]*2, [-i-.28, -i+.28], color=INK, lw=2, solid_capstyle="butt"); a.plot(r, -i, "D", ms=5.5, color="#2b7a4b", mec="white", mew=.6, zorder=5); print(f"   {n.replace(chr(8594), chr(45)+chr(62))}: group-map visit r {r:.3f}, median person ICC {icc.median():.3f}")
    a.axvline(0, color="#888888", lw=.6, zorder=0); a.set_yticks(range(0, -4, -1), [r[0] for r in R]); a.tick_params(axis="y", length=0); a.set_xlim(-.95, 1.05); a.set_ylim(-3.6, .6); a.set_xlabel("Repeatability coefficient"); a.grid(axis="x", color=GRID, lw=.6); a.set_axisbelow(True)
    fig.legend([plt.Line2D([], [], marker="D", ls="", ms=5, color="#2b7a4b"), plt.Line2D([], [], marker="|", ls="", ms=8, mew=2, color=INK), plt.Line2D([], [], marker="o", ls="", ms=3, color=OTH)], ["group map, visit 1 vs visit 2 (r)", "ranking people, median parcel (ICC)", "ranking people, single parcels (ICC)"], loc="upper center", bbox_to_anchor=(.62, .475), ncol=3, handletextpad=.2, columnspacing=1.6)
    for x, y, s in ((.005, .985, "a"), (.25, .985, "b"), (.49, .985, "c"), (.735, .985, "d"), (.005, .475, "e")): letter(fig, x, y, s)
    save(fig, "FigureS2_repeatability"); run_checks("figS2")
if __name__ == "__main__": main()
