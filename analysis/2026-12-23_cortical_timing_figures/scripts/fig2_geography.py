"""Figure 2. Cortical geography and cross-dataset consistency (C1 = CDMD, C2 = Connectome 2.0)."""
from common import *
from verify import run_checks
from matplotlib.colors import Normalize, to_rgb
from scipy.stats import spearmanr
from concurrent.futures import ProcessPoolExecutor
CM, NORM = plt.cm.PRGn, Normalize(-.08, .08); OUT = [(VISUAL, to_rgb(VIS)), (SENSORIMOTOR, to_rgb(SMC))]

def maps():
    """(atlas, centred group map per hemisphere parcel, cortical mean, label)"""
    L, W = c2_signal(), c1_T(); o = []
    for key, atl, m in (("c1", "DK", W[5000].xs("ses-01", level="session").mean()), ("early5", "DKT", c2_T(L, 5000, 15, 27).mean()), ("late5", "DKT", c2_T(L, 5000, 27, 45).mean()), ("early25", "DKT", c2_T(L, 2500, 12, 27).mean())):
        o.append((atl, m - m.mean(), m.mean()))
    return o
def draw(h):
    """Render one hemisphere; images are cached in the system temp directory, keyed by map values and renderer source."""
    import hashlib, pickle, tempfile
    key = hashlib.sha256(b"".join([(HERE / "scripts/surface.py").read_bytes(), h.encode(), str(sorted(c1_eligibility().items())).encode(), repr(OUT).encode(), str((NORM.vmin, NORM.vmax, CM.name)).encode()] + [np.round(m[h].values, 12).tobytes() for _, m, _ in maps()])).hexdigest()[:20]
    f = Path(tempfile.gettempdir()) / f"cortical_timing_{h}_{key}.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    o = _draw(h); pickle.dump(o, open(f, "wb")); return o
def _draw(h):
    from surface import Hemi
    H = Hemi(h); el = c1_eligibility(); miss = [p for (a, p), e in el.items() if a == h and not e]
    return [{v: H.render(a, m[h].to_dict(), CM, NORM, v, missing=miss if a == "DK" else (), outline=OUT) for v in ("lateral", "medial")} for a, m, _ in maps()]

def main():
    M = maps()
    with ProcessPoolExecutor(2) as ex: IL, IR = ex.map(draw, "LR")
    fig = plt.figure(figsize=(180*MM, 212*MM)); x0, w, top, h = .165, .182, .972, .098
    lab = [("CDMD", "19→49 ms", "b = 5,000", "n = 14, one scan"), ("Connectome 2.0", "15→27 ms", "b = 5,000", "n = 7, two visits"), ("Connectome 2.0", "27→45 ms", "b = 5,000", "n = 7, two visits"), ("Connectome 2.0", "12→27 ms", "b = 2,500", "n = 7, two visits")]
    for i in range(4):
        for j, (S, v) in enumerate(((IL, "lateral"), (IL, "medial"), (IR, "medial"), (IR, "lateral"))):
            a = fig.add_axes([x0+j*(w+.004), top-.012-(i+1)*h, w, h-.004]); a.imshow(S[i][v], interpolation="antialiased"); a.axis("off")
            if i == 0: a.set_title(("Left", "Left", "Right", "Right")[j] + " " + v, fontsize=6.5, color=MUT, pad=1)
        y = top-.012-(i+.5)*h
        for k, (t, kw) in enumerate(((lab[i][0], dict(fontweight="bold")), (lab[i][1] + ", " + lab[i][2], {}), (lab[i][3], dict(color=MUT, fontsize=6)), (f"cortical mean {M[i][2]:+.3f}".replace("-", "−"), dict(color=MUT, fontsize=6)))): fig.text(.030, y+.021-k*.0142, t, va="center", **kw)
    c = fig.add_axes([.935, .70, .012, .16]); cb = fig.colorbar(plt.cm.ScalarMappable(NORM, CM), cax=c, extend="both", ticks=[-.08, -.04, 0, .04, .08]); cb.outline.set_linewidth(.4); cb.ax.set_yticklabels(["−0.08", "−0.04", "0", "+0.04", "+0.08"]); cb.ax.tick_params(size=2, labelsize=6)
    fig.text(.941, .885, "Δln($S/S_0$)\nminus\ncortical mean", ha="center", va="bottom", fontsize=6); fig.text(.941, .872, "retains more", ha="center", fontsize=5.8, color=MUT); fig.text(.941, .682, "loses more", ha="center", fontsize=5.8, color=MUT)
    k = fig.add_axes([.165, .553, .76, .014]); k.axis("off"); k.set_xlim(0, 100); k.set_ylim(0, 1)
    k.add_patch(plt.Rectangle((4, .15), 4, .7, fill=False, ec=VIS, lw=1.4)); k.text(9, .5, "visual set", va="center", fontsize=6.5); k.add_patch(plt.Rectangle((26, .15), 4, .7, fill=False, ec=SMC, lw=1.4)); k.text(31, .5, "sensorimotor set", va="center", fontsize=6.5)
    k.add_patch(plt.Rectangle((55, .15), 4, .7, fc="#cccccc", ec="#737373", hatch="///////", lw=.4)); k.text(60, .5, "not eligible in CDMD", va="center", fontsize=6.5); k.add_patch(plt.Rectangle((84, .15), 4, .7, fc="#e3e3e3", ec="#999999", lw=.4)); k.text(89, .5, "medial wall", va="center", fontsize=6.5)
    # b: participant contrasts
    L, W = c2_signal(), c1_T(); a = fig.add_axes([.088, .352, .897, .150]); cols = []
    for b in (5000, 2500):
        cols += [("CDMD\n19→49 ms", W[b].xs("ses-01", level="session")), ("CDMD repeat\n19→49 ms", W[b].xs("ses-02", level="session")), (f"Connectome\n{START[b]}→27 ms", c2_T(L, b, START[b], 27)), ("Connectome\n27→45 ms", c2_T(L, b, 27, 45))]
    ticks = []; pos = 0
    for i, (n, d) in enumerate(cols):
        if i == 4: a.axvline(pos-.28, color="#cccccc", lw=.6); pos += .45
        v, s = set_contrast(d); N = len(v); o = np.linspace(-.13, .13, N)
        for q, (y, cc) in enumerate(((v, VIS), (s, SMC))):
            X = pos + q*.42; a.scatter(X+o, y, s=9, color=cc if "repeat" not in n else "white", edgecolor=cc, linewidth=.7, alpha=.75, zorder=3); a.plot([X-.17, X+.17], [y.mean()]*2, color=cc, lw=2, zorder=4, solid_capstyle="butt"); a.text(X, .127, f"{(y > 0).sum()}/{N}", ha="center", fontsize=6, color=cc)
        ticks.append(pos+.21); pos += 1.1
    a.axhline(0, color="#888888", lw=.6, zorder=0); a.set_xticks(ticks, [c_[0] for c_ in cols]); a.tick_params(axis="x", length=0); a.set_ylim(-.052, .125); a.set_yticks([-.05, 0, .05, .1]); a.set_xlim(-.35, pos-.35); a.set_ylabel("Set minus remaining cortex,\nΔln($S/S_0$)")
    a.text(np.mean(ticks[:4]), .147, "b = 5,000 s/mm²", ha="center", fontweight="bold"); a.text(np.mean(ticks[4:]), .147, "b = 2,500 s/mm²", ha="center", fontweight="bold")
    a.legend([plt.Line2D([], [], marker="o", ls="", ms=4, color=VIS), plt.Line2D([], [], marker="o", ls="", ms=4, color=SMC)], ["visual set", "sensorimotor set"], loc="upper center", bbox_to_anchor=(.485, 1.215), handletextpad=.1, borderpad=0, columnspacing=1.4, ncol=2)
    # c: matched parcels
    g1 = W[5000].xs("ses-01", level="session").mean(); axs = [fig.add_axes([.088, .058, .165, .185]), fig.add_axes([.325, .058, .165, .185])]
    for ax, (z0, z1) in zip(axs, ((15, 27), (27, 45))):
        g2 = c2_T(L, 5000, z0, z1).mean(); g2.index.names = g1.index.names; m = pd.concat([g1, g2], axis=1, join="inner", keys=["x", "y"]); p = m.index.get_level_values(1); vul = p.isin(VULNERABLE)
        for sel, cc, zz in ((~p.isin(VISUAL+SENSORIMOTOR), OTH, 2), (p.isin(SENSORIMOTOR), SMC, 3), (p.isin(VISUAL), VIS, 4)):
            q = sel & ~vul; ax.scatter(m.x[q], m.y[q], s=13, color=cc, lw=0, zorder=zz, alpha=.9); q = sel & vul; ax.scatter(m.x[q], m.y[q], s=11, facecolor="white", edgecolor=cc, lw=.8, zorder=zz)
        r, r0 = spearmanr(m.x, m.y)[0], spearmanr(m.x[~p.isin(VISUAL)], m.y[~p.isin(VISUAL)])[0]
        ax.text(.03, 1.015, f"ρ = {r:.2f}  ({r0:.2f} without visual)", transform=ax.transAxes, fontsize=6.2, va="bottom"); ax.set_ylabel(f"Connectome {z0}→{z1} ms", labelpad=2); ax.set_xticks([-.2, -.15, -.1, -.05], ["", "−0.15", "−0.10", "−0.05"]); ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(.05 if z0 == 15 else .02)); ax.margins(.06)
    fig.text(.29, .012, "CDMD 19→49 ms, Δln($S/S_0$), b = 5,000 s/mm²", ha="center", fontsize=7)
    # d: does the proxy contrast repeat?
    t2 = c2_timing().groupby(["subject", "session", "parcel"]).T_b5000.mean().unstack("parcel")      # C2 primary metric (median of voxel differences), as in its affiliation test
    wb = W[5000].T.groupby(level="parcel").mean().T; rep = wb.xs("ses-02", level="session").index
    ax1, ax2 = fig.add_axes([.60, .058, .165, .185]), fig.add_axes([.815, .058, .165, .185])
    for ax, d, ids, ttl in ((ax1, wb, rep, "CDMD 19→49 ms"), (ax2, t2, range(1, 8), "Connectome 27→45 ms")):
        ses = d.index.get_level_values(1).unique()[:2]
        for q, (r, cc) in enumerate((("V1", VIS), ("M1", COL["M1"]))):
            y = (d[PROXY[r]] - d[PROXY["S1"]]).unstack().loc[list(ids), list(ses)]; X = np.array([0, 1]) + q*1.7; ax.plot(X, y.T.values, "-o", color=cc, lw=.8, ms=3, mec="white", mew=.3, alpha=.9)
        ax.axhline(0, color="#888888", lw=.6, zorder=0); ax.set_xticks([0, 1, 1.7, 2.7], ["1", "2", "1", "2"]); ax.set_xlim(-.3, 3); ax.set_ylim(-.14, .17); ax.set_title(ttl, fontsize=6.5, pad=3); ax.set_xlabel("Visit")
        ax.text(.5, -.132, "V1 − S1", color=VIS, ha="center", fontsize=6.5); ax.text(2.2, -.132, "M1 − S1", color=COL["M1"], ha="center", fontsize=6.5)
    ax1.set_ylabel("Proxy difference, Δln($S/S_0$)", labelpad=1); ax2.set_yticklabels([])
    for X, Y, s in ((.005, .985, "a"), (.005, .538, "b"), (.005, .275, "c"), (.525, .275, "d")): letter(fig, X, Y, s)
    save(fig, "Figure2_cortical_geography"); run_checks("fig2")

if __name__ == "__main__": main()
