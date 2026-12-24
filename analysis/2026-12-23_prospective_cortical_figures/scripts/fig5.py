"""Figure 5: response amplitude versus temporal dynamics."""
import json, numpy as np
from style import *
from temporal import *
from matplotlib.patches import Polygon, FancyArrowPatch, Arc
SIM = json.load(open(H / "outputs/sim.json")); tt = np.geomspace(7.5, 105, 300); NOW = [12, 27, 45]; XT = [8, 12, 19, 27, 45, 70, 100]
fig = plt.figure(figsize=(W, 8.3)); tag(fig, "Figure 5 | Do cortical regions differ in response size or in response timing?")
def logx(ax, lab=True, ticks=XT):
    ax.set_xscale("log"); ax.set_xlim(7.4, 108); ax.set_xticks(ticks, [str(x) for x in ticks]); ax.minorticks_off()
    if lab: ax.set_xlabel("Diffusion time \u0394 (ms)")

# ------------------------------------------------------------------ a: composition bars and absolute signal
ax = fig.add_axes([.110, .812, .128, .098]); flabel(fig, .012, .957, "a")
for i, r in enumerate(RG[::-1]):
    ax.barh(i, a_[r], color="#d4d4d4", height=.52); ax.barh(i, c_[r], left=a_[r] + .0012, color=COL[r], height=.52); ax.text(.0035, i, f"{a_[r]:.3f}", va="center", fontsize=5.8, color=MUT); ax.text(a_[r] + c_[r] + .005, i, f"{c_[r]:.4f}", va="center", fontsize=5.8)
ax.set_yticks(range(3), [NAME[r] for r in RG[::-1]]); ax.tick_params(axis="y", length=0); ax.set_xlim(0, .222); ax.set_xticks([0, .1, .2]); ax.set_xlabel("Normalized signal at 12 ms"); ax.spines["left"].set_visible(False)
ax.set_title("Stable part $a$ and\nresponding part $c$", fontsize=6.8)
ax = fig.add_axes([.340, .812, .200, .118]); ax.set_title("Signal under a shared response (model A)", fontsize=6.8)
for r in RG:
    ax.plot(tt, curve("A", r, tt), color=COL[r]); m = AN["C2"][r]["2500"]; y = [m[str(t)]["mean"] for t in NOW]; e = [m[str(t)]["se"] for t in NOW]
    ax.errorbar(NOW, y, e, fmt="D", ms=3.6, mfc="white", mec=INK, ecolor=INK, elinewidth=.6, mew=.7, zorder=4); ax.text(112, curve("A", r, 100.) + {"V1": -.0022, "S1": 0, "M1": .0022}[r], r, color=INK, fontsize=6.4, va="center")
logx(ax); ax.set_ylabel("Signal $E$, b = 2,500"); ax.set_ylim(.143, .194)
ax.plot([], [], color=MUT, label="model curve"); ax.plot([], [], "D", mfc="white", mec=INK, ms=3.6, label="measured, C2 (\u00b1SE)"); ax.legend(loc="upper right", handlelength=1.4, borderaxespad=0)

# ------------------------------------------------------------------ b: increments plane
ax = fig.add_axes([.660, .812, .322, .118]); flabel(fig, .600, .957, "b"); ax.set_title("Two increments separate size from shape", fontsize=6.8)
for tau, lab in ((5.5, "5.5"), (11, "11"), (22, "22"), (1e6, "\u221e")):
    d = np.array(increments(f_exp(T3, tau))); d = d / d[0]; x = min(17.5, 6.3 / d[1]); ax.plot([0, x], [0, x * d[1]], color=LINE if tau != 11 else MUT, lw=.7 if tau != 11 else 1, zorder=1); ax.text(x + (.2 if x > 17 else 0), x * d[1], ("\u03c4 = " if tau == 1e6 else "") + lab, fontsize=5.8, color=MUT, va="center" if x > 17 else "bottom", ha="left" if x > 17 else "center")
P = {r: 1e3 * np.array(increments(curve("A", r, T3))) for r in RG}; PB = 1e3 * np.array(increments(curve("B", "V1", T3)))
ax.add_patch(Polygon([(0, 0), P["M1"], PB], fc=mix(COL["V1"], .16), ec="none", zorder=0))
ax.annotate("", PB, (0, 0), arrowprops=dict(arrowstyle="-|>", color=COL["V1"], lw=1.1, ls=(0, (3, 1.5)), shrinkA=0, shrinkB=0, mutation_scale=7)); ax.annotate("", P["M1"], (0, 0), arrowprops=dict(arrowstyle="-|>", color=COL["M1"], lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=7))
for r in RG:
    k = AN["C2"][r]["2500"]["increments"]; ax.errorbar(1e3 * k["12-27"]["mean"], 1e3 * k["27-45"]["mean"], 1e3 * k["27-45"]["se"], 1e3 * k["12-27"]["se"], fmt="D", ms=3.8, mfc="white", mec=INK, ecolor=INK, elinewidth=.6, mew=.7, zorder=5)
    if r != "V1" or True: ax.plot(*P[r], MK[r], color=COL[r], ms=4.6, mec="white", mew=.6, zorder=6)
ax.text(P["V1"][0] + 1.25, P["V1"][1] - .72, "V1", fontsize=6.4, ha="center"); ax.text(P["S1"][0] - .5, P["S1"][1] + .45, "S1", fontsize=6.4, ha="center"); ax.text(P["M1"][0] + .2, P["M1"][1] + .45, "M1", fontsize=6.4, ha="center")
ax.annotate("V1 if its response\nwere twice as slow", PB, (.3, 4.25), fontsize=5.8, color=INK, ha="left", arrowprops=dict(arrowstyle="-", lw=.5, color=MUT, shrinkB=2)); ax.text(19.2, 6.55, "shaded area = half of\n|$u_r v_s - v_r u_s$|", fontsize=5.8, color=MUT, ha="right", va="top")
ax.set_xlim(0, 19.2); ax.set_ylim(-.3, 6.6); ax.set_xticks([0, 5, 10, 15]); ax.set_xlabel("Early increment  $u$ = E(12) \u2212 E(27)   (\u00d710\u00b3)"); ax.set_ylabel("Late increment  (\u00d710\u00b3)\n$v$ = E(27) \u2212 E(45)")

# ------------------------------------------------------------------ c: rescaled curves for three models
flabel(fig, .012, .754, "c"); T = {"A": ("A  Shared response", "one time constant everywhere"), "B": ("B  Regional dynamics", "visual time constant doubled"), "C": ("C  Two populations", "regional mixture; identical to B at 12, 27 and 45 ms")}
LS = {"V1": "-", "S1": (0, (4, 1.6)), "M1": (0, (1.2, 1.4))}
for j, m in enumerate("ABC"):
    ax = fig.add_axes([.075 + .313 * j, .578, .275, .126]); ax.axvspan(12, 45, color="#f4f4f4", zorder=0, lw=0); ax.axhline(1, color=LINE, lw=.6, zorder=1)
    for r in RG:
        s = lambda t: (curve(m, r, 12.) - curve(m, r, t)) / (curve(m, r, 12.) - curve(m, r, 45.)); ax.plot(tt, s(tt), color=COL[r], ls=LS[r], lw=1.5, zorder=2 + (r != "V1")); ax.plot(NOW, s(np.array(NOW, float)), MK[r], color=COL[r], ms=4.2, mec="white", mew=.6, zorder=5)
    ax.set_title(f"$\\bf{{{T[m][0][0]}}}$ {T[m][0][1:]}\n", fontsize=7.2, pad=2); ax.text(0, 1.03, T[m][1], transform=ax.transAxes, fontsize=6.2, color=MUT); logx(ax); ax.set_ylim(-.75, 1.75); ax.set_yticks([-.5, 0, .5, 1, 1.5])
    if j == 0:
        ax.set_ylabel("Share of the 12\u219245 ms\nchange completed"); ax.text(23, -.62, "times sampled so far", fontsize=5.8, color=MUT, ha="center")
        for i, r in enumerate(RG): ax.plot([52, 66], [.42 - .27 * i] * 2, color=COL[r], ls=LS[r], lw=1.5); ax.plot(59, .42 - .27 * i, MK[r], color=COL[r], ms=3.8, mec="white", mew=.5); ax.text(70, .42 - .27 * i, r, fontsize=6.2, va="center")
    else: ax.set_yticklabels([])

# ------------------------------------------------------------------ d: held-out separation and precision
flabel(fig, .012, .511, "d"); cand = np.array([8, 19, 27, 35, 70, 100.])
def se_diff(n, t): k = te_factor(max(t, 45.)); return ((2 * SD_PT ** 2 + 2 * (SD_T * k) ** 2 / 2) / n) ** .5
for j, r in enumerate(("V1", "M1")):
    ax = fig.add_axes([.075 + .313 * j, .354, .275, .122]); ax.axhline(0, color=INK, lw=.9); ax.axvspan(12, 45, color="#f4f4f4", zorder=0, lw=0)
    for m, ls, cc in (("B", (0, (4, 1.6)), INK), ("C", "-", COL[r])):
        if m == "B" and r != "V1": continue
        y = 1e3 * (curve(m, r, tt) - curve("A", r, tt)); ax.plot(tt, y, ls=ls, color=cc, lw=1.4)
    for t in cand: s = 1.96e3 * se_diff(24, t); ax.plot([t, t], [-s, s], color="#9a9a9a", lw=3.2, solid_capstyle="butt", zorder=3, alpha=.85)
    ax.set_title(f"{NAME[r]}: departure from model A", fontsize=6.8); logx(ax)
    if r == "V1": ax.set_ylim(-3, 3); ax.set_ylabel("Difference in E from\nmodel A (\u00d710\u00b3)"); [ax.plot([13.2, 15.6], [y] * 2, color=q, ls=z, lw=1.3) for y, q, z in ((2.62, COL["V1"], "-"), (1.98, INK, (0, (4, 1.6))))]; [ax.text(16.6, y, w, fontsize=6, va="center") for y, w in ((2.62, "model C"), (1.98, "model B"))]; ax.plot([14.4] * 2, [1.12, 1.56], color="#9a9a9a", lw=3.2, solid_capstyle="butt"); ax.text(16.6, 1.34, "95% range of the mean, n = 24", fontsize=6, va="center")
    else: ax.set_ylim(-10.5, 10.5); ax.text(10.1, 6.6, "model C", fontsize=6); ax.text(105, 9.9, "vertical scale is 3.5 times the visual panel", fontsize=5.8, color=MUT, ha="right", va="top")
SN = json.load(open(H / "outputs/sensitivity.json")); ax = fig.add_axes([.752, .354, .178, .122]); ns = [int(k) for k in SIM["angle_ci"]]; ax.set_title("Precision of the direction", fontsize=6.8)
for r, al in (("V1", .22), ("M1", .30)):
    q = np.array([SIM["angle_ci"][str(n)][r] for n in ns]); ax.fill_between(ns, q[:, 0], q[:, 2], color=mix(COL[r], .30 if r == "V1" else .55), lw=0, zorder=2 + (r == "M1"))
for tau, l in ((5.5, "\u03c4 = 5.5 ms"), (11, "11"), (22, "22")): g = angle_deg(*increments(f_exp(T3, tau))); ax.axhline(g, color=MUT, lw=.7, ls=(0, (2, 1.5)), zorder=5); ax.text(61, g, l, fontsize=5.8, color=MUT, va="center", clip_on=False)
ax.set_xlim(6, 60); ax.set_xticks([7, 24, 40, 60]); ax.set_ylim(0, 46); ax.set_yticks([0, 15, 30, 45]); [ax.plot(7, SN[k]["2500"]["V1"]["angle_linear"], "D", ms=4.2, mfc="white", mec=INK, mew=.9, zorder=7, clip_on=False) for k in SN if k in ("as acquired", "b0 pooled")]; ax.text(10, SN["b0 pooled"]["2500"]["V1"]["angle_linear"], "measured, b = 0 pooled", fontsize=5.8, va="center"); ax.set_xlabel("Participants, two visits each"); ax.set_ylabel("Direction in panel b (\u00b0)"); ax.text(27, 22.8, "visual", fontsize=6.2); ax.text(30, 11.0, "motor", fontsize=6.2)

# ------------------------------------------------------------------ e: four outcomes of one hypothetical repeat study
flabel(fig, .012, .268, "e"); times = np.array([12., 19., 27., 45., 70.]); rng = np.random.default_rng(SEED + 5); fx = [pos(times), pos(times)]; cb = [pos(times), pos(times, False)]
OUT = [("1  Common response", dict(n=24, truth="A", orders=cb), "Amplitude paper. Next: which\ntissue sets response size?"), ("2  Reproducible shape difference", dict(n=24, truth="B", orders=cb), "Shape paper. Next: independent\nperturbation of transport."),
       ("3  Order artifact", dict(n=24, truth="A", orders=cb, drift=.015), "Shape claim withdrawn. Next:\nstable baseline, new cohort."), ("4  Too imprecise", dict(n=7, truth="B", orders=cb), "No conclusion. Next: precision\nor a more sensitive contrast.")]
def norm_share(E): g = E.mean((0, 1)); return (g[:, [0]] - g) / (g[:, [0]] - g[:, [3]])
def boot(E, n=2000): i = rng.integers(0, E.shape[0], (n, E.shape[0])); return np.percentile([norm_share(E[k]) for k in i], [2.5, 97.5], axis=0)
res = {}
def replicate_shares(truth, n, reps, tms):
    E = simulate(rng, n * reps, tms, truth, orders=[pos(tms), pos(tms, False)]).reshape(reps, n, 2, 3, len(tms)).mean((1, 2))[:, 0]; return (E[:, 0] - E[:, 1]) / (E[:, 0] - E[:, -1])
for j, (ti, kw, tx) in enumerate(OUT):
    ax = fig.add_axes([.075 + .2335 * j, .096, .204, .130]); ax.set_title(ti, fontsize=6.8, fontweight="bold"); k = dict(kw);
    if j == 3:
        for i, m in enumerate("AB"):
            q = replicate_shares(m, 7, 4000, T3); lo, md, hi = np.percentile(q, [2.5, 50, 97.5]); res[f"4_{m}"] = [lo, md, hi]; y = q[:120]; ax.scatter(i + rng.uniform(-.2, .2, 120), y, s=5, color=COL["V1"], alpha=.38, lw=0, clip_on=True); ax.plot([i + .34] * 2, [lo, hi], color=INK, lw=1.1); ax.plot([i + .28, i + .40], [md] * 2, color=INK, lw=1.6)
        ax.set_xlim(-.45, 1.6); ax.set_xticks([0, 1], ["if A is true", "if B is true"]); ax.set_ylim(-.12, 1.62); ax.set_yticks([0, .5, 1, 1.5], []); ax.set_xlabel("120 simulated repeats of the study", labelpad=3); ax.text(.03, .035, "n = 7 \u00d7 2 visits, three times", transform=ax.transAxes, fontsize=5.8, color=MUT); ax.text(.03, .985, "visual share at 27 ms", transform=ax.transAxes, fontsize=5.8, color=MUT, va="top"); fig.text(.075 + .2335 * j, .044, tx, fontsize=6.2, va="top"); continue
    E = simulate(rng, k.pop("n"), times, k.pop("truth"), **k); ax.axhline(1, color=LINE, lw=.6, zorder=0)
    ax.plot(tt, (curve("A", "M1", 12.) - curve("A", "M1", tt)) / (curve("A", "M1", 12.) - curve("A", "M1", 45.)), color="#a8a8a8", lw=1, zorder=1)
    if j == 2:
        F = simulate(rng, 24, times, "A", orders=fx, drift=.015); s, (lo, hi) = norm_share(F), boot(F); ax.errorbar(times * 1.09, s[0], [s[0] - lo[0], hi[0] - s[0]], fmt="o", ms=4, mfc="white", mec=COL["V1"], ecolor=COL["V1"], elinewidth=.9, mew=.9, zorder=3); res["3_fixed"] = dict(share=s.tolist(), lo=lo.tolist(), hi=hi.tolist())
        ax.text(11.2, 1.60, "open: fixed order\nfilled: counterbalanced", fontsize=5.8, color=MUT, va="top")
    s, (lo, hi) = norm_share(E), boot(E); res[ti[0]] = dict(share=s.tolist(), lo=lo.tolist(), hi=hi.tolist())
    for i, r in enumerate(RG): ax.errorbar(times * [1, .95, 1.05][i], s[i], [np.maximum(s[i] - lo[i], 0), np.maximum(hi[i] - s[i], 0)], fmt=MK[r], ms=4, color=COL[r], mec="white", mew=.5, elinewidth=.9, zorder=4 + (r == "V1"))
    ax.set_xscale("log"); ax.set_xlim(10.6, 86); ax.set_xticks([12, 19, 27, 45, 70], ["12", "19", "27", "45", "70"]); ax.minorticks_off(); ax.set_ylim(-.12, 1.62); ax.set_yticks([0, .5, 1, 1.5]); ax.set_xlabel("\u0394 (ms)", labelpad=1); ax.text(.97, .035, f"n = {kw['n']} \u00d7 2 visits", transform=ax.transAxes, ha="right", fontsize=5.8, color=MUT)
    if j: ax.set_yticklabels([])
    else: ax.set_ylabel("Share of the 12\u219245 ms\nchange completed")
    fig.text(.075 + .2335 * j, .044, tx, fontsize=6.2, va="top")
json.dump(res, open(H / "outputs/fig5_outcomes.json", "w"), indent=1)
save(fig, "Figure5_amplitude_versus_dynamics", "Hypothetical signals from three explicit models. Open diamonds are saved C2 group means; every other mark is simulated.")
