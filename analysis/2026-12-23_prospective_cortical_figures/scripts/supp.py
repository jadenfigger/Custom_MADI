"""Supplementary prospective figures. usage: supp.py S1|S2|S3|S4"""
import sys, json, itertools, numpy as np
from style import *
from temporal import *
from temporal import _share
from physics import *
from matplotlib.patches import Rectangle, Ellipse
OUTD = H / "outputs"; LAY = ["Molecular", "Granular", "White matter", "CA1 pyramidal", "Radiatum", "Dentate granule", "Hilus"]

# ====================================================================================================== S1: 9.4 T anatomy
# thickness um; cells per mm^3 (value, lo, hi); myelin rank 0-4. src: L literature, E estimate. See ASSUMPTIONS.md
AT = {"Molecular": (165, 1.2e5, 1.0e5, 1.6e5, 0, "L"), "Granular": (150, 4e6, 5e5, 6.6e6, 2, "L"), "White matter": (120, 1e5, 5e4, 2e5, 4, "E"),
      "CA1 pyramidal": (75, 3.07e5, 1.07e5, 5.07e5, 1, "L"), "Radiatum": (285, 3e4, 1.5e4, 6e4, 1, "E"), "Dentate granule": (75, 5.0e5, 3.85e5, 6.2e5, 1, "L"), "Hilus": (200, 5e4, 2.5e4, 1e5, 2.5, "E")}
STACK = {"cb": [("Molecular", 165), ("Granular", 150), ("White matter", 120), ("Granular", 150), ("Molecular", 165)],
         "hc": [("CA1 pyramidal", 75), ("Radiatum", 285), ("DG molecular", 145), ("Dentate granule", 75), ("Hilus", 200), ("Dentate granule", 75), ("DG molecular", 145)]}
def dens(l): return 5e4 if l == "DG molecular" else AT[l][1]
def rank(l): return 1.3 if l == "DG molecular" else AT[l][4]
def resp(mech, l):
    """Intrinsic response magnitude, relative units. Slopes are arbitrary illustrations."""
    pk = np.clip((np.log10(dens(l)) - np.log10(3e4)) / (np.log10(4e6) - np.log10(3e4)), 0, 1)
    if mech == "fibre": return 1 - .22 * rank(l)
    if l == "White matter": return .12
    if mech == "packing": return 1 - .72 * pk
    if mech == "blur": return .85
    return (1 - .72 * pk) if l in ("Molecular", "Granular") else .85 - .10 * (l == "Hilus")        # structure specific
def measured(mech, vox):
    out = {}
    for st in STACK.values():
        x, r, s0, lab, p = [], [], [], [], 0
        for l, t in st: k = np.arange(p, p + t, 1.); x.append(k); r.append(np.full(k.size, resp(mech, l))); s0.append(np.full(k.size, .7 if l == "White matter" else 1.)); lab += [l] * k.size; p += t
        x, r, s0, lab = np.concatenate(x), np.concatenate(r), np.concatenate(s0), np.array(lab); s = 1.2 * vox / 2.3548; K = np.exp(-.5 * ((x[:, None] - x[None]) / s) ** 2); m = (K @ (s0 * r)) / (K @ s0)
        for l in sorted(set(lab)): out[l] = float(m[lab == l].mean())
    return out
def S1():
    fig = plt.figure(figsize=(W, 6.7)); tag(fig, "Figure S1 | Could layered mouse tissue separate the explanations at 9.4 T?"); rng = np.random.default_rng(SEED + 11); LC = {"Molecular": "#fbf3e2", "Granular": "#e9d9f2", "White matter": WM, "CA1 pyramidal": "#e9d9f2", "Radiatum": "#fbf3e2", "DG molecular": "#fbf3e2", "Dentate granule": "#e9d9f2", "Hilus": "#f3ece0"}
    flabel(fig, .012, .945, "a")
    for k, (st, ti, x0) in enumerate((("cb", "Cerebellar folium", .035), ("hc", "Hippocampus, CA1 to dentate", .285))):
        ax = fig.add_axes([x0, .555, .150, .350]); ax.set_title(ti, fontsize=6.8); y = 0
        for l, t in STACK[st]:
            ax.add_patch(Rectangle((0, y), 300, t, fc=LC[l], ec="none")); n = int(np.clip({"Granular": 330, "Dentate granule": 130, "CA1 pyramidal": 95, "Molecular": 16, "Radiatum": 9, "DG molecular": 6, "Hilus": 12, "White matter": 14}[l], 0, 400)); rad = {"Granular": 3.2, "Dentate granule": 4.5, "CA1 pyramidal": 6}.get(l, 4)
            ax.scatter(rng.uniform(6, 294, n), y + rng.uniform(5, t - 5, n), s=rad ** 2 * .22, color="#5b4a78", lw=0, alpha=.8)
            for _ in range(int(rank(l) * 7)): yy = y + rng.uniform(6, t - 6); a = rng.uniform(-.25, .25) if l == "White matter" else rng.uniform(-1.2, 1.2); xx = rng.uniform(20, 230); L_ = rng.uniform(40, 80); xe = np.array([xx, xx + L_ * np.cos(a)]); ye = np.clip([yy, yy + L_ * np.sin(a)], y + 3, y + t - 3); ax.plot(xe, ye, color=MECH["fibre"], lw=.8, alpha=.75)
            ax.text(308, y + t / 2, f"{l}\n{t} \u00b5m" if t > 100 else f"{l}, {t} \u00b5m", fontsize=5.6, va="center"); y += t
        for j, v in enumerate((150, 50)): ax.add_patch(Rectangle((22 + 175 * j, y * .47), v, v, fc="none", ec=INK, lw=1.1, zorder=9))
        ax.set_xlim(0, 300); ax.set_ylim(y, 0); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    fig.text(.035, .540, "Schematic. Squares: 150 and 50 \u00b5m voxels.\nPurple strokes: relative myelin rank. Dots: packing.", fontsize=5.8, color=MUT, va="top")
    ax = fig.add_axes([.645, .600, .335, .305]); flabel(fig, .575, .945, "b"); ax.set_title("Are the anatomical predictors separable?", fontsize=6.8)
    for l in LAY: t, v, lo, hi, m, src = AT[l]; ax.plot([lo, hi], [m] * 2, color=LINE, lw=1.2, zorder=1); ax.plot(v, m, "o", ms=5.5, mfc=INK if src == "L" else "white", mec=INK, mew=.9, zorder=3); ax.text({"CA1 pyramidal": 2.6e5, "Dentate granule": 5.6e5, "Molecular": 9.0e4}.get(l, v), m + {"CA1 pyramidal": -.12, "Dentate granule": .10, "Molecular": .17}.get(l, .17), l.replace("Dentate ", "Dentate\n"), fontsize=6, linespacing=1.0, ha={"CA1 pyramidal": "right", "Dentate granule": "left"}.get(l, "center"), va="top" if l == "CA1 pyramidal" else "bottom")
    ax.annotate("", (3.6e6, 1.84), (1.7e5, .02), arrowprops=dict(arrowstyle="<->", color=MECH["packing"], lw=1.1, connectionstyle="arc3,rad=.28")); ax.text(1.9e6, -.02, "cerebellar pair:\nboth rise together", fontsize=5.8, color=INK, ha="left"); ax.annotate("", (4.2e5, 1.08), (6.2e4, 2.42), arrowprops=dict(arrowstyle="<->", color=MECH["fibre"], lw=1.1)); ax.text(1.6e5, 2.62, "dentate pair:\nopposite directions", fontsize=5.8, ha="left")
    ax.set_xscale("log"); ax.set_xlim(1.1e4, 1.3e7); ax.set_ylim(-.35, 4.7); ax.set_yticks(range(5), ["none", "", "some", "", "dense"]); ax.set_xlabel("Cells per mm\u00b3"); ax.set_ylabel("Myelin (ordinal rank)")
    ax.plot(1.5e6, 4.45, "o", ms=4.5, mfc=INK, mec=INK); ax.text(1.9e6, 4.45, "literature", fontsize=5.8, va="center"); ax.plot(1.5e6, 4.05, "o", ms=4.5, mfc="white", mec=INK); ax.text(1.9e6, 4.05, "estimate", fontsize=5.8, va="center")
    flabel(fig, .012, .475, "c"); HD = {"fibre": "Myelinated fibre", "packing": "Cell packing", "blur": "Resolution only", "local": "Structure specific"}; NUM = {}
    for j, (m, ti) in enumerate(HD.items()):
        ax = fig.add_axes([.115 + .122 * j, .095, .108, .325]); hi, lo = measured(m, 50), measured(m, 150); NUM[m] = {"50": hi, "150": lo}
        for i, l in enumerate(LAY): y = len(LAY) - i; ax.plot([hi[l], lo[l]], [y] * 2, color=mix(MECH[m], .4), lw=1.4, zorder=1); ax.plot(lo[l], y, "o", ms=4, mfc="white", mec=MECH[m], mew=1, zorder=3); ax.plot(hi[l], y, "o", ms=4.4, color=MECH[m], zorder=4)
        ax.set_yticks(range(1, 8), LAY[::-1] if j == 0 else []); ax.tick_params(axis="y", length=0); ax.set_xlim(0, 1.05); ax.set_xticks([0, .5, 1], ["0", ".5", "1"]); ax.set_ylim(.4, 7.6); ax.set_title(ti, fontsize=6.4); ax.axhline(4.5, color=LINE, lw=.6)
        if j == 1: ax.set_xlabel("Timing-response magnitude (relative units)", x=1.05)
    fig.text(.115, .028, "filled: 50 \u00b5m across the layer;  open: 150 \u00b5m", fontsize=5.8, color=MUT)
    ax = fig.add_axes([.680, .095, .300, .325]); flabel(fig, .615, .475, "d"); ax.set_title("Two contrasts, four explanations", fontsize=6.8); ax.axhline(0, color=LINE, lw=.7); ax.axvline(0, color=LINE, lw=.7); n = 8; sdL = .07
    for m in HD:
        p = {}
        for v in (50, 150):
            q = NUM[m][str(v)]; a = np.array([q["Molecular"] - q["Granular"], q["Hilus"] - q["Dentate granule"]]); p[v] = a
            if v == 50: ax.add_patch(Ellipse(a, *(2 * 2.45 * sdL * 2 ** .5 / n ** .5,) * 2, fc=mix(MECH[m], .25), ec=MECH[m], lw=.8, zorder=2))
            ax.plot(*a, "o", ms=5, mfc=MECH[m] if v == 50 else "white", mec=MECH[m], mew=1, zorder=5)
        ax.annotate("", p[150], p[50], arrowprops=dict(arrowstyle="->", color=MECH[m], lw=.8, shrinkA=3, shrinkB=3), zorder=4)
        dx, dy, ha = {"fibre": (.0, -.15, "center"), "packing": (.0, .11, "center"), "blur": (-.04, .115, "center"), "local": (.12, .0, "left")}[m]; ax.text(p[50][0] + dx, p[50][1] + dy, HD[m].replace("Structure ", "Structure\n"), fontsize=6.2, ha=ha, va="center")
    ax.set_xlim(-.3, .95); ax.set_ylim(-.62, .55); ax.text(.93, .53, "ellipse: 95% range of the mean, 8 animals\nopen: seen with 150 \u00b5m voxels", fontsize=5.6, color=MUT, ha="right", va="top"); ax.set_xlabel("Cerebellum: molecular \u2212 granular"); ax.set_ylabel("Dentate: hilus \u2212 granule layer"); json.dump(NUM, open(OUTD / "figS1_numbers.json", "w"), indent=1)
    save(fig, "FigureS1_preclinical_layers", "Schematic mouse layers and hypothetical response magnitudes under four explanations.")

# ====================================================================================================== S2: the determinant test
def S2():
    SIM = json.load(open(OUTD / "sim.json")); fig = plt.figure(figsize=(W, 5.3)); tag(fig, "Figure S2 | What the amplitude-versus-shape test can and cannot show")
    ax = fig.add_axes([.185, .600, .245, .290]); flabel(fig, .012, .935, "a"); ax.set_title("Bias when the true answer is zero", fontsize=6.8); C = [("independent", "Independent errors"), ("mid1", "Shared 27 ms error, 1%"), ("asymmetric", "Leak from 27 ms to 12 ms"), ("drift_balanced", "1% drift, order balanced"), ("drift_fixed", "1% drift, fixed order")]
    ax.axvline(0, color=LINE, lw=.7); wB = SIM["W_true"]["B"] * 1e6; ax.axvline(wB, color=INK, lw=.8, ls=(0, (3, 2))); ax.text(wB + .35, 5.62, "visual response\ntwice as slow", fontsize=5.8, va="center")
    for i, (k, l) in enumerate(C):
        y = 5 - i - .0; s = SIM["W"][k]; ax.plot(s["same"]["mean"] * 1e6, y + .13, "o", ms=4.4, mfc="white", mec=INK, mew=.9); ax.plot(s["cross"]["mean"] * 1e6, y - .13, "o", ms=4.4, color=INK)
    ax.set_yticks([5, 4, 3, 2, 1], [l for _, l in C]); ax.tick_params(axis="y", length=0); ax.set_ylim(.4, 6.1); ax.set_xlim(-13, 2); ax.set_xlabel("Mean determinant, visual \u00d7 motor (\u00d710\u2076)"); ax.plot(-10.6, 3.45, "o", ms=4.4, mfc="white", mec=INK, mew=.9); ax.text(-10.0, 3.45, "same visit", fontsize=6, va="center"); ax.plot(-10.6, 2.95, "o", ms=4.4, color=INK); ax.text(-10.0, 2.95, "across visits", fontsize=6, va="center")
    # b geometry of common drift
    ax = fig.add_axes([.510, .600, .200, .290]); flabel(fig, .445, .935, "b"); ax.set_title("Drift tilts the smallest vector", fontsize=6.8); g = .01; p = pos(T3); P0, P1 = {}, {}
    for r in RG: e = curve("A", r, T3); P0[r] = 1e3 * np.array(increments(e)); P1[r] = 1e3 * np.array(increments(e * (1 + g * p)))
    x = np.linspace(0, 16, 2); ax.plot(x, x * P0["M1"][1] / P0["M1"][0], color=LINE, lw=.9); sl = np.polyfit([P1[r][0] for r in RG], [P1[r][1] for r in RG], 1); ax.plot(x, np.polyval(sl, x), color=INK, lw=.9, ls=(0, (3, 2)))
    for r in RG: ax.annotate("", P1[r], P0[r], arrowprops=dict(arrowstyle="->", color=COL[r], lw=.9, shrinkA=2, shrinkB=2)); ax.plot(*P0[r], MK[r], ms=4.4, mfc="white", mec=COL[r], mew=1); ax.plot(*P1[r], MK[r], ms=4.4, color=COL[r])
    ax.set_xlim(0, 16); ax.set_ylim(0, 6.2); ax.set_xlabel("Early increment $u$ (\u00d710\u00b3)"); ax.set_ylabel("Late increment $v$ (\u00d710\u00b3)"); ax.text(.5, 5.95, "open: truth\nfilled: 1% drift, fixed order", fontsize=5.8, color=MUT, va="top"); ax.text(5.3, .55, "dashed: line that\nmisses the origin", fontsize=5.8, color=MUT)
    # c sensitivity against amplitude
    ax = fig.add_axes([.810, .600, .150, .290]); flabel(fig, .738, .935, "c"); ax.set_title("Small responses hide shape", fontsize=6.8); rng = np.random.default_rng(SEED + 2); cs = np.array([.002, .0035, .005, .0075, .011, .0155, .0175]); Z = {}
    su2, sv2 = 2 * (SD_PT ** 2 + SD_T ** 2 / 2), 2 * (SD_PT ** 2 + SD_T ** 2 / 2); cuv = -(SD_PT ** 2 + SD_T ** 2 / 2)      # person means over two visits
    fB, fA = np.array(increments(f_exp(T3, 22.))), np.array(increments(f_exp(T3, 11.))); fB = fB * fA.sum() / fB.sum(); pm = c_["M1"] * fA
    for n, ls in ((7, (0, (3, 2))), (24, "-")): z = []; [z.append(abs(det(c * fB[0], c * fB[1], *pm)) / (((pm[1] ** 2 * su2 + pm[0] ** 2 * sv2 - 2 * pm[0] * pm[1] * cuv) + (c * fB[1]) ** 2 * su2 + (c * fB[0]) ** 2 * sv2 - 2 * c * c * fB[0] * fB[1] * cuv) / n) ** .5) for c in cs]; Z[n] = z; ax.plot(cs * 1e3, z, color=INK, ls=ls); ax.text(12.2, np.interp(.0122, cs, z) - 1.15, f"n = {n}", fontsize=6, va="center")
    for r in ("V1", "S1", "M1"): ax.plot([c_[r] * 1e3] * 2, [0, .55], color=COL[r], lw=2.4, solid_capstyle="butt"); ax.text(c_[r] * 1e3 - (.5 if r == "S1" else -.2), .75, r, fontsize=6, ha="center")
    ax.axhline(2, color=LINE, lw=.7); ax.set_xlim(1.5, 17.6); ax.set_ylim(0, 10.5); ax.set_xticks([5, 10, 15]); ax.set_xlabel("Response amplitude $c$ (\u00d710\u00b3)"); ax.set_ylabel("Determinant / its standard error,\nif time constant doubled")
    # d same determinant, different physics
    ax = fig.add_axes([.105, .115, .240, .310]); flabel(fig, .012, .478, "d"); ax.set_title("Zero determinant, different mechanisms", fontsize=6.8); tt = np.geomspace(7.5, 105, 300); ph = slow_fraction(float(np.array(increments(f_exp(T3, 11.)))[0] / (1 - f_exp(45., 11.)))); two = lambda t: (1 - ph) * f_exp(t, T_FAST) + ph * f_exp(t, T_SLOW); one = lambda t: f_exp(t, 11.)
    for f, c, ls, l in ((one, COL["M1"], "-", "one population"), (two, COL["V1"], "-", "two populations")): s = lambda t: (f(12.) - f(t)) / (f(12.) - f(45.)); ax.plot(tt, s(tt), color=c, ls=ls); ax.plot(T3, s(T3), "o", ms=4.4, color=INK, zorder=5)
    ax.axvspan(12, 45, color="#f4f4f4", lw=0, zorder=0); ax.set_xscale("log"); ax.set_xticks([8, 12, 27, 45, 100], ["8", "12", "27", "45", "100"]); ax.minorticks_off(); ax.set_xlim(7.4, 108); ax.set_ylim(-1.1, 1.5); ax.set_xlabel("Diffusion time \u0394 (ms)"); ax.set_ylabel("Share of the 12\u219245 ms\nchange completed"); ax.text(50, .72, "one\npopulation", fontsize=6, va="center"); ax.text(56, 1.36, "two", fontsize=6); ax.text(14, -.95, "determinant = 0 at the sampled times", fontsize=5.8, color=MUT)
    # e ratios of individuals
    ax = fig.add_axes([.445, .115, .225, .310]); flabel(fig, .375, .478, "e"); ax.set_title("The ratio $u/(u+v)$ is unstable", fontsize=6.8); E = simulate(np.random.default_rng(SEED + 3), 20000, T3, "A").mean(1); u, v = increments(E); q = u / (u + v); bins = np.linspace(-.5, 2, 76); bad = {}
    for i, r in ((0, "V1"), (2, "M1")): hst, _ = np.histogram(q[:, i], bins); ax.stairs(hst / hst.max(), bins, color=COL[r], fill=r == "V1", alpha=.45 if r == "V1" else 1, lw=1.2); bad[r] = float(np.mean((q[:, i] < 0) | (q[:, i] > 1)))
    ax.axvline(_share(f_exp(T3, 11.)), color=INK, lw=.8, ls=(0, (3, 2))); ax.set_xlim(-.5, 2); ax.set_ylim(0, 1.12); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("Early share in one person, two visits"); ax.text(1.12, .62, f"visual: {100 * bad['V1']:.0f}% of people\nfall outside 0 to 1", fontsize=6); ax.text(1.12, .86, f"motor: {100 * bad['M1']:.1f}%", fontsize=6)
    # f design comparison
    ax = fig.add_axes([.800, .115, .180, .310]); flabel(fig, .705, .478, "f"); ax.set_title("Which design tells A from B?", fontsize=6.8); D = {}
    def sep(times, n, r, m):
        t = np.asarray(times, float); k = te_factor(t.max()); X = np.stack([np.ones(t.size), shape("A", r, t)], 1); S_ = np.eye(t.size) * (SD_PT ** 2 + (SD_T * k) ** 2 / 2) / n; Si = np.linalg.inv(S_); d = curve(m, r, t) - curve("A", r, t); b = np.linalg.solve(X.T @ Si @ X, X.T @ Si @ d); e = d - X @ b; return float((e @ Si @ e) ** .5)
    DS = [("12, 27, 45", (12, 27, 45)), ("+ 19, 35", (12, 19, 27, 35, 45)), ("+ 70", (12, 27, 45, 70)), ("+ 19, 70", (12, 19, 27, 45, 70))]
    for i, (l, tms) in enumerate(DS):
        y = 4 - i
        for n, mfc in ((7, "white"), (24, COL["V1"])): D[f"{l}|{n}|B"] = sep(tms, n, "V1", "B"); D[f"{l}|{n}|C_M1"] = sep(tms, n, "M1", "C"); D[f"{l}|{n}|C_V1"] = sep(tms, n, "V1", "C"); ax.plot(D[f"{l}|{n}|B"], y, "o", ms=5, mfc=mfc, mec=COL["V1"], mew=1, zorder=3)
        ax.plot([D[f"{l}|7|B"], D[f"{l}|24|B"]], [y] * 2, color=mix(COL["V1"], .35), lw=1.4, zorder=1)
    ax.axvline(2, color=LINE, lw=.7); ax.set_yticks([4, 3, 2, 1], [l for l, _ in DS]); ax.tick_params(axis="y", length=0); ax.set_ylim(.4, 5.0); ax.set_xlim(0, 7.9); ax.set_xlabel("Separation in standard errors,\nvisual cortex"); ax.set_ylabel("Diffusion times (ms)", labelpad=1); ax.plot(4.4, 4.75, "o", ms=4.6, mfc="white", mec=COL["V1"]); ax.text(4.85, 4.75, "n = 7", fontsize=5.8, va="center"); ax.plot(6.6, 4.75, "o", ms=4.6, color=COL["V1"]); ax.text(6.95, 4.75, "24", fontsize=5.8, va="center")
    json.dump(dict(z=Z, sep=D, outside_0_1=bad, intercept=sl.tolist(), drift_angles={r: float(angle_deg(*P1[r])) for r in RG}), open(OUTD / "figS2_numbers.json", "w"), indent=1); save(fig, "FigureS2_determinant_test", "Synthetic demonstrations of the determinant test and its limitations.")

# ====================================================================================================== S3: feasibility
def S3():
    SIM = json.load(open(OUTD / "sim.json")); Q = SIM["first_time"]; fig = plt.figure(figsize=(W, 2.95)); tag(fig, "Figure S3 | Gradient strength decides whether the early response is visible", y=.985); GG = np.geomspace(38, 1500, 160); N = {}
    ax = fig.add_axes([.075, .175, .275, .625]); flabel(fig, .012, .890, "a"); ax.set_title("Shortest \u0394 for ideal pulses", fontsize=6.8)
    for b, gap, c, ls, l in ((2500, 7, INK, "-", "human, b = 2,500"), (1000, 7, INK, (0, (3, 2)), "human, b = 1,000"), (2500, 3, MECH["packing"], "-", "mouse in vivo, b = 2,500"), (7500, 3, MECH["packing"], (0, (3, 2)), "fixed tissue, b = 7,500")):
        g = GG if gap == 3 else GG[GG <= 520]; g = g[g >= 150] if gap == 3 else g; y = [min_Delta(b, q, gap) for q in g]; ax.plot(g, y, color=c, ls=ls); N[l] = {str(q): round(min_Delta(b, q, gap), 1) for q in (45, 80, 200, 300, 500, 700, 1000)}
    for q in (80, 200, 300, 500): ax.plot([q] * 2, [0, 1.6], color=MUT, lw=.9)
    ax.axhline(12, color=LINE, lw=.7, zorder=0); ax.set_xscale("log"); ax.set_xticks([40, 80, 200, 300, 500, 1000], ["40", "80", "200", "300", "500", "1,000"]); ax.minorticks_off(); ax.set_xlim(38, 1500); ax.set_ylim(0, 42); ax.set_xlabel("Gradient amplitude (mT/m)"); ax.set_ylabel("Shortest pulse separation \u0394 (ms)"); ax.text(1450, 12.5, "12 ms", fontsize=5.8, color=MUT, ha="right")
    for i, (c, ls, l) in enumerate(((INK, "-", "human, b = 2,500"), (INK, (0, (3, 2)), "human, b = 1,000"), (MECH["packing"], "-", "mouse in vivo, b = 2,500"), (MECH["packing"], (0, (3, 2)), "fixed tissue, b = 7,500"))): ax.plot([150, 215], [40 - 3 * i] * 2, color=c, ls=ls); ax.text(240, 40 - 3 * i, l, fontsize=5.8, va="center")
    t1 = np.array(sorted(float(k) for k in Q)); K = lambda t: Q[str(t)]
    ax = fig.add_axes([.435, .175, .205, .625]); flabel(fig, .375, .890, "b"); ax.set_title("Response left to measure", fontsize=6.8); x = np.linspace(12, 30, 60)
    for r in RG: ax.plot(x, 1e3 * (curve("A", r, x) - curve("A", r, 45.)), color=COL[r]); ax.text(12.4, 1e3 * (curve("A", r, 12.) - curve("A", r, 45.)) + (.5 if r != "S1" else -4.6), r, fontsize=6.2)
    ax.axhspan(0, 1.96e3 * se24(), color="#dddddd", lw=0, zorder=0); ax.text(12.3, 1.96e3 * se24() + .1, "gray: 95% error, n = 24", fontsize=5.8, color=MUT, va="bottom"); ax.set_xlim(12, 30); ax.set_ylim(0, 19); ax.set_xticks([12, 18, 24, 30]); ax.set_xlabel("Earliest diffusion time (ms)"); ax.set_ylabel("Signal change up to 45 ms (\u00d710\u00b3)")
    ax = fig.add_axes([.735, .175, .245, .625]); flabel(fig, .670, .890, "c"); ax.set_title("Can the visual direction be told apart?", fontsize=6.8); q = np.array([K(t)["V1"] for t in t1]); ax.fill_between(t1, q[:, 0], q[:, 2], color=mix(COL["V1"], .30), lw=0); ax.plot(t1, [K(t)["true_A"] for t in t1], color=COL["V1"]); ax.plot(t1, [K(t)["true_B"] for t in t1], color=INK, ls=(0, (4, 1.6)))
    ax.set_xlim(12, 30); ax.set_ylim(-45, 95); ax.set_yticks([-45, 0, 45, 90]); ax.set_xticks([12, 18, 24, 30]); ax.set_xlabel("Earliest diffusion time (ms)"); ax.set_ylabel("Direction of increments (\u00b0)"); ax.text(12.5, 40, "visual response\ntwice as slow", fontsize=5.8); ax.text(12.5, -13, "95% range if shape\nis shared, n = 24", fontsize=5.8, va="top")
    json.dump(dict(min_Delta=N, G_12_5=float(G_needed(2500, 12, 5))), open(OUTD / "figS3_numbers.json", "w"), indent=1); save(fig, "FigureS3_gradient_feasibility", "Idealized gradient requirements and synthetic loss of discrimination at longer first diffusion times.")
def se24(): return ((2 * SD_PT ** 2 + SD_T ** 2) / 24) ** .5

# ====================================================================================================== S4: constraints that exist already
def S4():
    fig = plt.figure(figsize=(W, 6.9)); tag(fig, "Figure S4 | What saved measurements already say about simple mechanisms"); A = AN["C2"]; NUM = {}
    ax = fig.add_axes([.085, 0.7029, .375, 0.2065]); flabel(fig, .012, 0.9493, "a"); ax.set_title("Two exchanging pools change too gradually", fontsize=6.8); tx = np.array([1, 1.5, 2, 3, 5, 7, 10, 13, 20, 30, 50.]); R_ = np.array([[(lambda u, v: u / (u + v))(*increments(exchange_signal(T3, tex=t, fn=f, Dn=n, De=e, n_mu=12, dt=.2))) for f, n, e in itertools.product((.2, .35, .5, .65), (1.5, 2., 3.), (.5, .8, 1.2))] for t in tx])
    ax.fill_between(tx, R_.min(1), R_.max(1), color="#d9d3f5", lw=0); ax.plot(tx, np.median(R_, 1), color=MECH["fibre"]); NUM["share_vs_tex"] = {str(t): [float(a.min()), float(np.median(a)), float(a.max())] for t, a in zip(tx, R_)}
    NUM["share_se"] = {}
    for r, xx in zip(RG, (78., 118., 178.)):
        y = AN["reconciliation_table"][r]["early_share"]; k = A[r]["2500"]["increments"]; u, v = k["12-27"], k["27-45"]; se = np.hypot(v["mean"] * u["se"], u["mean"] * v["se"]) / (u["mean"] + v["mean"]) ** 2; NUM["share_se"][r] = float(se)
        ax.errorbar(xx, y, 1.96 * se, fmt="D", ms=4.4, mfc="white", mec=COL[r], ecolor=COL[r], elinewidth=1, mew=1.1, zorder=5); ax.text(xx, y + 1.96 * se + .012, r, fontsize=6.2, ha="center")
    ax.axvline(58, color=LINE, lw=.7); ax.text(118, .50, "measured", fontsize=6, ha="center"); ax.text(8, .95, "model", fontsize=6, ha="center"); ax.axvspan(10, 30, ymax=.31, color="#f0f0f0", lw=0, zorder=0); ax.text(17.3, .635, "published\ncortical estimates", fontsize=5.8, color=MUT, ha="center", va="bottom"); ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"]); ax.minorticks_off(); ax.set_xlim(1, 235); ax.set_ylim(.46, 1.0); ax.set_xlabel("Exchange time in the model (ms)"); ax.set_ylabel("Early share of the\n12\u219245 ms signal loss"); ax.text(1.1, .60, "model range over\nfractions and\ndiffusivities", fontsize=5.8, color=INK, va="center")
    ax = fig.add_axes([.605, 0.7029, .375, 0.2065]); flabel(fig, .525, 0.9493, "b"); ax.set_title("Fibre dilution would raise the static signal", fontsize=6.8); wm = AN["C1_tissue_signal"]["WM"]["b2500_19ms"]; P = {r: (A[r]["2500"]["12"]["mean"], A[r]["2500"]["increments"]["12-27"]["mean"]) for r in RG}; s1 = np.array(P["S1"]); m1 = np.array(P["M1"])
    f = np.linspace(0, 1, 11)[:, None]
    for p, c in ((s1, COL["S1"]), (m1, COL["M1"])): L = p + f * (np.array([wm, 0]) - p); ax.plot(L[:, 0], 1e3 * L[:, 1], color=MECH["fibre"], lw=1.1); ax.plot(L[2:10:2, 0], 1e3 * L[2:10:2, 1], "|", ms=5, color=MECH["fibre"])
    sp = sphere_signal(T3, R=5.); sv = np.array([sp[0], sp[0] - sp[1]]); q = np.linspace(0, .045, 10)[:, None]; L = s1 + q * (sv - s1); ax.plot(L[:, 0], 1e3 * L[:, 1], color=MECH["packing"], lw=1.3)
    for r in RG: k = A[r]["2500"]; ax.errorbar(P[r][0], 1e3 * P[r][1], 1e3 * k["increments"]["12-27"]["se"], k["12"]["se"], fmt="D", ms=4.6, mfc="white", mec=COL[r], ecolor=COL[r], elinewidth=.8, mew=1.1, zorder=5)
    ax.plot(wm, 0, "s", ms=5.5, color="#8a8578", zorder=5); ax.text(wm + .008, 1.25, "white\nmatter", fontsize=6, ha="right"); ax.text(P["V1"][0] - .0045, 1e3 * P["V1"][1] - .1, "V1", fontsize=6.4, ha="right", va="center"); ax.text(P["S1"][0] - .005, 1e3 * P["S1"][1] + .7, "S1", fontsize=6.4, ha="right"); ax.text(P["M1"][0] + .004, 1e3 * P["M1"][1] + .5, "M1", fontsize=6.4)
    ax.text(.226, 6.2, "add stable fibre signal\n(ticks every 20%)", fontsize=6, color=INK); ax.annotate("add 3% restricted\ncell-body signal", (.1722, 4.9), (.183, 2.0), fontsize=6, arrowprops=dict(arrowstyle="-", lw=.5, color=INK)); ax.set_xlim(.145, .262); ax.set_ylim(-.8, 16); ax.set_xlabel("Normalized signal at 12 ms"); ax.set_ylabel("Early signal change (\u00d710\u00b3)")
    phi = 1 - P["V1"][1] / P["S1"][1]; NUM["fibre_fraction_needed_from_S1"] = phi; NUM["static_predicted"] = float(s1[0] + phi * (wm - s1[0])); NUM["static_observed"] = P["V1"][0]; s_need = (P["S1"][1] - P["V1"][1]) / (P["S1"][1] - sv[1]); NUM["soma_fraction_needed"] = float(s_need); NUM["soma_static_predicted"] = float(s1[0] + s_need * (sv[0] - s1[0]))
    T = AN["C1_tissue_signal"]; NUM["fibre_excess_from_high_b"] = {b: {r: (A["V1"][b]["27"]["mean"] - A[r][b]["27"]["mean"]) / (T["WM"][f"b{b}_49ms"] - A[r][b]["27"]["mean"]) for r in ("S1", "M1")} for b in ("7500", "10000")}
    ax = fig.add_axes([.085, 0.3514, .375, 0.2174]); flabel(fig, .012, 0.6087, "c"); ax.set_title("A fixed dilution would scale every change equally", fontsize=6.8); IV = [("1000", "12-27"), ("1000", "27-45"), ("2500", "12-27"), ("2500", "27-45"), ("5000", "15-27"), ("5000", "27-45"), ("7500", "27-45"), ("10000", "27-45")]; g = lambda r, b, i: A[r][b]["increments"][i]
    sel = [k for k in IV if abs(g("S1", *k)["mean"]) / g("S1", *k)["se"] > 3]; dil = P["V1"][1] / P["S1"][1]; ax.axhline(dil, color=MECH["fibre"], lw=1.2); ax.axhline(0, color=LINE, lw=.7); ax.text(len(sel) - .45, 1.0, "fixed dilution, set\nat b = 2,500", fontsize=5.8, ha="right", va="bottom"); NUM["ratio_by_b"] = {}
    for i, (b, iv) in enumerate(sel): u, v = g("V1", b, iv), g("S1", b, iv); q = u["mean"] / v["mean"]; se = np.hypot(u["se"] / v["mean"], q * v["se"] / v["mean"]); early = iv != "27-45"; ax.errorbar(i, q, 1.96 * se, fmt="D", ms=4.6, mfc="white" if not early else COL["V1"], mec=COL["V1"], ecolor=COL["V1"], elinewidth=.9, mew=1, zorder=4); NUM["ratio_by_b"][f"{b}|{iv}"] = [float(q), float(se)]
    sC = NUM["soma_fraction_needed"]; pc = [(g("S1", b, iv)["mean"] * (1 - sC) + sC * float(np.subtract(*sphere_signal([float(t) for t in iv.split("-")], R=5., b=int(b) / 1000)))) / g("S1", b, iv)["mean"] for b, iv in sel]; NUM["ratio_scenario_C"] = dict(zip(NUM["ratio_by_b"], map(float, pc)))
    ax.plot(range(len(sel)), np.maximum(pc, -2.75), color=MECH["packing"], lw=1.1, marker="o", ms=3.4, zorder=2)
    for i, q in enumerate(pc):
        if q < -2.75: ax.annotate("", (i, -3.5), (i, -2.75), arrowprops=dict(arrowstyle="->", color=MECH["packing"], lw=1)); ax.text(i - .15, -3.2, f"{q:.1f}".replace("-", "\u2212"), fontsize=5.8, ha="right", va="center")
    ax.text(5.1, -1.75, "cell-body\nrestriction, set\nat b = 2,500", fontsize=5.8, ha="right", va="center"); ax.set_xticks(range(len(sel)), [f"{int(b):,}\n{iv.replace('-', chr(8211))}" for b, iv in sel]); ax.set_xlim(-.5, len(sel) - .4); ax.set_ylim(-3.6, 3.0); ax.set_ylabel("Visual change divided by\nsomatosensory change"); ax.set_xlabel("b (s/mm\u00b2) and interval (ms)"); NUM["omitted"] = [k for k in map("|".join, IV) if tuple(k.split("|")) not in sel]
    ax = fig.add_axes([.605, 0.3514, .310, 0.2174]); flabel(fig, .525, 0.6087, "d"); ax.set_title("Restriction makes signal rise at fixed b", fontsize=6.8); tt = np.geomspace(8, 100, 60)
    for R, a in ((4, .45), (5, .7), (6, .85), (8, 1.)): ax.plot(tt, sphere_signal(tt, R=R), color=mix(MECH["packing"], a)); ax.text(104, sphere_signal([100.], R=R)[0] + {4: .035, 5: 0, 6: -.03, 8: 0}[R], f"{R} \u00b5m", fontsize=6, va="center")
    ax.plot(tt, exchange_signal(tt, tex=13., dt=.2), color=MECH["fibre"]); ax.text(104, .148, "exchange", fontsize=6, va="center"); ax.set_xscale("log"); ax.set_xticks([8, 12, 27, 45, 100], ["8", "12", "27", "45", "100"]); ax.minorticks_off(); ax.set_xlim(8, 100); ax.set_ylim(0, 1.02); ax.set_xlabel("Diffusion time \u0394 (ms)"); ax.set_ylabel("Signal at b = 2,500"); ax.text(8.6, .93, "impermeable cell bodies, by radius", fontsize=6, color=INK)
    SN = json.load(open(OUTD / "sensitivity.json")); sA, sB = _share(f_exp(T3, 11.)), _share(f_exp(T3, 22.))
    for x0, xl, pl, b, ti in ((.085, .012, "e", "2500", "b = 2,500: the baseline choice moves the answer"), (.605, .525, "f", "5000", "b = 5,000: the shares already differ")):
        ax = fig.add_axes([x0, .075, .375, .170]); flabel(fig, xl, .285, pl); ax.set_title(ti, fontsize=6.8)
        for i, r in enumerate(RG):
            for k, (nm, mfc, dy) in enumerate((("as acquired", COL[r], .15), ("b0 pooled", "white", -.15))): q = SN[nm][b][r]; ax.plot(q["loo_linear"], [3 - i + dy] * 2, color=mix(COL[r], .45), lw=2, solid_capstyle="butt", zorder=2); ax.plot(q["share_linear"], 3 - i + dy, "D", ms=4.6, mfc=mfc, mec=COL[r], mew=1, zorder=4)
        if b == "2500":
            for v, ls, l, ha, dx in ((sA, "-", "shared response", "left", .008), (sB, (0, (3, 2)), "visual twice as slow", "right", -.008)): ax.axvline(v, color=INK, lw=.8, ls=ls, zorder=1); ax.text(v + dx, 3.62, l, fontsize=5.8, ha=ha, va="center")
        else:
            for k, (mfc, l) in enumerate(((INK, "b = 0 from each series"), ("white", "b = 0 pooled across series"))): ax.plot(.462, 3.55 - .42 * k, "D", ms=4.2, mfc=mfc, mec=INK, mew=1); ax.text(.476, 3.55 - .42 * k, l, fontsize=5.8, va="center")
        ax.set_yticks([3, 2, 1], RG); ax.tick_params(axis="y", length=0); ax.set_ylim(.5, 3.85); ax.set_xlim(.44, .94); ax.set_xlabel(f"Share of the {'12' if b == '2500' else '15'}\u219245 ms change completed by 27 ms")
    json.dump(NUM, open(OUTD / "figS4_numbers.json", "w"), indent=1); print(json.dumps(NUM, indent=0)); save(fig, "FigureS4_existing_constraints", "Forward models compared with saved C1/C2 group summaries. Diamonds are measured; curves are models.")
if __name__ == "__main__": globals()[sys.argv[1]]()
