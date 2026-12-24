"""Figure 4: anatomical origin. The resolution curves are cached in outputs/fig4_curves.json (key = hash of the physics files). Schematic geometry is computed (distance fields, drawn to scale); profiles come from ribbon.py."""
import itertools, json, numpy as np
from style import *
from ribbon import *
from matplotlib.patches import Circle
from matplotlib.colors import ListedColormap
fig = plt.figure(figsize=(W, 8.75)); tag(fig, "Figure 4 | Where in the cortex does weak timing dependence arise?")

# --------------------------------------------------------------------------------- a: two sulci to scale (schematic, not histology)
def sulcus(ax, left, right, x0, bend, depth, gap, extent):
    """Pia follows a sulcal midline plus the outer surface; the ribbon has uniform distance-based thickness on each bank."""
    x = np.arange(extent[0], extent[1], .025); y = np.arange(extent[2], extent[3], .025); X, Y = np.meshgrid(x, y)
    s = np.linspace(0, 1, 400); cx, cy = x0 + bend * np.sin(np.pi * s * .9), -depth * s; d1 = np.full(X.shape, 1e3); side = np.zeros(X.shape)
    for a, b in zip(cx, cy): q = np.hypot(X - a, Y - b); m = q < d1; d1[m] = q[m]; side[m] = X[m] - a
    d2 = -Y + .15; k = .55; d = -k * np.log(np.exp(-d1 / k) + np.exp(-d2 / k))                                  # smooth minimum rounds the crowns
    w = 1 / (1 + np.exp(-side / .45)); h = REG[left]["h"] * (1 - w) + REG[right]["h"] * w; z = (d - gap / 2) / h; z[Y > .15] = -1
    ax.contourf(X, Y, z, [-9, 0], colors=[CSF]); ax.contourf(X, Y, z, [1, 99], colors=[WM])
    for r, sel in ((left, w < .5), (right, w >= .5)): ax.contourf(X, Y, np.where(sel | (abs(w - .5) < .02), z, np.nan), [0, 1], colors=[mix(COL[r], .20)])
    ax.contour(X, Y, z, [0, 1], colors=[INK], linewidths=[.9, .6]); return X, Y, z, w
def fibres(ax, X, Y, z, sel, reg):
    c = mix(MECH["fibre"], .75); zz = np.where(sel, z, np.nan); lines = {"V1": [(.50, 2.0)], "S1": [(.60, .8), (.70, .8), (.80, .8), (.90, .8)], "M1": []}[reg]
    for lev, lw in lines: ax.contour(X, Y, zz, [lev], colors=[c], linewidths=[lw])
    gy, gx = np.gradient(z, .025); path = max(ax.contour(X, Y, np.where(sel, z, np.nan), [.985], colors="none").get_paths(), key=len).vertices
    sd = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]; top = {"V1": .56, "S1": .62, "M1": .14}[reg]
    for q in np.arange(.2, sd[-1], .30 if reg != "S1" else .5):
        px, py = np.interp(q, sd, path[:, 0]), np.interp(q, sd, path[:, 1]); P = [(px, py)]
        for _ in range(400):
            i, j = int((py - Y[0, 0]) / .025), int((px - X[0, 0]) / .025)
            if not (0 <= i < X.shape[0] and 0 <= j < X.shape[1]) or not np.isfinite(zz[i, j]) and len(P) > 3 or z[i, j] < top: break
            g = np.array([gx[i, j], gy[i, j]]); g /= np.hypot(*g) + 1e-9; px, py = px - .02 * g[0], py - .02 * g[1]; P.append((px, py))
        P = np.array(P); ax.plot(P[:, 0], P[:, 1], color=c, lw=.45, solid_capstyle="round")
def psf(ax, x, y, note=False):
    for v, ls in ((2., "-"), (1., "-"), (.5, "-")): ax.add_patch(Circle((x, y), .6 * v, fc="none", ec=INK, lw=.9, ls=ls, zorder=8))
E1, E2 = (-4.6, 4.6, -8.3, .7), (-5.2, 5.2, -9.47, .7)
ax1 = fig.add_axes([.035, .735, .272, .210]); X, Y, z, w = sulcus(ax1, "V1", "V1", -.25, .55, 5.4, .55, E1); fibres(ax1, X, Y, z, np.ones_like(z, bool), "V1"); psf(ax1, -1.48, -2.9)
ax2 = fig.add_axes([.335, .735, .272, .210]); X, Y, z, w = sulcus(ax2, "M1", "S1", .1, .7, 6.1, .65, E2); fibres(ax2, X, Y, z, w < .5, "M1"); fibres(ax2, X, Y, z, w >= .5, "S1"); psf(ax2, -.85, -3.2); psf(ax2, 2.12, -3.2)
for ax, e in ((ax1, E1), (ax2, E2)):
    ax.set_xlim(e[0], e[1]); ax.set_ylim(e[2], e[3]); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]; ax.plot([e[1] - 2.4, e[1] - .4], [e[2] + .45] * 2, color=INK, lw=1.6); ax.text(e[1] - 1.4, e[2] + .62, "2 mm", ha="center", fontsize=6)
flabel(fig, .012, .958, "a"); ax1.set_title(f"Visual cortex, {REG['V1']['h']:.1f} mm", fontsize=6.8); ax2.set_title(f"Motor, {REG['M1']['h']:.1f} mm  |  Somatosensory, {REG['S1']['h']:.1f} mm", fontsize=6.8)
kw = dict(fontsize=5.9, color=INK, arrowprops=dict(arrowstyle="-", lw=.5, color=INK, shrinkA=1, shrinkB=0))
ax1.text(-4.3, -7.9, "white matter", fontsize=5.9); ax1.annotate("band of\nGennari", (1.62, -4.0), (3.05, -5.6), **kw); ax1.annotate("CSF", (.18, -1.0), (1.45, .22), **kw)
ax1.annotate("sampling\nwidths: 2, 1,\n0.5 mm", (-2.1, -3.93), (-4.45, -6.35), **kw)
ax2.annotate("radial\nfibres", (-1.75, -5.2), (-4.7, -6.9), **kw); ax2.annotate("tangential\nbands", (2.75, -5.0), (2.85, -7.35), **kw)

# --------------------------------------------------------------------------------- b: how much signal is not from this ribbon
ax = fig.add_axes([.705, .775, .275, .150]); flabel(fig, .645, .958, "b"); vx = np.linspace(.3, 2.6, 24); OUTS = {}
for r in REG:
    rb = Ribbon(r); y = np.array([100 * rb.outside(v) for v in vx]); yi = np.array([100 * rb.outside(v, "interior") for v in vx]); ax.plot(vx, y, color=COL[r]); ax.plot(vx, yi, color=COL[r], lw=1, ls=(0, (2.5, 1.5)))
    OUTS[r] = {str(v): [round(100 * rb.outside(v), 1), round(100 * rb.outside(v, "interior"), 1)] for v in (.5, 1., 1.6, 2.)}
ax.set_xlim(.3, 2.6); ax.set_xticks([.5, 1, 1.6, 2, 2.5], ["0.5", "1", "1.6", "2", "2.5"]); ax.set_ylim(0, 62); ax.set_xlabel("Nominal voxel size (mm)"); ax.set_ylabel("Signal from outside\nthe ribbon (%)")
for i, r in enumerate(REG): ax.plot([.38, .56], [57 - 6.5 * i] * 2, color=COL[r]); ax.text(.61, 57 - 6.5 * i, NAME[r], fontsize=6.2, va="center")
ax.plot([1.72, 1.92], [10.5] * 2, color=MUT); ax.text(1.97, 10.5, "all depths", fontsize=6.2, va="center"); ax.plot([1.72, 1.92], [4] * 2, color=MUT, lw=1, ls=(0, (2.5, 1.5))); ax.text(1.97, 4, "interior 40%", fontsize=6.2, va="center")

# --------------------------------------------------------------------------------- c: depth profiles, three scenarios x three regions
flabel(fig, .012, .712, "c"); HD = {"A": ("A  Partial volume only", "identical gray matter in every region"), "B": ("B  Composition", "62% of visual gray-matter signal never changes"), "C": ("C  Cellular architecture", "4% extra signal in 5 \u00b5m cell bodies, visual cortex")}
SH = {2.: 1., 1.: .62, .5: .36}; X0, DX, WD = .092, .305, .272
for j, m in enumerate("ABC"):
    for i, r in enumerate(REG):
        ax = fig.add_axes([X0 + DX * j, .5655 - .0985 * i, WD, .088]); rb = Ribbon(r); h = rb.h; ax.axvspan(-h, 0, color=mix(COL[r], .10), lw=0, zorder=0); ax.axhline(0, color=LINE, lw=.6, zorder=1); d = np.linspace(-.35, h + 1.35, 160)
        zf = np.linspace(0, 1, 200); ax.plot(zf * h - h, drop(intrinsic(m, r, zf, T3))[:, 0], color=INK, lw=.8, ls=(0, (1.2, 1.2)), zorder=5)
        for v, al in SH.items(): E, _ = rb.signal(m, d, FWHM_PER_VOXEL * v); ax.plot(d - h, drop(E)[:, 0], color=mix(COL[r], al), lw=1.35, zorder=4 - v)
        ax.set_xlim(-3.25, 1.35); ax.set_ylim(-3.5, 11.5); ax.set_yticks([0, 5, 10]); ax.set_xticks([-3, -2, -1, 0, 1]); ax.plot([-h] * 2, [-3.5, -2.3], color=MUT, lw=.7); ax.plot([-h / 2] * 2, [-3.5, -2.3], color=MUT, lw=.7)
        if i < 2: ax.set_xticklabels([])
        elif j == 1: ax.set_xlabel("Distance from the gray\u2013white boundary (mm);  shaded: cortical ribbon, ticks at 0 and 50% relative depth")
        if j: ax.set_yticklabels([])
        else: ax.text(-.150, .5, NAME[r], transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=6.6)
        if i == 0: ax.set_title(f"$\\bf{{{HD[m][0][0]}}}${HD[m][0][1:]}\n", fontsize=7.2, pad=1.5); ax.text(0, 1.05, HD[m][1], transform=ax.transAxes, fontsize=6, color=MUT)
        if i == 0 and j == 0: ax.text(.72, 9.4, "white\nmatter", fontsize=5.6, color=MUT, ha="center", va="center"); ax.text(-2.68, 9.4, "CSF", fontsize=5.6, color=MUT, ha="center", va="center")
fig.text(.0165, .510, "Early signal loss, 12\u219227 ms (%)", rotation=90, va="center", ha="center", fontsize=6.8)
lx = fig.add_axes([.36, .7015, .60, .012]); lx.axis("off"); lx.set_xlim(0, 10); lx.set_ylim(0, 1); lx.plot([0, .6], [.5] * 2, color=INK, lw=.8, ls=(0, (1.2, 1.2))); lx.text(.75, .5, "true profile", fontsize=6, va="center")
for k, (v, al) in enumerate(((.5, .36), (1., .62), (2., 1.))): lx.plot([3.2 + 2.35 * k, 3.8 + 2.35 * k], [.5] * 2, color=mix("#444444", al), lw=1.5); lx.text(3.95 + 2.35 * k, .5, f"{v:g} mm voxel", fontsize=6, va="center")

# --------------------------------------------------------------------------------- d: what resolution does to the contrast
flabel(fig, .012, .318, "d"); vv = np.linspace(.4, 2.6, 12); RAT = {}
import hashlib; HERE = Path(__file__).resolve().parent; KEY = hashlib.sha256(b"".join((HERE / f).read_bytes() for f in ("ribbon.py", "physics.py"))).hexdigest()[:16]; CF = HERE.parent / "outputs/fig4_curves.json"
CACHE = json.load(open(CF)) if CF.exists() else {}; CACHE = CACHE if CACHE.get("key") == KEY else {"key": KEY}
def cached(name, fn):
    if name not in CACHE: CACHE[name] = np.asarray(fn()).tolist(); json.dump(CACHE, open(CF, "w"))
    return np.array(CACHE[name])
def ratio(m, v, part, **k): e = {r: drop(Ribbon(r, h=k.get("hV") if r == "V1" else None).parcel(m, v * k.get("mult", 1), part, **k.get("kw", {}))) for r in REG}; return e["V1"] / ((e["S1"] + e["M1"]) / 2)
an = {r: AN["reconciliation_table"][r] for r in REG}; Lse = lambda r, i: AN["C2"][r]["2500"]["increments"][i]["se"] / AN["C2"][r]["2500"]["27"]["mean"] * 100
obs = []; 
for i, k in (("12-27", "drop_early_pct"), ("27-45", "drop_late_pct")): den = (an["S1"][k] + an["M1"][k]) / 2; q = an["V1"][k] / den; se = q * np.hypot(Lse("V1", i) / an["V1"][k], np.hypot(Lse("S1", i), Lse("M1", i)) / 2 / den); obs.append((q, 1.96 * se))
grid = [dict(hV=h, mult=mu, kw=dict(s0=dict(gm=1., wm=sw, csf=1.5), e_wm_change=-dw)) for h, mu, sw, dw in itertools.product((1.4, 2.0), (.85, 1.5), (.6, 1.), (0, .0013))]
# precision of the parcel contrast at equal scan time: C2 repeat error plus thermal noise that grows as voxels shrink
def ratio_se(m, v, n=7, snr0=55., nd=30):
    e = {r: Ribbon(r).parcel(m, v) for r in REG}; out = {}
    for r in REG:
        nv = AN["C2_mask_fractions"][r]["n_voxels"] * 2 * (2 / v) ** 3; th = 1 / (snr0 * (v / 2) ** 3) / (nd * nv) ** .5; out[r] = ((2 * .00045 ** 2 + .00068 ** 2 + th ** 2) / n) ** .5 / e[r][0] * 100
    L = {r: drop(e[r])[0] for r in REG}; den = (L["S1"] + L["M1"]) / 2; q = L["V1"] / den; return q, q * np.hypot(out["V1"] / L["V1"], np.hypot(out["S1"], out["M1"]) / 2 / den)
for j, m in enumerate("ABC"):
    ax = fig.add_axes([X0 + DX * j, .128, WD, .160]); f = cached(m + "_all", lambda: [ratio(m, v, "all") for v in vv]); g = cached(m + "_int", lambda: [ratio(m, v, "interior") for v in vv])
    if m == "A": env = cached("env", lambda: [[ratio(m, v, "all", **k)[0] for k in grid] for v in vv]); ax.fill_between(vv, env.min(1), env.max(1), color="#e2e2e2", lw=0, zorder=0); RAT["A_envelope_2mm"] = [float(np.interp(2, vv, env.min(1))), float(np.interp(2, vv, env.max(1)))]
    ax.axhline(1, color=LINE, lw=.6, zorder=1); ax.plot(vv, f[:, 0], color=INK, lw=1.5, zorder=3); ax.plot(vv, g[:, 0], color=INK, lw=1, ls=(0, (2.5, 1.5)), zorder=3); ax.plot(vv, f[:, 1], color=LATE, lw=1.3, zorder=2)
    for v in (.5, 1., 2.): q, s = ratio_se(m, v); ax.plot([v, v], [q - 1.96 * s, q + 1.96 * s], color="#9a9a9a", lw=3, solid_capstyle="butt", zorder=2.5, alpha=.8); RAT[f"{m}_{v}"] = [float(q), float(s)] + ratio(m, v, "interior").tolist() + [float(ratio(m, v, "all")[1])]
    for (q, e), c, dx in zip(obs, (INK, LATE), (-.0, .10)): ax.errorbar(2 + dx, q, e, fmt="D", ms=4, mfc="white", mec=c, ecolor=c, elinewidth=.7, mew=.8, zorder=6)
    ax.set_xlim(.38, 2.6); ax.set_ylim(-.12, 1.12); ax.set_xticks([.5, 1, 1.6, 2, 2.5], ["0.5", "1", "1.6", "2", "2.5"]); ax.set_yticks([0, .5, 1]); ax.set_xlabel("Nominal voxel size (mm)", labelpad=1.5)
    if j: ax.set_yticklabels([])
    else: ax.set_ylabel("Visual loss relative\nto sensorimotor loss")
    if m == "A": ax.text(.46, .30, "shaded: extreme geometry,\nblur and baseline signal", fontsize=5.8, color=MUT, va="center"); ax.text(1.88, .13, "measured,\nC2", fontsize=5.8, ha="right", va="center")
    if m == "B":
        for y, c, ls, l in ((.94, INK, "-", "early loss, all depths"), (.84, INK, (0, (2.5, 1.5)), "early loss, interior 40%"), (.74, LATE, "-", "late loss, all depths")): ax.plot([.48, .70], [y] * 2, color=c, ls=ls, lw=1.3); ax.text(.76, y, l, fontsize=6, va="center")
        ax.plot([.59] * 2, [.60, .68], color="#9a9a9a", lw=3, solid_capstyle="butt"); ax.text(.76, .64, "95% range, 7 people \u00d7 2 visits", fontsize=6, va="center")
    fig.text(X0 + DX * j, .083, {"A": "Contrast fades as voxels shrink. Measured\ncontrast is larger than this mechanism gives.", "B": "Contrast survives sharper voxels. Early and\nlate losses shrink by the same factor.", "C": "Contrast survives, but early and late losses\nseparate: the response changes shape."}[m], fontsize=6.2, va="top")
fig.text(.092, .038, "Tissue-weighted signals were blurred before ratios were taken. Scenarios B and C were each scaled to match the measured early contrast at 2 mm,\nso their agreement with it is not evidence for them.", fontsize=5.8, color=MUT, va="top")
json.dump(dict(outside_pct=OUTS, ratios=RAT, observed_ratio=obs), open(Path(__file__).resolve().parents[1] / "outputs/fig4_numbers.json", "w"), indent=1); print(OUTS, RAT, obs)
save(fig, "Figure4_anatomical_origin", "Schematic anatomy and hypothetical depth profiles under three explanations. Open diamonds are saved C2 group means; every other mark is simulated.")
