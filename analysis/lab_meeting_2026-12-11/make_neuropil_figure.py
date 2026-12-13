"""Picture of the neuropil (soma + neurite + extracellular) simulation used for the neuropil bank.
Panel C is an illustrative single-walker run that follows the walker rules in
analysis/neuropil_waveform_pilot/SPEC.md section 2 (soma: confined in a sphere; neurite: free along the axis,
confined across it; ECS: free with D_e; exits with a kappa-calibrated probability; re-entry draws a fresh
random neurite axis). It is not the production GPU code; entry placement is simplified.
Run from the Custom_MADI root:  PYTHONUTF8=1 python -B analysis/lab_meeting_2026-12-11/make_neuropil_figure.py"""
from pathlib import Path
import math
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "figures"
FILL, EDGE, ECS = "#e6e4d8", "#45456a", "#f4f7fa"
SOMA_C, NEUR_C, ECS_C = "#176895", "#bf572a", "#3a9a5b"
mpl.rcParams.update({"font.size": 11, "savefig.dpi": 220, "savefig.facecolor": "white"})

# ---------------------------------------------------------------- parameters for the illustration
v_i, phi, R_s, kappa, D_i = 0.70, 0.40, 6.0, 0.05, 2.0      # kappa near the top of the bank range (0-0.06 um/ms)
r_n, D0 = 0.5, 3.0
D_e = D0 / (1 + 0.8 * v_i)
f_s, f_n, f_e = v_i * phi, v_i * (1 - phi), 1 - v_i
k_se, k_ne = kappa * 3 / R_s, kappa * 2 / r_n                # ms^-1 (realised outflux rates)
k_es, k_en = f_s / f_e * k_se, f_n / f_e * k_ne

fig = plt.figure(figsize=(15, 5.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.05, 1], wspace=0.08, left=0.01, right=0.99, top=0.88, bottom=0.04)

# ---------------------------------------------------------------- A: true-scale 2-D slice at the panel-C parameters
# A random plane through the tissue: spheres of radius R_s cut at random heights -> discs; randomly oriented
# infinite cylinders (r = 0.5 um) cut by the plane -> ellipses with minor axis 1 um and major axis 1/|cos theta|.
# Objects are placed without overlap until the area fractions match f_s and f_n. Illustration only: the model itself
# stores pool sizes, not positions.
from matplotlib.patches import Ellipse
ax = fig.add_subplot(gs[0, 0])
half, res = 20.0, 0.1
ng = int(2 * half / res)
occ = np.zeros((ng, ng), bool)
gx = (np.arange(ng) + 0.5) * res - half
X, Y = np.meshgrid(gx, gx)
rng = np.random.default_rng(3)
ax.add_patch(plt.Rectangle((-half, -half), 2 * half, 2 * half, color=ECS, zorder=0))
def box(c, ext):
    j0 = max(int((c[0] - ext + half) / res), 0); j1 = min(int((c[0] + ext + half) / res) + 1, ng)
    i0 = max(int((c[1] - ext + half) / res), 0); i1 = min(int((c[1] + ext + half) / res) + 1, ng)
    return (slice(i0, i1), slice(j0, j1))
def place(mask_fn, tries=4000):
    for _ in range(tries):
        free = np.flatnonzero(~occ)
        k = free[rng.integers(free.size)]
        c = np.array([gx[k % ng], gx[k // ng]])
        m, sl = mask_fn(c)
        if not (m & occ[sl]).any():
            return c, (m, sl)
    return None, None
A_tot = (2 * half) ** 2
area_s = 0.0
while area_s < f_s * A_tot:
    rr = math.sqrt(max(R_s ** 2 - rng.uniform(0, R_s) ** 2, 4.0))       # random cut height
    def sm(c):
        sl = box(c, rr + 0.3)
        return (X[sl] - c[0]) ** 2 + (Y[sl] - c[1]) ** 2 <= (rr + 0.2) ** 2, sl
    c, m = place(sm)
    if c is None: break
    occ[m[1]] |= m[0]; area_s += math.pi * rr ** 2
    ax.add_patch(Circle(c, rr, fc=FILL, ec=EDGE, lw=0.9, zorder=2))
area_n, fails = 0.0, 0
while area_n < f_n * A_tot:
    ct = max(abs(rng.uniform(-1, 1)), 1 / 24)                           # isotropic axis: cos(theta) uniform
    a_, b_ = r_n / ct, r_n
    ang = rng.uniform(0, math.pi)
    ca, sa = math.cos(ang), math.sin(ang)
    def em(c):
        sl = box(c, a_ + 0.2)
        dx, dy = X[sl] - c[0], Y[sl] - c[1]
        u, v = dx * ca + dy * sa, -dx * sa + dy * ca
        return (u / (a_ + 0.06)) ** 2 + (v / (b_ + 0.06)) ** 2 <= 1, sl
    c, m = place(em, tries=60)
    if c is None:
        fails += 1
        if fails > 400: break
        continue
    occ[m[1]] |= m[0]; area_n += math.pi * a_ * b_
    ax.add_patch(Ellipse(c, 2 * a_, 2 * b_, angle=math.degrees(ang), fc=FILL, ec=EDGE, lw=0.5, zorder=1))
print(f"slice area fractions: soma {area_s / A_tot:.2f} (target {f_s:.2f}), neurite {area_n / A_tot:.2f} (target {f_n:.2f})")
ax.set_xlim(-half, half); ax.set_ylim(-half, half); ax.set_aspect("equal"); ax.axis("off")
ax.plot([half - 11.5, half - 1.5], [-half + 1.5] * 2, "k", lw=2.2, zorder=6)
ax.text(half - 6.5, -half + 2.0, "10 µm", ha="center", va="bottom", fontsize=9.5, zorder=6,
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
ax.set_title("2-D slice, to scale (v_i = 0.7, φ = 0.4)", fontsize=12.5, pad=6)

# ---------------------------------------------------------------- B: the three pools and their exchange
ax = fig.add_subplot(gs[0, 1])
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
ax.set_title("Three pools, one membrane permeability κ", fontsize=12.5, pad=6)
boxes = {"soma": (0.3, 6.7, SOMA_C, "Soma", "sphere, radius R_s\nfraction v_i·φ"),
         "neur": (5.8, 6.7, NEUR_C, "Neurites", "cylinders, r = 0.5 µm\nrandom axis, free along it\nfraction v_i·(1−φ)"),
         "ecs": (3.05, 1.2, ECS_C, "Extracellular", "free, D_e = 3/(1 + 0.8 v_i)\nfraction 1 − v_i")}
W, H = 3.9, 2.5
for k, (x, y, c, t, sub) in boxes.items():
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.05,rounding_size=0.25", fc="white", ec=c, lw=2))
    ax.text(x + W / 2, y + H - 0.45, t, ha="center", va="top", fontsize=12, color=c, weight="bold")
    ax.text(x + W / 2, y + H - 1.15, sub, ha="center", va="top", fontsize=9.3, color="#333333", linespacing=1.35)
def arrow(p, q, lab, off):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>", mutation_scale=13, lw=1.4, color="#555555"))
    ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], lab, fontsize=10.5, ha="center", va="center")
arrow((2.4, 6.6), (4.0, 3.8), "3κ/R_s", (-0.9, 0.1))
arrow((7.7, 6.6), (6.0, 3.8), "4κ", (0.75, 0.1))
ax.text(5, 9.75, "inside soma and neurites: diffusivity D_i", ha="center", fontsize=9.5, color="#555555")

# ---------------------------------------------------------------- C: one walker, coloured by pool
ax = fig.add_subplot(gs[0, 2])
wr = np.random.default_rng(7)
ts, T = 0.005, 200.0
n = int(T / ts)
sig_i, sig_e = math.sqrt(2 * D_i * ts), math.sqrt(2 * D_e * ts)
p_s = kappa * math.sqrt(math.pi * ts / D_i)   # planar-limit exit probability per wall hit (SPEC 2.1)
p_n = p_s
def rand_unit():
    v = wr.normal(size=3); return v / np.linalg.norm(v)
comp, r, u = 1, np.zeros(3), np.zeros(3)
a = rand_unit()
path, comps = np.empty((n + 1, 3)), np.empty(n + 1, int)
path[0], comps[0] = r, comp
for i in range(n):
    if comp == 1:            # soma
        d = wr.normal(scale=sig_i, size=3)
        if np.linalg.norm(u + d) <= R_s:
            u += d; r = r + d
        elif wr.random() < p_s:
            comp = 0; r = r + d
    elif comp == 2:          # neurite
        d = wr.normal(scale=sig_i, size=3)
        dax = (d @ a) * a; dp = d - dax
        if np.linalg.norm(u + dp) <= r_n:
            u += dp; r = r + d
        elif wr.random() < p_n:
            comp = 0; r = r + d
        else:
            r = r + dax
    else:                    # extracellular
        x = wr.random()
        if x < k_es * ts:
            comp = 1; u = rand_unit() * R_s * 0.97
        elif x < (k_es + k_en) * ts:
            comp = 2; a = rand_unit(); v = wr.normal(size=3); v -= (v @ a) * a
            u = v / np.linalg.norm(v) * r_n * 0.97
        else:
            r = r + wr.normal(scale=sig_e, size=3)
    path[i + 1], comps[i + 1] = r, comp
xy = path[:, :2] - path[:, :2].mean(0)
cmap = {1: SOMA_C, 2: NEUR_C, 0: ECS_C}
seg_start = 0
for i in range(1, n + 2):
    if i == n + 1 or comps[i] != comps[seg_start]:
        ax.plot(xy[seg_start:i + 1 if i <= n else i, 0], xy[seg_start:i + 1 if i <= n else i, 1],
                color=cmap[comps[seg_start]], lw=0.8)
        seg_start = i
ax.plot(*xy[0], "o", color="k", ms=5, zorder=5)
for c, lab in [(SOMA_C, "in soma"), (NEUR_C, "in neurite"), (ECS_C, "extracellular")]:
    ax.plot([], [], color=c, lw=2.5, label=lab)
ax.legend(loc="upper right", frameon=False, fontsize=10)
lim = np.abs(xy).max() * 1.08
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); ax.axis("off")
ax.plot([-lim * 0.92, -lim * 0.92 + 10], [-lim * 0.92] * 2, "k", lw=2.2)
ax.text(-lim * 0.92 + 5, -lim * 0.96, "10 µm", ha="center", va="top", fontsize=9.5)
ax.set_title(f"One water molecule, {int(T)} ms", fontsize=12.5, pad=6)
frac = {k: float(np.mean(comps == v)) for k, v in [("soma", 1), ("neurite", 2), ("ecs", 0)]}
print("time fractions", frac, "expected", dict(soma=f_s, neurite=f_n, ecs=f_e))

fig.text(0.01, 0.94, "A", fontsize=16, weight="bold"); fig.text(0.345, 0.94, "B", fontsize=16, weight="bold")
fig.text(0.68, 0.94, "C", fontsize=16, weight="bold")
fig.savefig(OUT / "00b_neuropil_environment.png", bbox_inches="tight", pad_inches=0.1)
print("wrote 00b_neuropil_environment.png")
