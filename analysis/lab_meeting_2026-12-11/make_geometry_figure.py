"""2-D picture of the connected-cell simulation environment versus the MADI library substrate.
Geometry is built with the production builders and the frozen manifest specs (ccv.morphologies), so the
shapes are exact. Walker paths are a short illustrative 3-D random walk with the production wall rule
(a step that would leave the cell is rejected), D = 3 um^2/ms, coarser 10 us steps for display only.
Run from the Custom_MADI root:  PYTHONUTF8=1 python -B analysis/lab_meeting_2026-12-11/make_geometry_figure.py"""
from pathlib import Path
import sys, json, math
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from scipy.spatial import Voronoi

ROOT = Path(__file__).resolve().parents[2]
CCV = ROOT / "analysis/connected_cell_validation"
sys.path.insert(0, str(CCV))
from ccv import geometry as G
from ccv.simulate import build_geometry

OUT = Path(__file__).resolve().parent / "figures"
FILL, EDGE, ECS = "#e6e4d8", "#45456a", "#f4f7fa"
CD, C2, GREEN = "#176895", "#bf572a", "#3a9a5b"
mpl.rcParams.update({"font.size": 11, "savefig.dpi": 220, "savefig.facecolor": "white"})

runs = {r["run_id"]: r for r in json.load(open(CCV / "manifest/manifest_v1.json"))["runs"]}
geom = lambda m: build_geometry(runs[f"vox_{m}_D3"]["morphology"])


def rot(elev=22, azim=28):
    a, e = math.radians(azim), math.radians(elev)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(e), -math.sin(e)], [0, math.sin(e), math.cos(e)]])
    return Rx @ Rz


def raster(P, R, half, res, depth=False):
    """Orthographic projection of the union onto the view plane (after rotation R): mask + label of the
    nearest-to-viewer primitive's cell id (for colouring disconnected pieces)."""
    xs = np.arange(-half, half, res)
    X, Y = np.meshgrid(xs, xs)
    lab = np.full(X.shape, -1)
    zbest = np.full(X.shape, -np.inf)
    for i, row in enumerate(P):
        a = R @ row[1:4]; b = R @ row[4:7]; r = row[7]
        d = b[:2] - a[:2]; L2 = d @ d
        t = np.zeros_like(X) if L2 == 0 else np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / L2, 0, 1)
        px, py = a[0] + t * d[0], a[1] + t * d[1]
        inside = (X - px) ** 2 + (Y - py) ** 2 <= r * r
        z = a[2] + t * (b[2] - a[2])
        upd = inside & (z > zbest)
        lab[upd] = i; zbest[upd] = z[upd]
    return xs, lab


def draw_cell(ax, g, half, res=0.25, R=None, colors=None, outline=True, off=(0.0, 0.0)):
    R = rot() if R is None else R
    xs, lab = raster(g.prims, R, half, res)
    mask = lab >= 0
    cid = np.where(mask, g.cell_id[np.clip(lab, 0, None)], -1)
    ext = [xs[0] + off[0], xs[-1] + res + off[0], xs[0] + off[1], xs[-1] + res + off[1]]
    if colors is None:
        img = np.where(mask[..., None], np.array(mpl.colors.to_rgb(FILL)), 1.0)
    else:
        img = np.ones(mask.shape + (3,))
        for c in np.unique(cid[cid >= 0]):
            img[cid == c] = mpl.colors.to_rgb(colors[c % len(colors)])
    rgba = np.dstack([img, mask.astype(float)])
    ax.imshow(rgba, extent=ext, origin="lower", interpolation="nearest")
    if outline:
        ax.contour(xs + res / 2 + off[0], xs + res / 2 + off[1], mask.astype(float), [0.5], colors=EDGE, linewidths=0.9)


def scalebar(ax, x0, y0, L, label, lw=2.2):
    ax.plot([x0, x0 + L], [y0, y0], color="k", lw=lw, solid_capstyle="butt")
    ax.text(x0 + L / 2, y0 - 0.03 * (ax.get_ylim()[1] - ax.get_ylim()[0]), label, ha="center", va="top", fontsize=9.5)


fig = plt.figure(figsize=(15, 9.6))
gs = fig.add_gridspec(2, 6, height_ratios=[1.55, 0.75], hspace=0.08, wspace=0.05, left=0.01, right=0.99, top=0.95, bottom=0.03)

# ------------------------------------------------------------------ A: MADI library substrate (2-D sketch)
ax = fig.add_subplot(gs[0, 0:3])
rng = np.random.default_rng(4)
half = 30.0
pts = []
while len(pts) < 95:   # hard-core seeds (min spacing 6 um) only to avoid sliver cells in this sketch
    q = rng.uniform(-half * 1.4, half * 1.4, 2)
    if all(np.hypot(*(q - p_)) > 6.0 for p_ in pts):
        pts.append(q)
pts = np.array(pts)
vor = Voronoi(pts)
ax.add_patch(plt.Rectangle((-half, -half), 2 * half, 2 * half, color=ECS, zorder=0))
shrink = math.sqrt(0.80)  # 2-D analogue of ~80% intracellular packing
for i, reg in enumerate(vor.point_region):
    poly = vor.regions[reg]
    if -1 in poly or len(poly) == 0:
        continue
    v = vor.vertices[poly]
    c = pts[i]
    v = c + shrink * (v - c)
    area = 0.5 * abs(np.dot(v[:, 0], np.roll(v[:, 1], 1)) - np.dot(v[:, 1], np.roll(v[:, 0], 1)))
    perim = np.sum(np.hypot(*(v - np.roll(v, 1, axis=0)).T))
    if area < 12 or 2 * area / perim < 1.6:   # drop slivers (small inradius)
        continue
    ax.add_patch(Polygon(v, closed=True, fc=FILL, ec=EDGE, lw=0.8, zorder=1))
    if np.all(np.abs(c) < half):
        ax.plot(*c, ".", color=CD, ms=4, zorder=2)
# a few walkers crossing membranes (schematic arrows)
for (x0, y0, dx, dy) in [(-9, 6, 7.5, 3.5), (12, -10, -6, -6), (-14, -15, 5, -7)]:
    ax.annotate("", (x0 + dx, y0 + dy), (x0, y0), arrowprops=dict(arrowstyle="->", color=C2, lw=1.6), zorder=3)
ax.set_xlim(-half, half); ax.set_ylim(-half, half); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("MADI library: packed Voronoi cells, permeable walls", fontsize=13, pad=6)
scalebar(ax, half - 14, -half + 3, 10, "10 µm")

# ------------------------------------------------------------------ B: connected-cell test (z = 0 slice + walkers)
ax = fig.add_subplot(gs[0, 3:6])
g = geom("rad_thick_l40")
half = 50.0
res = 0.1
xs = np.arange(-half, half, res)
X, Y = np.meshgrid(xs, xs)
sl = G.inside_union_brute(g.prims, np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]).reshape(X.shape)
ax.add_patch(plt.Rectangle((-half, -half), 2 * half, 2 * half, color=ECS, zorder=0))
ax.imshow(np.where(sl[..., None], np.array(mpl.colors.to_rgb(FILL)), np.array(mpl.colors.to_rgb(ECS))),
          extent=[-half, half, -half, half], origin="lower", interpolation="nearest", zorder=1)
ax.contour(xs + res / 2, xs + res / 2, sl.astype(float), [0.5], colors=EDGE, linewidths=1.0, zorder=2)
ax.plot(0, 0, marker="o", ms=7, mfc="none", mec=EDGE, mew=1.2, zorder=3)
ax.plot(0, 0, marker=".", ms=3, color=EDGE, zorder=3)
# walkers: production wall rule (reject steps that leave the union), D = 3 um^2/ms
D, dt = 3.0, 0.01  # ms
nstep = int(49.0 / dt)
starts = np.array([[0.5, 1.0, 0.0], [-2.0, -3.0, 0.0], [14.0, 0.2, 0.0], [-25.0, 0.0, 0.3], [0.0, 30.0, 0.0], [0.3, -38.0, 0.0]])
wr = np.random.default_rng(11)
pos = starts.copy(); tr = [pos.copy()]
s = math.sqrt(2 * D * dt)
for _ in range(nstep):
    prop = pos + wr.normal(scale=s, size=pos.shape)
    ok = G.inside_union_brute(g.prims, prop)
    pos[ok] = prop[ok]; tr.append(pos.copy())
tr = np.array(tr)
cols = [CD, CD, C2, C2, GREEN, GREEN]
for k in range(len(starts)):
    ax.plot(tr[:, k, 0], tr[:, k, 1], color=cols[k], lw=0.7, alpha=0.9, zorder=4)
    ax.plot(*starts[k, :2], "o", color=cols[k], ms=3.5, zorder=5)
for rr_, ls in [(math.sqrt(2 * D * 19), "--"), (math.sqrt(2 * D * 49), ":")]:
    ax.add_patch(Circle((0, 0), rr_, fill=False, ec="#666666", ls=ls, lw=1.1, zorder=3))
for rr_, lab_ in [(math.sqrt(2 * D * 19), "Δ 19 ms"), (math.sqrt(2 * D * 49), "Δ 49 ms")]:
    ax.text(rr_ * 0.72 + 0.8, rr_ * 0.72 + 0.8, lab_, fontsize=9, color="#555555", zorder=6)
ax.set_xlim(-half, half); ax.set_ylim(-half, half); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("Connected-cell test: one soma + processes, impermeable walls", fontsize=13, pad=6)
scalebar(ax, half - 22, -half + 4, 10, "10 µm")
ax.text(-half + 2, -half + 3, "outside: 20% free water,\nadded to the signal (not simulated)", fontsize=9.5, color="#4d6a80", va="bottom")

# ------------------------------------------------------------------ C: process-length series, common scale
R = rot()


def proj_bbox(g, R):
    pts = []
    for row in g.prims:
        for p in (row[1:4], row[4:7]):
            q = R @ p
            pts += [[q[0] - row[7], q[1] - row[7]], [q[0] + row[7], q[1] + row[7]]]
    pts = np.array(pts)
    return pts.min(0), pts.max(0)


ax = fig.add_subplot(gs[1, 0:3])
x, ylo, yhi = 0.0, 0.0, 0.0
labels_c = []
for L in [10, 20, 40, 80, 160]:
    g = geom(f"rad_thick_l{L}")
    lo, hi = proj_bbox(g, R)
    cx = x - lo[0]
    draw_cell(ax, g, half=float(np.abs(np.r_[lo, hi]).max()) + 2, res=0.3, R=R, off=(cx, 0))
    labels_c.append(cx)
    ylo, yhi = min(ylo, lo[1]), max(yhi, hi[1])
    x = cx + hi[0] + 26
for cx, L in zip(labels_c, [10, 20, 40, 80, 160]):
    ax.text(cx, ylo - 6, f"{L} µm", ha="center", va="top", fontsize=11)
ax.set_xlim(-5, x); ax.set_ylim(ylo - 30, yhi + 5); ax.set_aspect("equal"); ax.axis("off")
ax.plot([5, 55], [yhi - 10, yhi - 10], "k", lw=2.2); ax.text(30, yhi - 16, "50 µm", ha="center", va="top", fontsize=9.5)
ax.set_title("Process length series: soma r = 6 µm, six processes r = 1 µm", fontsize=12.5, pad=4)

# ------------------------------------------------------------------ D: equal-volume shapes
shapes = [("sph_match", "Sphere"), ("rad_thick_l40", "6 thick"), ("rad_thin", "12 thin"),
          ("small_soma", "Small soma"), ("branched", "Branched"), ("cap_thick_l40", "Capped*")]
ax = fig.add_subplot(gs[1, 3:6])
for j, (m, lab) in enumerate(shapes):
    draw_cell(ax, geom(m), half=92, res=0.3, R=R, off=(j * 150, 0))
    ax.text(j * 150, -125, lab, ha="center", va="top", fontsize=11)
ax.set_xlim(-95, 5 * 150 + 95); ax.set_ylim(-140, 140); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("Same total volume (1.67 pL), different shape", fontsize=12.5, pad=4)
ax.text(0.99, 0.97, "*0.5 µm gap seals each process\noff from the soma", transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#555555")

fig.text(0.01, 0.955, "A", fontsize=16, weight="bold"); fig.text(0.505, 0.955, "B", fontsize=16, weight="bold")
fig.text(0.01, 0.335, "C", fontsize=16, weight="bold"); fig.text(0.505, 0.335, "D", fontsize=16, weight="bold")
fig.savefig(OUT / "00_simulation_environment.png", bbox_inches="tight", pad_inches=0.1)
print("wrote 00_simulation_environment.png")
