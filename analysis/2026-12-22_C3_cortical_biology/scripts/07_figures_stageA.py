"""Stage A QC and prediction figures (reference maps only)."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize; from scipy.spatial import ConvexHull; from engine import *; import glob
INK, MUT = "#191919", "#666666"; plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": MUT, "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False})
SEQ = LinearSegmentedColormap.from_list("s", ["#e6f0fc", "#257de0", "#0b2f5c"]); DIV = LinearSegmentedColormap.from_list("d", ["#257de0", "#f0f0f0", "#ec4647"])
AT = NM / "atlases/fsaverage"; F = STUDY / "figures"; MESH = {}
for H in "LR":
    s = gii(AT / f"tpl-fsaverage_den-164k_hemi-{H}_sphere.surf.gii")[0][:10242]; t = ConvexHull(s).simplices
    MESH[H] = (gii(AT / f"tpl-fsaverage_den-164k_hemi-{H}_inflated.surf.gii")[0][:10242], t)
def surf(ax, H, vals, view, cmap, norm):
    v, t = MESH[H]; side = (-1 if H == "L" else 1) * (1 if view == "lat" else -1); c = v[t].mean(1); n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); n *= np.sign(np.einsum("ij,ij->i", n, c - v.mean(0)))[:, None]
    n /= np.linalg.norm(n, axis=1, keepdims=True); keep = n[:, 0] * side > 0; o = np.flatnonzero(keep)[np.argsort(c[keep, 0] * side)]; f = vals[t[o]]; bad = np.isnan(f).any(1)
    col = cmap(norm(np.where(bad, 0, np.nan_to_num(f).mean(1)))); col[bad] = (.8, .8, .8, 1); col[:, :3] *= (.72 + .28 * np.abs(n[o, 0]))[:, None]
    ax.add_collection(PolyCollection(np.stack([v[t[o]][:, :, 1] * side, v[t[o]][:, :, 2]], 2), facecolors=col, edgecolors=col, linewidths=.2)); ax.autoscale(); ax.set_aspect("equal"); ax.axis("off")
m = np.load(STUDY / "derived/vertex_maps_fsaverage164k.npz")
P = [("H1a  Layer IV fraction\n(BigBrain, 1 donor)", "bb_L4_frac", 1), ("H1b  Staining darkness\n(BigBrain, 1 donor)", "bb_stain_mean_raw", -1), ("H2  T1w/T2w ratio\n(HCP group)", "t1wt2w", 1), ("H3  FC gradient 1\n(Margulies)", "fc_g1", 1), ("H4  Cortical thickness\n(HCP group)", "thickness", 1)]
fig, ax = plt.subplots(5, 4, figsize=(9, 9.5))
for i, (n, k, s) in enumerate(P):
    x = {H: s * m[f"{H}_{k}"][:10242] for H in "LR"}; a = np.concatenate(list(x.values())); nm = Normalize(*np.nanpercentile(a, [2, 98]))
    for j, (H, v) in enumerate((("L", "lat"), ("L", "med"), ("R", "med"), ("R", "lat"))): surf(ax[i, j], H, x[H], v, SEQ, nm)
    ax[i, 0].text(-.05, .5, n, transform=ax[i, 0].transAxes, ha="right", va="center")
for j, t in enumerate(("Left lateral", "Left medial", "Right medial", "Right lateral")): ax[0, j].set_title(t, fontsize=9, color=MUT)
fig.suptitle("Primary reference maps on fsaverage (light = low, dark = high; 2nd-98th percentile; grey = excluded)", fontsize=10, y=.995); fig.subplots_adjust(left=.2, right=.99, top=.94, bottom=.01, wspace=.02, hspace=.05); fig.savefig(F / "A1_reference_maps.png", dpi=170); plt.close(fig)
def heat(ax, M, fmt, v):
    ax.imshow(M.values, cmap=DIV, vmin=-v, vmax=v, aspect="auto"); ax.set_xticks(range(M.shape[1]), M.columns, rotation=30, ha="right"); ax.set_yticks(range(len(M)), M.index); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    for i in range(M.shape[0]):
        for j in range(M.shape[1]): ax.text(j, i, fmt.format(M.values[i, j]), ha="center", va="center", color="white" if abs(M.values[i, j]) > .75 * v else INK, fontsize=8)
nice = dict(bb_L4_frac="H1a layer IV", stain_dark="H1b stain", t1wt2w="H2 T1w/T2w", fc_g1="H3 FC G1", thickness="H4 thickness", curv="H4 curvature")
fig, ax = plt.subplots(1, 2, figsize=(12, 4)); c = pd.read_csv(STUDY / "derived/reference_corr_DKT.csv", index_col=0).loc[list(nice), list(nice)].rename(index=nice, columns=nice); heat(ax[0], c, "{:.2f}", 1); ax[0].set_title("Spearman correlation between maps (DKT, 62 parcels)", fontsize=10)
heat(ax[1], contrast_z("DKT").rename(columns=nice).rename(index=lambda s: s.replace(" minus ", "\nminus ")), "{:+.1f}", 2.5); ax[1].set_title("Reference difference per contrast (z units; colour capped at 2.5)", fontsize=10); fig.tight_layout(); fig.savefig(F / "A2_collinearity_and_contrasts.png", dpi=170); plt.close(fig)
o = pd.read_csv(STUDY / "derived/overlap_DK_DKT.csv").groupby("region").dice_DK_vs_DKT.mean().sort_values(); f = pd.concat(map(pd.read_csv, glob.glob(str(STUDY / "derived/fwer_*.csv")))); g = f.groupby(["adjust", "parc", "L"])
fig, ax = plt.subplots(1, 2, figsize=(11, 6)); ax[0].hlines(range(len(o)), 0, o, color="#257de0", lw=2); ax[0].plot(o, range(len(o)), "o", color="#257de0", ms=5); ax[0].set_yticks(range(len(o)), o.index, fontsize=7.5); ax[0].axvline(.8, color=MUT, lw=.8, ls=":"); ax[0].set_xlabel("Dice overlap, DK vs DKT (mean of hemispheres)"); ax[0].set_title("Same name, different territory: DK vs DKT", fontsize=10)
s = [("Spin only, .05", g.spin.apply(lambda x: (x < .05).mean())), ("Moran only, .05", g.moran.apply(lambda x: (x < .05).mean())), ("Both, .05", g.both.apply(lambda x: (x < .05).mean())), ("Both, .01 (frozen)", g.both.apply(lambda x: (x < .01).mean()))]
for i, (n, v) in enumerate(s): ax[1].plot(v, np.full(len(v), i) + np.linspace(-.2, .2, len(v)), "o", color="#257de0", ms=5, alpha=.8)
ax[1].set_yticks(range(4), [n for n, _ in s]); ax[1].invert_yaxis(); ax[1].axvline(.05, color=INK, lw=.8); ax[1].text(.052, -.38, "5% target", fontsize=8, color=MUT); ax[1].set_xlim(0, .27); ax[1].set_xlabel("Any-map false-positive rate on synthetic null maps"); ax[1].set_title("Decision-rule calibration (18 scenarios each)", fontsize=10); fig.tight_layout(); fig.savefig(F / "A3_overlap_and_calibration.png", dpi=170)
