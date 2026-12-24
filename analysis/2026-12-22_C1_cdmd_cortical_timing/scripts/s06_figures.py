import json, numpy as np, pandas as pd, nibabel as nib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from c1common import *
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999", "axes.labelcolor": "#191919", "text.color": "#191919",
  "xtick.color": "#666", "ytick.color": "#666", "axes.grid": True, "grid.color": "#eee", "grid.linewidth": .8, "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "axes.titlesize": 9.5, "axes.titlelocation": "left"})
C = {"V1": "#257de0", "S1": "#f47230", "M1": "#00b894"}; ROI = {"V1": "pericalcarine", "S1": "postcentral", "M1": "precentral"}; GR = "#999999"
DIV = LinearSegmentedColormap.from_list("d", ["#0e3d7e", "#338ced", "#cce3fd", "#eeeeee", "#fbd3bd", "#f47230", "#8a3208"]); SEQ = LinearSegmentedColormap.from_list("s", ["#f3f8fe", "#84b9f3", "#257de0", "#0e3d7e"])
R = json.load(open(TAB/"results.json")); t = pd.read_csv(TAB/"parcel_session_T.csv"); sh = pd.read_csv(TAB/"parcel_session_shells.csv"); g = pd.read_csv(TAB/"parcel_group_map.csv")
b1 = (t.part == "real") & (t.session == "ses-01"); B = (2500, 5000)

# 1 timing curves
f, ax = plt.subplots(1, 3, figsize=(11, 3.4)); q = sh[(sh.part == "real") & (sh.session == "ses-01") & (sh.b_s_mm2 <= 9850)]
for r, n in ROI.items():
    m = q[q.parcel == n].groupby(["Delta_ms", "b_s_mm2"]).S_norm.mean()
    for d, ls, mk in ((19, "-", "o"), (49, "--", "s")): ax[0].plot(m[d].index/1000, m[d].values, ls, marker=mk, ms=4, lw=1.6, color=C[r], label=f"{r}, {d} ms")
ax[0].set_yscale("log"); ax[0].set_xlabel("b (ms/µm²)"); ax[0].set_ylabel("S / S(0)"); ax[0].legend(fontsize=7, frameon=False); ax[0].set_title("Direction-averaged signal, group mean")
for k, b in enumerate(B):
    a = ax[k+1]; x = t[b1 & (t.b_s_mm2 == b)]
    x = x.assign(Tc=x["T"]-x[x.eligible].groupby("participant")["T"].transform("mean").reindex(x.index).fillna(0)); w = np.stack([x[x.parcel == n].groupby("participant").Tc.mean().values for n in ROI.values()], 1)
    a.plot(range(3), w.T, color="#ddd", lw=.8, zorder=1)
    for j, r in enumerate(ROI): a.scatter(np.full(len(w), j), w[:, j], s=26, color=C[r], edgecolor="w", lw=.8, zorder=2); a.hlines(w[:, j].mean(), j-.22, j+.22, color="#191919", lw=2, zorder=3)
    a.axhline(0, color=GR, lw=.8); a.set_xticks(range(3), ROI); a.set_xlim(-.5, 2.5); a.set_title(f"T at b = {b}, relative to the cortical mean"); a.set_ylabel("ΔT (log units)")
f.tight_layout(); f.savefig(FIG/"fig1_regional_timing_curves.png"); plt.close(f)

# 2 primary
f, ax = plt.subplots(1, 2, figsize=(11, 5.2), width_ratios=[1, 1.7]); m, v = [np.array(R["primary"][k]["values"]) for k in ("d2_M1S1", "d2_V1S1")]
a = ax[0]; a.plot([0, 1], np.stack([v, m]), color="#ccc", lw=1); a.scatter(np.zeros(14), v, color=C["V1"], s=36, edgecolor="w", zorder=3); a.scatter(np.ones(14), m, color=C["M1"], s=36, edgecolor="w", zorder=3)
a.hlines([v.mean(), m.mean()], [-.15, .85], [.15, 1.15], color="#191919", lw=2.2, zorder=4); a.axhline(0, color=GR, lw=.8); a.set_xticks([0, 1], ["V1–S1", "M1–S1"]); a.set_xlim(-.4, 1.4); a.set_ylabel("cross-validated squared distance"); a.set_title(f"Primary: D = {R['primary']['D']['mean']:.2f}, p = {R['primary']['D']['p_signflip']:.4f} (n = 14)")
fr = pd.read_csv(TAB/"primary_and_robustness.csv"); fr = fr[~fr.analysis.isin(["interp_logspline_log1p", "pvc_logspline_log1p"])]; a = ax[1]; y = np.arange(len(fr))[::-1]
a.hlines(y, fr.ci_lo, fr.ci_hi, color="#9dc8f7", lw=2.5); a.scatter(fr.D_mean, y, s=30, color=np.where(fr.p_signflip < .05, "#1757ac", "#ffffff"), edgecolor="#1757ac", zorder=3); a.axvline(0, color="#191919", lw=.8); a.set_yticks(y, [f"{n}  (n={k})" for n, k in zip(fr.analysis, fr.n)], fontsize=7); a.set_xlabel("D (> 0: S1 nearer V1;  < 0: S1 nearer M1)"); a.set_title("Every version of the contrast, 95% CI (filled: p < 0.05)")
f.tight_layout(); f.savefig(FIG/"fig2_primary_and_robustness.png"); plt.close(f)

# 3 surface maps
FS = RAW/"derivatives/fastsurfer/sub-002/surf"; cz = np.load(WORK/"centroids.npz"); el = g.eligible.values
def draw(ax, h, view, val, vm):
    x, fc = nib.freesurfer.read_geometry(str(FS/f"{h}.inflated")); lab = cz[h]; sulc = nib.freesurfer.read_morph_data(str(FS/f"{h}.sulc"))
    s = 1 if (h == "lh") == (view == "lat") else -1                                   # camera on -x (s=1) or +x
    d = x[:, 0]*(-s); px = np.c_[-s*x[:, 1], x[:, 2]]; tri = px[fc]; e1, e2 = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]; ok = np.abs(e1[:, 0]*e2[:, 1]-e1[:, 1]*e2[:, 0]) > 0
    n = np.cross(x[fc[:, 1]]-x[fc[:, 0]], x[fc[:, 2]]-x[fc[:, 0]]); n = n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); fr = (n[:, 0]*(-s) > 0) & ok
    lut = np.full(3000, np.nan); lut[LABELS[el]] = val[el]; fv = lut[np.median(lab[fc], 1).astype(int)]; col = DIV(np.clip((fv+vm)/(2*vm), 0, 1)); col[np.isnan(fv)] = (.8, .8, .8, 1)
    col[:, :3] *= (.72+.28*np.abs(n[:, 0]))[:, None]*(1-.10*(sulc[fc].mean(1) > 0))[:, None]; o = np.argsort(d[fc].mean(1)); o = o[fr[o]]
    ax.add_collection(PolyCollection(tri[o], facecolors=col[o], edgecolors=col[o], lw=.2, rasterized=True)); ax.set_xlim(px[:, 0].min(), px[:, 0].max()); ax.set_ylim(px[:, 1].min(), px[:, 1].max()); ax.set_aspect("equal"); ax.axis("off")
rows_ = [("T_2500", "T, b = 2500"), ("T_5000", "T, b = 5000"), ("T_pvc_5000", "PV-corrected, b = 5000"), ("T_anat_adj_5000", "Anatomy-adjusted, b = 5000"), ("T_beyond_ADC_S19_5000", "Beyond ADC and S(19 ms), b = 5000")]
f, ax = plt.subplots(len(rows_), 4, figsize=(10, 9.5))
for i, (c, ti) in enumerate(rows_):
    v = g[c].values-g[c][el].mean(); vm = np.percentile(np.abs(v[el]), 95)
    for j, (h, w) in enumerate((("lh", "lat"), ("lh", "med"), ("rh", "med"), ("rh", "lat"))): draw(ax[i, j], h, w, v, vm)
    ax[i, 0].text(0, 1.04, ti, transform=ax[i, 0].transAxes, fontsize=9); sm = plt.cm.ScalarMappable(cmap=DIV, norm=plt.Normalize(-vm, vm)); cb = f.colorbar(sm, ax=ax[i], fraction=.015, pad=.01); cb.outline.set_visible(False)
f.suptitle("Group mean T per Desikan–Killiany parcel, relative to the cortical mean (n = 14). Drawn on the inflated surface of one participant (sub-002). Grey: not eligible or medial wall.", fontsize=8, x=.02, ha="left", y=.93)
f.savefig(FIG/"fig3_surface_maps.png", dpi=170); plt.close(f)

# 4 similarity
G = pd.read_csv(TAB/"cv_distance_matrix_DK_hemimean.csv", index_col=0); from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
W = np.maximum(G.values, 0); W = (W+W.T)/2; np.fill_diagonal(W, 0); o = leaves_list(linkage(squareform(W, checks=False), "average", optimal_ordering=True)); f, a = plt.subplots(figsize=(8, 7)); im = a.imshow(np.sqrt(W[np.ix_(o, o)]), cmap=SEQ.reversed()); nm = G.index.values[o]; a.set_xticks(range(len(o)), nm, rotation=90, fontsize=7); a.set_yticks(range(len(o)), nm, fontsize=7); a.grid(False)
for l in a.get_xticklabels()+a.get_yticklabels():
    if l.get_text() in ROI.values(): l.set_fontweight("bold"); l.set_color("#191919")
cb = f.colorbar(im, fraction=.04); cb.set_label("distance between T profiles (dark = similar)"); a.set_title("Cross-validated similarity of temporal profiles, hemisphere mean (n = 14)"); f.savefig(FIG/"fig4_similarity_matrix.png"); plt.close(f)

# 5 repeatability
f, ax = plt.subplots(1, 4, figsize=(14, 3.6)); re = t[(t.part == "real") & t.eligible & t.participant.isin([f"sub-{i:03d}" for i in range(1, 8)])].copy(); re["Tc"] = re["T"]-re.groupby(["participant", "session", "b_s_mm2"])["T"].transform("mean")
for k, b in enumerate(B):
    p = re[re.b_s_mm2 == b].pivot_table(index=["participant", "dk_label"], columns="session", values="Tc"); a = ax[k]; a.scatter(p["ses-01"], p["ses-02"], s=9, color="#257de0", alpha=.45, lw=0); l = [p.values.min(), p.values.max()]; a.plot(l, l, color=GR, lw=1); a.set_xlabel("scan 1, ΔT"); a.set_ylabel("rescan, ΔT"); a.set_title(f"b = {b}: rescan map r = {R['reliability']['T_prim'][str(k)]['rescan_r_mean']:.2f}")
    p = g[g.eligible].pivot(index="parcel", columns="hemi", values=f"T_{b}").dropna(); a = ax[2]
    a.scatter(p.L-p.L.mean(), p.R-p.R.mean(), s=22, color=["#6aabf1", "#0f4a96"][k], edgecolor="w", lw=.6, label=f"b = {b}, r = {np.corrcoef(p.L, p.R)[0,1]:.2f}")
ax[2].axline((0, 0), slope=1, color=GR, lw=1); ax[2].legend(frameon=False, fontsize=7); ax[2].set_xlabel("left hemisphere, ΔT"); ax[2].set_ylabel("right hemisphere, ΔT"); ax[2].set_title("Left–right homologues, group mean")
vc = pd.read_csv(TAB/"variance_components.csv"); vc = vc[vc.component != "scan_global"]; vc = vc[vc.component != "participant"]; a = ax[3]; cs = ["parcel", "participant_x_parcel", "residual"]
for k, b in enumerate(B): z = vc[vc.b == b].set_index("component").variance.clip(lower=0).loc[cs]; a.barh(np.arange(3)[::-1]+(.18 if k == 0 else -.18), np.sqrt(z), height=.32, color=["#6aabf1", "#0f4a96"][k], label=f"b = {b}")
a.set_yticks([2, 1, 0], ["region (shared by people)", "region × person", "scan–rescan noise"]); a.set_xlabel("SD of T"); a.legend(frameon=False, fontsize=7); a.set_title("Where regional variation comes from (7 pairs)"); f.tight_layout(); f.savefig(FIG/"fig5_repeatability.png"); plt.close(f)

# 6 confounds and controls
f, ax = plt.subplots(1, 4, figsize=(14, 3.6)); e = g[g.eligible]
for a, (c, xl) in zip(ax, (("thickness_proxy", "thickness proxy (mm)"), ("csf_frac", "CSF fraction in mask"), ("wm_frac", "WM fraction in mask"))):
    y = e.T_5000-e.T_5000.mean(); a.scatter(e[c], y, s=16, color="#bbb", lw=0)
    for r, n in ROI.items(): m_ = e.parcel == n; a.scatter(e[c][m_], y[m_], s=46, color=C[r], edgecolor="w", label=r, zorder=3)
    a.set_xlabel(xl); a.set_ylabel("ΔT, b = 5000"); a.set_title(f"r = {np.corrcoef(e[c], y)[0,1]:.2f} over {len(e)} parcels")
ax[0].legend(frameon=False, fontsize=7); a = ax[3]
for p_, c in (("real", "#257de0"), ("mag", "#f47230")): z = np.array(R["floor"][p_]["ventricle"])[9:]; a.plot([.2, .95, 2.3, 4.25, 6.75, 9.85, 13.5, 17.8], z, marker="o", ms=4, color=c, label=f"{'real-valued' if p_=='real' else 'magnitude'}")
a.axhline(0, color="#191919", lw=.8); a.set_ylim(-.01, .08); a.set_xlabel("b (ms/µm²)"); a.set_ylabel("ventricle S / S(0), 49 ms"); a.legend(frameon=False, fontsize=7); a.set_title("Noise floor check in CSF"); f.tight_layout(); f.savefig(FIG/"fig6_confounds_and_floor.png"); plt.close(f)
