"""Second pass from the released CSVs only (no shared code): cross-session D, neighbour/pole sensitivity; diagnostic figure; C3 parcel definition."""
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
T_ = Path(__file__).resolve().parents[1]/"tables"; F_ = T_.parent/"figures"
t = pd.read_csv(T_/"parcel_session_T.csv"); r = json.load(open(T_/"results.json")); a = json.load(open(T_/"amendments.json")); pn = json.load(open(T_/"pv_null.json")); g = pd.read_csv(T_/"parcel_group_map.csv"); o = {}
R = t[t.part == "real"]; P = R.set_index(["participant", "session", "hemi", "parcel", "b_s_mm2"])["T"]; sc = dict(zip((2500, 5000), r["scale_s_2500_5000"])); D = []
for s in [f"sub-{i:03d}" for i in range(1, 8)]:
    d = lambda q: sum((P[s, "ses-01", h, q, b]-P[s, "ses-01", h, "postcentral", b])*(P[s, "ses-02", h, q, b]-P[s, "ses-02", h, "postcentral", b])/sc[b]**2/2 for h in "LR" for b in sc); D.append(d("precentral")-d("pericalcarine"))
o["cross_session_D_from_csv"] = float(np.mean(D)); o["matches"] = bool(abs(np.mean(D)-r["robustness"]["rescan_cross_session"]["mean"]) < 1e-9)
bad = ["temporalpole", "entorhinal", "frontalpole", "medialorbitofrontal", "lateralorbitofrontal"]; e = g[g.eligible]; k = ~e.parcel.isin(bad)
o["thickness_r_all"] = [float(np.corrcoef(e[f"T_{b}"], e.thickness_proxy)[0, 1]) for b in sc]; o["thickness_r_without_susceptibility_parcels"] = [float(np.corrcoef(e[k][f"T_{b}"], e[k].thickness_proxy)[0, 1]) for b in sc]
b1 = R[(R.session == "ses-01") & R.eligible & ~R.parcel.isin(bad)]; L = {}
for b in sc:
    X = b1[b1.b_s_mm2 == b].pivot(index="participant", columns="dk_label", values="T").values; L[b] = float(np.mean([np.corrcoef(X[i], np.delete(X, i, 0).mean(0))[0, 1] for i in range(14)]))
o["lopo_without_susceptibility_parcels"] = L; p = g[g.eligible & ~g.parcel.isin(bad)]
o["LR_without_susceptibility_parcels"] = {b: float(p.pivot(index="parcel", columns="hemi", values=f"T_{b}").dropna().corr().iloc[0, 1]) for b in sc}
o["n_rows_table"] = len(t); o["undefined_T"] = int(t["T"].isna().sum()); o["nonpos_b0_voxels_pct"] = float(100*R[R.b_s_mm2 == 2500].n_nonpos_b0_vox.sum()/R[R.b_s_mm2 == 2500].n_vox.sum()); o["neg_vox_frac_b4250"] = float(R[R.b_s_mm2 == 5000].neg_vox_frac_nearest_49ms_shell.mean()); o["median_direction_se"] = R.groupby("b_s_mm2").T_se_direction_bootstrap.median().tolist()
(T_/"final_checks.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
g[["hemi", "parcel", "dk_label", "eligible", "n_vox_median", "gm_frac", "wm_frac", "csf_frac", "thickness_proxy", "curvature_proxy", "snr_b0", "sphere_x", "sphere_y", "sphere_z"]].to_csv(T_/"parcel_definition.csv", index=False)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#eee", "axes.axisbelow": True, "axes.titlesize": 9.5, "axes.titlelocation": "left", "savefig.bbox": "tight", "savefig.dpi": 150})
f, ax = plt.subplots(1, 4, figsize=(15, 3.7)); q = R[(R.b_s_mm2 == 5000)].pivot_table(index=["participant", "session"], columns="parcel", values="T"); dv, dm = q.pericalcarine-q.postcentral, q.precentral-q.postcentral
for A, d, c, n in ((ax[0], dv, "#257de0", "V1"), (ax[1], dm, "#00b894", "M1")):
    w = d.unstack()[["ses-01", "ses-02"]].dropna(); A.plot([0, 1], w.values.T, color=c, marker="o", ms=5, lw=1.4); A.axhline(0, color="#191919", lw=.8); A.set_xticks([0, 1], ["scan 1", "rescan"]); A.set_xlim(-.3, 1.3); A.set_ylim(-.21, .21); A.set_ylabel("ΔT, b = 5000"); A.set_title(f"{n} minus S1, same day, 7 people")
z = np.load(T_.parent/"work/amend_arrays.npz"); W = z["W_"]; x, y = z["dW"][:, W, 1].ravel(), z["dG"][:, W, 1].ravel(); A = ax[2]; A.scatter(x, y, s=9, color="#257de0", alpha=.45, lw=0); A.axline((0, 0), slope=1, color="#999", lw=1); A.set_xlabel("rescan change, adjacent white matter"); A.set_ylabel("rescan change, cortical parcel"); A.set_title(f"Scan error is shared with nearby WM (slope {a['A2_WM_neighbour']['slope_GM_on_WM'][1]:.2f})")
A = ax[3]; bl = ["0", "2", "3", "4"]
for j, (b, c) in enumerate((("2500", "#6aabf1"), ("5000", "#0f4a96"))): A.bar(np.arange(5)+(j-.5)*.36, [pn[f"blur_{m}mm"][b]["null_map_sd"] for m in bl]+[pn["blur_0mm"][b]["observed_map_sd"]], width=.32, color=c, label=f"b = {b}")
A.set_xticks(range(5), [f"null,\n{m} mm" for m in bl]+["measured"]); A.set_ylabel("SD of group map across parcels"); A.legend(frameon=False, fontsize=7); A.set_title("Uniform-cortex null vs measured map"); f.tight_layout(); f.savefig(F_/"fig7_scan_error_and_pv_null.png")
