"""Vertex maps on fsaverage-164k and DK / DKT parcel tables, plus mapping QC numbers."""
import json, numpy as np, pandas as pd
from c3lib import *
AT = NM / "atlases"; out = {}; qc = {}; tabs = {"DK": [], "DKT": [], "DK_from5": []}; ov = []
prof = np.loadtxt(BB / "tpl-fsaverage_den-164k_desc-profiles.txt", delimiter=",", dtype=np.float32); assert prof.shape == (50, 327684), prof.shape
eco = np.loadtxt(EXT / "enigma/economo_koskinas_fsa5.csv", dtype=int); assert eco.size == 20484

def mean_curv(v, t, area):
    """Discrete mean curvature (cotangent Laplacian), + = sulcal fundus under the sign fixed below."""
    L = np.zeros_like(v, dtype=float); A = np.zeros(len(v)); N = np.zeros_like(L)
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        i, j, k = t[:, a], t[:, b], t[:, c]; u, w = v[i] - v[k], v[j] - v[k]; cr = np.cross(u, w); n = np.linalg.norm(cr, axis=1)
        cot = np.einsum("ij,ij->i", u, w) / np.maximum(n, 1e-9); e = cot[:, None] * (v[j] - v[i])
        for q in range(3): L[:, q] += np.bincount(i, e[:, q], len(v)) - np.bincount(j, e[:, q], len(v)); N[:, q] += np.bincount(k, cr[:, q], len(v))
        A += np.bincount(k, n / 6, len(v))
    N /= np.linalg.norm(N, axis=1, keepdims=True); return np.einsum("ij,ij->i", L, N) / (4 * np.maximum(A, 1e-6))

for H in "LR":
    h = FS[H]; f = lambda s: AT / f"fsaverage/tpl-fsaverage_den-164k_hemi-{H}_{s}"
    sph = gii(f("sphere.surf.gii"))[0]; area = gii(f("desc-vaavg_midthickness.shape.gii"))[0].astype(float)
    mw = gii(f("desc-nomedialwall_dparc.label.gii"))[0] > 0; wv, wt = gii(f("white.surf.gii")); pv = gii(f("pial.surf.gii"))[0]
    # BigBrain -> fsaverage
    msm, tri = gii(BB / f"{h}.sphere_fsavg_rsled_like_BigBrain.sphere.reg.surf.gii"); tgt = gii(BB / f"{h}.fsavg.sphere.surf.gii")[0]
    qc[f"{H}_fsavg_sphere_maxdiff"] = float(np.abs(tgt - sph).max()); bw = bary_weights(msm, tri, tgt)
    qc[f"{H}_bb_targets_outside_tri"] = int((bw[2] < -1e-3).sum())
    Lr = np.stack([np.loadtxt(BB / f"tpl-bigbrain_hemi-{H}_desc-layer{i}_thickness.txt") for i in range(1, 7)]); tot = Lr.sum(0); ok = tot > 0
    M = {"bb_total_thickness": resample(tot, bw, ok)}; fr = np.where(ok, Lr / np.where(ok, tot, 1), np.nan)
    for i in range(6): M[f"bb_L{i+1}_frac"] = resample(fr[i], bw, ok); M[f"bb_L{i+1}_thick"] = resample(Lr[i], bw, ok)
    for g in ("Hist_G1", "Hist_G2"):
        x = np.loadtxt(BB / f"tpl-bigbrain_hemi-{H}_desc-{g}.txt"); mine = resample(x, bw, x != 0)
        ref = gii(BB / f"tpl-fsaverage_hemi-{H}_den-164k_desc-{g}.shape.gii")[0]; m = np.isfinite(mine) & (ref != 0) & mw
        qc[f"{H}_{g}_resample_vs_BigBrainWarp_r"] = float(np.corrcoef(mine[m], ref[m])[0, 1]); M["bb_" + g] = mine
    P = prof[:, (0 if H == "L" else 163842):][:, :163842]; good = (P > 0).all(0) & ok[bw[0]].all(1)
    qc[f"{H}_depth_profile_mean_every5"] = P[:, good & mw].mean(1)[::5].round(0).tolist()
    M["bb_stain_mean_raw"] = np.where(good, P.mean(0), np.nan)
    s, t32 = gii(AT / f"fsLR/tpl-fsLR_space-fsaverage_den-32k_hemi-{H}_sphere.surf.gii"); mw32 = gii(AT / f"fsLR/tpl-fsLR_den-32k_hemi-{H}_desc-nomedialwall_dparc.label.gii")[0] > 0
    b2 = bary_weights(s, t32, sph); qc[f"{H}_fslr_targets_outside_tri"] = int((b2[2] < -1e-3).sum())
    for key, src in (("t1wt2w", "hcps1200_desc-myelinmap"), ("thickness", "hcps1200_desc-thickness"), ("fc_g1", "margulies2016_desc-fcgradient01"), ("sa_axis", "sydnor2021_desc-SAaxis")):
        M[key] = resample(gii(NM / f"source-{src}_space-fsLR_den-32k_hemi-{H}_feature.func.gii")[0].astype(float), b2, mw32)
    M["sulc"] = gii(f("desc-sulc_midthickness.shape.gii"))[0].astype(float); K = mean_curv((wv + pv) / 2, wt, area)
    if np.corrcoef(K, M["sulc"])[0, 1] < 0: K = -K
    M["curv"] = np.clip(K, *np.percentile(K, [1, 99])); M["area_v"] = area
    for k in M:
        if k != "area_v": M[k] = np.where(mw, M[k], np.nan)
    out.update({f"{H}_{k}": v.astype(np.float32) for k, v in M.items()})
    mid = (wv + pv) / 2; e5 = eco[(0 if H == "L" else 10242):][:10242]; e164 = e5[cKDTree(sph[:10242]).query(sph, workers=-1)[1]]
    lab = {p: load_parc(p, H) for p in tabs}
    for p, L in lab.items():
        L = np.where(mw, L, "unknown") if p != "DK" else L
        names = sorted(set(L) - EXCLUDE); d = pd.DataFrame({"hemi": H, "region": names}); d["lobe"] = d.region.map(LOBE); assert d.lobe.notna().all()
        for k, x in M.items():
            if k == "area_v": continue
            v, c = parcel_mean(x, L, area, names); d[k] = v
            if k in ("bb_L4_frac", "bb_stain_mean_raw", "t1wt2w", "fc_g1"): d["cov_" + k] = c
        d["area_mm2"] = [area[L == n].sum() for n in names]
        for q, a in enumerate("xyz"): d["sph_" + a] = [np.average(sph[L == n][:, q], weights=area[L == n]) for n in names]; d["mid_" + a] = [np.average(mid[L == n][:, q], weights=area[L == n]) for n in names]
        d["economo_majority"] = [int(np.bincount(e164[L == n], weights=area[L == n]).argmax()) for n in names]; tabs[p].append(d)
    A, B = lab["DK"], np.where(mw, lab["DKT"], "unknown"); C = np.where(mw, lab["DK_from5"], "unknown")
    for n in sorted(set(A) - EXCLUDE):
        dice = lambda X: 2 * area[(A == n) & (X == n)].sum() / (area[A == n].sum() + area[X == n].sum())
        other = pd.Series(area[A == n]).groupby(B[A == n]).sum().sort_values(ascending=False) / area[A == n].sum()
        ov.append(dict(hemi=H, region=n, dice_DK_vs_DKT=dice(B), dice_DK164_vs_DKfrom5=dice(C), DK_area_goes_to_DKT="; ".join(f"{i}:{x:.2f}" for i, x in other.head(3).items())))
np.savez_compressed(STUDY / "derived/vertex_maps_fsaverage164k.npz", **out)
for p in ("DK", "DKT", "DK_from5"): pd.concat(tabs[p], ignore_index=True).to_csv(STUDY / f"derived/parcels_{p}.csv", index=False)
o = pd.DataFrame(ov); o.to_csv(STUDY / "derived/overlap_DK_DKT.csv", index=False)
a, b = (pd.read_csv(STUDY / f"derived/parcels_{p}.csv").set_index(["hemi", "region"]) for p in ("DK", "DK_from5"))
qc["upsampling_effect_r"] = {k: float(np.corrcoef(a[k], b.loc[a.index, k])[0, 1]) for k in ("bb_L4_frac", "t1wt2w", "fc_g1", "thickness", "curv")}
(STUDY / "derived/mapping_qc.json").write_text(json.dumps(qc, indent=1)); print(json.dumps(qc, indent=1))
d = pd.concat(tabs["DK"]); print(d.groupby("region")[["bb_L4_frac", "bb_stain_mean_raw", "bb_Hist_G1", "bb_Hist_G2", "t1wt2w", "fc_g1", "thickness", "curv", "sulc", "bb_total_thickness", "cov_bb_L4_frac", "economo_majority"]].mean().round(3).to_string())
print(o.sort_values("dice_DK_vs_DKT").head(14).to_string())
