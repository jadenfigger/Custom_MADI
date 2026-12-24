"""Independent check. Imports nothing from the pipeline.
Part 1: whole-image nibabel load, parcel medians of T and lnE for one visit against the exported tables.
Part 2: primary statistics rebuilt from the exported table with plain loops against results.json.
Usage: python -B verify.py <study> image <sub> <ses> | python -B verify.py <study> stats"""
import sys, json, glob, os, itertools, math
import numpy as np, pandas as pd, nibabel as nib
st, mode = sys.argv[1:3]; tab = pd.read_csv(f"{st}/outputs/parcel_timing_long.csv")
if mode == "image":
    s, e = int(sys.argv[3]), int(sys.argv[4]); v = f"sub-{s:02d}_ses-{e:02d}"; r = f"data/subjects/connectome2_ds008771/derivatives/preproc/sub-{s:02d}/ses-{e:02d}/dwi/{v}_"
    seg = r + "space-dwi_desc-dktaparcaseg_dseg.nii.gz"
    if not os.path.exists(seg): seg = f"data/external/ds008771_labels_regen/labels/{v}_dwi.nii.gz"
    lab = np.asanyarray(nib.load(seg).dataobj); w = np.where((lab >= 1000) & (lab < 3000)); lv = lab[w]
    dat = np.asanyarray(nib.load(r + "desc-preproc_dwi.nii.gz").dataobj, dtype=np.float32)[w].astype(np.float64)
    bv, de = (np.array(open(r + "desc-preproc_dwi" + x).read().split(), float) for x in (".bval", ".delta"))
    zero = {d: dat[:, (bv < 50) & (de == d)].mean(1) for d in (12, 15, 20, 27, 45)}
    E = {(d, b): dat[:, (abs(bv - b) < 100) & (de == d)].mean(1) / zero[d] for d in (27, 45) for b in (1000, 2500, 5000, 7500, 10000)}
    good = np.ones(len(lv), bool)
    for d in zero: good &= zero[d] > 0
    for d in (27, 45):
        for b in (1000, 2500, 5000): good &= E[d, b] > 0
    me = tab[(tab.subject == s) & (tab.session == e)].set_index("dkt_label"); rep = {}
    im = nib.load(r + "desc-preproc_dwi.nii.gz"); first = np.asanyarray(im.dataobj[..., 0], dtype=np.float64); scr = first[w] > 0.03 * np.percentile(first[first > 0], 99)
    for nm, extra in (("same_voxels", scr), ("plan_voxels_no_screen", np.ones(len(lv), bool))):
        worst = dn = 0; frac = 0.0
        for l in me.index:
            q = good & extra & (lv == l); dn = max(dn, abs(int(q.sum()) - int(me.loc[l, "n_voxels"]))); frac = max(frac, abs(q.sum() / me.loc[l, "n_voxels"] - 1))
            for b in (1000, 2500, 5000, 7500, 10000):
                x, y = E[45, b][q], E[27, b][q]; k = (x > 0) & (y > 0); worst = max(worst, abs(np.median(np.log(x[k] / y[k])) - me.loc[l, f"T_b{b}"]))
        rep[nm] = {"max_voxel_count_difference": int(dn), "max_fraction": round(float(frac), 5), "max_abs_difference_T": float(worst)}
    rep["pass"] = bool(rep["same_voxels"]["max_voxel_count_difference"] == 0 and rep["same_voxels"]["max_abs_difference_T"] < 2e-5)
    print(json.dumps({"visit": v, "parcel_values_checked": 5 * len(me), **rep}))
else:
    R = json.load(open(f"{st}/outputs/results.json")); rng = np.random.RandomState(7); out = {}; t = tab[tab.subject < 8]
    low = t.groupby("parcel").n_voxels.min(); keep = sorted(low[low >= 30].index); assert keep == sorted(R["parcels"]); t = t[t.parcel.isin(keep)]
    cx = t.groupby(["hemisphere", "parcel"])[["centroid_x", "centroid_y", "centroid_z"]].mean(); n = len(keep); W = np.zeros((n, n))
    for i, a in enumerate(keep):
        for j, b in enumerate(keep):
            if i != j: W[i, j] = 1 / np.mean([math.dist(cx.loc[(h, a)], cx.loc[(h, b)]) for h in "LR"])
    C = np.eye(n) - np.ones((n, n)) / n; Q = np.linalg.qr(np.c_[np.ones(n), rng.normal(size=(n, n - 1))])[0][:, 1:]; w, U = np.linalg.eigh(Q.T @ W @ Q); V = Q @ U
    def z7(M): return np.mean([math.atanh(np.corrcoef(M[i], np.delete(M, i, 0).mean(0))[0, 1]) for i in range(7)])
    for b in (2500, 5000):
        c = t.groupby(["subject", "session", "parcel"])[f"T_b{b}"].mean().unstack()[keep]; m = c.groupby("subject").mean(); M = m.values; obs = z7(M)
        nul = np.array([z7(np.stack([V @ ((V.T @ (x - x.mean())) * rng.choice([-1, 1], n - 1)) for x in M])) for _ in range(2000)]); p = (1 + (nul >= obs).sum()) / 2001
        g = c.groupby("session").mean().values; S, Vv, Mo = (c[k].unstack() for k in ("postcentral", "pericalcarine", "precentral"))
        q = ((S[1] - Vv[1]) * (S[2] - Vv[2]) - (S[1] - Mo[1]) * (S[2] - Mo[2])).values
        sf = lambda x: np.mean([abs(np.mean(np.array(k) * x)) >= abs(np.mean(x)) - 1e-15 for k in itertools.product((1, -1), repeat=7)])
        P, G = R["P1"][str(b)], R["P2"][str(b)]; con = {"S1-V1": m.postcentral - m.pericalcarine, "S1-M1": m.postcentral - m.precentral, "V1-M1": m.pericalcarine - m.precentral}
        chk = {"P1_mean_r": (math.tanh(obs), P["mean_r"], 1e-4), "P1_p": (p, P["p"], .01), "session_map_r": (np.corrcoef(g)[0, 1], P["group_ses_r"], 1e-4), "Q": (q.mean(), G["Q"]["mean"], 1e-7), "Q_p": (sf(q), G["Q"]["p_signflip"], 1e-9)}
        for k, x in con.items(): chk[k] = (x.mean(), G[k]["mean"], 1e-5); chk[k + "_p"] = (sf(x.values), G[k]["p_signflip"], 1e-9)
        out[b] = {k: {"verifier": float(a), "pipeline": float(d), "pass": bool(abs(a - d) <= tol)} for k, (a, d, tol) in chk.items()}
    json.dump(out, open(f"{st}/outputs/verification_stats.json", "w"), indent=1); print(json.dumps(out)); print("ALL PASS" if all(x["pass"] for o in out.values() for x in o.values()) else "FAILURES")
