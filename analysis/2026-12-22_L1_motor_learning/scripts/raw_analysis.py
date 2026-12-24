"""Signal-level analysis from work/raw/*.npz. Results: results/signal_change.csv, results/signal.json
A. change in 100*ln S(b)/S0 by shell and network.  B. one-parameter explanations of that 7-shell change.
C. within-scan b0 drift by session, its spatial pattern, and drift-corrected signal/apparent-diffusivity change.  D. position gradient per shell."""
import sys, os, json, glob, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import HERE
b = np.array([200, 500, 1200, 2400, 4000, 6000, 8000]); SH = [f"lnS{k}" for k in b]
bv = np.round(np.loadtxt(glob.glob(HERE + "/../../data/external/griffa_zenodo_20527091/raw/**/*.bval", recursive=True)[0]).ravel(), -1)
t = np.arange(len(bv)) / (len(bv) - 1.); ts = np.array([t[bv == k].mean() for k in b]); t0 = t[bv == 0].mean()  # mean scan position of each shell and of b0
fs = sorted(glob.glob(HERE + "/work/raw/*.npz")); Z = [np.load(f) for f in fs]
STRICT = "--strict" in sys.argv; SFX = "_strict" if STRICT else ""
if STRICT: keep = [z["r_mni"] >= .70 and z["r_rigid"].min() >= .85 for z in Z]; fs = [f for f, k in zip(fs, keep) if k]; Z = [z for z, k in zip(Z, keep) if k]
names = list(Z[0]["names"]); meas = list(Z[0]["meas"]); I = [meas.index(m) for m in SH]; J = meas.index("drift")
RO = np.stack([z["roi"] for z in Z]); PA = np.stack([z["parcel"] for z in Z]); qc = np.stack([z["qc"] for z in Z]); rot = np.stack([z["rot"] for z in Z]); n = len(Z)
out = dict(n=n, r_mni_mean_min=[float(np.mean([z["r_mni"] for z in Z])), float(min(z["r_mni"] for z in Z))], r_rigid_min=float(min(z["r_rigid"].min() for z in Z)), t_shell=ts.round(3).tolist(), t_b0=float(t0))
G = {g: [i for i, m in enumerate(names) if str(m).startswith(g + ":")] for g in ("motor", "control", "global")}
def ci(x): x = np.asarray(x); h = stats.t.ppf(.975, len(x) - 1) * x.std(0, ddof=1) / len(x) ** .5; return x.mean(0), h, stats.ttest_1samp(x, 0).pvalue
def L3(x): a, h, p = ci(x); return [float(a), float(a - h), float(a + h), float(p)]
# signal at scan position t is multiplied by 1+d(t-c); S/S0 is therefore biased by d*(t_shell - t_b0)
corr = lambda lnS, d: lnS - np.log1p(d[..., None] / 100 * (ts - t0))
L = 100 * RO[..., I]; Lc = 100 * corr(RO[..., I], RO[..., J]); rows = []
for tag, X in (("as released", L), ("b0-drift corrected", Lc)):
    for g, ix in G.items():
        q = X[:, :, ix].mean(2); base = q[:, 0].mean(0) / 100; S = np.exp(base)
        slope = 100 * np.gradient(np.r_[0, base], np.r_[0, b])[1:] * b
        T = {"b-scale / uniform diffusivity scale": slope, "constant offset (S0 only)": np.ones(7) * 100, "scan-position drift": 100 * (ts - t0), "fast-fluid fraction (D=3)": 100 * (np.exp(-b * 3e-3) - S) / S}
        for k, nm in ((1, "30min"), (2, "24h")):
            d = q[:, k] - q[:, 0]; m, h, p = ci(d); [rows.append((tag, g, nm, int(b[i]), m[i], h[i], p[i])) for i in range(7)]
            V = np.cov(d.T) / n; w = np.linalg.inv(V + .05 * np.diag(np.diag(V))); f = {"no change": dict(chi2=float(m @ w @ m))}
            for a, u in T.items(): be = (u @ w @ m) / (u @ w @ u); r = m - be * u; f[a] = dict(amplitude=float(be), chi2=float(r @ w @ r), R2_uncentred=float(1 - (r ** 2).sum() / (m ** 2).sum()))
            out[f"explain | {tag} | {g} | {nm}"] = f
D = pd.DataFrame(rows, columns="data network session b dlnS_pct ci_pct p".split()); D.to_csv(HERE + f"/results/signal_change{SFX}.csv", index=False)
dg = qc[:, :, 1]; out["b0 drift % per scan, mean by session"] = dg.mean(0).tolist(); out["b0 drift between-person sd"] = dg.std(0, ddof=1).tolist(); out["b0 residual instability %"] = qc[:, :, 2].mean(0).tolist()
for k, nm in ((1, "30min"), (2, "24h")):
    out[f"drift change {nm}"] = L3(dg[:, k] - dg[:, 0]); out[f"instability change {nm}"] = L3(qc[:, k, 2] - qc[:, 0, 2])
    out[f"head rotation {nm} vs baseline, mean abs deg (xyz)"] = np.abs(rot[:, k, :3]).mean(0).tolist(); out[f"pitch {nm} signed"] = L3(rot[:, k, 0])
    for g in ("motor", "control"): out[f"regional drift change {nm} {g}"] = L3((RO[:, k, G[g], :][..., J] - RO[:, 0, G[g], :][..., J]).mean(1))
    for tag, X in (("as released", L), ("corrected", Lc)):
        md = -X[..., 2] / 1.2 / 100; dd = lambda ix: md[:, k][:, ix].mean(1) - md[:, 0][:, ix].mean(1)
        out[f"apparent D(b1200) change {nm} {tag}: motor, control, difference"] = [L3(dd(G["motor"])), L3(dd(G["control"])), L3(dd(G["motor"]) - dd(G["control"]))]
R = pd.read_csv(HERE + "/work/roi_long.csv"); subs = [os.path.basename(f)[:-4] for f in fs]
for mp in ("MD", "FNEURITE", "FSOMA"):
    P = R[R["map"] == mp].pivot(index="subject", columns=["mri_ses", "roi"], values="median").loc[subs]; d = (P[2]["global:GM:B"] - P[1]["global:GM:B"]).values
    out[f"{mp} global 30min change: Spearman vs drift change / dlnS1200 / dlnS8000"] = [[float(v) for v in stats.spearmanr(d, x)] for x in (dg[:, 1] - dg[:, 0], L[:, 1, G["global"][0], 2] - L[:, 0, G["global"][0], 2], L[:, 1, G["global"][0], 6] - L[:, 0, G["global"][0], 6])]
xyz = pd.read_csv(HERE + "/../../data/external/griffa_zenodo_20527091/atlases/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.Centroid_RAS.csv")[["R", "A", "S"]].values / 10
pg = {}
for lab, X in [(f"100 lnS{q}", 100 * PA[..., i]) for q, i in zip(b, I)] + [("b0 drift %", PA[..., J])]:
    d = X[:, 1] - X[:, 0]; ok = np.isfinite(d).all(0); A = np.column_stack([np.ones(ok.sum()), np.abs(xyz[ok, 0]), xyz[ok, 1:]]); g = d[:, ok].mean(0); co = np.linalg.lstsq(A, d[:, ok].T, rcond=None)[0].T
    pg[lab] = dict(R2_position=float(1 - ((g - A @ np.linalg.lstsq(A, g, rcond=None)[0]) ** 2).sum() / ((g - g.mean()) ** 2).sum()), IS_per_cm=L3(co[:, 3]), AP_per_cm=L3(co[:, 2]))
out["position gradient of 30min change"] = pg
if __name__ == "__main__":
    if not STRICT: pd.DataFrame([(s_, k + 1, qc[i, k, 1], qc[i, k, 2]) for i, s_ in enumerate(subs) for k in range(3)], columns="subject mri_ses b0_drift_pct b0_instability_pct".split()).to_csv(HERE + "/work/raw_qc.csv", index=False)
    json.dump(out, open(HERE + f"/results/signal{SFX}.json", "w"), indent=1); print(D.round(3).to_string()); print(json.dumps(out, indent=1))
