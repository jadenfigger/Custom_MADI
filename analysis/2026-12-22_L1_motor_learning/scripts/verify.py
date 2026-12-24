"""Independent re-derivation of headline numbers (no shared code with predict.py/secondary.py; statsmodels + explicit loops, whole-image masks)."""
import json, glob, os, re, sys, numpy as np, pandas as pd, nibabel as nib, scipy.io as sio, statsmodels.api as sm, hashlib
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.abspath(H + "/../../data/external/griffa_zenodo_20527091"); D = R + "/diffusion/diff/"
ok = []; OVERLAP = '--overlap' in sys.argv  # authors' rule: a sequence sharing its first 4 with the previous attempt is not counted
def chk(n, a, b, tol): g = bool(abs(a - b) <= tol); ok.append(g); print("PASS" if g else "FAIL", n, a, b)
# freeze integrity
F = json.load(open(H + "/FREEZE.json"))["sha256"]; g = hashlib.sha256(open(H + "/ANALYSIS_PLAN.md", "rb").read()).hexdigest() == F["ANALYSIS_PLAN.md"]; ok.append(g); print("PASS" if g else "FAIL", "plan hash")
g = hashlib.sha256(open(H + "/scripts/predict.py", "rb").read()).hexdigest() == F["scripts/predict.py"]; ok.append(g); print("PASS" if g else "FAIL", "primary test code hash")
# behaviour via regex on the concatenated key string, times looked up by index
def iti(sub, ses, blocks):
    L = sio.loadmat(f"{R}/behavior/behavior/behavior_raw_data/{sub}/beh/{ses}/{sub}_{ses}.mat")["logoriginal"][0]; cur = None; K, T = {}, {}
    for q in L:
        q = q[0]; lab = str(q[2][0]) if len(q) == 3 else ""
        if "Block" in lab: cur = int(lab.split("Block")[1]); K[cur] = ""; T[cur] = []
        elif str(q[1][0]) == "Rest": cur = None
        elif cur and lab.isdigit(): K[cur] += lab; T[cur].append(float(q[0][0]))
    v = [np.diff(T[b][m.start():m.start() + 5]).mean() for b in blocks for m in re.finditer("(?=41324)", K[b]) if OVERLAP or m.start() < 2 or K[b][m.start() - 2] != "3"]
    return v
S = [f"sub-{s}" for s in "003 004 006 007 009 010 011 012 013 014 017 018 019 021 022 024 025 026 027 028 029 030 031 032 033 034 035".split()]
E_, Q = {s: iti(s, "ses-01", (13, 14, 15)) for s in S}, {s: iti(s, "ses-02", (1, 2, 3)) for s in S}
e = np.array([np.mean(E_[s]) for s in S]); r = np.array([np.mean(Q[s]) for s in S]); acc = np.array([len(E_[s]) / 36 for s in S])
P = pd.read_csv(R + "/behavior/behavior/cum_micro_gains_and_offline_gains.csv").set_index("subject").loc[S].offline_gains
chk("offline gain vs authors, max abs diff", np.abs(100 * (e - r) / e - P).max(), 0, 1e-6)
# imaging contrast straight from images
at = np.asarray(nib.load(R + "/atlases/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.nii.gz").dataobj).astype(int); gm = np.asarray(nib.load(glob.glob(D + "brain_mask/*")[0]).dataobj) > 0
nm = [l.split(",")[:2] for l in open(R + "/atlases/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.Centroid_RAS.csv").read().splitlines()[1:]]
def ids(h, rx): return [int(a) for a, b in nm if re.search(f"17Networks_{h}H_({rx})", b)]
mot = ["SomMotA_", "DorsAttnB_FEF", "SalVentAttnA_FrMed", "DorsAttnA_SPL|DorsAttnB_PostC"]; con = ["VisCent|VisPeri", "TempPar", "DefaultB_PFCd"]
IDX = [[np.flatnonzero(gm & np.isin(at, ids(h, x))) for x in g for h in "LR"] for g in (mot, con)]
def con_(s, k):
    x = np.asarray(nib.load(f"{D}normalized_dti_sandi_maps_mni_space/FNEURITE/{s}_ses-0{k}_FNEURITE_warped2MNI152_T1_1mm_smooth4mmFWHM.nii.gz").dataobj).ravel()
    a = [np.mean([np.median(x[i]) for i in g]) for g in IDX]; return a[0] - a[1]
c = np.array([con_(s, 2) - con_(s, 1) for s in S]); y = np.log(r); X0 = np.column_stack([np.ones(27), np.log(e), acc]); X1 = np.column_stack([X0, c])
p0 = p1 = 0
for i in range(27):
    t = np.arange(27) != i; p0 += (y[i] - X0[i] @ sm.OLS(y[t], X0[t]).fit().params) ** 2; p1 += (y[i] - X1[i] @ sm.OLS(y[t], X1[t]).fit().params) ** 2
J = json.load(open(H + "/results/primary.json")); f = sm.OLS(y, X1).fit()
chk("LOO dR2", 1 - p1 / p0, J["dR2_loo"], 1e-6); chk("beta per SD", f.params[-1] * c.std(ddof=1), J["beta_per_sd"], 1e-6); chk("p (t)", f.pvalues[-1], J["p_t"], 1e-6); chk("contrast mean", c.mean(), J["contrast_mean_sd"][0], 1e-7)
ck = f.get_influence().cooks_distance[0]; print("largest Cook's distances", [(S[i], ck[i].round(2)) for i in np.argsort(-ck)[:3]])
for i in list(np.argsort(-ck)[:3]) + [None]:
    if i is None: t = np.ones(27, bool); t[np.argsort(-ck)[:2]] = False; lab = "drop top 2"
    else: t = np.arange(27) != i; lab = "drop " + S[i]
    pr = [sum(((y[t][j] - A[t][j] @ np.linalg.lstsq(np.delete(A[t], j, 0), np.delete(y[t], j), rcond=None)[0]) ** 2) for j in range(t.sum())) for A in (X0, X1)]; g_ = sm.OLS(y[t], X1[t]).fit()
    print("  influence:", lab, "dR2", round(1 - pr[1] / pr[0], 3), "p_t", round(g_.pvalues[-1], 3), "beta/SD", round(g_.params[-1] * c.std(ddof=1), 4))
print("max Cook's distance", f.get_influence().cooks_distance[0].max().round(2)); print("ALL PASS" if all(ok) else "FAILURES", len(ok)); sys.exit(not all(ok))
