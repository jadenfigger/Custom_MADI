"""STAGE B. Frozen analysis. Refuses to form any between-session MD change unless APPROVED.txt holds the PI's words `approved, run`.
usage: b1_stageB.py extract k n | analyse | selftest"""
import sys, gzip, json
from scipy import stats
from scipy.spatial.transform import Rotation as Ro
from p1common import *
from coil import bscale
TH = dict(ctx=("fg", .6), wm=("fw", .9), vent=("fv", .9)); MINV = dict(ctx=25, wm=40, vent=15); C2 = -2.88e-5; BEXP, BHALF = .72, .36
SH = {"19": [(0, 0), (19, 50), (19, 350), (19, 800)], "49": [(0, 0), (49, 200), (49, 950)]}
def approved(): f = ROOT/"APPROVED.txt"; return f.exists() and "approved, run" in f.read_text(encoding="utf-8").lower()
def transform(s, part, how):
    if how == "registration":
        T = np.array(json.load(open(RES/f"shift_{s}.json"))["T1_ses1_to_ses2"]); M = [np.load(C1W/f"anat_{s}_{e}.npz")[part + "_M"] for e in SES]; return np.linalg.inv(M[1]) @ T @ M[0]
    P = []                                                                 # label centroids only
    for e in SES: L, a = lab(seg_dwi(s, e, part)); ix = np.argwhere((L > 1000) & (L < 2036)); v = L[tuple(ix.T)]; w = ix @ a[:3, :3].T + a[:3, 3]; P.append({l: w[v == l].mean(0) for l in np.unique(v) if (v == l).sum() > 60})
    k = sorted(set(P[0]) & set(P[1])); A, B = (np.array([p[l] for l in k]) for p in P); r, _ = Ro.align_vectors(B - B.mean(0), A - A.mean(0)); T = np.eye(4); T[:3, :3] = r.as_matrix(); T[:3, 3] = B.mean(0) - r.apply(A.mean(0)); return T
def blocks(s, ses, part, how="registration", cube=16., th=TH):
    T = np.eye(4) if ses[0] == ses[1] else transform(s, part, how); G = []
    for q, e in enumerate(ses):
        a = np.load(C1W/f"anat_{s}_{e}.npz"); sh, af = a[part + "_shape"], a[part + "_aff"]; ijk = np.stack(np.meshgrid(*[np.arange(n) for n in sh], indexing="ij"), -1).reshape(-1, 3); r = ijk @ af[:3, :3].T + af[:3, 3]; r1 = r if q == 0 else (r - T[:3, 3]) @ T[:3, :3]
        ed = (ijk[:, 0] >= 2) & (ijk[:, 0] < sh[0]-2) & (ijk[:, 2] >= 2) & (ijk[:, 2] < sh[2]-2); c = np.floor(r1/cube).astype(np.int64) + 50; code = c[:, 0]*10000 + c[:, 1]*100 + c[:, 2]
        G.append(dict(r=r, code=code, m={t: (a[f"{part}_{f}"] >= x) & ed for t, (f, x) in th.items()}, f=[a[part + "_fg"], a[part + "_fw"], a[part + "_fc"] + a[part + "_fv"]], sh=sh))
    keys = []; ids = [np.full(len(g["r"]), -1) for g in G]
    for t in th:
        u = [np.unique(g["code"][g["m"][t]], return_counts=True) for g in G]; k = np.intersect1d(*[x[c >= MINV[t]] for x, c in u])
        for q, g in enumerate(G): v = np.flatnonzero(g["m"][t] & np.isin(g["code"], k)); ids[q][v] = len(keys) + np.searchsorted(k, g["code"][v])
        keys += [t]*len(k)
    n = len(keys); mean = lambda x, i: np.bincount(i[i >= 0], x[i >= 0], n)/np.bincount(i[i >= 0], minlength=n); o = dict(tissue=np.array(keys))
    for q, g in enumerate(G):
        lb = np.zeros(len(g["r"])); w = ids[q] >= 0; lb[w] = np.log(bscale(g["r"][w])); o[f"lb{q}"] = mean(lb, ids[q]); o[f"z2{q}"] = mean(g["r"][:, 2]**2, ids[q]); o[f"r{q}"] = np.stack([mean(g["r"][:, j], ids[q]) for j in range(3)], 1); o[f"f{q}"] = np.stack([mean(x, ids[q]) for x in g["f"]])
    return o, ids, G, mean
VARS = {"main": {}, "procrustes": dict(how="procrustes"), "strict": dict(th=dict(ctx=("fg", .8), wm=("fw", .99), vent=("fv", .9))), "cube24": dict(cube=24.)}
def extract(s, part, ses=SES):
    V = {k: blocks(s, ses, part, **a) for k, a in VARS.items() if part == "real" or k == "main"}; out = {f"{k}|{x}": y for k, v in V.items() for x, y in v[0].items()}
    for q, e in enumerate(ses):
        p = dwi(s, e, part); b = np.loadtxt(str(p).replace(".nii.gz", ".bval")).ravel(); d = np.loadtxt(str(p).replace(".nii.gz", ".delta")).ravel(); use = sorted({x for v in SH.values() for x in v}); idx = {u: np.flatnonzero((b == u[1]) & ((d == u[0]) | (u[1] == 0))) for u in use}; last = max(i.max() for i in idx.values()); own = {i: u for u, v in idx.items() for i in v}
        acc = {(k, u): 0. for k in V for u in use}; nv = int(np.prod(V["main"][2][q]["sh"]))
        with gzip.open(p, "rb") as g:
            h = nib.Nifti1Header.from_fileobj(g, check=False); g.read(int(h["vox_offset"]) - g.tell()); assert h.get_data_dtype() == np.float32
            for i in range(last + 1):
                buf = g.read(nv*4)
                if i in own:
                    x = np.frombuffer(buf, "<f4").reshape(V["main"][2][q]["sh"], order="F").reshape(-1).astype(float)
                    for k, v in V.items(): acc[k, own[i]] = acc[k, own[i]] + v[3](x, v[1][q])/len(idx[own[i]])
        for (k, u), y in acc.items(): out[f"{k}|S{q}_{u[0]}_{u[1]}"] = y
    return out
def lnmd(d, k, q, dl):
    b = np.array([u[1] for u in SH[dl]])/1000.; w = np.where(b == 0, 50, 32)*np.exp(-1.6*b); X = np.column_stack([np.ones(len(b)), -b]); y = np.log(np.stack([d[f"{k}|S{q}_{u[0]}_{u[1]}"] for u in SH[dl]])); return np.log((np.linalg.inv(X.T @ (w[:, None]*X)) @ X.T * w)[1] @ y)
def pvln(f):                                                               # partial-volume prediction from label fractions, textbook tissue values
    f = f/f.sum(0); S0 = np.array([1., .8, 1.8])[:, None]; D = np.array([.82, .75, 3.])[:, None]; b = np.array([0, .05, .35, .8]); w = np.array([50, 32, 32, 32])*np.exp(-1.6*b); L = np.stack([np.log((f*S0*np.exp(-x*D)).sum(0)) for x in b]); X = np.column_stack([np.ones(4), -b]); return np.log((np.linalg.inv(X.T @ (w[:, None]*X)) @ X.T * w)[1] @ L)
def person(y, x, t, cov=None):
    ok = np.isfinite(y); y, x, t = y[ok], x[ok], t[ok]; N = np.column_stack([t == q for q in np.unique(t)] + ([cov[ok]] if cov is not None else [])).astype(float); res = lambda a: a - N @ np.linalg.lstsq(N, a, rcond=None)[0]; xr = res(x); w = float(xr @ xr); return float(xr @ y/w), w
def pool(b, w):
    b, w = np.array(b, float), np.array(w, float); w = w/w.sum(); e = w @ b; v = ((w*(b - e))**2/(1 - w)).sum(); n = len(w); H = np.eye(n) - np.outer(np.ones(n), w); A = H.T @ np.diag(w**2/(1 - w)) @ H @ np.diag(1/w); df = np.trace(A)**2/np.trace(A @ A); h = stats.t.ppf(.975, df)*v**.5; return [float(e), float(e - h), float(e + h), float(df)]
def rule(full, loo, ctx, wm):
    if full[2] < BHALF: return "2. Position effect excluded"
    if full[1] > 0 and min(l[0] for l in loo) >= BHALF and min(ctx, wm) >= BHALF: return "1. Position effect supported"
    return "3. Inconclusive"
def analyse(E, M=None, dy=None):
    """E: {subject: extract dict}. dy: optional {subject: synthetic change} for the self test."""
    ss = list(E); get = lambda k, dl="19", src=E: [lnmd(src[s], k, 1, dl) - lnmd(src[s], k, 0, dl) if dy is None else dy[s] for s in ss]; O = {}
    def run(k, Y, sel=("ctx", "wm"), src=E, pred="coil", cov=False, keep=None):
        r = []
        for s, y in zip(ss, Y): d = src[s]; t = d[f"{k}|tissue"]; m = np.isin(t, sel); m &= True if keep is None else keep(d, k); x = d[f"{k}|lb1"] - d[f"{k}|lb0"] if pred == "coil" else C2*(d[f"{k}|z21"] - d[f"{k}|z20"]); c = pvln(d[f"{k}|f1"]) - pvln(d[f"{k}|f0"]); r.append(person(y[m], x[m], t[m], c[m] if cov else None) if m.sum() > 4 else (0., 1e-12))
        b, w = zip(*r); return dict(pooled=pool(b, w), person=list(b), weight=(np.array(w)/sum(w)).tolist(), raw_w=list(w))
    Y = get("main"); P = O["primary"] = run("main", Y); b, w = P["person"], P["raw_w"]; drop = lambda i: pool([x for j, x in enumerate(b) if j != i], [x for j, x in enumerate(w) if j != i]); O["leave_one_out"] = {s: drop(i) for i, s in enumerate(ss)}
    for t in TH: O["tissue_" + t] = run("main", Y, (t,))
    O["outcome"] = rule(P["pooled"], list(O["leave_one_out"].values()), O["tissue_ctx"]["pooled"][0], O["tissue_wm"]["pooled"][0])
    O["pred_dz2"] = run("main", Y, pred="z2"); O["pv_covariate"] = run("main", Y, cov=True); O["pv_stable_blocks"] = run("main", Y, keep=lambda d, k: np.abs(d[f"{k}|f1"] - d[f"{k}|f0"]).max(0) < .03)
    iso = []; sup = []
    for s, y in zip(ss, Y):
        d = E[s]; t = d["main|tissue"]; z0, z1 = d["main|r0"][:, 2], d["main|r1"][:, 2]; m = (np.abs(z0) < 20) & (np.abs(z1) < 20) & (t != "vent"); iso.append(float(100*np.nanmean(y[m]))); top = json.load(open(RES/f"shift_{s}.json")); c = (t == "ctx") & (z0 > top["top"]["DWIreal"][0] - 30); sup.append([top["top"]["DWIreal"][1] - top["top"]["DWIreal"][0], top["reg_dxyz_at_top"][2], float(100*np.nanmean(y[c])), float(100*(d["main|lb1"] - d["main|lb0"])[c].mean())])
    iso, sup = np.array(iso), np.array(sup); h = stats.t.ppf(.975, len(iso) - 1)*iso.std(ddof=1)/len(iso)**.5; O["check1_isocentre_mean_change_pct"] = dict(person=iso.tolist(), mean=float(iso.mean()), ci=[float(iso.mean() - h), float(iso.mean() + h)])
    O["superior_cortex"] = dict(columns=["dz_label", "dz_registration", "MD change %", "coil ln b %"], rows=sup.tolist(), slope_per_10mm_label=float(10*np.polyfit(sup[:, 0], sup[:, 2], 1)[0]), slope_per_10mm_registration=float(10*np.polyfit(sup[:, 1], sup[:, 2], 1)[0]), slope_without_003=float(10*np.polyfit(np.delete(sup[:, 0], 2), np.delete(sup[:, 2], 2), 1)[0]), slope_at_L1_expectation=float(10*np.polyfit(sup[:, 0], BEXP*sup[:, 3], 1)[0]))
    O["check4_direction"] = dict(up_001_002=pool([b[i] for i in (0, 1)], [w[i] for i in (0, 1)])[0], down_003_006_007=pool([b[i] for i in (2, 5, 6)], [w[i] for i in (2, 5, 6)])[0])
    df = lambda A, B: pool(np.array(A["person"]) - np.array(B["person"]), P["raw_w"]); O["check2_ctx_minus_wm"] = df(O["tissue_ctx"], O["tissue_wm"]); O["check2_vent_minus_primary"] = pool(np.array(O["tissue_vent"]["person"]) - np.array(b), O["tissue_vent"]["raw_w"])
    if dy is None:
        O["delta49"] = run("main", get("main", "49")); O["check3_49_minus_19"] = df(O["delta49"], P); [O.__setitem__(k, run(k, get(k))) for k in ("procrustes", "strict", "cube24")]
        if M: O["magnitude"] = run("main", get("main", "19", M), src=M)
    return O
if __name__ == "__main__":
    a = sys.argv[1]
    if a == "selftest":                                                    # blinded: one session against itself (all changes must be exactly 0) and synthetic changes
        o = extract("sub-001", "real", ("ses-01", "ses-01")); z = [float(np.nanmax(np.abs(lnmd(o, k, 1, dl) - lnmd(o, k, 0, dl)))) for k in VARS for dl in SH]; print("self-pair max |change|", max(z)); print("finite blocks", {k: int(np.isfinite(lnmd(o, k, 0, "19")).sum()) for k in VARS})
        G = {s: {f"main|{x}": y for x, y in blocks(s, SES, "real")[0].items()} for s in SUBS}; N = {s: np.load(WORK/f"noise_{s}.npz") for s in SUBS}; print("block count matches noise file", [len(G[s]["main|tissue"]) == len(N[s]["tissue"]) and np.allclose(np.sort(G[s]["main|lb1"]), np.sort(N[s]["lb1"])) for s in SUBS]); rng = np.random.default_rng(5); sd = {}; g = .27/100
        for lab, k, gr in (("within-scan", 1., 0.), ("stress", 1.6, g)):
            for beta in (0., .36, .61, .72, .83, 1.):
                c = []
                for _ in range(300):
                    dy = {}
                    for s in SUBS:
                        d = G[s]; t = d["main|tissue"]; se = np.where(t == "ctx", .0075, np.where(t == "wm", .0105, .012)); dy[s] = beta*(d["main|lb1"] - d["main|lb0"]) + k*rng.normal(size=len(t))*se + gr*rng.normal()*d["main|r0"][:, 2]/10 + rng.normal()*.005 + (pvln(d["main|f1"]) - pvln(d["main|f0"])) * (gr > 0)
                    c.append(analyse(G, dy=dy)["outcome"][0])
                c = np.array(c); sd[f"{lab}|{beta}"] = [float((c == q).mean()) for q in "123"]; print(f"{lab:12s} beta {beta:.2f}: supported {sd[f'{lab}|{beta}'][0]:.2f} excluded {sd[f'{lab}|{beta}'][1]:.2f} inconclusive {sd[f'{lab}|{beta}'][2]:.2f}", flush=True)
        json.dump(sd, open(RES/"rule_operating_characteristics.json", "w"), indent=1); sys.exit()
    assert approved(), "Stage B locked: needs the PI's `approved, run`"
    if a == "extract":
        for s in SUBS[int(sys.argv[2])::int(sys.argv[3])]: [np.savez_compressed(WORK/f"stageB_{s}_{p}.npz", **extract(s, p)) for p in ("real", "mag")]; print(s, flush=True)
    if a == "analyse":
        L = lambda p: {s: dict(np.load(WORK/f"stageB_{s}_{p}.npz")) for s in SUBS}; O = analyse(L("real"), L("mag")); json.dump(O, open(RES/"stageB_primary.json", "w"), indent=1); print(json.dumps(O, indent=1))
