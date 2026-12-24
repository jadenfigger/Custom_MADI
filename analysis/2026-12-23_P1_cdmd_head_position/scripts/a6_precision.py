"""Gate 2. Can seven people separate the expected effect from zero? Synthetic MD changes only: beta*P + noise. No measured MD change is formed.
Noise tiers: W within-scan residual bootstrap (required); W+PV adds partial-volume change predicted from label fractions with textbook tissue values;
S (stress) adds a spurious session gradient along z with the spread seen in L1 after its position effect is removed, and 1.6x block noise (C1 scan-rescan/bootstrap ratio)."""
import json
from scipy import stats
from p1common import *
import a4_l1grad
rng = np.random.default_rng(11); NS = 2000; ND = dict(ctx=.85, wm=.75, vent=2.9); B19 = [(0, 0), (19, 50), (19, 350), (19, 800)]; B49 = [(0, 0), (49, 200), (49, 950)]
def wts(sh, D):
    b = np.array([x[1] for x in sh])/1000.; n = np.where(b == 0, 50, 32); w = n*np.exp(-2*b*.8); X = np.column_stack([np.ones(len(b)), -b]); return (np.linalg.inv(X.T @ (w[:, None]*X)) @ X.T * w)[1]/D      # d lnD / d lnS per shell
def noise(d, q, sh, ns):
    t = d["tissue"]; o = np.zeros((ns, len(t)))
    for j, (D_, B_) in enumerate(sh):
        e = d[f"res{q}_{D_}_{B_}"]; m = np.stack([e[rng.integers(0, len(e), len(e))].mean(0) for _ in range(ns)]); o += m*np.array([wts(sh, ND[x])[j] for x in t])
    return o
def pv(d, q):                                                                      # powder low-b lnD of a GM/WM/CSF mixture at the block's label fractions
    f = np.stack([d[f"fg{q}"], d[f"fw{q}"], d[f"fc{q}"]]); f = f/f.sum(0); S0 = np.array([1., .8, 1.8])[:, None]; D = np.array([.82, .75, 3.0])[:, None]; b = np.array([0, .05, .35, .8]); w = np.array([50, 32, 32, 32])*np.exp(-1.6*b); L = np.stack([np.log((f*S0*np.exp(-x*D)).sum(0)) for x in b]); X = np.column_stack([np.ones(4), -b]); return np.log((np.linalg.inv(X.T @ (w[:, None]*X)) @ X.T * w)[1] @ L)
def ctr(a, t):
    a = np.array(a, float)
    for x in np.unique(t): a[..., t == x] -= a[..., t == x].mean(-1, keepdims=True)
    return a
D = [np.load(WORK/f"noise_{s}.npz") for s in SUBS]; PER = {}; sdg = a4_l1grad.main(); O = {"L1_spurious_z_gradient_sd_pct_per_cm": sdg}
for tis, sel in (("ctx+wm", ("ctx", "wm")), ("ctx", ("ctx",)), ("wm", ("wm",)), ("vent", ("vent",))):
    for shn, sh in (("19ms", B19), ("49ms", B49)):
        if shn == "49ms" and tis != "ctx+wm": continue
        W, E, PVB, G, info = [], [], [], [], []
        for s, d in zip(SUBS, D):
            k = np.isin(d["tissue"], sel); t = d["tissue"][k]; P = ctr((d["lb1"] - d["lb0"])[k], t); w = (P**2).sum(); n = noise(d, 1, sh, NS)[:, k] - noise(d, 0, sh, NS)[:, k]; W.append(w); E.append(ctr(n, t) @ P/w); PVB.append(ctr((pv(d, 1) - pv(d, 0))[k], t) @ P/w)
            z = d["r0"][k, 2]/10; G.append(ctr(z, t) @ P/w*sdg/100); dz2 = ctr((d["z21"] - d["z20"])[k], t); info.append([float(np.corrcoef(P, dz2)[0, 1]), float(np.ptp(np.percentile((d["lb1"] - d["lb0"])[k], [2.5, 97.5]))*100)])
        W, E, PVB, G = np.array(W), np.array(E), np.array(PVB), np.array(G); PER[f"{tis} {shn}"] = dict(weight=(W/W.sum()).tolist(), se_within=E.std(1).tolist(), pv_bias=PVB.tolist(), spurious_sd=np.abs(G).tolist(), corr_P_dz2=[i[0] for i in info], P_range_pct=[i[1] for i in info])
        print(f"\n{tis} {shn}"); print("  subj weight se(within) pv_bias spurious_sd r(P,dz2) range%"); [print(" ", s, *np.round(v, 3)) for s, *v in zip(SUBS, W/W.sum(), E.std(1), PVB, np.abs(G), [i[0] for i in info], [i[1] for i in info])]
        for lab, dr in (("all seven", range(7)), ("without sub-003", [i for i in range(7) if i != 2])):
            dr = list(dr); w = W[dr]/W[dr].sum(); se = lambda e: float((w[:, None]*e[dr]).sum(0).std()); g = G[:, None]*rng.standard_normal((7, NS)); a, b = se(E), se(1.6*E + g); PER[f"{tis} {shn}"][lab] = dict(pooled_se_within=a, pooled_se_stress=b, pooled_pv_bias=float(w @ PVB[dr])); print(f"  {lab}: pooled SE within {a:.3f}  stress {b:.3f}  PV bias {w @ PVB[dr]:+.3f}")
        if tis == "ctx+wm" and shn == "19ms": KEEP = (W, E, PVB, G)
O["persons"] = PER; W, E, PVB, G = KEEP
def infer(bi, w):
    """pooled slope with person-cluster (CR2-type) standard error and Satterthwaite df; bi (n, sims)"""
    w = w/w.sum(); est = w @ bi; r = bi - est; v = ((w[:, None]*r)**2/(1 - w)[:, None]).sum(0); H = np.eye(len(w)) - np.outer(np.ones(len(w)), w); M = H.T @ np.diag(w**2/(1 - w)) @ H; Om = np.diag(1/w); A = M @ Om; df = np.trace(A)**2/np.trace(A @ A); h = stats.t.ppf(.975, df)*np.sqrt(v); return est, est - h, est + h, df
OC = {}
print("\nOperating characteristics (cortex+white matter, 19 ms). Threshold = half of expected 0.72")
for tier in ("within only", "stress"):
    for lab, dr in (("all", list(range(7))), ("no sub-003", [0, 1, 3, 4, 5, 6])):
        for beta in (0., .36, .61, .72, .83, 1.):
            e = E if tier == "within only" else 1.6*E + PVB[:, None] + G[:, None]*rng.standard_normal((7, NS)); est, lo, hi, df = infer(beta + e[dr], W[dr]); up, ex = lo > 0, hi < .36; cov = ((lo < beta) & (hi > beta)).mean()
            OC[f"{tier}|{lab}|{beta}"] = [float(up.mean()), float(ex.mean()), float(cov), float((hi - lo).mean()/2), float(df)]; print(f"  {tier:12s} {lab:10s} beta {beta:.2f}: P(lower>0) {up.mean():.3f}  P(upper<0.36) {ex.mean():.3f}  coverage {cov:.3f}  half-width {(hi-lo).mean()/2:.3f} df {df:.1f}")
O["operating_characteristics [P(lo>0), P(hi<0.36), coverage, half-width, df]"] = OC; json.dump(O, open(RES/"precision.json", "w"), indent=1)
