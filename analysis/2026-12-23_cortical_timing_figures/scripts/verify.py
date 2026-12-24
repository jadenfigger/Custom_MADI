"""Numerical checks. Every plotted summary is recomputed from the executed tables and compared with (i) saved study outputs
and (ii) the quantities stated in final_reconciliation.md (listed in reconciliation_statements.csv; read here only, never by plotting code)."""
from common import *
from scipy.stats import spearmanr
ST = HERE / "scripts/reconciliation_statements.csv"

def quantities():
    """name -> value, recomputed from tables."""
    q = {}; L = c2_signal(); B = bilateral(L); P = B.groupby(level=["subject", "parcel"]).mean(); R = c2_results()
    for b in (1000, 2500, 5000):
        e, l = losses(P, b); de, dl = 27-START[b], 18
        q[f"c2.slope.cortex.early.{b}"] = -e.groupby("subject").mean().mean()/de*1e3; q[f"c2.slope.cortex.late.{b}"] = -l.groupby("subject").mean().mean()/dl*1e3
        for r, p in PROXY.items():
            ee, ll = e.xs(p, level="parcel"), l.xs(p, level="parcel"); E_, L_ = ee.mean(), ll.mean()
            q |= {f"c2.slope.{r}.early.{b}": -E_/de*1e3, f"c2.slope.{r}.late.{b}": -L_/dl*1e3, f"c2.loss.{r}.early.{b}": E_, f"c2.loss.{r}.late.{b}": L_, f"c2.pct.{r}.early.{b}": 100*(1-np.exp(-E_)), f"c2.pct.{r}.late.{b}": 100*(1-np.exp(-L_)), f"c2.share.{r}.{b}": E_/(E_+L_)}
            for n, v, dd in (("early", -ee/de*1e3, de), ("late", -ll/dl*1e3, dl)): q[f"c2.ci_lo.{r}.{n}.{b}"], q[f"c2.ci_hi.{r}.{n}.{b}"] = v.mean()-tci(v), v.mean()+tci(v)
        ev, lv = losses(B, b); g = lambda z: np.corrcoef(z.unstack("parcel").groupby("session").mean())[0, 1]; q[f"c2.visit_r.early.dom.{b}"], q[f"c2.visit_r.late.dom.{b}"] = g(ev), g(lv)
    for nm, b, a, z in (("early", 2500, 12, 27), ("early", 5000, 15, 27), ("late", 2500, 27, 45), ("late", 5000, 27, 45)):
        v, s = set_contrast(c2_T(L, b, a, z)); q |= {f"c2.V.{nm}.{b}": v.mean(), f"c2.V.{nm}.{b}.npos": int((v > 0).sum()), f"c2.SM.{nm}.{b}": s.mean(), f"c2.SM.{nm}.{b}.npos": int((s > 0).sum())}
    W = c1_T()
    for ses, nm in (("ses-01", "base"), ("ses-02", "repeat")):
        for b in (2500, 5000):
            v, s = set_contrast(W[b].xs(ses, level="session")); q |= {f"c1.V.{nm}.{b}": v.mean(), f"c1.V.{nm}.{b}.npos": int((v > 0).sum()), f"c1.SM.{nm}.{b}": s.mean(), f"c1.SM.{nm}.{b}.npos": int((s > 0).sum())}
    g1 = W[5000].xs("ses-01", level="session").mean(); q["cross.n"] = 0
    for nm, a in (("early", 15), ("late", 27)):
        g2 = c2_T(L, 5000, a, 27 if a == 15 else 45).mean(); g2.index.names = g1.index.names; m = pd.concat([g1, g2], axis=1, join="inner"); k = ~m.index.get_level_values(1).isin(VISUAL)
        q |= {"cross.n": len(m), f"cross.rho.{nm}": spearmanr(m.iloc[:, 0], m.iloc[:, 1])[0], f"cross.rho_novis.{nm}": spearmanr(m[k].iloc[:, 0], m[k].iloc[:, 1])[0]}
    # C1 affiliation statistic (saved definition) from the released table
    r1 = c1_results(); sc = dict(zip((2500, 5000), r1["scale_s_2500_5000"])); TA, TB = c1_T("T_halfA"), c1_T("T_halfB"); s1, s2 = W.xs("ses-01", level="session"), W.xs("ses-02", level="session"); s1r = s1.loc[s2.index]
    def D(X, Y):
        d = lambda n: sum(((X[b, h, n]-X[b, h, "postcentral"])*(Y[b, h, n]-Y[b, h, "postcentral"]))/sc[b]**2/2 for b in sc for h in "LR"); return (d("precentral")-d("pericalcarine"))
    q["c1.D.within"] = D(TA.xs("ses-01", level="session"), TB.xs("ses-01", level="session")).mean(); q["c1.D.across"] = D(s1r, s2).mean()
    T = c2_timing().groupby(["subject", "session", "parcel"])[["T_b2500", "T_b5000"]].mean()
    for b in (2500, 5000):
        G = T[f"T_b{b}"].unstack("parcel").groupby("session").mean(); k = ~G.columns.isin(VULNERABLE); q[f"c2.visit_r.late.vox.{b}"] = np.corrcoef(G)[0, 1]; q[f"c2.visit_r.late.vox.novuln.{b}"] = np.corrcoef(G.loc[:, k])[0, 1]
        t = T[f"T_b{b}"].unstack("session"); f = lambda a: t.xs(PROXY["S1"], level="parcel") - t.xs(PROXY[a], level="parcel"); q[f"c2.Q.{b}"] = ((f("V1")[1]*f("V1")[2]) - (f("M1")[1]*f("M1")[2])).mean()
    pc = pd.read_csv(C2 / "outputs/results_parcel_summary.csv"); gm = pd.read_csv(C1 / "tables/parcel_group_map.csv"); gm = gm[gm.eligible]
    for b in (2500, 5000): q[f"c2.icc.{b}"] = pc[pc.b == b].ICC31.median(); q[f"c1.icc.{b}"] = gm[f"ICC_individual_{b}"].median()
    tf = c2_timing().groupby("parcel")[["gm_fraction", "wm_fraction"]].mean(); q |= {"c2.wm.V1": tf.wm_fraction["pericalcarine"], "c2.wm.S1": tf.wm_fraction["postcentral"]}
    r3 = pd.read_csv(C3 / "derived/parcels_DKT.csv").set_index(["hemi", "region"]).t1wt2w; e3 = c2_T(L, 2500, 12, 27).mean(); e3.index.names = r3.index.names; q["c3.rho.early.t1wt2w"] = spearmanr(*pd.concat([r3, e3], axis=1).dropna().values.T)[0]
    w = T["T_b5000"].groupby(["subject", "parcel"]).mean().unstack(); q["c2.S1V1.late.vox.5000"] = (w[PROXY["S1"]]-w[PROXY["V1"]]).mean()
    return {k: float(v) for k, v in q.items()}

def saved():
    """Same quantities as written by the original studies."""
    R, r1, ec = c2_results(), c1_results(), json.load(open(C2 / "outputs/early_controls.json")); s = {}
    for b in (1000, 2500, 5000):
        e = R["early_late"][str(b)]; s[f"c2.slope.cortex.early.{b}"], s[f"c2.slope.cortex.late.{b}"] = e["cortex_early"]["mean"], e["cortex_late"]["mean"]
        s[f"c2.visit_r.early.dom.{b}"], s[f"c2.visit_r.late.dom.{b}"] = e["P1_early"]["ses"], e["P1_late"]["ses"]
        for r in PROXY:
            for n in ("early", "late"): v = e["regions"][r][n]; s[f"c2.slope.{r}.{n}.{b}"] = v["mean"]; s[f"c2.ci_lo.{r}.{n}.{b}"], s[f"c2.ci_hi.{r}.{n}.{b}"] = v["ci975"]
    for b in (2500, 5000): s[f"c2.visit_r.late.vox.{b}"] = R["P1"][str(b)]["group_ses_r"]; s[f"c2.visit_r.late.vox.novuln.{b}"] = R["controls"]["C8"][str(b)]["group_ses_r"]; s[f"c2.Q.{b}"] = R["P2"][str(b)]["Q"]["mean"]; s[f"c2.icc.{b}"] = R["median_ICC31"][str(b)]
    s["c1.D.within"], s["c1.D.across"] = r1["primary"]["D"]["mean"], r1["robustness"]["rescan_cross_session"]["mean"]; s["c2.S1V1.late.vox.5000"] = R["P2"]["5000"]["S1-V1"]["mean"]; s["c1.icc.2500"], s["c1.icc.5000"] = r1["individual_icc_median"]["raw"]
    return s

GROUP = {"fig1": ("c2.slope", "c2.ci", "c2.pct", "c2.visit_r.early.dom", "c2.visit_r.late.dom"), "fig2": ("c1.", "c2.V", "c2.SM", "cross", "c2.Q"), "fig3": ("c2.loss", "c2.pct", "c2.share"), "figS1": ("c2.wm", "c3.", "c2.S1V1"), "figS2": ("c2.visit_r", "c2.icc", "c1.icc"), "all": ("",)}
def run_checks(fig, write=False):
    q, s, st = quantities(), saved(), pd.read_csv(ST); rows = []
    for k, v in s.items(): rows.append(("saved study output", k, q[k], v, 8e-4 if k.startswith(("c2.slope", "c2.ci")) else max(2e-5, 1e-4*abs(v)), ""))   # slopes: units 1e-3/ms; worst-case rounding of the 6-digit source CSV is 2 x 5e-6 / 12 ms = 8e-4
    for r in st.itertuples(): rows.append(("reconciliation text", r.name, q[r.name], r.stated, .5000001*10.0**-r.decimals, r.where))
    t = pd.DataFrame(rows, columns=["against", "quantity", "recomputed", "expected", "tolerance", "where"]); t["agrees"] = (t.recomputed-t.expected).abs() <= t.tolerance; t = t[t.quantity.str.startswith(GROUP[fig])]
    print(f"[verify {fig}] " + "; ".join(f"{a}: {g.agrees.sum()}/{len(g)} agree" for a, g in t.groupby("against")))
    for r in t[~t.agrees].itertuples(): print(f"   DIFFERS  {r.quantity}: recomputed {r.recomputed:.6g}, {r.against} {r.expected:.6g} {r.where}")
    if write: t.to_csv(HERE / "verification_table.csv", index=False, float_format="%.7g")
    return t
if __name__ == "__main__": run_checks("all", True)
