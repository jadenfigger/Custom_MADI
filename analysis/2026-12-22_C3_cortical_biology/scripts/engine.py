"""Frozen Stage B engine. Input: long table participant, hemi, region, timing, [conv_*]; parcellation DK or DKT.
timing must be oriented so that POSITIVE = signal falls with longer diffusion time at matched b (exchange-like)."""
from c3lib import *; import pandas as pd
MAPS = ["bb_L4_frac", "stain_dark", "t1wt2w", "fc_g1"]           # H1a, H1b, H2, H3
HYP = dict(zip(MAPS, ["H1a", "H1b", "H2", "H3"])); GEOM = ["thickness", "curv"]
V1, S1, M1, A1 = "pericalcarine", "postcentral", "precentral", "transversetemporal"
DARK_NOT_MYELIN = ["inferiortemporal", "middletemporal", "entorhinal"]; MYELIN_NOT_DARK = [A1, M1, "isthmuscingulate", "parahippocampal"]
MYEL_ASSOC = ["isthmuscingulate", "caudalmiddlefrontal", "inferiorparietal"]; UNMYEL_LOWG1 = ["caudalanteriorcingulate", "insula", "inferiortemporal"]
CONTRASTS = {"V1-M1": ([V1], [M1]), "S1-M1": ([S1], [M1]), "V1-S1": ([V1], [S1]), "A1-M1": ([A1], [M1]),
             "D1 stain-high/myelin-low minus myelin-high/stain-low": (DARK_NOT_MYELIN, MYELIN_NOT_DARK),
             "D2 myelinated association minus unmyelinated low-G1": (MYEL_ASSOC, UNMYEL_LOWG1)}

def refs(parc):
    d = pd.read_csv(STUDY / f"derived/parcels_{parc}.csv"); d["stain_dark"] = -d.bb_stain_mean_raw; return d

def contrast_z(parc="DKT"):
    """Reference value of each contrast in z units: the frozen anatomical prediction table."""
    d = refs(parc); m = pd.DataFrame({k: z(d[k].to_numpy()) for k in MAPS + GEOM}).groupby(d.region).mean()
    return pd.DataFrame({c: m.loc[a].mean() - m.loc[b].mean() for c, (a, b) in CONTRASTS.items()}).T

def prep(df, parc, drop=()):
    r = refs(parc); r = r[~r.region.isin(drop)].reset_index(drop=True); key = pd.MultiIndex.from_frame(r[["hemi", "region"]])
    piv = lambda c: df.pivot_table(index="participant", columns=["hemi", "region"], values=c).reindex(columns=key)
    Y = piv("timing"); keep = Y.notna().all(axis=0).to_numpy(); r = r[keep].reset_index(drop=True)
    conv = [c for c in df if c.startswith("conv_")]; C = {c: piv(c).loc[:, keep].mean(0).to_numpy() for c in conv}
    return r, Y.loc[:, keep].to_numpy(float), C

def group_map(Y): return z(Y, 1).mean(0) if len(Y) > 1 else z(Y, 1)[0]   # each participant's map standardised, then averaged

def analyse(df, parc, n_null=5000, n_boot=2000, seed=20261222, drop=(), rank=True, perms=None):
    r, Y, C = prep(df, parc, drop); f = rk if rank else (lambda a: z(np.asarray(a, float)))
    xyz = r[["sph_x", "sph_y", "sph_z"]].to_numpy(); mid = r[["mid_x", "mid_y", "mid_z"]].to_numpy(); hemi = r.hemi.to_numpy()
    if perms is None: perms = spin_perms(xyz, hemi, n_null, seed)
    V = moran_basis(mid, hemi); X = np.column_stack([f(r[k]) for k in MAPS]); G = np.column_stack([f(r[k]) for k in GEOM])
    Zs = {"raw": None, "geom": G}
    if C: Zs["geom+conv"] = np.column_stack([G] + [f(v) for v in C.values()])
    T = f(group_map(Y)); rng = np.random.default_rng(seed); boot = rng.integers(0, len(Y), (n_boot, len(Y))); rows = []
    TB = np.stack([f(group_map(Y[b])) for b in boot]) if n_boot else None
    for zn, Z in Zs.items():
        o, p, pf = null_test(T, X, Z, perms); _, pm, pmf = null_test(T, X, Z, perms, V, seed)
        base = np.empty((len(T), 0)) if Z is None else Z; cv0 = lobe_cv(T, base, r.lobe.to_numpy())
        for i, k in enumerate(MAPS):
            row = dict(adjust=zn, map=k, hyp=HYP[k], r=o[i], p_spin=p[i], p_spin_fwe=pf[i], p_moran=pm[i], p_moran_fwe=pmf[i],
                       dR2_lobeCV=lobe_cv(T, np.column_stack([base, X[:, i]]), r.lobe.to_numpy()) - cv0,
                       r_given_other_maps=pcorr(T, X[:, i], np.column_stack([base, np.delete(X, i, 1)]))[0],
                       n_part_same_sign=int((np.sign(pcorr(np.stack([f(y) for y in Y]), X[:, i], Z)) == np.sign(o[i])).sum()), n_part=len(Y), n_parcels=len(T))
            if n_boot: b = pcorr(TB, X[:, i], Z); row["ci_lo"], row["ci_hi"] = np.percentile(b, [2.5, 97.5])
            rows.append(row)
    return pd.DataFrame(rows)

def contrasts(df, parc, n_boot=10000, seed=1):
    """Participant-level contrasts of standardised timing maps; sign-flip p (exact when feasible), Holm across contrasts."""
    r, Y, _ = prep(df, parc); Q = z(Y, 1); reg = r.region.to_numpy(); rows = []; rng = np.random.default_rng(seed); n = len(Q)
    S = np.array(np.meshgrid(*[[-1, 1]] * n)).reshape(n, -1).T if n <= 14 else rng.choice([-1, 1], (20000, n))
    for c, (a, b) in CONTRASTS.items():
        avg = lambda g: np.mean([Q[:, reg == x].mean(1) for x in g if (reg == x).any()], 0); v = avg(a) - avg(b)
        bs = v[rng.integers(0, n, (n_boot, n))].mean(1); p = np.mean(np.abs((S * v).mean(1)) >= abs(v.mean()) - 1e-12)
        rows.append(dict(contrast=c, mean=v.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p_flip=p, n_pos=int((v > 0).sum()), n=n))
    d = pd.DataFrame(rows); o = d.p_flip.argsort().to_numpy(); q = np.maximum.accumulate(d.p_flip.to_numpy()[o] * np.arange(len(d), 0, -1)); d.loc[o, "p_holm"] = np.minimum(q, 1); return d

ALPHA = 0.01   # calibrated in 05_calibrate_fwer.py: worst-case any-map error 3.8% (nominal .05 gave up to 14.5%)

def verdict(t, adjust):
    """Frozen support rule within one dataset: both nulls' family-wise p < ALPHA, lobe-CV gain, participant CI excludes 0."""
    d = t[t.adjust == adjust]; ok = (np.maximum(d.p_spin_fwe, d.p_moran_fwe) < ALPHA) & (d.dR2_lobeCV > 0) & (np.sign(d.ci_lo) == np.sign(d.ci_hi))
    return {h: bool(v) for h, v in zip(d.hyp, ok)}

def dominance(df, parc, adjust="geom", n_boot=4000, seed=3):
    """Participant-bootstrap share in which |partial r| of map i exceeds that of map j (attribution, not significance)."""
    r, Y, C = prep(df, parc); Z = np.column_stack([rk(r[k]) for k in GEOM] + ([rk(v) for v in C.values()] if adjust == "geom+conv" else []))
    b = np.random.default_rng(seed).integers(0, len(Y), (n_boot, len(Y))); T = np.stack([rk(group_map(Y[i])) for i in b])
    A = np.abs(np.stack([pcorr(T, rk(r[k]), Z) for k in MAPS], 1))
    return pd.DataFrame((A[:, :, None] > A[:, None, :]).mean(0), index=MAPS, columns=MAPS)
