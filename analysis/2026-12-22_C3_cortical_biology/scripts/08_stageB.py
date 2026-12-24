"""Stage B. argv: adapter.json (written after the freeze, once C1/C2 are verified). Adapter only renames/orients columns:
{"C1": {"csv": repo-relative path, "parc": "DK", "participant":, "hemi":, "region":, "timing":, "sign": 1|-1, "conv": [<=2 columns], "filter": {col: value}, "source_quote": "..."}, "C2": {...}}"""
import sys, json, hashlib; from engine import *
A = json.load(open(sys.argv[1])); OUT = STUDY / "stageB"; OUT.mkdir(exist_ok=True); D = {}; log = {}
for k, a in A.items():
    p = ROOT / a["csv"]; d = pd.read_csv(p); log[k] = dict(csv=a["csv"], sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    for c, v in a.get("filter", {}).items(): d = d[d[c] == v]
    assert len(a["conv"]) <= 2; o = pd.DataFrame(dict(participant=d[a["participant"]], hemi=d[a["hemi"]].astype(str).str[0].str.upper(), region=d[a["region"]], timing=a["sign"] * d[a["timing"]]))
    for c in a["conv"]: o["conv_" + c] = d[c]
    D[k] = (o.groupby(["participant", "hemi", "region"], as_index=False).mean(), a["parc"])   # sessions averaged within participant
S = {}
for k, (d, parc) in D.items():
    t = analyse(d, parc); t.to_csv(OUT / f"{k}_primary.csv", index=False); contrasts(d, parc).to_csv(OUT / f"{k}_contrasts.csv", index=False)
    lead = "geom+conv" if (t.adjust == "geom+conv").any() else "geom"; S[k] = {z: verdict(t, z) for z in t.adjust.unique()}
    dominance(d, parc, lead).to_csv(OUT / f"{k}_dominance.csv")
    ov = pd.read_csv(STUDY / "derived/overlap_DK_DKT.csv").groupby("region").dice_DK_vs_DKT.mean(); low = list(ov[ov < .8].index)
    sens = {"no_V1": dict(drop=[V1]), "pearson": dict(rank=False), "DKxDKT_overlap>=.8": dict(drop=low)}
    pd.concat([analyse(d, parc, 2000, 500, **v).assign(sensitivity=n) for n, v in sens.items()] + [analyse(d[d.hemi == h], parc, 2000, 500).assign(sensitivity=f"hemi_{h}") for h in "LR"]).to_csv(OUT / f"{k}_sensitivity.csv", index=False)
    r, Y, C = prep(d, parc); g = rk(group_map(Y)); ps = [rk(r[m]) for m in GEOM] + [rk(v) for v in C.values()]; f = pd.DataFrame(dict(hemi=r.hemi, region=r.region, timing_rank=g))
    for m in MAPS: f["resid_" + HYP[m]] = resid(g[None], np.column_stack(ps + [rk(r[m])]))[0]       # Q6: contradicting regions
    f.to_csv(OUT / f"{k}_parcels.csv", index=False)
if len(D) == 2:   # Q2: cross-dataset agreement and transfer on shared high-overlap regions
    ov = pd.read_csv(STUDY / "derived/overlap_DK_DKT.csv"); hi = ov[ov.dice_DK_vs_DKT >= .8][["hemi", "region"]]; m = {}
    for k, (d, parc) in D.items(): r, Y, _ = prep(d, parc); m[k] = pd.DataFrame(dict(hemi=r.hemi, region=r.region, **{k: group_map(Y)}))
    j = hi.merge(m["C1"]).merge(m["C2"]).merge(refs("DKT")); P = spin_perms(j[["sph_x", "sph_y", "sph_z"]].to_numpy(), j.hemi.to_numpy(), 5000, 2)
    a, b = rk(j.C1), rk(j.C2); r0 = (a * b).mean(); S["cross_dataset"] = dict(n=len(j), spearman=r0, p_spin=float((1 + (np.abs((a[P] * b).mean(1)) >= abs(r0)).sum()) / 5001))
    j.to_csv(OUT / "cross_dataset_parcels.csv", index=False)
(OUT / "summary.json").write_text(json.dumps(dict(inputs=log, verdicts=S), indent=1, default=float)); print(json.dumps(S, indent=1, default=float))
