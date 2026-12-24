"""A3: association with each lobe removed. Plan item 10: five largest residual regions under T1w/T2w (geometry + conventional adjusted)."""
import sys; from pathlib import Path; S = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(S / "scripts")); from engine import *
B = STUDY / "stageB"; rows = []; cx = []
for b, v in (("2500", ""), ("5000", "b5000/")):
    for k, parc in (("C1", "DK"), ("C2", "DKT")):
        d = pd.read_csv(B / f"input_{k}_b{b}.csv").rename(columns={"hemisphere": "hemi", "subject": "participant", "parcel": "region"}) if k == "C2" else pd.read_csv(B / f"input_{k}_b{b}.csv").rename(columns={"parcel": "region"})
        e = d[["participant", "hemi", "region"]].assign(timing=-d["T" if k == "C1" else f"T_b{b}"]).groupby(["participant", "hemi", "region"], as_index=False).mean()
        for l in ["none"] + sorted(set(LOBE.values())):
            r, Y, _ = prep(e, parc, [x for x in LOBE if LOBE[x] == l]); Z = np.column_stack([rk(r[g]) for g in GEOM]); T = rk(group_map(Y)); x = rk(r.t1wt2w)[:, None]
            P = spin_perms(r[["sph_x", "sph_y", "sph_z"]].to_numpy(), r.hemi.to_numpy(), 3000, 4); V = moran_basis(r[["mid_x", "mid_y", "mid_z"]].to_numpy(), r.hemi.to_numpy())
            o, p, _ = null_test(T, x, Z, P); _, pm, _ = null_test(T, x, Z, P, V, 4); rows.append(dict(data=k, b=b, removed=l, r=o[0], p_spin=p[0], p_moran=pm[0], n=len(T)))
        f = pd.read_csv(B / f"{v}{k}_parcels.csv").groupby("region").resid_H2.mean(); f = f.reindex(f.abs().sort_values(ascending=False).index).head(5); cx.append(dict(data=k, b=b, regions="; ".join(f"{i} {x:+.2f}" for i, x in f.items())))
pd.DataFrame(rows).to_csv(B / "lobe_removal.csv", index=False); pd.DataFrame(cx).to_csv(B / "counterexamples.csv", index=False)
L = pd.DataFrame(rows); L["c"] = L.r.map("{:.2f}".format) + " (" + L.p_spin.map("{:.3f}".format) + "," + L.p_moran.map("{:.3f}".format) + ")"; L["d"] = L.data + " " + L.b
print(L.pivot(index="removed", columns="d", values="c").to_string()); print(*[f"{c['data']} b{c['b']}: {c['regions']}" for c in cx], sep="\n")
