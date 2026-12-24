"""The four prespecified secondary maps, tested as one family in each dataset, geometry-adjusted and then also T1w/T2w-adjusted."""
import sys, json, tarfile, hashlib, urllib.request; from pathlib import Path; S = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(S / "scripts")); from engine import *
O = EXT / "secondary"; O.mkdir(exist_ok=True); B = STUDY / "stageB"; m = json.load(urllib.request.urlopen("https://raw.githubusercontent.com/netneurolab/neuromaps/main/neuromaps/datasets/data/osf.json", timeout=30)); man = []
def get(n, u, md5):
    p = O / n
    if not p.exists(): p.write_bytes(urllib.request.urlopen(urllib.request.Request(f"https://files.osf.io/v1/resources/{u[0]}/providers/osfstorage/{u[1]}", headers={"User-Agent": "python-urllib"}), timeout=60).read())
    h = p.read_bytes(); assert hashlib.md5(h).hexdigest() == md5, n; man.append(dict(file=n, md5=md5, sha256=hashlib.sha256(h).hexdigest())); return p
with tarfile.open(get("fsLR_164k.tar.gz", m["fsLR"]["164k"]["url"], m["fsLR"]["164k"]["md5"])) as t: t.extractall(O, filter="data")
W = {("raichle", "cmrglc"): "CMRglc", ("raichle", "cmr02"): "CMRO2", ("raichle", "cbf"): "CBF", ("abagen", "genepc1"): "gene PC1"}; F = {}
for a in m["annotations"]:
    if (a["source"], a["desc"]) in W: F[W[a["source"], a["desc"]], a["hemi"]] = (get(a["fname"], a["url"], a["checksum"]), a["space"])
pd.DataFrame(man).to_csv(B / "secondary_manifest.csv", index=False); SM = list(W.values()); val = {}
for H in "LR":
    A = NM / "atlases/fsaverage"; sph = gii(A / f"tpl-fsaverage_den-164k_hemi-{H}_sphere.surf.gii")[0]; mw = gii(A / f"tpl-fsaverage_den-164k_hemi-{H}_desc-nomedialwall_dparc.label.gii")[0] > 0; area = gii(A / f"tpl-fsaverage_den-164k_hemi-{H}_desc-vaavg_midthickness.shape.gii")[0].astype(float)
    s, t = gii(next(O.rglob(f"tpl-fsLR_space-fsaverage_den-164k_hemi-{H}_sphere.surf.gii"))); bw = bary_weights(s, t, sph); near = cKDTree(sph[:10242]).query(sph, workers=-1)[1]
    for n in SM:
        if (n, H) not in F: continue
        p, sp = F[n, H]; x = gii(p)[0].astype(float); x[x == 0] = np.nan; y = x[near] if sp == "fsaverage" else resample(x, bw, np.isfinite(x))
        for parc in ("DK", "DKT"):
            L = np.where(mw, load_parc(parc, H), "unknown"); names = sorted(set(L) - EXCLUDE); v, c = parcel_mean(np.where(mw, y, np.nan), L, area, names); val.update({(parc, n, H, q): (a, b) for q, a, b in zip(names, v, c)})
print("min coverage:", {n: round(min(v[1] for k, v in val.items() if k[1] == n), 2) for n in SM}); R = []
for b in ("2500", "5000"):
    for k, parc in (("C1", "DK"), ("C2", "DKT")):
        d = pd.read_csv(B / f"input_{k}_b{b}.csv").rename(columns={"hemisphere": "hemi", "subject": "participant", "parcel": "region"}); e = d[["participant", "hemi", "region"]].assign(timing=-d["T" if k == "C1" else f"T_b{b}"]).groupby(["participant", "hemi", "region"], as_index=False).mean()
        r, Y, _ = prep(e, parc); T = rk(group_map(Y)); X = np.column_stack([rk([val[parc, n, h, g][0] for h, g in zip(r.hemi, r.region)]) for n in SM]); G = np.column_stack([rk(r[g]) for g in GEOM])
        P = spin_perms(r[["sph_x", "sph_y", "sph_z"]].to_numpy(), r.hemi.to_numpy(), 5000, 6); V = moran_basis(r[["mid_x", "mid_y", "mid_z"]].to_numpy(), r.hemi.to_numpy())
        for zn, Z in (("geom", G), ("geom+T1w/T2w", np.column_stack([G, rk(r.t1wt2w)]))):
            o, _, pf = null_test(T, X, Z, P); _, _, qf = null_test(T, X, Z, P, V, 6); R += [dict(data=k, b=b, adjust=zn, map=n, r=o[i], p_spin_fwe=pf[i], p_moran_fwe=qf[i], rho_with_T1wT2w=(X[:, i] * rk(r.t1wt2w)).mean()) for i, n in enumerate(SM)]
R = pd.DataFrame(R); R.to_csv(B / "secondary_maps.csv", index=False); print(R.round(3).to_string())
