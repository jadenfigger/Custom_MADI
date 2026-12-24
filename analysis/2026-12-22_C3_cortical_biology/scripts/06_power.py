"""Power and misattribution at the frozen threshold, geometry-adjusted, DKT. argv: effect (rank-map weight)"""
import sys; from engine import *
b = float(sys.argv[1]); parc = "DKT"; NS, NP = 300, 1000; d = refs(parc); hemi = d.hemi.to_numpy(); L = 25
xyz = d[["sph_x", "sph_y", "sph_z"]].to_numpy(); mid = d[["mid_x", "mid_y", "mid_z"]].to_numpy(); m = mid.copy(); m[hemi == "R", 0] *= -1
K = np.exp(-np.linalg.norm(m[:, None] - m[None], axis=2) / L) * np.where(hemi[:, None] == hemi, 1, .8) + .05 * np.eye(len(m)); A = np.linalg.cholesky(K)
rng = np.random.default_rng(int(b * 100)); perms = spin_perms(xyz, hemi, NP, 5); V = moran_basis(mid, hemi); X = np.column_stack([rk(d[k]) for k in MAPS]); G = np.column_stack([rk(d[k]) for k in GEOM]); rows = []
for i, k in enumerate(MAPS):
    hit = wrong = top = 0
    for s in range(NS):
        T = rk(b * X[:, i] + np.sqrt(1 - b * b) * z(A @ rng.normal(size=len(d)))); o, _, p1 = null_test(T, X, G, perms); _, _, p2 = null_test(T, X, G, perms, V, s); ok = np.maximum(p1, p2) < ALPHA
        hit += ok[i]; wrong += np.delete(ok, i).any(); top += np.abs(o).argmax() == i
    rows.append(dict(true_map=k, weight=b, power=hit / NS, any_wrong_map_passes=wrong / NS, true_map_is_strongest=top / NS))
pd.DataFrame(rows).to_csv(STUDY / f"derived/power_{int(b*100)}.csv", index=False)
