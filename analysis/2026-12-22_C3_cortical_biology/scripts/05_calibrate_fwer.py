"""Any-map family-wise error of the dual-null rule on synthetic outcomes. argv: parc length_mm"""
import sys; from engine import *
parc, L = sys.argv[1], float(sys.argv[2]); NS, NP = 600, 500
d = refs(parc); xyz = d[["sph_x", "sph_y", "sph_z"]].to_numpy(); mid = d[["mid_x", "mid_y", "mid_z"]].to_numpy(); hemi = d.hemi.to_numpy()
m = mid.copy(); m[hemi == "R", 0] *= -1; D = np.linalg.norm(m[:, None] - m[None], axis=2)
K = np.exp(-D / L) * np.where(hemi[:, None] == hemi, 1, .8) + .05 * np.eye(len(D)); w, U = np.linalg.eigh(K); A = U * np.sqrt(np.clip(w, 0, None))
rng = np.random.default_rng(1000 + int(L) + len(D)); perms = spin_perms(xyz, hemi, NP, 11); V = moran_basis(mid, hemi)
X = np.column_stack([rk(d[k]) for k in MAPS]); G = np.column_stack([rk(d[k]) for k in GEOM]); rows = []
for s in range(NS):
    e = A @ rng.normal(size=len(D)); c1, c2 = (A @ rng.normal(size=len(D)) for _ in range(2)); T = rk(e)
    for zn, Z in (("raw", None), ("geom", G), ("geom+conv", np.column_stack([G, rk(c1), rk(c2)]))):
        _, _, a = null_test(T, X, Z, perms); _, _, b = null_test(T, X, Z, perms, V, s); rows.append((zn, a.min(), b.min(), np.maximum(a, b).min()))
r = pd.DataFrame(rows, columns=["adjust", "spin", "moran", "both"]); r["parc"] = parc; r["L"] = L
r.to_csv(STUDY / f"derived/fwer_{parc}_L{int(L)}.csv", index=False)
