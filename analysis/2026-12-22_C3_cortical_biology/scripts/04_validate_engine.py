"""False-positive rate and power of the frozen tests on SYNTHETIC spatially autocorrelated outcomes. argv: part length_mm"""
import sys, json; from engine import *
part, L = sys.argv[1], float(sys.argv[2]); NS, NP = 400, 500; res = []
for parc in ("DK", "DKT"):
    d = refs(parc); xyz = d[["sph_x", "sph_y", "sph_z"]].to_numpy(); mid = d[["mid_x", "mid_y", "mid_z"]].to_numpy(); hemi = d.hemi.to_numpy()
    m = mid.copy(); m[hemi == "R", 0] *= -1; D = np.linalg.norm(m[:, None] - m[None], axis=2)
    K = np.exp(-D / L) * np.where(hemi[:, None] == hemi, 1, .8) + .05 * np.eye(len(D)); w, U = np.linalg.eigh(K); A = U * np.sqrt(np.clip(w, 0, None))
    rng = np.random.default_rng(int(L) + len(D)); perms = spin_perms(xyz, hemi, NP, 7); V = moran_basis(mid, hemi)
    X = np.column_stack([rk(d[k]) for k in MAPS]); G = np.column_stack([rk(d[k]) for k in GEOM])
    for zn, Z in (("raw", None), ("geom", G)):
        for truth, b in (("null", 0), ("stain_dark", .5), ("t1wt2w", .5)) if part == "all" else (("null", 0),):
            hit = np.zeros((4, 4)); top = np.zeros(4); naive = 0
            for s in range(NS):
                g = z(A @ rng.normal(size=len(D))); T = rk(g if b == 0 else np.sqrt(1 - b * b) * g + b * X[:, MAPS.index(truth)])
                o, p, pf = null_test(T, X, Z, perms); _, pm, pmf = null_test(T, X, Z, perms, V, s); ok = np.stack([p, pf, pm, (pf < .05) * (pm < .05) * -1. + 1]) 
                hit += np.stack([ok[0] < .05, ok[1] < .05, ok[2] < .05, ok[3] < .5]); top[np.abs(o).argmax()] += 1
                n = len(T) - 2 - (0 if Z is None else Z.shape[1]); t = np.abs(o) * np.sqrt(n / (1 - o ** 2)); naive += (t > 2.0)
            for i, k in enumerate(MAPS): res.append(dict(parc=parc, L=L, adjust=zn, truth=truth, map=k, naive_t=naive[i] / NS if np.ndim(naive) else 0, spin=hit[0, i] / NS, spin_fwe=hit[1, i] / NS, moran=hit[2, i] / NS, joint=hit[3, i] / NS, strongest=top[i] / NS))
pd.DataFrame(res).to_csv(STUDY / f"derived/validation_L{int(L)}.csv", index=False)
