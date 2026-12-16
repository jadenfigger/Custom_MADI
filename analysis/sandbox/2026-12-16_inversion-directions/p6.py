"""P6: candidate law dK_arm ~ a_arm*dk_true + b_arm*dE[v_i]_arm across all map cases (k=60, orig grid), and the
competing control: same law with dE[log V] instead of dE[v_i]. Reports R^2 and slope per arm; finite V0 only."""
import json, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import edir as E
H = Path(__file__).resolve().parent
lib = E.Lib(E.ORIG)
gvi = np.array([lib.vi[lib.gix == g][0] for g in range(lib.G)]); glV = np.log([lib.V[lib.gix == g][0] for g in range(lib.G)])
rows = [r for r in E.build_cases(lib, labels=(60.0,)) if r["fam"] != "uniform_gain"]
S = np.array([r["s"] for r in rows]); D = np.array([r["d"] for r in rows])
dk = np.array([10.0 if r["fam"] == "rate_step" else 0.0 for r in rows])
out = {}
for arm, sl in (("A1", slice(0, 3)), ("A2", slice(3, 6))):
    K0, _, p0, _ = E.post(lib, arm, S[:, sl]); K1, _, p1, _ = E.post(lib, arm, S[:, sl] + D[:, sl])
    dK = K1 - K0; dvi = (p1 - p0) @ gvi; dlV = (p1 - p0) @ glV
    res = {}
    for name, x in (("vi", dvi), ("logV", dlV), ("vi+logV", np.c_[dvi, dlV])):
        X = np.c_[dk, x]; c, *_ = np.linalg.lstsq(X, dK, rcond=None); r2 = 1 - ((dK - X @ c) ** 2).sum() / ((dK - dK.mean()) ** 2).sum()
        res[name] = dict(coef=c.tolist(), R2=float(r2))
    # sign prediction of opposite-ness requires both arms; store per-arm pieces
    out[arm] = dict(fits=res, dK=dK.tolist(), dvi=dvi.tolist())
    print(arm, json.dumps(res))
d1, d2 = np.array(out["A1"]["dK"]), np.array(out["A2"]["dK"]); v1, v2 = np.array(out["A1"]["dvi"]), np.array(out["A2"]["dvi"])
opp = (np.sign(d1) != np.sign(d2)) & (np.minimum(abs(d1), abs(d2)) >= 0.1)
fam = np.array([r["fam"] for r in rows])
print("opposite cases", opp.sum(), "of", len(opp))
print("sign(dE[vi]) A1 vs A2 among opposite cases: same", int((np.sign(v1) == np.sign(v2))[opp].sum()), "differ", int((np.sign(v1) != np.sign(v2))[opp].sum()))
print("among opposite: sign(dK)=-sign(dE[vi]) A1 %.2f A2 %.2f; all cases A1 %.2f A2 %.2f" % (
    np.mean(np.sign(d1[opp]) == -np.sign(v1[opp])), np.mean(np.sign(d2[opp]) == -np.sign(v2[opp])),
    np.mean(np.sign(d1) == -np.sign(v1)), np.mean(np.sign(d2) == -np.sign(v2))))
for f in sorted(set(fam)):
    m = fam == f
    print("  %-18s median dE[vi] A1 %+.4f A2 %+.4f" % (f, np.median(v1[m]), np.median(v2[m])))
json.dump({a: out[a]["fits"] for a in ("A1", "A2")}, open(H / "out/p6_law.json", "w"), indent=1)
