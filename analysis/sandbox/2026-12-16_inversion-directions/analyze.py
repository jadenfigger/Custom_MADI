"""Post-hoc tables from out/map_<tag>.npy and out/nearest_<tag>.json (no new posteriors)."""
import json, sys
import numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent
tag = sys.argv[1] if len(sys.argv) > 1 else "orig"
rec = list(np.load(H / f"out/map_{tag}.npy", allow_pickle=True))
near = json.load(open(H / f"out/nearest_{tag}.json"))
vb = [0.40, 0.55, 0.70, 0.85, 1.0]; Vb = [0, 0.1, 1.0, 10, 1000]
def bins(R, key, edges):
    x = np.array([r[key] for r in R]); return np.digitize(x, edges[1:-1])
print("== opposite (weaker>=0.1) fraction by v_i bin x V bin; families at k=60 ==")
for fam in ["rate_step", "hiB_add+0.001", "denom_rel+0.01", "pack_rho+1", "trade_V+2_rho-3"]:
    R = [r for r in rec if r["fam"] == fam and r["k"] == 60.0]
    f1 = np.array([r["fin1"] for r in R]); f2 = np.array([r["fin2"] for r in R])
    opp = (np.sign(f1) != np.sign(f2)) & (np.minimum(abs(f1), abs(f2)) >= 0.1)
    bv, bV = bins(R, "vi", vb), bins(R, "V", Vb)
    print(fam)
    for i in range(4):
        print("  vi %.2f-%.2f: " % (vb[i], vb[i+1]) + "  ".join(
            "V<=%g: %d/%d" % (Vb[j+1], opp[(bv == i) & (bV == j)].sum(), ((bv == i) & (bV == j)).sum()) for j in range(4)))
    # pattern by vi bin
    for pat, m in {"+-": (f1 > 0) & (f2 < 0), "-+": (f1 < 0) & (f2 > 0)}.items():
        mm = m & opp
        if mm.any(): print("   %s n=%d  vi median %.3f  V median %.3g pL" % (pat, mm.sum(), np.median([R[i]['vi'] for i in np.flatnonzero(mm)]), np.median([R[i]['V'] for i in np.flatnonzero(mm)])))
print("== response per unit noise distance (|dK|/md at sigma_vol=1), median over geometries, k=60 ==")
for fam in ["rate_step", "hiB_add+0.001", "denom_rel+0.01", "freewater_f0.01", "pack_rho+1", "trade_V+1_rho-1", "trade_V+2_rho-3"]:
    R = [r for r in rec if r["fam"] == fam and r["k"] == 60.0]
    a1 = np.array([r["fin1"] / r["md"] for r in R]); a2 = np.array([r["fin2"] / r["md"] for r in R])
    contrast = np.array([(r["fin1"] - r["fin2"]) / r["md"] for r in R])
    print("  %-18s A1 %+7.1f  A2 %+7.1f  (A1-A2) %+7.1f  |A1-A2| q90 %6.1f" % (fam, np.median(a1), np.median(a2), np.median(contrast), np.quantile(abs(contrast), .9)))
print("== packing/size residuals ==")
for fam in ["pack_rho+1", "trade_V+1_rho-1", "trade_V+2_rho-3"]:
    R = [r for r in rec if r["fam"] == fam and r["k"] == 60.0]
    for key in ("dlogrho", "dlogV", "dvi"):
        x = np.array([r[key] for r in R]); print("  %-16s %-8s median %+.4f range [%+.4f, %+.4f]" % (fam, key, np.median(x), x.min(), x.max()))
print("== rate step 60->70 vs nuisance/geometry span (noise metric, per sigma_vol=1) ==")
mr = np.array([n["md_rate"] for n in near]); rs = np.array([n["md_resid_span"] for n in near]); nn = np.array([n["n_nuis"] for n in near])
print("  md_rate median %.4f; residual after best span median %.4f; ratio median %.3f q10 %.3f q90 %.3f (n_nuis median %d)" % (np.median(mr), np.median(rs), np.median(rs / mr), np.quantile(rs / mr, .1), np.quantile(rs / mr, .9), np.median(nn)))
for f in ["hiB_add+0.001", "denom_rel+0.01", "freewater_f0.01", "pack_rho+1", "trade_V+1_rho-1", "trade_V+2_rho-3"]:
    c = np.array([n["cos"].get(f, np.nan) for n in near])
    print("  cos(rate, %-16s) median %+.3f  |cos| q90 %.3f  n=%d" % (f, np.nanmedian(c), np.nanquantile(abs(c), .9), np.isfinite(c).sum()))
vi = np.array([n["vi"] for n in near])
for lo, hi in zip(vb[:-1], vb[1:]):
    m = (vi >= lo) & (vi < hi)
    print("  vi %.2f-%.2f n=%d resid/rate median %.3f  md_rate median %.4f" % (lo, hi, m.sum(), np.median((rs / mr)[m]), np.median(mr[m])))
