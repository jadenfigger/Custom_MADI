"""P5 direct refit of a silent concordant failure (P1 nodes 170 @2.87 pL vs 14 @57 pL, k=60, noiseless) and known-constituent mixture scan.
Profiles L(k) (six-shell, sigma=0.06 weighting), posterior over k (V0, sigma_m), prior-mass share by k. python p5_refit.py"""
import json
import numpy as np
import rr, evalpairs as EP
B = rr.Bank(); ctx = EP.Ctx(B, 0.06); out = {}
for g in (170, 14):
    n = B.node(g, 60); Y = EP.make_Y(B, [n]); m = EP.spec_metrics(ctx, Y)
    P = m["P_U6"][0]; P1 = m["P_A1"][0]
    y6 = np.c_[Y["A1"], Y["A2"]]
    sse = ((y6 - ctx.S6) ** 2).sum(1)
    lw = B.logq - sse / (2 * rr.SIGMA_M ** 2); w = np.exp(lw - lw.max()); w /= w.sum()
    pk = w.reshape(B.G, B.nk).sum(0)
    out[f"g{g}"] = dict(V=float(B.gV[g]), K_A1=float(m["K_A1"][0]), K_A2=float(m["K_A2"][0]), K_U6=float(m["K_U6"][0]),
                        k_range_L_U6_lt1=[float(B.kgrid[P < 1].min()), float(B.kgrid[P < 1].max())],
                        k_range_L_A1_lt1=[float(B.kgrid[P1 < 1].min()), float(B.kgrid[P1 < 1].max())],
                        L_U6_at={int(k): round(float(P[B.kgrid == k][0]), 3) for k in (30, 45, 60, 75, 90, 110, 130)},
                        post_k_U6_mass_ge_70=round(float(pk[B.kgrid >= 70].sum()), 3), post_k_U6_mass_le_50=round(float(pk[B.kgrid <= 50].sum()), 3),
                        post_top_geoms_V=[round(float(v), 2) for v in B.gV[np.argsort(-w.reshape(B.G, B.nk).sum(1))[:5]]])
# known-constituent mixture: g1=170 (2.87 pL), g2=262 (0.51 pL), w=0.25, true k=60; scan common k with BOTH geometries and fraction fixed
g1, g2, wmix = 170, 262, 0.25
S = lambda g, k: np.r_[B.S("A1")[B.node(g, k)], B.S("A2")[B.node(g, k)]]
y = (1 - wmix) * S(g1, 60) + wmix * S(g2, 60)
nd = np.r_[B.ndir["A1"], B.ndir["A2"]]
Lk = np.array([(((y - ((1 - wmix) * S(g1, k) + wmix * S(g2, k))) ** 2) * nd / 0.06 ** 2).sum() for k in B.kgrid])
Ym = {"A1": y[None, :3], "A2": y[None, 3:], "UN": ((1 - wmix) * B.S("UN")[B.node(g1, 60)] + wmix * B.S("UN")[B.node(g2, 60)])[None]}
mm = EP.spec_metrics(ctx, Ym)
out["mixture_known_constituents"] = dict(g1=g1, g2=g2, w=wmix, k_range_L_lt1=[float(B.kgrid[Lk < 1].min()), float(B.kgrid[Lk < 1].max())],
                                         L_at={int(k): round(float(Lk[B.kgrid == k][0]), 3) for k in (40, 50, 55, 65, 70, 80)},
                                         single_geom_free_V0_K_A1=float(mm["K_A1"][0]), K_A2=float(mm["K_A2"][0]), K_U6=float(mm["K_U6"][0]),
                                         single_geom_min_U6=float(mm["min_U6"][0]), pred_err=float(mm["pred_err"][0]),
                                         single_geom_profile_argmin_k=float(B.kgrid[mm["P_U6"][0].argmin()]),
                                         single_geom_k_range_L_lt1=[float(B.kgrid[mm["P_U6"][0] < 1].min()), float(B.kgrid[mm["P_U6"][0] < 1].max())])
json.dump(out, open("out/p5_refit.json", "w"), indent=1); print(json.dumps(out, indent=1))
