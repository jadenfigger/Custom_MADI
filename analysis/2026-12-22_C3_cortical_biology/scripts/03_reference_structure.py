"""Collinearity and discordance among reference maps (no outcomes). Writes derived/reference_*.csv."""
from c3lib import *; import pandas as pd
P = ["bb_L4_frac", "stain_dark", "t1wt2w", "fc_g1", "thickness", "curv"]
for p in ("DK", "DKT"):
    d = pd.read_csv(STUDY / f"derived/parcels_{p}.csv"); d["stain_dark"] = -d.bb_stain_mean_raw
    more = P + ["sulc", "bb_Hist_G1", "bb_Hist_G2", "sa_axis", "bb_total_thickness", "bb_L3_frac", "bb_L5_frac", "bb_L6_frac"]
    d[more].corr("spearman").round(3).to_csv(STUDY / f"derived/reference_corr_{p}.csv")
    print(p, len(d)); print(d[more].corr("spearman").round(2).iloc[:, :6].to_string())
    R = np.column_stack([rk(d[k]) for k in P])
    print("VIF rank:", {k: round(1 / (1 - (1 - (resid(R[:, i][None], np.delete(R, i, 1)) ** 2).mean())), 2) for i, k in enumerate(P)})
    s = pd.DataFrame({k: z(d[k].to_numpy()) for k in P}); s["region"] = d.region
    m = s.groupby("region").mean(); m.round(3).to_csv(STUDY / f"derived/reference_z_{p}.csv")
    if p == "DKT":
        r = pd.DataFrame({k: rk(m[k]) for k in P}, index=m.index); r["myelin_minus_hier"] = r.t1wt2w + r.fc_g1; r["dark_minus_myelin"] = r.stain_dark - r.t1wt2w
        print(r.round(2).sort_values("myelin_minus_hier").to_string())
