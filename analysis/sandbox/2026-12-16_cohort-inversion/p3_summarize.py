"""P3: summarize p1 rows per law x condition (cohorts counted, never pooled as pairs).
Joint band (fixed 16:02 before ranks): rep r_s >= 0.7 both arms, x_rs <= -0.5, both crossed r_s <= -0.5, R >= 1.5 both.
Usage: python p3_summarize.py <tag>  -> out/p3_<tag>_summary.csv"""
import sys, os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
tag = sys.argv[1] if len(sys.argv) > 1 else "main"
d = pd.read_csv(f"{HERE}/out/p1_{tag}.csv")
b_rep = (d.A1_rep_rs >= 0.7) & (d.A2_rep_rs >= 0.7)
b_x = d.x_rs <= -0.5
b_cr = (d.cr12_rs <= -0.5) & (d.cr21_rs <= -0.5)
b_R = (d.A1_R >= 1.5) & (d.A2_R >= 1.5)
d["band_rep"], d["band_x"], d["band_cr"], d["band_R"] = b_rep, b_x, b_cr, b_R
d["joint"] = b_rep & b_x & b_cr & b_R
g = d.groupby(["law", "cond"], sort=False)
q = lambda s: f"{s.median():.2f} [{s.min():.2f},{s.max():.2f}]"
rows = []
for (law, cond), x in g:
    r = dict(law=law, cond=cond, n_coh=len(x),
             x_rs=q(x.x_rs), x_disc=q(x.x_disc), rep_rs_A1=q(x.A1_rep_rs), rep_rs_A2=q(x.A2_rep_rs),
             cr12=q(x.cr12_rs), cr21=q(x.cr21_rs),
             sb_A1=q(x.A1_sb), sb_A2=q(x.A2_sb), sw_A1=q(x.A1_sw), sw_A2=q(x.A2_sw),
             R_A1=q(x.A1_R.replace(np.inf, np.nan)), R_A2=q(x.A2_R.replace(np.inf, np.nan)),
             shift_A1=q(x.A1_shift), shift_A2=q(x.A2_shift), med_A1=q(x.A1_med), med_A2=q(x.A2_med),
             truth_sd=q(x.truth_sd), sp_truth_A1=q(x.A1_sp_truth), sp_truth_A2=q(x.A2_sp_truth),
             resolved_A1=q(x.A1_resolved), resolved_A2=q(x.A2_resolved),
             tied_resolved_A1=q(x.A1_tiedtruth_resolved), tied_resolved_A2=q(x.A2_tiedtruth_resolved),
             both_resolved=q(x.both_resolved) if "both_resolved" in x and x.both_resolved.notna().any() else "",
             both_resolved_rev=q(x.both_resolved_rev) if "both_resolved_rev" in x and x.both_resolved_rev.notna().any() else "",
             n_band_rep=int(x.band_rep.sum()), n_band_x=int(x.band_x.sum()), n_band_cr=int(x.band_cr.sum()),
             n_band_R=int(x.band_R.sum()), n_joint=int(x.joint.sum()))
    if "A1_truth_disc" in x and x.A1_truth_disc.notna().any():
        r.update(truth_disc_A1=q(x.A1_truth_disc), truth_disc_A2=q(x.A2_truth_disc), truth_ties=q(x.A1_truth_ties))
    rows.append(r)
s = pd.DataFrame(rows)
s.to_csv(f"{HERE}/out/p3_{tag}_summary.csv", index=False)
pd.set_option("display.width", 400); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
for cols in (["law", "cond", "n_coh", "x_rs", "x_disc", "rep_rs_A1", "rep_rs_A2", "cr12", "cr21", "n_joint"],
             ["law", "cond", "sb_A1", "sb_A2", "sw_A1", "sw_A2", "R_A1", "R_A2", "shift_A1", "shift_A2"],
             ["law", "cond", "med_A1", "med_A2", "truth_sd", "sp_truth_A1", "sp_truth_A2", "resolved_A1", "resolved_A2"],
             ["law", "cond", "tied_resolved_A1", "tied_resolved_A2", "both_resolved", "both_resolved_rev",
              "n_band_rep", "n_band_x", "n_band_cr", "n_band_R"] + (["truth_disc_A1", "truth_disc_A2", "truth_ties"] if "truth_disc_A1" in s else [])):
    print(s[cols].to_string(index=False)); print()
