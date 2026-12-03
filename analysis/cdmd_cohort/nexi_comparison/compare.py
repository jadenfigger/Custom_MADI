"""Compare MADI A8 k_io with NEXI/SMEX exchange estimates and the model-free Delta ratio.

Inputs: outputs/fits/<sub>_<ses>_real_smex/ (voxelwise, fit_nexi.py), outputs/regional_fits.csv (region-mean
fits), outputs/delta_ratio.csv, MADI A8 kio_mean maps.  Region masks/inclusion mask from ../scripts/common.py.

Outputs (outputs/, not overwritten unless --force): regional_voxelwise.csv (session x region medians of the
voxelwise maps), voxel_correlations.csv (within-region voxelwise Spearman/Pearson), comparison.md (all tables).

    python analysis/cdmd_cohort/nexi_comparison/compare.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
import delta_ratio as DR  # noqa: E402
from common import DERIV, REGION_PRETTY, REGIONS, get_geom, load_ras, md_table, wcv_pairs  # noqa: E402

OUTD = HERE / "outputs"
FITS = OUTD / "fits"
VMAPS = ["tex", "f", "Di", "De", "rex", "rie", "post_tex_geo", "post_f", "post_rex", "post_rie", "rss"]
SES01 = [(f"sub-{i:03d}", "ses-01") for i in range(1, 15)]
SES02 = [(f"sub-{i:03d}", "ses-02") for i in range(1, 8)]
VOX_REGIONS = ["cortical_GM", "cerebral_WM", "caudate", "putamen", "thalamus", "hippocampus"]
B_VOX = 4250       # matched b for the voxelwise Delta ratio (Delta 19 interpolated)


def fit_dir(sub, ses):
    return FITS / f"{sub}_{ses}_real_smex"


def session_tables(sub, ses):
    g = get_geom(sub, ses, "real")
    keep = g.keep
    reg = g.regid[keep]
    kio = load_ras(DERIV / f"madi-fits/{sub}/{ses}/A8_all_bayes_sigopt/kio_mean.nii.gz")[0][keep]
    m = {k: load_ras(fit_dir(sub, ses) / f"{k}.nii.gz")[0][keep] for k in VMAPS}
    data = DR.load(sub, ses, keep)
    with np.errstate(all="ignore"):
        adc = np.log(g.b0[keep] / g.s1500[keep]) / 1500.0 * 1e3       # um^2/ms, b = 0 and 1500 (Delta 19)
    with np.errstate(all="ignore"):
        S = {D: np.clip(data[D][1], 1e-6, None) for D in (19, 49)}
        ratio = DR.ratio_at(data, B_VOX, "pchip", S)
    rows, crow = [], []
    for k, rname in enumerate(REGIONS, start=1):
        sel = reg == k
        if sel.sum() < 20:
            continue
        r = dict(sub=sub, ses=ses, region=rname, n_vox=int(sel.sum()), kio=float(np.nanmedian(kio[sel])),
                 frac_tex_upper=float(np.mean(m["tex"][sel] >= 149.8)), frac_tex_lower=float(np.mean(m["tex"][sel] <= 1.002)),
                 vox_ratio4250=float(np.nanmedian(ratio[sel])))
        for kk in VMAPS:
            r[kk] = float(np.nanmedian(m[kk][sel]))
        rows.append(r)
        if rname in VOX_REGIONS:
            ok = sel & np.isfinite(kio) & np.isfinite(m["post_rie"]) & np.isfinite(ratio)
            ctrl = {"ratio4250": -ratio, "one_minus_f": 1 - m["f"], "post_one_minus_f": 1 - m["post_f"], "adc1500": adc}
            for est in ["post_rie", "post_rex", "rie", "rex", "ratio4250", "one_minus_f", "post_one_minus_f", "adc1500"]:
                x = ctrl[est][ok] if est in ctrl else m[est][ok]       # -ratio: larger = bigger long-Delta deficit
                crow.append(dict(sub=sub, ses=ses, region=rname, estimator=est, n=int(ok.sum()),
                                 spearman=float(spearmanr(kio[ok], x)[0]), pearson=float(pearsonr(kio[ok], x)[0])))
            # partial Spearman: k_io vs NEXI posterior 1/t_ex with posterior f regressed out (ranks)
            from scipy.stats import rankdata
            rk, rx, rf = (rankdata(v) for v in (kio[ok], m["post_rex"][ok], m["post_f"][ok]))
            res = lambda u: u - np.polyval(np.polyfit(rf, u, 1), rf)
            pr = float(np.corrcoef(res(rk), res(rx))[0, 1])
            crow.append(dict(sub=sub, ses=ses, region=rname, estimator="post_rex_partial_f", n=int(ok.sum()),
                             spearman=pr, pearson=np.nan))
            x, yv = m["post_rie"][ok], -ratio[ok]
            crow.append(dict(sub=sub, ses=ses, region=rname, estimator="NEXI_post_rie_vs_ratio", n=int(ok.sum()),
                             spearman=float(spearmanr(x, yv)[0]), pearson=float(pearsonr(x, yv)[0])))
    return rows, crow


def q(x):
    x = np.asarray(x, float)
    return f"{np.median(x):.3g} [{np.percentile(x, 25):.3g}, {np.percentile(x, 75):.3g}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    rv_f, vc_f, md_f = OUTD / "regional_voxelwise.csv", OUTD / "voxel_correlations.csv", OUTD / "comparison.md"
    if md_f.exists() and not a.force:
        print(f"[skip] {md_f} exists (use --force)")
        return
    sess = [s for s in SES01 + SES02 if (fit_dir(*s) / "summary.json").exists()]
    rows, crow = [], []
    for s in sess:
        r, c = session_tables(*s)
        rows += r
        crow += c
        print(f"{s[0]} {s[1]} done", flush=True)
    RV = pd.DataFrame(rows)
    VC = pd.DataFrame(crow)
    RV.to_csv(rv_f, index=False)
    VC.to_csv(vc_f, index=False)
    RF = pd.read_csv(OUTD / "regional_fits.csv")
    DRt = pd.read_csv(OUTD / "delta_ratio.csv")

    md = ["# MADI k_io vs NEXI/SMEX — comparison tables (generated by compare.py)", "",
          f"Voxelwise SMEX fits available for {len(sess)} sessions: " + ", ".join(f"{s}/{e}" for s, e in sess), ""]
    s01 = [s for s in sess if s[1] == "ses-01"]
    rv1 = RV[RV.ses == "ses-01"]
    rf1 = RF[(RF.ses == "ses-01") & (RF.variant == "smex")]
    dr1 = DRt[DRt.ses == "ses-01"]

    # ---- T1 regional cohort table
    md += ["## 1. Regional values, part-real ses-01 (median [IQR] over sessions)", "",
           "MADI k_io: median over voxels of A8 posterior-mean k_io.  NEXI region-mean fit: SMEX fitted to the "
           "region-averaged signal.  NEXI voxelwise: median over voxels of the grid-posterior mean (log-uniform t_ex "
           "prior) and of the NLS estimate.  Rates in s^-1: r_ex = 1/t_ex, r_ie = (1-f)/t_ex.  Ratio = S(Δ49)/S(Δ19) "
           "of the region-mean signal at b = 4250 (Δ19 interpolated).", ""]
    t1 = []
    for rname in REGIONS:
        a_ = rv1[rv1.region == rname]
        b_ = rf1[rf1.region == rname]
        c_ = dr1[(dr1.region == rname) & (dr1.b == 4250)]
        t1.append({"region": REGION_PRETTY[rname], "MADI k_io": q(a_.kio),
                   "regfit t_ex (ms)": q(b_.tex), "regfit f": q(b_.f), "regfit 1/t_ex": q(b_.rex),
                   "regfit r_ie": q(b_.rie), "regfit at 150 ms": f"{int(b_.tex_at_upper.sum())}/{len(b_)}",
                   "vox post 1/t_ex": q(a_.post_rex), "vox post r_ie": q(a_.post_rie),
                   "vox NLS t_ex (ms)": q(a_.tex), "vox frac t_ex=150": q(a_.frac_tex_upper),
                   "ratio b4250": q(c_.regmean)})
    md += [md_table(pd.DataFrame(t1)), ""]

    # ---- T2 ranking
    md += ["## 2. Regional ranking (9 regions)", "",
           "Spearman ρ between MADI k_io and each exchange measure across the 9 regions: on the cohort medians, and "
           "median [range] of the per-session ρ.  '1-ratio' = 1 - S(Δ49)/S(Δ19) at b = 4250.", ""]
    med = pd.DataFrame({"kio": rv1.groupby("region").kio.median(),
                        "regfit_rex": rf1.groupby("region").rex.median(),
                        "regfit_rie": rf1.groupby("region").rie.median(),
                        "vox_post_rex": rv1.groupby("region").post_rex.median(),
                        "vox_post_rie": rv1.groupby("region").post_rie.median(),
                        "one_minus_ratio": 1 - dr1[dr1.b == 4250].groupby("region").regmean.median()})
    t2 = []
    for col in med.columns[1:]:
        per = []
        for s, _ in s01:
            k = rv1[rv1["sub"] == s].set_index("region").kio
            if col.startswith("regfit"):
                v = rf1[rf1["sub"] == s].set_index("region")[col.split("_", 1)[1]]
            elif col.startswith("vox"):
                v = rv1[rv1["sub"] == s].set_index("region")[col.split("_", 1)[1]]
            else:
                v = 1 - dr1[(dr1["sub"] == s) & (dr1.b == 4250)].set_index("region").regmean
            j = k.index.intersection(v.index)
            per.append(spearmanr(k[j], v[j])[0])
        t2.append({"measure": col, "ρ cohort medians": f"{spearmanr(med.kio, med[col])[0]:.2f}",
                   "per-session ρ": f"{np.nanmedian(per):.2f} [{np.nanmin(per):.2f}, {np.nanmax(per):.2f}]"})
    md += [md_table(pd.DataFrame(t2)), "", "Cohort medians by region (sorted by MADI k_io):", "",
           md_table(med.sort_values("kio", ascending=False).reset_index().rename(columns={"index": "region"})), ""]
    rank = med.rank(ascending=False).sort_values("kio")
    md += ["Rank (1 = fastest exchange):", "", md_table(rank.reset_index().rename(columns={"index": "region"}),
                                                          floatfmt="{:.0f}"), ""]

    # ---- T3 GM > WM
    md += ["## 3. Cortical GM vs cerebral WM", ""]
    t3 = []
    for lab, df, col in [("MADI k_io", rv1, "kio"), ("regfit 1/t_ex", rf1, "rex"), ("regfit r_ie", rf1, "rie"),
                         ("vox post 1/t_ex", rv1, "post_rex"), ("vox post r_ie", rv1, "post_rie"),
                         ("1-ratio b4250", dr1[dr1.b == 4250].assign(x=lambda d: 1 - d.regmean), "x")]:
        gm = df[df.region == "cortical_GM"].set_index("sub")[col]
        wm = df[df.region == "cerebral_WM"].set_index("sub")[col]
        j = gm.index.intersection(wm.index)
        t3.append({"measure": lab, "GM > WM (sessions)": f"{int((gm[j] > wm[j]).sum())}/{len(j)}",
                   "GM/WM ratio": q(gm[j] / wm[j]) if (wm[j] > 0).all() else "n/a",
                   "GM": q(gm[j]), "WM": q(wm[j])})
    md += [md_table(pd.DataFrame(t3)), ""]

    # ---- T4 voxelwise correlations
    md += ["## 4. Voxelwise correlation with MADI k_io within regions (median [range] over sessions, ses-01)", "",
           "Spearman ρ (Pearson r in the CSV).  ratio4250 enters as -ratio, so positive ρ = higher k_io where the "
           "long-Δ signal deficit is larger.  Last column: NEXI post r_ie vs -ratio (how well NEXI itself tracks "
           "the model-free signature at voxel level).  Controls: 1-f (NLS), 1-f (posterior) and ADC(b0,b1500): if these "
           "correlate with k_io as strongly as the NEXI rates, the voxelwise agreement reflects neurite fraction / "
           "partial volume rather than exchange.  post_rex_partial_f: partial Spearman of k_io with posterior 1/t_ex, "
           "posterior f regressed out.", ""]
    vc1 = VC[VC.ses == "ses-01"]
    t4 = []
    for rname in VOX_REGIONS:
        row = {"region": REGION_PRETTY[rname]}
        for est in ["post_rie", "post_rex", "rie", "rex", "ratio4250", "one_minus_f", "post_one_minus_f", "adc1500",
                    "post_rex_partial_f", "NEXI_post_rie_vs_ratio"]:
            x = vc1[(vc1.region == rname) & (vc1.estimator == est)].spearman
            row[est] = f"{x.median():.2f} [{x.min():.2f}, {x.max():.2f}]" if len(x) else ""
        t4.append(row)
    md += [md_table(pd.DataFrame(t4)), ""]

    # ---- T5 inter-subject
    md += ["## 5. Inter-subject covariation (14 ses-01 sessions, per region)", "",
           "Pearson r across sessions between the regional MADI k_io median and the regional NEXI measure.", ""]
    t5 = []
    for rname in REGIONS:
        k = rv1[rv1.region == rname].set_index("sub").kio
        row = {"region": REGION_PRETTY[rname]}
        for lab, v in [("regfit 1/t_ex", rf1[rf1.region == rname].set_index("sub").rex),
                       ("vox post r_ie", rv1[rv1.region == rname].set_index("sub").post_rie),
                       ("1-ratio b4250", 1 - dr1[(dr1.region == rname) & (dr1.b == 4250)].set_index("sub").regmean)]:
            j = k.index.intersection(v.index)
            row[lab] = f"{pearsonr(k[j], v[j])[0]:.2f}" if len(j) >= 5 else ""
        t5.append(row)
    md += [md_table(pd.DataFrame(t5)), ""]

    # ---- T6 test-retest
    pairs = [f"sub-{i:03d}" for i in range(1, 8)]
    if any(s[1] == "ses-02" for s in sess):
        md += ["## 6. Test-retest (7 pairs): within-subject CV of regional values", ""]
        t6 = []
        for rname in REGIONS:
            row = {"region": REGION_PRETTY[rname]}
            for lab, df, col in [("MADI k_io", RV, "kio"), ("vox post r_ie", RV, "post_rie"),
                                 ("vox post 1/t_ex", RV, "post_rex"), ("regfit t_ex", RF[RF.variant == "smex"], "tex"),
                                 ("regfit 1/t_ex", RF[RF.variant == "smex"], "rex")]:
                d = df[(df.region == rname) & df["sub"].isin(pairs)].pivot_table(index="sub", columns="ses", values=col)
                d = d.dropna()
                row[lab] = f"{100 * wcv_pairs(d['ses-01'], d['ses-02']):.1f}% (n={len(d)})" if "ses-02" in d else ""
            t6.append(row)
        md += [md_table(pd.DataFrame(t6)), ""]

    # ---- T7 variants (region-mean fits)
    md += ["## 7. Region-mean fit variants (t_ex in ms, median over ses-01 sessions; sub-001 only for smex_lowb)", ""]
    piv = RF[RF.ses == "ses-01"].pivot_table(index="region", columns="variant", values="tex", aggfunc="median")
    md += [md_table(piv.reset_index(), floatfmt="{:.0f}"), "",
           "Di of the free-Di smex region-mean fits (median): " +
           ", ".join(f"{REGION_PRETTY[r]} {v:.2f}" for r, v in rf1.groupby("region").Di.median().items()), "",
           "Fraction of free-Di smex region-mean fits with Di at the 3.5 bound: "
           f"{np.mean(rf1.Di > 3.49):.2f}; with De > Di: {np.mean(rf1.De_gt_Di):.2f}", ""]
    md_f.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {md_f}")


if __name__ == "__main__":
    main()
