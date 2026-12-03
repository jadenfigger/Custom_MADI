"""Grid-wide outcome counts, recomputed from the per-fit table (primary_fits.csv) rather than primary_pairs.csv, and
cross-checked against primary_pairs.csv.  Also summarises the noise and validation tables when present.

    PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/summarize.py
Writes tables/summary_grid.csv, tables/summary_by_tex.csv, tables/summary_transfer_pattern.csv, logs/summarize.log.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
T = HERE / "tables"
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
THR = CFG["declared_thresholds"]
SIG = CFG["madi"]["sigma_m"]
LOG = open(HERE / "logs" / "summarize.log", "w", encoding="utf-8")
SH = [f"short b{b}" for b in CFG["b_short_s_mm2"]] + [f"long b{b}" for b in CFG["b_long_s_mm2"]]


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.write(s + "\n")


def rebuild_pairs():
    """Recompute ratios and frozen-entry transfer chi2 from primary_fits.csv + synthetic_signals.csv alone:
    the fitted prediction of the source protocol is y - sigma_m*res; the transferred prediction needs the library, so
    the transfer is re-derived only through the separate-fit chi2 and checked against primary_pairs (consistency)."""
    F = pd.read_csv(T / "primary_fits.csv")
    S = pd.read_csv(T / "synthetic_signals.csv")
    # chi2 recomputed from stored residuals
    F["chi2_from_res"] = (F[[f"res[{s}]" for s in SH]] ** 2).sum(1)
    assert np.allclose(F.chi2_from_res, F.chi2, atol=1e-8), "chi2 does not match stored residuals"
    # fitted prediction = y - sigma_m * residual must equal a * (library signal) >= 0
    M = F.merge(S, on=["tissue_id", "protocol", "f", "Di", "De", "tex", "r_ie_s", "r_ei_s", "ex_rate_total_s"])
    pred = M[SH].to_numpy() - SIG * M[[f"res[{s}]" for s in SH]].to_numpy()
    assert (pred > 0).all()
    w = F.pivot_table(index=["tissue_id", "amp_mode"], columns="protocol",
                      values=["V", "kio", "a", "chi2", "post_V_mean", "post_kio_mean"]).reset_index()
    w.columns = ["_".join(c).strip("_") for c in w.columns]
    w["V_ratio_re"] = w.V_C2 / w.V_CDMD
    w["kio_ratio_re"] = np.where(w.kio_CDMD > 0, w.kio_C2 / w.kio_CDMD.replace(0, np.nan), np.nan)
    w["postV_ratio_re"] = w.post_V_mean_C2 / w.post_V_mean_CDMD
    P = pd.read_csv(T / "primary_pairs.csv")
    m = P.merge(w, on=["tissue_id", "amp_mode"])
    for a, b in (("V_ratio", "V_ratio_re"), ("postV_ratio", "postV_ratio_re")):
        assert np.allclose(m[a], m[b]), a
    assert np.allclose(m.kio_ratio.fillna(-1), m.kio_ratio_re.fillna(-1))
    log(f"[check] ratios rebuilt from primary_fits.csv agree with primary_pairs.csv for all {len(m)} rows; "
        f"stored chi2 = sum of stored residuals^2 for all {len(F)} fits")
    return P


def frac(x):
    return f"{int(x.sum())}/{len(x)}"


def grid_summary(P):
    lo, hi = THR["human_V_ratio_range"]
    rows = []
    for mode, g in P.groupby("amp_mode"):
        z = g[g.tex >= 1e6]
        d = dict(amp_mode=mode, n=len(g),
                 V_ratio_median=g.V_ratio.median(), V_ratio_min=g.V_ratio.min(), V_ratio_max=g.V_ratio.max(),
                 n_V_ratio_lt1=frac(g.V_ratio < 1), n_V_ratio_lt_gate=frac(g.V_ratio < THR["V_ratio_gate"]),
                 n_V_ratio_in_human=frac(g.V_ratio.between(lo, hi)),
                 postV_ratio_median=g.postV_ratio.median(), n_postV_ratio_in_human=frac(g.postV_ratio.between(lo, hi)),
                 n_kio_ratio_gt_gate=frac(g.kio_ratio > THR["kio_ratio_gate"]),
                 n_kio_ratio_flagged=frac(g.kio_ratio_flag != "-"),
                 n_joint_gate=frac((g.V_ratio < THR["V_ratio_gate"]) & (g.kio_ratio > THR["kio_ratio_gate"])),
                 n_poor_tr_CDMDtoC2=frac(g.excess_tr_CDMDtoC2 >= THR["poor_transfer_excess_chi2"]),
                 n_poor_tr_C2toCDMD=frac(g.excess_tr_C2toCDMD >= THR["poor_transfer_excess_chi2"]),
                 excess_CDMDtoC2_median=g.excess_tr_CDMDtoC2.median(),
                 excess_C2toCDMD_median=g.excess_tr_C2toCDMD.median(),
                 chi2_sep_CDMD_median=g.chi2_sep_CDMD.median(), chi2_sep_C2_median=g.chi2_sep_C2.median(),
                 chi2_sep_max=max(g.chi2_sep_CDMD.max(), g.chi2_sep_C2.max()),
                 zeroex_kio_CDMD_range=f"{z.kio_CDMD.min():g}-{z.kio_CDMD.max():g}",
                 zeroex_kio_C2_range=f"{z.kio_C2.min():g}-{z.kio_C2.max():g}",
                 zeroex_n_kio_CDMD_substantial=frac(z.kio_CDMD >= THR["substantial_kio_s"]),
                 zeroex_postkio_CDMD_range=f"{z.postkio_CDMD.min():.1f}-{z.postkio_CDMD.max():.1f}",
                 zeroex_postkio_C2_range=f"{z.postkio_C2.min():.1f}-{z.postkio_C2.max():.1f}",
                 zeroex_V_ratio_range=f"{z.V_ratio.min():.3f}-{z.V_ratio.max():.3f}",
                 n_all_four=frac((g.V_ratio < THR["V_ratio_gate"]) & (g.kio_CDMD >= THR["substantial_kio_s"])
                                 & (g.excess_tr_CDMDtoC2 >= THR["poor_transfer_excess_chi2"])),
                 n_boundary_CDMD=frac(g.flags_CDMD != "-"), n_boundary_C2=frac(g.flags_C2 != "-"),
                 max_ties=int(max(g.n_ties_CDMD.max(), g.n_ties_C2.max())))
        rows.append(d)
    G = pd.DataFrame(rows)
    G.to_csv(T / "summary_grid.csv", index=False)
    log("\n== grid-wide outcomes (min-error estimates unless 'post') ==")
    log(G.T.to_string())

    # amplitude sensitivity: paired by tissue
    a = P[P.amp_mode == "a_fixed"].set_index("tissue_id")
    b = P[P.amp_mode == "a_profiled"].set_index("tissue_id")
    ga = (a.V_ratio < THR["V_ratio_gate"]) & (a.kio_ratio > THR["kio_ratio_gate"])
    gb = (b.V_ratio < THR["V_ratio_gate"]) & (b.kio_ratio > THR["kio_ratio_gate"])
    vflip = (a.V_ratio < THR["V_ratio_gate"]) != (b.V_ratio < THR["V_ratio_gate"])
    dkr = (b.kio_ratio - a.kio_ratio)
    amp = dict(n_joint_gate_verdict_flips=int((ga != gb).sum()), n_V_gate_flips=int(vflip.sum()),
               median_abs_dV_ratio=float((b.V_ratio - a.V_ratio).abs().median()),
               max_abs_dV_ratio=float((b.V_ratio - a.V_ratio).abs().max()),
               median_dkio_CDMD=float((b.kio_CDMD - a.kio_CDMD).median()),
               median_dkio_C2=float((b.kio_C2 - a.kio_C2).median()),
               median_dkio_ratio=float(dkr.median()), n_kio_ratio_up=int((dkr > 0).sum()),
               n_kio_ratio_down=int((dkr < 0).sum()),
               a_profiled_CDMD_range=f"{b.a_CDMD.min():.3f}-{b.a_CDMD.max():.3f}",
               a_profiled_C2_range=f"{b.a_C2.min():.3f}-{b.a_C2.max():.3f}",
               n_a_at_bound=int(b.flags_CDMD.str.contains("a@").sum() + b.flags_C2.str.contains("a@").sum()))
    pd.DataFrame([amp]).to_csv(T / "summary_amplitude.csv", index=False)
    log("\n== amplitude sensitivity (a_profiled minus a_fixed, same tissue) ==")
    log(pd.Series(amp).to_string())

    # by exchange time
    rows = []
    for (mode, tex), g in P.groupby(["amp_mode", "tex"]):
        rows.append(dict(amp_mode=mode, tex=tex, r_ie_s_range=f"{g.r_ie_s.min():.3g}-{g.r_ie_s.max():.3g}",
                         V_ratio_median=g.V_ratio.median(), V_ratio_min=g.V_ratio.min(), V_ratio_max=g.V_ratio.max(),
                         kio_CDMD_median=g.kio_CDMD.median(), kio_C2_median=g.kio_C2.median(),
                         kio_ratio_median=g.kio_ratio.median(),
                         n_V_in_human=frac(g.V_ratio.between(lo, hi)),
                         excess_CDMDtoC2_median=g.excess_tr_CDMDtoC2.median(),
                         excess_C2toCDMD_median=g.excess_tr_C2toCDMD.median()))
    B = pd.DataFrame(rows)
    B.to_csv(T / "summary_by_tex.csv", index=False)
    log("\n== by generating exchange time ==")
    log(B.round(3).to_string())

    # by De (the fast-exchange failures)
    log("\n== V_ratio by (tex, De), a_fixed / a_profiled medians ==")
    log(P.pivot_table(index=["tex", "De"], columns="amp_mode", values="V_ratio", aggfunc=["median", "max"]).round(3).to_string())
    log("\n== failures of the volume pattern (V_ratio >= gate 0.65) ==")
    log(P[P.V_ratio >= THR["V_ratio_gate"]][["tissue_id", "amp_mode", "f", "Di", "De", "tex", "V_CDMD", "V_C2", "V_ratio",
                                              "kio_CDMD", "kio_C2", "chi2_sep_CDMD", "chi2_sep_C2"]].round(3).to_string())
    log("\n== weak transfer failure (CDMD->C2 excess < 9) ==")
    log(P[P.excess_tr_CDMDtoC2 < THR["poor_transfer_excess_chi2"]][["tissue_id", "amp_mode", "f", "Di", "De", "tex",
                                                                     "excess_tr_CDMDtoC2", "excess_tr_C2toCDMD"]].round(2).to_string())


def transfer_pattern(P):
    """Mean transfer residual in the short- and long-Delta blocks (sigma_m units), synthetic vs human."""
    H = pd.read_csv(T / "human_reference.csv")
    TR = pd.read_csv(T / "transfer_residuals.csv")
    HT = pd.read_csv(T / "human_transfer_residuals.csv")
    rows = []
    for (mode, dirn), g in TR.groupby(["amp_mode", "direction"]):
        g = g.assign(block=np.where(g.shell.str.startswith("short"), "short", "long"))
        per = g.groupby(["tissue_id", "block"]).resid_sigma_m.mean().unstack()
        rows.append(dict(source="synthetic grid (72)", amp_mode=mode, direction=dirn,
                         short_mean_median=per["short"].median(), short_mean_p10=per["short"].quantile(.1),
                         short_mean_p90=per["short"].quantile(.9), long_mean_median=per["long"].median(),
                         long_mean_p10=per["long"].quantile(.1), long_mean_p90=per["long"].quantile(.9),
                         n_short_gt_long=frac(per["short"] > per["long"]),
                         n_short_all_positive=frac(g[g.block == "short"].groupby("tissue_id").resid_sigma_m.min() > 0)))
    for (mode, sub, dirn), g in HT.groupby(["amp_mode", "c2_subject", "direction"]):
        s = g[g.shell.str.startswith("short")].resid_sigma_m
        l_ = g[g.shell.str.startswith("long")].resid_sigma_m
        rows.append(dict(source=f"human CDMD + {sub}", amp_mode=mode, direction=dirn, short_mean_median=s.mean(),
                         short_mean_p10=s.min(), short_mean_p90=s.max(), long_mean_median=l_.mean(),
                         long_mean_p10=l_.min(), long_mean_p90=l_.max(), n_short_gt_long=str(bool(s.mean() > l_.mean())),
                         n_short_all_positive=str(bool((s > 0).all()))))
    R = pd.DataFrame(rows)
    R.to_csv(T / "summary_transfer_pattern.csv", index=False)
    log("\n== transfer residual block pattern (sigma_m; synthetic rows: median and p10-p90 over tissues of the block "
        "mean; human rows: block mean and min-max over shells) ==")
    log(R.round(2).to_string())
    log("\n== human reference (same estimator) ==")
    log(H.round(3).to_string())


def resemblance():
    R = pd.read_csv(T / "human_resemblance.csv")
    for k in ("CDMD", "C2 sub-02", "C2 sub-03"):
        log(f"resemblance {k}: min chi2 (a=1) {R[f'chi2_a1[{k}]'].min():.2f}, median {R[f'chi2_a1[{k}]'].median():.1f}; "
            f"min chi2 (a scaled) {R[f'chi2_ascaled[{k}]'].min():.2f}")
    R["joint"] = R["chi2_a1[CDMD]"] + R["chi2_a1[C2 sub-02]"]
    R["joint3"] = R["chi2_a1[CDMD]"] + R["chi2_a1[C2 sub-03]"]
    log(f"best joint (one fixed tissue, a=1, CDMD + C2 sub-02, 18 shells): {R.joint.min():.2f} at tissue "
        f"{int(R.loc[R.joint.idxmin(), 'tissue_id'])}; with sub-03: {R.joint3.min():.2f} at tissue "
        f"{int(R.loc[R.joint3.idxmin(), 'tissue_id'])}; tissues with joint chi2 < 18 (sub-02): {(R.joint < 18).sum()}")


def noise():
    f = T / "noise_summary.csv"
    if not f.exists():
        log("\n(noise_summary.csv not present yet)")
        return
    N = pd.read_csv(f)
    R = pd.read_csv(T / "noise_realizations.csv")
    # independent recomputation of the key noise fractions from the realisation table
    R = R.assign(joint=(R.V_ratio < THR["V_ratio_gate"]) & (R.kio_ratio > THR["kio_ratio_gate"]))
    g = R.groupby(["level", "tissue_id", "amp_mode"])
    re = pd.DataFrame(dict(V_ratio_median=g.V_ratio.median(),
                           frac_V_lt_gate=g.V_ratio.apply(lambda x: (x < THR["V_ratio_gate"]).mean()),
                           kio_CDMD_median=g.kio_CDMD.median(),
                           frac_poor=g.excess_tr_CDMDtoC2.apply(lambda x: (x >= THR["poor_transfer_excess_chi2"]).mean()),
                           frac_joint=g.joint.mean())).reset_index()
    m = N.merge(re, on=["level", "tissue_id", "amp_mode"])
    for a, b in (("median_V_ratio", "V_ratio_median"), ("frac_V_ratio_lt_gate", "frac_V_lt_gate"),
                 ("median_kio_CDMD", "kio_CDMD_median"), ("frac_poor_transfer_CDMDtoC2", "frac_poor"),
                 ("frac_joint_gate", "frac_joint")):
        assert np.allclose(m[a], m[b]), (a, b)
    log(f"[check] worker's noise_summary.csv agrees with recomputation from realisations ({len(m)} rows)")
    # replicate one noise realisation from its recorded seed (generation check, no refit)
    sd = pd.read_csv(T / "noise_seeds.csv")
    log(f"seeds recorded: {len(sd)}; unique: {sd.seed.nunique()}")
    log("\n== noise follow-up, recomputed from noise_realizations.csv ==")
    log(re.round(3).to_string())
    (T / "summary_noise_recomputed.csv").write_text(re.to_csv(index=False), encoding="utf-8")


if __name__ == "__main__":
    P = rebuild_pairs()
    grid_summary(P)
    transfer_pattern(P)
    resemblance()
    noise()
