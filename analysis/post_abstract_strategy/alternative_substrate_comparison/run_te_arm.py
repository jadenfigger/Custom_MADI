"""Echo-time / T2 arm: the same 72 soma-free tissues, now with compartment T2 and optional CSF, acquired at each
protocol's own TE (CDMD 77 ms, C2 53 ms) and normalised by b = 0 at that TE.  See config.json "te_arm".

    PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/run_te_arm.py
Writes tables/te_arm_pairs.csv, tables/te_arm_signals.csv, tables/te_arm_summary.csv, logs/run_te_arm.log.
Model (exact without exchange, approximate for finite tex):
    W_i = (1-phi) f e^{-TE/T2_i},  W_e = (1-phi)(1-f) e^{-TE/T2_e},  W_c = phi e^{-TE/T2_csf}
    f_eff = W_i/(W_i+W_e),  w = W_c/(W_i+W_e+W_c)
    y(b) = (1-w) SMEX(tex, Di, De, f_eff; protocol timing) + w exp(-b D_csf)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asc  # noqa: E402

LOG = open(asc.LOGS / "run_te_arm.log", "w", encoding="utf-8")
TA = asc.CFG["te_arm"]


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def weights(f, TE, s):
    wi = (1 - s["phi_csf"]) * f * np.exp(-TE / s["T2_i"])
    we = (1 - s["phi_csf"]) * (1 - f) * np.exp(-TE / s["T2_e"])
    wc = s["phi_csf"] * np.exp(-TE / s["T2_csf"])
    return wi / (wi + we), wc / (wi + we + wc)


def signal(t, p, s):
    f_eff, w = weights(t["f"], TA["TE_ms"][p], s)
    y = (1 - w) * asc.smex(t["tex"], t["Di"], t["De"], f_eff, p) + w * np.exp(-asc.B_ALL / 1000.0 * TA["D_csf_um2_ms"])
    return y, f_eff, w


def main():
    t0 = time.time()
    tissues = asc.tissue_grid()
    prim = pd.read_csv(asc.TABLES / "primary_pairs.csv")
    hum = pd.read_csv(asc.TABLES / "human_reference.csv")
    hd = (hum[hum.amp_mode == "a_profiled"].a_C2 - hum[hum.amp_mode == "a_profiled"].a_CDMD)
    log(f"TE arm. TE {TA['TE_ms']}; human profiled a_C2 - a_CDMD = {hd.min():.3f} to {hd.max():.3f}")
    rows, sig_rows = [], []
    for sname, s in TA["settings"].items():
        Y, meta = {}, {}
        for p in asc.PROTS:
            out = [signal(t, p, s) for t in tissues]
            Y[p] = np.stack([o[0] for o in out])
            meta[p] = [(o[1], o[2]) for o in out]
            for t, (y, fe, w) in zip(tissues, out):
                sig_rows.append({"setting": sname, "tissue_id": t["tissue_id"], "protocol": p, "f_eff": fe,
                                 "w_csf": w, **dict(zip(asc.SHELL_LABELS, y))})
        for mode, amp in asc.AMP_MODES.items():
            me = {p: asc.fit_min_error(Y[p], p, amp) for p in asc.PROTS}
            for k, t in enumerate(tissues):
                mc, m2 = me["CDMD"][k], me["C2"][k]
                d = {"setting": sname, **t, "amp_mode": mode,
                     "f_eff_CDMD": meta["CDMD"][k][0], "f_eff_C2": meta["C2"][k][0],
                     "w_csf_CDMD": meta["CDMD"][k][1], "w_csf_C2": meta["C2"][k][1],
                     "V_CDMD": mc["V"], "V_C2": m2["V"], "V_ratio": m2["V"] / mc["V"],
                     "kio_CDMD": mc["kio"], "kio_C2": m2["kio"],
                     "kio_ratio": asc.ratio(m2["kio"], mc["kio"], asc.THR["unstable_kio_denominator_s"])[0],
                     "a_CDMD": mc["a"], "a_C2": m2["a"], "a_diff_C2_minus_CDMD": m2["a"] - mc["a"],
                     "flags_CDMD": mc["flags"], "flags_C2": m2["flags"],
                     "chi2_sep_CDMD": mc["chi2"], "chi2_sep_C2": m2["chi2"]}
                for src, tgt, msrc in (("CDMD", "C2", mc), ("C2", "CDMD", m2)):
                    tr = asc.transfer(msrc["entry"], msrc["a"], Y[tgt][k], tgt)
                    d[f"excess_tr_{src}to{tgt}"] = tr["chi2"] - d[f"chi2_sep_{tgt}"]
                    d[f"mean_res_short_{src}to{tgt}"] = float(tr["resid"][:5].mean())
                    d[f"mean_res_long_{src}to{tgt}"] = float(tr["resid"][5:].mean())
                rows.append(d)
        log(f"  {sname} done ({time.time() - t0:.1f}s)")
    R = pd.DataFrame(rows)
    R.to_csv(asc.TABLES / "te_arm_pairs.csv", index=False)
    pd.DataFrame(sig_rows).to_csv(asc.TABLES / "te_arm_signals.csv", index=False)

    # control must reproduce the primary experiment exactly
    c = R[R.setting == "control_equal_T2"].merge(prim, on=["tissue_id", "amp_mode"], suffixes=("", "_prim"))
    for col in ("V_ratio", "kio_CDMD", "kio_C2", "a_CDMD", "a_C2"):
        assert np.allclose(c[col], c[col + "_prim"]), col
    log(f"[check] control_equal_T2 reproduces primary_pairs.csv on all {len(c)} rows")

    thr = TA["amplitude_asymmetry_threshold"]
    G = asc.THR
    summ = []
    for (sname, mode), g in R.groupby(["setting", "amp_mode"], sort=False):
        for lab, h in (("all 72", g), ("no exchange (18)", g[g.tex >= 1e6])):
            summ.append(dict(setting=sname, amp_mode=mode, subset=lab, n=len(h),
                             a_CDMD_median=h.a_CDMD.median(), a_C2_median=h.a_C2.median(),
                             a_diff_median=h.a_diff_C2_minus_CDMD.median(),
                             a_diff_min=h.a_diff_C2_minus_CDMD.min(), a_diff_max=h.a_diff_C2_minus_CDMD.max(),
                             n_a_diff_le_thr=int((h.a_diff_C2_minus_CDMD <= thr).sum()),
                             V_ratio_median=h.V_ratio.median(),
                             n_V_ratio_lt_gate=int((h.V_ratio < G["V_ratio_gate"]).sum()),
                             n_V_in_human=int(h.V_ratio.between(*G["human_V_ratio_range"]).sum()),
                             kio_CDMD_median=h.kio_CDMD.median(), kio_C2_median=h.kio_C2.median(),
                             n_kio_ratio_gt_gate=int((h.kio_ratio > G["kio_ratio_gate"]).sum()),
                             excess_CDMDtoC2_median=h.excess_tr_CDMDtoC2.median(),
                             short_res_CDMDtoC2_median=h.mean_res_short_CDMDtoC2.median(),
                             long_res_CDMDtoC2_median=h.mean_res_long_CDMDtoC2.median(),
                             f_eff_CDMD_median=h.f_eff_CDMD.median(), f_eff_C2_median=h.f_eff_C2.median(),
                             w_csf_CDMD_median=h.w_csf_CDMD.median(), w_csf_C2_median=h.w_csf_C2.median()))
    S = pd.DataFrame(summ)
    S.to_csv(asc.TABLES / "te_arm_summary.csv", index=False)
    pd.set_option("display.width", 250)
    log(S[S.amp_mode == "a_profiled"].round(3).T.to_string())
    exploratory(tissues)
    log(f"done in {time.time() - t0:.1f}s")


def exploratory(tissues):
    """POST HOC (added after the declared settings were seen): how extreme must compartment T2 be to reach the human
    amplitude asymmetry?  No-exchange tissues only (where the T2 weighting is exact), amplitude profiled."""
    rows = []
    for T2i, T2e in TA["exploratory_post_hoc_T2_pairs"]:
        s = dict(T2_i=float(T2i), T2_e=float(T2e), phi_csf=0.0, T2_csf=1500.0)
        for t in (t for t in tissues if t["tex"] >= 1e6):
            a = {p: asc.fit_min_error(signal(t, p, s)[0], p, asc.AMP)[0]["a"] for p in asc.PROTS}
            rows.append(dict(T2_i=T2i, T2_e=T2e, tissue_id=t["tissue_id"], a_CDMD=a["CDMD"], a_C2=a["C2"],
                             a_diff_C2_minus_CDMD=a["C2"] - a["CDMD"]))
    E = pd.DataFrame(rows)
    E.to_csv(asc.TABLES / "te_arm_exploratory_post_hoc.csv", index=False)
    log("POST HOC exploratory T2 extremes (no-exchange tissues, a profiled): a_C2 - a_CDMD")
    log(E.groupby(["T2_i", "T2_e"]).a_diff_C2_minus_CDMD.agg(["median", "min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
