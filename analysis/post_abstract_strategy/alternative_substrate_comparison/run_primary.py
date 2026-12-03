"""Primary noise-free experiment: 72 fixed SMEX tissues -> CDMD and Connectome 2.0 (C2) signals -> MADI fits.

Run from the repository root:
    PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/run_primary.py
Writes tables/*.csv|json and logs/run_primary.log.  See asc.py for conventions.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asc  # noqa: E402

asc.TABLES.mkdir(exist_ok=True)
asc.LOGS.mkdir(exist_ok=True)
LOG = open(asc.LOGS / "run_primary.log", "w", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def fit_block(Y, p, mode):
    amp = asc.AMP_MODES[mode]
    me = asc.fit_min_error(Y, p, amp)
    by = asc.bayes(Y, p, amp)
    return me, by


def flat_fit(me, by, prefix=""):
    d = {k: v for k, v in me.items() if k not in ("resid",)}
    for lab, r in zip(asc.SHELL_LABELS, me["resid"]):
        d[f"res[{lab}]"] = r
    d.update(by)
    return {prefix + k: v for k, v in d.items()}


def main():
    t0 = time.time()
    log("Alternative-substrate comparison, primary experiment.  sigma_m =", asc.SIG, "| amplitude interval", asc.AMP)
    chk = asc.library_checks()
    (asc.TABLES / "library_checks.json").write_text(json.dumps(chk, indent=1), encoding="utf-8")
    log("library checks:", json.dumps(chk))
    assert all(v for k, v in chk.items() if k.startswith("identical_")), "libraries do not correspond"

    tissues = asc.tissue_grid()
    T = pd.DataFrame(tissues)
    S = {p: np.stack([asc.smex(t["tex"], t["Di"], t["De"], t["f"], p) for t in tissues]) for p in asc.PROTS}
    rows = []
    for p in asc.PROTS:
        for t, s in zip(tissues, S[p]):
            rows.append({**t, "protocol": p, **dict(zip(asc.SHELL_LABELS, s))})
    pd.DataFrame(rows).to_csv(asc.TABLES / "synthetic_signals.csv", index=False)
    log(f"generated {len(tissues)} tissues x {len(asc.PROTS)} protocols  ({time.time() - t0:.1f}s)")

    # zero-exchange limit check (tex = 1e6 ms) against the analytical stick + Gaussian signal
    zc = []
    for p in asc.PROTS:
        for t, s in zip(tissues, S[p]):
            if t["tex"] >= 1e6:
                ref = asc.no_exchange_limit(t["Di"], t["De"], t["f"], asc.B_ALL)
                zc.append(dict(protocol=p, tissue_id=t["tissue_id"], f=t["f"], Di=t["Di"], De=t["De"],
                               max_abs_diff=float(np.abs(s - ref).max()),
                               max_abs_diff_sigma_m=float(np.abs(s - ref).max() / asc.SIG)))
    zc = pd.DataFrame(zc)
    zc.to_csv(asc.TABLES / "zero_exchange_check.csv", index=False)
    log(f"tex=1e6 vs analytical no-exchange limit: max |diff| = {zc.max_abs_diff.max():.2e} "
        f"({zc.max_abs_diff_sigma_m.max():.2e} sigma_m)")

    # ---------------- fits
    fits, pairs, tres = [], [], []
    FIT = {}
    for mode in asc.AMP_MODES:
        for p in asc.PROTS:
            me, by = fit_block(S[p], p, mode)
            FIT[(mode, p)] = (me, by)
            for t, m, b in zip(tissues, me, by):
                fits.append({**t, "protocol": p, "amp_mode": mode, **flat_fit(m, b)})
        log(f"fitted {mode} ({time.time() - t0:.1f}s)")

        for k, t in enumerate(tissues):
            mc, bc = FIT[(mode, "CDMD")][0][k], FIT[(mode, "CDMD")][1][k]
            m2, b2 = FIT[(mode, "C2")][0][k], FIT[(mode, "C2")][1][k]
            vr, _ = asc.ratio(m2["V"], mc["V"])
            kr, kflag = asc.ratio(m2["kio"], mc["kio"], asc.THR["unstable_kio_denominator_s"])
            pvr, _ = asc.ratio(b2["post_V_mean"], bc["post_V_mean"])
            pkr, pkflag = asc.ratio(b2["post_kio_mean"], bc["post_kio_mean"], asc.THR["unstable_kio_denominator_s"])
            d = {**t, "amp_mode": mode,
                 "V_CDMD": mc["V"], "V_C2": m2["V"], "V_ratio": vr,
                 "kio_CDMD": mc["kio"], "kio_C2": m2["kio"], "kio_ratio": kr, "kio_ratio_flag": kflag,
                 "vi_CDMD": mc["vi"], "vi_C2": m2["vi"], "rho_CDMD": mc["rho"], "rho_C2": m2["rho"],
                 "a_CDMD": mc["a"], "a_C2": m2["a"], "flags_CDMD": mc["flags"], "flags_C2": m2["flags"],
                 "n_ties_CDMD": mc["n_ties"], "n_ties_C2": m2["n_ties"],
                 "V_near_lo_CDMD": mc["V_near_lo"], "V_near_hi_CDMD": mc["V_near_hi"],
                 "V_near_lo_C2": m2["V_near_lo"], "V_near_hi_C2": m2["V_near_hi"],
                 "postV_CDMD": bc["post_V_mean"], "postV_C2": b2["post_V_mean"], "postV_ratio": pvr,
                 "postkio_CDMD": bc["post_kio_mean"], "postkio_C2": b2["post_kio_mean"], "postkio_ratio": pkr,
                 "postkio_ratio_flag": pkflag,
                 "chi2_sep_CDMD": mc["chi2"], "chi2_sep_C2": m2["chi2"]}
            for src, tgt, msrc in (("CDMD", "C2", mc), ("C2", "CDMD", m2)):
                tr = asc.transfer(msrc["entry"], msrc["a"], S[tgt][k], tgt)
                ta = asc.transfer(msrc["entry"], msrc["a"], S[tgt][k], tgt, amp_adjust=asc.AMP)
                sep = d[f"chi2_sep_{tgt}"]
                d.update({f"chi2_tr_{src}to{tgt}": tr["chi2"], f"excess_tr_{src}to{tgt}": tr["chi2"] - sep,
                          f"chi2_tr_{src}to{tgt}_tgtamp": ta["chi2"], f"a_tr_{src}to{tgt}_tgtamp": ta["a"],
                          f"mean_res_short_{src}to{tgt}": float(tr["resid"][:5].mean()),
                          f"mean_res_long_{src}to{tgt}": float(tr["resid"][5:].mean())})
                for lab, r, rt in zip(asc.SHELL_LABELS, tr["resid"], ta["resid"]):
                    tres.append(dict(tissue_id=t["tissue_id"], amp_mode=mode, direction=f"{src}->{tgt}", shell=lab,
                                     resid_sigma_m=r, resid_sigma_m_tgtamp=rt))
            pairs.append(d)

    F = pd.DataFrame(fits)
    P = pd.DataFrame(pairs)
    F.to_csv(asc.TABLES / "primary_fits.csv", index=False)
    P.to_csv(asc.TABLES / "primary_pairs.csv", index=False)
    pd.DataFrame(tres).to_csv(asc.TABLES / "transfer_residuals.csv", index=False)
    log(f"wrote primary_fits.csv ({len(F)}), primary_pairs.csv ({len(P)}), transfer_residuals.csv ({len(tres)})")

    human(S, tissues, t0)
    log(f"done in {time.time() - t0:.1f}s")


def human(S, tissues, t0):
    """Same estimator on the archived human class-median signals (window test), plus synthetic-human resemblance."""
    hr = asc.CFG["human_reference"]
    H = pd.read_csv(asc.REPO / hr["signals_csv"], index_col=0)
    idx = [f"b{int(b)} short" for b in asc.B_SHORT] + [f"b{int(b)} long" for b in asc.B_LONG]
    assert list(H.index) == idx
    cols = hr["columns"]
    Y = {k: H[c].to_numpy(float) for k, c in cols.items()}
    rows, tres = [], []
    for mode in asc.AMP_MODES:
        amp = asc.AMP_MODES[mode]
        fc = asc.fit_min_error(Y["CDMD"], "CDMD", amp)[0]
        bc = asc.bayes(Y["CDMD"], "CDMD", amp)[0]
        for sub in ("C2 sub-02", "C2 sub-03"):
            f2 = asc.fit_min_error(Y[sub], "C2", amp)[0]
            b2 = asc.bayes(Y[sub], "C2", amp)[0]
            d = dict(amp_mode=mode, c2_subject=sub, V_CDMD=fc["V"], V_C2=f2["V"], V_ratio=f2["V"] / fc["V"],
                     kio_CDMD=fc["kio"], kio_C2=f2["kio"], kio_ratio=asc.ratio(f2["kio"], fc["kio"])[0],
                     a_CDMD=fc["a"], a_C2=f2["a"], vi_CDMD=fc["vi"], vi_C2=f2["vi"],
                     chi2_sep_CDMD=fc["chi2"], chi2_sep_C2=f2["chi2"],
                     postV_CDMD=bc["post_V_mean"], postV_C2=b2["post_V_mean"],
                     postV_ratio=b2["post_V_mean"] / bc["post_V_mean"],
                     postkio_CDMD=bc["post_kio_mean"], postkio_C2=b2["post_kio_mean"])
            for own, fo in (("CDMD own fit", fc), ("C2 own fit", f2)):
                for lab, r in zip(asc.SHELL_LABELS, fo["resid"]):
                    tres.append(dict(amp_mode=mode, c2_subject=sub, direction=own, shell=lab, resid_sigma_m=r))
            for src, tgt, msrc, ytgt in (("CDMD", "C2", fc, Y[sub]), ("C2", "CDMD", f2, Y["CDMD"])):
                tr = asc.transfer(msrc["entry"], msrc["a"], ytgt, tgt)
                d[f"chi2_tr_{src}to{tgt}"] = tr["chi2"]
                d[f"excess_tr_{src}to{tgt}"] = tr["chi2"] - d[f"chi2_sep_{tgt}"]
                d[f"mean_res_short_{src}to{tgt}"] = float(tr["resid"][:5].mean())
                d[f"mean_res_long_{src}to{tgt}"] = float(tr["resid"][5:].mean())
                for lab, r in zip(asc.SHELL_LABELS, tr["resid"]):
                    tres.append(dict(amp_mode=mode, c2_subject=sub, direction=f"{src}->{tgt}", shell=lab, resid_sigma_m=r))
            rows.append(d)
    Hd = pd.DataFrame(rows)
    Hd.to_csv(asc.TABLES / "human_reference.csv", index=False)
    pd.DataFrame(tres).to_csv(asc.TABLES / "human_transfer_residuals.csv", index=False)
    log("human reference (same estimator, archived class-median signals):")
    log(Hd[["amp_mode", "c2_subject", "V_CDMD", "V_C2", "V_ratio", "kio_CDMD", "kio_C2", "kio_ratio", "chi2_sep_CDMD",
            "chi2_sep_C2", "chi2_tr_CDMDtoC2", "chi2_tr_C2toCDMD"]].round(3).to_string())

    # resemblance: distance of each synthetic tissue's signals to the human signals (sigma_m units)
    res = []
    for k, t in enumerate(tissues):
        d = dict(tissue_id=t["tissue_id"], f=t["f"], Di=t["Di"], De=t["De"], tex=t["tex"])
        for key, p in (("CDMD", "CDMD"), ("C2 sub-02", "C2"), ("C2 sub-03", "C2")):
            s, y = S[p][k], Y[key]
            a = float(np.clip(y @ s / (s @ s), *asc.AMP))
            d[f"chi2_a1[{key}]"] = float(((y - s) / asc.SIG) @ ((y - s) / asc.SIG))
            d[f"chi2_ascaled[{key}]"] = float(((y - a * s) / asc.SIG) @ ((y - a * s) / asc.SIG))
            d[f"a[{key}]"] = a
        res.append(d)
    R = pd.DataFrame(res)
    R.to_csv(asc.TABLES / "human_resemblance.csv", index=False)
    log("closest synthetic tissues to the human signals (amplitude 1, chi2 in sigma_m units, CDMD + C2 sub-02):")
    R["joint_a1_sub02"] = R["chi2_a1[CDMD]"] + R["chi2_a1[C2 sub-02]"]
    log(R.sort_values("joint_a1_sub02").head(5).round(2).to_string())
    log(f"human block ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
