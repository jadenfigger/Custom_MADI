"""Noise follow-up: Gaussian noise realisations on six fixed tissues, CDMD and C2 signals, MADI fits and cross-protocol transfer.

Run from the repository root:
    PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/run_noise.py
Writes tables/noise_realizations.csv, tables/noise_summary.csv, tables/noise_seeds.csv and logs/run_noise.log.
See asc.py for conventions.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asc  # noqa: E402

asc.TABLES.mkdir(exist_ok=True)
asc.LOGS.mkdir(exist_ok=True)
LOG = open(asc.LOGS / "run_noise.log", "w", encoding="utf-8")

LEVELS = ["thermal", "illustrative_sigma_m"]          # li = 0, 1
SUMMARY_COLS = ["V_ratio", "kio_CDMD", "kio_C2", "kio_ratio", "postV_ratio",
                "excess_tr_CDMDtoC2", "excess_tr_C2toCDMD"]
NF_COLS = ["V_ratio", "kio_CDMD", "kio_C2", "kio_ratio", "excess_tr_CDMDtoC2"]


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def find_tissue(grid, f, Di, De, tex):
    hits = [g for g in grid if np.isclose(g["f"], f) and np.isclose(g["Di"], Di)
            and np.isclose(g["De"], De) and np.isclose(g["tex"], tex)]
    assert len(hits) == 1, (f, Di, De, tex, len(hits))
    return hits[0]


def simulate(cfg, t0):
    n = int(cfg["n_realizations"])
    grid = asc.tissue_grid()
    tissues = [(ti, find_tissue(grid, *x)) for ti, x in enumerate(cfg["tissues_f_Di_De_tex"])]
    seed_rows, rows = [], []
    for li, lev in enumerate(LEVELS):
        for ti, t in tissues:
            S = {p: asc.smex(t["tex"], t["Di"], t["De"], t["f"], p) for p in asc.PROTS}
            Y = {}
            for pi, p in enumerate(asc.PROTS):
                seed = int(cfg["base_seed"]) + 100000 * li + 1000 * ti + 10 * pi
                rng = np.random.default_rng(seed)
                sd = np.asarray(cfg["noise_levels"][lev][p], float)
                assert sd.shape == (9,), (lev, p, sd.shape)
                noise = rng.normal(size=(n, 9)) * sd[None, :]
                Y[p] = S[p][None, :] + noise
                seed_rows.append(dict(level=lev, tissue_id=t["tissue_id"], ti=ti, protocol=p, seed=seed))

            for mode, amp in asc.AMP_MODES.items():
                ME, BY = {}, {}
                for p in asc.PROTS:
                    ME[p] = asc.fit_min_error(Y[p], p, amp)
                    BY[p] = asc.bayes(Y[p], p, amp)
                for r in range(n):
                    mc, m2 = ME["CDMD"][r], ME["C2"][r]
                    bc, b2 = BY["CDMD"][r], BY["C2"][r]
                    kr, kflag = asc.ratio(m2["kio"], mc["kio"], asc.THR["unstable_kio_denominator_s"])
                    row = dict(level=lev, tissue_id=t["tissue_id"], f=t["f"], Di=t["Di"], De=t["De"], tex=t["tex"],
                               r_ie_s=t["r_ie_s"], amp_mode=mode, realization=r,
                               V_CDMD=mc["V"], V_C2=m2["V"], V_ratio=m2["V"] / mc["V"],
                               kio_CDMD=mc["kio"], kio_C2=m2["kio"], kio_ratio=kr, kio_ratio_flag=kflag,
                               a_CDMD=mc["a"], a_C2=m2["a"], vi_CDMD=mc["vi"], vi_C2=m2["vi"],
                               flags_CDMD=mc["flags"], flags_C2=m2["flags"],
                               chi2_sep_CDMD=mc["chi2"], chi2_sep_C2=m2["chi2"],
                               postV_CDMD=bc["post_V_mean"], postV_C2=b2["post_V_mean"],
                               postV_ratio=b2["post_V_mean"] / bc["post_V_mean"],
                               postkio_CDMD=bc["post_kio_mean"], postkio_C2=b2["post_kio_mean"])
                    for src, tgt in (("CDMD", "C2"), ("C2", "CDMD")):
                        msrc, mtgt = ME[src][r], ME[tgt][r]
                        tr = asc.transfer(msrc["entry"], msrc["a"], Y[tgt][r], tgt)
                        trc = asc.transfer(msrc["entry"], msrc["a"], S[tgt], tgt)
                        row[f"chi2_tr_{src}to{tgt}"] = tr["chi2"]
                        row[f"excess_tr_{src}to{tgt}"] = tr["chi2"] - mtgt["chi2"]
                        row[f"chi2_tr_clean_{src}to{tgt}"] = trc["chi2"]
                        row[f"mean_res_short_{src}to{tgt}"] = float(tr["resid"][:5].mean())
                        row[f"mean_res_long_{src}to{tgt}"] = float(tr["resid"][5:].mean())
                    rows.append(row)
            log(f"  {lev} tissue_id {t['tissue_id']} done ({time.time() - t0:.1f}s)")
    return pd.DataFrame(rows), pd.DataFrame(seed_rows)


def summarise(R, P):
    thr = asc.THR
    out = []
    for (lev, tid, mode), d in R.groupby(["level", "tissue_id", "amp_mode"], sort=False):
        rec = dict(level=lev, tissue_id=tid, amp_mode=mode, f=d["f"].iloc[0], Di=d["Di"].iloc[0],
                   De=d["De"].iloc[0], tex=d["tex"].iloc[0], n=len(d))
        for c in SUMMARY_COLS:
            x = d[c].dropna().to_numpy(float)
            rec[f"median_{c}"] = float(np.median(x)) if x.size else np.nan
            rec[f"p05_{c}"] = float(np.percentile(x, 5)) if x.size else np.nan
            rec[f"p95_{c}"] = float(np.percentile(x, 95)) if x.size else np.nan
        vr = d["V_ratio"]
        kr = d["kio_ratio"]
        rec["frac_V_ratio_lt_gate"] = float((vr < thr["V_ratio_gate"]).mean())
        lo, hi = thr["human_V_ratio_range"]
        rec["frac_V_ratio_in_human"] = float(vr.between(lo, hi, inclusive="both").mean())
        rec["frac_kio_CDMD_substantial"] = float((d["kio_CDMD"] >= thr["substantial_kio_s"]).mean())
        rec["frac_poor_transfer_CDMDtoC2"] = float((d["excess_tr_CDMDtoC2"] >= thr["poor_transfer_excess_chi2"]).mean())
        rec["frac_poor_transfer_C2toCDMD"] = float((d["excess_tr_C2toCDMD"] >= thr["poor_transfer_excess_chi2"]).mean())
        rec["frac_joint_gate"] = float(((vr < thr["V_ratio_gate"]) & (kr > thr["kio_ratio_gate"])).mean())
        rec["frac_kio_ratio_flagged"] = float((d["kio_ratio_flag"] != "-").mean())
        out.append(rec)
    S = pd.DataFrame(out)
    nf = P[["tissue_id", "amp_mode"] + NF_COLS].rename(columns={c: f"nf_{c}" for c in NF_COLS})
    S = S.merge(nf, on=["tissue_id", "amp_mode"], how="left", validate="many_to_one")
    assert S[[f"nf_{c}" for c in NF_COLS]].notna().all().all(), "noise-free merge incomplete"
    return S


def main():
    t0 = time.time()
    cfg = asc.CFG["noise_followup"]
    log("Alternative-substrate comparison, noise follow-up.  n =", cfg["n_realizations"],
        "| base_seed =", cfg["base_seed"], "| levels:", LEVELS)

    R, seeds = simulate(cfg, t0)
    seeds.to_csv(asc.TABLES / "noise_seeds.csv", index=False)
    R.to_csv(asc.TABLES / "noise_realizations.csv", index=False)
    log(f"wrote noise_seeds.csv ({len(seeds)} rows), noise_realizations.csv ({len(R)} rows)  ({time.time() - t0:.1f}s)")
    assert len(R) == 2 * 6 * 2 * int(cfg["n_realizations"]), len(R)

    P = pd.read_csv(asc.TABLES / "primary_pairs.csv")
    S = summarise(R, P)
    S.to_csv(asc.TABLES / "noise_summary.csv", index=False)
    log(f"wrote noise_summary.csv ({len(S)} rows)")

    log("summary (rounded):")
    log(S.round(3).to_string(index=False))
    log(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
