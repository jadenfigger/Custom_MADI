"""Summary tables, decision-branch evaluation and figures for Phase 1 (original + amendment A1).

Writes results/report/*.csv, results/report/branches.json and figures/*.png|pdf.
Original and amended results are kept in separate columns ("set" = original | amendment).
"""
from __future__ import annotations

import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as c
import s02_panel as P
import s03_expA as A
import s05_noisy as N

RES = c.RESULTS
REP = RES / "report"
FIG = c.WORK / "figures"
AM = RES / "amendment"
STEP = list(A.STEP_STRATA)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "figure.dpi": 150,
                     "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False})
MAIN = ["A1", "A3", "SIX", "DC", "MATCH"]
REPLAY = ["A2", "A4"]


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def selection():
    s = json.loads((RES / "noisy" / "selection.json").read_text())
    names = dict(information=s["information_triplet"]["protocol"], practical=s["practical_triplet"]["protocol"],
                 conventional=s["conventional_triplet"]["protocol"])
    return s, names


def amended_names():
    return {p.name: al for p, al in c.amended_protocols(c._selected_triplets())}


# ----------------------------------------------------------------------------- loaders
def expA_strata():
    a = pd.read_csv(RES / "expA" / "strata_scan.csv"); a["set"] = "original"
    b = [pd.read_csv(f) for f in glob.glob(str(AM / "expA" / "*" / "strata_scan_*.csv"))]
    if b:
        b = pd.concat(b); b["set"] = "amendment"; a = pd.concat([a, b])
    return a[a.operating_point == "60->70"]


def ceilings():
    a = pd.read_csv(RES / "expA" / "ceilings_thermal.csv"); a["set"] = "original"
    s = pd.read_csv(RES / "expA" / "ceilings_sensitivity_main.csv"); s["set"] = "original"
    b = [pd.read_csv(f) for f in glob.glob(str(AM / "expA" / "*" / "ceilings_*.csv"))]
    out = pd.concat([a, s] + ([pd.concat(b).assign(set="amendment")] if b else []))
    return out.drop_duplicates(["step_stratum", "null_stratum", "r", "protocol", "scenario", "rows"])


def noisy():
    out = []
    for d, tag in ((RES / "noisy", "original"), (AM / "noisy", "amendment")):
        f = d / "noisy_strata.csv"
        if f.exists():
            x = pd.read_csv(f); x["set"] = tag; out.append(x)
    return pd.concat(out) if out else None


def noisy_meta():
    out = []
    for d, tag in ((RES / "noisy", "original"), (AM / "noisy", "amendment")):
        f = d / "noisy_meta.csv"
        if f.exists():
            x = pd.read_csv(f); x["set"] = tag; out.append(x)
    return pd.concat(out) if out else None


def noiseless():
    a = pd.read_csv(RES / "expB" / "strata_noiseless.csv"); a["set"] = "original"
    b = [pd.read_csv(f) for f in glob.glob(str(AM / "expB" / "strata_noiseless_*.csv"))]
    if b:
        b = pd.concat(b); b["set"] = "amendment"; a = pd.concat([a, b])
    return a


# ----------------------------------------------------------------------------- tables
def info_table(ea):
    x = ea[ea.stratum.isin(STEP)]
    g = x.groupby(["set", "protocol", "scenario", "rows"])
    t = g.agg(ADJ_worst=("ADJ_frac_ge_dcrit", "min"), ADJ_mean=("ADJ_frac_ge_dcrit", "mean"),
              BROAD_worst=("BROAD_frac_ge_dcrit", "min"), ANYRATE_worst=("ANYRATE_frac_ge_dcrit", "min"),
              OPP_worst=("OPP_frac_ge_dcrit", "min"), OPP_ANY_worst=("OPP_ANY_frac_ge_dcrit", "min"),
              ADJ_median_worst=("ADJ_wmedian", "min")).reset_index()
    return t


def ceiling_table(ce):
    per = ce.groupby(["set", "protocol", "scenario", "rows", "step_stratum"]).ceiling.min().reset_index()
    t = per.groupby(["set", "protocol", "scenario", "rows"]).ceiling.agg(ceiling_worst="min", ceiling_mean="mean").reset_index()
    return t, per


def noisy_table(st):
    s = st[(st.endpoint == "K") & (st.threshold == "calibrated")]
    rec = []
    for (sset, p, v, sc, r), d in s.groupby(["set", "protocol", "variant", "scenario", "rows"]):
        steps = d[d.stratum.str.startswith("step")]
        nulls = d[d.stratum.str.startswith("null")]
        rec.append(dict(set=sset, protocol=p, variant=v, scenario=sc, rows=r,
                        worst_correct=steps.correct.min() if len(steps) else np.nan,
                        mean_correct=steps.correct.mean() if len(steps) else np.nan,
                        worst_wrong=steps.wrong.max() if len(steps) and "wrong" in steps else np.nan,
                        worst_false=nulls.false_call.max() if len(nulls) else np.nan,
                        mean_abstain=steps.abstain.mean() if len(steps) and "abstain" in steps else np.nan))
    return pd.DataFrame(rec)


def contrast_table(st):
    """Branch 7: simple contrast C vs best fitted method at the calibrated cutoff (EVAL rows)."""
    s = st[(st.threshold == "calibrated") & (st.scenario == A.PRIMARY) & (st.rows == "EVAL")]
    rec = []
    for (p, v, e), d in s.groupby(["protocol", "variant", "endpoint"]):
        rec.append(dict(protocol=p, variant=v, endpoint=e,
                        worst_correct=d[d.stratum.str.startswith("step")].correct.min(),
                        worst_false=d[d.stratum.str.startswith("null")].false_call.max()))
    return pd.DataFrame(rec)


# ----------------------------------------------------------------------------- branches
def branches(info, ceil, nt, nb, sel_names, rows="EVAL"):
    P0 = A.PRIMARY
    def I(p, sc=P0, r=rows):
        x = info[(info.protocol == p) & (info.scenario == sc) & (info.rows == r)]
        return float(x.ADJ_worst.iloc[0]) if len(x) else np.nan
    def Cw(p, sc=P0, r=rows):
        x = ceil[(ceil.protocol == p) & (ceil.scenario == sc) & (ceil.rows == r)]
        return float(x.ceiling_worst.iloc[0]) if len(x) else np.nan
    trips = sorted({sel_names["information"], sel_names["practical"]})
    out = {}
    # Branch 1
    adv_frac = {t: I("SIX") - I(t) for t in trips}
    lift = {t: (Cw(t) < 0.8) and (Cw("SIX") >= 0.8) for t in trips}
    robust = {}
    for t in trips:
        sgn = []
        for sc in ("th_s0.5_n16", "th_s2_n16", "base1_n16", "ang1_n16"):
            sgn.append(np.sign(I("SIX", sc) - I(t, sc)))
        robust[t] = sgn
    b1 = all((adv_frac[t] >= 0.10 or lift[t]) for t in trips) and all(
        all(s == np.sign(adv_frac[t]) and s > 0 for s in robust[t]) for t in trips)
    out["1_six_shell_advantage"] = dict(holds=bool(b1), six_minus_triplet_worst_frac=adv_frac,
                                        six_lifts_ceiling_past_0p8=lift, sign_under_sensitivities=robust,
                                        six_worst_ceiling=Cw("SIX"), triplet_worst_ceiling={t: Cw(t) for t in trips},
                                        note="refined-rival sign check is in numerics/refined_rivals.csv")
    # Branch 2
    tr = [p.name for p in c.mixed_triplets()]
    within = [t for t in tr if abs(I("SIX") - I(t)) <= 0.10 and abs(Cw("SIX") - Cw(t)) <= 0.10]
    out["2_triplet_equivalent"] = dict(holds=bool(within), triplets_within_0p10=within)
    # Branch 3
    b3 = []
    for p in info[(info.scenario == P0) & (info.rows == rows)].protocol.unique():
        if I(p) >= 0.8:
            x = nt[(nt.protocol == p) & (nt.variant == "ORD") & (nt.scenario == P0) & (nt.rows == rows)]
            if len(x) and (x.worst_correct.iloc[0] < 0.8 or x.worst_false.iloc[0] > 0.05):
                b3.append(p)
    out["3_estimator_failure"] = dict(holds=bool(b3), protocols=b3,
                                      protocols_with_worst_frac_ge_0p8=[p for p in info[(info.scenario == P0) & (info.rows == rows)].protocol.unique() if I(p) >= 0.8])
    # Branch 4
    allp = info[(info.scenario == P0) & (info.rows == rows)].protocol.unique()
    origp = [p for p in allp if p in set(info[info.set == "original"].protocol)]
    def b4(plist):
        return all((Cw(p) < 0.8) and (Cw(p, "th_s1_n64") < 0.8) for p in plist if not np.isnan(Cw(p)))
    out["4_indistinguishable"] = dict(holds_original=bool(b4(origp)), holds_including_amendment=bool(b4(allp)),
                                      best_worst_ceiling_n16=max((Cw(p), p) for p in origp if not np.isnan(Cw(p))),
                                      best_worst_ceiling_n64=max((Cw(p, "th_s1_n64"), p) for p in origp if not np.isnan(Cw(p, "th_s1_n64"))))
    # Branch 6 (noise dependence): ranking/sign changes vs thermal for SIX and selected triplets
    nd = {}
    for sc in ("base1_n16", "base2_n16", "shell1_n16", "shell2_n16", "ang0.5_n16", "ang1_n16"):
        nd[sc] = {p: I(p, sc, "DEV") for p in ["SIX", "A3"] + trips}
    out["6_noise_dependence"] = dict(worst_frac_DEV_by_scenario=nd, thermal={p: I(p, P0, "DEV") for p in ["SIX", "A3"] + trips})
    return out


# ----------------------------------------------------------------------------- figures
def fig_heat(info, protos, title, name, rows="DEV"):
    scen = ["th_s1_n1", "th_s0.5_n16", "th_s1_n16", "th_s2_n16", "th_s1_n64", "base1_n16", "base2_n16",
            "shell1_n16", "shell2_n16", "ang0.5_n16", "ang1_n16", "base1_ninf", "shell1_ninf"]
    m = info[(info.rows == rows)].pivot_table(index="protocol", columns="scenario", values="ADJ_worst")
    m = m.reindex(index=[p for p in protos if p in m.index], columns=[s for s in scen if s in m.columns])
    fig, ax = plt.subplots(figsize=(7.2, 0.28 * len(m) + 1.2))
    im = ax.imshow(m.to_numpy(), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="w" if v < 0.6 else "k")
    ax.set_xticks(range(m.shape[1])); ax.set_xticklabels(m.columns, rotation=45, ha="right")
    ax.set_yticks(range(m.shape[0])); ax.set_yticklabels(m.index)
    fig.colorbar(im, ax=ax, label="worst step-stratum fraction with d ≥ d_crit (ADJ)", shrink=0.8)
    ax.set_title(title)
    save(fig, name)


def fig_below(ea, protos, name):
    x = ea[(ea.rows == "DEV") & ea.stratum.isin(STEP) & ea.protocol.isin(protos) & (ea.scenario == A.PRIMARY)]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    fams = ["ADJ", "BROAD", "ANYRATE", "OPP"]
    wdt = 0.8 / len(fams)
    xs = np.arange(len(protos))
    for i, f in enumerate(fams):
        v = [1 - x[x.protocol == p][f + "_frac_ge_dcrit"].min() for p in protos]
        ax.bar(xs + (i - 1.5) * wdt, v, wdt, label=f)
    ax.set_xticks(xs); ax.set_xticklabels(protos, rotation=30, ha="right")
    ax.set_ylabel("worst-stratum fraction below d_crit"); ax.set_ylim(0, 1)
    ax.legend(ncol=4, frameon=False, fontsize=8); ax.set_title("Cases with a rival closer than d_crit (primary precision, development rows)")
    save(fig, name)


def fig_ceil(per, protos, name):
    x = per[(per.rows == "DEV") & (per.scenario == A.PRIMARY) & per.protocol.isin(protos)]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    wdt = 0.8 / len(protos)
    for i, p in enumerate(protos):
        v = x[x.protocol == p].set_index("step_stratum").reindex(STEP).ceiling
        ax.bar(np.arange(6) + (i - len(protos) / 2 + 0.5) * wdt, v, wdt, label=p)
    ax.axhline(0.8, color="k", lw=0.8, ls="--")
    ax.set_xticks(range(6)); ax.set_xticklabels(STEP); ax.set_ylim(0.5, 1)
    ax.set_ylabel("ceiling on average correct-call probability")
    ax.legend(ncol=4, frameon=False, fontsize=7); ax.set_title("Matching-bound ceilings by step stratum (th_s1_n16, development rows)")
    save(fig, name)


def fig_response(nb, protos, name):
    x = nb[(nb.rows == "DEV") & (nb.variant == "ORD") & nb.protocol.isin(protos)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, sgn in zip(axs, "+-"):
        for i, p in enumerate(protos):
            d = x[x.protocol == p].set_index("stratum")
            steps = [d.loc[f"step{sgn}_{q}", "median_oriented"] for q in ("same", "up", "down")]
            ax.plot([0, 1, 2], steps, "o-", label=p, ms=3)
        nul = x[x.stratum == "null65_down"].groupby("protocol").q95_abs.median()
        ax.axhline(nul.reindex(protos).median(), color="grey", ls=":", lw=1, label="median q95 |null gap| (65, down)")
        ax.axhline(10, color="k", lw=0.6, ls="--")
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["same", "up", "down"])
        ax.set_title(f"step{sgn}: 60{'→' if sgn == '+' else '←'}70"); ax.set_ylabel("median oriented response (s⁻¹)")
    axs[0].legend(fontsize=6.5, frameon=False)
    fig.suptitle("Noiseless production-estimator response vs packing change (true step = 10 s⁻¹)", y=1.04)
    save(fig, name)


def fig_trip_scatter(info, ceil, names, am, name):
    i = info[(info.rows == "DEV") & (info.scenario == A.PRIMARY)].set_index("protocol")
    cc = ceil[(ceil.rows == "DEV") & (ceil.scenario == A.PRIMARY)].set_index("protocol")
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    trips = [p.name for p in c.mixed_triplets()]
    ax.scatter(i.loc[trips, "ADJ_worst"], cc.loc[trips, "ceiling_worst"], s=14, c="0.6", label="30 triplets")
    for p, col in (("SIX", "C3"), ("A3", "C0"), ("MATCH", "C1"), ("DC", "C2"), ("A1", "C4")):
        ax.scatter(i.loc[p, "ADJ_worst"], cc.loc[p, "ceiling_worst"], s=30, c=col, label=p, zorder=3)
    for k, v in names.items():
        ax.annotate(k[:4], (i.loc[v, "ADJ_worst"], cc.loc[v, "ceiling_worst"]), fontsize=6.5, xytext=(3, -8), textcoords="offset points")
    amp = [p for p in am if p in i.index and p in cc.index]
    if amp:
        ax.scatter(i.loc[amp, "ADJ_worst"], cc.loc[amp, "ceiling_worst"], s=22, marker="^", facecolors="none",
                   edgecolors="k", label="amendment (b1500)")
    ax.axhline(0.8, color="k", lw=0.6, ls="--")
    ax.set_xlabel("worst-stratum ADJ fraction with d ≥ d_crit"); ax.set_ylabel("worst-stratum ceiling")
    ax.set_title("SIX vs all 30 mixed triplets (th_s1_n16, development rows)")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    save(fig, name)


def fig_noise_info(info, nt, protos, name):
    a = info[(info.rows == "EVAL") & (info.scenario == A.PRIMARY)].set_index("protocol")
    n = nt[(nt.rows == "EVAL") & (nt.scenario == A.PRIMARY) & (nt.variant == "ORD")].set_index("protocol")
    pp = [p for p in protos if p in a.index and p in n.index]
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    ax.scatter(a.loc[pp, "ADJ_worst"], n.loc[pp, "worst_correct"], s=20)
    for p in pp:
        ax.annotate(p, (a.loc[p, "ADJ_worst"], n.loc[p, "worst_correct"]), fontsize=6, xytext=(2, 2), textcoords="offset points")
    lim = [0, 1]
    ax.plot(lim, lim, "k:", lw=0.6)
    ax.set_xlabel("information: worst ADJ fraction d ≥ d_crit"); ax.set_ylabel("estimator: worst noisy correct-call (calibrated)")
    ax.set_title("Separation vs production-estimator performance (EVAL rows)")
    save(fig, name)


def fig_rival(name):
    """Concrete rival pair: the weighted-median A3 ADJ case in step+_same (development rows)."""
    D = c.load_dictionary(c.LIB_ORIG)
    x = pd.read_pickle(RES / "expA" / "cases_th_s1_n16.pkl")
    a3 = x[(x.protocol == "A3") & (x.stratum == "step+_same")].sort_values("ADJ").reset_index(drop=True)
    r = a3.iloc[len(a3) // 2]
    six = x[(x.protocol == "SIX") & (x.stratum == "step+_same")].set_index(["g1", "g2"]).loc[(r.g1, r.g2)]
    if isinstance(six, pd.DataFrame):
        six = six.iloc[0]
    proto = c.protocol_by_name("SIX")
    a3 = {(D_, b) for D_, b, _ in c.protocol_by_name("A3").shells}
    labels = [f"{D_}/{b}" + (" (A3)" if (D_, b) in a3 else "") for D_, b, _ in proto.shells]
    truth = D.S[r.g2, D.kidx(r.k2), proto.cols] - D.S[r.g1, D.kidx(r.k1), proto.cols]
    riv = D.S[int(r.ADJ_r2g), D.kidx(int(r.ADJ_r2k)), proto.cols] - D.S[int(r.ADJ_r1g), D.kidx(int(r.ADJ_r1k)), proto.cols]
    sd = c.thermal_sd(proto, 1.0) / np.sqrt(16) * np.sqrt(2)   # one sample-difference, th_s1_n16
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    xs = np.arange(len(labels))
    ax.bar(xs - 0.2, truth * 1e3, 0.4, label=f"truth: same geometry, k {int(r.k1)}→{int(r.k2)} s⁻¹")
    ax.bar(xs + 0.2, riv * 1e3, 0.4, label=f"A3 nearest rival: adjacent geometries, k = {int(r.ADJ_r1k)} in both")
    ax.errorbar(xs, np.zeros_like(xs, float), yerr=sd * 1e3, fmt="none", ecolor="k", capsize=3, lw=0.8,
                label="±1 SD of a difference (th_s1_n16)")
    ax.set_xticks(xs); ax.set_xticklabels(labels)
    ax.set_ylabel("sample-2 − sample-1 signal (×10⁻³ of b0)")
    ax.set_title(f"Rival pair: A3 d = {r.ADJ:.2f}; same rival under SIX shells; SIX own rival d = {six.ADJ:.2f}", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False)
    save(fig, name)
    return dict(g1=int(r.g1), g2=int(r.g2), k1=int(r.k1), k2=int(r.k2), vi1=float(D.vi[r.g1]), V1=float(D.V_nom[r.g1]),
                rho1=float(D.rho_nom[r.g1]),
                rival=dict(g1=int(r.ADJ_r1g), k1=int(r.ADJ_r1k), g2=int(r.ADJ_r2g), k2=int(r.ADJ_r2k),
                           vi1=float(D.vi[int(r.ADJ_r1g)]), vi2=float(D.vi[int(r.ADJ_r2g)])),
                d_A3=float(r.ADJ), d_SIX_own=float(six.ADJ),
                truth_diff_SIX_shells=dict(zip(labels, truth.round(6).tolist())),
                rival_diff_SIX_shells=dict(zip(labels, riv.round(6).tolist())),
                sd_diff_SIX_shells=dict(zip(labels, sd.round(6).tolist())))


def fig_amend(info, ceil, nt, am_names, refs, name):
    pp = refs + am_names
    i = info[(info.rows == "DEV") & (info.scenario == A.PRIMARY)].set_index("protocol")
    cc = ceil[(ceil.rows == "DEV") & (ceil.scenario == A.PRIMARY)].set_index("protocol")
    n = nt[(nt.rows == "SEL") & (nt.scenario == A.PRIMARY) & (nt.variant == "ORD")].set_index("protocol") if nt is not None else None
    pp = [p for p in pp if p in i.index]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.6), sharey=True)
    ys = np.arange(len(pp))
    cols = ["C0" if p in refs else "C3" for p in pp]
    axs[0].barh(ys, i.loc[pp, "ADJ_worst"], color=cols); axs[0].set_xlabel("worst ADJ fraction ≥ d_crit")
    axs[1].barh(ys, cc.reindex(pp).ceiling_worst, color=cols); axs[1].set_xlim(0.6, 1); axs[1].axvline(0.8, color="k", lw=0.6, ls="--")
    axs[1].set_xlabel("worst ceiling")
    if n is not None:
        axs[2].barh(ys, n.reindex(pp).worst_correct, color=cols); axs[2].set_xlabel("worst noisy correct (SEL, calibrated)")
    axs[0].set_yticks(ys); axs[0].set_yticklabels(pp, fontsize=7)
    fig.suptitle("Amendment A1 (exploratory): equal-budget b1500 designs (red) vs originals (blue); th_s1_n16")
    save(fig, name)


TR_S = 3.8
N_BASE = 12 + 5           # interspersed b0 + reverse-phase b0
ADC_SHELL = 32 + 2        # standalone 19 ms/1500 screen: 32 DWI + 2 extra b0


def cost_table(protos):
    rec = []
    for p, sset in protos:
        has1500 = any((D_, b) == (19, 1500) for D_, b, _ in p.shells)
        gmax = max(c.gradient_mT_m(D_, b) for D_, b, _ in p.shells)
        vol_fixed = p.n_dwi + N_BASE
        vol_adc = vol_fixed + (0 if has1500 else ADC_SHELL)
        rec.append(dict(protocol=p.name, set=sset, n_dwi=p.n_dwi, shells=p.label(), has_b1500=has1500,
                        max_gradient_mT_m=round(gmax, 1), feasible_300=gmax <= 300,
                        minutes_fixed_inclusion=round(vol_fixed * TR_S / 60, 2),
                        minutes_with_ADC_screen=round(vol_adc * TR_S / 60, 2)))
    return pd.DataFrame(rec)


def main():
    REP.mkdir(parents=True, exist_ok=True)
    sel, names = selection()
    am = amended_names()
    ea = expA_strata()
    info = info_table(ea); info.to_csv(REP / "information_summary.csv", index=False)
    ce = ceilings()
    ceil, per = ceiling_table(ce); ceil.to_csv(REP / "ceiling_summary.csv", index=False); per.to_csv(REP / "ceiling_by_stratum.csv", index=False)
    st = noisy()
    nt = noisy_table(st) if st is not None else None
    if nt is not None:
        nt.to_csv(REP / "noisy_summary.csv", index=False)
        contrast_table(st).to_csv(REP / "contrast_vs_fit_EVAL.csv", index=False)
    nb = noiseless()
    nb.to_csv(REP / "noiseless_all.csv", index=False)
    br = {r: branches(info, ceil, nt, nb, names, r) for r in ("EVAL", "DEV")}
    c.dump(dict(selection=names, branches=br), REP / "branches.json")
    trip_sel = list(dict.fromkeys(names.values()))
    cp = [(c.protocol_by_name(n), "original") for n in MAIN + REPLAY + trip_sel]
    cp += [(p, "amendment") for p, _ in c.amended_protocols(c._selected_triplets())]
    cost_table(cp).to_csv(REP / "cost_feasibility.csv", index=False)
    core = MAIN + REPLAY + trip_sel
    fig_heat(info, core, "Worst-stratum separation by noise scenario (original protocols, development rows)", "F1_separation_heatmap")
    fig_below(ea, MAIN + trip_sel, "F2_fraction_below_dcrit")
    fig_ceil(per, MAIN + trip_sel, "F3_ceilings_by_stratum")
    fig_response(nb, MAIN + trip_sel, "F4_step_response_vs_packing")
    fig_trip_scatter(info, ceil, names, list(am), "F6_six_vs_triplets")
    if nt is not None:
        fig_noise_info(info, nt, core, "F5_separation_vs_estimator")
    ex = fig_rival("F7_rival_pair_example")
    c.dump(ex, REP / "rival_example.json")
    fig_heat(info, ["SIX", "A3"] + trip_sel + list(am), "Amendment A1 (exploratory): separation of b1500 designs", "FA1_amend_heatmap")
    fig_amend(info, ceil, nt, list(am), ["SIX", "A3", "A2", "A4"] + trip_sel, "FA2_amend_summary")
    print(json.dumps(br["EVAL"], indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
