"""Validation of the alternative-substrate comparison (independent re-checks; no change to the primary analysis).

Sections:
  1. SMEX numerical convergence (quadrature (20,6), (64,16) vs (200,64) and a scipy ODE reference)
  2. Independent no-exchange limit and exchange-rate bookkeeping
  3. Library correspondence, admissible domain and b-grid coverage
  4. Independent re-implementation of the minimum-error fit vs tables/primary_fits.csv
  5. Positive controls (library truths recovered by fit and Bayes; frozen-entry transfer)

Run from the repository root:
    PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/validate.py
Writes tables/validation_*.csv, tables/positive_controls.csv and logs/validate.log.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import erf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asc  # noqa: E402

asc.TABLES.mkdir(exist_ok=True)
asc.LOGS.mkdir(exist_ok=True)
LOG = open(asc.LOGS / "validate.log", "w", encoding="utf-8")
T0 = time.time()

# Validation tolerances chosen here (not in config.json): absolute, in ms/um^2 units of the normalised signal.
TOL_ABS = 1e-4          # about 0.9 % of sigma_m
TOL_ANALYTIC = 1e-4
TOL_REL = 1e-9
TOL_TRANSFER = 1e-6


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


SUMMARY = {}


# ============================================================================ 1. SMEX convergence
def sec1():
    log("\n== 1. SMEX numerical convergence ==")
    tissues = [(0.3, 1.5, 0.6, 10.0), (0.4, 2.0, 1.0, 30.0), (0.5, 2.5, 1.0, 70.0), (0.4, 2.0, 1.0, 1e6)]
    nm = asc.nm
    b_ode = asc.B_ALL / 1000.0
    # ODE cost probe: one solve set at n_xi = 200; if the projected total exceeds 2 min, use n_xi = 64.
    p0 = "CDMD"
    f, Di, De, tex = tissues[0]
    t = time.time()
    nm.smex_reference(tex, Di, De, f, b_ode, asc.deltas_big(p0), asc.prot(p0)[0], n_xi=200)
    per_case = time.time() - t
    n_cases = 2 * len(tissues)
    ode_nxi = 200
    if per_case * n_cases > 120.0:
        ode_nxi = 64
        log(f"ODE probe: {per_case:.2f}s per case, projected {per_case * n_cases:.0f}s > 120s -> ODE uses n_xi=64")
    else:
        log(f"ODE probe: {per_case:.2f}s per case, projected {per_case * n_cases:.0f}s -> ODE uses n_xi=200")

    rows = []
    t = time.time()
    for p in asc.PROTS:
        for f, Di, De, tex in tissues:
            ref = asc.smex(tex, Di, De, f, p, n_xi=200, n_ramp=64)
            methods = {
                "smex_n20_r6": asc.smex(tex, Di, De, f, p, n_xi=20, n_ramp=6),
                "smex_n64_r16": asc.smex(tex, Di, De, f, p, n_xi=64, n_ramp=16),
                f"ode_n{ode_nxi}": nm.smex_reference(tex, Di, De, f, b_ode, asc.deltas_big(p), asc.prot(p)[0],
                                                     n_xi=ode_nxi),
            }
            for name, s in methods.items():
                d = float(np.abs(s - ref).max())
                rows.append(dict(protocol=p, f=f, Di=Di, De=De, tex=tex, method=name, max_abs_diff=d,
                                 max_abs_diff_over_sigma_m=d / asc.SIG))
    log(f"convergence cases done in {time.time() - t:.1f}s")
    C = pd.DataFrame(rows)
    C.to_csv(asc.TABLES / "validation_smex_convergence.csv", index=False)
    worst = C.groupby("method")["max_abs_diff"].max()
    for m, v in worst.items():
        log(f"  max |diff| {m:14s} vs ref(n200,r64): {v:.3e}  ({v / asc.SIG:.3e} sigma_m)")
    ok = bool((worst.drop(index=[k for k in worst.index if k.startswith("smex_n20")]) < TOL_ABS).all())
    log(f"  smex_n20_r6 is reported for information only (repo default); tolerance {TOL_ABS:.0e} applied to others")
    SUMMARY["1 SMEX convergence"] = (ok, f"max(n64r16)={worst['smex_n64_r16']:.2e}, "
                                          f"max(ode_n{ode_nxi})={worst[f'ode_n{ode_nxi}']:.2e}, "
                                          f"max(n20r6)={worst['smex_n20_r6']:.2e}")


# ============================================================================ 2. no-exchange limit
def sec2():
    log("\n== 2. Independent no-exchange limit and rate bookkeeping ==")
    syn = pd.read_csv(asc.TABLES / "synthetic_signals.csv")
    b = asc.B_ALL
    x = b / 1000.0
    rows = []
    for _, r in syn[np.isclose(syn["tex"], 1e6, rtol=1e-9)].iterrows():
        f, Di, De = float(r["f"]), float(r["Di"]), float(r["De"])
        S = f * np.sqrt(np.pi / (4 * x * Di)) * erf(np.sqrt(x * Di)) + (1 - f) * np.exp(-x * De)
        meas = r[asc.SHELL_LABELS].to_numpy(float)
        d = float(np.abs(meas - S).max())
        rows.append(dict(protocol=r["protocol"], tissue_id=int(r["tissue_id"]), f=f, Di=Di, De=De, tex=float(r["tex"]),
                         max_abs_diff=d, max_abs_diff_sigma_m=d / asc.SIG))
    N = pd.DataFrame(rows)
    N.to_csv(asc.TABLES / "validation_no_exchange.csv", index=False)
    mx = N["max_abs_diff"].max()
    log(f"no-exchange rows: {len(N)} (tex=1e6, both protocols); max |diff| = {mx:.3e} "
        f"({N['max_abs_diff_sigma_m'].max():.3e} sigma_m)")

    ie = np.abs(syn["r_ie_s"].to_numpy(float) - 1000.0 * (1 - syn["f"]) / syn["tex"]).max()
    ei = np.abs(syn["r_ei_s"].to_numpy(float) - 1000.0 * syn["f"] / syn["tex"]).max()
    log(f"rate bookkeeping over {len(syn)} rows (72 tissues x 2 protocols): "
        f"max |r_ie_s - 1000(1-f)/tex| = {ie:.3e}; max |r_ei_s - 1000 f/tex| = {ei:.3e}")
    ok = bool(mx < TOL_ANALYTIC and ie < 1e-9 and ei < 1e-9)
    SUMMARY["2 no-exchange"] = (ok, f"max diff={mx:.2e} ({N['max_abs_diff_sigma_m'].max():.2e} sigma_m); "
                                    f"rate errs {ie:.1e}/{ei:.1e}")


# ============================================================================ 3. library correspondence
def sec3():
    log("\n== 3. Library correspondence and domain ==")
    m = asc.CFG["madi"]
    raw = {p: np.load(asc.REPO / asc.CFG["protocols"][p]["library"]) for p in asc.PROTS}
    checks = []

    def add(name, value, passed):
        checks.append(dict(check=name, value=value, passed=bool(passed)))
        log(f"  {name}: {value}  -> {'PASS' if passed else 'FAIL'}")

    # pair_deltas / pair_Deltas differ by design between protocols; they are checked against config below.
    for k in ("kios", "rhos", "Vs", "vis", "weights", "is_free_water", "b_values"):
        same = np.array_equal(raw["CDMD"][k], raw["C2"][k], equal_nan=True)
        add(f"identical_{k} (CDMD vs C2, same order)", bool(same), same)
    add("n_entries_raw (CDMD)", len(raw["CDMD"]["kios"]), len(raw["CDMD"]["kios"]) == len(raw["C2"]["kios"]))

    counts = {}
    for p in asc.PROTS:
        z = raw[p]
        ok = (~z["is_free_water"]) & (z["vis"] >= m["vi_min"]) & (z["vis"] <= m["vi_max"])
        counts[p] = int(ok.sum())
        add(f"n_admissible ({p})", int(ok.sum()), True)
        add(f"n_free_water ({p})", int(z["is_free_water"].sum()), True)
        add(f"vis range admissible ({p})", f"[{z['vis'][ok].min():.4f}, {z['vis'][ok].max():.4f}]",
            z["vis"][ok].min() >= m["vi_min"] and z["vis"][ok].max() <= m["vi_max"])
        dd = z["pair_deltas"].tolist()
        DD = z["pair_Deltas"].tolist()
        exp_d, exp_ds, exp_dl = asc.prot(p)
        add(f"pair_deltas ({p})", str(dd), np.allclose(dd, exp_d))
        add(f"pair_Deltas ({p})", str(DD), np.allclose(sorted(DD), sorted([exp_ds, exp_dl])))
    add("n_admissible equal across protocols", counts, counts["CDMD"] == counts["C2"])

    bv = raw["CDMD"]["b_values"]
    add("b_values min/max (s/mm^2)", f"{bv.min():.0f}/{bv.max():.0f}", True)
    inside = bool(asc.B_ALL.min() >= bv.min() and asc.B_ALL.max() <= bv.max())
    add("all queried b inside [min,max]", inside, inside)
    on = [int(b) for b in asc.B_ALL if np.any(np.isclose(bv, b))]
    off = [int(b) for b in asc.B_ALL if not np.any(np.isclose(bv, b))]
    add("queried b on the library grid", on, True)
    add("queried b off-grid (PCHIP-interpolated)", off, True)

    pd.DataFrame(checks).to_csv(asc.TABLES / "validation_library.csv", index=False)
    n_fail = sum(not c["passed"] for c in checks)
    SUMMARY["3 library"] = (n_fail == 0, f"{len(checks) - n_fail}/{len(checks)} checks passed; "
                                         f"admissible={counts['CDMD']}; off-grid b={off}")


# ============================================================================ 4. independent fit
def load_admissible(p):
    m = asc.CFG["madi"]
    z = np.load(asc.REPO / asc.CFG["protocols"][p]["library"])
    ok = (~z["is_free_water"]) & (z["vis"] >= m["vi_min"]) & (z["vis"] <= m["vi_max"])
    n_b = int(z["n_b"])
    pD = z["pair_Deltas"].astype(float)
    bg = z["b_values"].astype(float)
    logS = np.log(np.clip(z["vectors"][ok], 1e-12, None)).reshape(int(ok.sum()), len(pD), n_b)
    cols = [None] * len(asc.shells(p))
    for j in range(len(pD)):
        idx = [k for k, (D, _) in enumerate(asc.shells(p)) if abs(pD[j] - D) < 0.6]
        if not idx:
            continue
        itp = PchipInterpolator(bg, logS[:, j, :], axis=1)
        vals = itp(np.array([asc.shells(p)[k][1] for k in idx], float))   # (N, len(idx))
        for c, k in enumerate(idx):
            cols[k] = np.exp(vals[:, c])
    assert all(c is not None for c in cols), "a shell has no matching pair"
    return dict(kio=z["kios"][ok].astype(float), rho=z["rhos"][ok].astype(float) / 1e6,
                V=z["Vs"][ok].astype(float), vi=z["vis"][ok].astype(float), L=np.stack(cols, 1))


def sec4():
    log("\n== 4. Independent minimum-error fit vs primary_fits.csv ==")
    prim = pd.read_csv(asc.TABLES / "primary_fits.csv")
    syn = pd.read_csv(asc.TABLES / "synthetic_signals.csv")
    out = []
    lo, hi = asc.AMP
    for p in asc.PROTS:
        D = load_admissible(p)
        Lm = D["L"]
        LL = (Lm * Lm).sum(1)
        Sp = syn[syn["protocol"] == p].sort_values("tissue_id")
        tids = Sp["tissue_id"].to_numpy()
        Y = Sp[asc.SHELL_LABELS].to_numpy(float)
        log(f"  {p}: {len(Lm)} admissible entries, {len(Y)} tissues")
        for i in range(len(Y)):             # one tissue at a time: (N, 9) working arrays only
            y = Y[i]
            for mode in asc.AMP_MODES:
                if mode == "a_fixed":
                    a = np.ones(len(Lm))
                else:
                    a = np.clip((Lm @ y) / LL, lo, hi)
                chi = (((y[None, :] - a[:, None] * Lm) / asc.SIG) ** 2).sum(1)
                e = int(np.argmin(chi))
                out.append(dict(tissue_id=int(tids[i]), protocol=p, amp_mode=mode, entry_indep=e,
                                V_indep=float(D["V"][e]), rho_indep=float(D["rho"][e]), kio_indep=float(D["kio"][e]),
                                vi_indep=float(D["vi"][e]), a_indep=float(a[e]), chi2_indep=float(chi[e])))
    I = pd.DataFrame(out)
    M = I.merge(prim[["tissue_id", "protocol", "amp_mode", "entry", "V", "rho", "kio", "vi", "a", "chi2"]]
                .rename(columns={"entry": "entry_primary", "V": "V_primary", "rho": "rho_primary",
                                 "kio": "kio_primary", "vi": "vi_primary", "a": "a_primary", "chi2": "chi2_primary"}),
                on=["tissue_id", "protocol", "amp_mode"], how="outer", indicator=True)
    if not (M["_merge"] == "both").all():
        log(f"  WARNING: {int((M['_merge'] != 'both').sum())} rows unmatched between independent and primary fits")
    M["kio_indep"] = M["kio_indep"]
    same = np.ones(len(M), bool)
    for a_, b_ in (("V_indep", "V_primary"), ("rho_indep", "rho_primary"), ("kio_indep", "kio_primary"),
                   ("vi_indep", "vi_primary")):
        same &= np.isclose(M[a_], M[b_], rtol=TOL_REL, atol=0)
    M["same_entry"] = same
    M["abs_chi2_diff"] = (M["chi2_indep"] - M["chi2_primary"]).abs()
    keep = ["tissue_id", "protocol", "amp_mode", "V_indep", "V_primary", "kio_indep", "kio_primary", "a_indep",
            "a_primary", "chi2_indep", "chi2_primary", "same_entry", "abs_chi2_diff", "entry_indep", "entry_primary"]
    M = M[keep].sort_values(["protocol", "amp_mode", "tissue_id"]).reset_index(drop=True)
    M.to_csv(asc.TABLES / "validation_independent_fit.csv", index=False)
    n_rows = len(M)
    n_mis = int((~M["same_entry"]).sum())
    n_chi = int((M["abs_chi2_diff"] > TOL_TRANSFER).sum())
    for (p, mode), g in M.groupby(["protocol", "amp_mode"]):
        log(f"  {p:5s} {mode:10s}: entry mismatches {int((~g['same_entry']).sum())}/{len(g)}, "
            f"max |chi2 diff| {g['abs_chi2_diff'].max():.2e}, max |a diff| "
            f"{(g['a_indep'] - g['a_primary']).abs().max():.2e}")
    log(f"  total rows {n_rows}; entry mismatches {n_mis}; chi2 mismatches (>{TOL_TRANSFER:.0e}) {n_chi}")
    ok = n_mis == 0 and n_chi == 0
    SUMMARY["4 independent fit"] = (ok, f"{n_rows} rows, entry mismatches={n_mis}, chi2 mismatches={n_chi}, "
                                        f"max |chi2 diff|={M['abs_chi2_diff'].max():.2e}")


# ============================================================================ 5. positive controls
def sec5():
    log("\n== 5. Positive controls ==")
    L = asc.libs()
    lib = L["CDMD"]
    sigs = L["signals"]
    rows = []
    for ci, (rho, V, kio) in enumerate(asc.CFG["positive_controls"]["entries"]):
        nodes = lib.node(rho, V)
        e = int(nodes[np.argmin(np.abs(lib.kio[nodes] - kio))])
        label = f"ctrl{ci + 1} rho={rho} V={V} kio={kio}"
        log(f"  {label}: truth entry {e} (node rho={lib.rho[e]:.4f} V={lib.V[e]:.4f} kio={lib.kio[e]:.3f} "
            f"vi={lib.vi[e]:.4f}); {len(nodes)} entries on the (rho,V) node")
        per = {}
        for p in asc.PROTS:
            y = sigs[p][e]
            for mode, amp in asc.AMP_MODES.items():
                me = asc.fit_min_error(y, p, amp)[0]
                by = asc.bayes(y, p, amp)[0]
                per[(p, mode)] = (me, by)
        for p in asc.PROTS:
            other = "C2" if p == "CDMD" else "CDMD"
            for mode in asc.AMP_MODES:
                me, by = per[(p, mode)]
                tr = asc.transfer(me["entry"], me["a"], sigs[other][e], other)
                vr = per[("C2", mode)][0]["V"] / per[("CDMD", mode)][0]["V"]
                rows.append(dict(
                    control=label, truth_entry=e, truth_rho=float(lib.rho[e]), truth_V=float(lib.V[e]),
                    truth_kio=float(lib.kio[e]), truth_vi=float(lib.vi[e]), protocol=p, amp_mode=mode,
                    fitted_entry=me["entry"], recovered=bool(me["entry"] == e), n_ties=me["n_ties"],
                    tie_V_spread=me["tie_V_spread"], tie_kio_spread=me["tie_kio_spread"],
                    fitted_rho=me["rho"], fitted_V=me["V"], fitted_kio=me["kio"], fitted_vi=me["vi"],
                    fitted_a=me["a"], fitted_chi2=me["chi2"],
                    post_V_mean=by["post_V_mean"], post_V_sd=by["post_V_sd"], post_kio_mean=by["post_kio_mean"],
                    post_kio_sd=by["post_kio_sd"], post_rho_mean=by["post_rho_mean"], post_rho_sd=by["post_rho_sd"],
                    transfer_target=other, transfer_chi2=tr["chi2"],
                    V_ratio_C2_over_CDMD=vr))
    P = pd.DataFrame(rows)
    P.to_csv(asc.TABLES / "positive_controls.csv", index=False)
    for (p, mode), g in P.groupby(["protocol", "amp_mode"]):
        log(f"  {p:5s} {mode:10s}: recovered {int(g['recovered'].sum())}/{len(g)}, max ties {int(g['n_ties'].max())}, "
            f"max transfer chi2 -> {g['transfer_target'].iloc[0]}: {g['transfer_chi2'].max():.2e}")
    for ci in range(len(asc.CFG["positive_controls"]["entries"])):
        g = P[P["control"].str.startswith(f"ctrl{ci + 1} ")]
        log(f"  ctrl{ci + 1}: V_C2/V_CDMD fitted = {sorted(set(np.round(g['V_ratio_C2_over_CDMD'], 9)))}")
    rec = bool(P["recovered"].all())
    tmax = float(P["transfer_chi2"].max())
    vr_ok = bool(np.allclose(P["V_ratio_C2_over_CDMD"], 1.0, rtol=1e-6))
    ok = rec and tmax < TOL_TRANSFER and vr_ok
    SUMMARY["5 positive controls"] = (ok, f"recovered={int(P['recovered'].sum())}/{len(P)}, "
                                          f"max transfer chi2={tmax:.2e}, "
                                          f"V_ratio range=[{P['V_ratio_C2_over_CDMD'].min():.6f}, "
                                          f"{P['V_ratio_C2_over_CDMD'].max():.6f}]")


def main():
    log("Alternative-substrate validation.  sigma_m =", asc.SIG, "| amplitude interval", asc.AMP)
    sec1()
    sec2()
    sec3()
    sec4()
    sec5()
    log("\n== SUMMARY ==")
    for k, (ok, txt) in SUMMARY.items():
        log(f"  {k}: {'PASS' if ok else 'FAIL'}  {txt}")
    log(f"done in {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
