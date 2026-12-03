"""Independent validation of run_te_arm.py (echo-time / T2 arm).

Does NOT import asc, pas, nexi_model, validate.py or run_te_arm.py.  Everything is rebuilt from config.json, the
library .npz files named in config.json, and the tables written by run_te_arm.py:

  1. weights: f_eff and w_csf recomputed from config + the tissue f, compared with te_arm_signals.csv.
  2. signals: no-exchange tissues (tex == 1e6), analytic y = (1-w) S_tissue + w exp(-3.0 x) compared with the
     nine shell columns of te_arm_signals.csv (expected agreement ~3e-6, since tex = 1e6 is not infinite).
  3. fit: independent library build and minimum-chi2 fit (amplitude profiled, clip 0.80-1.25) on the no-exchange
     tissues, all five settings, compared with the a_profiled rows of te_arm_pairs.csv.
  4. summary: per setting, median and min of a_C2 - a_CDMD over the 18 no-exchange tissues (from the recomputed
     amplitudes), and the unique CDMD / C2 CSF weights.

Run:  PYTHONUTF8=1 python analysis/post_abstract_strategy/alternative_substrate_comparison/validate_te_arm.py
Writes tables/validation_te_arm.csv and logs/validate_te_arm.log.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import erf

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TABLES = HERE / "tables"
LOGS = HERE / "logs"
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
TA = CFG["te_arm"]

PROTS = ["CDMD", "C2"]
TE = {p: float(TA["TE_ms"][p]) for p in PROTS}
D_CSF = float(TA["D_csf_um2_ms"])
B_SHORT = [float(b) for b in CFG["b_short_s_mm2"]]
B_LONG = [float(b) for b in CFG["b_long_s_mm2"]]
B_ALL = np.array(B_SHORT + B_LONG)
SHELLS = [f"short b{int(b)}" for b in B_SHORT] + [f"long b{int(b)}" for b in B_LONG]
SIG = float(CFG["madi"]["sigma_m"])
AMP_LO, AMP_HI = (float(v) for v in CFG["madi"]["amplitude_interval"])
VI_MIN, VI_MAX = float(CFG["madi"]["vi_min"]), float(CFG["madi"]["vi_max"])
SETTINGS = list(TA["settings"].keys())

TOL_W = 1e-9        # check 1: weights, same arithmetic so should agree to round-off
TOL_SIG = 1e-5      # check 2: finite tex = 1e6 vs analytic; expected ~3e-6
TOL_A = 1e-6        # check 3: amplitude agreement
TOL_V_REL = 1e-6    # check 3: relative V agreement
TOL_KIO = 1e-6      # check 3: absolute kio agreement (s^-1)

ROWS = []
LOGF = None


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOGF.write(s + "\n")
    LOGF.flush()


def add(check, setting, quantity, value, passed):
    ROWS.append(dict(check=check, setting=setting, quantity=quantity, value=value, passed=passed))


# ----------------------------------------------------------------------------------------------- check 1
def check_weights(sig, grid):
    phi = sig["setting"].map(lambda k: float(TA["settings"][k]["phi_csf"])).to_numpy()
    t2i = sig["setting"].map(lambda k: float(TA["settings"][k]["T2_i"])).to_numpy()
    t2e = sig["setting"].map(lambda k: float(TA["settings"][k]["T2_e"])).to_numpy()
    t2c = sig["setting"].map(lambda k: float(TA["settings"][k]["T2_csf"])).to_numpy()
    te = sig["protocol"].map(TE).to_numpy()
    f = sig["f"].to_numpy()
    wi = (1 - phi) * f * np.exp(-te / t2i)
    we = (1 - phi) * (1 - f) * np.exp(-te / t2e)
    wc = phi * np.exp(-te / t2c)
    f_re = wi / (wi + we)
    w_re = wc / (wi + we + wc)
    sig["f_eff_re"] = f_re
    sig["w_re"] = w_re
    log("CHECK 1  weights")
    log(f"  rows in te_arm_signals.csv: {len(sig)} (expected {len(SETTINGS) * len(PROTS) * len(grid)})")
    overall_f = overall_w = 0.0
    for s in SETTINGS:
        h = sig[sig.setting == s]
        df = float(np.abs(h.f_eff - h.f_eff_re).max())
        dw = float(np.abs(h.w_csf - h.w_re).max())
        overall_f, overall_w = max(overall_f, df), max(overall_w, dw)
        log(f"  {s:20s} max|f_eff diff| = {df:.3e}   max|w_csf diff| = {dw:.3e}")
        add(1, s, "max_abs_diff_f_eff", df, df <= TOL_W)
        add(1, s, "max_abs_diff_w_csf", dw, dw <= TOL_W)
    log(f"  overall: max|f_eff diff| = {overall_f:.3e}, max|w diff| = {overall_w:.3e} (tol {TOL_W:g})")
    add(1, "all", "max_abs_diff_f_eff", overall_f, overall_f <= TOL_W)
    add(1, "all", "max_abs_diff_w_csf", overall_w, overall_w <= TOL_W)
    add(1, "all", "n_rows", len(sig), len(sig) == len(SETTINGS) * len(PROTS) * len(grid))


# ----------------------------------------------------------------------------------------------- check 2
def check_signals(sig):
    log("CHECK 2  analytic no-exchange signals (tex = 1e6 rows)")
    x = B_ALL / 1000.0  # s/mm^2 -> ms/um^2
    nox = sig[sig.tex >= 1e6]
    f = nox.f_eff_re.to_numpy()[:, None]
    w = nox.w_re.to_numpy()[:, None]
    Di = nox.Di.to_numpy()[:, None]
    De = nox.De.to_numpy()[:, None]
    S = f * np.sqrt(np.pi / (4 * x[None, :] * Di)) * erf(np.sqrt(x[None, :] * Di)) + (1 - f) * np.exp(-x[None, :] * De)
    y = (1 - w) * S + w * np.exp(-x[None, :] * D_CSF)
    T = nox[SHELLS].to_numpy()
    d = np.abs(y - T)
    overall = float(d.max())
    for s in SETTINGS:
        m = (nox.setting == s).to_numpy()
        ds = float(d[m].max())
        log(f"  {s:20s} rows={m.sum():3d}  max|y_analytic - table| = {ds:.3e}")
        add(2, s, "max_abs_diff_signal_noexchange", ds, ds <= TOL_SIG)
    log(f"  overall max = {overall:.3e} (tol {TOL_SIG:g}); rows {len(nox)}, shells {len(SHELLS)}")
    add(2, "all", "max_abs_diff_signal_noexchange", overall, overall <= TOL_SIG)
    add(2, "all", "n_noexchange_rows", len(nox), len(nox) == len(SETTINGS) * len(PROTS) * 18)


# ----------------------------------------------------------------------------------------------- check 3 library
def build_library(p):
    z = np.load(REPO / CFG["protocols"][p]["library"])
    isfw = z["is_free_water"].astype(bool)
    vis = z["vis"].astype(float)
    ok = (~isfw) & (vis >= VI_MIN) & (vis <= VI_MAX)
    pD = z["pair_Deltas"].astype(float)
    bg = z["b_values"].astype(float)
    nb = int(z["n_b"])
    N = int(ok.sum())
    vec = z["vectors"][ok].astype(float)
    assert np.isfinite(vec).all(), "non-finite library vectors among admissible entries"
    vec = vec.reshape(N, len(pD), nb)
    logS = np.log(np.clip(vec, 1e-12, None))
    Ds = float(CFG["protocols"][p]["Delta_short_ms"])
    Dl = float(CFG["protocols"][p]["Delta_long_ms"])
    shell_D = np.array([Ds] * len(B_SHORT) + [Dl] * len(B_LONG))
    pidx = np.empty(len(B_ALL), int)
    for j, Dj in enumerate(shell_D):
        hit = np.where(np.isclose(pD, Dj))[0]
        assert len(hit) == 1, (p, Dj, pD)
        pidx[j] = hit[0]
    X = np.empty((N, len(B_ALL)))
    for u in np.unique(pidx):
        cols = np.where(pidx == u)[0]
        itp = PchipInterpolator(bg, logS[:, u, :], axis=1)
        X[:, cols] = np.exp(itp(B_ALL[cols]))
    V = z["Vs"][ok].astype(float)
    kio = z["kios"][ok].astype(float)
    assert np.isfinite(V).all() and np.isfinite(kio).all()
    log(f"  {p}: library entries {len(vis)}, admissible {N}, pair_Deltas {pD.tolist()}, "
        f"shell pair index {pidx.tolist()}")
    return dict(X=X, V=V, kio=kio)


def fit(Y, LIB):
    """Minimum chi2 over the library with amplitude profiled and clipped to [AMP_LO, AMP_HI]."""
    X = LIB["X"]
    XX = (X * X).sum(1)
    YY = (Y * Y).sum(1)
    XY = Y @ X.T
    a = np.clip(XY / XX[None, :], AMP_LO, AMP_HI)
    chi = (YY[:, None] - 2 * a * XY + a * a * XX[None, :]) / SIG ** 2
    chi = np.clip(chi, 0, None)
    out = []
    V, kio = LIB["V"], LIB["kio"]
    for k in range(len(Y)):
        i = int(chi[k].argmin())
        diff = (V != V[i]) | (kio != kio[i])
        second = float(chi[k][diff].min()) if diff.any() else np.nan
        out.append(dict(i=i, a=float(a[k, i]), V=float(V[i]), kio=float(kio[i]), chi=float(chi[k, i]),
                        gap_second_distinct=second - float(chi[k, i]), chi_row=chi[k]))
    return out


def check_fit(sig, pairs, LIBS):
    log("CHECK 3  independent fit, no-exchange tissues, a profiled (a_profiled rows of te_arm_pairs.csv)")
    nox = sig[sig.tex >= 1e6]
    tab = pairs[(pairs.amp_mode == "a_profiled") & (pairs.tex >= 1e6)]
    all_entry_mismatch = 0
    mine_all = []
    for s in SETTINGS:
        h = nox[nox.setting == s]
        tids = sorted(h.tissue_id.unique())
        recs = {}
        for p in PROTS:
            hp = h[h.protocol == p].set_index("tissue_id").loc[tids]
            Y = hp[SHELLS].to_numpy()
            res = fit(Y, LIBS[p])
            recs[p] = res
        wide = pd.DataFrame({"tissue_id": tids})
        for p in PROTS:
            wide[f"a_{p}"] = [r["a"] for r in recs[p]]
            wide[f"V_{p}"] = [r["V"] for r in recs[p]]
            wide[f"kio_{p}"] = [r["kio"] for r in recs[p]]
            wide[f"chi_{p}"] = [r["chi"] for r in recs[p]]
            wide[f"gap_{p}"] = [r["gap_second_distinct"] for r in recs[p]]
        t = tab[tab.setting == s].set_index("tissue_id").loc[tids]
        n_mis = 0
        max_da = {}
        max_dv = {}
        max_dk = {}
        dchi_all = []
        for p in PROTS:
            da = np.abs(wide[f"a_{p}"].to_numpy() - t[f"a_{p}"].to_numpy())
            dv = np.abs(wide[f"V_{p}"].to_numpy() - t[f"V_{p}"].to_numpy()) / t[f"V_{p}"].to_numpy()
            dk = np.abs(wide[f"kio_{p}"].to_numpy() - t[f"kio_{p}"].to_numpy())
            max_da[p], max_dv[p], max_dk[p] = float(da.max()), float(dv.max()), float(dk.max())
            mis = (dv > TOL_V_REL) | (dk > TOL_KIO)
            n_mis += int(mis.sum())
            # table entry's chi2 relative to my minimum: ~0 means an exact tie in the library
            dchi = []
            for k, tid in enumerate(tids):
                if not mis[k]:
                    continue
                Vt, kt = t[f"V_{p}"].iloc[k], t[f"kio_{p}"].iloc[k]
                LIB = LIBS[p]
                hit = np.where((np.abs(LIB["V"] - Vt) <= TOL_V_REL * Vt) & (np.abs(LIB["kio"] - kt) <= TOL_KIO))[0]
                if len(hit) == 0:
                    dchi.append(np.nan)
                else:
                    dchi.append(float(recs[p][k]["chi_row"][hit].min() - recs[p][k]["chi"]))
                log(f"    mismatch {s} tissue {tid} {p}: mine V={wide[f'V_{p}'].iloc[k]:.6g} kio={wide[f'kio_{p}'].iloc[k]:.6g}"
                    f" | table V={Vt:.6g} kio={kt:.6g} | chi2(table entry)-chi2(mine) = "
                    f"{dchi[-1]:.3e}; gap to next distinct entry = {wide[f'gap_{p}'].iloc[k]:.3e}")
            dchi_all += dchi
        all_entry_mismatch += n_mis
        finite = [abs(v) for v in dchi_all if np.isfinite(v)]
        worst_dchi = max(finite) if finite else 0.0
        if any(not np.isfinite(v) for v in dchi_all):
            worst_dchi = np.inf
        log(f"  {s:20s} max|a diff| CDMD {max_da['CDMD']:.2e} C2 {max_da['C2']:.2e} | max rel|V diff| CDMD "
            f"{max_dv['CDMD']:.2e} C2 {max_dv['C2']:.2e} | max|kio diff| CDMD {max_dk['CDMD']:.2e} C2 {max_dk['C2']:.2e} | "
            f"mismatched V/kio entries {n_mis} of {2 * len(tids)}")
        add(3, s, "max_abs_diff_a_CDMD", max_da["CDMD"], max_da["CDMD"] <= TOL_A)
        add(3, s, "max_abs_diff_a_C2", max_da["C2"], max_da["C2"] <= TOL_A)
        add(3, s, "max_rel_diff_V_CDMD", max_dv["CDMD"], max_dv["CDMD"] <= TOL_V_REL)
        add(3, s, "max_rel_diff_V_C2", max_dv["C2"], max_dv["C2"] <= TOL_V_REL)
        add(3, s, "max_abs_diff_kio_CDMD", max_dk["CDMD"], max_dk["CDMD"] <= TOL_KIO)
        add(3, s, "max_abs_diff_kio_C2", max_dk["C2"], max_dk["C2"] <= TOL_KIO)
        add(3, s, "n_mismatch_entries_V_or_kio", n_mis, n_mis == 0)
        add(3, s, "n_entries_compared", 2 * len(tids), 2 * len(tids) == 2 * 18)
        add(3, s, "max_abs_delta_chi2_table_vs_mine_on_mismatch", worst_dchi, True if n_mis == 0 else worst_dchi <= 1e-6)
        wide["setting"] = s
        mine_all.append(wide)
    log(f"  total mismatched V/kio entries over all settings: {all_entry_mismatch}")
    add(3, "all", "n_mismatch_entries_V_or_kio", all_entry_mismatch, all_entry_mismatch == 0)
    return pd.concat(mine_all, ignore_index=True)


# ----------------------------------------------------------------------------------------------- check 4
def check_summary(sig, mine):
    log("CHECK 4  summary from recomputed amplitudes (no-exchange tissues, a profiled)")
    for s in SETTINGS:
        m = mine[mine.setting == s]
        d = m.a_C2 - m.a_CDMD
        med, mn = float(d.median()), float(d.min())
        h = sig[(sig.setting == s) & (sig.tex >= 1e6)]
        wc = sorted({round(float(v), 10) for v in h[h.protocol == "CDMD"].w_re})
        w2 = sorted({round(float(v), 10) for v in h[h.protocol == "C2"].w_re})
        log(f"  {s:20s} a_C2-a_CDMD median {med:+.4f}  min {mn:+.4f}  | w_csf CDMD unique {len(wc)} {wc} | "
            f"C2 unique {len(w2)} {w2}")
        add(4, s, "median_a_C2_minus_a_CDMD", med, "n/a")
        add(4, s, "min_a_C2_minus_a_CDMD", mn, "n/a")
        add(4, s, "w_csf_CDMD_unique", ";".join(f"{v:.6g}" for v in wc), "n/a")
        add(4, s, "w_csf_C2_unique", ";".join(f"{v:.6g}" for v in w2), "n/a")


def main():
    global LOGF
    t0 = time.time()
    LOGS.mkdir(exist_ok=True)
    LOGF = open(LOGS / "validate_te_arm.log", "w", encoding="utf-8")
    log("validate_te_arm.py: independent check of run_te_arm.py (TE arm)")
    log(f"config TE_ms {TE}, D_csf {D_CSF}, amplitude interval [{AMP_LO}, {AMP_HI}], sigma_m {SIG}")

    pairs = pd.read_csv(TABLES / "te_arm_pairs.csv")
    grid = pairs.drop_duplicates("tissue_id")[["tissue_id", "f", "Di", "De", "tex"]].copy()
    assert pairs.groupby("tissue_id")[["f", "Di", "De", "tex"]].nunique().max().max() == 1
    assert len(grid) == 72, len(grid)
    sig = pd.read_csv(TABLES / "te_arm_signals.csv")
    assert list(sig.columns[-9:]) == SHELLS, list(sig.columns)
    sig = sig.merge(grid, on="tissue_id", how="left")
    assert sig[["f", "Di", "De", "tex"]].notna().all().all()
    log(f"loaded te_arm_pairs.csv ({len(pairs)} rows) and te_arm_signals.csv ({len(sig)} rows)")

    check_weights(sig, grid)
    check_signals(sig)

    log("building libraries from npz (independent of pas.Lib)")
    LIBS = {p: build_library(p) for p in PROTS}
    mine = check_fit(sig, pairs, LIBS)
    check_summary(sig, mine)

    out = pd.DataFrame(ROWS)
    out.to_csv(TABLES / "validation_te_arm.csv", index=False)
    n_fail = int((out.passed.astype(str) == "False").sum())
    log(f"wrote {TABLES / 'validation_te_arm.csv'} ({len(out)} rows; failed checks: {n_fail})")
    log(f"done in {time.time() - t0:.1f}s")
    LOGF.close()


if __name__ == "__main__":
    main()
