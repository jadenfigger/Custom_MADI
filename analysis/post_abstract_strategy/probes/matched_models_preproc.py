"""P4 (13 Nov 2026): copy of matched_models.py (X6) run on the preprocessing-variant C2 datasets.

Identical model definitions, bounds, starts, grids and summaries to matched_models.py. Changes only:
 - signals read from work/preproc_test_signals.csv (CDMD columns unchanged);
 - five C2 datasets (table C2_DATASETS) instead of sub-02 and sub-03;
 - Check 1 compares C2 datasets with work/preproc_test_fits.csv (set and data tag from the table);
   CDMD is still compared with work/window_test_matched_fits.csv;
 - outputs work/matched_models_preproc.csv and work/matched_models_preproc.log.

M1 cell library: permeable-cell library entry (k_io, rho, V; v_i derived), amplitude fixed or free in [0.8, 1.25].
M2 cell library + non-exchanging stick: S = (1 - f) S_entry + f S_stick(b), S_stick(b) = sqrt(pi/(4 b D_a)) erf(sqrt(b D_a)),
   b in ms/um^2 (= s/mm^2 / 1000), D_a = 2.0 um^2/ms, f on the grid 0, 0.025, ..., 0.40.
M3 SMEX stick-exchange: repository smex_signal (analysis/cdmd_cohort/nexi_comparison/nexi_model.py, not modified).
   Bounds as nexi_window_test.py: t_ex 1-150 ms, f 0.1-0.9, D_i and D_e 0.1-3.5 um^2/ms, amplitude 0.8-1.25; 30 starts.

Data: work/preproc_test_signals.csv (class-median signals, nine shells: short Delta b 1500-6000, long Delta b 2300-9850).
CDMD: delta 8 ms, Delta 19/49 ms.  Connectome 2.0 (C2): delta 6 ms, Delta 13/30 ms.  sigma_m = 0.010934.
Voxel sets: all class voxels, cortex-like tail, striatum-like tail.

Run from the repository root:  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/matched_models_preproc.py
Outputs: work/matched_models_preproc.csv (all fits), work/matched_models_preproc.log (stdout copy).
"""
from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import erf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pas  # noqa: E402

ROOT = pas.REPO
WORK = pas.WORK
NEXI_DIR = ROOT / "analysis" / "cdmd_cohort" / "nexi_comparison"
os.environ.setdefault("NUMBA_CACHE_DIR", str(WORK / "numba_cache"))
sys.dont_write_bytecode = True
sys.path.insert(0, str(NEXI_DIR))
import nexi_model as nm  # noqa: E402

SIG = pas.SIGMA_M
AMP = (0.8, 1.25)
DA = 2.0
FGRID = [round(0.025 * k, 3) for k in range(17)]
BS = [1500, 2400, 3450, 4750, 6000]
BL = [2300, 4250, 6750, 9850]
SHELLS = [f"b{b} short" for b in BS] + [f"b{b} long" for b in BL]
BVALS = np.array(BS + BL, float)
SH_C = [(19.0, float(b)) for b in BS] + [(49.0, float(b)) for b in BL]
SH_2 = [(13.0, float(b)) for b in BS] + [(30.0, float(b)) for b in BL]
DEL_C = np.array([19.0] * 5 + [49.0] * 4)
DEL_2 = np.array([13.0] * 5 + [30.0] * 4)
CDMD = "CDMD mag mag 2nd-moment"
REAL = "CDMD real real"
# (short name, signal column (all class voxels), fits-CSV set (all class voxels), fits-CSV data tag, has_tails)
C2_DATASETS = [
    ("sub-02", "C2 sub-02 mag 2nd-moment", "C2 sub-02 (rule voxels)", "mag 2nd-moment", True),
    ("sub-01raw", "C2 sub-01raw mag 2nd-moment", "C2 sub-01raw (rule voxels)", "mag 2nd-moment", True),
    ("sub-01pre", "C2 sub-01pre mag 2nd-moment", "C2 sub-01pre (rule voxels)", "mag 2nd-moment", True),
    ("sub-01pre-rawsig", "C2 sub-01pre mag rice-mean rawsig", "C2 sub-01pre (rule voxels)", "mag rice-mean rawsig", True),
    ("sub-01pre-none", "C2 sub-01pre mag none", "C2 sub-01pre (rule voxels)", "mag none", False),
]
VOX = [("all class voxels", ""), ("cortex-like tail", " [cortex-like tail]"), ("striatum-like tail", " [striatum-like tail]")]
MODELS = ["M1", "M2", "M3"]
MODES = ["fixed", "free"]
NPAR_SEP = {"M1": 6, "M2": 8, "M3": 8}
NPAR_JOINT = {"M1": 3, "M2": 4, "M3": 4}


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def c2_sets(suf):
    """C2 datasets present in a voxel set: tail sets skip datasets without tail columns."""
    return [d for d in C2_DATASETS if suf == "" or d[4]]


def tail_set_names(Fdf, stub, suf, dtag):
    """Fits-CSV set names that start with stub, end with the tail suffix and carry the data tag (class median)."""
    m = (Fdf["set"].str.startswith(stub) & Fdf["set"].str.endswith(suf) & (Fdf["data"] == dtag)
         & (Fdf["level"] == "class median"))
    return sorted(Fdf.loc[m, "set"].unique())


def amp_of(mode):
    return None if mode == "fixed" else AMP


def md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


S = pd.read_csv(WORK / "preproc_test_signals.csv", index_col=0)
print("CSV header:", list(S.columns))
assert list(S.index) == SHELLS, list(S.index)
for vn, suf in VOX:
    for col in [CDMD + suf] + [d[1] + suf for d in c2_sets(suf)]:
        assert col in S.columns, col
assert REAL in S.columns

libC = pas.Lib(WORK / "lib_d8_D19-49_allb_rhoV2x.npz")
lib2 = pas.Lib(WORK / "lib_d6_D13-30_allb_rhoV2x.npz")
SAME_ENTRIES = libC.N == lib2.N and all(np.allclose(getattr(libC, k), getattr(lib2, k), rtol=1e-9, atol=0) for k in ("kio", "rho", "V", "vi"))
assert SAME_ENTRIES, "libraries do not share entry ordering"
KMIN, KMAX = float(libC.kio.min()), float(libC.kio.max())


def kflag(lib, i):
    k = lib.kio[i]
    if k >= KMAX:
        return "k_io at max (130)"
    if k <= KMIN:
        return "k_io at min (0)"
    return "-"


def make_ds(name, col, lib, sh, Dl, delta):
    bms = np.ascontiguousarray(BVALS / 1000.0)
    x = DA * bms
    Sst = np.sqrt(np.pi / (4.0 * x)) * erf(np.sqrt(x))
    return dict(name=name, col=col, m=S[col].to_numpy(float), lib=lib, L=lib.signals(sh), Sst=Sst,
                bms=bms, Delta=np.ascontiguousarray(Dl, float), delta=float(delta))


def chi_entries(m, M, amp):
    """chi2 (sigma_m units) and best amplitude for each row of M (n, 9) against data m (9,)."""
    X = m / SIG
    Y = M / SIG
    XX = float(X @ X)
    YY = (Y * Y).sum(1)
    XY = Y @ X
    a = np.ones_like(XY) if amp is None else np.clip(XY / YY, amp[0], amp[1])
    return np.clip(XX - 2 * a * XY + a * a * YY, 0, None), a


def mix(ds, f):
    return (1.0 - f) * ds["L"] + f * ds["Sst"][None, :]


def row_of(ds, idx, f):
    return (1.0 - f) * ds["L"][idx] + f * ds["Sst"]


def fit_cell(dss, mode, fgrid, npar):
    """M1 (fgrid = [0]) or M2 (FGRID): one entry (and one f) shared by all datasets; amplitudes per dataset."""
    amp = amp_of(mode)
    best = None
    for f in fgrid:
        chis, As = [], []
        for ds in dss:
            c, a = chi_entries(ds["m"], mix(ds, f), amp)
            chis.append(c); As.append(a)
        tot = sum(chis)
        i = int(np.argmin(tot))
        if best is None or tot[i] < best["chi2"]:
            best = dict(chi2=float(tot[i]), idx=i, f=float(f), parts=[float(c[i]) for c in chis],
                        amps=[float(a[i]) for a in As])
    lib = dss[0]["lib"]
    i = best["idx"]
    best.update(kio=float(lib.kio[i]), rho=float(lib.rho[i]), V=float(lib.V[i]), vi=float(lib.vi[i]),
                flag=kflag(lib, i), npar=npar, tex=None, Di=None, De=None,
                res=[(ds["m"] - a * row_of(ds, i, best["f"])) / SIG for ds, a in zip(dss, best["amps"])])
    return best


def smex_pred(p, ds):
    tex, f, Di, De = p
    return nm.smex_signal(float(tex), float(Di), float(De), float(f), ds["bms"], ds["Delta"], ds["delta"],
                          nm.XI, nm.WXI, nm.N_RAMP)


def fit_smex(dss, mode):
    free = mode == "free"
    nd = len(dss)
    lo = np.array([np.log(1.0), 0.1, 0.1, 0.1] + ([AMP[0]] * nd if free else []))
    hi = np.array([np.log(150.0), 0.9, 3.5, 3.5] + ([AMP[1]] * nd if free else []))
    names = ["ln t_ex", "f", "D_i", "D_e"] + ([f"a[{ds['name']}]" for ds in dss] if free else [])

    def unpack(x):
        p = (float(np.exp(x[0])), float(x[1]), float(x[2]), float(x[3]))
        amps = np.asarray(x[4:], float) if free else np.ones(nd)
        return p, amps

    def resid(x):
        p, amps = unpack(x)
        return np.concatenate([(ds["m"] - a * smex_pred(p, ds)) / SIG for ds, a in zip(dss, amps)])

    best = None
    nstart = 0
    for t0, f0, Di0 in itertools.product([2.0, 8.0, 25.0, 70.0, 140.0], [0.25, 0.5, 0.75], [1.5, 3.0]):
        x0 = np.array([np.log(t0), f0, Di0, 0.8] + ([1.0] * nd if free else []), float)
        r = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac")
        nstart += 1
        if best is None or r.cost < best.cost:
            best = r
    p, amps = unpack(best.x)
    res = [(ds["m"] - a * smex_pred(p, ds)) / SIG for ds, a in zip(dss, amps)]
    parts = [float(np.sum(r ** 2)) for r in res]
    at = [f"{n}@{'lo' if abs(x - l) < 1e-4 else 'hi'}" for n, x, l, h in zip(names, best.x, lo, hi)
          if abs(x - l) < 1e-4 or abs(x - h) < 1e-4]
    return dict(chi2=float(sum(parts)), parts=parts, amps=[float(a) for a in amps], res=res, idx=None,
                f=p[1], tex=p[0], Di=p[2], De=p[3], kio=None, rho=None, V=None, vi=None,
                flag=";".join(at) if at else "none at bound", dgt=p[3] > p[2], npar=4, n_starts=nstart,
                ok=bool(best.success))


def fit_any(model, dss, mode):
    if model == "M3":
        return fit_smex(dss, mode)
    if model == "M1":
        return fit_cell(dss, mode, [0.0], 3)
    return fit_cell(dss, mode, FGRID, 4)


def oos_any(model, src, tgt, mode):
    """Parameters of src (fitted to another dataset) applied to tgt; amplitude fixed at 1 or free in [0.8, 1.25]."""
    amp = amp_of(mode)
    if model == "M3":
        Sv = smex_pred((src["tex"], src["f"], src["Di"], src["De"]), tgt)[None, :]
    else:
        Sv = row_of(tgt, src["idx"], src["f"])[None, :]
    chi, a = chi_entries(tgt["m"], Sv, amp)
    return dict(chi2=float(chi[0]), a=float(a[0]), res=(tgt["m"] - a[0] * Sv[0]) / SIG)


def sep_line(model, fit, name, mode):
    if model == "M3":
        return [name, mode, f"{fit['chi2']:.3f}", f"{fit['tex']:.3f}", f"{fit['f']:.4f}", f"{fit['Di']:.4f}",
                f"{fit['De']:.4f}", f"{fit['amps'][0]:.4f}", fit["flag"], "yes" if fit["dgt"] else "no"]
    base = [name, mode, f"{fit['chi2']:.3f}", f"{fit['kio']:.1f}", f"{fit['rho']:.4f}", f"{fit['V']:.4f}", f"{fit['vi']:.4f}"]
    if model == "M2":
        base += [f"{fit['f']:.3f}"]
    return base + [f"{fit['amps'][0]:.4f}", fit["flag"]]


def sep_header(model):
    if model == "M3":
        return ["dataset", "amp", "chi2 (sigma_m)", "t_ex (ms)", "f", "D_i", "D_e", "a", "at bound", "D_e > D_i"]
    h = ["dataset", "amp", "chi2 (sigma_m)", "k_io", "rho (1e6/uL)", "V (pL)", "v_i"]
    if model == "M2":
        h += ["f"]
    return h + ["a", "k_io bound"]


def run():
    rows_csv = []

    def log_fit(block, vn, pair, model, mode, dataset, fit):
        rows_csv.append(dict(block=block, voxel_set=vn, pair=pair, model=model, amp=mode, dataset=dataset,
                             chi2_sigma_m=fit["chi2"], n_free_params=fit["npar"],
                             k_io=fit.get("kio"), rho=fit.get("rho"), V=fit.get("V"), v_i=fit.get("vi"),
                             f=fit.get("f") if model != "M1" else None, t_ex_ms=fit.get("tex"), D_i=fit.get("Di"),
                             D_e=fit.get("De"), amplitudes=";".join(f"{a:.4f}" for a in fit["amps"]),
                             at_bound=fit["flag"], entry_index=fit.get("idx")))

    print("P4 matched three-way model comparison, preprocessing-variant C2 datasets (13 Nov 2026; copy of X6 matched_models.py)")
    print(f"Inputs: work/preproc_test_signals.csv; fits for Check 1: work/window_test_matched_fits.csv (CDMD), work/preproc_test_fits.csv (C2); sigma_m = {SIG}; libraries share entry ordering: {SAME_ENTRIES}")
    print(f"Library entries: {libC.N} (after vi filter); k_io range {KMIN} to {KMAX}")
    print("Pairings: CDMD (delta 8; Delta 19/49) with five C2 datasets (delta 6; Delta 13/30): " + ", ".join(d[0] for d in C2_DATASETS)
          + ". sub-01pre-none has no tail voxel sets. Shells: " + ", ".join(SHELLS))
    print("Residuals printed as (data - model)/sigma_m. Chi2 in sigma_m units. Amplitude 'free' = one amplitude per dataset in [0.8, 1.25].")
    print("Free-parameter counts (amplitude fixed): separate M1 6, M2 8, M3 8 (per dataset 3, 4, 4); joint M1 3, M2 4, M3 4.")
    print("Amplitude free adds one parameter per dataset.")

    # ----------------------------------------------------------------- checks
    print("\n## Check 1: M1 separate fits vs fits CSVs (class median)")
    print("   CDMD vs work/window_test_matched_fits.csv; C2 vs work/preproc_test_fits.csv (set and data tag from the dataset table;"
          " tail sets found by name pattern and data tag)")
    FW = pd.read_csv(WORK / "window_test_matched_fits.csv")
    FP = pd.read_csv(WORK / "preproc_test_fits.csv")
    rows = []
    for vn, suf in VOX:
        targets = []
        sn_c = "CDMD mag (rule voxels)" if suf == "" else f"CDMD mag{suf}"
        targets.append(("CDMD", CDMD + suf, libC, SH_C, DEL_C, 8.0, FW, sn_c, "mag 2nd-moment"))
        for d in c2_sets(suf):
            name = "C2 " + d[0]
            if suf == "":
                cands = [d[2]]
            else:
                cands = tail_set_names(FP, d[2].replace(" (rule voxels)", ""), suf, d[3])
            if len(cands) != 1:
                print(f"   NOTE: {vn} | {name}: no unambiguous fits-CSV set for tail (candidates {cands}); Check 1 skipped for this dataset.")
                continue
            targets.append((name, d[1] + suf, lib2, SH_2, DEL_2, 6.0, FP, cands[0], d[3]))
        for name, col, lib, sh, Dl, dl, Fdf, sn, dtag in targets:
            ds = make_ds(name, col, lib, sh, Dl, dl)
            for mode, csvmode in [("fixed", "a=1"), ("free", "a free")]:
                r = Fdf[(Fdf["set"] == sn) & (Fdf["data"] == dtag) & (Fdf["level"] == "class median") & (Fdf["mode"] == csvmode)]
                assert len(r) == 1, (sn, csvmode, len(r))
                r = r.iloc[0]
                fit = fit_any("M1", [ds], mode)
                cp, ip, ap = pas.profile_chi2(ds["m"][None, :], ds["L"], np.full(9, SIG), amp_of(mode))
                ok = (abs(fit["kio"] - r.kio) < 1e-6 and abs(fit["V"] - r.V) < 1e-6 and abs(fit["rho"] - r.rho) < 1e-6
                      and abs(fit["chi2"] - r.chi2) < 1e-4)
                rows.append([vn, name, mode, f"{fit['kio']:.1f}", f"{r.kio:.1f}", f"{fit['rho']:.4f}", f"{r.rho:.4f}",
                             f"{fit['V']:.4f}", f"{r.V:.4f}", f"{fit['chi2']:.4f}", f"{r.chi2:.4f}",
                             f"{cp[0]:.4f}", "MATCH" if ok else "MISMATCH"])
    print(md(["voxel set", "dataset", "amp", "k_io (mine)", "k_io (csv)", "rho (mine)", "rho (csv)", "V (mine)", "V (csv)",
              "chi2 (mine)", "chi2 (csv)", "chi2 (pas.profile_chi2)", "result"], rows))

    print("\n## Check 2: M2 with f = 0 equals M1 (all entries, chi2 per entry)")
    rows = []
    for vn, suf in VOX:
        for name, col, lib, sh, Dl, dl in [("CDMD", CDMD + suf, libC, SH_C, DEL_C, 8.0)] + [
                ("C2 " + d[0], d[1] + suf, lib2, SH_2, DEL_2, 6.0) for d in c2_sets(suf)]:
            ds = make_ds(name, col, lib, sh, Dl, dl)
            for mode in MODES:
                c1, _ = chi_entries(ds["m"], ds["L"], amp_of(mode))
                c0, _ = chi_entries(ds["m"], mix(ds, 0.0), amp_of(mode))
                rows.append([vn, name, mode, f"{np.max(np.abs(c0 - c1)):.2e}", f"{fit_any('M1', [ds], mode)['chi2']:.4f}",
                             f"{fit_cell([ds], mode, [0.0], 4)['chi2']:.4f}"])
    print(md(["voxel set", "dataset", "amp", "max |chi2(M2,f=0) - chi2(M1)| over entries", "M1 min chi2",
              "M2 (f=0 only) min chi2"], rows))
    dsA = make_ds("CDMD", CDMD, libC, SH_C, DEL_C, 8.0)
    print("Check 2b: stick term at f = 1 (SMEX, tex = 1e6 ms, D_i = 2.0, delta 8) vs closed form used for M2:")
    Sx = nm.smex_signal(1e6, DA, 1.0, 1.0, dsA["bms"], dsA["Delta"], dsA["delta"], nm.XI, nm.WXI, nm.N_RAMP)
    print(f"   max abs diff = {np.max(np.abs(Sx - dsA['Sst'])):.2e}")

    print("\n## Check 3: SMEX function limits (repository smex_signal; b in ms/um^2)")
    b = np.array([0.5, 1.0, 2.0, 4.0]); Dd = np.array([19.0, 19.0, 49.0, 49.0]); dd = 8.0
    s_f0 = nm.smex_signal(10.0, 2.0, 1.0, 0.0, b, Dd, dd, nm.XI, nm.WXI, nm.N_RAMP)
    s_f1 = nm.smex_signal(1e6, 2.0, 1.0, 1.0, b, Dd, dd, nm.XI, nm.WXI, nm.N_RAMP)
    x = 2.0 * b
    ref_f1 = np.sqrt(np.pi / (4.0 * x)) * erf(np.sqrt(x))
    print(f"   f = 0 vs exp(-b D_e) (D_e = 1): max abs err {np.max(np.abs(s_f0 - np.exp(-b))):.2e}")
    print(f"   f = 1 vs sqrt(pi/(4 b D_i)) erf(sqrt(b D_i)) (D_i = 2): max abs err {np.max(np.abs(s_f1 - ref_f1)):.2e}")
    ref_ode = nm.smex_reference(40.0, 2.5, 1.0, 0.5, b, Dd, dd, n_xi=20)
    s_mid = nm.smex_signal(40.0, 2.5, 1.0, 0.5, b, Dd, dd, nm.XI, nm.WXI, nm.N_RAMP)
    print(f"   interior point vs nexi_model.smex_reference (ODE): max abs diff {np.max(np.abs(s_mid - ref_ode)):.2e}")

    # ----------------------------------------------------------------- reference: CDMD real real
    print("\n## Reference: CDMD real real (all voxels), separate fits")
    dR = make_ds("CDMD real real", REAL, libC, SH_C, DEL_C, 8.0)
    for model in MODELS:
        rows = []
        for mode in MODES:
            fit = fit_any(model, [dR], mode)
            log_fit("reference separate", "reference: CDMD real real", "-", model, mode, "CDMD real real", fit)
            rows.append(sep_line(model, fit, "CDMD real real", mode))
        print(f"### reference {model}")
        print(md(sep_header(model), rows))

    # ----------------------------------------------------------------- main loop
    SUMM = {}
    for vn, suf in VOX:
        print(f"\n\n################################ VOXEL SET: {vn} ################################")
        dC = make_ds("CDMD", CDMD + suf, libC, SH_C, DEL_C, 8.0)
        subs_v = [d[0] for d in c2_sets(suf)]
        d2 = {d[0]: make_ds(f"C2 {d[0]}", d[1] + suf, lib2, SH_2, DEL_2, 6.0) for d in c2_sets(suf)}
        for model in MODELS:
            for mode in MODES:
                fC = fit_any(model, [dC], mode)
                f2 = {sub: fit_any(model, [d2[sub]], mode) for sub in subs_v}
                log_fit("separate", vn, "-", model, mode, "CDMD", fC)
                for sub in subs_v:
                    log_fit("separate", vn, f"CDMD + C2 {sub}", model, mode, f"C2 {sub}", f2[sub])
                print(f"\n### {vn} | {model} separate fits | amplitude {mode}")
                print(md(sep_header(model), [sep_line(model, fC, "CDMD", mode)] + [sep_line(model, f2[s], f"C2 {s}", mode) for s in subs_v]))
                for sub in subs_v:
                    J = fit_any(model, [dC, d2[sub]], mode)
                    log_fit("joint", vn, f"CDMD + C2 {sub}", model, mode, "joint CDMD + C2 " + sub, J)
                    oC2 = oos_any(model, fC, d2[sub], mode)
                    oC = oos_any(model, f2[sub], dC, mode)
                    print(f"\n#### {vn} | {model} joint, pair CDMD + C2 {sub} | amplitude {mode}")
                    if model == "M3":
                        par = (f"t_ex = {J['tex']:.3f} ms, f = {J['f']:.4f}, D_i = {J['Di']:.4f}, D_e = {J['De']:.4f}, "
                               f"D_e > D_i: {'yes' if J['dgt'] else 'no'}")
                    else:
                        par = (f"entry: k_io = {J['kio']:.1f} ({J['flag']}), rho = {J['rho']:.4f} (1e6/uL), V = {J['V']:.4f} pL, v_i = {J['vi']:.4f}"
                               + (f", f = {J['f']:.3f}" if model == "M2" else ""))
                    print(f"joint parameters: {par}")
                    print(f"joint amplitudes: CDMD {J['amps'][0]:.4f}, C2 {J['amps'][1]:.4f}" if mode == "free" else "joint amplitudes: fixed at 1")
                    print(f"joint chi2 = {J['chi2']:.3f} (CDMD part {J['parts'][0]:.3f}, C2 part {J['parts'][1]:.3f}); "
                          f"sum of separate fits = {fC['chi2'] + f2[sub]['chi2']:.3f}")
                    print(md(["shell", "CDMD (data-model)/sigma_m", f"C2 {sub} (data-model)/sigma_m"],
                             [[SHELLS[i], f"{J['res'][0][i]:+.3f}", f"{J['res'][1][i]:+.3f}"] for i in range(9)]))
                    print(f"OOS CDMD -> C2 {sub} (C2 9 shells): chi2 = {oC2['chi2']:.3f}, a = {oC2['a']:.4f}; "
                          f"OOS C2 {sub} -> CDMD (CDMD 9 shells): chi2 = {oC['chi2']:.3f}, a = {oC['a']:.4f}")
                    SUMM[(vn, sub, model, mode)] = dict(sep=fC["chi2"] + f2[sub]["chi2"], joint=J["chi2"],
                                                       oos_c2=oC2["chi2"], oos_c=oC["chi2"])
                    rows_csv.append(dict(block="oos", voxel_set=vn, pair=f"CDMD + C2 {sub}", model=model, amp=mode,
                                         dataset="CDMD -> C2 " + sub, chi2_sigma_m=oC2["chi2"], n_free_params=0,
                                         amplitudes=f"{oC2['a']:.4f}", at_bound="-"))
                    rows_csv.append(dict(block="oos", voxel_set=vn, pair=f"CDMD + C2 {sub}", model=model, amp=mode,
                                         dataset="C2 " + sub + " -> CDMD", chi2_sigma_m=oC["chi2"], n_free_params=0,
                                         amplitudes=f"{oC['a']:.4f}", at_bound="-"))

    # ----------------------------------------------------------------- summary tables
    print("\n\n################################ SUMMARY TABLES ################################")
    print("chi2 in sigma_m units. Separate and joint: sum over both datasets (18 shells in joint). OOS: target dataset's 9 shells only.")
    print("n_par: separate (both datasets) / joint, amplitude fixed.")
    for vn, suf in VOX:
        for sub in [d[0] for d in c2_sets(suf)]:
            rows = []
            for model in MODELS:
                a = SUMM[(vn, sub, model, "fixed")]; b_ = SUMM[(vn, sub, model, "free")]
                rows.append([model, f"{NPAR_SEP[model]} / {NPAR_JOINT[model]}", f"{a['sep']:.2f}", f"{a['joint']:.2f}",
                             f"{a['oos_c2']:.2f}", f"{a['oos_c']:.2f}", f"{b_['sep']:.2f}", f"{b_['joint']:.2f}",
                             f"{b_['oos_c2']:.2f}", f"{b_['oos_c']:.2f}"])
            print(f"\n### {vn} | CDMD + C2 {sub}")
            print(md(["model", "n_par sep / joint", "chi2 separate (a=1)", "chi2 joint (a=1)", "chi2 OOS CDMD->C2 (a=1)",
                      "chi2 OOS C2->CDMD (a=1)", "chi2 separate (a free)", "chi2 joint (a free)",
                      "chi2 OOS CDMD->C2 (a free)", "chi2 OOS C2->CDMD (a free)"], rows))

    pd.DataFrame(rows_csv).to_csv(WORK / "matched_models_preproc.csv", index=False)
    print(f"\nwrote {WORK / 'matched_models_preproc.csv'} ({len(rows_csv)} rows)")


def main():
    logf = open(WORK / "matched_models_preproc.log", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, logf)
    try:
        run()
    finally:
        sys.stdout = sys.__stdout__
        logf.close()


if __name__ == "__main__":
    main()
