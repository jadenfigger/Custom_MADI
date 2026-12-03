"""X4: is the stick-plus-exchange model (NEXI / SMEX) stable across diffusion-time windows?

Forward model: imported from analysis/cdmd_cohort/nexi_comparison/nexi_model.py (smex_signal, not modified).
  model 'smex'   : finite-pulse PGSE waveform with each protocol's delta and Delta (primary).
  model 'narrow' : narrow-pulse NEXI, t = Delta - delta/3. Implemented with the repository's smex_signal by letting
                   the pulse length go to 1e-3 ms and passing Delta' = Delta - delta/3 + 1e-3/3 (so Delta' - delta'/3 = t).
Bounds, normalisation and fitting style follow nexi_comparison/regional_fits.py (bounded least squares, log t_ex):
  t_ex 1-150 ms, D_i and D_e 0.1-3.5 um^2/ms, f 0.1-0.9, D_e <= D_i reported (not enforced), amplitude 0.8-1.25.
  >= 24 starts per fit. Units: b in ms/um^2 (= s/mm^2 / 1000). Noise sigma_m = 0.010934; chi2 = sum(res^2)/sigma_m^2.
  Efflux rate r_ie = (1 - f)/t_ex, reported in s^-1.

Data: analysis/post_abstract_strategy/work/window_test_signals.csv (nine shells: short Delta b 1500-6000, long Delta
b 2300-9850). CDMD: delta 8 ms, Delta 19 / 49 ms. Connectome 2.0 (C2): delta 6 ms, Delta 13 / 30 ms.

Run from the repository root:  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/nexi_window_test.py
Outputs: work/nexi_window_test.log (stdout copy), work/nexi_window_test.csv (all fits).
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

ROOT = Path(__file__).resolve().parents[3]
PAS = ROOT / "analysis" / "post_abstract_strategy"
WORK = PAS / "work"
NEXI_DIR = ROOT / "analysis" / "cdmd_cohort" / "nexi_comparison"
SIGNALS = WORK / "window_test_signals.csv"
LOG = WORK / "nexi_window_test.log"
OUTCSV = WORK / "nexi_window_test.csv"

os.environ.setdefault("NUMBA_CACHE_DIR", str(WORK / "numba_cache"))
sys.dont_write_bytecode = True
sys.path.insert(0, str(NEXI_DIR))
import nexi_model as nm  # noqa: E402

SIGMA = 0.010934
TEX_B = (1.0, 150.0)
F_B = (0.1, 0.9)
DI_B = (0.1, 3.5)
DE_B = (0.1, 3.5)
A_B = (0.8, 1.25)
DELTA_NARROW = 1e-3

MODELS = ["smex", "narrow"]
AMP_MODES = [("fixed", False), ("free", True)]
TEX_GRID = [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 60, 80, 100, 150]

PROT = {
    "CDMD": dict(delta=8.0, Ds=19.0, Dl=49.0),
    "C2 sub-02": dict(delta=6.0, Ds=13.0, Dl=30.0),
    "C2 sub-03": dict(delta=6.0, Ds=13.0, Dl=30.0),
}
B_SHELLS = [1500, 2400, 3450, 4750, 6000, 2300, 4250, 6750, 9850]
SHELL_LABELS = ["short b1500", "short b2400", "short b3450", "short b4750", "short b6000",
                "long b2300", "long b4250", "long b6750", "long b9850"]

MAIN = {"CDMD": "CDMD mag 2nd-moment", "C2 sub-02": "C2 sub-02 mag 2nd-moment",
        "C2 sub-03": "C2 sub-03 mag 2nd-moment"}
TAILS = {"main": "", "cortex": " [cortex-like tail]", "striatum": " [striatum-like tail]"}
COLS = ["CDMD real", "CDMD mag 2nd-moment", "C2 sub-02 mag 2nd-moment", "C2 sub-03 mag 2nd-moment",
        "CDMD mag 2nd-moment [cortex-like tail]", "CDMD mag 2nd-moment [striatum-like tail]",
        "CDMD real [cortex-like tail]", "CDMD real [striatum-like tail]",
        "C2 sub-02 mag 2nd-moment [cortex-like tail]", "C2 sub-02 mag 2nd-moment [striatum-like tail]",
        "C2 sub-03 mag 2nd-moment [cortex-like tail]", "C2 sub-03 mag 2nd-moment [striatum-like tail]"]

df = pd.read_csv(SIGNALS, index_col=0)
expected_idx = [f"b{b} short" for b in B_SHELLS[:5]] + [f"b{b} long" for b in B_SHELLS[5:]]
assert list(df.index) == expected_idx, list(df.index)
for c in COLS:
    assert c in df.columns, c


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def group_of(col):
    if col.startswith("CDMD"):
        return "CDMD"
    return "C2 sub-02" if "sub-02" in col else "C2 sub-03"


def make_ds(col):
    g = group_of(col)
    p = PROT[g]
    b = np.ascontiguousarray(np.array(B_SHELLS, float) / 1000.0)
    Delta = np.ascontiguousarray(np.array([p["Ds"]] * 5 + [p["Dl"]] * 4, float))
    return dict(name=col, group=g, y=df[col].to_numpy(float), b=b, Delta=Delta, delta=p["delta"])


DS = {c: make_ds(c) for c in COLS}
ROWS = []
FITS = {}


def sig(model, tex, f, Di, De, b, Delta, delta):
    if model == "smex":
        return nm.smex_signal(float(tex), float(Di), float(De), float(f), b, Delta, float(delta),
                              nm.XI, nm.WXI, nm.N_RAMP)
    Dp = np.ascontiguousarray(Delta - delta / 3.0 + DELTA_NARROW / 3.0)
    return nm.smex_signal(float(tex), float(Di), float(De), float(f), b, Dp, DELTA_NARROW,
                          nm.XI, nm.WXI, nm.N_RAMP)


def efflux(tex, f):
    return 1000.0 * (1.0 - f) / tex


def run_fit(model, dss, free_amp, tex_fixed=None):
    """Multi-start bounded least squares over (log t_ex, f, Di, De [, one amplitude per dataset])."""
    nd = len(dss)
    use_tex = tex_fixed is None
    lo, hi, names = [], [], []
    if use_tex:
        lo.append(np.log(TEX_B[0])); hi.append(np.log(TEX_B[1])); names.append("tex")
    lo += [F_B[0], DI_B[0], DE_B[0]]
    hi += [F_B[1], DI_B[1], DE_B[1]]
    names += ["f", "Di", "De"]
    if free_amp:
        lo += [A_B[0]] * nd
        hi += [A_B[1]] * nd
        names += [f"a{i + 1}" for i in range(nd)]
    lo = np.array(lo, float)
    hi = np.array(hi, float)
    k0 = 1 if use_tex else 0

    def unpack(x):
        tex = float(np.exp(x[0])) if use_tex else float(tex_fixed)
        f, Di, De = float(x[k0]), float(x[k0 + 1]), float(x[k0 + 2])
        amps = np.asarray(x[k0 + 3:], float) if free_amp else np.ones(nd)
        return tex, f, Di, De, amps

    def preds(tex, f, Di, De, amps):
        return [a * sig(model, tex, f, Di, De, ds["b"], ds["Delta"], ds["delta"]) for ds, a in zip(dss, amps)]

    def resid(x):
        tex, f, Di, De, amps = unpack(x)
        return np.concatenate([(p - ds["y"]) / SIGMA for p, ds in zip(preds(tex, f, Di, De, amps), dss)])

    starts = []
    if use_tex:
        for t0, f0, Di0 in itertools.product([2.0, 8.0, 25.0, 70.0, 140.0], [0.25, 0.5, 0.75], [1.5, 3.0]):
            starts.append([np.log(t0), f0, Di0, 0.8])
    else:
        for f0, Di0, De0 in itertools.product([0.2, 0.4, 0.6, 0.8], [1.0, 2.5, 3.2], [0.5, 1.5]):
            starts.append([f0, Di0, De0])
    if free_amp:
        starts = [s + [1.0] * nd for s in starts]
    best = None
    for x0 in starts:
        r = least_squares(resid, np.array(x0, float), bounds=(lo, hi), x_scale="jac")
        if best is None or r.cost < best.cost:
            best = r
    x = best.x
    tex, f, Di, De, amps = unpack(x)
    pr = preds(tex, f, Di, De, amps)
    res_ds = [(p - ds["y"]) / SIGMA for p, ds in zip(pr, dss)]
    chi2_ds = [float(np.sum(r ** 2)) for r in res_ds]
    allr = np.concatenate([p - ds["y"] for p, ds in zip(pr, dss)])
    at = []
    for xi, l, h, n in zip(x, lo, hi, names):
        if abs(xi - l) < 1e-4:
            at.append(f"{n}@lo")
        elif abs(xi - h) < 1e-4:
            at.append(f"{n}@hi")
    return dict(tex=tex, f=f, Di=Di, De=De, amps=amps, chi2=float(sum(chi2_ds)), chi2_ds=chi2_ds,
                res_ds=res_ds, rms=float(np.sqrt(np.mean(allr ** 2))), at=";".join(at) if at else "-",
                dgt=bool(De > Di), nstarts=len(starts), ok=bool(best.success))


def predict(model, fr, ds, a):
    """Prediction of one dataset from parameters fitted elsewhere (amplitude a)."""
    p = a * sig(model, fr["tex"], fr["f"], fr["Di"], fr["De"], ds["b"], ds["Delta"], ds["delta"])
    res = (p - ds["y"]) / SIGMA
    return dict(tex=fr["tex"], f=fr["f"], Di=fr["Di"], De=fr["De"], amps=np.array([a]), chi2=float(np.sum(res ** 2)),
                chi2_ds=[float(np.sum(res ** 2))], res_ds=[res], rms=float(np.sqrt(np.mean((p - ds["y"]) ** 2))),
                at="-", dgt=bool(fr["De"] > fr["Di"]), nstarts=0, ok=True)


def record(block, model, amp, label, fr, dnames):
    shell = "; ".join(f"{n}: " + ",".join(f"{v:.3f}" for v in r) for n, r in zip(dnames, fr["res_ds"]))
    ROWS.append(dict(block=block, model=model, amp=amp, dataset=label, tex_ms=round(fr["tex"], 4),
                     f=round(fr["f"], 5), Di=round(fr["Di"], 5), De=round(fr["De"], 5),
                     a=";".join(f"{a:.4f}" for a in fr["amps"]), eff_rate_s=round(efflux(fr["tex"], fr["f"]), 4),
                     rms=fr["rms"], chi2_sigma_m=round(fr["chi2"], 4), at_bound=fr["at"],
                     De_gt_Di=fr["dgt"], n_starts=fr["nstarts"], converged=fr["ok"], shell_resid_sigma=shell))


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def checks():
    print("## 0. Forward-model checks (repository smex_signal; b in ms/um^2)")
    b = np.array([0.5, 1.0, 2.0, 4.0])
    Delta = np.array([19.0, 19.0, 49.0, 49.0])
    delta = 8.0
    rows = []
    for model in MODELS:
        s_f0 = sig(model, 10.0, 0.0, 2.0, 1.0, b, Delta, delta)
        ref_f0 = np.exp(-b * 1.0)
        s_f1 = sig(model, 1e6, 1.0, 2.0, 1.0, b, Delta, delta)
        x = b * 2.0
        ref_f1 = np.sqrt(np.pi / (4.0 * x)) * erf(np.sqrt(x))
        e0 = float(np.max(np.abs(s_f0 - ref_f0)))
        e1 = float(np.max(np.abs(s_f1 - ref_f1)))
        rows.append([model, "f=0 vs exp(-b De), De=1", f"{e0:.2e}", "f=1, t_ex=1e6 ms vs sqrt(pi/(4bDi)) erf(sqrt(bDi)), Di=2",
                     f"{e1:.2e}"])
        print(f"[{model}] f=0 signal: {np.array2string(s_f0, precision=6)} | exp(-b De): {np.array2string(ref_f0, precision=6)}")
        print(f"[{model}] f=1 signal: {np.array2string(s_f1, precision=6)} | closed form: {np.array2string(ref_f1, precision=6)}")
    print(md_table(["model", "limit 1", "max abs err", "limit 2", "max abs err"], rows))
    # cross-checks against the repository's own reference implementations
    ref_ode = nm.smex_reference(40.0, 2.5, 1.0, 0.5, b, Delta, delta, n_xi=20)
    s_smex = sig("smex", 40.0, 0.5, 2.5, 1.0, b, Delta, delta)
    print(f"[smex] vs nexi_model.smex_reference (scipy ODE, tex 40, Di 2.5, De 1, f 0.5): max abs diff {np.max(np.abs(s_smex - ref_ode)):.2e}")
    ref_nar = nm.nexi_narrow_signal(40.0, 2.5, 1.0, 0.5, b, Delta - delta / 3.0, n_xi=200)
    s_nar = sig("narrow", 40.0, 0.5, 2.5, 1.0, b, Delta, delta)
    print(f"[narrow] vs nexi_model.nexi_narrow_signal (closed form, t = Delta - delta/3): max abs diff {np.max(np.abs(s_nar - ref_nar)):.2e}")
    print()


def section_separate():
    print("## 1. Separate fits per dataset (nine shells each)")
    for model in MODELS:
        for amp, free in AMP_MODES:
            rows = []
            for col in COLS:
                fr = run_fit(model, [DS[col]], free)
                FITS[(model, amp, col)] = fr
                record("separate", model, amp, col, fr, [col])
                rows.append([col, f"{fr['tex']:.2f}", f"{fr['f']:.3f}", f"{fr['Di']:.3f}", f"{fr['De']:.3f}",
                             f"{fr['amps'][0]:.4f}", f"{efflux(fr['tex'], fr['f']):.2f}", f"{fr['rms']:.5f}",
                             f"{fr['chi2']:.2f}", fr["at"], "yes" if fr["dgt"] else "no"])
            print(f"### model={model}, amplitude={amp}")
            print(md_table(["dataset", "t_ex (ms)", "f", "D_i", "D_e", "a", "(1-f)/t_ex (s^-1)", "RMS", "chi2 (sigma_m)",
                            "at bound", "De>Di"], rows))
            print()


def section_window():
    print("## 2. Window statistic: C2 / CDMD (CDMD mag 2nd-moment as reference; reference time-window ratio 0.64)")
    rows = []
    for model in MODELS:
        for amp, _ in AMP_MODES:
            for subj in ["C2 sub-02", "C2 sub-03"]:
                for tail, suf in TAILS.items():
                    fd = FITS[(model, amp, "CDMD mag 2nd-moment" + suf)]
                    fc = FITS[(model, amp, f"{subj} mag 2nd-moment" + suf)]
                    ed = efflux(fd["tex"], fd["f"])
                    ec = efflux(fc["tex"], fc["f"])
                    rows.append([model, amp, subj, tail, f"{fd['tex']:.2f}", f"{fc['tex']:.2f}",
                                 f"{fc['tex'] / fd['tex']:.3f}", f"{ed:.2f}", f"{ec:.2f}", f"{ec / ed:.3f}"])
    print(md_table(["model", "amplitude", "C2 subject", "tail", "t_ex CDMD (ms)", "t_ex C2 (ms)", "ratio t_ex",
                    "efflux CDMD (s^-1)", "efflux C2 (s^-1)", "ratio efflux"], rows))
    print()


def section_joint():
    print("## 3. Joint fits: one parameter set (t_ex, f, D_i, D_e) for CDMD mag 2nd-moment + one C2 subject (18 shells)")
    for model in MODELS:
        for amp, free in AMP_MODES:
            for subj in ["C2 sub-02", "C2 sub-03"]:
                cd, cc = MAIN["CDMD"], MAIN[subj]
                fj = run_fit(model, [DS[cd], DS[cc]], free)
                sep = FITS[(model, amp, cd)]["chi2"] + FITS[(model, amp, cc)]["chi2"]
                record("joint", model, amp, f"joint {cd} + {cc}", fj, [cd, cc])
                print(f"### model={model}, amplitude={amp}, joint with {subj}")
                print(md_table(["quantity", "value"], [
                    ["t_ex (ms)", f"{fj['tex']:.3f}"], ["f", f"{fj['f']:.4f}"], ["D_i", f"{fj['Di']:.4f}"],
                    ["D_e", f"{fj['De']:.4f}"],
                    ["amplitudes (CDMD; C2)", ";".join(f"{a:.4f}" for a in fj["amps"]) if free else "fixed at 1"],
                    ["efflux (s^-1)", f"{efflux(fj['tex'], fj['f']):.2f}"],
                    ["chi2 joint (sigma_m)", f"{fj['chi2']:.3f}"],
                    ["chi2 sum of two separate fits (sigma_m)", f"{sep:.3f}"],
                    ["chi2 CDMD part / C2 part (joint)", f"{fj['chi2_ds'][0]:.3f} / {fj['chi2_ds'][1]:.3f}"],
                    ["RMS", f"{fj['rms']:.5f}"], ["at bound", fj["at"]], ["De>Di", "yes" if fj["dgt"] else "no"]]))
                print()
                print(md_table(["shell", "CDMD residual (sigma_m)", f"{subj} residual (sigma_m)"], [
                    [SHELL_LABELS[i], f"{fj['res_ds'][0][i]:+.3f}", f"{fj['res_ds'][1][i]:+.3f}"] for i in range(9)]))
                print()


def section_oos():
    print("## 4. Out-of-sample: parameters fitted to one dataset (amplitude fixed, a = 1), predicting another")
    print("Secondary column: the source's own fitted amplitude applied to the target.")
    src_cols = [MAIN["CDMD"], MAIN["C2 sub-02"], MAIN["C2 sub-03"]]
    for model in MODELS:
        rows = []
        for src in src_cols:
            fr = FITS[(model, "fixed", src)]
            frf = FITS[(model, "free", src)]
            for tgt in src_cols:
                if tgt == src:
                    continue
                pa = predict(model, fr, DS[tgt], 1.0)
                pb = predict(model, fr, DS[tgt], frf["amps"][0])
                record("oos", model, "a=1", f"{src} -> {tgt}", pa, [tgt])
                record("oos", model, "a=source-fit", f"{src} -> {tgt}", pb, [tgt])
                rows.append([f"{src} -> {tgt}", f"{fr['tex']:.2f}", f"{fr['f']:.3f}", f"{fr['Di']:.3f}", f"{fr['De']:.3f}",
                             f"{pa['chi2']:.2f}", f"{frf['amps'][0]:.4f}", f"{pb['chi2']:.2f}"])
                print(f"### model={model}: {src} -> {tgt}, per-shell residuals (sigma_m), a=1")
                print(md_table(["shell", "residual (sigma_m)"],
                               [[SHELL_LABELS[i], f"{pa['res_ds'][0][i]:+.3f}"] for i in range(9)]))
                print()
        print(f"### model={model} summary")
        print(md_table(["source -> target", "t_ex (ms)", "f", "D_i", "D_e", "chi2 (a=1)", "source a", "chi2 (source a)"],
                       rows))
        print()


def section_profile():
    print("## 5. Profile chi2 versus t_ex (other parameters re-optimised; chi2 in sigma_m units)")
    prof_cols = [MAIN["CDMD"], MAIN["C2 sub-02"], MAIN["C2 sub-03"]]
    short = ["CDMD", "C2 sub-02", "C2 sub-03"]
    for model in MODELS:
        for amp, free in AMP_MODES:
            rows = []
            minima = {}
            for t in TEX_GRID:
                row = [t]
                for col, sn in zip(prof_cols, short):
                    fr = run_fit(model, [DS[col]], free, tex_fixed=float(t))
                    record("profile", model, amp, f"{col} @ t_ex={t}", fr, [col])
                    row += [f"{fr['chi2']:.2f}", f"{fr['f']:.3f}", f"{fr['Di']:.3f}", f"{fr['De']:.3f}"]
                    if sn not in minima or fr["chi2"] < minima[sn][1]:
                        minima[sn] = (t, fr["chi2"])
                rows.append(row)
            print(f"### model={model}, amplitude={amp}")
            hdr = ["t_ex (ms)"]
            for sn in short:
                hdr += [f"chi2 {sn}", f"f {sn}", f"D_i {sn}", f"D_e {sn}"]
            print(md_table(hdr, rows))
            print("grid minimum: " + "; ".join(f"{sn} at t_ex={minima[sn][0]} ms (chi2 {minima[sn][1]:.2f})"
                                               for sn in short))
            print()


def main():
    logf = open(LOG, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, logf)
    try:
        print("X4 NEXI / SMEX window-stability test. Signals:", SIGNALS.name, "| sigma_m =", SIGMA)
        print("Models: smex = finite-pulse SMEX (delta, Delta per protocol); narrow = narrow-pulse NEXI (t = Delta - delta/3)")
        print("Efflux (s^-1) = 1000*(1-f)/t_ex with t_ex in ms. Starts: 30 (full fits), 24 (profile).\n")
        checks()
        section_separate()
        section_window()
        section_joint()
        section_oos()
        section_profile()
        pd.DataFrame(ROWS).to_csv(OUTCSV, index=False)
        print(f"wrote {OUTCSV}  ({len(ROWS)} rows)")
    finally:
        sys.stdout = sys.__stdout__
        logf.close()


if __name__ == "__main__":
    main()
