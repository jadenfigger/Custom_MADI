"""Preprocessed-data test of the Connectome 2.0 volume shift (12 Nov 2026).  Decision rule: work/PREPROCESSED_TEST_PREREGISTRATION.md.

Runs window_test_matched.process unchanged for C2 sub-02, sub-03, sub-01 raw and sub-01 preprocessed; adds raw-level-sigma
variants for the preprocessed file (P-rawsig, sigma divided by R_sigma from work/c2_sub01_noise_diag.json); writes the fits and
signal tables; prints the tables (a)-(h).  Analysis choices are those of window_test / window_test_matched.

  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/window_test_preproc.py > analysis/post_abstract_strategy/work/preproc_test.log 2>&1
"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas
import window_test as wt
import window_test_matched as wtm

pd.set_option("display.width", 320); pd.set_option("display.max_columns", 80); pd.set_option("display.max_colwidth", 60)
pd.set_option("display.max_rows", 500)
BS, BL = wt.BS, wt.BL
sh2 = [(13., b) for b in BS] + [(30., b) for b in BL]
SHL = wtm.SHELL_LABELS
MODES = ("a=1", "a free")
LEVELS = ("class median", "voxel MAP median", "voxel posterior-mean median")
t0 = time.time()
lib2 = pas.Lib(pas.WORK / "lib_d6_D13-30_allb_rhoV2x.npz")

# ------------------------------------------------------------------ A: unchanged process() for four labels
LABELS = [("C2 sub-02", "c2_sub-02_maps.npz"), ("C2 sub-03", "c2_sub-03_maps.npz"),
          ("C2 sub-01raw", "c2raw_sub-01_maps.npz"), ("C2 sub-01pre", "c2pre_sub-01_maps.npz")]
res = {}
for lab, fn in LABELS:
    print(f"\n######## process {lab} ({fn}) ########", flush=True)
    res[lab] = wtm.process(lab, pas.WORK / fn, lib2, 13., 30., "mag")
    print(f"   t={time.time() - t0:.0f}s", flush=True)
rows = []; sigall = {}
for lab, _ in LABELS:
    rows += res[lab]["rows"]; sigall.update(res[lab]["sig"])

# ------------------------------------------------------------------ B: P-rawsig variants for the preprocessed file
R = json.load(open(pas.WORK / "c2_sub01_noise_diag.json"))["R_sigma"]
print(f"\n######## B: raw-level sigma variants, sub-01pre; R_sigma = {R:.6f} (from c2_sub01_noise_diag.json) ########")
z = np.load(pas.WORK / "c2pre_sub-01_maps.npz", allow_pickle=True)
sh = [(float(d), float(b)) for d, b in z["shells"]]
c9 = [wtm.find(sh, D, B) for D, B in sh2]
b0 = z["b0"]
mask = b0 > 0.3 * np.percentile(b0, 98)
mask = ndi.binary_erosion(ndi.binary_fill_holes(mask), iterations=2)
idx = np.flatnonzero(mask.ravel())
i50 = wtm.find(sh, 13., 50.); n50 = int(z["n_dirs"][i50]); hd = z["halfdiff"][i50].astype(float)
with np.errstate(invalid="ignore"):
    sigmap = np.sqrt(ndi.uniform_filter(hd ** 2, 5)) * np.sqrt(n50) / 2
sg = sigmap.ravel()[idx]
mean = z["mean"][c9].reshape(9, -1)[:, idx].astype(float)
msq = z["msq"][c9].reshape(9, -1)[:, idx].astype(float)
cor_own = wt.corrections(mean, msq, sg)
r_own = wt.class_rule(cor_own["2nd-moment"][0], cor_own["2nd-moment"][3])
n_A = res["C2 sub-01pre"]["info"]["n_class"]
assert int(r_own.sum()) == n_A, (int(r_own.sum()), n_A)
print(f"   own-sigma class voxels {int(r_own.sum())} == step A n_class {n_A}: OK")
sgr = sg / R
cor_raw = wt.corrections(mean, msq, sgr)
rowsB = []; sigB = {}
sigB["C2 sub-01pre mag rice-mean rawsig"] = wt.fit_set("C2 sub-01pre (rule voxels)", cor_raw["rice-mean"][:, r_own].T, lib2, sh2, rowsB, "mag rice-mean rawsig")
sigB["C2 sub-01pre mag 2nd-moment rawsig"] = wt.fit_set("C2 sub-01pre (rule voxels)", cor_raw["2nd-moment"][:, r_own].T, lib2, sh2, rowsB, "mag 2nd-moment rawsig")
r2 = wt.class_rule(cor_raw["rice-mean"][0], cor_raw["rice-mean"][3])
print(f"   rawsig rule (rice-mean, raw sigma) class voxels: {int(r2.sum())}; overlap with own rule (r_own & r2): {int((r_own & r2).sum())}")
sigB["C2 sub-01pre mag rice-mean rawsig (rawsig rule)"] = wt.fit_set("C2 sub-01pre (rawsig rule voxels)", cor_raw["rice-mean"][:, r2].T, lib2, sh2, rowsB, "mag rice-mean rawsig")
for lo, hi, nm in wtm.TAILS:
    b = r_own & (cor_raw["rice-mean"][3] >= lo) & (cor_raw["rice-mean"][3] < hi)
    print(f"   rawsig tail {nm}: {int(b.sum())} voxels")
    sigB[f"C2 sub-01pre mag rice-mean rawsig [{nm}]"] = wt.fit_set(f"C2 sub-01pre rawsig [{nm}]", cor_raw["rice-mean"][:, b].T, lib2, sh2, rowsB, "mag rice-mean rawsig")
for rr in rowsB:
    rr["label"] = "C2 sub-01pre"
rows += rowsB
del z, mean, msq, cor_own, cor_raw, sigmap, hd

# ------------------------------------------------------------------ C: save fits and signals
df = pd.DataFrame(rows)
df.to_csv(pas.WORK / "preproc_test_fits.csv", index=False)
allsig = dict(sigall); allsig.update(sigB)
S = pd.DataFrame(allsig, index=SHL)
old_sig = pd.read_csv(pas.WORK / "window_test_matched_signals.csv", index_col=0)
assert list(old_sig.index) == SHL, list(old_sig.index)
for c in old_sig.columns:
    if c.startswith("CDMD"):
        S[c] = old_sig[c].values
S.to_csv(pas.WORK / "preproc_test_signals.csv")
oldf = pd.read_csv(pas.WORK / "window_test_matched_fits.csv")
print(f"\nsaved preproc_test_fits.csv ({len(df)} rows) and preproc_test_signals.csv ({S.shape[1]} columns)")

# ------------------------------------------------------------------ D: tables
print("\n##### (a) per label: mask, class voxels, per correction, sigma, tails, csf-like")
a = []
for lab, _ in LABELS:
    inf = res[lab]["info"]
    a.append(dict(label=lab, mask_voxels=inf["n_mask"], class_voxels=inf["n_class"], rule_on=inf["rule_on"], median_sigma_class=round(inf["sig_med"], 5),
                  NaN_sigma_mask=inf["n_nan_sigma"], cortex_tail=inf["n_tail"]["cortex-like tail"], striatum_tail=inf["n_tail"]["striatum-like tail"],
                  csf_like=inf["csf_n"], csf_median_ADC=round(inf["csf_adc_median"], 4), csf_p90=round(inf["csf_adc_p90"], 4),
                  **{f"class n ({k})": v for k, v in inf["class_by_corr"].items()}))
print(pd.DataFrame(a).to_string(index=False))
print(f"   P-own class voxels {n_A}; P-rawsig (rice-mean, raw sigma) rule class voxels {int(r2.sum())}; overlap {int((r_own & r2).sum())}")
print(f"   sub-01pre mask voxels {res['C2 sub-01pre']['info']['n_mask']} (own mask; step-0 mask as in process)")

print("\n##### (b) class-median nine-shell signals and ratios")
cols_b = ["CDMD mag mag 2nd-moment", "C2 sub-02 mag 2nd-moment", "C2 sub-03 mag 2nd-moment", "C2 sub-01raw mag 2nd-moment",
          "C2 sub-01pre mag 2nd-moment", "C2 sub-01pre mag rice-mean rawsig", "C2 sub-01pre mag none", "C2 sub-01raw mag none"]
Bt = S[cols_b].copy()
print(Bt.round(4).to_string())
rat = pd.DataFrame({
    "pre(none)/raw(none)": S["C2 sub-01pre mag none"] / S["C2 sub-01raw mag none"],
    "pre(2nd own)/raw(2nd)": S["C2 sub-01pre mag 2nd-moment"] / S["C2 sub-01raw mag 2nd-moment"],
    "pre(rice rawsig)/raw(rice)": S["C2 sub-01pre mag rice-mean rawsig"] / S["C2 sub-01raw mag rice-mean"],
    "raw(2nd)/mean(sub02,sub03 2nd)": S["C2 sub-01raw mag 2nd-moment"] / (0.5 * (S["C2 sub-02 mag 2nd-moment"] + S["C2 sub-03 mag 2nd-moment"])),
}, index=SHL)
print("per-shell ratios:"); print(rat.round(4).to_string())

print("\n##### (c) all fits per level and mode")
for lev in LEVELS:
    for mode in MODES:
        d = df[(df.level == lev) & (df["mode"] == mode)]
        print(f"\n--- {lev}, {mode} ---")
        print(d[["set", "data", "n", "kio", "rho", "V", "vi", "amp", "chi2"]].round(4).to_string(index=False))

# variants for (d)-(g)
VARS = [(f"{lab} mag {c}", f"{lab} (rule voxels)", f"mag {c}") for lab in ("C2 sub-02", "C2 sub-03", "C2 sub-01raw") for c in ("2nd-moment", "rice-mean", "none")]
VARS += [("C2 sub-01pre P-own (mag 2nd-moment)", "C2 sub-01pre (rule voxels)", "mag 2nd-moment"),
         ("C2 sub-01pre P-rawsig (mag rice-mean rawsig)", "C2 sub-01pre (rule voxels)", "mag rice-mean rawsig"),
         ("C2 sub-01pre P-none (mag none)", "C2 sub-01pre (rule voxels)", "mag none"),
         ("C2 sub-01pre mag rice-mean (own sigma)", "C2 sub-01pre (rule voxels)", "mag rice-mean"),
         ("C2 sub-01pre mag 2nd-moment rawsig", "C2 sub-01pre (rule voxels)", "mag 2nd-moment rawsig"),
         ("C2 sub-01pre rice-mean rawsig, rawsig rule voxels", "C2 sub-01pre (rawsig rule voxels)", "mag rice-mean rawsig")]
VARS = [(nm, st.replace(" (rule voxels)", " (rule voxels)"), dt) for nm, st, dt in VARS]
FLAGS = ("le_0.65", "ge_0.85")


def ratio_table(level):
    out = []
    for mode in MODES:
        c = wtm.get(oldf, "CDMD mag (rule voxels)", "mag 2nd-moment", mode, level)
        for nm, st, dt in VARS:
            x = wtm.get(df, st, dt, mode, level)
            vr = x.V / c.V
            out.append(dict(level=level, mode=mode, variant=nm, set=st, data=dt, n=int(x.n), kio=x.kio, rho=x.rho, V=x.V, vi=x.vi, amp=x.amp, chi2=x.chi2,
                            V_CDMD=c.V, kio_CDMD=c.kio, V_ratio=vr, k_ratio=x.kio / c.kio, **{FLAGS[0]: bool(vr <= 0.65), FLAGS[1]: bool(vr >= 0.85)}))
    return pd.DataFrame(out)


print("\n##### (d) PRIMARY TABLE; denominators from window_test_matched_fits.csv (set 'CDMD mag (rule voxels)', data 'mag 2nd-moment')")
for mode in MODES:
    c = wtm.get(oldf, "CDMD mag (rule voxels)", "mag 2nd-moment", mode, "class median")
    print(f"   CDMD class median {mode}: V {c.V:.4f}  kio {c.kio}  entry {int(c.entry)}  n {int(c.n)}")
D_all = []
for lev in LEVELS:
    T = ratio_table(lev); D_all.append(T)
    for mode in MODES:
        t = T[T["mode"] == mode]
        print(f"\n--- (d) level '{lev}', {mode} (V_ratio = V / V_CDMD({mode}); k_ratio = kio / kio_CDMD({mode})) ---")
        print(t[["variant", "n", "kio", "rho", "V", "vi", "amp", "chi2", "V_ratio", "k_ratio", "le_0.65", "ge_0.85"]].round(4).to_string(index=False))
RATIOS = pd.concat(D_all, ignore_index=True)
RATIOS.insert(0, "table", "d")
RATIOS.to_csv(pas.WORK / "preproc_test_ratios.csv", index=False)

print("\n##### (e) WITHIN-SUBJECT: sub-01pre / sub-01raw")
PAIRS = [("P-own vs raw 2nd-moment", ("C2 sub-01pre (rule voxels)", "mag 2nd-moment"), ("C2 sub-01raw (rule voxels)", "mag 2nd-moment")),
         ("P-rawsig vs raw rice-mean", ("C2 sub-01pre (rule voxels)", "mag rice-mean rawsig"), ("C2 sub-01raw (rule voxels)", "mag rice-mean")),
         ("P-none vs raw none", ("C2 sub-01pre (rule voxels)", "mag none"), ("C2 sub-01raw (rule voxels)", "mag none"))]
e_rows = []
for lev in LEVELS:
    for mode in MODES:
        for nm, (sp, dp), (sr, dr) in PAIRS:
            p = wtm.get(df, sp, dp, mode, lev); r_ = wtm.get(df, sr, dr, mode, lev)
            e_rows.append(dict(level=lev, mode=mode, pair=nm, V_pre=p.V, V_raw=r_.V, V_pre_over_raw=p.V / r_.V, kio_pre=p.kio, kio_raw=r_.kio,
                               kio_pre_over_raw=p.kio / r_.kio))
E = pd.DataFrame(e_rows)
print(E.round(4).to_string(index=False))

print("\n##### (f) OUT OF SAMPLE")
ce = wtm.get(oldf, "CDMD mag (rule voxels)", "mag 2nd-moment", "a=1", "class median")
e = int(ce.entry)
pred = lib2.signals(sh2)[e]
print(f"   CDMD a=1 class-median entry {e}: lib2 kio {lib2.kio[e]}, rho {lib2.rho[e]:.4f}, V {lib2.V[e]:.4f}, vi {lib2.vi[e]:.4f}")
print("   predicted nine signals:", np.round(pred, 4).tolist())
oos = [("C2 sub-02 mag 2nd-moment", "C2 sub-02 (rule voxels)", "mag 2nd-moment"),
       ("C2 sub-03 mag 2nd-moment", "C2 sub-03 (rule voxels)", "mag 2nd-moment"),
       ("C2 sub-01raw mag 2nd-moment", "C2 sub-01raw (rule voxels)", "mag 2nd-moment"),
       ("C2 sub-01pre mag 2nd-moment", "C2 sub-01pre (rule voxels)", "mag 2nd-moment"),
       ("C2 sub-01pre mag rice-mean rawsig", "C2 sub-01pre (rule voxels)", "mag rice-mean rawsig"),
       ("C2 sub-01pre mag none", "C2 sub-01pre (rule voxels)", "mag none")]
for col, st, dt in oos:
    m = S[col].values.astype(float)
    chi_oos = float(np.sum(((m - pred) / pas.SIGMA_M) ** 2))
    own = wtm.get(df, st, dt, "a=1", "class median")
    resid = (m - pred) / pas.SIGMA_M
    print(f"   {col}: chi2_oos {chi_oos:.3f}; own a=1 class-median chi2 {own.chi2:.3f}")
    print("      residuals/sigma_m:", np.round(resid, 3).tolist())

print("\n##### (g) TAILS: class median; V_ratio vs CDMD tail rows (old CSV)")
g = []
for nm in ("cortex-like tail", "striatum-like tail"):
    for mode in MODES:
        for lab, st, dt in [("C2 sub-02", f"C2 sub-02 [{nm}]", "mag 2nd-moment"), ("C2 sub-03", f"C2 sub-03 [{nm}]", "mag 2nd-moment"),
                            ("C2 sub-01raw", f"C2 sub-01raw [{nm}]", "mag 2nd-moment"), ("C2 sub-01pre P-own", f"C2 sub-01pre [{nm}]", "mag 2nd-moment"),
                            ("C2 sub-01pre P-rawsig", f"C2 sub-01pre rawsig [{nm}]", "mag rice-mean rawsig")]:
            x = wtm.get(df, st, dt, mode, "class median")
            c = wtm.get(oldf, f"CDMD mag [{nm}]", "mag 2nd-moment", mode, "class median")
            g.append(dict(tail=nm, mode=mode, variant=lab, n=int(x.n), kio=x.kio, V=x.V, CDMD_n=int(c.n), CDMD_V=c.V, CDMD_kio=c.kio,
                          V_ratio=x.V / c.V, k_ratio=x.kio / c.kio))
G = pd.DataFrame(g)
print(G.round(4).to_string(index=False))

print("\n##### (h) SANITY")
ok_all = True
for lab, nexp, kexp, vexp in (("C2 sub-02", 38772, 70., 0.402), ("C2 sub-03", 40798, 90., 0.372)):
    f = wtm.get(df, f"{lab} (rule voxels)", "mag 2nd-moment", "a=1", "class median")
    ok = (int(f.n) == nexp) and (f.kio == kexp) and (round(f.V, 3) == vexp)
    ok_all &= ok
    print(f"   {lab}: class voxels {int(f.n)} (expect {nexp}); class-median a=1 mag 2nd-moment kio {f.kio} (expect {kexp:.0f}); "
          f"V {f.V:.3f} (expect {vexp:.3f})  -> {'PASS' if ok else 'FAIL'}")
print(f"   overall: {'PASS' if ok_all else 'FAIL'}")
print(f"\ntotal {time.time() - t0:.0f}s")
