"""One-subject (CDMD sub-002, real-valued) nuisance-robust reanalysis.  Read-only on data; writes to work/one_subject/.

A  CSF check of the b-scale: ADC in eroded ventricles from low-b shells, per Delta.
B  Per-shell thermal noise from odd/even direction halves.
C  Model discrepancy per shell: replicable part of the nine-shell residual (cross-product of half residuals).
D  Protocol comparison (matched shell counts) under three tiers (a=1,alpha=1 | amplitude free | amplitude and alpha free)
   and two likelihoods (sigma_m | measured noise + discrepancy).
E  Stratified alpha profile (diffusivity scale) on shell subsets, region-mean signals, with white matter as a control.
F  Model-free statistics: equal-b and matched-q Delta ratios, low-b apparent diffusivity per Delta.
Run from the repo root:  PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/cdmd_one_subject.py [sub-002]
"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas

SUB = sys.argv[1] if len(sys.argv) > 1 else "sub-002"
OUT = pas.WORK / "one_subject"; OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
t0 = time.time()
z = np.load(pas.WORK / f"cdmd_{SUB}_ses-01_real.npz", allow_pickle=True)
shells = [tuple(s) for s in z["shells"]]; key = {s: i for i, s in enumerate(shells)}
tissues = list(z["tissues"]); tis = z["tissue"]; full = z["full"]; half = z["half"]
GM = tissues[:5]; gm = tis < 5
lib = pas.Lib(pas.WORK / "lib_d8_D19-49_allb_rhoV2x.npz")
print(f"{SUB}: {len(tis)} voxels; library entries {lib.N}; shells {shells}", flush=True)

A8 = [(19., 1500.), (19., 2400.), (19., 3450.), (19., 4750.), (19., 6000.), (49., 2300.), (49., 4250.), (49., 6750.), (49., 9850.)]
LOW = [(19., 350.), (19., 800.), (49., 950.)]
def cols(sh): return [key[s] for s in sh]

# ------------------------------------------------------------------ A: CSF b-scale check
print("\n=== A. CSF (eroded lateral ventricles): ADC from low-b shells (expect ~3.0-3.2 um^2/ms at 37 C if b is right) ===")
c = tis == tissues.index("CSF")
for D, bs in ((19., [50., 350., 800.]), (49., [200., 950.])):
    S = np.array([np.median(full[key[(D, b)]][c]) for b in bs])
    slope = -np.polyfit(np.array(bs), np.log(S), 1)[0] * 1e3
    pair = -np.log(S[-1] / S[0]) / (bs[-1] - bs[0]) * 1e3
    per = [-np.log(np.median(full[key[(D, b)]][c])) / b * 1e3 for b in bs]
    print(f"  Delta {D:.0f}: median S {np.round(S, 4).tolist()} at b {bs}; ADC(fit) {slope:.2f}; ADC(first-last) {pair:.2f}; -ln(S)/b per shell {np.round(per, 2).tolist()}  (n={c.sum()})")

# ------------------------------------------------------------------ B: noise per shell
d = half[:, 0, :] - half[:, 1, :]
sig_shell = np.array([1.4826 * np.median(np.abs(d[i, gm] - np.median(d[i, gm]))) / 2 for i in range(len(shells))])
print("\n=== B. thermal noise of the full shell average (GM voxels), per shell ===")
print("  ", {f"D{int(D)} b{int(b)}": round(float(s), 4) for (D, b), s in zip(shells, sig_shell)})
sig9 = sig_shell[cols(A8)]

# ------------------------------------------------------------------ C: discrepancy
L9 = lib.signals(A8)
m9 = full[cols(A8)].T[gm]; hA = half[cols(A8), 0, :].T[gm]; hB = half[cols(A8), 1, :].T[gm]
chi, idx, _ = pas.profile_chi2(m9, L9, sig9)
pred = L9[idx]
rA, rB = hA - pred, hB - pred
disc2 = np.array([np.mean(rA[:, k] * rB[:, k]) for k in range(9)])          # replicable residual variance (misfit)
disc = np.sign(disc2) * np.sqrt(np.abs(disc2))
print("\n=== C. nine-shell fit: median chi2 at thermal noise, and replicable (model) residual per shell ===")
print(f"   median chi2 {np.median(chi):.1f}; by region:", {r: round(float(np.median(chi[tis[gm] == i])), 1) for i, r in enumerate(GM)})
print("   shell            ", [f"D{int(D)}b{int(b)}" for D, b in A8])
print("   sigma_thermal    ", np.round(sig9, 4).tolist())
print("   discrepancy SD   ", np.round(disc, 4).tolist())
print("   mean residual    ", np.round((m9 - pred).mean(0), 4).tolist())
sig_eff_all = None

# ------------------------------------------------------------------ D: tiers x arms
ARMS = {"D19 x3": [1, 3, 4], "D49 x3": [5, 6, 7], "mixA x3": [1, 4, 6], "mixB x3": [5, 7, 3],
        "D19 x5": [0, 1, 2, 3, 4], "D49 x4": [5, 6, 7, 8], "mix x4": [1, 4, 6, 8], "mix x5a": [0, 2, 4, 6, 8], "mix x5b": [1, 3, 5, 7, 8],
        "all 9": list(range(9))}
ALPH = np.round(np.arange(0.5, 1.1001, 0.1), 2)
TIERS = {"T0 a=1,alpha=1": dict(alphas=(1.0,), amp=None), "T1 amp free": dict(alphas=(1.0,), amp=(0.8, 1.25)),
         "T2 amp+alpha free": dict(alphas=tuple(ALPH), amp=(0.8, 1.25))}
rows = []
for like, sigv in (("sigma_m", np.full(9, pas.SIGMA_M)), ("thermal+disc", np.sqrt(sig9 ** 2 + np.abs(disc2)))):
    for arm, ix in ARMS.items():
        sh = [A8[i] for i in ix]
        for tier, kw in TIERS.items():
            r = pas.posterior_moments(m9[:, ix], lib, sh, sigv[ix], **kw)
            for j in range(len(m9)):
                rows.append(dict(like=like, arm=arm, n=len(ix), tier=tier, region=GM[tis[gm][j]], rho_cv=r["rho_cv"][j], V_cv=r["V_cv"][j],
                                 kio_cv=r["kio_cv"][j], sd_lnrv=r["lnrv_sd"][j], sd_lnvi=r["lnvi_sd"][j], rho=r["rho_mean"][j], V=r["V_mean"][j],
                                 kio=r["kio_mean"][j], vi=np.exp(r["lnvi_mean"][j]), alpha=r["alpha_mean"][j], alpha_sd=r["alpha_sd"][j]))
        print(f"   D: {like} / {arm} done  t={time.time()-t0:.0f}s", flush=True)
dfD = pd.DataFrame(rows); dfD.to_csv(OUT / f"D_tiers_arms_{SUB}.csv", index=False)
print("\n=== D. posterior width by protocol and tier (median over 600 GM voxels) ===")
for like in ("sigma_m", "thermal+disc"):
    for col in ("rho_cv", "V_cv", "kio_cv", "sd_lnrv"):
        t = dfD[dfD.like == like].groupby(["arm", "tier"])[col].median().unstack("tier").loc[list(ARMS)][list(TIERS)]
        print(f"\n--- likelihood {like}: {col} ---"); print(t.round(3).to_string())
t = dfD[(dfD.arm == "all 9")].groupby(["like", "tier", "region"])[["kio", "rho", "V", "vi", "alpha", "alpha_sd"]].median()
print("\n--- nine-shell posterior means by tier and region ---"); print(t.round(3).to_string())

# ------------------------------------------------------------------ E: stratified alpha profile on region-mean signals
print("\n=== E. stratified profile of the diffusivity scale alpha on region-mean signals (chi2 in units of sigma_m; amplitude fixed / free) ===")
SUBSETS = {"nine (b>=1500)": A8, "nine + low b (12)": LOW[:2] + A8[:5] + LOW[2:] + A8[5:],
           "low/mid b<=3450 (7)": [(19., 350.), (19., 800.), (19., 1500.), (19., 2400.), (19., 3450.), (49., 950.), (49., 2300.)],
           "high b>=3450 (6)": [(19., 3450.), (19., 4750.), (19., 6000.), (49., 4250.), (49., 6750.), (49., 9850.)],
           "Delta19 only (7)": [(19., 350.), (19., 800.), (19., 1500.), (19., 2400.), (19., 3450.), (19., 4750.), (19., 6000.)],
           "Delta49 only (5)": [(49., 950.), (49., 2300.), (49., 4250.), (49., 6750.), (49., 9850.)]}
AL2 = np.round(np.arange(0.40, 1.3001, 0.05), 2)
rowsE = []
regs = GM + ["cerebral_WM", "thalamus"]
for name, sh in SUBSETS.items():
    M = np.stack([full[cols(sh)][:, tis == tissues.index(r)].mean(1) for r in regs])     # (n_reg, k) region means
    for mode, amp in (("a=1", None), ("a free", (0.8, 1.25))):
        C = np.zeros((len(AL2), len(regs))); P = {}
        for ia, al in enumerate(AL2):
            if max(b for _, b in sh) * al > 12000: C[ia] = np.nan; continue
            L = lib.signals(sh, al)
            c_, i_, a_ = pas.profile_chi2(M, L, np.full(len(sh), pas.SIGMA_M), amp)
            C[ia] = c_; tp = lib.true_params(al)
            P[ia] = (a_, tp["kio"][i_], tp["rho"][i_], tp["V"][i_], tp["vi"][i_])
        for j, r in enumerate(regs):
            ib = int(np.nanargmin(C[:, j])); i1 = int(np.argmin(np.abs(AL2 - 1.0)))
            inside = AL2[np.flatnonzero(C[:, j] <= np.nanmin(C[:, j]) + 1.0)]
            rowsE.append(dict(subset=name, mode=mode, region=r, alpha_best=AL2[ib], alpha_lo=inside.min(), alpha_hi=inside.max(),
                              chi2_best=C[ib, j], chi2_alpha1=C[i1, j], amp=P[ib][0][j], kio=P[ib][1][j], rho=P[ib][2][j], V=P[ib][3][j], vi=P[ib][4][j],
                              kio_a1=P[i1][1][j], V_a1=P[i1][3][j], vi_a1=P[i1][4][j]))
dfE = pd.DataFrame(rowsE); dfE.to_csv(OUT / f"E_alpha_profile_{SUB}.csv", index=False)
for mode in ("a=1", "a free"):
    t = dfE[dfE["mode"] == mode].pivot(index="subset", columns="region", values="alpha_best").loc[list(SUBSETS)][regs]
    print(f"\n--- best alpha, {mode} ---"); print(t.to_string())
    t = dfE[dfE["mode"] == mode].assign(rng=lambda d: d.alpha_lo.astype(str) + "-" + d.alpha_hi.astype(str)).pivot(index="subset", columns="region", values="rng").loc[list(SUBSETS)][regs]
    print(f"--- alpha range within +1 chi2 (sigma_m units), {mode} ---"); print(t.to_string())
print("\n--- detail: nine + low b (12 shells) ---")
print(dfE[dfE.subset == "nine + low b (12)"].round(3).to_string(index=False))
print("\n--- detail: nine (b>=1500) ---")
print(dfE[dfE.subset == "nine (b>=1500)"].round(3).to_string(index=False))

# ------------------------------------------------------------------ F: model-free statistics
print("\n=== F. model-free statistics (region-mean signals) ===")
def rm(D, b, r): return float(full[key[(D, b)]][tis == tissues.index(r)].mean())
rowsF = []
for r in regs:
    eq = rm(49., 4250., r) / np.exp(np.interp(4250., [3450., 4750.], np.log([rm(19., 3450., r), rm(19., 4750., r)])))
    q1 = rm(49., 4250., r) / rm(19., 1500., r); q2 = rm(49., 9850., r) / rm(19., 3450., r)
    d19 = -np.log(rm(19., 800., r) / rm(19., 350., r)) / 450 * 1e3; d49 = -np.log(rm(49., 950., r)) / 950 * 1e3; d19b = -np.log(rm(19., 800., r)) / 800 * 1e3
    rowsF.append(dict(region=r, eq_b4250=eq, matched_q_1500_4250=q1, matched_q_3450_9850=q2, Dlow_D19_350to800=d19, Dlow_D19_0to800=d19b, Dlow_D49_0to950=d49))
dfF = pd.DataFrame(rowsF); print(dfF.round(3).to_string(index=False))
# library predictions for the matched-q ratios at the fitted nine-shell geometry, as a function of k_io
print("   library prediction at the cortical nine-shell geometry (nearest node), k_io = 0 / 30 / 60 / 90:")
node = lib.node(1.14, 0.76); o = np.argsort(lib.kio[node]); nd = node[o]
Ls = lib.signals([(19., 1500.), (49., 4250.), (19., 3450.), (49., 9850.)])[nd]
for kk in (0, 30, 60, 90):
    j = int(np.argmin(np.abs(lib.kio[nd] - kk)))
    print(f"     k_io {lib.kio[nd][j]:.0f}: S49(4250)/S19(1500) = {Ls[j,1]/Ls[j,0]:.3f}; S49(9850)/S19(3450) = {Ls[j,3]/Ls[j,2]:.3f}")
print(f"total {time.time()-t0:.0f}s")
