"""Four diffusion times at identical b-values: CDMD (t = 16.3, 46.3 ms) + Connectome 2.0 (t = 11.0, 28.0 ms).
Uses the class-median signals written by window_test.py (work/window_test_signals.csv).

1. Model-free: signal versus effective diffusion time t = Delta - delta/3 at fixed b (log-linear interpolation in b inside a
   dataset where the shells differ), power-law exponent nu in S ~ t^-nu, and whether the two datasets lie on one line.
2. Can ANY single library entry (one cell size, density, exchange rate) describe all four diffusion times?  Joint fit of the
   18 shells with one entry (amplitude fixed, or one free amplitude per dataset to absorb TE/cohort scale), compared with the
   two separate fits.
Run: PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/time_dependence.py sub-02 [sub-03]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
subs = sys.argv[1:] or ["sub-02"]
S = pd.read_csv(pas.WORK / "window_test_signals.csv", index_col=0)
BS = np.array([1500., 2400., 3450., 4750., 6000.]); BL = np.array([2300., 4250., 6750., 9850.])
T = {"C2 short": 13 - 2.0, "CDMD short": 19 - 8 / 3, "C2 long": 30 - 2.0, "CDMD long": 49 - 8 / 3}
libC = pas.Lib(pas.WORK / "lib_d8_D19-49_allb_rhoV2x.npz"); lib2 = pas.Lib(pas.WORK / "lib_d6_D13-30_allb_rhoV2x.npz")
shC = [(19., b) for b in BS] + [(49., b) for b in BL]; sh2 = [(13., b) for b in BS] + [(30., b) for b in BL]
LC, L2 = libC.signals(shC), lib2.signals(sh2)


def at_b(sig9, b):
    """(short, long) signal at b by log-linear interpolation along b within the short and the long shell sets."""
    return float(np.exp(np.interp(b, BS, np.log(sig9[:5])))), float(np.exp(np.interp(b, BL, np.log(sig9[5:]))))


SETS = [("all rule voxels", "CDMD mag 2nd-moment", "C2 {} mag 2nd-moment"), ("cortex-like tail", "CDMD mag 2nd-moment [cortex-like tail]", "C2 {} mag 2nd-moment [cortex-like tail]"),
        ("striatum-like tail", "CDMD mag 2nd-moment [striatum-like tail]", "C2 {} mag 2nd-moment [striatum-like tail]"),
        ("all rule voxels, Rician-mean correction", "CDMD mag rice-mean", "C2 {} mag rice-mean"),
        ("all rule voxels, CDMD real-valued", "CDMD real", "C2 {} mag 2nd-moment")]
print("=== 1. signal versus diffusion time at fixed b (class medians) ===")
rows = []
for name, cC, c2 in SETS:
    for sub in subs:
        a = S[cC].values; b_ = S[c2.format(sub)].values
        for b in (2400., 4250., 6000.):
            cs, cl = at_b(a, b); xs, xl = at_b(b_, b)
            t = np.array([T["C2 short"], T["CDMD short"], T["C2 long"], T["CDMD long"]]); s = np.array([xs, cs, xl, cl])
            p = np.polyfit(np.log(t), np.log(s), 1); res = np.log(s) - np.polyval(p, np.log(t))
            nu_c = -np.log(cl / cs) / np.log(T["CDMD long"] / T["CDMD short"]); nu_2 = -np.log(xl / xs) / np.log(T["C2 long"] / T["C2 short"])
            rows.append(dict(set=name, sub=sub, b=b, S_t11=xs, S_t16=cs, S_t28=xl, S_t46=cl, nu_all4=-p[0], nu_within_CDMD=nu_c, nu_within_C2=nu_2,
                             max_abs_resid_pct=100 * np.abs(res).max(), dataset_offset_pct=100 * (res[[1, 3]].mean() - res[[0, 2]].mean())))
df = pd.DataFrame(rows); df.to_csv(pas.WORK / "time_dependence_modelfree.csv", index=False); print(df.round(4).to_string(index=False))

print("\n=== library prediction of the same quantities at the CDMD-fitted entry (fixed cell) ===")
m = S["CDMD mag 2nd-moment"].values
c, i, _ = pas.profile_chi2(m[None, :], LC, np.full(9, pas.SIGMA_M)); e = int(i[0])
print(f"   entry: k_io {libC.kio[e]:.0f}, rho {libC.rho[e]:.3f}, V {libC.V[e]:.3f}, v_i {libC.vi[e]:.3f}")
for b in (2400., 4250., 6000.):
    cs, cl = at_b(LC[e], b); xs, xl = at_b(L2[e], b)
    print(f"   b {b:.0f}: model S at t = 11 / 16.3 / 28 / 46.3 ms: {xs:.4f} / {cs:.4f} / {xl:.4f} / {cl:.4f}")

print("\n=== 2. one library entry for all four diffusion times? (chi2 in sigma_m units; 18 shells) ===")
sig = np.full(9, pas.SIGMA_M); out = []
def chimat(mv, L, amp):
    X = mv / sig; Y = L / sig; XX = (X ** 2).sum(); YY = (Y ** 2).sum(1); XY = Y @ X
    a = np.ones_like(XY) if amp is None else np.clip(XY / YY, amp[0], amp[1])
    return np.clip(XX - 2 * a * XY + a * a * YY, 0, None), a
for name, cC, c2 in SETS[:4]:
    for sub in subs:
        mC = S[cC].values; m2 = S[c2.format(sub)].values
        for mode, amp in (("a=1", None), ("one amplitude per dataset", (0.8, 1.25))):
            cC_, aC = chimat(mC, LC, amp); c2_, a2 = chimat(m2, L2, amp)
            j = int(np.argmin(cC_ + c2_)); iC = int(np.argmin(cC_)); i2 = int(np.argmin(c2_))
            out.append(dict(set=name, sub=sub, mode=mode, chi2_joint=cC_[j] + c2_[j], chi2_separate=cC_[iC] + c2_[i2], joint_kio=libC.kio[j], joint_rho=libC.rho[j],
                            joint_V=libC.V[j], joint_vi=libC.vi[j], amp_CDMD=aC[j], amp_C2=a2[j], chi2_joint_CDMD_part=cC_[j], chi2_joint_C2_part=c2_[j],
                            V_CDMD_only=libC.V[iC], V_C2_only=lib2.V[i2], k_CDMD_only=libC.kio[iC], k_C2_only=lib2.kio[i2]))
            if name == "all rule voxels":
                print(f"   {sub} {mode}: residuals/sigma_m at the joint entry  CDMD {np.round((mC - aC[j] * LC[j]) / pas.SIGMA_M, 2).tolist()}  C2 {np.round((m2 - a2[j] * L2[j]) / pas.SIGMA_M, 2).tolist()}")
o = pd.DataFrame(out); o.to_csv(pas.WORK / "time_dependence_jointfit.csv", index=False); print(o.round(3).to_string(index=False))
