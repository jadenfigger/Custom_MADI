"""Window-tracking test: Connectome 2.0 ds007739 (delta 6, Delta 13/30 ms) versus CDMD (delta 8, Delta 19/49 ms), identical b-values.

Both datasets go through the same magnitude pipeline (per-voxel noise from the odd/even split of the b = 50 shell, noise-floor
correction, the same grey-matter-like voxel rule) and are fitted with their own protocol-matched library.  The CDMD
real-valued data of the same voxels are fitted as a reference.  Decision rule: work/WINDOW_TEST_PREREGISTRATION.md.
Run: PYTHONUTF8=1 python analysis/post_abstract_strategy/probes/window_test.py sub-02 [sub-03]
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from scipy.special import ive
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pas

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 70)
BS = [1500., 2400., 3450., 4750., 6000.]; BL = [2300., 4250., 6750., 9850.]
NU = np.linspace(0, 60, 60001)
_x = -NU ** 2 / 2; RM = np.sqrt(np.pi / 2) * ((1 - _x) * ive(0, -_x / 2) - _x * ive(1, -_x / 2))


def rice_invert(mean, sig):
    return np.interp(mean / sig, RM, NU) * sig


def corrections(mean, msq, sig):
    """mean, msq: (k, n) per shell and voxel; sig: (n,) per-volume noise.  Returns dict of (k, n) corrected signals."""
    return {"none": mean, "2nd-moment": np.sqrt(np.clip(msq - 2 * sig[None, :] ** 2, 0, None)), "rice-mean": rice_invert(mean, sig[None, :])}


def class_rule(s1500, s4750):
    d = -np.log(np.clip(s1500, 1e-6, None)) / 1.5
    return (d >= 0.55) & (d <= 0.95) & (s4750 < 0.115) & (s4750 > 0.04)


def fit_set(name, sig9, lib, shells, rows, tag):
    """sig9: (n_vox, 9) signals.  Class-median fit and voxelwise fits (profile; posterior mean at sigma_m)."""
    L = lib.signals(shells); s = np.full(len(shells), pas.SIGMA_M)
    med = np.median(sig9, 0)[None, :]
    for mode, amp in (("a=1", None), ("a free", (0.8, 1.25))):
        c, i, a = pas.profile_chi2(med, L, s, amp)
        rows.append(dict(set=name, data=tag, level="class median", mode=mode, n=len(sig9), kio=lib.kio[i[0]], rho=lib.rho[i[0]], V=lib.V[i[0]], vi=lib.vi[i[0]],
                         amp=a[0], chi2=c[0], entry=int(i[0])))
        sub = sig9 if len(sig9) <= 1500 else sig9[np.random.default_rng(1).choice(len(sig9), 1500, replace=False)]
        cc, ii, aa = [], [], []
        for c0 in range(0, len(sub), 150):
            c_, i_, a_ = pas.profile_chi2(sub[c0:c0 + 150], L, s, amp); cc.append(c_); ii.append(i_); aa.append(a_)
        ii = np.concatenate(ii)
        rows.append(dict(set=name, data=tag, level="voxel MAP median", mode=mode, n=len(sub), kio=np.median(lib.kio[ii]), rho=np.median(lib.rho[ii]),
                         V=np.median(lib.V[ii]), vi=np.median(lib.vi[ii]), amp=np.median(np.concatenate(aa)), chi2=np.median(np.concatenate(cc)), entry=-1))
        pm = pas.posterior_moments(sub, lib, shells, s, amp=amp)
        rows.append(dict(set=name, data=tag, level="voxel posterior-mean median", mode=mode, n=len(sub), kio=np.median(pm["kio_mean"]), rho=np.median(pm["rho_mean"]),
                         V=np.median(pm["V_mean"]), vi=np.median(np.exp(pm["lnvi_mean"])), amp=np.nan, chi2=np.nan, entry=-1))
    return med[0]


def main(subs):
    t0 = time.time()
    libC = pas.Lib(pas.WORK / "lib_d8_D19-49_allb_rhoV2x.npz"); lib2 = pas.Lib(pas.WORK / "lib_d6_D13-30_allb_rhoV2x.npz")
    shC = [(19., b) for b in BS] + [(49., b) for b in BL]; sh2 = [(13., b) for b in BS] + [(30., b) for b in BL]
    rows = []; sigtab = {}
    # ------------------------------------------------------------------ CDMD sub-002 sample: real, and magnitude through the pipeline
    R = np.load(pas.WORK / "cdmd_sub-002_ses-01_real.npz", allow_pickle=True); M = np.load(pas.WORK / "cdmd_sub-002_ses-01_mag.npz", allow_pickle=True)
    shl = [tuple(x) for x in R["shells"]]; key = {x: i for i, x in enumerate(shl)}; T = list(R["tissues"]); tis = R["tissue"]
    c9 = [key[x] for x in shC]
    hd = M["half"][key[(19., 50.)], 0] - M["half"][key[(19., 50.)], 1]; n50 = M["n_dirs"][key[(19., 50.)]].sum()
    sigC = np.zeros(len(tis))
    for i in range(len(T)):
        m = tis == i; sigC[m] = 1.4826 * np.median(np.abs(hd[m] - np.median(hd[m]))) / 2 * np.sqrt(n50)
    corC = corrections(M["full"][c9], M["msq"][c9], sigC)
    print("CDMD sub-002: per-volume sigma by tissue (magnitude b=50 halves):", {T[i]: round(float(sigC[tis == i][0]), 4) for i in range(len(T))})
    print("\n=== pipeline validation on CDMD (same voxels): class-rule voxels, median signal per shell; real-valued vs magnitude corrections ===")
    ruleC = {k: class_rule(v[0], v[3]) for k, v in corC.items()}
    ruleR = class_rule(R["full"][c9][0], R["full"][c9][3])
    print("   voxels passing the rule (of 1086): real", int(ruleR.sum()), {k: int(v.sum()) for k, v in ruleC.items()},
          "| by tissue (2nd-moment):", {T[i]: int((ruleC['2nd-moment'] & (tis == i)).sum()) for i in range(len(T))})
    sel = ruleC["2nd-moment"]                                     # one voxel set for all CDMD variants
    val = pd.DataFrame({"shell": [f"D{int(D)} b{int(b)}" for D, b in shC], "real": np.median(R["full"][c9][:, sel], 1),
                        **{f"mag {k}": np.median(v[:, sel], 1) for k, v in corC.items()}})
    for k in corC: val[f"{k}/real"] = val[f"mag {k}"] / val["real"]
    print(val.round(4).to_string(index=False))
    sigtab["CDMD real"] = fit_set("CDMD sub-002 (rule voxels)", R["full"][c9][:, sel].T, libC, shC, rows, "real")
    for k, v in corC.items():
        sigtab[f"CDMD mag {k}"] = fit_set("CDMD sub-002 (rule voxels)", v[:, sel].T, libC, shC, rows, f"mag {k}")
    for lo, hi, nm in ((0.04, 0.085, "cortex-like tail"), (0.085, 0.115, "striatum-like tail")):
        b = sel & (corC["2nd-moment"][3] >= lo) & (corC["2nd-moment"][3] < hi)
        sigtab[f"CDMD mag 2nd-moment [{nm}]"] = fit_set(f"CDMD sub-002 [{nm}]", corC["2nd-moment"][:, b].T, libC, shC, rows, "mag 2nd-moment")
        sigtab[f"CDMD real [{nm}]"] = fit_set(f"CDMD sub-002 [{nm}]", R["full"][c9][:, b].T, libC, shC, rows, "real")
    # ------------------------------------------------------------------ Connectome 2.0 subjects
    for sub in subs:
        z = np.load(pas.WORK / f"c2_{sub}_maps.npz")
        sh = [tuple(x) for x in z["shells"]]; k2 = {x: i for i, x in enumerate(sh)}
        b0 = z["b0"]; mask = b0 > 0.3 * np.percentile(b0, 98)
        mask = ndi.binary_erosion(ndi.binary_fill_holes(mask), iterations=2)
        n50 = int(z["n_dirs"][k2[(13., 50.)]]); hd2 = z["halfdiff"][k2[(13., 50.)]].astype(float)
        sigmap = np.sqrt(ndi.uniform_filter(hd2 ** 2, 5)) * np.sqrt(n50) / 2
        idx = np.flatnonzero(mask.ravel())
        c9 = [k2[x] for x in sh2]
        mean = z["mean"][c9].reshape(9, -1)[:, idx].astype(float); msq = z["msq"][c9].reshape(9, -1)[:, idx].astype(float); sg = sigmap.ravel()[idx]
        cor = corrections(mean, msq, sg)
        print(f"\n=== {sub}: {mask.sum()} voxels in eroded brain mask; run registration shifts (mm) {np.round(z['shifts'], 2).tolist()} ===")
        # CSF b-scale check
        lo = {b: z["mean"][k2[(13., b)]].ravel()[idx] for b in (50., 350., 800.)}
        d = -np.log(np.clip(lo[800.] / np.clip(lo[350.], 1e-6, None), 1e-6, None)) / 0.45
        csf = (d > 2.5) & (lo[350.] > 0.2)
        print(f"   CSF-like voxels (ADC 350-800 > 2.5): n {int(csf.sum())}; median ADC {np.median(d[csf]):.2f}; 90th pct {np.percentile(d[csf], 90):.2f}"
              f"; D30 from b200-950: {np.median(-np.log(np.clip(z['mean'][k2[(30., 950.)]].ravel()[idx][csf] / z['mean'][k2[(30., 200.)]].ravel()[idx][csf], 1e-6, None)) / 0.75):.2f}")
        for k, v in cor.items():
            r = class_rule(v[0], v[3])
            print(f"   correction {k:10s}: class voxels {int(r.sum())}; median sigma {np.median(sg[r]):.4f}; b0 SNR per volume {1/np.median(sg[r]):.0f}")
        r = class_rule(cor["2nd-moment"][0], cor["2nd-moment"][3])
        for k, v in cor.items():
            sigtab[f"C2 {sub} mag {k}"] = fit_set(f"C2 {sub} (rule voxels)", v[:, r].T, lib2, sh2, rows, f"mag {k}")
        for lo_, hi_, nm in ((0.04, 0.085, "cortex-like tail"), (0.085, 0.115, "striatum-like tail")):
            b = r & (cor["2nd-moment"][3] >= lo_) & (cor["2nd-moment"][3] < hi_)
            sigtab[f"C2 {sub} mag 2nd-moment [{nm}]"] = fit_set(f"C2 {sub} [{nm}]", cor["2nd-moment"][:, b].T, lib2, sh2, rows, "mag 2nd-moment")
        print(f"   t={time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows); df.to_csv(pas.WORK / "window_test_fits.csv", index=False)
    S = pd.DataFrame(sigtab, index=[f"b{int(b)} short" for b in BS] + [f"b{int(b)} long" for b in BL]); S.to_csv(pas.WORK / "window_test_signals.csv")
    print("\n=== class-median signals per shell (short = Delta 19 [CDMD] or 13 [C2]; long = Delta 49 or 30) ==="); print(S.round(4).T.to_string())
    print("\n=== fits ===")
    for lev in ("class median", "voxel MAP median", "voxel posterior-mean median"):
        for mode in ("a=1", "a free"):
            d = df[(df.level == lev) & (df["mode"] == mode)]
            print(f"\n--- {lev}, {mode} ---"); print(d[["set", "data", "n", "kio", "rho", "V", "vi", "amp", "chi2"]].round(3).to_string(index=False))
    # ------------------------------------------------------------------ ratios and the tissue-property prediction
    print("\n=== primary statistic: C2 / CDMD ratios (magnitude, same correction), class-median fits ===")
    out = []
    for cor_ in ("2nd-moment", "rice-mean", "none"):
        for mode in ("a=1", "a free"):
            for lev in ("class median", "voxel MAP median", "voxel posterior-mean median"):
                c = df[(df.set == "CDMD sub-002 (rule voxels)") & (df.data == f"mag {cor_}") & (df["mode"] == mode) & (df.level == lev)].iloc[0]
                for sub in subs:
                    x = df[(df.set == f"C2 {sub} (rule voxels)") & (df.data == f"mag {cor_}") & (df["mode"] == mode) & (df.level == lev)].iloc[0]
                    out.append(dict(correction=cor_, mode=mode, level=lev, sub=sub, V_C2=x.V, V_CDMD=c.V, V_ratio=x.V / c.V, k_C2=x.kio, k_CDMD=c.kio, k_ratio=x.kio / c.kio,
                                    rho_ratio=x.rho / c.rho, vi_C2=x.vi, vi_CDMD=c.vi))
    o = pd.DataFrame(out); o.to_csv(pas.WORK / "window_test_ratios.csv", index=False); print(o.round(3).to_string(index=False))
    print("   predictions: tissue property V ratio 1, k ratio 1 | pure tracking V ratio 0.51, k ratio 1.57 | null band V 0.73-1.17, k 0.75-1.18")
    print("\n=== out-of-sample: CDMD class-median best entry (mag 2nd-moment, a=1) evaluated in the C2 library versus the C2 data ===")
    e = int(df[(df.set == "CDMD sub-002 (rule voxels)") & (df.data == "mag 2nd-moment") & (df["mode"] == "a=1") & (df.level == "class median")].entry.iloc[0])
    pred_cell = lib2.signals(sh2)[e]; own = libC.signals(shC)[e]
    for sub in subs:
        m = sigtab[f"C2 {sub} mag 2nd-moment"]
        x = df[(df.set == f"C2 {sub} (rule voxels)") & (df.data == "mag 2nd-moment") & (df["mode"] == "a=1") & (df.level == "class median")].iloc[0]
        print(f"   {sub}: chi2 (sigma_m units) of the CDMD-entry prediction {np.sum(((m - pred_cell) / pas.SIGMA_M) ** 2):.1f}; of C2's own best fit {x.chi2:.1f}")
        print("      shell               ", [f"{int(b)}" for b in BS] + [f"{int(b)}L" for b in BL])
        print("      C2 measured         ", np.round(m, 4).tolist())
        print("      tissue-property pred", np.round(pred_cell, 4).tolist())
        print("      residual / sigma_m  ", np.round((m - pred_cell) / pas.SIGMA_M, 2).tolist())
    print("      CDMD measured       ", np.round(sigtab["CDMD mag 2nd-moment"], 4).tolist(), "(model at that entry:", np.round(own, 4).tolist(), ")")
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1:] or ["sub-02"])
