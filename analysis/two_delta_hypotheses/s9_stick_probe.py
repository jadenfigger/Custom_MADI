"""B6: does a non-exchanging stick (neurite-like) compartment remove the structured misfit of the nine-shell fit?

Model per voxel:  S = (1 - f) S_lib(entry) + f S_stick(b),   S_stick(b) = sqrt(pi / (4 b D_a)) erf(sqrt(b D_a))
(powder-averaged stick, b in ms/um^2 = b[s/mm^2]/1000, D_a in um^2/ms; no Delta dependence, no exchange).
Grid: f in {0, .05, ..., .50}, D_a in {1.0, 1.5, 2.0, 2.5, 3.0}.  For each (f, D_a) the best entry minimises the exact
    chi^2 = sum_shells ((m - f S_stick - (1 - f) L) / sigma_shell)^2
(= comparing (m - f S_stick)/(1-f) with L under sigma_shell/(1-f)).  f = 0 is the no-stick fit.
Data: sub-001/005/010 `full` shell signals (600 voxels each, 5 GM regions).  Protocols A8_all, A6_D19_all, A7_D49_all.
Noise: 'measured' = per-shell median (over subjects x regions) of sigma_full in outputs/a3_noise_splits.csv; 'sigma_m' = 0.010934.
Voxels in chunks of <= 100.  Writes outputs/b6_stick_probe_voxels.csv, outputs/b6_stick_probe_summary.csv, figures/b6_residuals_stick.png.
Run: PYTHONUTF8=1 OMP_NUM_THREADS=4 python analysis/two_delta_hypotheses/s9_stick_probe.py
"""
from __future__ import annotations

import contextlib
import io
import time

import numpy as np
import pandas as pd
from scipy.special import erf

import core as K
import s3_calibration as A3

SUBS = ["sub-001", "sub-005", "sub-010"]
PROTOS = ["A8_all", "A6_D19_all", "A7_D49_all"]
FGRID = np.round(np.arange(0.0, 0.5001, 0.05), 2)
DGRID = [1.0, 1.5, 2.0, 2.5, 3.0]
CHUNK = 100
NOISES = ["measured", "sigma_m"]


def stick(b_s_mm2, Da):
    x = np.asarray(b_s_mm2, float) / 1000.0 * Da
    return np.sqrt(np.pi / (4 * x)) * erf(np.sqrt(x)) if np.all(x > 0) else None


def fit_chunk(m, L, sig, trip_b):
    """m (n,k), L (N,k), sig (k,). Returns dict of per-voxel best (no stick f=0) and best over grid."""
    n = len(m)
    Ls = L / sig
    L2 = (Ls ** 2).sum(1)
    cfgs = [(0.0, np.nan)] + [(f, D) for f in FGRID[1:] for D in DGRID]
    best = dict(chi=np.full((n, 2), np.inf), idx=np.zeros((n, 2), int), f=np.zeros((n, 2)), D=np.full((n, 2), np.nan))
    # column 0 = no stick; column 1 = min over the grid (f=0 included as a grid member)
    for f, D in cfgs:
        Ss = np.zeros(len(sig)) if f == 0 else stick(trip_b, D)
        X = (m - f * Ss) / sig
        Y = (1 - f) * Ls
        chi = np.clip((X ** 2).sum(1)[:, None] + (1 - f) ** 2 * L2[None, :] - 2 * X @ Y.T, 0, None)
        i = chi.argmin(1)
        c = chi[np.arange(n), i]
        del chi, X, Y
        if f == 0:
            best["chi"][:, 0], best["idx"][:, 0] = c, i
        upd = c < best["chi"][:, 1]
        best["chi"][upd, 1], best["idx"][upd, 1] = c[upd], i[upd]
        best["f"][upd, 1], best["D"][upd, 1] = f, D
    return best


def main():
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        cand = {arm: K.candidates(arm) for arm in PROTOS}
    print("library entries per protocol:", {a: cand[a][0].shape for a in PROTOS}, flush=True)
    nz = pd.read_csv(K.OUT / "a3_noise_splits.csv").groupby(["Delta", "b"]).sigma_full.median()
    rows = []
    for sub in SUBS:
        z, key = A3.load_shells(sub)
        for arm in PROTOS:
            L, q, P, trip = cand[arm]
            cols = A3.arm_cols(arm, key)
            m_all = z["full"][cols].T
            bs = np.array([b for _, _, b in trip], float)
            sigs = {"measured": np.array([nz[(float(D), float(b))] for _, D, b in trip]),
                    "sigma_m": np.full(len(trip), K.SIGMA_M)}
            for noise in NOISES:
                sig = sigs[noise]
                for c0 in range(0, len(m_all), CHUNK):
                    m = m_all[c0:c0 + CHUNK]
                    bst = fit_chunk(m, L, sig, bs)
                    n = len(m)
                    Sst = np.stack([stick(bs, D) for D in DGRID])           # (nD, k)
                    for j in range(n):
                        rec = dict(sub=sub, arm=arm, noise=noise, vox=c0 + j, region=K.GM[int(z["region"][c0 + j])],
                                   n_shell=len(trip), chi2_nostick=bst["chi"][j, 0], chi2_stick=bst["chi"][j, 1],
                                   best_f=bst["f"][j, 1], best_Da=bst["D"][j, 1])
                        for tag, col, f, D in (("ns", 0, 0.0, None), ("st", 1, bst["f"][j, 1], bst["D"][j, 1])):
                            e = bst["idx"][j, col]
                            for p in ("kio", "rho", "V", "vi"):
                                rec[f"{p}_{tag}"] = P[p][e]
                            if arm == "A8_all":
                                s_pred = (1 - f) * L[e] + (f * stick(bs, D) if f > 0 else 0)
                                r = (m[j] - s_pred) / sig
                                for k, rv in enumerate(r):
                                    rec[f"res_{tag}_{k + 1}"] = rv
                        rows.append(rec)
            print(f"{sub} {arm} done  t={time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(K.OUT / "b6_stick_probe_voxels.csv", index=False)

    # ---------------------------------------------------------------- summaries (median over voxels, then over subjects)
    def med_sub(g, fn):
        return float(np.median([fn(h) for _, h in g.groupby("sub")]))

    srows = []
    for (noise, arm, reg), g in df.groupby(["noise", "arm", "region"]):
        rec = dict(noise=noise, arm=arm, region=reg, n_shell=int(g.n_shell.iloc[0]))
        rec["chi2_min_nostick"] = med_sub(g, lambda h: h.chi2_nostick.median())
        rec["chi2_min_stick"] = med_sub(g, lambda h: h.chi2_stick.median())
        rec["delta_chi2"] = med_sub(g, lambda h: (h.chi2_nostick - h.chi2_stick).median())
        rec["best_f_median"] = med_sub(g, lambda h: h.best_f.median())
        rec["best_f_q25"] = med_sub(g, lambda h: h.best_f.quantile(0.25))
        rec["best_f_q75"] = med_sub(g, lambda h: h.best_f.quantile(0.75))
        rec["frac_f_gt0"] = med_sub(g, lambda h: (h.best_f > 0).mean())
        d = g.best_Da.dropna()
        rec["best_Da_mode"] = float(d.mode().iloc[0]) if len(d) else np.nan
        for p in ("kio", "rho", "V", "vi"):
            rec[f"{p}_ratio_med"] = med_sub(g, lambda h: np.nanmedian(np.where(h[f"{p}_ns"] > 0, h[f"{p}_st"] / h[f"{p}_ns"].where(h[f"{p}_ns"] > 0), np.nan)))
        for p in ("kio", "rho", "V", "vi"):
            rec[f"{p}_ns_med"] = med_sub(g, lambda h: h[f"{p}_ns"].median())
            rec[f"{p}_st_med"] = med_sub(g, lambda h: h[f"{p}_st"].median())
        if arm == "A8_all":
            for k in range(1, 10):
                rec[f"res_ns_{k}"] = med_sub(g, lambda h, k=k: h[f"res_ns_{k}"].median())
                rec[f"res_st_{k}"] = med_sub(g, lambda h, k=k: h[f"res_st_{k}"].median())
        srows.append(rec)
    # cross-Delta tension
    for (noise, reg), g in df.groupby(["noise", "region"]):
        w = g.pivot_table(index=["sub", "vox"], columns="arm", values=["chi2_nostick", "chi2_stick"])
        ten_ns = w["chi2_nostick"]["A8_all"] - w["chi2_nostick"]["A6_D19_all"] - w["chi2_nostick"]["A7_D49_all"]
        ten_st = w["chi2_stick"]["A8_all"] - w["chi2_stick"]["A6_D19_all"] - w["chi2_stick"]["A7_D49_all"]
        t = pd.DataFrame({"ns": ten_ns, "st": ten_st}).reset_index()
        srows.append(dict(noise=noise, arm="A8_tension", region=reg, n_shell=9,
                          chi2_min_nostick=med_sub(t, lambda h: h.ns.median()),
                          chi2_min_stick=med_sub(t, lambda h: h.st.median()),
                          delta_chi2=med_sub(t, lambda h: (h.ns - h.st).median())))
    sm = pd.DataFrame(srows)
    sm.to_csv(K.OUT / "b6_stick_probe_summary.csv", index=False)

    # ---------------------------------------------------------------- print
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    for noise in NOISES:
        s = sm[sm.noise == noise]
        print(f"\n=== noise = {noise}: chi2 / best f / D_a / ratios (stick vs no stick), median over voxels then subjects ===")
        cols = ["arm", "region", "n_shell", "chi2_min_nostick", "chi2_min_stick", "delta_chi2", "best_f_median", "best_f_q25",
                "best_f_q75", "frac_f_gt0", "best_Da_mode", "kio_ratio_med", "rho_ratio_med", "V_ratio_med", "vi_ratio_med"]
        print(s[s.arm != "A8_tension"][cols].round(3).to_string(index=False))
        print(f"--- cross-Delta tension chi2(A8) - chi2(A6) - chi2(A7), noise = {noise} ---")
        print(s[s.arm == "A8_tension"][["region", "chi2_min_nostick", "chi2_min_stick", "delta_chi2"]].rename(
            columns={"chi2_min_nostick": "tension_nostick", "chi2_min_stick": "tension_stick", "delta_chi2": "tension_reduction"}
        ).round(3).to_string(index=False))
        a8 = s[s.arm == "A8_all"]
        print(f"--- A8 median per-shell residual (m - S)/sigma_shell, noise = {noise}; shells (Delta,b) = "
              f"{[(int(d), int(b)) for _, d, b in cand['A8_all'][3]]} ---")
        out = []
        for _, r in a8.iterrows():
            out.append([r.region, "nostick"] + [r[f"res_ns_{k}"] for k in range(1, 10)])
            out.append([r.region, "stick"] + [r[f"res_st_{k}"] for k in range(1, 10)])
        print(pd.DataFrame(out, columns=["region", "model"] + [f"s{k}" for k in range(1, 10)]).round(3).to_string(index=False))

    # ---------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    trip = cand["A8_all"][3]
    lab = [f"{int(d)}/{int(b)}" for _, d, b in trip]
    fig, axs = plt.subplots(len(NOISES), 5, figsize=(20, 7), sharey="row", squeeze=False)
    for i, noise in enumerate(NOISES):
        a8 = sm[(sm.noise == noise) & (sm.arm == "A8_all")].set_index("region")
        for j, reg in enumerate(K.GM):
            ax = axs[i, j]
            ax.axhline(0, color="k", lw=0.6)
            ax.plot(range(9), [a8.loc[reg, f"res_ns_{k}"] for k in range(1, 10)], "o-", color="tab:red", label="no stick")
            ax.plot(range(9), [a8.loc[reg, f"res_st_{k}"] for k in range(1, 10)], "s-", color="tab:blue", label="with stick")
            ax.set_xticks(range(9))
            ax.set_xticklabels(lab, rotation=60, fontsize=7)
            ax.set_title(f"{reg} ({noise})", fontsize=9)
            if j == 0:
                ax.set_ylabel(r"median $(m-S)/\sigma_{shell}$")
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
    fig.supxlabel("shell  Delta/b  (ms / s mm$^{-2}$)")
    fig.tight_layout()
    fig.savefig(K.FIG / "b6_residuals_stick.png", dpi=130)
    print(f"\nruntime {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
