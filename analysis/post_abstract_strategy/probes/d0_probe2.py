"""(1) free-D0 probe via scaling law; (2) k_io needed to cancel modelled restriction; (3) polydisperse no-exchange negative control.
Uses an all-b (0..12000 step 500) extraction of the universal library at (8,19),(8,49) ms.  Coarse grid (no 2x rho/V refinement)."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.interpolate import PchipInterpolator
REPO = Path(r"C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI")
sys.path.insert(0, str(REPO / "analysis/two_delta_hypotheses"))
import core as K, s3_calibration as A3
OUT = Path(sys.argv[1])
z = np.load(OUT / "lib_d8_D19-49_allb.npz")
bg = z["b_values"].astype(float); nb = int(z["n_b"]); pD = z["pair_Deltas"]
ok = (~z["is_free_water"]) & (z["vis"] >= 0.40) & (z["vis"] <= 0.99)
vec = z["vectors"][ok]; kio = z["kios"][ok]; rho = z["rhos"][ok] / 1e6; V = z["Vs"][ok]; vi = z["vis"][ok]
print("entries", ok.sum(), "b grid", bg[:3], "...", bg[-1], "pairs Delta", pD, flush=True)
logS = np.log(np.clip(vec, 1e-12, None)).reshape(len(vec), len(pD), nb)
itp = [PchipInterpolator(bg, logS[:, p, :], axis=1) for p in range(len(pD))]
def lib_signals(shells, alpha=1.0):
    """shells: list of (Delta, b). Returns (N, k) signals of a D0' = alpha*3 library (entries labelled by lib V; true V = V*alpha^1.5)."""
    cols = []
    for D, b in shells:
        p = int(np.argmin(np.abs(pD - D)))
        cols.append(np.exp(itp[p](alpha * b)))
    return np.stack(cols, 1)
A8 = [(19., 1500.), (19., 2400.), (19., 3450.), (19., 4750.), (19., 6000.), (49., 2300.), (49., 4250.), (49., 6750.), (49., 9850.)]
nz = pd.read_csv(K.OUT / "a3_noise_splits.csv").groupby(["Delta", "b"]).sigma_full.median()
sig9 = np.array([nz[s] for s in A8])
ALO, AHI = 0.6, 1.2
def best(m, L, sig, free_amp):
    X = m / sig; Ys = L / sig
    XX = (X ** 2).sum(1)[:, None]; YY = (Ys ** 2).sum(1)[None, :]; XY = X @ Ys.T
    a = np.clip(XY / YY, ALO, AHI) if free_amp else np.ones_like(XY)
    chi = np.clip(XX - 2 * a * XY + a * a * YY, 0, None)
    i = chi.argmin(1); r = np.arange(len(m)); return chi[r, i], i, a[r, i]

# ---------------- (2) restriction cancellation at GM-like nodes
print("\n=== (2) S(D49)/S(D19) at b=4000 and 4500 vs k_io at GM-like geometry (nearest library node) ===")
for (r0, V0) in [(1.12, 0.82), (1.14, 0.76), (1.17, 0.69)]:
    d = (np.log(rho / r0)) ** 2 + (np.log(V / V0)) ** 2
    node = np.flatnonzero(np.isclose(d, d.min()))
    s = lib_signals([(19., 4250.), (49., 4250.)])[node]
    o = np.argsort(kio[node])
    kk = kio[node][o]; rr = (s[:, 1] / s[:, 0])[o]
    print(f"node rho={rho[node][0]:.3f} V={V[node][0]:.3f} vi={vi[node][0]:.3f}: ratio at k=0: {rr[0]:.3f};",
          "k where ratio crosses 1.0:", float(np.interp(1.0, rr[::-1], kk[::-1])), "; crosses 0.90:", float(np.interp(0.90, rr[::-1], kk[::-1])))
    print("   k:", kk[[0, 5, 10, 20, 30, 33, 35, 37, 39, 41, 44, 50]].tolist()); print("   r:", np.round(rr[[0, 5, 10, 20, 30, 33, 35, 37, 39, 41, 44, 50]], 3).tolist())

# ---------------- (3) polydisperse non-exchanging negative control
print("\n=== (3) negative control: lognormal mixture over V of k_io=0 entries at fixed v_i band, noise-free, fitted with the single-size library (nine shells) ===")
L9 = lib_signals(A8)
k0 = kio == 0
rows = []
for vi0 in (0.6, 0.8):
    band = k0 & (np.abs(vi - vi0) < 0.04)
    for Vc in (0.8, 2.0, 5.0):
        for s_ln in (0.0, 0.5, 1.0, 1.5):
            if s_ln == 0:
                j = np.flatnonzero(band)[np.argmin(np.abs(np.log(V[band] / Vc)))]; w = np.zeros(len(V)); w[j] = 1
            else:
                w = np.where(band, np.exp(-0.5 * (np.log(V / Vc) / s_ln) ** 2), 0.0)
            w = w / w.sum(); m = (w[:, None] * L9).sum(0)[None, :]
            for fa in (False, True):
                c, i, a = best(m, L9, sig9, fa)
                rows.append(dict(vi_truth=vi0, V_centre=Vc, sd_lnV=s_ln, free_amp=fa, chi2=c[0], a=a[0], kio_fit=kio[i[0]], V_fit=V[i[0]], rho_fit=rho[i[0]], vi_fit=vi[i[0]],
                                 ratio_4250=float(np.nan)))
print(pd.DataFrame(rows).drop(columns="ratio_4250").round(3).to_string(index=False))

# ---------------- (1) free D0
print("\n=== (1) free-D0 probe, nine shells, measured noise; alpha = D0'/3.0 ===", flush=True)
SUBS = ["sub-001", "sub-005", "sub-010"]; ALPHAS = np.round(np.arange(0.40, 1.2001, 0.05), 2)
A11 = A8 + [(49., 13500.), (49., 17800.)]
rows = []; t0 = time.time()
for alpha in ALPHAS:
    for name, shells in (("A8", A8), ("A8+highb", A11)):
        if max(b for _, b in shells) * alpha > 12000: continue
        L = lib_signals(shells, alpha)
        sig = np.array([nz[s] if s in nz.index else nz[(49., 9850.)] for s in shells])
        for sub in SUBS:
            zz, key = A3.load_shells(sub)
            M = zz["full"][[key[s] for s in shells]].T
            for c0 in range(0, len(M), 150):
                m = M[c0:c0 + 150]
                for tag, fa in (("fix", False), ("amp", True)):
                    c, i, a = best(m, L, sig, fa)
                    for j in range(len(m)):
                        rows.append((name, alpha, sub, c0 + j, K.GM[int(zz["region"][c0 + j])], tag, c[j], a[j], kio[i[j]], rho[i[j]] * alpha ** -1.5, V[i[j]] * alpha ** 1.5, vi[i[j]]))
    print("alpha", alpha, f"{time.time()-t0:.0f}s", flush=True)
df = pd.DataFrame(rows, columns=["arm", "alpha", "sub", "vox", "region", "mode", "chi2", "a", "kio", "rho", "V", "vi"])
df.to_csv(OUT / "d0_probe_voxels.csv", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 60)
g = df.groupby(["arm", "mode", "region", "alpha", "sub"]).chi2.median().groupby(["arm", "mode", "region", "alpha"]).median().unstack("alpha")
print("\n--- median chi2 vs alpha ---"); print(g.round(1).to_string())
for arm in ("A8", "A8+highb"):
    for mode in ("fix", "amp"):
        h = df[(df.arm == arm) & (df["mode"] == mode)]
        b = h.loc[h.groupby(["sub", "vox"]).chi2.idxmin()]
        t = b.groupby("region").agg(alpha_med=("alpha", "median"), a_q25=("alpha", lambda x: x.quantile(.25)), a_q75=("alpha", lambda x: x.quantile(.75)),
                                    chi2_best=("chi2", "median"), amp=("a", "median"), kio=("kio", "median"), rho=("rho", "median"), V=("V", "median"), vi=("vi", "median"))
        if (h.alpha == 1.0).any():
            b1 = h[h.alpha == 1.0]
            t["chi2_a1"] = b1.groupby("region").chi2.median()
            for p in ("kio", "rho", "V", "vi"): t[p + "_a1"] = b1.groupby("region")[p].median()
        print(f"\n--- {arm} / amplitude {mode}: per-voxel best alpha ---"); print(t.round(3).to_string())
