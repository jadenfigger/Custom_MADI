"""Amplitude (S0-normalisation / CSF partial-volume) probe.  Read-only w.r.t. the repository.

Model:  S = a * [(1 - f) L(entry) + f S_stick(b; D_a)],  a = free amplitude (profiled analytically, clipped to [0.6, 1.2]).
At b >= 1500 a free-water (D = 3) partial volume is, to within exp(-4.5) ~ 1%, a pure amplitude a = 1 - f_fw(signal).

Part 1 (chi2 at measured per-shell noise): base / +amp / +stick / +amp+stick, arms A8 (9 shells), A6 (D19, 5), A7 (D49, 4).
Part 2 (posterior width at sigma_m, the abstract's likelihood): rho SD/mean and SD of ln(rho/V) with a fixed = 1 versus
        a marginalised (flat prior on [0.6, 1.2], grid), all seven protocols.
"""
import contextlib, io, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import erf

REPO = Path(r"C:/Miscellaneous/Coding_Projects/Python/mri_processing/processing/madi_gpu/Custom_MADI")
sys.path.insert(0, str(REPO / "analysis/two_delta_hypotheses"))
import core as K            # noqa
import s3_calibration as A3  # noqa

OUT = Path(sys.argv[1])
SUBS = ["sub-001", "sub-005", "sub-010"]
FGRID = [0.05, 0.10, 0.15, 0.20, 0.30]
DGRID = [1.5, 2.5]
ALO, AHI = 0.6, 1.2
CH = 100


def stick(b, Da):
    x = np.asarray(b, float) / 1000.0 * Da
    return np.sqrt(np.pi / (4 * x)) * erf(np.sqrt(x))


def best(m, Y, sig, free_amp):
    """m (n,k) data; Y (N,k) predictions.  Returns chi2 (n,), idx (n,), a (n,)."""
    X = m / sig; Ys = Y / sig
    XX = (X ** 2).sum(1)[:, None]; YY = (Ys ** 2).sum(1)[None, :]; XY = X @ Ys.T
    if free_amp:
        a = np.clip(XY / YY, ALO, AHI)
    else:
        a = np.ones_like(XY)
    chi = np.clip(XX - 2 * a * XY + a * a * YY, 0, None)
    i = chi.argmin(1); r = np.arange(len(m))
    return chi[r, i], i, a[r, i]


def part1():
    with contextlib.redirect_stdout(io.StringIO()):
        cand = {arm: K.candidates(arm) for arm in ["A8_all", "A6_D19_all", "A7_D49_all"]}
    nz = pd.read_csv(K.OUT / "a3_noise_splits.csv").groupby(["Delta", "b"]).sigma_full.median()
    rows = []
    for sub in SUBS:
        z, key = A3.load_shells(sub)
        for arm, (L, q, P, trip) in cand.items():
            cols = A3.arm_cols(arm, key)
            M = z["full"][cols].T
            bs = np.array([b for _, _, b in trip], float)
            sig = np.array([nz[(float(D), float(b))] for _, D, b in trip])
            for c0 in range(0, len(M), CH):
                m = M[c0:c0 + CH]; n = len(m)
                res = {}
                for tag, fa in (("base", False), ("amp", True)):
                    res[tag] = best(m, L, sig, fa)
                for tag, fa in (("stick", False), ("ampstick", True)):
                    bc = np.full(n, np.inf); bi = np.zeros(n, int); ba = np.ones(n); bf = np.zeros(n)
                    c, i, a = res["base" if not fa else "amp"]
                    bc, bi, ba = c.copy(), i.copy(), a.copy()
                    for f in FGRID:
                        for D in DGRID:
                            c, i, a = best(m, (1 - f) * L + f * stick(bs, D)[None, :], sig, fa)
                            u = c < bc
                            bc[u], bi[u], ba[u], bf[u] = c[u], i[u], a[u], f
                    res[tag] = (bc, bi, ba); res[tag + "_f"] = bf
                for j in range(n):
                    rec = dict(sub=sub, arm=arm, region=K.GM[int(z["region"][c0 + j])], n_shell=len(trip))
                    for tag in ("base", "amp", "stick", "ampstick"):
                        c, i, a = res[tag]
                        rec[f"chi2_{tag}"] = c[j]; rec[f"a_{tag}"] = a[j]
                        for p in ("kio", "rho", "V", "vi"):
                            rec[f"{p}_{tag}"] = P[p][i[j]]
                    rec["f_stick"] = res["stick_f"][j]; rec["f_ampstick"] = res["ampstick_f"][j]
                    if arm == "A8_all":
                        for tag in ("base", "amp"):
                            c, i, a = res[tag]
                            r = (m[j] - a[j] * L[i[j]]) / sig
                            for k, rv in enumerate(r):
                                rec[f"res_{tag}_{k+1}"] = rv
                    rows.append(rec)
            print(sub, arm, "done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "amp_probe_voxels.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)

    def ms(g, fn):
        return float(np.median([fn(h) for _, h in g.groupby("sub")]))
    srows = []
    for (arm, reg), g in df.groupby(["arm", "region"]):
        rec = dict(arm=arm, region=reg, n=int(g.n_shell.iloc[0]))
        for tag in ("base", "amp", "stick", "ampstick"):
            rec[f"chi2_{tag}"] = ms(g, lambda h: h[f"chi2_{tag}"].median())
        rec["a_amp_med"] = ms(g, lambda h: h.a_amp.median())
        rec["a_amp_q25"] = ms(g, lambda h: h.a_amp.quantile(.25)); rec["a_amp_q75"] = ms(g, lambda h: h.a_amp.quantile(.75))
        rec["a_ampstick_med"] = ms(g, lambda h: h.a_ampstick.median())
        rec["f_ampstick_med"] = ms(g, lambda h: h.f_ampstick.median())
        for p in ("kio", "rho", "V", "vi"):
            rec[f"{p}_base"] = ms(g, lambda h: h[f"{p}_base"].median())
            rec[f"{p}_amp"] = ms(g, lambda h: h[f"{p}_amp"].median())
        srows.append(rec)
    sm = pd.DataFrame(srows); sm.to_csv(OUT / "amp_probe_summary.csv", index=False)
    print("\n=== Part 1: chi2 at measured per-shell noise (median over voxels, then subjects) ===")
    print(sm.round(3).to_string(index=False))
    g = df[df.arm == "A8_all"]
    print("\n--- A8 per-shell median residual (sigma units): base vs amp ---")
    for reg, h in g.groupby("region"):
        for tag in ("base", "amp"):
            print(f"{reg:18s} {tag:5s}", " ".join(f"{h[f'res_{tag}_{k}'].median():+6.2f}" for k in range(1, 10)))


def part2():
    """Posterior widths at sigma_m with a fixed vs marginalised (grid over a, flat prior)."""
    AG = np.linspace(ALO, AHI, 25)
    with contextlib.redirect_stdout(io.StringIO()):
        cand = {arm: K.candidates(arm) for arm in K.ARMS}
    rows = []
    for sub in SUBS:
        z, key = A3.load_shells(sub)
        sel = np.concatenate([np.flatnonzero(z["region"] == r)[:40] for r in range(5)])   # 40 voxels per region
        for arm, (L, q, P, trip) in cand.items():
            cols = A3.arm_cols(arm, key)
            M = z["full"][cols].T[sel]
            lr, lV, rho, kio = P["logrho"], P["logV"], P["rho"], P["kio"]
            d = lr - lV
            for c0 in range(0, len(M), 50):
                m = M[c0:c0 + 50]
                XX = (m ** 2).sum(1)[:, None]; YY = (L ** 2).sum(1)[None, :]; XY = m @ L.T
                out = {}
                for tag in ("fix", "marg"):
                    if tag == "fix":
                        ll = -(XX - 2 * XY + YY) / (2 * K.SIGMA_M ** 2)
                    else:
                        ll = None
                        for a in AG:
                            t = -(XX - 2 * a * XY + a * a * YY) / (2 * K.SIGMA_M ** 2)
                            ll = t if ll is None else np.logaddexp(ll, t)
                    lw = np.log(q)[None, :] + ll
                    lw -= lw.max(1, keepdims=True); w = np.exp(lw); w /= w.sum(1, keepdims=True)

                    def mom(x):
                        mu = w @ x; return mu, np.sqrt(np.clip(w @ (x * x) - mu * mu, 0, None))
                    mr, sr = mom(rho); mk, sk = mom(kio); md, sd = mom(d); ms_, ss = mom(lr + lV)
                    out[tag] = (sr / mr, sk / mk, sd, ss, mr, mk)
                for j in range(len(m)):
                    rec = dict(sub=sub, arm=arm, region=K.GM[int(z["region"][sel[c0 + j]])])
                    for tag in ("fix", "marg"):
                        o = out[tag]
                        rec.update({f"rho_cv_{tag}": o[0][j], f"kio_cv_{tag}": o[1][j], f"sd_ln_rho_over_V_{tag}": o[2][j],
                                    f"sd_ln_vi_{tag}": o[3][j], f"rho_mean_{tag}": o[4][j], f"kio_mean_{tag}": o[5][j]})
                    rows.append(rec)
            print(sub, arm, "p2 done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "amp_probe_widths.csv", index=False)
    t = df.groupby(["arm", "region"]).median(numeric_only=True).reset_index()
    t.to_csv(OUT / "amp_probe_widths_summary.csv", index=False)
    print("\n=== Part 2: posterior widths at sigma_m, amplitude fixed vs marginalised (median over voxels; 3 subj x 40 vox/region) ===")
    u = df.groupby("arm").median(numeric_only=True).loc[K.ARMS]
    print(u.round(3).to_string())
    print("\n--- by region, rho SD/mean fix -> marg ---")
    pv = t.pivot(index="region", columns="arm", values=["rho_cv_fix", "rho_cv_marg"]).round(2)
    print(pv.to_string())


if __name__ == "__main__":
    t0 = time.time()
    part1(); print(f"part1 {time.time()-t0:.0f}s", flush=True)
    part2(); print(f"total {time.time()-t0:.0f}s", flush=True)
