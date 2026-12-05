"""Water residence (exchange) times of the neuropil model, as voxelwise posteriors on CDMD (run after fit_cdmd.py).

In the model (SPEC.md section 1) soma and neurites are separate compartments that each exchange only with the ECS:
  neurite   tau_n = 1/k_ne = r_n / (2 kappa_m)                 (r_n = 0.5 um)
  soma      tau_s = 1/k_se = R_s / (3 kappa_m)
  combined  tau_i = V_i / efflux = 1 / [phi_soma k_se + (1 - phi_soma) k_ne]
            = mean residence time of intracellular water, i.e. the intra -> ECS rate a two-pool (Kaerger / NEXI / FEXI)
              model would see. It is a volume-weighted harmonic mean, so the fast neurite term dominates.
tau_s and tau_i depend on several parameters jointly, so they cannot be built from the per-parameter marginals:
the library posterior is re-run (same bank, likelihood and settings as fit_cdmd, so the weights are identical) with
log10(tau) as the accumulated quantities. kappa_m = 0 gives tau = inf; values are capped at TAU_MAX = 10 s.
The implied prior of each tau (uniform prior on theta pushed through the same bank) is saved alongside.

Outputs per subject in outputs/realdata/cdmd/<sub>/: <sub>_A8_tau_{n,s,i}_ms_{q05,q50,q95}.nii.gz and
<sub>_residence_roi.npz (per ROI: pooled log10-tau histogram, voxel posterior medians).

  python -m analysis.neuropil_waveform_pilot.realdata.fit_residence --subjects sub-001 sub-002 sub-003
"""
import argparse
import json
import time

import nibabel as nib
import numpy as np

from analysis.neuropil_waveform_pilot.realdata import fit_cdmd as F

R_N = 0.5                    # um
TAU_MAX = 1.0e4              # ms cap (kappa_m -> 0)
LOG_LO, LOG_HI = 0.0, 4.0    # histogram range in log10(ms): 1 ms .. 10 s
NB = 120
NAMES = ("tau_n", "tau_s", "tau_i")
LONG = dict(tau_n="neurite residence time tau_n = r_n/(2 kappa_m)",
            tau_s="soma residence time tau_s = R_s/(3 kappa_m)",
            tau_i="combined intracellular residence time tau_i = 1/[phi k_se + (1-phi) k_ne]")


def log_taus(th):
    """theta (N, 5) -> log10 of (tau_n, tau_s, tau_i) in ms, capped at TAU_MAX."""
    th = np.asarray(th, np.float64)
    phi, R_s, kap = th[:, 1], th[:, 2], th[:, 3]
    k_ne = 2.0 * kap / R_N          # 1/ms
    k_se = 3.0 * kap / R_s
    k_i = phi * k_se + (1.0 - phi) * k_ne
    with np.errstate(divide="ignore"):
        t = np.stack([1.0 / k_ne, 1.0 / k_se, 1.0 / k_i], 1)
    return np.log10(np.minimum(t, TAU_MAX))


def hist_q(h, qs):
    """Quantiles in ms from log10-tau histograms h (..., NB) over [LOG_LO, LOG_HI]."""
    edges = np.linspace(LOG_LO, LOG_HI, NB + 1)
    c = np.concatenate([np.zeros(h.shape[:-1] + (1,)), np.cumsum(h, -1)], -1)
    c /= c[..., -1:]
    flat = c.reshape(-1, NB + 1)
    out = np.array([[np.interp(q, row, edges) for row in flat] for q in qs])
    return 10.0 ** out.reshape((len(qs),) + h.shape[:-1])


def fit_tau(Y, TH, S, subset, chunk=4096):
    S_ = np.ascontiguousarray(S[:, subset], np.float64)
    w = np.full(len(subset), 1.0 / F.SIGMA_M ** 2)
    A = (S_ ** 2 * w).sum(1)
    invA, logA = 1.0 / A, np.log(A)
    Yw = Y[:, subset] * w
    LT = np.ascontiguousarray(log_taus(TH))
    V, P = Y.shape[0], LT.shape[1]
    hist = np.empty((V, P, NB), np.float32)
    mean, sd = np.empty((V, P)), np.empty((V, P))
    ess, best, bestB = np.empty(V), np.empty(V, np.int64), np.empty(V)
    lo, hi = np.full(P, LOG_LO), np.full(P, LOG_HI)
    t = time.time()
    for s in range(0, V, chunk):
        e = min(V, s + chunk)
        h = np.empty((e - s, P, NB))
        F._kernel(S_, LT, invA, logA, np.ascontiguousarray(Yw[s:e]), lo, hi, NB, mean[s:e], sd[s:e], h, ess[s:e],
                  best[s:e], bestB[s:e])
        hist[s:e] = h
        if s == 0:
            print(f"    first chunk {time.time() - t:.0f} s -> ETA {(time.time() - t) * V / (e - s) / 60:.1f} min", flush=True)
    return dict(hist=hist, mean_log10=mean, ess=ess, runtime_s=time.time() - t)


def prior_hist(TH):
    LT = log_taus(TH)
    return np.stack([np.histogram(np.clip(LT[:, p], LOG_LO, LOG_HI - 1e-9), NB, (LOG_LO, LOG_HI))[0] / len(LT)
                     for p in range(LT.shape[1])])


def run_subject(sub, TH, S):
    Y, mask, seg, aff = F.load_subject(sub)
    print(f"[{sub}] {Y.shape[0]} voxels", flush=True)
    r = fit_tau(Y, TH, S, F.SUBSETS["A8"])
    od = F.OUT / sub
    q = np.concatenate([hist_q(r["hist"][s:s + 20000].astype(np.float64), (0.05, 0.5, 0.95))
                        for s in range(0, Y.shape[0], 20000)], axis=1)          # (3 q, V, 3 tau)
    for i, n in enumerate(NAMES):
        for j, qn in enumerate(("q05", "q50", "q95")):
            v = np.zeros(mask.shape, np.float32)
            v[mask] = q[j, :, i]
            nib.save(nib.Nifti1Image(v, aff), od / f"{sub}_A8_{n}_ms_{qn}.nii.gz")
    seg_m = seg[mask]
    arr, summ = {}, {}
    for roi, f in F.ROIS.items():
        sel = f(seg_m)
        if sel.sum() < 20:
            continue
        ph = r["hist"][sel].astype(np.float64).mean(0)                          # (3, NB) pooled posterior
        arr[f"{roi}__pooled_hist"] = ph
        arr[f"{roi}__voxel_q50_ms"] = q[1][sel]
        pq = hist_q(ph, (0.05, 0.5, 0.95))                                       # (3 q, 3 tau)
        summ[roi] = {n: dict(pooled_median_ms=float(pq[1, i]), pooled_p05_ms=float(pq[0, i]),
                             pooled_p95_ms=float(pq[2, i]), median_of_voxel_medians_ms=float(np.median(q[1][sel, i])))
                     for i, n in enumerate(NAMES)}
    np.savez_compressed(od / f"{sub}_residence_roi.npz", **arr)
    (od / f"{sub}_residence_summary.json").write_text(json.dumps(dict(rois=summ, runtime_s=r["runtime_s"]), indent=1))
    g = summ["cortical_GM"]
    print(f"[{sub}] done in {r['runtime_s']:.0f} s | cortical GM medians: "
          + ", ".join(f"{n} {g[n]['pooled_median_ms']:.1f} ms" for n in NAMES), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", default=["sub-001", "sub-002", "sub-003"])
    a = ap.parse_args()
    TH, S = F.build_bank()
    TH, S = TH[:F.N_USED].astype(np.float64), S[:F.N_USED].astype(np.float64)
    ph = prior_hist(TH)
    pq = hist_q(ph, (0.05, 0.5, 0.95))
    pri = {n: dict(median_ms=float(pq[1, i]), p05_ms=float(pq[0, i]), p95_ms=float(pq[2, i])) for i, n in enumerate(NAMES)}
    np.savez(F.OUT.parent / "residence_prior.npz", hist=ph)
    (F.OUT.parent / "residence_prior.json").write_text(json.dumps(pri, indent=1))
    print("[prior] " + ", ".join(f"{n} median {v['median_ms']:.1f} ms [{v['p05_ms']:.1f}, {v['p95_ms']:.0f}]"
                                 for n, v in pri.items()), flush=True)
    for s in a.subjects:
        run_subject(s, TH, S)


if __name__ == "__main__":
    main()
