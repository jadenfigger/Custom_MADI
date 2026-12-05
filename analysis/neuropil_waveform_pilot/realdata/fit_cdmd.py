"""Voxelwise neuropil-model fits of the MGH CDMD cohort (A8 protocol: delta 8 ms, Delta 19/49 ms, 9 shells).

Library posterior, same logic as the MADI library fits but with the exchanging-neuropil forward model:
- Library: 2^22 scrambled-Sobol draws from the uniform prior box (v_i, phi_soma, R_s, kappa_m, D_i), signals from the
  Stage-2 GP surrogate at the 9 CDMD shells (surrogate CV error 0.017 sigma_vol median).
- Data: direction-averaged shells (madi-prep, part-real), each Delta normalised by its own mean b0.
- Likelihood: Gaussian, uniform sigma_m = 0.010934 (the project's global MADI tolerance), S0 free and marginalised
  analytically (flat prior), so CSF partial volume and T2 weighting rescale the signal instead of biasing tissue
  parameters.
- Per voxel: posterior mean / SD, 5-95 % quantiles and 60-bin marginal histograms (exact over the library), best
  library entry (library MAP), its chi2 (sigma_m units), S0 at the MAP, Kish n_eff.
- Optional: the same fit restricted to Delta 19 or Delta 49 shells, for the joint-vs-separate chi2 test.

Outputs (gitignored): analysis/neuropil_waveform_pilot/outputs/realdata/cdmd/<sub>/...

Run from the repo root:
  python -m analysis.neuropil_waveform_pilot.realdata.fit_cdmd --subjects sub-001 --separate
  python -m analysis.neuropil_waveform_pilot.realdata.fit_cdmd --subjects all
"""
import argparse
import json
import math
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from numba import njit, prange
from scipy.stats import qmc

from analysis.neuropil_waveform_pilot.stage2 import common as C

ROOT = Path(__file__).resolve().parents[3]
CDMD = ROOT / "data" / "subjects" / "cdmd" / "derivatives"
OUT = C.PILOT / "outputs" / "realdata" / "cdmd"
BANK = C.PILOT / "outputs" / "realdata" / "bank_cdmd_A8_2p22.npz"
SIGMA_M = 0.010934
NB = 60
N_USED = 2 ** 19
N_LOG2 = 22
SEED = 20261204
# surrogate column for each shell, in data order: Delta19 vols 1..5, then Delta49 vols 1..4
SHELLS = [(19, 1500, 3), (19, 2400, 4), (19, 3450, 5), (19, 4750, 6), (19, 6000, 7),
          (49, 2300, 11), (49, 4250, 14), (49, 6750, 17), (49, 9850, 18)]
COLS = np.array([s[2] for s in SHELLS])
SUBSETS = {"A8": np.arange(9), "D19": np.arange(5), "D49": np.arange(5, 9)}
ROIS = {
    "cortical_GM": lambda s: (s >= 1000) & (s < 3000),
    "cerebral_WM": lambda s: np.isin(s, [2, 41]),
    "deep_GM": lambda s: np.isin(s, [10, 11, 12, 13, 17, 18, 26, 49, 50, 51, 52, 53, 54, 58]),
    "cerebellar_GM": lambda s: np.isin(s, [8, 47]),
    "ventricles_CSF": lambda s: np.isin(s, [4, 43, 14, 15, 24]),
}


def build_bank():
    if BANK.exists():
        z = np.load(BANK)
        return z["theta"], z["S"]
    sur = C.Surrogate.load(C.OUT / "surrogate.pkl")
    u = qmc.Sobol(5, scramble=True, seed=SEED).random_base2(N_LOG2)
    th = (C.LO + u * C.SPAN).astype(np.float64)
    S = np.empty((th.shape[0], len(COLS)), np.float32)
    t = time.time()
    step = 2 ** 17
    for s in range(0, th.shape[0], step):
        S[s:s + step] = sur.predict(th[s:s + step])[:, COLS]
    BANK.parent.mkdir(parents=True, exist_ok=True)
    np.savez(BANK, theta=th.astype(np.float32), S=S)
    print(f"[bank] {th.shape[0]} entries in {time.time() - t:.0f} s", flush=True)
    return th.astype(np.float32), S


@njit(parallel=True, fastmath=True, cache=True)
def _kernel(S, TH, invA, logA, Yw, lo, hi, nb, mean, sd, hist, ess, best, bestB):
    V = Yw.shape[0]
    N, R = S.shape
    P = TH.shape[1]
    for v in prange(V):
        m = -1e300
        sw = 0.0
        sw2 = 0.0
        mu = np.zeros(P)
        m2 = np.zeros(P)
        h = np.zeros((P, nb))
        bj = 0
        bB = 0.0
        for j in range(N):
            B = 0.0
            for r in range(R):
                B += S[j, r] * Yw[v, r]
            lw = 0.5 * B * B * invA[j] - 0.5 * logA[j]
            if lw < m - 30.0:
                continue
            if lw > m:
                if m > -1e299:
                    sc = math.exp(m - lw)
                    sw *= sc
                    sw2 *= sc * sc
                    for p in range(P):
                        mu[p] *= sc
                        m2[p] *= sc
                        for k in range(nb):
                            h[p, k] *= sc
                m = lw
                bj = j
                bB = B
            wj = math.exp(lw - m)
            sw += wj
            sw2 += wj * wj
            for p in range(P):
                x = TH[j, p]
                mu[p] += wj * x
                m2[p] += wj * x * x
                k = int((x - lo[p]) / (hi[p] - lo[p]) * nb)
                if k >= nb:
                    k = nb - 1
                if k < 0:
                    k = 0
                h[p, k] += wj
        for p in range(P):
            a = mu[p] / sw
            mean[v, p] = a
            sd[v, p] = math.sqrt(max(m2[p] / sw - a * a, 0.0))
            for k in range(nb):
                hist[v, p, k] = h[p, k] / sw
        ess[v] = sw * sw / sw2
        best[v] = bj
        bestB[v] = bB


def hist_quantile(h, qs):
    """Quantiles from per-voxel bin histograms (V, P, nb) with linear interpolation inside bins -> (len(qs), V, P)."""
    c = np.cumsum(h, axis=2)
    c /= c[..., -1:]
    edges = np.linspace(0, 1, h.shape[2] + 1)
    out = np.empty((len(qs),) + h.shape[:2])
    for i, q in enumerate(qs):
        k = (c < q).sum(axis=2)
        k = np.minimum(k, h.shape[2] - 1)
        c0 = np.where(k > 0, np.take_along_axis(c, np.maximum(k - 1, 0)[..., None], 2)[..., 0], 0.0)
        c1 = np.take_along_axis(c, k[..., None], 2)[..., 0]
        frac = np.where(c1 > c0, (q - c0) / np.maximum(c1 - c0, 1e-300), 0.5)
        out[i] = edges[k] + frac / h.shape[2]
    return C.LO + out * C.SPAN


def load_subject(sub, ses="ses-01"):
    d = CDMD / "madi-prep" / sub / ses / "dwi"
    a = nib.load(d / f"{sub}_{ses}_part-real_acq-delta19_desc-shellavg_dwi.nii.gz")
    b = nib.load(d / f"{sub}_{ses}_part-real_acq-delta49_desc-shellavg_dwi.nii.gz")
    for f, want in ((a, [0, 1500, 2400, 3450, 4750, 6000]), (b, [0, 2300, 4250, 6750, 9850])):
        bv = np.loadtxt(str(f.get_filename()).replace(".nii.gz", ".bval"))
        assert np.allclose(bv, want), (f.get_filename(), bv)
    A, Bv = np.asarray(a.dataobj, np.float64), np.asarray(b.dataobj, np.float64)
    seg_dir = CDMD / "cdmd" / sub / ses / "dwi"
    mask = np.asarray(nib.load(seg_dir / f"{sub}_{ses}_part-real_space-dwi_desc-brain_mask.nii.gz").dataobj) > 0
    seg = np.asarray(nib.load(seg_dir / f"{sub}_{ses}_part-real_space-dwi_desc-aparcaseg_dseg.nii.gz").dataobj)
    mask &= (A[..., 0] > 0) & (Bv[..., 0] > 0)
    Y = np.concatenate([A[mask][:, 1:] / A[mask][:, :1], Bv[mask][:, 1:] / Bv[mask][:, :1]], axis=1)
    ok = np.all(np.isfinite(Y), axis=1)
    mask[mask] = ok
    return Y[ok], mask, seg.astype(np.int32), a.affine


def fit(Y, TH, S, subset, chunk=4096):
    S_ = np.ascontiguousarray(S[:, subset], np.float64)
    w = np.full(len(subset), 1.0 / SIGMA_M ** 2)
    A = (S_ ** 2 * w).sum(1)
    invA, logA = 1.0 / A, np.log(A)
    Yw = Y[:, subset] * w
    V = Y.shape[0]
    res = dict(mean=np.empty((V, 5)), sd=np.empty((V, 5)), hist=np.empty((V, 5, NB), np.float32),
               ess=np.empty(V), best=np.empty(V, np.int64), bestB=np.empty(V))
    TH64 = TH.astype(np.float64)
    lo, hi = C.LO.astype(np.float64), C.HI.astype(np.float64)
    t = time.time()
    for s in range(0, V, chunk):
        e = min(V, s + chunk)
        h = np.empty((e - s, 5, NB))
        _kernel(S_, TH64, invA, logA, np.ascontiguousarray(Yw[s:e]), lo, hi, NB, res["mean"][s:e], res["sd"][s:e],
                h, res["ess"][s:e], res["best"][s:e], res["bestB"][s:e])
        res["hist"][s:e] = h
        if s == 0:
            print(f"    first chunk {time.time() - t:.0f} s -> ETA {(time.time() - t) * V / (e - s) / 60:.1f} min", flush=True)
    yy = (Y[:, subset] ** 2 * w).sum(1)
    res["chi2"] = yy - res["bestB"] ** 2 * invA[res["best"]]
    res["S0"] = res["bestB"] * invA[res["best"]]
    res["map"] = TH64[res["best"]]
    res["n_shells"] = len(subset)
    res["runtime_s"] = time.time() - t
    return res


def save_subject(sub, mask, seg, aff, Y, fits):
    od = OUT / sub
    od.mkdir(parents=True, exist_ok=True)

    def vol(x, dtype=np.float32):
        a = np.zeros(mask.shape, dtype)
        a[mask] = x
        return a

    r = fits["A8"]
    q = np.concatenate([hist_quantile(r["hist"][s:s + 20000].astype(np.float64), [0.05, 0.5, 0.95])
                        for s in range(0, r["hist"].shape[0], 20000)], axis=1)
    for i, p in enumerate(C.PARAMS):
        for tag, x in (("mean", r["mean"][:, i]), ("sd", r["sd"][:, i]), ("q05", q[0, :, i]), ("q50", q[1, :, i]),
                       ("q95", q[2, :, i]), ("map", r["map"][:, i])):
            nib.save(nib.Nifti1Image(vol(x), aff), od / f"{sub}_A8_{p}_{tag}.nii.gz")
    nib.save(nib.Nifti1Image(vol(4000.0 * r["mean"][:, 3]), aff), od / f"{sub}_A8_k_ne_per_s_mean.nii.gz")
    for tag in ("chi2", "ess", "S0"):
        nib.save(nib.Nifti1Image(vol(r[tag]), aff), od / f"{sub}_A8_{tag}.nii.gz")
    sep = [k for k in fits if k != "A8"]
    for k in sep:
        if True:
            nib.save(nib.Nifti1Image(vol(fits[k]["chi2"]), aff), od / f"{sub}_{k}_chi2.nii.gz")

    seg_m = seg[mask]
    summ = dict(subject=sub, n_voxels=int(mask.sum()), sigma_m=SIGMA_M, bank_entries=int(N_USED),
                shells=[dict(Delta=s[0], b=s[1], surrogate_col=int(s[2])) for s in SHELLS],
                runtime_s={k: v["runtime_s"] for k, v in fits.items()}, rois={})
    roi_arrays = {}
    for name, f in ROIS.items():
        sel = f(seg_m)
        if sel.sum() == 0:
            continue
        e = dict(n=int(sel.sum()),
                 median_post_mean={p: float(np.median(r["mean"][sel, i])) for i, p in enumerate(C.PARAMS)},
                 iqr_post_mean={p: [float(np.percentile(r["mean"][sel, i], 25)), float(np.percentile(r["mean"][sel, i], 75))]
                                for i, p in enumerate(C.PARAMS)},
                 median_post_sd={p: float(np.median(r["sd"][sel, i])) for i, p in enumerate(C.PARAMS)},
                 median_k_ne_per_s=float(np.median(4000 * r["mean"][sel, 3])),
                 median_chi2_A8=float(np.median(r["chi2"][sel])),
                 median_ess=float(np.median(r["ess"][sel])), p10_ess=float(np.percentile(r["ess"][sel], 10)),
                 median_S0=float(np.median(r["S0"][sel])),
                 median_signal=[float(x) for x in np.median(Y[sel], axis=0)])
        if len(sep) == 2:
            dchi = r["chi2"][sel] - fits[sep[0]]["chi2"][sel] - fits[sep[1]]["chi2"][sel]
            e["joint_minus_separate_chi2_median"] = float(np.median(dchi))
        summ["rois"][name] = e
        roi_arrays[f"{name}__pooled_hist"] = r["hist"][sel].astype(np.float64).mean(0)
        roi_arrays[f"{name}__post_mean"] = r["mean"][sel].astype(np.float32)
        roi_arrays[f"{name}__post_sd"] = r["sd"][sel].astype(np.float32)
        roi_arrays[f"{name}__chi2"] = r["chi2"][sel].astype(np.float32)
        roi_arrays[f"{name}__ess"] = r["ess"][sel].astype(np.float32)
        roi_arrays[f"{name}__signal"] = Y[sel].astype(np.float32)
        for k in sep:
            if True:
                roi_arrays[f"{name}__chi2_{k}"] = fits[k]["chi2"][sel].astype(np.float32)
                roi_arrays[f"{name}__post_mean_{k}"] = fits[k]["mean"][sel].astype(np.float32)
    np.savez_compressed(od / f"{sub}_roi_arrays.npz", **roi_arrays)
    (od / f"{sub}_summary.json").write_text(json.dumps(C.jsonable(summ), indent=1))
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", default=["sub-001"])
    ap.add_argument("--separate", action="store_true", help="also fit Delta19-only and Delta49-only")
    ap.add_argument("--bank-log2", type=int, default=19, help="use the leading 2^k Sobol library entries (balanced net)")
    ap.add_argument("--max-voxels", type=int, default=0, help="debug: fit only the first N mask voxels")
    a = ap.parse_args()
    subs = a.subjects
    if subs == ["all"]:
        subs = sorted(p.name for p in (CDMD / "madi-prep").glob("sub-*")
                      if (p / "ses-01" / "dwi" / f"{p.name}_ses-01_part-real_acq-delta19_desc-shellavg_dwi.nii.gz").exists())
    TH, S = build_bank()
    global N_USED
    N_USED = 2 ** a.bank_log2
    TH, S = TH[:N_USED], S[:N_USED]
    for sub in subs:
        t = time.time()
        Y, mask, seg, aff = load_subject(sub)
        if a.max_voxels:
            idx = np.flatnonzero(mask)[a.max_voxels:]
            mask.flat[idx] = False
            Y = Y[:a.max_voxels]
        print(f"[{sub}] {Y.shape[0]} voxels", flush=True)
        fits = {"A8": fit(Y, TH, S, SUBSETS["A8"])}
        if a.separate:
            for k in ("D19", "D49"):
                fits[k] = fit(Y, TH, S, SUBSETS[k])
        summ = save_subject(sub, mask, seg, aff, Y, fits)
        g = summ["rois"].get("cortical_GM", {})
        print(f"[{sub}] done in {time.time() - t:.0f} s | cortical GM: "
              + ", ".join(f"{p} {g['median_post_mean'][p]:.3g}" for p in C.PARAMS)
              + f" | chi2 {g['median_chi2_A8']:.1f} | n_eff {g['median_ess']:.0f} (p10 {g['p10_ess']:.0f})", flush=True)


if __name__ == "__main__":
    main()
