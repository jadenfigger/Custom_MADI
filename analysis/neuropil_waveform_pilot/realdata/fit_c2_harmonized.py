"""Task 2: Voxelwise Connectome 2.0 (sub-01) 5D Neuropil fits on canonical P1.1 harmonized masks.

Evaluates cortical_GM (label==2, 42,655 voxels) and deep_WM (label==5, 22,302 voxels) from
analysis/post_abstract_strategy/work/c2_sub01_harmonized/sub-01_tissue_seg.nii.gz and
analysis/post_abstract_strategy/work/c2pre_sub-01_maps.npz using the paired 2^19 Sobol bank.

Runs:
- A8 (all 9 shells), D13 (5 short-Delta shells), D30 (4 long-Delta shells)
- Both fixed_S0 (a=1) and free_S0 (marginalized flat-prior S0, matching fit_cdmd.py)
- Derived V_soma (pL) and residence times (tau_n, tau_s, tau_i) in ms (matching fit_residence.py)
- Exact voxel-by-voxel chi2 and AIC (+4) comparison against P1.1 Voronoi MADI full-mask fits
- 32-voxel independent CPU NumPy spot-check (fixed_S0 and free_S0)
- CDMD sub-001 cortical_GM reproduction check using S_cdmd from the paired bank

Writes exclusively under analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from numba import njit, prange

from analysis.neuropil_waveform_pilot.realdata import fit_cdmd as F
from analysis.neuropil_waveform_pilot.realdata import fit_residence as R
from analysis.neuropil_waveform_pilot.stage2 import common as C

ROOT = F.ROOT
OUT = C.PILOT / "outputs" / "realdata" / "c2_and_joint18"
BANK_PATH = OUT / "bank_paired_18_2p19.npz"
WORK = ROOT / "analysis" / "post_abstract_strategy" / "work"
P11_DIR = ROOT / "analysis" / "priority1_audits" / "p1_1_discrepancy_and_transfer"
CDMD_OUT = C.PILOT / "outputs" / "realdata" / "cdmd"

SIGMA_M = F.SIGMA_M  # 0.010934
C2_SHELLS = [
    (13.0, 1500.0), (13.0, 2400.0), (13.0, 3450.0), (13.0, 4750.0), (13.0, 6000.0),
    (30.0, 2300.0), (30.0, 4250.0), (30.0, 6750.0), (30.0, 9850.0),
]
SUBSETS = {
    "A8": np.arange(9, dtype=np.int64),
    "D13": np.arange(5, dtype=np.int64),
    "D30": np.arange(5, 9, dtype=np.int64),
}
PARAM_NAMES = ("v_i", "phi_soma", "R_s", "kappa_m", "D_i", "V_soma_pL")
TAU_NAMES = R.NAMES  # ("tau_n", "tau_s", "tau_i")
NB_TAU = R.NB        # 120


@njit(parallel=True, fastmath=True, cache=True)
def _kernel_free_full(S, Q_mat, LT, invA, logA, Yw, mean, sd, tau_hist, ess, best, bestB, min_chi2_proj):
    """Marginalized flat-prior S0 kernel (matches fit_cdmd._kernel) + V_soma + log10(tau) histograms."""
    V = Yw.shape[0]
    N, R_sh = S.shape
    P = Q_mat.shape[1]
    T = LT.shape[1]
    nb = tau_hist.shape[2]
    log_lo = 0.0
    log_span = 4.0
    for v in prange(V):
        m = -1e300
        sw = 0.0
        sw2 = 0.0
        mu = np.zeros(P)
        m2 = np.zeros(P)
        th = np.zeros((T, nb))
        bj = 0
        bB = 0.0
        max_proj = -1e300
        for j in range(N):
            B = 0.0
            for r in range(R_sh):
                B += S[j, r] * Yw[v, r]
            proj = B * B * invA[j]
            if proj > max_proj:
                max_proj = proj
            lw = 0.5 * proj - 0.5 * logA[j]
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
                    for t in range(T):
                        for k in range(nb):
                            th[t, k] *= sc
                m = lw
                bj = j
                bB = B
            wj = math.exp(lw - m)
            sw += wj
            sw2 += wj * wj
            for p in range(P):
                x = Q_mat[j, p]
                mu[p] += wj * x
                m2[p] += wj * x * x
            for t in range(T):
                k = int((LT[j, t] - log_lo) / log_span * nb)
                if k >= nb:
                    k = nb - 1
                if k < 0:
                    k = 0
                th[t, k] += wj
        for p in range(P):
            a = mu[p] / sw
            mean[v, p] = a
            sd[v, p] = math.sqrt(max(m2[p] / sw - a * a, 0.0))
        for t in range(T):
            for k in range(nb):
                tau_hist[v, t, k] = th[t, k] / sw
        ess[v] = sw * sw / sw2
        best[v] = bj
        bestB[v] = bB
        min_chi2_proj[v] = max_proj


@njit(parallel=True, fastmath=True, cache=True)
def _kernel_fixed_full(S, Q_mat, LT, A, Yw, mean, sd, tau_hist, ess, best, best_lw):
    """Fixed S0 = 1.0 kernel + V_soma + log10(tau) histograms."""
    V = Yw.shape[0]
    N, R_sh = S.shape
    P = Q_mat.shape[1]
    T = LT.shape[1]
    nb = tau_hist.shape[2]
    log_lo = 0.0
    log_span = 4.0
    for v in prange(V):
        m = -1e300
        sw = 0.0
        sw2 = 0.0
        mu = np.zeros(P)
        m2 = np.zeros(P)
        th = np.zeros((T, nb))
        bj = 0
        for j in range(N):
            B = 0.0
            for r in range(R_sh):
                B += S[j, r] * Yw[v, r]
            lw = B - 0.5 * A[j]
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
                    for t in range(T):
                        for k in range(nb):
                            th[t, k] *= sc
                m = lw
                bj = j
            wj = math.exp(lw - m)
            sw += wj
            sw2 += wj * wj
            for p in range(P):
                x = Q_mat[j, p]
                mu[p] += wj * x
                m2[p] += wj * x * x
            for t in range(T):
                k = int((LT[j, t] - log_lo) / log_span * nb)
                if k >= nb:
                    k = nb - 1
                if k < 0:
                    k = 0
                th[t, k] += wj
        for p in range(P):
            a = mu[p] / sw
            mean[v, p] = a
            sd[v, p] = math.sqrt(max(m2[p] / sw - a * a, 0.0))
        for t in range(T):
            for k in range(nb):
                tau_hist[v, t, k] = th[t, k] / sw
        ess[v] = sw * sw / sw2
        best[v] = bj
        best_lw[v] = m


@njit(parallel=True, fastmath=True, cache=True)
def _kernel_free_lite(S, Q_mat, invA, logA, Yw, mean, sd, ess, best, bestB, min_chi2_proj):
    """Fast free-S0 kernel without tau histograms (for D13/D30 subsets and sub-001 check)."""
    V = Yw.shape[0]
    N, R_sh = S.shape
    P = Q_mat.shape[1]
    for v in prange(V):
        m = -1e300
        sw = 0.0
        sw2 = 0.0
        mu = np.zeros(P)
        m2 = np.zeros(P)
        bj = 0
        bB = 0.0
        max_proj = -1e300
        for j in range(N):
            B = 0.0
            for r in range(R_sh):
                B += S[j, r] * Yw[v, r]
            proj = B * B * invA[j]
            if proj > max_proj:
                max_proj = proj
            lw = 0.5 * proj - 0.5 * logA[j]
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
                m = lw
                bj = j
                bB = B
            wj = math.exp(lw - m)
            sw += wj
            sw2 += wj * wj
            for p in range(P):
                x = Q_mat[j, p]
                mu[p] += wj * x
                m2[p] += wj * x * x
        for p in range(P):
            a = mu[p] / sw
            mean[v, p] = a
            sd[v, p] = math.sqrt(max(m2[p] / sw - a * a, 0.0))
        ess[v] = sw * sw / sw2
        best[v] = bj
        bestB[v] = bB
        min_chi2_proj[v] = max_proj


@njit(parallel=True, fastmath=True, cache=True)
def _kernel_fixed_lite(S, Q_mat, A, Yw, mean, sd, ess, best, best_lw):
    """Fast fixed-S0 kernel without tau histograms (for D13/D30 subsets)."""
    V = Yw.shape[0]
    N, R_sh = S.shape
    P = Q_mat.shape[1]
    for v in prange(V):
        m = -1e300
        sw = 0.0
        sw2 = 0.0
        mu = np.zeros(P)
        m2 = np.zeros(P)
        bj = 0
        for j in range(N):
            B = 0.0
            for r in range(R_sh):
                B += S[j, r] * Yw[v, r]
            lw = B - 0.5 * A[j]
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
                m = lw
                bj = j
            wj = math.exp(lw - m)
            sw += wj
            sw2 += wj * wj
            for p in range(P):
                x = Q_mat[j, p]
                mu[p] += wj * x
                m2[p] += wj * x * x
        for p in range(P):
            a = mu[p] / sw
            mean[v, p] = a
            sd[v, p] = math.sqrt(max(m2[p] / sw - a * a, 0.0))
        ess[v] = sw * sw / sw2
        best[v] = bj
        best_lw[v] = m


def make_Q_mat(TH):
    th64 = np.asarray(TH, dtype=np.float64)
    v_soma = (4.0 / 3.0) * np.pi * (th64[:, 2] ** 3) / 1000.0
    return np.ascontiguousarray(np.column_stack([th64, v_soma]))


def fit_voxels(Y, Q_mat, S, subset, mode, LT=None, chunk=4096):
    S_ = np.ascontiguousarray(S[:, subset], dtype=np.float64)
    w = np.full(len(subset), 1.0 / (SIGMA_M ** 2), dtype=np.float64)
    A = np.ascontiguousarray((S_ ** 2 * w).sum(1), dtype=np.float64)
    Yw = np.ascontiguousarray(Y[:, subset] * w, dtype=np.float64)
    V, P = Y.shape[0], Q_mat.shape[1]

    mean = np.empty((V, P), dtype=np.float64)
    sd = np.empty((V, P), dtype=np.float64)
    ess = np.empty(V, dtype=np.float64)
    best = np.empty(V, dtype=np.int64)
    want_tau = LT is not None
    tau_hist = np.empty((V, 3, NB_TAU), dtype=np.float32) if want_tau else None

    t0 = time.time()
    if mode == "free":
        invA = np.ascontiguousarray(1.0 / A, dtype=np.float64)
        logA = np.ascontiguousarray(np.log(A), dtype=np.float64)
        bestB = np.empty(V, dtype=np.float64)
        max_proj = np.empty(V, dtype=np.float64)
        for s in range(0, V, chunk):
            e = min(V, s + chunk)
            if want_tau:
                th_c = np.empty((e - s, 3, NB_TAU), dtype=np.float64)
                _kernel_free_full(
                    S_, Q_mat, LT, invA, logA, Yw[s:e],
                    mean[s:e], sd[s:e], th_c, ess[s:e], best[s:e], bestB[s:e], max_proj[s:e]
                )
                tau_hist[s:e] = th_c.astype(np.float32)
            else:
                _kernel_free_lite(
                    S_, Q_mat, invA, logA, Yw[s:e],
                    mean[s:e], sd[s:e], ess[s:e], best[s:e], bestB[s:e], max_proj[s:e]
                )
        yy = (Y[:, subset] ** 2 * w).sum(1)
        chi2 = np.maximum(yy - bestB ** 2 * invA[best], 0.0)
        chi2_min = np.maximum(yy - max_proj, 0.0)
        S0 = bestB * invA[best]
    elif mode == "fixed":
        best_lw = np.empty(V, dtype=np.float64)
        for s in range(0, V, chunk):
            e = min(V, s + chunk)
            if want_tau:
                th_c = np.empty((e - s, 3, NB_TAU), dtype=np.float64)
                _kernel_fixed_full(
                    S_, Q_mat, LT, A, Yw[s:e],
                    mean[s:e], sd[s:e], th_c, ess[s:e], best[s:e], best_lw[s:e]
                )
                tau_hist[s:e] = th_c.astype(np.float32)
            else:
                _kernel_fixed_lite(
                    S_, Q_mat, A, Yw[s:e],
                    mean[s:e], sd[s:e], ess[s:e], best[s:e], best_lw[s:e]
                )
        yy = (Y[:, subset] ** 2 * w).sum(1)
        chi2 = np.maximum(yy - 2.0 * best_lw, 0.0)
        chi2_min = chi2.copy()
        S0 = np.ones(V, dtype=np.float64)
    else:
        raise ValueError(mode)

    rt = time.time() - t0
    res = dict(
        mean=mean, sd=sd, ess=ess, best=best, map=Q_mat[best],
        chi2=chi2, chi2_min=chi2_min, S0=S0, runtime_s=float(rt),
    )
    if want_tau:
        res["tau_hist"] = tau_hist
    return res


def load_c2_harmonized():
    z = np.load(WORK / "c2pre_sub-01_maps.npz")
    seg_img = nib.load(str(WORK / "c2_sub01_harmonized" / "sub-01_tissue_seg.nii.gz"))
    seg = np.asanyarray(seg_img.dataobj)
    sh = [tuple(map(float, x)) for x in z["shells"].tolist()]
    idx = [sh.index(s) for s in C2_SHELLS]
    M = np.stack([z["mean"][i] for i in idx], axis=-1).reshape(-1, 9).astype(np.float64)

    gm_ids = np.flatnonzero((seg == 2).ravel())
    wm_ids = np.flatnonzero((seg == 5).ravel())
    assert len(gm_ids) == 42655, f"Expected 42655 cortical GM voxels, got {len(gm_ids)}"
    assert len(wm_ids) == 22302, f"Expected 22302 deep WM voxels, got {len(wm_ids)}"

    Y_gm = M[gm_ids]
    Y_wm = M[wm_ids]
    assert np.isfinite(Y_gm).all() and np.isfinite(Y_wm).all(), "Non-finite signals in harmonized C2 masks!"
    return dict(cortical_GM=(gm_ids, Y_gm), deep_WM=(wm_ids, Y_wm))


def cpu_spot_check(Y_all, Q_mat, S_c2, fits_a8, n_check=32, seed=20261205):
    """Independent pure-NumPy float64 spot-check on 32 random C2 voxels for fixed and free S0."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(Y_all.shape[0], size=n_check, replace=False)
    S64 = S_c2.astype(np.float64)
    w = 1.0 / (SIGMA_M ** 2)
    A = (S64 ** 2).sum(1) * w
    invA = 1.0 / A
    logA = np.log(A)
    out = {}
    for mode in ("fixed", "free"):
        max_mean_err = 0.0
        max_sd_err = 0.0
        max_chi2_err = 0.0
        max_s0_err = 0.0
        for vi in idx:
            y = Y_all[vi]
            B = (S64 @ y) * w
            yy = float((y @ y) * w)
            if mode == "fixed":
                lw = B - 0.5 * A
                bj = int(np.argmax(lw))
                chi2_ref = max(yy - 2.0 * lw[bj], 0.0)
                s0_ref = 1.0
            else:
                lw = 0.5 * (B * B) * invA - 0.5 * logA
                bj = int(np.argmax(lw))
                chi2_ref = max(yy - (B[bj] ** 2) * invA[bj], 0.0)
                s0_ref = B[bj] * invA[bj]
            m = float(lw.max())
            # Match the kernel's lw >= m - 30 cutoff (exp(-30) ~ 9e-14)
            ww = np.where(lw >= m - 30.0, np.exp(np.maximum(lw - m, -700.0)), 0.0)
            ww /= ww.sum()
            mu_ref = ww @ Q_mat
            sd_ref = np.sqrt(np.maximum((ww @ (Q_mat ** 2)) - mu_ref ** 2, 0.0))
            max_mean_err = max(max_mean_err, float(np.max(np.abs(mu_ref - fits_a8[mode]["mean"][vi]))))
            max_sd_err = max(max_sd_err, float(np.max(np.abs(sd_ref - fits_a8[mode]["sd"][vi]))))
            max_chi2_err = max(max_chi2_err, float(abs(chi2_ref - fits_a8[mode]["chi2"][vi])))
            max_s0_err = max(max_s0_err, float(abs(s0_ref - fits_a8[mode]["S0"][vi])))
        out[mode] = dict(
            n_voxels=int(n_check),
            max_abs_mean_err=max_mean_err,
            max_abs_sd_err=max_sd_err,
            max_abs_chi2_err=max_chi2_err,
            max_abs_S0_err=max_s0_err,
            passed=bool(max_mean_err < 1e-8 and max_sd_err < 1e-8 and max_chi2_err < 1e-7 and max_s0_err < 1e-9),
        )
        assert out[mode]["passed"], f"CPU spot-check FAILED for {mode}: {out[mode]}"
    return out


def reproduce_cdmd_sub001(Q_mat, S_cdmd):
    """Reproduce CDMD sub-001 cortical GM numbers on the 9 CDMD columns of the paired bank."""
    ref = json.loads((CDMD_OUT / "sub-001" / "sub-001_summary.json").read_text(encoding="utf-8"))
    ref_gm = ref["rois"]["cortical_GM"]
    Y, mask, seg, _ = F.load_subject("sub-001")
    sel = F.ROIS["cortical_GM"](seg[mask])
    Y_gm = Y[sel]
    assert Y_gm.shape[0] == ref_gm["n"] == 49144

    res = fit_voxels(Y_gm, Q_mat, S_cdmd, np.arange(9, dtype=np.int64), mode="free", LT=None)
    diffs = {}
    for i, p in enumerate(C.PARAMS):
        med = float(np.median(res["mean"][:, i]))
        diffs[p] = dict(
            reproduced=med,
            reference=float(ref_gm["median_post_mean"][p]),
            abs_diff=float(abs(med - ref_gm["median_post_mean"][p])),
        )
    chi2_med = float(np.median(res["chi2"]))
    s0_med = float(np.median(res["S0"]))
    ess_med = float(np.median(res["ess"]))
    v_soma_med = float(np.median(res["mean"][:, 5]))
    v_soma_iqr = [float(np.percentile(res["mean"][:, 5], 25)), float(np.percentile(res["mean"][:, 5], 75))]

    max_param_diff = max(v["abs_diff"] for v in diffs.values())
    chi2_diff = abs(chi2_med - float(ref_gm["median_chi2_A8"]))
    s0_diff = abs(s0_med - float(ref_gm["median_S0"]))
    passed = bool(max_param_diff < 1e-6 and chi2_diff < 1e-5 and s0_diff < 1e-6)
    assert passed, f"CDMD sub-001 reproduction failed: max_param_diff={max_param_diff}, chi2_diff={chi2_diff}"
    return dict(
        n_voxels=int(Y_gm.shape[0]),
        param_diffs=diffs,
        chi2_reproduced=chi2_med,
        chi2_reference=float(ref_gm["median_chi2_A8"]),
        chi2_abs_diff=float(chi2_diff),
        S0_reproduced=s0_med,
        S0_reference=float(ref_gm["median_S0"]),
        S0_abs_diff=float(s0_diff),
        ess_reproduced=ess_med,
        ess_reference=float(ref_gm["median_ess"]),
        V_soma_pL_median_post_mean=v_soma_med,
        V_soma_pL_iqr_post_mean=v_soma_iqr,
        passed=passed,
    )


def main():
    t_all = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    bank = np.load(BANK_PATH)
    TH = bank["theta"].astype(np.float64)
    S_cdmd = bank["S_cdmd"].astype(np.float64)
    S_c2 = bank["S_c2"].astype(np.float64)
    Q_mat = make_Q_mat(TH)
    LT = np.ascontiguousarray(R.log_taus(TH), dtype=np.float64)

    # Load harmonized C2 sub-01 masks
    rois_data = load_c2_harmonized()
    gm_ids, Y_gm = rois_data["cortical_GM"]
    wm_ids, Y_wm = rois_data["deep_WM"]
    Y_all = np.vstack([Y_gm, Y_wm])
    n_gm = len(gm_ids)
    roi_slices = {"cortical_GM": slice(0, n_gm), "deep_WM": slice(n_gm, len(Y_all))}
    roi_ids = {"cortical_GM": gm_ids, "deep_WM": wm_ids}
    print(f"[C2 harmonized] loaded cortical_GM={len(gm_ids)}, deep_WM={len(wm_ids)}, total={len(Y_all)}", flush=True)

    # Fit A8, D13, D30 in both fixed and free modes (with checkpoint cache)
    cache_dir = OUT / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fits = {"fixed": {}, "free": {}}
    for mode in ("fixed", "free"):
        for sub_name, sub_idx in SUBSETS.items():
            ck_path = cache_dir / f"c2_{mode}_{sub_name}.npz"
            want_lt = LT if sub_name == "A8" else None
            if ck_path.exists():
                print(f"[C2 fit] loading cached {ck_path.name}", flush=True)
                zck = np.load(ck_path)
                res = {k: zck[k] for k in zck.files}
                res["runtime_s"] = float(res["runtime_s"])
                fits[mode][sub_name] = res
            else:
                print(f"[C2 fit] mode={mode}, subset={sub_name} ({len(sub_idx)} shells)...", flush=True)
                res = fit_voxels(Y_all, Q_mat, S_c2, sub_idx, mode=mode, LT=want_lt)
                assert np.isfinite(res["mean"]).all() and np.isfinite(res["sd"]).all() and np.isfinite(res["chi2"]).all()
                fits[mode][sub_name] = res
                np.savez(ck_path, **res)
            print(f"    done in {res['runtime_s']:.1f}s | GM med chi2={np.median(res['chi2'][:n_gm]):.3f}, WM med chi2={np.median(res['chi2'][n_gm:]):.3f}", flush=True)

    # CPU spot-check on 32 random voxels
    print("[verify] running 32-voxel CPU NumPy spot-check...", flush=True)
    spot = cpu_spot_check(Y_all, Q_mat, S_c2, {"fixed": fits["fixed"]["A8"], "free": fits["free"]["A8"]})
    print(f"    spot-check PASS: fixed max_mean={spot['fixed']['max_abs_mean_err']:.2e}, free max_mean={spot['free']['max_abs_mean_err']:.2e}", flush=True)

    # Reproduce CDMD sub-001 cortical GM
    print("[verify] reproducing CDMD sub-001 cortical_GM (49,144 voxels) on paired bank S_cdmd...", flush=True)
    repro = reproduce_cdmd_sub001(Q_mat, S_cdmd)
    print(f"    sub-001 reproduction PASS: max param diff={max(v['abs_diff'] for v in repro['param_diffs'].values()):.2e}, chi2 diff={repro['chi2_abs_diff']:.2e}, V_soma={repro['V_soma_pL_median_post_mean']:.4f} pL", flush=True)

    # Summarize per ROI and mode, including residence times, D30-D13 drift, and P1.1 MADI chi2/AIC comparison
    summary = {
        "dataset": "Connectome 2.0 sub-01 (preprocessed, P1.1 harmonized T1w segmentation)",
        "sigma_m": SIGMA_M,
        "bank_entries": int(len(TH)),
        "cpu_spot_check_32vox": spot,
        "cdmd_sub001_reproduction": repro,
        "rois": {},
    }
    rows_params = []
    rows_res = []
    rows_madi_cmp = []

    for roi_name, sl in roi_slices.items():
        summary["rois"][roi_name] = {"n_voxels": int(len(roi_ids[roi_name])), "median_signal": np.median(Y_all[sl], axis=0).tolist(), "modes": {}}
        for mode in ("fixed", "free"):
            rA = fits[mode]["A8"]
            r13 = fits[mode]["D13"]
            r30 = fits[mode]["D30"]

            mA = rA["mean"][sl]
            sdA = rA["sd"][sl]
            mapA = rA["map"][sl]
            cA = rA["chi2"][sl]
            cA_min = rA["chi2_min"][sl]
            c13 = r13["chi2"][sl]
            c30 = r30["chi2"][sl]
            dchi_j_minus_s = cA - (c13 + c30)
            s0A = rA["S0"][sl]
            essA = rA["ess"][sl]

            # Residence times from A8 tau_hist
            th_roi = rA["tau_hist"][sl]
            pooled_hist = th_roi.astype(np.float64).mean(0)  # (3, 120)
            pq = R.hist_q(pooled_hist, (0.05, 0.5, 0.95))     # (3 q, 3 tau)
            vq = np.concatenate([
                R.hist_q(th_roi[s:s + 10000].astype(np.float64), (0.5,))
                for s in range(0, th_roi.shape[0], 10000)
            ], axis=1)[0]  # (V_roi, 3 tau)

            res_dict = {}
            for ti, tn in enumerate(TAU_NAMES):
                res_dict[tn] = dict(
                    pooled_median_ms=float(pq[1, ti]),
                    pooled_p05_ms=float(pq[0, ti]),
                    pooled_p95_ms=float(pq[2, ti]),
                    median_of_voxel_medians_ms=float(np.median(vq[:, ti])),
                    iqr_of_voxel_medians_ms=[float(np.percentile(vq[:, ti], 25)), float(np.percentile(vq[:, ti], 75))],
                )
                rows_res.append({
                    "roi": roi_name, "mode": mode, "tau": tn,
                    "pooled_median_ms": pq[1, ti], "pooled_p05_ms": pq[0, ti], "pooled_p95_ms": pq[2, ti],
                    "median_of_voxel_medians_ms": float(np.median(vq[:, ti])),
                })

            # D30 - D13 parameter drift
            m13 = r13["mean"][sl]
            m30 = r30["mean"][sl]
            drift = {p: float(np.median(m30[:, i] - m13[:, i])) for i, p in enumerate(PARAM_NAMES)}
            drift_iqr = {
                p: [float(np.percentile(m30[:, i] - m13[:, i], 25)), float(np.percentile(m30[:, i] - m13[:, i], 75))]
                for i, p in enumerate(PARAM_NAMES)
            }

            # Voxelwise comparison against P1.1 Voronoi MADI (exact same ras_flat!)
            p11_npz = np.load(P11_DIR / f"c2_{roi_name}_{mode}_full.npz")
            assert np.array_equal(p11_npz["ras_flat"], roi_ids[roi_name]), f"Mask mismatch vs P1.1 for {roi_name}/{mode}"
            madi_chi2 = p11_npz["summary"][:, -1].astype(np.float64)
            madi_amp = p11_npz["summary"][:, 8].astype(np.float64)
            # AIC penalty: Neuropil has 5 physical params vs MADI's 3 -> +2*(5-3) = +4
            neu_chi2_cmp = cA_min  # profiled min chi2 for fair comparison with MADI min-SSE chi2
            delta_chi2 = neu_chi2_cmp - madi_chi2
            delta_aic = delta_chi2 + 4.0
            madi_cmp = dict(
                madi_median_chi2=float(np.median(madi_chi2)),
                madi_iqr_chi2=[float(np.percentile(madi_chi2, 25)), float(np.percentile(madi_chi2, 75))],
                neuropil_median_chi2_map=float(np.median(cA)),
                neuropil_median_chi2_min=float(np.median(neu_chi2_cmp)),
                neuropil_iqr_chi2_min=[float(np.percentile(neu_chi2_cmp, 25)), float(np.percentile(neu_chi2_cmp, 75))],
                median_delta_chi2_neu_minus_madi=float(np.median(delta_chi2)),
                frac_voxels_neu_better_unpenalized=float((delta_chi2 < 0).mean()),
                median_delta_aic_neu_minus_madi_plus4=float(np.median(delta_aic)),
                frac_voxels_neu_better_aic_plus4=float((delta_aic < 0).mean()),
                madi_median_amp=float(np.median(madi_amp)),
            )
            rows_madi_cmp.append({"roi": roi_name, "mode": mode, **madi_cmp})

            param_summ = {}
            for i, p in enumerate(PARAM_NAMES):
                param_summ[p] = dict(
                    median_post_mean=float(np.median(mA[:, i])),
                    iqr_post_mean=[float(np.percentile(mA[:, i], 25)), float(np.percentile(mA[:, i], 75))],
                    median_post_sd=float(np.median(sdA[:, i])),
                    median_map=float(np.median(mapA[:, i])),
                    median_D13_post_mean=float(np.median(m13[:, i])),
                    median_D30_post_mean=float(np.median(m30[:, i])),
                    median_D30_minus_D13=drift[p],
                )
                rows_params.append({
                    "roi": roi_name, "mode": mode, "parameter": p,
                    "median_post_mean": param_summ[p]["median_post_mean"],
                    "q25_post_mean": param_summ[p]["iqr_post_mean"][0],
                    "q75_post_mean": param_summ[p]["iqr_post_mean"][1],
                    "median_post_sd": param_summ[p]["median_post_sd"],
                    "median_map": param_summ[p]["median_map"],
                    "median_D13": param_summ[p]["median_D13_post_mean"],
                    "median_D30": param_summ[p]["median_D30_post_mean"],
                    "median_D30_minus_D13": drift[p],
                })

            summary["rois"][roi_name]["modes"][mode] = dict(
                params=param_summ,
                residence_times=res_dict,
                median_k_ne_per_s=float(np.median(4000.0 * mA[:, 3])),
                median_chi2_A8=float(np.median(cA)),
                median_chi2_A8_min=float(np.median(cA_min)),
                median_chi2_D13=float(np.median(c13)),
                median_chi2_D30=float(np.median(c30)),
                joint_minus_separate_chi2_median=float(np.median(dchi_j_minus_s)),
                joint_minus_separate_chi2_iqr=[float(np.percentile(dchi_j_minus_s, 25)), float(np.percentile(dchi_j_minus_s, 75))],
                median_S0=float(np.median(s0A)),
                iqr_S0=[float(np.percentile(s0A, 25)), float(np.percentile(s0A, 75))],
                median_ess=float(np.median(essA)),
                p10_ess=float(np.percentile(essA, 10)),
                D30_minus_D13_drift=drift,
                D30_minus_D13_drift_iqr=drift_iqr,
                vs_p11_madi=madi_cmp,
            )

    # Save tables and summary JSON
    pd.DataFrame(rows_params).to_csv(OUT / "c2_harmonized_voxelwise_params.csv", index=False)
    pd.DataFrame(rows_res).to_csv(OUT / "c2_harmonized_residence_times.csv", index=False)
    pd.DataFrame(rows_madi_cmp).to_csv(OUT / "c2_harmonized_vs_p11_madi.csv", index=False)
    (OUT / "c2_harmonized_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nTask 2 complete in {time.time() - t_all:.1f}s. Key C2 harmonized cortical_GM results:")
    for mode in ("fixed", "free"):
        m = summary["rois"]["cortical_GM"]["modes"][mode]
        ps = m["params"]
        rt = m["residence_times"]
        mc = m["vs_p11_madi"]
        print(
            f"  [{mode:5s}] v_i={ps['v_i']['median_post_mean']:.3f}, phi={ps['phi_soma']['median_post_mean']:.3f}, "
            f"R_s={ps['R_s']['median_post_mean']:.2f} um (V_soma={ps['V_soma_pL']['median_post_mean']:.3f} pL), "
            f"kappa_m={ps['kappa_m']['median_post_mean']:.4f}, D_i={ps['D_i']['median_post_mean']:.2f} | "
            f"tau_n={rt['tau_n']['pooled_median_ms']:.1f}, tau_s={rt['tau_s']['pooled_median_ms']:.1f}, tau_i={rt['tau_i']['pooled_median_ms']:.1f} ms | "
            f"chi2={m['median_chi2_A8']:.2f} (MADI={mc['madi_median_chi2']:.2f}, neu<MADI={100*mc['frac_voxels_neu_better_unpenalized']:.1f}%, AIC+4={100*mc['frac_voxels_neu_better_aic_plus4']:.1f}%), "
            f"J-S={m['joint_minus_separate_chi2_median']:.2f}, S0={m['median_S0']:.3f}"
        )


if __name__ == "__main__":
    main()
