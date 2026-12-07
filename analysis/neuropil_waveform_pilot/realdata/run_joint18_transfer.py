"""Task 3: Full 18-shell (CDMD + C2) joint fit & bidirectional CDMD <-> C2 transfer race.

4-way model comparison:
  1. Voronoi_MADI    (3 params, 74,613-entry rhoV2x libraries)
  2. MADI_plus_stick (4 params, library + non-exchanging stick f in [0, 0.40], D_a=2.0)
  3. SMEX            (4 params, stick-exchange model via nexi_model.smex_signal)
  4. Neuropil_5D     (5 params, 524,288-entry paired Sobol bank)

Evaluated on:
  (A) Matched P1.1 ROI-median signals (14-subject CDMD part-real cortical_GM & cerebral_WM
      paired with P1.1 harmonized C2 sub-01 cortical_GM & deep_WM)
  (B) The exact 7 human cortical comparator pairs from human_b2_comparison.csv

Across amplitude/likelihood modes:
  1. a_fixed    : a_CDMD = a_C2 = 1.0, sigma_m = 0.010934
  2. B2_shared  : Bretthorst b0-anchored (CDMD w0=50, C2 w0=86)
  3. B2_4block  : Bretthorst b0-anchored (CDMD w0=50, C2 4-AP-block w0=[22,20,19,25])
  4. a_profiled : per-dataset free amplitude in [0.80, 1.25], sigma_m = 0.010934

Writes exclusively under analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import erf, logsumexp

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis/post_abstract_strategy/probes"))
sys.path.insert(0, str(ROOT / "analysis/cdmd_cohort/nexi_comparison"))
import pas  # noqa: E402
import nexi_model as nm  # noqa: E402

OUT = ROOT / "analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18"
BANK_PATH = OUT / "bank_paired_18_2p19.npz"
WORK = ROOT / "analysis/post_abstract_strategy/work"
P11_DIR = ROOT / "analysis/priority1_audits/p1_1_discrepancy_and_transfer"
HUMAN_B2_CSV = ROOT / "analysis/post_abstract_strategy/neuropil_phantom_validation/tables/human_b2_comparison.csv"

SIGMA_M = 0.010934
AMP_BOUNDS = (0.80, 1.25)
VI_MIN, VI_MAX = 0.40, 0.99
DA_STICK = 2.0
FGRID = np.round(0.025 * np.arange(17), 3)

B_SHORT = [1500.0, 2400.0, 3450.0, 4750.0, 6000.0]
B_LONG = [2300.0, 4250.0, 6750.0, 9850.0]
B_ALL = np.array(B_SHORT + B_LONG, dtype=np.float64)
B_MS = np.ascontiguousarray(B_ALL / 1000.0, dtype=np.float64)
S_STICK = np.sqrt(np.pi / (4.0 * DA_STICK * B_MS)) * erf(np.sqrt(DA_STICK * B_MS))

SH_CDMD = [(19.0, b) for b in B_SHORT] + [(49.0, b) for b in B_LONG]
SH_C2 = [(13.0, b) for b in B_SHORT] + [(30.0, b) for b in B_LONG]
DEL_CDMD = np.ascontiguousarray([19.0] * 5 + [49.0] * 4, dtype=np.float64)
DEL_C2 = np.ascontiguousarray([13.0] * 5 + [30.0] * 4, dtype=np.float64)

N_DIR_9 = np.array([32, 64, 64, 64, 64, 32, 64, 64, 64], dtype=np.float64)
CDMD_BLOCK = [([0, 1, 2, 3, 4, 5, 6, 7, 8], 50.0)]
C2_SHARED_BLOCK = [([0, 1, 2, 3, 4, 5, 6, 7, 8], 86.0)]
C2_4BLOCKS = [([0], 22.0), ([1, 2, 3, 4], 20.0), ([5], 19.0), ([6, 7, 8], 25.0)]


# --------------------------------------------------------------------------- Data Loading
def load_all_pairs():
    """Return list of dicts: group, pair_id, cdmd_label, c2_label, y_cdmd (9,), y_c2 (9,)."""
    pairs = []

    # (A) P1.1 matched ROI-median signals (14-subject CDMD part-real vs harmonized C2 sub-01)
    cdmd_gm_list, cdmd_wm_list = [], []
    for n in range(1, 15):
        d = np.load(P11_DIR / f"sub-{n:03d}_roi_a8.npz")
        cdmd_gm_list.append(d["measured"][d["region"] == 0].astype(np.float64))
        cdmd_wm_list.append(d["measured"][d["region"] == 1].astype(np.float64))
    y_cdmd_gm = np.median(np.vstack(cdmd_gm_list), axis=0)
    y_cdmd_wm = np.median(np.vstack(cdmd_wm_list), axis=0)

    z = np.load(WORK / "c2pre_sub-01_maps.npz")
    seg = np.asanyarray(nib.load(str(WORK / "c2_sub01_harmonized/sub-01_tissue_seg.nii.gz")).dataobj)
    sh = [tuple(map(float, x)) for x in z["shells"].tolist()]
    idx = [sh.index(s) for s in SH_C2]
    M = np.stack([z["mean"][i] for i in idx], axis=-1).reshape(-1, 9).astype(np.float64)
    y_c2_gm = np.median(M[(seg == 2).ravel()], axis=0)
    y_c2_wm = np.median(M[(seg == 5).ravel()], axis=0)

    pairs.append(dict(group="P1.1_ROI_median", pair_id="P1.1_cortical_GM",
                      cdmd_label="CDMD 14-sub part-real cortical_GM", c2_label="C2 sub-01 harmonized cortical_GM",
                      y_cdmd=y_cdmd_gm, y_c2=y_c2_gm))
    pairs.append(dict(group="P1.1_ROI_median", pair_id="P1.1_deep_WM",
                      cdmd_label="CDMD 14-sub part-real cerebral_WM", c2_label="C2 sub-01 harmonized deep_WM",
                      y_cdmd=y_cdmd_wm, y_c2=y_c2_wm))

    # (B) Exact 7 human cortical comparator pairs from human_b2_comparison.csv
    win_df = pd.read_csv(WORK / "window_test_signals.csv", index_col=0)
    pre_df = pd.read_csv(WORK / "preproc_test_signals.csv", index_col=0)
    human_7 = [
        ("H1_mag_s02", "CDMD mag 2nd-moment", win_df["CDMD mag 2nd-moment"].values, "C2 sub-02", win_df["C2 sub-02 mag 2nd-moment"].values),
        ("H2_mag_s03", "CDMD mag 2nd-moment", win_df["CDMD mag 2nd-moment"].values, "C2 sub-03", win_df["C2 sub-03 mag 2nd-moment"].values),
        ("H3_mag_s01pre2m", "CDMD mag 2nd-moment", win_df["CDMD mag 2nd-moment"].values, "C2 sub-01pre (2nd-mom)", pre_df["C2 sub-01pre mag 2nd-moment"].values),
        ("H4_mag_s01prerm", "CDMD mag 2nd-moment", win_df["CDMD mag 2nd-moment"].values, "C2 sub-01pre (rice-mean)", pre_df["C2 sub-01pre mag rice-mean"].values),
        ("H5_real_s02", "CDMD real", win_df["CDMD real"].values, "C2 sub-02", win_df["C2 sub-02 mag 2nd-moment"].values),
        ("H6_real_s03", "CDMD real", win_df["CDMD real"].values, "C2 sub-03", win_df["C2 sub-03 mag 2nd-moment"].values),
        ("H7_real_s01pre2m", "CDMD real", win_df["CDMD real"].values, "C2 sub-01pre (2nd-mom)", pre_df["C2 sub-01pre mag 2nd-moment"].values),
    ]
    for pid, cl, yc, c2l, y2 in human_7:
        pairs.append(dict(group="Human_7_comparators", pair_id=pid, cdmd_label=cl, c2_label=c2l,
                          y_cdmd=np.asarray(yc, dtype=np.float64), y_c2=np.asarray(y2, dtype=np.float64)))
    return pairs


# --------------------------------------------------------------------------- Generic Library / Bank Solvers
def eval_b2_logL(y, X, blocks):
    """Exact Bretthorst B2 log-likelihood for one signal vector y (len K) against bank X (N, K).

    blocks: list of (col_indices, omega_b0) where col_indices index into y and X, and each block
            has weights N_DIR_9[c % 9] for b>0 shells plus omega_b0 for the b0=1 anchor.
    Returns logL (N,), s0_per_block (N, m), s0_wmean (N,), chi2_sigm (N,).
    """
    N = X.shape[0]
    m = len(blocks)
    N_obs = sum(len(sh) + 1 for sh, _ in blocks)
    dof = N_obs - m

    mm_total = 0.0
    proj_total = np.zeros(N, dtype=np.float64)
    slr = np.zeros(N, dtype=np.float64)
    ok = np.ones(N, dtype=bool)
    s0_list = []
    b_weights = []

    for sh, w0 in blocks:
        sh_arr = np.asarray(sh, dtype=int)
        w = np.concatenate([N_DIR_9[sh_arr % 9], [w0]])
        sqw = np.sqrt(w)
        Mb = np.concatenate([y[sh_arr], [1.0]]) * sqw
        mm_total += float(Mb @ Mb)
        Sb = np.concatenate([X[:, sh_arr], np.ones((N, 1), dtype=np.float64)], axis=1) * sqw[None, :]
        ss = (Sb * Sb).sum(1)
        ms = Sb @ Mb
        ok &= (ms > 0.0)
        proj_total += (ms * ms) / ss
        slr += np.log(ss)
        s0_list.append(ms / ss)
        b_weights.append(w.sum())

    Q = np.maximum(mm_total - proj_total, 1e-12 * mm_total)
    logL = np.where(ok, -0.5 * slr - 0.5 * dof * np.log(Q), -np.inf)
    s0_mat = np.column_stack(s0_list)  # (N, m)
    bw = np.asarray(b_weights, dtype=np.float64)
    bw /= bw.sum()
    s0_wmean = s0_mat @ bw
    return logL, s0_mat, s0_wmean, Q, dof


def fit_bank_9(y, X, mode, blocks_b2=None, log_prior=None):
    """Fit a 9-shell signal y against bank X (N, 9).

    Returns dict with best_idx, chi2, a_hat, logL, posterior weights W, s0_per_block (for B2).
    """
    N = X.shape[0]
    if mode == "a_fixed":
        res = (y[None, :] - X) / SIGMA_M
        chi2 = (res * res).sum(1)
        logL = -0.5 * chi2
        a_hat = np.ones(N, dtype=np.float64)
        idx = int(np.argmin(chi2))
        s0_best = 1.0
        chi2_best = float(chi2[idx])
        s0_blocks_best = np.array([1.0])
    elif mode == "a_profiled":
        Xs = y / SIGMA_M
        Ys = X / SIGMA_M
        XX = float(Xs @ Xs)
        YY = (Ys * Ys).sum(1)
        XY = Ys @ Xs
        a_hat = np.clip(XY / YY, AMP_BOUNDS[0], AMP_BOUNDS[1])
        chi2 = np.maximum(XX - 2.0 * a_hat * XY + (a_hat * a_hat) * YY, 0.0)
        logL = -0.5 * chi2
        idx = int(np.argmin(chi2))
        s0_best = float(a_hat[idx])
        chi2_best = float(chi2[idx])
        s0_blocks_best = np.array([s0_best])
    elif mode in ("B2_shared", "B2_4block"):
        logL, s0_mat, s0_wmean, Q, dof = eval_b2_logL(y, X, blocks_b2)
        idx = int(np.argmax(logL))
        s0_blocks_best = s0_mat[idx]
        s0_best = float(s0_wmean[idx])
        a_hat = s0_wmean
        pred9 = np.empty(9, dtype=np.float64)
        for bi, (sh, _) in enumerate(blocks_b2):
            pred9[sh] = s0_blocks_best[bi] * X[idx, sh]
        chi2_best = float(np.sum(((y - pred9) / SIGMA_M) ** 2))
    else:
        raise ValueError(mode)

    lw = logL if log_prior is None else (logL + log_prior)
    lZ = float(logsumexp(lw))
    W = np.exp(lw - lZ)
    return dict(idx=idx, chi2=chi2_best, a=s0_best, a_all=a_hat, s0_blocks=s0_blocks_best, W=W, logL=logL)


def fit_bank_18(y_cdmd, y_c2, X_cdmd, X_c2, mode, blocks_c2=None, log_prior=None):
    """Joint 18-shell fit on paired bank (X_cdmd, X_c2)."""
    N = X_cdmd.shape[0]
    y18 = np.concatenate([y_cdmd, y_c2])
    if mode == "a_fixed":
        r_c = (y_cdmd[None, :] - X_cdmd) / SIGMA_M
        r_2 = (y_c2[None, :] - X_c2) / SIGMA_M
        chi2_c = (r_c * r_c).sum(1)
        chi2_2 = (r_2 * r_2).sum(1)
        chi2 = chi2_c + chi2_2
        logL = -0.5 * chi2
        idx = int(np.argmin(chi2))
        a_c, a_2 = 1.0, 1.0
        chi2_best = float(chi2[idx])
        chi2_c_best, chi2_2_best = float(chi2_c[idx]), float(chi2_2[idx])
    elif mode == "a_profiled":
        # Separate free amplitude per dataset in [0.80, 1.25] (absorbs TE 77 vs 53 ms)
        def _c9(y, X):
            Xs = y / SIGMA_M
            Ys = X / SIGMA_M
            XX = float(Xs @ Xs)
            YY = (Ys * Ys).sum(1)
            XY = Ys @ Xs
            a = np.clip(XY / YY, AMP_BOUNDS[0], AMP_BOUNDS[1])
            c = np.maximum(XX - 2.0 * a * XY + (a * a) * YY, 0.0)
            return c, a
        chi2_c, ac = _c9(y_cdmd, X_cdmd)
        chi2_2, a2 = _c9(y_c2, X_c2)
        chi2 = chi2_c + chi2_2
        logL = -0.5 * chi2
        idx = int(np.argmin(chi2))
        a_c, a_2 = float(ac[idx]), float(a2[idx])
        chi2_best = float(chi2[idx])
        chi2_c_best, chi2_2_best = float(chi2_c[idx]), float(chi2_2[idx])
    elif mode in ("B2_shared", "B2_4block"):
        X18 = np.hstack([X_cdmd, X_c2])
        blocks_18 = list(CDMD_BLOCK) + [([s + 9 for s in sh], w0) for sh, w0 in blocks_c2]
        logL, s0_mat, s0_wmean, Q, dof = eval_b2_logL(y18, X18, blocks_18)
        idx = int(np.argmax(logL))
        s0_b = s0_mat[idx]
        pred18 = np.empty(18, dtype=np.float64)
        for bi, (sh, _) in enumerate(blocks_18):
            pred18[sh] = s0_b[bi] * X18[idx, sh]
        res18 = (y18 - pred18) / SIGMA_M
        chi2_c_best = float(np.sum(res18[:9] ** 2))
        chi2_2_best = float(np.sum(res18[9:] ** 2))
        chi2_best = chi2_c_best + chi2_2_best
        a_c = float(s0_b[0])
        # weighted mean of C2 blocks
        bw2 = np.array([N_DIR_9[sh].sum() + w0 for sh, w0 in blocks_c2], dtype=np.float64)
        bw2 /= bw2.sum()
        a_2 = float(s0_b[1:] @ bw2)
    else:
        raise ValueError(mode)

    lw = logL if log_prior is None else (logL + log_prior)
    lZ = float(logsumexp(lw))
    W = np.exp(lw - lZ)
    return dict(idx=idx, chi2=chi2_best, chi2_cdmd=chi2_c_best, chi2_c2=chi2_2_best, a_cdmd=a_c, a_c2=a_2, W=W)


def eval_transfer_metrics(y_tgt, pred_tgt, chi2_insample):
    res = (y_tgt - pred_tgt) / SIGMA_M
    chi2 = float(res @ res)
    return dict(
        chi2=chi2,
        excess=chi2 - float(chi2_insample),
        mean_short=float(res[:5].mean()),
        mean_long=float(res[5:].mean()),
    )


def eval_transfer_refit_amp(y_tgt, raw_pred_tgt, chi2_insample):
    """Profile target amplitude in [0.80, 1.25] with frozen physical parameters (matches matched_models.py)."""
    Xs = y_tgt / SIGMA_M
    Ys = raw_pred_tgt / SIGMA_M
    a = float(np.clip((Xs @ Ys) / (Ys @ Ys), AMP_BOUNDS[0], AMP_BOUNDS[1]))
    m = eval_transfer_metrics(y_tgt, a * raw_pred_tgt, chi2_insample)
    m["a_refit"] = a
    return m


# --------------------------------------------------------------------------- SMEX Fitter
def smex_predict_9(p4, bms, Delta, delta):
    f, tex, di, de = p4
    return nm.smex_signal(float(tex), float(di), float(de), float(f), bms, Delta, float(delta),
                          nm.XI, nm.WXI, nm.N_RAMP)


def fit_smex_9(y, bms, Delta, delta, mode, blocks_b2=None):
    """Multi-start least-squares fit of 4-param SMEX (f, t_ex, D_i, D_e)."""
    starts = [
        (0.35, 25.0, 2.0, 0.8),
        (0.45, 15.0, 3.0, 0.8),
        (0.30, 45.0, 2.5, 0.7),
        (0.50, 10.0, 1.5, 0.9),
        (0.25, 30.0, 1.0, 0.8),
        (0.60, 40.0, 2.5, 1.0),
        (0.40, 60.0, 3.2, 0.75),
        (0.20, 18.0, 0.8, 0.7),
        (0.55, 22.0, 3.4, 0.85),
        (0.35, 80.0, 2.2, 0.65),
    ]
    lo4 = np.array([0.1, 1.0, 0.1, 0.1])
    hi4 = np.array([0.9, 150.0, 3.5, 3.5])

    best_obj = np.inf
    best_p = None
    best_a = 1.0
    best_chi2 = np.inf

    if mode in ("a_fixed", "a_profiled"):
        for s0 in starts:
            if mode == "a_fixed":
                def fun(x):
                    return (smex_predict_9(x, bms, Delta, delta) - y) / SIGMA_M
                r = least_squares(fun, np.array(s0), bounds=(lo4, hi4), xtol=1e-10, ftol=1e-10)
                c2 = float(r.fun @ r.fun)
                if c2 < best_obj:
                    best_obj, best_p, best_a, best_chi2 = c2, r.x.copy(), 1.0, c2
            else:
                def fun(x):
                    return (x[4] * smex_predict_9(x[:4], bms, Delta, delta) - y) / SIGMA_M
                r = least_squares(fun, np.array(list(s0) + [1.0]),
                                  bounds=(np.append(lo4, AMP_BOUNDS[0]), np.append(hi4, AMP_BOUNDS[1])),
                                  xtol=1e-10, ftol=1e-10)
                c2 = float(r.fun @ r.fun)
                if c2 < best_obj:
                    best_obj, best_p, best_a, best_chi2 = c2, r.x[:4].copy(), float(r.x[4]), c2
    else:
        # B2_shared / B2_4block: minimize -logL via Nelder-Mead / Powell or least_squares on weighted blocks
        # Note: in B2, for any p4 we can compute exact -logL analytically. Use scipy.optimize.minimize (L-BFGS-B/Powell).
        from scipy.optimize import minimize
        b_weights = np.array([N_DIR_9[sh].sum() + w0 for sh, w0 in blocks_b2], dtype=np.float64)
        b_weights /= b_weights.sum()
        N_obs = sum(len(sh) + 1 for sh, _ in blocks_b2)
        dof = N_obs - len(blocks_b2)

        def neg_logL(p4):
            if np.any(p4 < lo4) or np.any(p4 > hi4):
                return 1e12
            S9 = smex_predict_9(p4, bms, Delta, delta)
            mm, proj, slr = 0.0, 0.0, 0.0
            for sh, w0 in blocks_b2:
                sh_a = np.asarray(sh, dtype=int)
                w = np.concatenate([N_DIR_9[sh_a], [w0]])
                sqw = np.sqrt(w)
                Mb = np.concatenate([y[sh_a], [1.0]]) * sqw
                Sb = np.concatenate([S9[sh_a], [1.0]]) * sqw
                mm += float(Mb @ Mb)
                ss = float(Sb @ Sb)
                ms = float(Mb @ Sb)
                if ms <= 0:
                    return 1e12
                proj += (ms * ms) / ss
                slr += np.log(ss)
            Q = max(mm - proj, 1e-12 * mm)
            return 0.5 * slr + 0.5 * dof * np.log(Q)

        for s0 in starts[:6]:
            r = minimize(neg_logL, np.array(s0), method="Powell", bounds=list(zip(lo4, hi4)),
                         options=dict(ftol=1e-9, xtol=1e-7, maxiter=2000))
            if r.fun < best_obj:
                best_obj = float(r.fun)
                best_p = np.clip(r.x, lo4, hi4)

        S9 = smex_predict_9(best_p, bms, Delta, delta)
        s0_list = []
        pred9 = np.empty(9, dtype=np.float64)
        for sh, w0 in blocks_b2:
            sh_a = np.asarray(sh, dtype=int)
            w = np.concatenate([N_DIR_9[sh_a], [w0]])
            sqw = np.sqrt(w)
            Mb = np.concatenate([y[sh_a], [1.0]]) * sqw
            Sb = np.concatenate([S9[sh_a], [1.0]]) * sqw
            a_b = float((Mb @ Sb) / (Sb @ Sb))
            s0_list.append(a_b)
            pred9[sh_a] = a_b * S9[sh_a]
        best_a = float(np.asarray(s0_list) @ b_weights)
        best_chi2 = float(np.sum(((y - pred9) / SIGMA_M) ** 2))

    return dict(p=best_p, a=best_a, chi2=best_chi2)


def fit_smex_18(y_cdmd, y_c2, mode, blocks_c2=None):
    starts = [
        (0.35, 25.0, 2.0, 0.8),
        (0.40, 20.0, 3.0, 0.8),
        (0.30, 35.0, 1.0, 0.8),
        (0.45, 15.0, 3.4, 0.8),
        (0.25, 28.0, 0.9, 0.78),
        (0.50, 18.0, 2.5, 0.85),
    ]
    lo4 = np.array([0.1, 1.0, 0.1, 0.1])
    hi4 = np.array([0.9, 150.0, 3.5, 3.5])
    best_obj = np.inf
    best_p = None
    a_c, a_2 = 1.0, 1.0
    chi2_best, chi2_c, chi2_2 = np.inf, np.inf, np.inf

    if mode in ("a_fixed", "a_profiled"):
        for s0 in starts:
            if mode == "a_fixed":
                def fun(x):
                    rc = (smex_predict_9(x, B_MS, DEL_CDMD, 8.0) - y_cdmd) / SIGMA_M
                    r2 = (smex_predict_9(x, B_MS, DEL_C2, 6.0) - y_c2) / SIGMA_M
                    return np.concatenate([rc, r2])
                r = least_squares(fun, np.array(s0), bounds=(lo4, hi4), xtol=1e-10, ftol=1e-10)
                c2 = float(r.fun @ r.fun)
                if c2 < best_obj:
                    best_obj, best_p = c2, r.x.copy()
                    a_c, a_2 = 1.0, 1.0
                    chi2_c, chi2_2, chi2_best = float(r.fun[:9] @ r.fun[:9]), float(r.fun[9:] @ r.fun[9:]), c2
            else:
                def fun(x):
                    rc = (x[4] * smex_predict_9(x[:4], B_MS, DEL_CDMD, 8.0) - y_cdmd) / SIGMA_M
                    r2 = (x[5] * smex_predict_9(x[:4], B_MS, DEL_C2, 6.0) - y_c2) / SIGMA_M
                    return np.concatenate([rc, r2])
                r = least_squares(fun, np.array(list(s0) + [1.0, 1.0]),
                                  bounds=(np.append(lo4, [AMP_BOUNDS[0], AMP_BOUNDS[0]]),
                                          np.append(hi4, [AMP_BOUNDS[1], AMP_BOUNDS[1]])),
                                  xtol=1e-10, ftol=1e-10)
                c2 = float(r.fun @ r.fun)
                if c2 < best_obj:
                    best_obj, best_p = c2, r.x[:4].copy()
                    a_c, a_2 = float(r.x[4]), float(r.x[5])
                    chi2_c, chi2_2, chi2_best = float(r.fun[:9] @ r.fun[:9]), float(r.fun[9:] @ r.fun[9:]), c2
    else:
        from scipy.optimize import minimize
        y18 = np.concatenate([y_cdmd, y_c2])
        blocks_18 = list(CDMD_BLOCK) + [([s + 9 for s in sh], w0) for sh, w0 in blocks_c2]
        N_obs = sum(len(sh) + 1 for sh, _ in blocks_18)
        dof = N_obs - len(blocks_18)

        def neg_logL(p4):
            if np.any(p4 < lo4) or np.any(p4 > hi4):
                return 1e12
            S18 = np.concatenate([smex_predict_9(p4, B_MS, DEL_CDMD, 8.0), smex_predict_9(p4, B_MS, DEL_C2, 6.0)])
            mm, proj, slr = 0.0, 0.0, 0.0
            for sh, w0 in blocks_18:
                sh_a = np.asarray(sh, dtype=int)
                w = np.concatenate([N_DIR_9[sh_a % 9], [w0]])
                sqw = np.sqrt(w)
                Mb = np.concatenate([y18[sh_a], [1.0]]) * sqw
                Sb = np.concatenate([S18[sh_a], [1.0]]) * sqw
                mm += float(Mb @ Mb)
                ss = float(Sb @ Sb)
                ms = float(Mb @ Sb)
                if ms <= 0:
                    return 1e12
                proj += (ms * ms) / ss
                slr += np.log(ss)
            Q = max(mm - proj, 1e-12 * mm)
            return 0.5 * slr + 0.5 * dof * np.log(Q)

        for s0 in starts[:4]:
            r = minimize(neg_logL, np.array(s0), method="Powell", bounds=list(zip(lo4, hi4)),
                         options=dict(ftol=1e-9, xtol=1e-7, maxiter=2000))
            if r.fun < best_obj:
                best_obj = float(r.fun)
                best_p = np.clip(r.x, lo4, hi4)

        S18 = np.concatenate([smex_predict_9(best_p, B_MS, DEL_CDMD, 8.0), smex_predict_9(best_p, B_MS, DEL_C2, 6.0)])
        pred18 = np.empty(18, dtype=np.float64)
        s0_b = []
        for sh, w0 in blocks_18:
            sh_a = np.asarray(sh, dtype=int)
            w = np.concatenate([N_DIR_9[sh_a % 9], [w0]])
            sqw = np.sqrt(w)
            Mb = np.concatenate([y18[sh_a], [1.0]]) * sqw
            Sb = np.concatenate([S18[sh_a], [1.0]]) * sqw
            ab = float((Mb @ Sb) / (Sb @ Sb))
            s0_b.append(ab)
            pred18[sh_a] = ab * S18[sh_a]
        res18 = (y18 - pred18) / SIGMA_M
        chi2_c = float(res18[:9] @ res18[:9])
        chi2_2 = float(res18[9:] @ res18[9:])
        chi2_best = chi2_c + chi2_2
        a_c = float(s0_b[0])
        bw2 = np.array([N_DIR_9[sh].sum() + w0 for sh, w0 in blocks_c2], dtype=np.float64)
        bw2 /= bw2.sum()
        a_2 = float(np.asarray(s0_b[1:]) @ bw2)

    return dict(p=best_p, a_cdmd=a_c, a_c2=a_2, chi2=chi2_best, chi2_cdmd=chi2_c, chi2_c2=chi2_2)


# --------------------------------------------------------------------------- Main
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = load_all_pairs()
    print(f"[Task 3] loaded {len(pairs)} pairs (2 P1.1 ROI-median + 7 human comparators)", flush=True)

    # Load Voronoi MADI libraries
    lib_c = pas.Lib(WORK / "lib_d8_D19-49_allb_rhoV2x.npz", vi_min=VI_MIN, vi_max=VI_MAX)
    lib_2 = pas.Lib(WORK / "lib_d6_D13-30_allb_rhoV2x.npz", vi_min=VI_MIN, vi_max=VI_MAX)
    assert lib_c.N == lib_2.N == 74613
    X_madi_c = lib_c.signals(SH_CDMD)
    X_madi_2 = lib_2.signals(SH_C2)
    log_q_madi = np.log(lib_c.q)

    # Load 5D Neuropil paired bank
    bank = np.load(BANK_PATH)
    TH_neu = bank["theta"].astype(np.float64)
    V_soma_neu = (4.0 / 3.0) * np.pi * (TH_neu[:, 2] ** 3) / 1000.0
    Q_neu = np.column_stack([TH_neu, V_soma_neu])
    S_neu_c = bank["S_cdmd"].astype(np.float64)
    S_neu_2 = bank["S_c2"].astype(np.float64)
    print(f"[Task 3] loaded MADI ({lib_c.N}) and Neuropil ({len(TH_neu)}) paired banks", flush=True)

    modes_cfg = [
        ("a_fixed", None, None),
        ("B2_shared", CDMD_BLOCK, C2_SHARED_BLOCK),
        ("B2_4block", CDMD_BLOCK, C2_4BLOCKS),
        ("a_profiled", None, None),
    ]

    race_rows = []
    neu_detail_rows = []

    for mode_name, blk_c, blk_2 in modes_cfg:
        tm = time.time()
        print(f"\n--- Running mode: {mode_name} ---", flush=True)
        for pr in pairs:
            yc, y2 = pr["y_cdmd"], pr["y_c2"]
            base_meta = dict(group=pr["group"], pair_id=pr["pair_id"],
                             cdmd_label=pr["cdmd_label"], c2_label=pr["c2_label"], mode=mode_name)

            # ---- 1. Voronoi MADI (M1) ----
            fc = fit_bank_9(yc, X_madi_c, mode_name, blk_c, log_q_madi)
            f2 = fit_bank_9(y2, X_madi_2, mode_name, blk_2, log_q_madi)
            fj = fit_bank_18(yc, y2, X_madi_c, X_madi_2, mode_name, blk_2, log_q_madi)
            tr_c2 = eval_transfer_metrics(y2, fc["a"] * X_madi_2[fc["idx"]], f2["chi2"])
            tr_cm = eval_transfer_metrics(yc, f2["a"] * X_madi_c[f2["idx"]], fc["chi2"])
            tr_c2_refit = eval_transfer_refit_amp(y2, X_madi_2[fc["idx"]], f2["chi2"]) if mode_name == "a_profiled" else None
            tr_cm_refit = eval_transfer_refit_amp(yc, X_madi_c[f2["idx"]], fc["chi2"]) if mode_name == "a_profiled" else None
            V_c, V_2 = float(lib_c.V[fc["idx"]]), float(lib_2.V[f2["idx"]])
            pV_c, pV_2 = float(fc["W"] @ lib_c.V), float(f2["W"] @ lib_2.V)
            race_rows.append({
                **base_meta, "model": "Voronoi_MADI", "n_params": 3,
                "chi2_sep_CDMD": fc["chi2"], "chi2_sep_C2": f2["chi2"],
                "chi2_sep_sum": fc["chi2"] + f2["chi2"],
                "chi2_joint_18": fj["chi2"], "delta_chi2_joint_minus_sep": fj["chi2"] - (fc["chi2"] + f2["chi2"]),
                "V_CDMD": V_c, "V_C2": V_2, "V_ratio": V_2 / V_c,
                "post_V_CDMD": pV_c, "post_V_C2": pV_2, "post_V_ratio": pV_2 / pV_c,
                "a_sep_CDMD": fc["a"], "a_sep_C2": f2["a"], "a_joint_CDMD": fj["a_cdmd"], "a_joint_C2": fj["a_c2"],
                "chi2_tr_CDMDtoC2": tr_c2["chi2"], "excess_tr_CDMDtoC2": tr_c2["excess"],
                "res_short_CDMDtoC2": tr_c2["mean_short"], "res_long_CDMDtoC2": tr_c2["mean_long"],
                "chi2_tr_C2toCDMD": tr_cm["chi2"], "excess_tr_C2toCDMD": tr_cm["excess"],
                "res_short_C2toCDMD": tr_cm["mean_short"], "res_long_C2toCDMD": tr_cm["mean_long"],
                "chi2_tr_CDMDtoC2_amprefit": tr_c2_refit["chi2"] if tr_c2_refit else np.nan,
                "excess_tr_CDMDtoC2_amprefit": tr_c2_refit["excess"] if tr_c2_refit else np.nan,
                "chi2_tr_C2toCDMD_amprefit": tr_cm_refit["chi2"] if tr_cm_refit else np.nan,
                "excess_tr_C2toCDMD_amprefit": tr_cm_refit["excess"] if tr_cm_refit else np.nan,
                "chi2_tr_PP_CDMDtoC2": np.nan, "excess_tr_PP_CDMDtoC2": np.nan,
                "res_short_PP_CDMDtoC2": np.nan, "res_long_PP_CDMDtoC2": np.nan,
                "chi2_tr_PP_C2toCDMD": np.nan, "excess_tr_PP_C2toCDMD": np.nan,
                "res_short_PP_C2toCDMD": np.nan, "res_long_PP_C2toCDMD": np.nan,
            })

            # ---- 2. MADI + non-exchanging stick (M2) ----
            def _fit_m2_9(y, X, blk):
                best_r, best_f, best_score = None, 0.0, -np.inf
                for f in FGRID:
                    Xm = (1.0 - f) * X + f * S_STICK[None, :]
                    r = fit_bank_9(y, Xm, mode_name, blk, log_q_madi)
                    score = float(r["logL"][r["idx"]])
                    if score > best_score:
                        best_score, best_r, best_f = score, r, float(f)
                return best_r, best_f

            def _fit_m2_18(yc_, y2_, blk2):
                best_r, best_f, best_score = None, 0.0, np.inf
                for f in FGRID:
                    Xmc = (1.0 - f) * X_madi_c + f * S_STICK[None, :]
                    Xm2 = (1.0 - f) * X_madi_2 + f * S_STICK[None, :]
                    r = fit_bank_18(yc_, y2_, Xmc, Xm2, mode_name, blk2, log_q_madi)
                    # For B2_shared/4block, compare chi2 (or logL); fit_bank_18 returns chi2
                    # Wait: for a_fixed/a_profiled, min chi2 == max logL; for B2, let's track max logL cleanly:
                    if mode_name in ("a_fixed", "a_profiled"):
                        sc = r["chi2"]
                    else:
                        X18m = np.hstack([Xmc, Xm2])
                        b18 = list(CDMD_BLOCK) + [([s + 9 for s in sh], w0) for sh, w0 in blk2]
                        ll18, _, _, _, _ = eval_b2_logL(np.concatenate([yc_, y2_]), X18m[r["idx"]:r["idx"] + 1], b18)
                        sc = -float(ll18[0])
                    if sc < best_score:
                        best_score, best_r, best_f = sc, r, float(f)
                return best_r, best_f

            m2c, f_m2c = _fit_m2_9(yc, X_madi_c, blk_c)
            m22, f_m22 = _fit_m2_9(y2, X_madi_2, blk_2)
            m2j, f_m2j = _fit_m2_18(yc, y2, blk_2)
            raw_m2_c2 = (1.0 - f_m2c) * X_madi_2[m2c["idx"]] + f_m2c * S_STICK
            raw_m2_cm = (1.0 - f_m22) * X_madi_c[m22["idx"]] + f_m22 * S_STICK
            tr_m2_c2 = eval_transfer_metrics(y2, m2c["a"] * raw_m2_c2, m22["chi2"])
            tr_m2_cm = eval_transfer_metrics(yc, m22["a"] * raw_m2_cm, m2c["chi2"])
            tr_m2_c2_r = eval_transfer_refit_amp(y2, raw_m2_c2, m22["chi2"]) if mode_name == "a_profiled" else None
            tr_m2_cm_r = eval_transfer_refit_amp(yc, raw_m2_cm, m2c["chi2"]) if mode_name == "a_profiled" else None
            Vm2_c, Vm2_2 = float(lib_c.V[m2c["idx"]]), float(lib_2.V[m22["idx"]])
            race_rows.append({
                **base_meta, "model": "MADI_plus_stick", "n_params": 4,
                "chi2_sep_CDMD": m2c["chi2"], "chi2_sep_C2": m22["chi2"],
                "chi2_sep_sum": m2c["chi2"] + m22["chi2"],
                "chi2_joint_18": m2j["chi2"], "delta_chi2_joint_minus_sep": m2j["chi2"] - (m2c["chi2"] + m22["chi2"]),
                "V_CDMD": Vm2_c, "V_C2": Vm2_2, "V_ratio": Vm2_2 / Vm2_c,
                "post_V_CDMD": np.nan, "post_V_C2": np.nan, "post_V_ratio": np.nan,
                "a_sep_CDMD": m2c["a"], "a_sep_C2": m22["a"], "a_joint_CDMD": m2j["a_cdmd"], "a_joint_C2": m2j["a_c2"],
                "chi2_tr_CDMDtoC2": tr_m2_c2["chi2"], "excess_tr_CDMDtoC2": tr_m2_c2["excess"],
                "res_short_CDMDtoC2": tr_m2_c2["mean_short"], "res_long_CDMDtoC2": tr_m2_c2["mean_long"],
                "chi2_tr_C2toCDMD": tr_m2_cm["chi2"], "excess_tr_C2toCDMD": tr_m2_cm["excess"],
                "res_short_C2toCDMD": tr_m2_cm["mean_short"], "res_long_C2toCDMD": tr_m2_cm["mean_long"],
                "chi2_tr_CDMDtoC2_amprefit": tr_m2_c2_r["chi2"] if tr_m2_c2_r else np.nan,
                "excess_tr_CDMDtoC2_amprefit": tr_m2_c2_r["excess"] if tr_m2_c2_r else np.nan,
                "chi2_tr_C2toCDMD_amprefit": tr_m2_cm_r["chi2"] if tr_m2_cm_r else np.nan,
                "excess_tr_C2toCDMD_amprefit": tr_m2_cm_r["excess"] if tr_m2_cm_r else np.nan,
                "chi2_tr_PP_CDMDtoC2": np.nan, "excess_tr_PP_CDMDtoC2": np.nan,
                "res_short_PP_CDMDtoC2": np.nan, "res_long_PP_CDMDtoC2": np.nan,
                "chi2_tr_PP_C2toCDMD": np.nan, "excess_tr_PP_C2toCDMD": np.nan,
                "res_short_PP_C2toCDMD": np.nan, "res_long_PP_C2toCDMD": np.nan,
            })

            # ---- 3. SMEX (M3) ----
            sc = fit_smex_9(yc, B_MS, DEL_CDMD, 8.0, mode_name, blk_c)
            s2 = fit_smex_9(y2, B_MS, DEL_C2, 6.0, mode_name, blk_2)
            sj = fit_smex_18(yc, y2, mode_name, blk_2)
            raw_sm_c2 = smex_predict_9(sc["p"], B_MS, DEL_C2, 6.0)
            raw_sm_cm = smex_predict_9(s2["p"], B_MS, DEL_CDMD, 8.0)
            tr_sm_c2 = eval_transfer_metrics(y2, sc["a"] * raw_sm_c2, s2["chi2"])
            tr_sm_cm = eval_transfer_metrics(yc, s2["a"] * raw_sm_cm, sc["chi2"])
            tr_sm_c2_r = eval_transfer_refit_amp(y2, raw_sm_c2, s2["chi2"]) if mode_name == "a_profiled" else None
            tr_sm_cm_r = eval_transfer_refit_amp(yc, raw_sm_cm, sc["chi2"]) if mode_name == "a_profiled" else None
            race_rows.append({
                **base_meta, "model": "SMEX", "n_params": 4,
                "chi2_sep_CDMD": sc["chi2"], "chi2_sep_C2": s2["chi2"],
                "chi2_sep_sum": sc["chi2"] + s2["chi2"],
                "chi2_joint_18": sj["chi2"], "delta_chi2_joint_minus_sep": sj["chi2"] - (sc["chi2"] + s2["chi2"]),
                "V_CDMD": np.nan, "V_C2": np.nan, "V_ratio": np.nan,
                "post_V_CDMD": np.nan, "post_V_C2": np.nan, "post_V_ratio": np.nan,
                "a_sep_CDMD": sc["a"], "a_sep_C2": s2["a"], "a_joint_CDMD": sj["a_cdmd"], "a_joint_C2": sj["a_c2"],
                "chi2_tr_CDMDtoC2": tr_sm_c2["chi2"], "excess_tr_CDMDtoC2": tr_sm_c2["excess"],
                "res_short_CDMDtoC2": tr_sm_c2["mean_short"], "res_long_CDMDtoC2": tr_sm_c2["mean_long"],
                "chi2_tr_C2toCDMD": tr_sm_cm["chi2"], "excess_tr_C2toCDMD": tr_sm_cm["excess"],
                "res_short_C2toCDMD": tr_sm_cm["mean_short"], "res_long_C2toCDMD": tr_sm_cm["mean_long"],
                "chi2_tr_CDMDtoC2_amprefit": tr_sm_c2_r["chi2"] if tr_sm_c2_r else np.nan,
                "excess_tr_CDMDtoC2_amprefit": tr_sm_c2_r["excess"] if tr_sm_c2_r else np.nan,
                "chi2_tr_C2toCDMD_amprefit": tr_sm_cm_r["chi2"] if tr_sm_cm_r else np.nan,
                "excess_tr_C2toCDMD_amprefit": tr_sm_cm_r["excess"] if tr_sm_cm_r else np.nan,
                "chi2_tr_PP_CDMDtoC2": np.nan, "excess_tr_PP_CDMDtoC2": np.nan,
                "res_short_PP_CDMDtoC2": np.nan, "res_long_PP_CDMDtoC2": np.nan,
                "chi2_tr_PP_C2toCDMD": np.nan, "excess_tr_PP_C2toCDMD": np.nan,
                "res_short_PP_C2toCDMD": np.nan, "res_long_PP_C2toCDMD": np.nan,
            })

            # ---- 4. 5D Exchanging-Neuropil (M4) ----
            nc = fit_bank_9(yc, S_neu_c, mode_name, blk_c, None)
            n2 = fit_bank_9(y2, S_neu_2, mode_name, blk_2, None)
            nj = fit_bank_18(yc, y2, S_neu_c, S_neu_2, mode_name, blk_2, None)

            # MAP-plug-in transfer
            tr_n_c2 = eval_transfer_metrics(y2, nc["a"] * S_neu_2[nc["idx"]], n2["chi2"])
            tr_n_cm = eval_transfer_metrics(yc, n2["a"] * S_neu_c[n2["idx"]], nc["chi2"])
            tr_n_c2_r = eval_transfer_refit_amp(y2, S_neu_2[nc["idx"]], n2["chi2"]) if mode_name == "a_profiled" else None
            tr_n_cm_r = eval_transfer_refit_amp(yc, S_neu_c[n2["idx"]], nc["chi2"]) if mode_name == "a_profiled" else None

            # Full posterior-predictive expectation over the 2^19 bank
            pp_c2 = (nc["W"] * nc["a_all"]) @ S_neu_2
            pp_cm = (n2["W"] * n2["a_all"]) @ S_neu_c
            tr_pp_c2 = eval_transfer_metrics(y2, pp_c2, n2["chi2"])
            tr_pp_cm = eval_transfer_metrics(yc, pp_cm, nc["chi2"])

            # Posterior moments for 5D Neuropil
            mu_c = nc["W"] @ Q_neu
            sd_c = np.sqrt(np.maximum((nc["W"] @ (Q_neu ** 2)) - mu_c ** 2, 0.0))
            mu_2 = n2["W"] @ Q_neu
            sd_2 = np.sqrt(np.maximum((n2["W"] @ (Q_neu ** 2)) - mu_2 ** 2, 0.0))
            mu_j = nj["W"] @ Q_neu
            sd_j = np.sqrt(np.maximum((nj["W"] @ (Q_neu ** 2)) - mu_j ** 2, 0.0))
            map_c = Q_neu[nc["idx"]]
            map_2 = Q_neu[n2["idx"]]
            map_j = Q_neu[nj["idx"]]

            race_rows.append({
                **base_meta, "model": "Neuropil_5D", "n_params": 5,
                "chi2_sep_CDMD": nc["chi2"], "chi2_sep_C2": n2["chi2"],
                "chi2_sep_sum": nc["chi2"] + n2["chi2"],
                "chi2_joint_18": nj["chi2"], "delta_chi2_joint_minus_sep": nj["chi2"] - (nc["chi2"] + n2["chi2"]),
                "V_CDMD": float(map_c[5]), "V_C2": float(map_2[5]), "V_ratio": float(map_2[5] / map_c[5]),
                "post_V_CDMD": float(mu_c[5]), "post_V_C2": float(mu_2[5]), "post_V_ratio": float(mu_2[5] / mu_c[5]),
                "a_sep_CDMD": nc["a"], "a_sep_C2": n2["a"], "a_joint_CDMD": nj["a_cdmd"], "a_joint_C2": nj["a_c2"],
                "chi2_tr_CDMDtoC2": tr_n_c2["chi2"], "excess_tr_CDMDtoC2": tr_n_c2["excess"],
                "res_short_CDMDtoC2": tr_n_c2["mean_short"], "res_long_CDMDtoC2": tr_n_c2["mean_long"],
                "chi2_tr_C2toCDMD": tr_n_cm["chi2"], "excess_tr_C2toCDMD": tr_n_cm["excess"],
                "res_short_C2toCDMD": tr_n_cm["mean_short"], "res_long_C2toCDMD": tr_n_cm["mean_long"],
                "chi2_tr_CDMDtoC2_amprefit": tr_n_c2_r["chi2"] if tr_n_c2_r else np.nan,
                "excess_tr_CDMDtoC2_amprefit": tr_n_c2_r["excess"] if tr_n_c2_r else np.nan,
                "chi2_tr_C2toCDMD_amprefit": tr_n_cm_r["chi2"] if tr_n_cm_r else np.nan,
                "excess_tr_C2toCDMD_amprefit": tr_n_cm_r["excess"] if tr_n_cm_r else np.nan,
                "chi2_tr_PP_CDMDtoC2": tr_pp_c2["chi2"], "excess_tr_PP_CDMDtoC2": tr_pp_c2["excess"],
                "res_short_PP_CDMDtoC2": tr_pp_c2["mean_short"], "res_long_PP_CDMDtoC2": tr_pp_c2["mean_long"],
                "chi2_tr_PP_C2toCDMD": tr_pp_cm["chi2"], "excess_tr_PP_C2toCDMD": tr_pp_cm["excess"],
                "res_short_PP_C2toCDMD": tr_pp_cm["mean_short"], "res_long_PP_C2toCDMD": tr_pp_cm["mean_long"],
            })

            pnames = ("v_i", "phi_soma", "R_s", "kappa_m", "D_i", "V_soma_pL")
            drow = {
                **base_meta,
                "chi2_sep_CDMD": nc["chi2"], "chi2_sep_C2": n2["chi2"],
                "chi2_joint_18": nj["chi2"], "delta_chi2_joint_minus_sep": nj["chi2"] - (nc["chi2"] + n2["chi2"]),
                "chi2_tr_MAP_CDMDtoC2": tr_n_c2["chi2"], "excess_tr_MAP_CDMDtoC2": tr_n_c2["excess"],
                "chi2_tr_PP_CDMDtoC2": tr_pp_c2["chi2"], "excess_tr_PP_CDMDtoC2": tr_pp_c2["excess"],
                "chi2_tr_MAP_C2toCDMD": tr_n_cm["chi2"], "excess_tr_MAP_C2toCDMD": tr_n_cm["excess"],
                "chi2_tr_PP_C2toCDMD": tr_pp_cm["chi2"], "excess_tr_PP_C2toCDMD": tr_pp_cm["excess"],
                "a_sep_CDMD": nc["a"], "a_sep_C2": n2["a"], "a_joint_CDMD": nj["a_cdmd"], "a_joint_C2": nj["a_c2"],
            }
            for i, pn in enumerate(pnames):
                drow[f"CDMD_mean_{pn}"] = float(mu_c[i])
                drow[f"CDMD_sd_{pn}"] = float(sd_c[i])
                drow[f"CDMD_map_{pn}"] = float(map_c[i])
                drow[f"C2_mean_{pn}"] = float(mu_2[i])
                drow[f"C2_sd_{pn}"] = float(sd_2[i])
                drow[f"C2_map_{pn}"] = float(map_2[i])
                drow[f"joint18_mean_{pn}"] = float(mu_j[i])
                drow[f"joint18_sd_{pn}"] = float(sd_j[i])
                drow[f"joint18_map_{pn}"] = float(map_j[i])
            neu_detail_rows.append(drow)

        print(f"  mode {mode_name} done in {time.time() - tm:.1f}s", flush=True)

    race_df = pd.DataFrame(race_rows)
    neu_df = pd.DataFrame(neu_detail_rows)

    # Bit-exact self-check of Voronoi_MADI against human_b2_comparison.csv
    ref_b2 = pd.read_csv(HUMAN_B2_CSV)
    madi_h = race_df[(race_df["model"] == "Voronoi_MADI") & (race_df["group"] == "Human_7_comparators")]
    max_diff = 0.0
    for _, rref in ref_b2.iterrows():
        sub = madi_h[
            (madi_h["mode"] == rref["mode"])
            & (madi_h["cdmd_label"] == rref["cdmd_signal"])
            & (madi_h["c2_label"] == rref["c2_subject"])
        ]
        assert len(sub) == 1, f"Missing match for {rref['mode']} / {rref['cdmd_signal']} / {rref['c2_subject']}"
        rnew = sub.iloc[0]
        for col_new, col_ref in [
            ("V_CDMD", "V_CDMD"), ("V_C2", "V_C2"), ("V_ratio", "V_ratio"),
            ("chi2_sep_CDMD", "chi2_sep_CDMD"), ("chi2_sep_C2", "chi2_sep_C2"),
            ("chi2_tr_CDMDtoC2", "chi2_tr_CDMDtoC2"), ("excess_tr_CDMDtoC2", "excess_tr_CDMDtoC2"),
            ("chi2_tr_C2toCDMD", "chi2_tr_C2toCDMD"), ("excess_tr_C2toCDMD", "excess_tr_C2toCDMD"),
        ]:
            d = abs(float(rnew[col_new]) - float(rref[col_ref]))
            max_diff = max(max_diff, d)
            assert d < 1e-10, f"Mismatch vs human_b2_comparison.csv in {rref['mode']} {rref['c2_subject']} {col_new}: {rnew[col_new]} vs {rref[col_ref]}"
    print(f"\n[verify] Voronoi_MADI bit-exact check vs human_b2_comparison.csv PASS (28 rows x 9 cols, max |diff|={max_diff:.3e})", flush=True)

    # Verify 0 NaNs in core columns
    core_cols = ["chi2_sep_CDMD", "chi2_sep_C2", "chi2_joint_18", "delta_chi2_joint_minus_sep",
                 "chi2_tr_CDMDtoC2", "excess_tr_CDMDtoC2", "chi2_tr_C2toCDMD", "excess_tr_C2toCDMD"]
    assert int(race_df[core_cols].isna().sum().sum()) == 0, "NaNs found in core columns!"
    assert int(neu_df.isna().sum().sum()) == 0, "NaNs found in neu_df!"

    race_df.to_csv(OUT / "joint18_transfer_4way_race.csv", index=False)
    neu_df.to_csv(OUT / "neuropil5d_joint18_params.csv", index=False)
    print(f"[Task 3] saved CSVs in {time.time() - t0:.1f}s\n", flush=True)

    # Quick console summary for a_fixed and a_profiled
    for mode_name in ("a_fixed", "B2_shared", "B2_4block", "a_profiled"):
        print(f"=== {mode_name} (Human 7 cortical pairs median | P1.1 cortical_GM) ===")
        for mod in ("Voronoi_MADI", "MADI_plus_stick", "SMEX", "Neuropil_5D"):
            s_h = race_df[(race_df["mode"] == mode_name) & (race_df["model"] == mod) & (race_df["group"] == "Human_7_comparators")]
            s_p = race_df[(race_df["mode"] == mode_name) & (race_df["model"] == mod) & (race_df["pair_id"] == "P1.1_cortical_GM")].iloc[0]
            pp_str = ""
            if mod == "Neuropil_5D":
                pp_str = f" | PP exc C->2={s_h['excess_tr_PP_CDMDtoC2'].median():.2f} (P1.1={s_p['excess_tr_PP_CDMDtoC2']:.2f})"
            print(
                f"  {mod:15s} | H7 med: joint18={s_h['chi2_joint_18'].median():5.2f}, "
                f"exc C->2={s_h['excess_tr_CDMDtoC2'].median():5.2f}, exc 2->C={s_h['excess_tr_C2toCDMD'].median():5.2f}, "
                f"res_sh={s_h['res_short_CDMDtoC2'].median():+.2f}s, res_lg={s_h['res_long_CDMDtoC2'].median():+.2f}s"
                f" | P1.1 GM: joint18={s_p['chi2_joint_18']:5.2f}, exc C->2={s_p['excess_tr_CDMDtoC2']:5.2f}{pp_str}"
            )


if __name__ == "__main__":
    main()
