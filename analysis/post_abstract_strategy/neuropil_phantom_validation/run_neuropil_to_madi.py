"""Direction A Mechanistic Cross-Validation Experiment:
3D Monte Carlo Neuropil Digital Phantom -> Springer Voronoi MADI Library.

Evaluates 1,120 paired 3D MC neuropil substrates (1,024 Sobol + 64 benchmarks +
16 explicit-3D packed x3d + 16 boundary-hit twins) plus 64 MC replicates and
human cortical comparators (CDMD sub-002 real/mag, C2 sub-01pre, sub-02, sub-03)
across CDMD (delta=8 ms, Delta=19/49 ms) and Connectome 2.0 (delta=6 ms, Delta=13/30 ms).

Three amplitude/likelihood modes:
  1. a_fixed        : a = 1.0, sigma_m = 0.010934 (MAP min-chi2 + quadrature Bayes)
  2. B2_b0_anchored : Bretthorst b0-anchored analytical (S0, sigma) marginalization
                      (shared b0 for CDMD [omega0=50] & C2 [omega0=86], plus C2
                      4-AP-block per-run b0 structure [m=4, omega0=[22,20,19,25]])
  3. a_profiled     : a in [0.80, 1.25], sigma_m = 0.010934 (clipped LS / flat prior)

Non-destructive: reads existing archives and libraries only; writes exclusively to
analysis/post_abstract_strategy/neuropil_phantom_validation/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TABLES = HERE / "tables"
FIGS = HERE / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "analysis/post_abstract_strategy/probes"))
import pas  # noqa: E402

# --------------------------------------------------------------------------- Constants
SIGMA_M = 0.010934
AMP_BOUNDS = (0.8, 1.25)
VI_MIN = 0.40
VI_MAX = 0.99

B_SHORT = [1500.0, 2400.0, 3450.0, 4750.0, 6000.0]
B_LONG = [2300.0, 4250.0, 6750.0, 9850.0]
B_ALL = np.array(B_SHORT + B_LONG, dtype=np.float64)
SHELL_LABELS = [f"short b{int(b)}" for b in B_SHORT] + [f"long b{int(b)}" for b in B_LONG]

SHELLS = {
    "CDMD": [(19.0, b) for b in B_SHORT] + [(49.0, b) for b in B_LONG],
    "C2": [(13.0, b) for b in B_SHORT] + [(30.0, b) for b in B_LONG],
}

CDMD_COLS = [3, 4, 5, 6, 7, 11, 14, 17, 18]
C2_COLS = [1, 2, 3, 4, 5, 6, 7, 8, 9]

# Volume/direction counts for the 9 b>0 shells
N_DIR_9 = np.array([32, 64, 64, 64, 64, 32, 64, 64, 64], dtype=np.float64)

# Bretthorst B2 weighting configurations:
# - CDMD shared b0: 9 b>0 shells + 1 shared b0 (omega0 = 50), m = 1, N = 10, N-m = 9
# - C2 shared b0  : 9 b>0 shells + 1 shared b0 (omega0 = 86 = 22+20+19+25), m = 1, N = 10, N-m = 9
# - C2 4-AP-block : 4 separate AP runs, each with its own b0 anchor and amplitude:
#     Block 0 (D13 lowb32)  : shell [0]       + b0 (omega0 = 22)
#     Block 1 (D13 highb64) : shells [1,2,3,4]+ b0 (omega0 = 20)
#     Block 2 (D30 lowb32)  : shell [5]       + b0 (omega0 = 19)
#     Block 3 (D30 highb64) : shells [6,7,8]  + b0 (omega0 = 25)
#   Total N = 13, m = 4, N - m = 9.
C2_4BLOCKS = [
    ([0], 22.0),
    ([1, 2, 3, 4], 20.0),
    ([5], 19.0),
    ([6, 7, 8], 25.0),
]

LIB_PATHS = {
    "CDMD": REPO / "analysis/post_abstract_strategy/work/lib_d8_D19-49_allb_rhoV2x.npz",
    "C2": REPO / "analysis/post_abstract_strategy/work/lib_d6_D13-30_allb_rhoV2x.npz",
}
CDMD_NPZ = REPO / "analysis/neuropil_waveform_pilot/data/neuropil_pilot_merged.npz"
C2_NPZ = REPO / "analysis/neuropil_waveform_pilot/data/c2real/neuropil_pilot_merged.npz"
MANIFEST_CSV = REPO / "analysis/neuropil_waveform_pilot/sim/manifest/manifest.csv"
MANIFEST_JSON = REPO / "analysis/neuropil_waveform_pilot/sim/manifest/manifest.json"
WIN_CSV = REPO / "analysis/post_abstract_strategy/work/window_test_signals.csv"
PRE_CSV = REPO / "analysis/post_abstract_strategy/work/preproc_test_signals.csv"
HUMAN_REF_CSV = REPO / "analysis/post_abstract_strategy/alternative_substrate_comparison/tables/human_reference.csv"


# --------------------------------------------------------------------------- Helpers
def load_libraries():
    libs = {}
    sigs = {}
    for p, path in LIB_PATHS.items():
        L = pas.Lib(path, vi_min=VI_MIN, vi_max=VI_MAX)
        libs[p] = L
        sigs[p] = L.signals(SHELLS[p])
        assert np.isfinite(sigs[p]).all(), f"Non-finite library signals for {p}"
    assert libs["CDMD"].N == libs["C2"].N == 74613
    for attr in ("kio", "rho", "V", "vi", "q"):
        assert np.array_equal(getattr(libs["CDMD"], attr), getattr(libs["C2"], attr)), attr
    return libs, sigs


def boundary_flags(lib: pas.Lib, e: int, a: float, amp_bounds) -> str:
    fl = []
    if lib.kio[e] <= lib.kio.min():
        fl.append("kio@lo")
    if lib.kio[e] >= lib.kio.max():
        fl.append("kio@hi")
    if lib.vi[e] <= VI_MIN + 0.01:
        fl.append("vi@lo")
    if lib.vi[e] >= VI_MAX - 0.01:
        fl.append("vi@hi")
    if lib.V[e] <= lib.V.min() * 1.0001:
        fl.append("V@lo")
    if lib.V[e] >= lib.V.max() * 0.9999:
        fl.append("V@hi")
    if amp_bounds is not None and (abs(a - amp_bounds[0]) < 1e-9 or abs(a - amp_bounds[1]) < 1e-9):
        fl.append("a@lo" if abs(a - amp_bounds[0]) < 1e-9 else "a@hi")
    return ";".join(fl) if fl else "-"


def fit_gaussian_mode(Y: np.ndarray, lib: pas.Lib, X: np.ndarray, shells, amp_bounds=None, chunk: int = 50):
    """Exact match to asc.py::fit_min_error + asc.py::bayes."""
    Y = np.atleast_2d(np.asarray(Y, dtype=np.float64))
    n = len(Y)
    Ys = X / SIGMA_M
    YY = (Ys ** 2).sum(1)[None, :]

    entry = np.empty(n, dtype=np.int64)
    chi2 = np.empty(n, dtype=np.float64)
    amp_hat = np.empty(n, dtype=np.float64)
    resid = np.empty((n, 9), dtype=np.float64)
    flags = []

    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        Xs = Y[c0:c1] / SIGMA_M
        XX = (Xs ** 2).sum(1)[:, None]
        XY = Xs @ Ys.T
        if amp_bounds is None:
            a = np.ones_like(XY)
        else:
            a = np.clip(XY / YY, amp_bounds[0], amp_bounds[1])
        chi = np.clip(XX - 2.0 * a * XY + a * a * YY, 0.0, None)
        idx = chi.argmin(1)
        rr = np.arange(c1 - c0)
        entry[c0:c1] = idx
        chi2[c0:c1] = chi[rr, idx]
        amp_hat[c0:c1] = a[rr, idx]
        for k in range(c1 - c0):
            e = int(idx[k])
            ak = float(a[k, e])
            resid[c0 + k] = (Y[c0 + k] - ak * X[e]) / SIGMA_M
            flags.append(boundary_flags(lib, e, ak, amp_bounds))

    # Quadrature-weighted Bayes posterior moments
    mom = pas.posterior_moments(Y, lib, shells, SIGMA_M, alphas=(1.0,), amp=amp_bounds)

    return dict(
        entry=entry,
        chi2=chi2,
        a=amp_hat,
        sigma_hat_dir=np.full(n, np.nan, dtype=np.float64),
        V=lib.V[entry],
        rho=lib.rho[entry],
        vi=lib.vi[entry],
        kio=lib.kio[entry],
        post_V_mean=mom["V_mean"],
        post_V_sd=mom["V_sd"],
        post_rho_mean=mom["rho_mean"],
        post_kio_mean=mom["kio_mean"],
        post_kio_sd=mom["kio_sd"],
        post_vi_geomean=np.exp(mom["lnvi_mean"]),
        resid=resid,
        flags=flags,
    )


def fit_b2_mode(
    Y: np.ndarray,
    lib: pas.Lib,
    X: np.ndarray,
    blocks: list[tuple[list[int], float]],
    chunk: int = 50,
):
    """Calibrated Bretthorst B2_b0_anchored analytical (S0, sigma) marginalization.

    Parameters
    ----------
    Y : (n_samples, 9) normalized b>0 signals (b0 = 1.0).
    lib : pas.Lib (admissible 74,613 entries).
    X : (74613, 9) library signals at the 9 b>0 shells (L(b0) = 1.0).
    blocks : list of (shell_indices, omega_b0).
      - Shared b0: [([0..8], 50.0)] for CDMD or [([0..8], 86.0)] for C2.
      - C2 4-block: C2_4BLOCKS.

    Likelihood (uniform S0 > 0, Jeffreys sigma):
      log L_i = -0.5 * sum_b log(s~_{i,b} . s~_{i,b}) - 0.5 * (N - m) * log(Q~_i)
    """
    Y = np.atleast_2d(np.asarray(Y, dtype=np.float64))
    n = len(Y)
    m = len(blocks)
    N_obs = sum(len(sh) + 1 for sh, _ in blocks)
    dof = N_obs - m  # 9 for both shared (10-1) and 4-block (13-4)

    # Precompute weighted library blocks and their norms
    s_blocks = []
    ss_blocks = []
    w_blocks = []
    slr = np.zeros(lib.N, dtype=np.float64)
    for sh, w0 in blocks:
        w = np.concatenate([N_DIR_9[sh], [w0]])
        sqw = np.sqrt(w)
        # Library block: (N_lib, len(sh)+1), last col is b0 = 1.0
        Sb = np.concatenate([X[:, sh], np.ones((lib.N, 1), dtype=np.float64)], axis=1) * sqw[None, :]
        ss = (Sb ** 2).sum(1)  # (N_lib,)
        s_blocks.append(Sb)
        ss_blocks.append(ss)
        w_blocks.append((sh, w, sqw))
        slr += np.log(ss)

    log_q = np.log(lib.q)
    # Functionals for posterior moments
    F = np.stack([lib.rho, lib.V, lib.kio, np.log(lib.vi)], axis=0)  # (4, N_lib)
    F2 = F * F

    entry = np.empty(n, dtype=np.int64)
    chi2_sigm = np.empty(n, dtype=np.float64)
    S0_hat = np.empty(n, dtype=np.float64)
    S0_block_spread = np.empty(n, dtype=np.float64)
    sigma_hat_dir = np.empty(n, dtype=np.float64)
    Q_min_arr = np.empty(n, dtype=np.float64)
    resid = np.empty((n, 9), dtype=np.float64)
    post_mean = np.empty((n, 4), dtype=np.float64)
    post_sd = np.empty((n, 4), dtype=np.float64)
    flags = []

    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        nc = c1 - c0
        mm_total = np.zeros(nc, dtype=np.float64)
        proj_total = np.zeros((nc, lib.N), dtype=np.float64)
        ok_all = np.ones((nc, lib.N), dtype=bool)
        S0_per_block = []

        for (sh, w, sqw), Sb, ss in zip(w_blocks, s_blocks, ss_blocks):
            Mb = np.concatenate([Y[c0:c1, sh], np.ones((nc, 1), dtype=np.float64)], axis=1) * sqw[None, :]
            mm_total += (Mb ** 2).sum(1)
            ms = Mb @ Sb.T  # (nc, N_lib)
            ok_all &= (ms > 0.0)
            proj_total += (ms * ms) / ss[None, :]
            S0_per_block.append(ms / ss[None, :])

        Q = np.maximum(mm_total[:, None] - proj_total, 1e-12 * mm_total[:, None])
        logL = np.where(ok_all, -0.5 * slr[None, :] - 0.5 * dof * np.log(Q), -np.inf)

        # MAP under B2 (maximum of logL, i.e., ML; also track Bayes posterior with prior q)
        idx = logL.argmax(1)
        rr = np.arange(nc)
        entry[c0:c1] = idx
        Q_best = Q[rr, idx]
        Q_min_arr[c0:c1] = Q_best

        # Implied S0_hat (weighted mean across blocks if m > 1) and per-direction sigma_hat
        block_weights = np.array([w.sum() for _, w, _ in w_blocks], dtype=np.float64)
        block_weights /= block_weights.sum()
        s0_mat = np.stack([sb[rr, idx] for sb in S0_per_block], axis=1)  # (nc, m)
        s0_mean = (s0_mat * block_weights[None, :]).sum(1)
        S0_hat[c0:c1] = s0_mean
        S0_block_spread[c0:c1] = s0_mat.max(1) - s0_mat.min(1)
        sigma_hat_dir[c0:c1] = np.sqrt(Q_best / dof) / np.maximum(s0_mean, 1e-12)

        # Compute 9-shell residuals (in sigma_m units, using block-specific S0_hat)
        for k in range(nc):
            e = int(idx[k])
            pred9 = np.empty(9, dtype=np.float64)
            for b_idx, (sh, _, _) in enumerate(w_blocks):
                pred9[sh] = s0_mat[k, b_idx] * X[e, sh]
            res_k = (Y[c0 + k] - pred9) / SIGMA_M
            resid[c0 + k] = res_k
            chi2_sigm[c0 + k] = float(res_k @ res_k)
            flags.append(boundary_flags(lib, e, float(s0_mean[k]), None))

        # Quadrature-weighted Bayes posterior moments under B2
        lw = logL + log_q[None, :]
        lZ = logsumexp(lw, axis=1, keepdims=True)
        W = np.exp(lw - lZ)  # (nc, N_lib)
        m1 = W @ F.T   # (nc, 4)
        m2 = W @ F2.T  # (nc, 4)
        post_mean[c0:c1] = m1
        post_sd[c0:c1] = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))

    return dict(
        entry=entry,
        chi2=chi2_sigm,
        Q_min=Q_min_arr,
        a=S0_hat,
        S0_block_spread=S0_block_spread,
        sigma_hat_dir=sigma_hat_dir,
        V=lib.V[entry],
        rho=lib.rho[entry],
        vi=lib.vi[entry],
        kio=lib.kio[entry],
        post_V_mean=post_mean[:, 1],
        post_V_sd=post_sd[:, 1],
        post_rho_mean=post_mean[:, 0],
        post_kio_mean=post_mean[:, 2],
        post_kio_sd=post_sd[:, 2],
        post_vi_geomean=np.exp(post_mean[:, 3]),
        resid=resid,
        flags=flags,
    )


def eval_transfer(entry_src: np.ndarray, a_src: np.ndarray, Y_tgt: np.ndarray, X_tgt: np.ndarray):
    """Frozen-entry prediction of target protocol (source entry & source amplitude, no refit)."""
    pred = a_src[:, None] * X_tgt[entry_src]
    res = (Y_tgt - pred) / SIGMA_M
    chi2 = (res ** 2).sum(1)
    mean_short = res[:, :5].mean(1)
    mean_long = res[:, 5:].mean(1)
    return dict(chi2=chi2, mean_short=mean_short, mean_long=mean_long, resid=res, pred=pred)


def safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full_like(num, np.nan, dtype=np.float64)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


# --------------------------------------------------------------------------- Main
def main():
    t0 = time.time()
    print("Loading Voronoi MADI libraries...")
    libs, lib_sigs = load_libraries()

    print("Loading paired 3D MC neuropil archives & manifest...")
    cdmd_npz = np.load(CDMD_NPZ, allow_pickle=True)
    c2_npz = np.load(C2_NPZ, allow_pickle=True)
    manifest_df = pd.read_csv(MANIFEST_CSV)
    manifest_js = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))

    # Verify exact alignment
    assert np.array_equal(cdmd_npz["point_id"], c2_npz["point_id"])
    assert np.array_equal(cdmd_npz["theta"], c2_npz["theta"])
    assert np.array_equal(cdmd_npz["x3d_theta_realised"], c2_npz["x3d_theta_realised"])
    assert np.array_equal(cdmd_npz["twin_theta"], c2_npz["twin_theta"])
    assert np.array_equal(cdmd_npz["rep_point_id"], c2_npz["rep_point_id"])
    assert np.allclose(cdmd_npz["S_mean"][:, 0], 1.0) and np.allclose(c2_npz["S_mean"][:, 0], 1.0)

    Y_cdmd_main = cdmd_npz["S_mean"][:, CDMD_COLS].astype(np.float64)  # (1088, 9)
    Y_c2_main = c2_npz["S_mean"][:, C2_COLS].astype(np.float64)        # (1088, 9)
    SE_cdmd_main = cdmd_npz["S_se"][:, CDMD_COLS].astype(np.float64)
    SE_c2_main = c2_npz["S_se"][:, C2_COLS].astype(np.float64)
    theta_main = cdmd_npz["theta"].astype(np.float64)                   # (1088, 5)

    Y_cdmd_x3d = cdmd_npz["x3d_S_mean"][:, CDMD_COLS].astype(np.float64)   # (16, 9)
    Y_c2_x3d = c2_npz["x3d_S_mean"][:, C2_COLS].astype(np.float64)         # (16, 9)
    Y_cdmd_twin = cdmd_npz["twin_S_mean"][:, CDMD_COLS].astype(np.float64) # (16, 9)
    Y_c2_twin = c2_npz["twin_S_mean"][:, C2_COLS].astype(np.float64)       # (16, 9)
    theta_x3d = cdmd_npz["x3d_theta_realised"].astype(np.float64)          # (16, 5)

    Y_cdmd_rep = cdmd_npz["rep_S_mean"][:, CDMD_COLS].astype(np.float64)   # (64, 9)
    Y_c2_rep = c2_npz["rep_S_mean"][:, C2_COLS].astype(np.float64)         # (64, 9)
    rep_pids = cdmd_npz["rep_point_id"].astype(np.int64)

    # Stack all 1,120 primary substrates: [0..1087 main, 1088..1103 x3d, 1104..1119 twin]
    Y_cdmd_all = np.vstack([Y_cdmd_main, Y_cdmd_x3d, Y_cdmd_twin])
    Y_c2_all = np.vstack([Y_c2_main, Y_c2_x3d, Y_c2_twin])
    theta_all = np.vstack([theta_main, theta_x3d, theta_x3d])
    n_all = len(Y_cdmd_all)
    assert n_all == 1120

    # Metadata for each of the 1,120 rows
    # manifest_df has columns: point_id, kind, benchmark, ...
    kind_col = manifest_df["kind"].tolist() if "kind" in manifest_df.columns else ["sobol"] * 1024 + ["benchmark"] * 64
    label_col = []
    for i in range(1088):
        if i < 1024:
            label_col.append(f"sobol_{i:04d}")
        else:
            row = manifest_df.iloc[i]
            bname = str(row["label"]) if "label" in manifest_df.columns else (
                str(row["benchmark"]) if "benchmark" in manifest_df.columns else f"bench_{i}"
            )
            label_col.append(bname)
    x3d_src_pids = [int(x["source_point_id"]) for x in manifest_js["x3d"]]
    for k in range(16):
        kind_col.append("x3d")
        label_col.append(f"x3d_{k:02d}_src{x3d_src_pids[k]}")
    for k in range(16):
        kind_col.append("twin")
        label_col.append(f"twin_{k:02d}_src{x3d_src_pids[k]}")

    V_sphere_true = (4.0 / 3.0) * np.pi * (theta_all[:, 2] ** 3) / 1000.0  # pL

    # ----------------------------------------------------------------------- Fit 1,120 substrates across modes
    modes_cfg = [
        ("a_fixed", "gauss", None, None),
        ("B2_shared", "b2", [([0, 1, 2, 3, 4, 5, 6, 7, 8], 50.0)], [([0, 1, 2, 3, 4, 5, 6, 7, 8], 86.0)]),
        ("B2_4block", "b2", [([0, 1, 2, 3, 4, 5, 6, 7, 8], 50.0)], C2_4BLOCKS),
        ("a_profiled", "gauss", AMP_BOUNDS, AMP_BOUNDS),
    ]

    results = {}
    for mode_name, mtype, cfg_cdmd, cfg_c2 in modes_cfg:
        tm = time.time()
        print(f"Fitting 1,120 substrates in mode '{mode_name}'...")
        if mtype == "gauss":
            f_cdmd = fit_gaussian_mode(Y_cdmd_all, libs["CDMD"], lib_sigs["CDMD"], SHELLS["CDMD"], amp_bounds=cfg_cdmd)
            f_c2 = fit_gaussian_mode(Y_c2_all, libs["C2"], lib_sigs["C2"], SHELLS["C2"], amp_bounds=cfg_c2)
        else:
            f_cdmd = fit_b2_mode(Y_cdmd_all, libs["CDMD"], lib_sigs["CDMD"], cfg_cdmd)
            f_c2 = fit_b2_mode(Y_c2_all, libs["C2"], lib_sigs["C2"], cfg_c2)

        tr_c2 = eval_transfer(f_cdmd["entry"], f_cdmd["a"], Y_c2_all, lib_sigs["C2"])
        tr_cdmd = eval_transfer(f_c2["entry"], f_c2["a"], Y_cdmd_all, lib_sigs["CDMD"])
        results[mode_name] = dict(cdmd=f_cdmd, c2=f_c2, tr_c2=tr_c2, tr_cdmd=tr_cdmd)
        print(f"  done in {time.time() - tm:.2f}s")

    # ----------------------------------------------------------------------- Build full DataFrame
    all_rows = []
    for mode_name, res in results.items():
        fc, f2, tc2, tcm = res["cdmd"], res["c2"], res["tr_c2"], res["tr_cdmd"]
        v_ratio = fc["V"] * 0.0 + f2["V"] / fc["V"]
        post_v_ratio = f2["post_V_mean"] / fc["post_V_mean"]
        kio_ratio = safe_ratio(f2["kio"], fc["kio"])
        post_kio_ratio = safe_ratio(f2["post_kio_mean"], fc["post_kio_mean"])
        excess_c2 = tc2["chi2"] - f2["chi2"]
        excess_cm = tcm["chi2"] - fc["chi2"]

        df_m = pd.DataFrame({
            "mode": mode_name,
            "row_idx": np.arange(n_all),
            "point_id": np.concatenate([np.arange(1088), np.array(x3d_src_pids), np.array(x3d_src_pids)]),
            "kind": kind_col,
            "label": label_col,
            "v_i": theta_all[:, 0],
            "phi_soma": theta_all[:, 1],
            "R_s_um": theta_all[:, 2],
            "kappa_m_um_ms": theta_all[:, 3],
            "D_i_um2_ms": theta_all[:, 4],
            "V_sphere_true_pL": V_sphere_true,
            "V_CDMD": fc["V"],
            "V_C2": f2["V"],
            "V_ratio": v_ratio,
            "V_CDMD_over_Vsphere": fc["V"] / V_sphere_true,
            "V_C2_over_Vsphere": f2["V"] / V_sphere_true,
            "post_V_CDMD": fc["post_V_mean"],
            "post_V_CDMD_sd": fc["post_V_sd"],
            "post_V_C2": f2["post_V_mean"],
            "post_V_C2_sd": f2["post_V_sd"],
            "post_V_ratio": post_v_ratio,
            "kio_CDMD": fc["kio"],
            "kio_C2": f2["kio"],
            "kio_ratio": kio_ratio,
            "post_kio_CDMD": fc["post_kio_mean"],
            "post_kio_CDMD_sd": fc["post_kio_sd"],
            "post_kio_C2": f2["post_kio_mean"],
            "post_kio_C2_sd": f2["post_kio_sd"],
            "post_kio_ratio": post_kio_ratio,
            "vi_CDMD": fc["vi"],
            "vi_C2": f2["vi"],
            "post_vi_CDMD": fc["post_vi_geomean"],
            "post_vi_C2": f2["post_vi_geomean"],
            "a_CDMD": fc["a"],
            "a_C2": f2["a"],
            "a_diff_C2_minus_CDMD": f2["a"] - fc["a"],
            "sigma_hat_dir_CDMD": fc["sigma_hat_dir"],
            "sigma_hat_dir_C2": f2["sigma_hat_dir"],
            "chi2_sep_CDMD": fc["chi2"],
            "chi2_sep_C2": f2["chi2"],
            "chi2_tr_CDMDtoC2": tc2["chi2"],
            "excess_tr_CDMDtoC2": excess_c2,
            "mean_res_short_CDMDtoC2": tc2["mean_short"],
            "mean_res_long_CDMDtoC2": tc2["mean_long"],
            "chi2_tr_C2toCDMD": tcm["chi2"],
            "excess_tr_C2toCDMD": excess_cm,
            "mean_res_short_C2toCDMD": tcm["mean_short"],
            "mean_res_long_C2toCDMD": tcm["mean_long"],
            "flags_CDMD": fc["flags"],
            "flags_C2": f2["flags"],
        })
        all_rows.append(df_m)

    full_df = pd.concat(all_rows, ignore_index=True)

    # Self-check: 0 NaNs in core fitted columns
    core_cols = [
        "V_CDMD", "V_C2", "V_ratio", "post_V_CDMD", "post_V_C2", "post_V_ratio",
        "kio_CDMD", "kio_C2", "post_kio_CDMD", "post_kio_C2", "vi_CDMD", "vi_C2",
        "a_CDMD", "a_C2", "chi2_sep_CDMD", "chi2_sep_C2",
        "chi2_tr_CDMDtoC2", "excess_tr_CDMDtoC2", "chi2_tr_C2toCDMD", "excess_tr_C2toCDMD",
    ]
    n_nans = int(full_df[core_cols].isna().sum().sum())
    assert n_nans == 0, f"Found {n_nans} NaNs in core fitted columns!"
    print(f"Self-check PASS: 0 NaNs across {len(full_df)} rows x {len(core_cols)} core fitted columns.")

    # Save Sobol table (0..1023)
    sobol_df = full_df[full_df["kind"] == "sobol"].copy()
    sobol_df.to_csv(TABLES / "sobol_phase_diagram.csv", index=False)

    # Save benchmarks / archetypes table (1024..1087)
    bench_df = full_df[full_df["kind"] != "sobol"]
    arch_df = bench_df[~bench_df["kind"].isin(["x3d", "twin"])].copy()
    arch_df.to_csv(TABLES / "archetypes_summary.csv", index=False)

    # Save paired x3d vs twin table (16 pairs x 4 modes)
    x3d_df = full_df[full_df["kind"] == "x3d"].reset_index(drop=True)
    twin_df = full_df[full_df["kind"] == "twin"].reset_index(drop=True)
    pair_rows = []
    for i in range(len(x3d_df)):
        rx = x3d_df.iloc[i]
        rt = twin_df.iloc[i]
        assert rx["mode"] == rt["mode"] and rx["point_id"] == rt["point_id"]
        x3d_idx = int(rx["row_idx"]) - 1088
        src_pid = int(rx["point_id"])
        src_lbl = label_col[src_pid]
        # RMS signal difference between x3d and twin
        d_cdmd_rms = float(np.sqrt(np.mean((Y_cdmd_x3d[x3d_idx] - Y_cdmd_twin[x3d_idx]) ** 2)))
        d_c2_rms = float(np.sqrt(np.mean((Y_c2_x3d[x3d_idx] - Y_c2_twin[x3d_idx]) ** 2)))
        pair_rows.append({
            "mode": rx["mode"],
            "x3d_id": x3d_idx,
            "source_point_id": src_pid,
            "source_label": src_lbl,
            "v_i": rx["v_i"],
            "phi_soma": rx["phi_soma"],
            "R_s_um": rx["R_s_um"],
            "kappa_m_um_ms": rx["kappa_m_um_ms"],
            "D_i_um2_ms": rx["D_i_um2_ms"],
            "sig_rms_diff_CDMD": d_cdmd_rms,
            "sig_rms_diff_C2": d_c2_rms,
            "V_CDMD_x3d": rx["V_CDMD"],
            "V_CDMD_twin": rt["V_CDMD"],
            "V_C2_x3d": rx["V_C2"],
            "V_C2_twin": rt["V_C2"],
            "V_ratio_x3d": rx["V_ratio"],
            "V_ratio_twin": rt["V_ratio"],
            "delta_V_ratio_x3d_minus_twin": rx["V_ratio"] - rt["V_ratio"],
            "post_V_ratio_x3d": rx["post_V_ratio"],
            "post_V_ratio_twin": rt["post_V_ratio"],
            "delta_post_V_ratio": rx["post_V_ratio"] - rt["post_V_ratio"],
            "kio_CDMD_x3d": rx["kio_CDMD"],
            "kio_CDMD_twin": rt["kio_CDMD"],
            "delta_kio_CDMD": rx["kio_CDMD"] - rt["kio_CDMD"],
            "post_kio_CDMD_x3d": rx["post_kio_CDMD"],
            "post_kio_CDMD_twin": rt["post_kio_CDMD"],
            "delta_post_kio_CDMD": rx["post_kio_CDMD"] - rt["post_kio_CDMD"],
            "kio_C2_x3d": rx["kio_C2"],
            "kio_C2_twin": rt["kio_C2"],
            "delta_kio_C2": rx["kio_C2"] - rt["kio_C2"],
            "a_CDMD_x3d": rx["a_CDMD"],
            "a_CDMD_twin": rt["a_CDMD"],
            "delta_a_CDMD": rx["a_CDMD"] - rt["a_CDMD"],
            "a_C2_x3d": rx["a_C2"],
            "a_C2_twin": rt["a_C2"],
            "delta_a_C2": rx["a_C2"] - rt["a_C2"],
            "excess_tr_CDMDtoC2_x3d": rx["excess_tr_CDMDtoC2"],
            "excess_tr_CDMDtoC2_twin": rt["excess_tr_CDMDtoC2"],
            "delta_excess_tr": rx["excess_tr_CDMDtoC2"] - rt["excess_tr_CDMDtoC2"],
        })
    x3d_pairs_df = pd.DataFrame(pair_rows)
    x3d_pairs_df.to_csv(TABLES / "x3d_vs_twin_pairs.csv", index=False)

    # ----------------------------------------------------------------------- Human Comparators + Bit-Exact Self-Check
    print("Evaluating human cortical comparators across all modes...")
    win_df = pd.read_csv(WIN_CSV, index_col=0)
    pre_df = pd.read_csv(PRE_CSV, index_col=0)

    human_pairs = [
        ("CDMD mag 2nd-moment", win_df["CDMD mag 2nd-moment"].values, "C2 sub-02", win_df["C2 sub-02 mag 2nd-moment"].values),
        ("CDMD mag 2nd-moment", win_df["CDMD mag 2nd-moment"].values, "C2 sub-03", win_df["C2 sub-03 mag 2nd-moment"].values),
        ("CDMD mag 2nd-moment", win_df["CDMD mag 2nd-moment"].values, "C2 sub-01pre (2nd-mom)", pre_df["C2 sub-01pre mag 2nd-moment"].values),
        ("CDMD mag 2nd-moment", win_df["CDMD mag 2nd-moment"].values, "C2 sub-01pre (rice-mean)", pre_df["C2 sub-01pre mag rice-mean"].values),
        ("CDMD real", win_df["CDMD real"].values, "C2 sub-02", win_df["C2 sub-02 mag 2nd-moment"].values),
        ("CDMD real", win_df["CDMD real"].values, "C2 sub-03", win_df["C2 sub-03 mag 2nd-moment"].values),
        ("CDMD real", win_df["CDMD real"].values, "C2 sub-01pre (2nd-mom)", pre_df["C2 sub-01pre mag 2nd-moment"].values),
    ]

    Y_h_cdmd = np.vstack([hp[1] for hp in human_pairs]).astype(np.float64)
    Y_h_c2 = np.vstack([hp[3] for hp in human_pairs]).astype(np.float64)

    human_rows = []
    human_resids = {}
    for mode_name, mtype, cfg_cdmd, cfg_c2 in modes_cfg:
        if mtype == "gauss":
            fc = fit_gaussian_mode(Y_h_cdmd, libs["CDMD"], lib_sigs["CDMD"], SHELLS["CDMD"], amp_bounds=cfg_cdmd)
            f2 = fit_gaussian_mode(Y_h_c2, libs["C2"], lib_sigs["C2"], SHELLS["C2"], amp_bounds=cfg_c2)
        else:
            fc = fit_b2_mode(Y_h_cdmd, libs["CDMD"], lib_sigs["CDMD"], cfg_cdmd)
            f2 = fit_b2_mode(Y_h_c2, libs["C2"], lib_sigs["C2"], cfg_c2)
        tc2 = eval_transfer(fc["entry"], fc["a"], Y_h_c2, lib_sigs["C2"])
        tcm = eval_transfer(f2["entry"], f2["a"], Y_h_cdmd, lib_sigs["CDMD"])
        human_resids[mode_name] = dict(
            cdmd_pred=fc["a"][:, None] * lib_sigs["CDMD"][fc["entry"]],
            c2_pred=f2["a"][:, None] * lib_sigs["C2"][f2["entry"]],
            tr_c2_res=tc2["resid"],
            tr_c2_pred=tc2["pred"],
        )

        for k, (cdmd_lbl, _, c2_lbl, _) in enumerate(human_pairs):
            human_rows.append({
                "mode": mode_name,
                "cdmd_signal": cdmd_lbl,
                "c2_subject": c2_lbl,
                "V_CDMD": fc["V"][k],
                "V_C2": f2["V"][k],
                "V_ratio": f2["V"][k] / fc["V"][k],
                "kio_CDMD": fc["kio"][k],
                "kio_C2": f2["kio"][k],
                "kio_ratio": f2["kio"][k] / fc["kio"][k] if fc["kio"][k] > 0 else np.nan,
                "a_CDMD": fc["a"][k],
                "a_C2": f2["a"][k],
                "a_diff_C2_minus_CDMD": f2["a"][k] - fc["a"][k],
                "sigma_hat_dir_CDMD": fc["sigma_hat_dir"][k],
                "sigma_hat_dir_C2": f2["sigma_hat_dir"][k],
                "vi_CDMD": fc["vi"][k],
                "vi_C2": f2["vi"][k],
                "chi2_sep_CDMD": fc["chi2"][k],
                "chi2_sep_C2": f2["chi2"][k],
                "postV_CDMD": fc["post_V_mean"][k],
                "postV_C2": f2["post_V_mean"][k],
                "postV_ratio": f2["post_V_mean"][k] / fc["post_V_mean"][k],
                "postkio_CDMD": fc["post_kio_mean"][k],
                "postkio_C2": f2["post_kio_mean"][k],
                "chi2_tr_CDMDtoC2": tc2["chi2"][k],
                "excess_tr_CDMDtoC2": tc2["chi2"][k] - f2["chi2"][k],
                "mean_res_short_CDMDtoC2": tc2["mean_short"][k],
                "mean_res_long_CDMDtoC2": tc2["mean_long"][k],
                "chi2_tr_C2toCDMD": tcm["chi2"][k],
                "excess_tr_C2toCDMD": tcm["chi2"][k] - fc["chi2"][k],
                "mean_res_short_C2toCDMD": tcm["mean_short"][k],
                "mean_res_long_C2toCDMD": tcm["mean_long"][k],
            })

    human_df = pd.DataFrame(human_rows)
    human_df.to_csv(TABLES / "human_b2_comparison.csv", index=False)

    # Bit-exact self-check against alternative_substrate_comparison/tables/human_reference.csv
    ref_df = pd.read_csv(HUMAN_REF_CSV)
    check_cols = [
        "V_CDMD", "V_C2", "V_ratio", "kio_CDMD", "kio_C2", "kio_ratio",
        "a_CDMD", "a_C2", "vi_CDMD", "vi_C2", "chi2_sep_CDMD", "chi2_sep_C2",
        "postV_CDMD", "postV_C2", "postV_ratio", "postkio_CDMD", "postkio_C2",
        "chi2_tr_CDMDtoC2", "excess_tr_CDMDtoC2", "mean_res_short_CDMDtoC2", "mean_res_long_CDMDtoC2",
        "chi2_tr_C2toCDMD", "excess_tr_C2toCDMD", "mean_res_short_C2toCDMD", "mean_res_long_C2toCDMD",
    ]
    max_abs_diff = 0.0
    for _, rref in ref_df.iterrows():
        sub = human_df[
            (human_df["mode"] == rref["amp_mode"])
            & (human_df["cdmd_signal"] == "CDMD mag 2nd-moment")
            & (human_df["c2_subject"] == rref["c2_subject"])
        ]
        assert len(sub) == 1
        rnew = sub.iloc[0]
        for col in check_cols:
            diff = abs(float(rnew[col]) - float(rref[col]))
            max_abs_diff = max(max_abs_diff, diff)
            assert diff < 1e-11, f"Mismatch in {rref['amp_mode']} {rref['c2_subject']} {col}: {rnew[col]} vs {rref[col]}"
    print(f"Self-check PASS: human_reference.csv bit-exact match across all 4 rows x {len(check_cols)} cols (max |diff| = {max_abs_diff:.3e}).")

    # ----------------------------------------------------------------------- MC Noise Propagation (64 replicates)
    print("Evaluating MC noise propagation across 64 paired replicates...")
    rep_rows = []
    for mode_name, mtype, cfg_cdmd, cfg_c2 in modes_cfg[:2]:  # a_fixed and B2_shared
        if mtype == "gauss":
            rc = fit_gaussian_mode(Y_cdmd_rep, libs["CDMD"], lib_sigs["CDMD"], SHELLS["CDMD"], amp_bounds=cfg_cdmd)
            r2 = fit_gaussian_mode(Y_c2_rep, libs["C2"], lib_sigs["C2"], SHELLS["C2"], amp_bounds=cfg_c2)
        else:
            rc = fit_b2_mode(Y_cdmd_rep, libs["CDMD"], lib_sigs["CDMD"], cfg_cdmd)
            r2 = fit_b2_mode(Y_c2_rep, libs["C2"], lib_sigs["C2"], cfg_c2)

        # Match against primary fits for rep_pids
        prim_c = results[mode_name]["cdmd"]
        prim_2 = results[mode_name]["c2"]
        vr_prim = prim_2["V"][rep_pids] / prim_c["V"][rep_pids]
        vr_rep = r2["V"] / rc["V"]
        pvr_prim = prim_2["post_V_mean"][rep_pids] / prim_c["post_V_mean"][rep_pids]
        pvr_rep = r2["post_V_mean"] / rc["post_V_mean"]
        for k in range(len(rep_pids)):
            pid = int(rep_pids[k])
            rep_rows.append({
                "mode": mode_name,
                "point_id": pid,
                "phi_soma": theta_main[pid, 1],
                "kappa_m": theta_main[pid, 3],
                "V_ratio_prim": vr_prim[k],
                "V_ratio_rep": vr_rep[k],
                "abs_diff_V_ratio": abs(vr_rep[k] - vr_prim[k]),
                "post_V_ratio_prim": pvr_prim[k],
                "post_V_ratio_rep": pvr_rep[k],
                "abs_diff_post_V_ratio": abs(pvr_rep[k] - pvr_prim[k]),
                "kio_CDMD_prim": prim_c["kio"][pid],
                "kio_CDMD_rep": rc["kio"][k],
                "abs_diff_kio_CDMD": abs(rc["kio"][k] - prim_c["kio"][pid]),
                "S_se_mean_CDMD": float(SE_cdmd_main[pid].mean()),
                "S_se_mean_C2": float(SE_c2_main[pid].mean()),
            })
    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(TABLES / "mc_noise_replicates.csv", index=False)

    # ----------------------------------------------------------------------- Human 18-Shell Resemblance
    print("Computing human 18-shell signal resemblance...")
    h_cdmd_mag = win_df["CDMD mag 2nd-moment"].values.astype(np.float64)
    h_c2_s02 = win_df["C2 sub-02 mag 2nd-moment"].values.astype(np.float64)
    h_c2_s03 = win_df["C2 sub-03 mag 2nd-moment"].values.astype(np.float64)
    h_cdmd_real = win_df["CDMD real"].values.astype(np.float64)
    h_c2_s01pre = pre_df["C2 sub-01pre mag 2nd-moment"].values.astype(np.float64)

    Y18_neuropil = np.hstack([Y_cdmd_all, Y_c2_all])  # (1120, 18)
    h18_mag_s02 = np.concatenate([h_cdmd_mag, h_c2_s02])
    h18_mag_s03 = np.concatenate([h_cdmd_mag, h_c2_s03])
    h18_real_s01 = np.concatenate([h_cdmd_real, h_c2_s01pre])

    chi2_18_s02 = (((Y18_neuropil - h18_mag_s02[None, :]) / SIGMA_M) ** 2).sum(1)
    chi2_18_s03 = (((Y18_neuropil - h18_mag_s03[None, :]) / SIGMA_M) ** 2).sum(1)
    chi2_18_s01 = (((Y18_neuropil - h18_real_s01[None, :]) / SIGMA_M) ** 2).sum(1)

    # B2-style optimal amplitude distance (CDMD shared b0 w0=50 + C2 shared b0 w0=86)
    def b2_dist_9(S_mat, y_hum, w0):
        w = np.concatenate([N_DIR_9, [w0]])
        sqw = np.sqrt(w)
        m_vec = np.concatenate([y_hum, [1.0]]) * sqw
        S_aug = np.concatenate([S_mat, np.ones((len(S_mat), 1))], axis=1) * sqw[None, :]
        ss = (S_aug ** 2).sum(1)
        ms = S_aug @ m_vec
        a_opt = ms / ss
        Q = np.maximum((m_vec @ m_vec) - (ms * ms) / ss, 1e-12)
        chi2_9 = (((y_hum[None, :] - a_opt[:, None] * S_mat) / SIGMA_M) ** 2).sum(1)
        return Q, a_opt, chi2_9

    Q_c, a_c, c9_c = b2_dist_9(Y_cdmd_all, h_cdmd_mag, 50.0)
    Q_2, a_2, c9_2 = b2_dist_9(Y_c2_all, h_c2_s02, 86.0)

    # Also attach a_fixed & B2_shared MADI fits for top-20 closest substrates
    af = full_df[full_df["mode"] == "a_fixed"].reset_index(drop=True)
    b2s = full_df[full_df["mode"] == "B2_shared"].reset_index(drop=True)
    ap = full_df[full_df["mode"] == "a_profiled"].reset_index(drop=True)

    resem_df = pd.DataFrame({
        "row_idx": np.arange(n_all),
        "kind": kind_col,
        "label": label_col,
        "v_i": theta_all[:, 0],
        "phi_soma": theta_all[:, 1],
        "R_s_um": theta_all[:, 2],
        "kappa_m_um_ms": theta_all[:, 3],
        "D_i_um2_ms": theta_all[:, 4],
        "chi2_18_mag_s02_afixed": chi2_18_s02,
        "chi2_18_mag_s03_afixed": chi2_18_s03,
        "chi2_18_real_s01_afixed": chi2_18_s01,
        "chi2_18_mag_s02_B2opt": c9_c + c9_2,
        "a_opt_CDMD_to_hum": a_c,
        "a_opt_C2_to_hum": a_2,
        "madi_V_ratio_afixed": af["V_ratio"],
        "madi_kio_CDMD_afixed": af["kio_CDMD"],
        "madi_a_CDMD_aprofiled": ap["a_CDMD"],
        "madi_a_C2_aprofiled": ap["a_C2"],
        "madi_a_diff_aprofiled": ap["a_diff_C2_minus_CDMD"],
        "madi_S0_CDMD_B2": b2s["a_CDMD"],
        "madi_S0_C2_B2": b2s["a_C2"],
        "madi_S0_diff_B2": b2s["a_diff_C2_minus_CDMD"],
    })
    resem_top20 = resem_df.sort_values("chi2_18_mag_s02_afixed").head(20)
    resem_top20.to_csv(TABLES / "human_resemblance_top20.csv", index=False)

    # ----------------------------------------------------------------------- Save plot payload for make_figures.py
    key_archetypes = {
        "cortical_GM_kappa0": 1068,
        "cortical_GM": 1064,
        "glioma_core_kappa0": 1076,
        "glioma_core": 1066,
        "deep_WM_kappa0": 1072,
        "deep_WM": 1065,
        "pure_soma_R6_k0": 1056,
        "pure_soma_R6_k03": 1058,
    }
    payload = {
        "B_ALL": B_ALL,
        "human_cdmd_mag": h_cdmd_mag,
        "human_cdmd_real": h_cdmd_real,
        "human_c2_s02": h_c2_s02,
        "human_c2_s03": h_c2_s03,
        "human_c2_s01pre": h_c2_s01pre,
        "human_afixed_tr_res_s02": human_resids["a_fixed"]["tr_c2_res"][0],
        "human_b2shared_tr_res_s02": human_resids["B2_shared"]["tr_c2_res"][0],
        "human_afixed_cdmd_pred_s02": human_resids["a_fixed"]["cdmd_pred"][0],
        "human_afixed_c2_pred_s02": human_resids["a_fixed"]["c2_pred"][0],
        "human_afixed_tr_pred_s02": human_resids["a_fixed"]["tr_c2_pred"][0],
    }
    for name, pid in key_archetypes.items():
        payload[f"{name}_cdmd_sig"] = Y_cdmd_all[pid]
        payload[f"{name}_c2_sig"] = Y_c2_all[pid]
        for mn in ("a_fixed", "B2_shared", "a_profiled"):
            fc = results[mn]["cdmd"]
            f2 = results[mn]["c2"]
            tc2 = results[mn]["tr_c2"]
            payload[f"{name}_{mn}_cdmd_pred"] = fc["a"][pid] * lib_sigs["CDMD"][fc["entry"][pid]]
            payload[f"{name}_{mn}_c2_pred"] = f2["a"][pid] * lib_sigs["C2"][f2["entry"][pid]]
            payload[f"{name}_{mn}_tr_pred"] = tc2["pred"][pid]
            payload[f"{name}_{mn}_tr_res"] = tc2["resid"][pid]
    np.savez(TABLES / "plot_payload.npz", **payload)

    # ----------------------------------------------------------------------- Print key summary statistics
    summary = {}
    for mn in ("a_fixed", "B2_shared", "B2_4block", "a_profiled"):
        s = sobol_df[sobol_df["mode"] == mn]
        cortex = s[(s["phi_soma"] >= 0.15) & (s["phi_soma"] <= 0.35) & (s["v_i"] >= 0.60) & (s["v_i"] <= 0.80)]
        cortex_lowk = cortex[cortex["kappa_m_um_ms"] <= 0.005]
        soma_dom = s[s["phi_soma"] >= 0.80]
        soma_dom_lowk = soma_dom[soma_dom["kappa_m_um_ms"] <= 0.005]
        summary[mn] = {
            "sobol_n": int(len(s)),
            "cortex_sub_n": int(len(cortex)),
            "cortex_V_ratio_med": float(cortex["V_ratio"].median()),
            "cortex_V_ratio_iqr": [float(cortex["V_ratio"].quantile(0.25)), float(cortex["V_ratio"].quantile(0.75))],
            "cortex_post_V_ratio_med": float(cortex["post_V_ratio"].median()),
            "cortex_frac_Vratio_lt_065": float((cortex["V_ratio"] < 0.65).mean()),
            "cortex_excess_tr_med": float(cortex["excess_tr_CDMDtoC2"].median()),
            "cortex_short_res_med": float(cortex["mean_res_short_CDMDtoC2"].median()),
            "cortex_lowk_n": int(len(cortex_lowk)),
            "cortex_lowk_kio_CDMD_med": float(cortex_lowk["kio_CDMD"].median()) if len(cortex_lowk) else None,
            "soma_dom_n": int(len(soma_dom)),
            "soma_dom_V_ratio_med": float(soma_dom["V_ratio"].median()),
            "soma_dom_V_ratio_iqr": [float(soma_dom["V_ratio"].quantile(0.25)), float(soma_dom["V_ratio"].quantile(0.75))],
            "soma_dom_post_V_ratio_med": float(soma_dom["post_V_ratio"].median()),
            "soma_dom_excess_tr_med": float(soma_dom["excess_tr_CDMDtoC2"].median()),
            "soma_dom_lowk_n": int(len(soma_dom_lowk)),
            "soma_dom_lowk_kio_CDMD_med": float(soma_dom_lowk["kio_CDMD"].median()) if len(soma_dom_lowk) else None,
            "sobol_a_diff_med": float(s["a_diff_C2_minus_CDMD"].median()),
            "sobol_a_diff_p05_p95": [float(s["a_diff_C2_minus_CDMD"].quantile(0.05)), float(s["a_diff_C2_minus_CDMD"].quantile(0.95))],
        }
    (TABLES / "summary_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nAll tables written to {TABLES} in {time.time() - t0:.2f}s.")
    print("\n--- Quick Summary (Cortex Sobol subset vs Soma-dominated Sobol subset) ---")
    for mn, d in summary.items():
        print(
            f"{mn:11s} | Cortex(n={d['cortex_sub_n']}): V_ratio={d['cortex_V_ratio_med']:.3f} "
            f"(IQR {d['cortex_V_ratio_iqr'][0]:.3f}-{d['cortex_V_ratio_iqr'][1]:.3f}), "
            f"tr_exc={d['cortex_excess_tr_med']:.1f}, short_res={d['cortex_short_res_med']:+.2f}s "
            f"| SomaDom(phi>=0.8,n={d['soma_dom_n']}): V_ratio={d['soma_dom_V_ratio_med']:.3f} "
            f"(IQR {d['soma_dom_V_ratio_iqr'][0]:.3f}-{d['soma_dom_V_ratio_iqr'][1]:.3f}), "
            f"tr_exc={d['soma_dom_excess_tr_med']:.1f}"
        )


if __name__ == "__main__":
    main()
