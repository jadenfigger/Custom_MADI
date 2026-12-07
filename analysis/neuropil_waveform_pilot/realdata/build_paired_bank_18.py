"""Task 1: Build and validate surrogate_c2.pkl and the unified 524,288 x 18 paired Sobol bank (CDMD + C2).

Writes exclusively under analysis/neuropil_waveform_pilot/outputs/realdata/c2_and_joint18/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from analysis.neuropil_waveform_pilot.realdata import fit_cdmd as F
from analysis.neuropil_waveform_pilot.stage2 import common as C

OUT = C.PILOT / "outputs" / "realdata" / "c2_and_joint18"
C2_MERGED = C.PILOT / "data" / "c2real" / "neuropil_pilot_merged.npz"
CDMD_SUR_PATH = C.OUT / "surrogate.pkl"
CDMD_BANK_2P22 = C.PILOT / "outputs" / "realdata" / "bank_cdmd_A8_2p22.npz"

C2_SHELLS = [
    (13, 1500), (13, 2400), (13, 3450), (13, 4750), (13, 6000),
    (30, 2300), (30, 4250), (30, 6750), (30, 9850),
]
CDMD_COLS = np.array([3, 4, 5, 6, 7, 11, 14, 17, 18], dtype=int)
C2_COLS = np.arange(1, 10, dtype=int)
N_LOG2 = 19
N_BANK = 2 ** N_LOG2


def build_c2_surrogate():
    OUT.mkdir(parents=True, exist_ok=True)
    sur_path = OUT / "surrogate_c2.pkl"
    val_path = OUT / "surrogate_c2_validation.json"
    if sur_path.exists() and val_path.exists():
        print(f"[surrogate_c2] loading existing {sur_path}", flush=True)
        return C.Surrogate.load(sur_path), json.loads(val_path.read_text(encoding="utf-8"))

    t0 = time.time()
    d = np.load(C2_MERGED, allow_pickle=True)
    labels = [str(x) for x in d["column_labels"]]
    want = ["b0"] + [f"C2real_d6_D{D}_b{b}" for D, b in C2_SHELLS]
    assert labels == want, f"Unexpected C2 labels: {labels}"

    TR = np.arange(C.N_SOBOL)
    S = d["S_mean"][TR, 1:].astype(np.float64)
    assert np.isfinite(S).all(), "Non-finite S_mean in C2 archive"
    cov = C.pooled_mc_cov(d["S_ens"][:, :, 1:], TR)
    Wm, Winv, _ = C.whitening(cov)
    mu = S.mean(0)
    X = (S - mu) @ Wm
    _, sv, Vt = np.linalg.svd(X, full_matrices=False)
    V = Vt.T
    lam = sv ** 2 / (len(TR) - 1)
    P = Wm @ V
    nu = np.zeros(V.shape[1], dtype=np.float64)
    for i in TR:
        E = d["S_ens"][i, :, 1:].astype(np.float64)
        Ec = (E - E.mean(0)) @ P
        nu += (Ec ** 2).sum(0) / (E.shape[0] - 1) / E.shape[0]
    nu /= len(TR)
    snr = (lam - nu) / nu
    rank = int(np.argmax(snr < 1.0)) if np.any(snr < 1.0) else int(V.shape[1])

    xt = C.to_unit(d["theta"][TR])
    t_gp = time.time()
    gp, kernels = C.fit_gps(xt, X @ V[:, :rank], n_restarts=1)
    sur = C.Surrogate(
        mu, Wm, Winv, V, gp, np.ascontiguousarray(xt), rank,
        dict(n_train=int(len(TR)), fit_seconds=float(time.time() - t_gp)),
    )

    fold = np.random.default_rng(F.SEED).permutation(len(TR)) % 5
    S_cv = np.zeros_like(d["S_mean"][TR], dtype=np.float64)
    for f in range(5):
        tr, te = TR[fold != f], TR[fold == f]
        m_ = d["S_mean"][tr, 1:].mean(0)
        gpf, _ = C.fit_gps(xt[fold != f], (d["S_mean"][tr, 1:] - m_) @ Wm @ V[:, :rank], kernels=kernels)
        S_cv[te] = C.Surrogate(
            m_, Wm, Winv, V, gpf, np.ascontiguousarray(xt[fold != f]), rank, {}
        ).predict(d["theta"][te])

    assert np.isfinite(S_cv).all(), "NaN/Inf in 5-fold CV predictions"
    z = np.abs(S_cv - d["S_mean"][TR])[:, 1:] / F.SIGMA_M
    per_shell_med = np.median(z, axis=0)
    per_shell_p95 = np.percentile(z, 95, axis=0)
    per_shell_max = z.max(axis=0)

    val = dict(
        rank=rank,
        n_train=int(len(TR)),
        n_shells=9,
        sigma_m=F.SIGMA_M,
        lambda_=lam.tolist(),
        nu_ens=nu.tolist(),
        snr=snr.tolist(),
        cv_median_abs_dS_over_sigma_m=float(np.median(z)),
        cv_p95_abs_dS_over_sigma_m=float(np.percentile(z, 95)),
        cv_max_abs_dS_over_sigma_m=float(z.max()),
        mc_se_median_over_sigma_m=float(np.median(d["S_se"][TR, 1:]) / F.SIGMA_M),
        per_shell_cv_median_over_sigma_m=per_shell_med.tolist(),
        per_shell_cv_p95_over_sigma_m=per_shell_p95.tolist(),
        per_shell_cv_max_over_sigma_m=per_shell_max.tolist(),
        fit_and_cv_seconds=float(time.time() - t0),
        n_nans=int(np.isnan(S_cv).sum()),
    )
    sur.save(sur_path)
    val_path.write_text(json.dumps(C.jsonable(val), indent=2), encoding="utf-8")
    print(
        f"[surrogate_c2] rank={rank}/9, CV |dS|/sigma_m: median={val['cv_median_abs_dS_over_sigma_m']:.4f}, "
        f"p95={val['cv_p95_abs_dS_over_sigma_m']:.4f}, max={val['cv_max_abs_dS_over_sigma_m']:.4f} "
        f"(MC SE med={val['mc_se_median_over_sigma_m']:.4f}) in {val['fit_and_cv_seconds']:.1f}s",
        flush=True,
    )
    return sur, val


def build_paired_bank(sur_c2):
    bank_path = OUT / "bank_paired_18_2p19.npz"
    check_path = OUT / "bank_paired_18_check.json"

    t0 = time.time()
    u = qmc.Sobol(5, scramble=True, seed=F.SEED).random_base2(N_LOG2)
    th64 = (C.LO + u * C.SPAN).astype(np.float64)
    th32 = th64.astype(np.float32)

    sur_cdmd = C.Surrogate.load(CDMD_SUR_PATH)
    step = 2 ** 17
    S_cdmd = np.empty((N_BANK, 9), dtype=np.float32)
    S_c2 = np.empty((N_BANK, 9), dtype=np.float32)
    for s in range(0, N_BANK, step):
        e = min(N_BANK, s + step)
        S_cdmd[s:e] = sur_cdmd.predict(th64[s:e])[:, CDMD_COLS].astype(np.float32)
        S_c2[s:e] = sur_c2.predict(th64[s:e])[:, C2_COLS].astype(np.float32)

    S18 = np.concatenate([S_cdmd, S_c2], axis=1)
    assert S18.shape == (N_BANK, 18)
    assert np.isfinite(th32).all() and np.isfinite(S18).all(), "Non-finite values in paired bank!"

    # Sanity-check S_cdmd against the leading 2^19 rows of bank_cdmd_A8_2p22.npz
    ref = np.load(CDMD_BANK_2P22)
    ref_th = ref["theta"][:N_BANK]
    ref_S = ref["S"][:N_BANK]
    th_max_diff = float(np.max(np.abs(th32 - ref_th)))
    s_max_diff = float(np.max(np.abs(S_cdmd - ref_S)))
    s_exact_match = bool(np.allclose(S_cdmd, ref_S, rtol=1e-6, atol=1e-6))
    th_exact_match = bool(np.allclose(th32, ref_th, rtol=1e-6, atol=1e-6))
    assert th_exact_match, f"theta mismatch vs bank_cdmd_A8_2p22.npz: max_diff={th_max_diff}"
    assert s_exact_match, f"S_cdmd mismatch vs bank_cdmd_A8_2p22.npz: max_diff={s_max_diff}"

    np.savez(bank_path, theta=th32, S18=S18, S_cdmd=S_cdmd, S_c2=S_c2)
    check = dict(
        n_entries=int(N_BANK),
        n_cols=18,
        seed=int(F.SEED),
        theta_n_nonfinite=int((~np.isfinite(th32)).sum()),
        S18_n_nonfinite=int((~np.isfinite(S18)).sum()),
        cdmd_vs_2p22_theta_max_abs_diff=th_max_diff,
        cdmd_vs_2p22_S_max_abs_diff=s_max_diff,
        cdmd_vs_2p22_pass=bool(th_exact_match and s_exact_match),
        S_cdmd_min_max=[float(S_cdmd.min()), float(S_cdmd.max())],
        S_c2_min_max=[float(S_c2.min()), float(S_c2.max())],
        build_seconds=float(time.time() - t0),
    )
    check_path.write_text(json.dumps(check, indent=2), encoding="utf-8")
    print(
        f"[paired bank] saved {bank_path.name} ({N_BANK} x 18) in {check['build_seconds']:.1f}s | "
        f"vs bank_cdmd_A8_2p22: theta max|diff|={th_max_diff:.3e}, S_cdmd max|diff|={s_max_diff:.3e} PASS",
        flush=True,
    )
    return check


def main():
    sur_c2, val = build_c2_surrogate()
    check = build_paired_bank(sur_c2)
    print("Task 1 complete.", flush=True)


if __name__ == "__main__":
    main()
