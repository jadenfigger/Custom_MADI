"""Stage 2.3: surrogate-based Bayesian recovery, zero-exchange specificity, compartment-T2 mismatch.

Posterior: uniform prior on the 5-D box; S0 marginalised analytically (flat prior):
    log p(theta | y) = 0.5 * B^2 / A - 0.5 log A + const,  A = sum_r S_r^2 / s_r^2,  B = sum_r y_r S_r / s_r^2.
Evaluated by iterated importance sampling (2^19-point scrambled-Sobol prior bank + two adaptive 2^17-point banks
on padded posterior boxes, deterministic-mixture weights); MAP = best sample
refined by bounded least squares (surrogate Jacobian). Reported: MAP, posterior mean, 90% CI coverage,
Kish n_eff. Truths are the Sol Monte Carlo signals (not the surrogate), so surrogate error is included.
Specificity: kappa_m = 0 variants of the four archetypes. T2 stress: per-row perturbation from the exact
no-exchange compartment model (stage2/compartments.py) added to the MC truth; bias = fit(T2) - fit(clean) with the
same noise draws. Writes outputs/stage2/03_recovery.json and 03_recovery_draws.npz.
"""
import math
import pickle
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc

from analysis.neuropil_waveform_pilot.stage2 import common as C
from analysis.neuropil_waveform_pilot.stage2 import compartments as K

T0 = time.time()
N_REAL = 250
N_BANK_LOG2 = 19
SEED = 20261205
K_NE_FP = 45.0                      # s^-1, the legacy single-PGSE MADI false positive
KAPPA_FP = K_NE_FP / 4000.0          # k_ne = 4000 kappa (r_n = 0.5 um)
KAPPA_DETECT = 0.0025                # 90% CI lower bound above this (k_ne 10 s^-1) = "exchange detected"

d = C.load_merged()
sur = C.Surrogate.load(C.OUT / "surrogate.pkl")
with open(C.OUT / "protocols.pkl", "rb") as f:
    P = pickle.load(f)
lab = d["label"]
idx_of = {a: int(np.where(lab == a)[0][0]) for a in list(C.ARCHETYPES) + [a + "_kappa0" for a in C.ARCHETYPES]}

# ---------------------------------------------------------------- prior bank
bank_path = C.OUT / "prior_bank.npz"
if bank_path.exists():
    z = np.load(bank_path)
    TH_B, S_B = z["theta"], z["S"]
else:
    u = qmc.Sobol(5, scramble=True, seed=SEED).random_base2(N_BANK_LOG2)
    TH_B = C.LO + u * C.SPAN
    t = time.time()
    S_B = sur.predict(TH_B).astype(np.float32)
    np.savez(bank_path, theta=TH_B, S=S_B)
    print(f"[bank] {TH_B.shape[0]} points in {time.time() - t:.0f} s", flush=True)


ORDER = [np.argsort(TH_B[:, p]) for p in range(5)]
SORTED = [TH_B[o, p] for p, o in enumerate(ORDER)]


def weighted_quantile(p, w, qs):
    cw = np.cumsum(w[ORDER[p]])
    cw /= cw[-1]
    return np.interp(qs, cw, SORTED[p])


def refine_map(y, sig, prot, th0):
    s0 = 1.0

    def resid(p):
        S = sur.predict(p[:5][None])[0, prot.col]
        return (p[5] * S - y) / sig

    def jac(p):
        S, J = sur.predict(p[:5][None], jac=True)
        S, J = S[0, prot.col], J[0, prot.col]
        return np.concatenate([p[5] * J, S[:, None]], 1) / sig[:, None]
    lo = np.concatenate([C.LO, [0.2]])
    hi = np.concatenate([C.HI, [5.0]])
    p0 = np.clip(np.concatenate([th0, [s0]]), lo + 1e-9, hi - 1e-9)
    # S0 start: least-squares scale at th0
    S = sur.predict(th0[None])[0, prot.col]
    p0[5] = float(np.clip(np.sum(y * S / sig ** 2) / np.sum(S ** 2 / sig ** 2), 0.3, 3.0))
    r = least_squares(resid, p0, jac=jac, bounds=(lo, hi), x_scale=np.concatenate([C.SPAN, [1.0]]), max_nfev=60)
    return r.x[:5]


def _loglik(SBr, Yc, w):
    A = (SBr ** 2 * w).sum(1)
    Bm = SBr @ (Yc * w).T
    return 0.5 * Bm ** 2 / A[:, None] - 0.5 * np.log(A)[:, None]


def _wq(order, srt, w, qs):
    cw = np.cumsum(w[order])
    cw /= cw[-1]
    return np.interp(qs, cw, srt)




def _posterior_weights(SR, logq, Yc, w):
    ll = _loglik(SR, Yc, w)
    lt = ll - logq[:, None]
    lt -= lt.max(0)
    Wt = np.exp(lt)
    return Wt / Wt.sum(0), ll


NU_T = 5.0
N_LOC = 2048
_RNG_IS = np.random.default_rng(SEED + 7)


def _wmoments(TH, W):
    """Weighted mean and covariance per column of W (n, m) normalised: (m, 5), (m, 5, 5)."""
    mu = W.T @ TH
    cov = np.empty((W.shape[1], 5, 5))
    for j in range(W.shape[1]):
        D = TH - mu[j]
        cov[j] = D.T @ (D * W[:, j, None])
    return mu, cov


def _t_sample(mu, Sig, n):
    """n multivariate-t(NU_T) draws per row of mu: (m, n, 5)."""
    L = np.linalg.cholesky(Sig)
    z = _RNG_IS.standard_normal((mu.shape[0], n, 5))
    g = np.sqrt(NU_T / _RNG_IS.chisquare(NU_T, (mu.shape[0], n, 1)))
    return mu[:, None, :] + np.einsum("mij,mnj->mni", L, z) * g


def _t_logpdf(X, mu, Sig):
    """log density of t(NU_T; mu_j, Sig_j) at X (m, n, 5)."""
    L = np.linalg.cholesky(Sig)
    Li = np.linalg.inv(L)
    z = np.einsum("mij,mnj->mni", Li, X - mu[:, None, :])
    q = (z ** 2).sum(-1)
    logdet = 2 * np.log(np.diagonal(L, axis1=1, axis2=2)).sum(-1)
    c = (math.lgamma((NU_T + 5) / 2) - math.lgamma(NU_T / 2) - 2.5 * math.log(NU_T * math.pi))
    return c - 0.5 * logdet[:, None] - 0.5 * (NU_T + 5) * np.log1p(q / NU_T)


def _local_eval(X, prot, Y, w):
    """Surrogate rows and S0-marginal log-likelihood for per-realisation samples X (m, n, 5); -inf outside the box."""
    m, n, _ = X.shape
    inside = np.all((X >= C.LO) & (X <= C.HI), axis=2)
    Xc = np.clip(X, C.LO, C.HI).reshape(-1, 5)
    SR = sur.predict(Xc)[:, prot.col].reshape(m, n, -1)
    A = (SR ** 2 * w).sum(2)
    Bm = np.einsum("mnr,mr->mn", SR, Y * w)
    ll = 0.5 * Bm ** 2 / A - 0.5 * np.log(A)
    return np.where(inside, ll, -np.inf)


def _norm_w(logw):
    lw = logw - logw.max(1, keepdims=True)
    W = np.exp(lw)
    return W / W.sum(1, keepdims=True)


def infer(Y, prot, sig, do_map=True):
    """Per-realisation adaptive importance sampling (uniform prior on the box, S0 marginalised analytically).

    Stage 0: the 2^19-point uniform prior bank gives initial weighted moments per realisation.
    Stage 1: N_LOC draws from t_5(mu0, 1.5^2 Cov0 + (0.03 span)^2 I).
    Stage 2: N_LOC draws from t_5(mu1, 1.3^2 Cov1 + (0.003 span)^2 I), moments from the stage-1 weights.
    Final estimate: all 2 N_LOC local draws, weight L * 1[box] / q with q the deterministic mixture
    (t1 + t2) / 2 -- unbiased (self-normalised) for any proposal with heavier tails than the posterior.
    """
    w = 1.0 / sig ** 2
    m = len(Y)
    SR0 = S_B[:, prot.col].astype(np.float64)
    mu0 = np.zeros((m, 5))
    cov0 = np.zeros((m, 5, 5))
    for s in range(0, m, 50):
        Wt, _ = _posterior_weights(SR0, np.zeros(SR0.shape[0]), Y[s:s + 50], w)
        mu0[s:s + 50], cov0[s:s + 50] = _wmoments(TH_B, Wt)
    Sig1 = 1.5 ** 2 * cov0 + np.diag((0.03 * C.SPAN) ** 2)[None]
    X1 = _t_sample(mu0, Sig1, N_LOC)
    ll1 = _local_eval(X1, prot, Y, w)
    W1 = _norm_w(ll1 - _t_logpdf(X1, mu0, Sig1))
    mu1 = np.einsum("mn,mni->mi", W1, X1)
    D = X1 - mu1[:, None, :]
    cov1 = np.einsum("mn,mni,mnj->mij", W1, D, D)
    Sig2 = 1.3 ** 2 * cov1 + np.diag((0.003 * C.SPAN) ** 2)[None]
    X2 = _t_sample(mu1, Sig2, N_LOC)
    ll2 = _local_eval(X2, prot, Y, w)
    X = np.concatenate([X1, X2], 1)
    ll = np.concatenate([ll1, ll2], 1)
    logq = np.logaddexp(_t_logpdf(X, mu0, Sig1), _t_logpdf(X, mu1, Sig2)) - math.log(2.0)
    W = _norm_w(ll - logq)
    out = dict(mean=np.einsum("mn,mni->mi", W, X), q05=np.zeros((m, 5)), q50=np.zeros((m, 5)),
               q95=np.zeros((m, 5)), map=np.zeros((m, 5)), ess=1.0 / (W ** 2).sum(1),
               ess_stage1=1.0 / (W1 ** 2).sum(1),
               p_kappa_gt_fp=(W * (X[:, :, 3] > KAPPA_FP)).sum(1),
               )
    for k in range(m):
        for p in range(5):
            o = np.argsort(X[k, :, p])
            out["q05"][k, p], out["q50"][k, p], out["q95"][k, p] = _wq(o, X[k, o, p], W[k], [0.05, 0.5, 0.95])
        best = X[k, np.argmax(ll[k])]
        out["map"][k] = refine_map(Y[k], sig, prot, best) if do_map else best
    return out


def summarise(post, truth):
    rec = {}
    for p, name in enumerate(C.PARAMS):
        t = truth[p]
        m, mp = post["mean"][:, p], post["map"][:, p]
        cov = float(np.mean((post["q05"][:, p] <= t) & (t <= post["q95"][:, p])))
        rec[name] = dict(truth=float(t), mean_of_post_mean=float(m.mean()), median_post_mean=float(np.median(m)),
                         median_map=float(np.median(mp)), bias_post_mean=float(m.mean() - t),
                         rmse_post_mean=float(np.sqrt(np.mean((m - t) ** 2))), rmse_map=float(np.sqrt(np.mean((mp - t) ** 2))),
                         rel_rmse_post_mean_pct=float(100 * np.sqrt(np.mean((m - t) ** 2)) / abs(t)) if t != 0 else None,
                         coverage_90=cov, median_ci90_width=float(np.median(post["q95"][:, p] - post["q05"][:, p])))
    rec["n_eff_median"] = float(np.median(post["ess"]))
    rec["n_eff_p10"] = float(np.percentile(post["ess"], 10))
    rec["n_eff_stage1_median"] = float(np.median(post["ess_stage1"]))
    return rec


def specificity(post):
    k_mean, k_map = post["mean"][:, 3], post["map"][:, 3]
    return dict(median_post_mean_kappa=float(np.median(k_mean)), mean_post_mean_kappa=float(k_mean.mean()),
                median_map_kappa=float(np.median(k_map)), mean_map_kappa=float(k_map.mean()),
                median_post_mean_k_ne_per_s=float(np.median(k_mean) * 4000), median_map_k_ne_per_s=float(np.median(k_map) * 4000),
                fp_rate_ci_excludes_detect=float(np.mean(post["q05"][:, 3] > KAPPA_DETECT)),
                fp_rate_post_median_gt_45=float(np.mean(post["q50"][:, 3] > KAPPA_FP)),
                fp_rate_map_gt_45=float(np.mean(k_map > KAPPA_FP)),
                median_p_kappa_gt_45=float(np.median(post["p_kappa_gt_fp"])),
                n_eff_median=float(np.median(post["ess"])), n_eff_p10=float(np.percentile(post["ess"], 10)))


rng = np.random.default_rng(SEED)
res = dict(settings=dict(n_realisations=N_REAL, prior_bank=int(TH_B.shape[0]), snr=C.SNR_REF,
                         kappa_fp=KAPPA_FP, kappa_detect=KAPPA_DETECT, t2_compartments=C.T2_COMP,
                         truth="Sol MC S_mean at the benchmark point (archetype or archetype_kappa0)"),
           recovery={}, specificity={}, t2_bias={}, specificity_t2={})
draws = {}
for pname, prot in P.items():
    sig = prot.sigma(C.SNR_REF)
    res["recovery"][pname], res["specificity"][pname] = {}, {}
    res["t2_bias"][pname], res["specificity_t2"][pname] = {}, {}
    for a in C.ARCHETYPES:
        for tag, key in (("recovery", a), ("specificity", a + "_kappa0")):
            i = idx_of[key]
            truth_rows = d["S_mean"][i, prot.col]
            noise = rng.standard_normal((N_REAL, len(prot.col))) * sig
            post = infer(truth_rows[None] + noise, prot, sig)
            # same noise draws with the compartment-T2 perturbation (exact no-exchange model)
            dT2 = K.t2_perturbation(d["theta"][i], prot)
            post_t2 = infer(truth_rows[None] + dT2[None] + noise, prot, sig)
            th = d["theta"][i]
            if tag == "recovery":
                res["recovery"][pname][a] = summarise(post, th)
                res["t2_bias"][pname][a] = {
                    p: dict(truth=float(th[k]), shift_post_mean=float(np.mean(post_t2["mean"][:, k] - post["mean"][:, k])),
                            shift_map=float(np.median(post_t2["map"][:, k] - post["map"][:, k])),
                            rel_shift_post_mean_pct=(float(100 * np.mean(post_t2["mean"][:, k] - post["mean"][:, k]) / th[k])
                                                     if th[k] != 0 else None),
                            coverage_90_t2=float(np.mean((post_t2["q05"][:, k] <= th[k]) & (th[k] <= post_t2["q95"][:, k]))))
                    for k, p in enumerate(C.PARAMS)}
                res["t2_bias"][pname][a]["max_abs_perturbation_over_sigma_row"] = float(np.max(np.abs(dT2) / sig))
            else:
                res["specificity"][pname][a] = specificity(post)
                res["specificity_t2"][pname][a] = specificity(post_t2)
            draws[f"{pname}|{key}|mean"] = post["mean"]
            draws[f"{pname}|{key}|map"] = post["map"]
            draws[f"{pname}|{key}|t2mean"] = post_t2["mean"]
            print(f"[{pname}] {key}: kappa post-mean median {np.median(post['mean'][:, 3]):.4f} "
                  f"(T2 {np.median(post_t2['mean'][:, 3]):.4f}), phi {np.median(post['mean'][:, 1]):.3f}, "
                  f"n_eff {np.median(post['ess']):.0f}  [{time.time() - T0:.0f} s]", flush=True)

# explicit-3D packed geometry vs boundary-hit twin: noise-free MAP fits, parameter shift attributable to ECS geometry
res["explicit3d_bias"] = {}
for pname, prot in P.items():
    sig = prot.sigma(C.SNR_REF)
    shifts = []
    for k in range(d["x3d_S_mean"].shape[0]):
        fits = []
        for S in (d["x3d_S_mean"][k], d["twin_S_mean"][k]):
            y = S[prot.col]
            post = infer(y[None], prot, sig)
            fits.append(post["map"][0])
        shifts.append(fits[0] - fits[1])
    shifts = np.array(shifts)
    th_r = d["x3d_theta_realised"]
    res["explicit3d_bias"][pname] = {
        p: dict(median_shift=float(np.median(shifts[:, j])), mean_shift=float(shifts[:, j].mean()),
                median_rel_shift_pct=(float(np.median(100 * shifts[:, j] / np.where(th_r[:, j] != 0, th_r[:, j], np.nan)))
                                      if np.any(th_r[:, j] != 0) else None))
        for j, p in enumerate(C.PARAMS)}
    draws[f"{pname}|x3d|shift"] = shifts
    print(f"[{pname}] explicit-3D shift median: " + ", ".join(f"{p} {np.median(shifts[:, j]):+.4f}"
                                                         for j, p in enumerate(C.PARAMS)), flush=True)

# suppression factors vs the clinical PGSE reference
ref = "Clinical80_PGSE"
supp = {}
for pname in P:
    supp[pname] = {}
    for a in C.ARCHETYPES:
        r0, r1 = res["specificity"][ref][a], res["specificity"][pname][a]
        t0, t1 = res["specificity_t2"][ref][a], res["specificity_t2"][pname][a]
        supp[pname][a] = dict(
            post_mean_kappa_ratio=r0["median_post_mean_kappa"] / max(r1["median_post_mean_kappa"], 1e-9),
            map_kappa_ratio=r0["mean_map_kappa"] / max(r1["mean_map_kappa"], 1e-9),
            post_mean_kappa_ratio_t2=t0["median_post_mean_kappa"] / max(t1["median_post_mean_kappa"], 1e-9),
            fp_rate=r1["fp_rate_post_median_gt_45"], fp_rate_t2=t1["fp_rate_post_median_gt_45"])
res["suppression_vs_clinical_pgse"] = supp
res["runtime_s"] = time.time() - T0
C.dump("03_recovery.json", res)
np.savez(C.OUT / "03_recovery_draws.npz", **{k.replace("|", "__"): v for k, v in draws.items()})
print(f"[done] {res['runtime_s']:.0f} s", flush=True)
