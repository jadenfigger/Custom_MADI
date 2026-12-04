"""Stage 2.1: audit the Sol archive, explicit-3D vs boundary-hit, noise floor per PC, surrogate + Jacobian checks.

python -m analysis.neuropil_waveform_pilot.stage2.01_validate_and_surrogate   (run via runpy; see README in report)
Writes outputs/stage2/01_validation.json, surrogate.pkl, cv_predictions.npz.
"""
import json
import math
import time

import numpy as np

from analysis.neuropil_waveform_pilot.stage2 import common as C

T0 = time.time()
d = C.load_merged()
cols = C.load_columns()
NC = len(cols)
fam = np.array([c["family"] for c in cols])
FAMS = ["PGSE_Connectome", "PGSE_Clinical80", "BTensor_Clinical80", "FEXI_DDE_Clinical80"]
te = np.array([c["te_eff"] if np.isfinite(c["te_eff"]) else 70.0 for c in cols])
SIG = np.array([C.sigma_vol(t, c["t_m_eff"], c["stim"]) for t, c in zip(te, cols)])  # per-volume sd, SNR 50
qc = json.loads(C.QC.read_text())
res = {}

# ---------------------------------------------------------------- A. audit
fl = {k: v for k, v in d.items() if isinstance(v, np.ndarray) and v.dtype.kind == "f"}
th = d["theta"]
k_struct = np.stack([th[:, 0] * th[:, 1] == 0, th[:, 0] * (1 - th[:, 1]) == 0], 1)
nonfinite = {k: int((~np.isfinite(v)).sum()) for k, v in fl.items() if k != "k_real"}
nonfinite["k_real_non_structural"] = int((~np.isfinite(d["k_real"]) & ~k_struct).sum())
# equilibrium occupancy vs theta-implied fractions with the exact binomial SE (b=0, independent walkers)
N_W = d["S_ens"].shape[1] * 12500
tgt = np.stack([1 - th[:, 0], th[:, 0] * th[:, 1], th[:, 0] * (1 - th[:, 1])], 1)[:, :, None]
se_b = np.sqrt(tgt * (1 - tgt) / N_W)
dev = d["occ_mean"].astype(float) - tgt
live = np.broadcast_to(se_b > 0, dev.shape)
zb = np.where(live, dev / np.where(se_b > 0, se_b, 1), 0.0)
drift = np.array([np.polyfit(np.arange(dev.shape[2]) * 10.0, dev[i].T, 1)[0] for i in range(dev.shape[0])])  # (n,3)/ms
from scipy.stats import norm
zc = float(norm.ppf(1 - 0.05 / (2 * 105)))
res["audit"] = dict(
    n_points=int(th.shape[0]), qc_status=qc["status"], nonfinite=nonfinite,
    k_real_structural_nan=int((np.isnan(d["k_real"]) & k_struct).sum()),
    equilibrium_binomial=dict(max_abs_z=float(np.abs(zb).max()), median_point_max_abs_z=float(np.median(np.abs(zb).max((1, 2)))),
                              n_points_over_bonferroni=int((np.abs(zb).max((1, 2)) > zc).sum()), bonferroni_z=zc,
                              frac_values_over_2p5=float((np.abs(zb)[live] > 2.5).mean()),
                              max_abs_drift_per_100ms=float(np.abs(drift).max() * 100),
                              median_abs_drift_per_100ms=float(np.median(np.abs(drift)) * 100)),
    mc_se=dict(median=float(np.median(d["S_se"][:, 1:])), p95=float(np.percentile(d["S_se"][:, 1:], 95)),
               max=float(d["S_se"][:, 1:].max()),
               median_in_sigma_vol=float(np.median(d["S_se"][:, 1:] / SIG[1:])),
               p95_in_sigma_vol=float(np.percentile(d["S_se"][:, 1:] / SIG[1:], 95)),
               per_family={f: float(np.median(d["S_se"][:, fam == f])) for f in FAMS}),
    score=dict(qc_max_score_absz=qc["score_check"]["max_score_absz"],
               kappa0_points=int((th[:, 3] == 0).sum()),
               max_score_absz_kappa_pos=float(d["score_absz_max"][th[:, 3] > 0].max()),
               note="likelihood-ratio dS/dkappa is undefined at kappa = 0 (paths with an exchange have zero "
                    "probability there and are never sampled); kappa = 0 points are excluded from score checks"),
    replicate_qc=qc["replicates"], reference_match=qc.get("reference_match"),
    runtime_gpu_hours=float(sum(qc["runtimes"]["per_shard_total_s"].values()) / 3600),
    gpus=sorted({s.get("gpu_name") for s in qc["shards"]}))
print("[audit]", json.dumps(res["audit"]["equilibrium_binomial"]), flush=True)

# ---------------------------------------------------------------- B. explicit-3D vs boundary-hit twin
x3 = []
for k in range(d["x3d_S_mean"].shape[0]):
    dS = d["x3d_S_mean"][k] - d["twin_S_mean"][k]
    se = np.sqrt(d["x3d_S_se"][k].astype(float) ** 2 + d["twin_S_se"][k].astype(float) ** 2)
    rec = dict(x3d_id=int(d["x3d_id"][k]), theta_realised=d["x3d_theta_realised"][k],
               max_abs_dS=float(np.abs(dS[1:]).max()), mean_dS=float(dS[1:].mean()),
               max_abs_dS_over_sigma_vol=float((np.abs(dS) / SIG)[1:].max()),
               mean_abs_dS_over_sigma_vol=float((np.abs(dS) / SIG)[1:].mean()),
               frac_mc_z_gt_3=float((np.abs(dS[1:]) / se[1:] > 3).mean()))
    for f in FAMS:
        m = fam == f
        rec[f] = dict(mean_dS=float(dS[m].mean()), max_abs_dS=float(np.abs(dS[m]).max()),
                      mean_abs_dS_over_sigma_vol=float((np.abs(dS) / SIG)[m].mean()))
    x3.append(rec)
res["explicit3d_vs_bh"] = dict(
    per_entry=x3,
    summary={f: dict(median_mean_abs_dS_over_sigma_vol=float(np.median([r[f]["mean_abs_dS_over_sigma_vol"] for r in x3])),
                     max_abs_dS=float(max(r[f]["max_abs_dS"] for r in x3)),
                     median_mean_dS=float(np.median([r[f]["mean_dS"] for r in x3])))
             for f in FAMS},
    overall_max_abs_dS_over_sigma_vol=float(max(r["max_abs_dS_over_sigma_vol"] for r in x3)),
    overall_median_mean_abs_dS_over_sigma_vol=float(np.median([r["mean_abs_dS_over_sigma_vol"] for r in x3])))
print("[x3d]", json.dumps(res["explicit3d_vs_bh"]["summary"]), flush=True)

# ---------------------------------------------------------------- C. noise-whitened PCA, noise per PC, rank
TR = np.arange(C.N_SOBOL)
S = d["S_mean"][TR, 1:]
cov = C.pooled_mc_cov(d["S_ens"][:, :, 1:], TR)
Wm, Winv, wev = C.whitening(cov)
mu = S.mean(0)
X = (S - mu) @ Wm
U, sv, Vt = np.linalg.svd(X, full_matrices=False)
V = Vt.T
lam = sv ** 2 / (len(TR) - 1)
P = Wm @ V  # signal -> component


def ens_noise_var(points):
    acc = np.zeros(V.shape[1])
    for i in points:
        E = d["S_ens"][i, :, 1:].astype(float)
        Ec = (E - E.mean(0)) @ P
        acc += (Ec ** 2).sum(0) / (E.shape[0] - 1) / E.shape[0]
    return acc / len(points)


nu_ens = ens_noise_var(TR)
rp = d["rep_point_id"]
Dr = (d["S_mean"][rp, 1:] - d["rep_S_mean"][:, 1:]) / math.sqrt(2.0)
nu_rep = ((Dr @ P) ** 2).mean(0)
nu_ens_at_rep = ens_noise_var(rp)
snr_pc = (lam - nu_ens) / nu_ens
RANK = int(np.argmax(snr_pc < 1.0))  # PCs whose across-theta signal variance >= MC noise variance
trunc = {}
for r in (10, 15, 20, 25, 30, RANK, 40, 50):
    Xr = (U[:, :r] * sv[:r]) @ Vt[:r]
    z = np.abs((X - Xr) @ Winv) / SIG[1:]
    trunc[str(r)] = dict(median=float(np.median(z)), p95=float(np.percentile(z, 95)), max=float(z.max()))
res["pca_noise"] = dict(
    whitening="pooled MC covariance of the point mean (16 ensembles) over the 1024 Sobol points; eigenvalue floor 1e-6",
    lambda_first_60=lam[:60], nu_ensemble_first_60=nu_ens[:60], nu_replicate_first_60=nu_rep[:60],
    nu_ensemble_at_replicate_points_first_60=nu_ens_at_rep[:60],
    replicate_over_ensemble_ratio_mean_first_rank=float(np.mean(nu_rep[:RANK] / nu_ens_at_rep[:RANK])),
    replicate_over_ensemble_ratio_mean_all=float(np.mean(nu_rep / nu_ens_at_rep)),
    rank_rule="number of leading PCs with (lambda - nu_ens)/nu_ens >= 1 (signal variance >= MC noise variance)",
    rank=RANK, truncation_residual_in_sigma_vol=trunc)
print(f"[pca] rank {RANK}; truncation {trunc[str(RANK)]}", flush=True)

# ---------------------------------------------------------------- D. GP surrogate + 5-fold CV
xt = C.to_unit(d["theta"][TR])
Y = X @ V[:, :RANK]  # component scores
t = time.time()
gp, kernels = C.fit_gps(xt, Y, n_restarts=1)
res_fit_s = time.time() - t
sur = C.Surrogate(mu, Wm, Winv, V, gp, np.ascontiguousarray(xt), RANK,
                  dict(n_train=len(TR), fit_seconds=res_fit_s))
sur.save(C.OUT / "surrogate.pkl")
print(f"[gp] fitted {RANK} GPs in {res_fit_s:.0f} s", flush=True)

rng = np.random.default_rng(20261204)
fold = rng.permutation(len(TR)) % 5
S_cv = np.zeros_like(d["S_mean"][TR])
for f in range(5):
    tr, te_ = TR[fold != f], TR[fold == f]
    Xf_mu = d["S_mean"][tr, 1:].mean(0)
    Yf = (d["S_mean"][tr, 1:] - Xf_mu) @ Wm @ V[:, :RANK]
    gpf, _ = C.fit_gps(xt[fold != f], Yf, kernels=kernels)  # hyperparameters from the full fit, weights refit
    sf = C.Surrogate(Xf_mu, Wm, Winv, V, gpf, np.ascontiguousarray(xt[fold != f]), RANK, {})
    S_cv[te_] = sf.predict(d["theta"][te_])
dcv = (S_cv - d["S_mean"][TR])[:, 1:]
zcv = np.abs(dcv) / SIG[1:]
mc_in_sig = d["S_se"][TR, 1:] / SIG[1:]
cv = dict(median_abs_dS=float(np.median(np.abs(dcv))), p95_abs_dS=float(np.percentile(np.abs(dcv), 95)),
          max_abs_dS=float(np.abs(dcv).max()),
          median_abs_dS_over_sigma_vol=float(np.median(zcv)), p95_abs_dS_over_sigma_vol=float(np.percentile(zcv, 95)),
          max_abs_dS_over_sigma_vol=float(zcv.max()),
          mc_se_over_sigma_vol_median=float(np.median(mc_in_sig)),
          z_vs_mc_se_median=float(np.median(np.abs(dcv) / d["S_se"][TR, 1:])),
          per_family={f: dict(median=float(np.median(zcv[:, (fam == f)[1:]])),
                              p95=float(np.percentile(zcv[:, (fam == f)[1:]], 95))) for f in FAMS},
          note="5-fold CV on the 1024 Sobol points; GP hyperparameters from the full fit, weights refit per fold; "
               "|dS| in units of the per-volume clinical noise sd at SNR_b0 50 (T2 75 ms, stimulated-echo factor)")
res["surrogate_cv"] = cv
print("[cv]", json.dumps({k: v for k, v in cv.items() if k != "per_family"}), flush=True)

# held-out benchmarks inside the prior box
BM = np.array([i for i in range(C.N_SOBOL, th.shape[0])
               if np.all(th[i] >= C.LO - 1e-12) and np.all(th[i] <= C.HI + 1e-12)])
Sb = sur.predict(th[BM])
zb_ = np.abs(Sb - d["S_mean"][BM])[:, 1:] / SIG[1:]
res["surrogate_benchmarks"] = dict(
    n=int(len(BM)), excluded=[str(d["label"][i]) for i in range(C.N_SOBOL, th.shape[0]) if i not in set(BM)],
    median_abs_dS_over_sigma_vol=float(np.median(zb_)), p95_abs_dS_over_sigma_vol=float(np.percentile(zb_, 95)),
    max_abs_dS_over_sigma_vol=float(zb_.max()),
    per_label={str(d["label"][i]): float(np.percentile(zb_[j], 95)) for j, i in enumerate(BM)})
print("[benchmarks]", res["surrogate_benchmarks"]["median_abs_dS_over_sigma_vol"],
      res["surrogate_benchmarks"]["p95_abs_dS_over_sigma_vol"], flush=True)

# ---------------------------------------------------------------- E. Jacobian checks
# (i) analytic vs central finite difference of the surrogate itself
xs = rng.uniform(0.05, 0.95, (200, 5))
ths = C.LO + xs * C.SPAN
_, Ja = sur.predict(ths, jac=True)
Jf = np.zeros_like(Ja)
for k in range(5):
    h = 1e-5 * C.SPAN[k]
    tp, tm = ths.copy(), ths.copy()
    tp[:, k] += h
    tm[:, k] -= h
    Jf[:, :, k] = (sur.predict(tp) - sur.predict(tm)) / (2 * h)
scale = np.abs(Jf).max(axis=1, keepdims=True) + 1e-12
jac_fd = dict(max_rel_err=float((np.abs(Ja - Jf) / scale).max()), per_param_max_rel_err=list(
    (np.abs(Ja - Jf) / scale).max(axis=(0, 1))))
# (ii) surrogate dS/dkappa vs likelihood-ratio score (MC) at Sobol points with kappa > 0
kp = TR[th[TR, 3] > 0.002]
_, Jk = sur.predict(th[kp], jac=True)
Jk = Jk[:, :, 3]
sc, scs = d["dSdk_mean"][kp].astype(float), d["dSdk_se"][kp].astype(float)
ok = scs[:, 1:] > 0
zs = ((Jk - sc)[:, 1:] / np.where(ok, scs[:, 1:], 1))[ok]
# Fisher-information check for kappa: sum_j (dS/dk / sigma)^2, score version bias-corrected by its MC variance
F_sur = ((Jk[:, 1:] / SIG[1:]) ** 2).sum(1)
F_sc = ((sc[:, 1:] / SIG[1:]) ** 2 - (scs[:, 1:] / SIG[1:]) ** 2).sum(1)
score_chk = dict(n_points=int(len(kp)), median_abs_z=float(np.median(np.abs(zs))), mean_z=float(np.mean(zs)),
                 frac_abs_z_gt_3=float(np.mean(np.abs(zs) > 3)), p99_abs_z=float(np.percentile(np.abs(zs), 99)),
                 median_score_se=float(np.median(scs[:, 1:])),
                 fisher_kappa_ratio_median=float(np.median(F_sur / np.maximum(F_sc, 1e-12))),
                 fisher_kappa_ratio_iqr=[float(np.percentile(F_sur / np.maximum(F_sc, 1e-12), q)) for q in (25, 75)],
                 per_family={f: dict(median_abs_z=float(np.median(np.abs(((Jk - sc) / np.maximum(scs, 1e-12))[:, fam == f]))),
                                     mean_z=float(np.mean(((Jk - sc) / np.maximum(scs, 1e-12))[:, fam == f])))
                             for f in FAMS},
                 note="z = (dS_hat/dkappa - score estimate) / score MC SE (sigma_m), Sobol points with kappa > 0.002")
# (iii) CRN stencil: FD vs score and vs surrogate
st_rows = []
for j, pid in enumerate(d["sten_point_id"]):
    dk = float(d["sten_dkappa"][j])
    fd_e = (d["sten_S_plus_ens"][j] - d["sten_S_minus_ens"][j]) / (2 * dk)
    fd, fds = fd_e.mean(0), fd_e.std(0, ddof=1) / math.sqrt(fd_e.shape[0])
    _, Js = sur.predict(th[pid][None], jac=True)
    js = Js[0, :, 3]
    s_, ss_ = d["dSdk_mean"][pid].astype(float), d["dSdk_se"][pid].astype(float)
    m = fds[1:] > 0
    z_sc = ((s_ - fd)[1:] / np.sqrt(ss_ ** 2 + fds ** 2)[1:])[m]
    z_su = ((js - fd)[1:] / fds[1:])[m]
    st_rows.append(dict(point_id=int(pid), theta=th[pid], score_vs_fd_max_abs_z=float(np.abs(z_sc).max()),
                        score_vs_fd_median_abs_z=float(np.median(np.abs(z_sc))),
                        surrogate_vs_fd_median_abs_z=float(np.median(np.abs(z_su))),
                        surrogate_vs_fd_frac_gt_3=float(np.mean(np.abs(z_su) > 3)),
                        mean_z_score=float(z_sc.mean()), mean_z_surrogate=float(z_su.mean())))
allz_sc = np.array([r["score_vs_fd_median_abs_z"] for r in st_rows])
res["jacobian"] = dict(
    surrogate_vs_own_fd=jac_fd, surrogate_vs_score=score_chk,
    crn_stencil=dict(per_point=st_rows, n=len(st_rows),
                     score_vs_fd_median_of_median_abs_z=float(np.median(allz_sc)),
                     score_vs_fd_max_abs_z=float(max(r["score_vs_fd_max_abs_z"] for r in st_rows)),
                     surrogate_vs_fd_median_of_median_abs_z=float(np.median([r["surrogate_vs_fd_median_abs_z"] for r in st_rows])),
                     note="z in MC sigma units: score vs FD uses both SEs; surrogate vs FD uses the FD SE"))
print("[jacobian]", json.dumps(jac_fd), json.dumps({k: v for k, v in score_chk.items() if k != 'per_family'}), flush=True)

np.savez(C.OUT / "cv_predictions.npz", S_cv=S_cv, S_mc=d["S_mean"][TR], S_se=d["S_se"][TR], sigma_vol=SIG,
         lam=lam, nu_ens=nu_ens, nu_rep=nu_rep, nu_ens_at_rep=nu_ens_at_rep, rank=RANK,
         bench_idx=BM, S_bench=Sb, kp=kp, Jk=Jk, score=sc, score_se=scs)
res["runtime_s"] = time.time() - T0
C.dump("01_validation.json", res)
print(f"[done] {res['runtime_s']:.0f} s", flush=True)
