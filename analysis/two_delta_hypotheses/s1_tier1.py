"""Tier 1 engine: per-voxel joint posteriors and profile likelihoods for all seven protocols (A1, A2, A5).

For 14 part-real ses-01 subjects x 5 GM regions x N_VOX random voxels (seeded), recompute the abstract's joint posterior
(core.py; verified to reproduce the stored means to 1e-15) and, per voxel and protocol, store:
  A1  mean, SD, 5/50/95% quantiles of k_io, rho, V, v_i, S_V, k_io V^(2/3)/D0, V^(2/3)/k_io, k_io v_i; SD of log
      rho, log V, log(rho V) and log(rho/V); posterior mass within a factor of two of the MAP-entry value; boundary
      masses; eigen-decomposition of the posterior covariance of (log rho, log V, k_io) scaled by prior SDs.
  A5  SD/mean of rho and V conditional on k_io = the nine-shell posterior-mean k_io (nearest k_io node), and of k_io
      conditional on v_i = nine-shell posterior-mean v_i (+-0.01).
  A2  profile-likelihood identified sets: library entries with SSE - min SSE <= sigma_m^2 * {3.84, 7.81}; the span of
      each target over that set (log10 span for scale parameters), with no prior anywhere.
Writes outputs/tier1_voxels.npz (+ outputs/tier1_example_posteriors.npz for figures).
Run:  PYTHONUTF8=1 python analysis/two_delta_hypotheses/s1_tier1.py [--nvox 120]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import time

import numpy as np

import core as K

COORDS = ["kio", "rho", "V", "vi", "SV", "kV", "V23_k", "efflux"]
LOGC = {"rho", "V", "SV", "V23_k"}           # spans reported as log10(max/min)
STATS = []                                    # filled by stat_names()
CHI = {"95pt": 3.84, "95sim": 7.81}
CHUNK = 150


def stat_names():
    s = []
    for c in COORDS:
        s += [f"{c}_mean", f"{c}_sd", f"{c}_q05", f"{c}_q50", f"{c}_q95", f"{c}_mass2", f"{c}_map"]
    s += ["sdlog_rho", "sdlog_V", "sdlog_sum", "sdlog_diff", "corr_logrho_logV"]
    s += ["eig_small", "eig_mid", "eig_large", "cos_tight_vs_hyperbola_normal", "cos_loose_vs_hyperbola", "cos_loose_vs_kio"]
    s += ["bm_vi_lo", "bm_vi_hi", "bm_kio_lo", "bm_kio_hi", "bm_rho_lo", "bm_rho_hi", "bm_V_lo", "bm_V_hi"]
    s += ["cond_rho_relsd", "cond_V_relsd", "cond_rho_sdlog", "cond_V_sdlog", "cond_kio_relsd_given_vi", "cond_mass"]
    for t in CHI:
        s += [f"pl_{t}_n"] + [f"pl_{t}_{c}_span" for c in COORDS] + [f"pl_{t}_{c}_lo" for c in COORDS] + \
             [f"pl_{t}_{c}_hi" for c in COORDS] + [f"pl_{t}_has_kio0"]
    s += ["min_sse", "n_eff"]
    return s


def prior_scales(q, P):
    w = q / q.sum()
    sd = lambda x: float(np.sqrt(w @ (x - w @ x) ** 2))
    return dict(logrho=sd(P["logrho"]), logV=sd(P["logV"]), kio=sd(P["kio"]),
                sum=sd(P["logrho"] + P["logV"]), diff=sd(P["logrho"] - P["logV"]))


def voxel_stats(m, L, q, P, ps, cond_k=None, cond_vi=None):
    S = K.sse(m, L)
    W = K.weights_from_sse(S, q)
    n = len(m)
    out = {}
    imap = np.argmax(W, 1)
    for c in COORDS:
        x = P[c]
        xf = np.where(np.isfinite(x), x, np.nan)
        if c == "V23_k":        # infinite at k_io = 0: summarise on finite entries only for moments
            xm = np.where(np.isfinite(x), x, 0.0)
            mean, sd = K.wmoments(W, xm)
        else:
            mean, sd = K.wmoments(W, x)
        qq = K.wquantiles(W, np.where(np.isfinite(x), x, 1e300), [0.05, 0.5, 0.95])
        mode = x[imap]
        lo, hi = mode / 2, mode * 2
        inr = (x[None, :] >= lo[:, None]) & (x[None, :] <= hi[:, None])
        out[f"{c}_mean"], out[f"{c}_sd"] = mean, sd
        out[f"{c}_q05"], out[f"{c}_q50"], out[f"{c}_q95"] = qq[:, 0], qq[:, 1], qq[:, 2]
        out[f"{c}_mass2"] = (W * inr).sum(1)
        out[f"{c}_map"] = mode
    lr, lv = P["logrho"], P["logV"]
    for name, x in (("sdlog_rho", lr), ("sdlog_V", lv), ("sdlog_sum", lr + lv), ("sdlog_diff", lr - lv)):
        out[name] = K.wmoments(W, x)[1]
    # scaled covariance in (log rho, log V, k_io)
    X = np.stack([lr / ps["logrho"], lv / ps["logV"], P["kio"] / ps["kio"]], 1)
    mu = W @ X
    E2 = np.empty((n, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            E2[:, i, j] = E2[:, j, i] = W @ (X[:, i] * X[:, j])
    cov = E2 - mu[:, :, None] * mu[:, None, :]
    out["corr_logrho_logV"] = cov[:, 0, 1] / np.sqrt(cov[:, 0, 0] * cov[:, 1, 1])
    ev, evec = np.linalg.eigh(cov)
    ev = np.sqrt(np.clip(ev, 0, None))
    out["eig_small"], out["eig_mid"], out["eig_large"] = ev[:, 0], ev[:, 1], ev[:, 2]
    nrm = np.array([ps["logrho"], ps["logV"], 0.0]); nrm /= np.linalg.norm(nrm)
    tang = np.array([ps["logrho"], -ps["logV"], 0.0]); tang /= np.linalg.norm(tang)
    out["cos_tight_vs_hyperbola_normal"] = np.abs(evec[:, :, 0] @ nrm)
    out["cos_loose_vs_hyperbola"] = np.abs(evec[:, :, 2] @ tang)
    out["cos_loose_vs_kio"] = np.abs(evec[:, 2, 2])
    # boundary masses
    vi, kio, rho, V = P["vi"], P["kio"], P["rho"], P["V"]
    for name, sel in (("bm_vi_lo", vi < 0.42), ("bm_vi_hi", vi > 0.97), ("bm_kio_lo", kio <= 1.0),
                      ("bm_kio_hi", kio >= 125.0), ("bm_rho_lo", rho < 0.0125), ("bm_rho_hi", rho > 8.0),
                      ("bm_V_lo", V < 0.05), ("bm_V_hi", V > 80.0)):
        out[name] = W[:, sel].sum(1)
    # A5 conditionals
    if cond_k is not None:
        nodes = np.unique(kio)
        knode = nodes[np.argmin(np.abs(nodes[None, :] - cond_k[:, None]), 1)]
        sl = kio[None, :] == knode[:, None]
        Wc = W * sl
        out["cond_mass"] = Wc.sum(1)
        Wc = Wc / np.maximum(Wc.sum(1, keepdims=True), 1e-300)
        for c in ("rho", "V"):
            mu_, sd_ = K.wmoments(Wc, P[c])
            out[f"cond_{c}_relsd"] = sd_ / mu_
            out[f"cond_{c}_sdlog"] = K.wmoments(Wc, P["log" + c])[1]
        slv = np.abs(vi[None, :] - cond_vi[:, None]) <= 0.01
        Wv = W * slv
        Wv = Wv / np.maximum(Wv.sum(1, keepdims=True), 1e-300)
        mu_, sd_ = K.wmoments(Wv, kio)
        out["cond_kio_relsd_given_vi"] = sd_ / mu_
    else:
        for k in ("cond_rho_relsd", "cond_V_relsd", "cond_rho_sdlog", "cond_V_sdlog", "cond_kio_relsd_given_vi", "cond_mass"):
            out[k] = np.full(n, np.nan)
    # A2 profile likelihood identified sets (no prior)
    smin = S.min(1)
    out["min_sse"] = smin
    for t, chi in CHI.items():
        inset = S - smin[:, None] <= chi * K.SIGMA_M ** 2
        out[f"pl_{t}_n"] = inset.sum(1)
        out[f"pl_{t}_has_kio0"] = (inset & (kio[None, :] == 0)).any(1).astype(float)
        for c in COORDS:
            x = P[c]
            xx = np.where(np.isfinite(x), x, np.nan)
            lo = np.nanmin(np.where(inset, xx[None, :], np.nan), 1)
            hi = np.nanmax(np.where(inset, xx[None, :], np.nan), 1)
            if c == "V23_k":
                hi = np.where((inset & ~np.isfinite(x)[None, :]).any(1), np.inf, hi)
            out[f"pl_{t}_{c}_lo"], out[f"pl_{t}_{c}_hi"] = lo, hi
            out[f"pl_{t}_{c}_span"] = np.log10(hi / lo) if c in LOGC else hi - lo
    out["n_eff"] = 1.0 / (W ** 2).sum(1)
    return np.stack([out[s] for s in STATS], 1).astype(np.float64), W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nvox", type=int, default=120)
    ap.add_argument("--subs", nargs="*", default=K.SUBS)
    a = ap.parse_args()
    STATS.extend(stat_names())
    cand = {arm: K.candidates(arm) for arm in K.ARMS}
    ps = prior_scales(cand["A8_all"][1], cand["A8_all"][2])
    print("prior SDs:", ps, flush=True)
    rows_meta, data = [], []
    examples = {}
    t0 = time.time()
    for sub in a.subs:
        vox = K.sample_voxels(sub, "ses-01", a.nvox)
        ras = np.concatenate([vox[r] for r in K.GM])
        reg = np.concatenate([np.full(len(vox[r]), i) for i, r in enumerate(K.GM)])
        meas = {}
        for arm in K.ARMS:
            with contextlib.redirect_stdout(io.StringIO()):
                meas[arm], trip = K.measured_for(sub, "ses-01", arm, ras)
            assert trip == cand[arm][3], (sub, arm)
        block = np.empty((len(ras), len(K.ARMS), len(STATS)))
        # nine-shell reference first (needed for the A5 conditionals)
        order = ["A8_all"] + [x for x in K.ARMS if x != "A8_all"]
        ref_k, ref_vi = None, None
        for arm in order:
            L, q, P, _ = cand[arm]
            j = K.ARMS.index(arm)
            for s in range(0, len(ras), CHUNK):
                sl = slice(s, s + CHUNK)
                ck = None if arm == "A8_all" else ref_k[sl]
                cv = None if arm == "A8_all" else ref_vi[sl]
                st, W = voxel_stats(meas[arm][sl], L, q, P, ps, ck, cv)
                block[sl, j] = st
                if sub == "sub-002" and s == 0:
                    examples[arm] = W[[0]].astype(np.float32)
            if arm == "A8_all":
                ref_k = block[:, j, STATS.index("kio_mean")].copy()
                ref_vi = block[:, j, STATS.index("vi_mean")].copy()
        if sub == "sub-002":
            examples.update({f"P_{k}": v for k, v in cand["A8_all"][2].items()})
            examples["q"] = cand["A8_all"][1]
            examples["meas"] = np.concatenate([meas[arm][[0]] for arm in K.ARMS], 1)
        data.append(block)
        rows_meta.append(np.c_[np.full(len(ras), int(sub[-3:])), reg, ras])
        print(f"{sub}: {len(ras)} voxels, {time.time() - t0:.0f} s", flush=True)
        np.savez_compressed(K.OUT / "tier1_voxels.npz", data=np.concatenate(data), meta=np.concatenate(rows_meta),
                            stats=np.array(STATS), arms=np.array(K.ARMS), regions=np.array(K.GM),
                            prior_scales=np.array([ps[k] for k in ("logrho", "logV", "kio", "sum", "diff")]))
    np.savez_compressed(K.OUT / "tier1_example_posteriors.npz", **examples)


if __name__ == "__main__":
    main()
