"""P0: verify library metadata/columns/support/weights, shortcut vs direct V0 and vs madi candidate builder,
noiseless node recovery, gain cancellation, timing. Writes out/p0_verify.json."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "6"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "6"); os.environ.setdefault("MKL_NUM_THREADS", "6")
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import coh as C

res = {}
z = np.load(C.LIB, allow_pickle=False)
res["b_values"] = z["b_values"].tolist(); res["pair_Deltas"] = z["pair_Deltas"].tolist(); res["pair_deltas"] = z["pair_deltas"].tolist()
res["schema"] = str(z["library_schema"]); res["n_entries"] = int(len(z["kios"]))
arms = {a: C.Arm(a) for a in C.ARMS}
for a, A in arms.items():
    r = dict(cols=A.cols, n_cand=len(A.k), G=int(A.G), nk_per_g=np.bincount(A.gix).tolist()[:3],
             b0_min=float(A.b0vals.min()), b0_max=float(A.b0vals.max()),
             vi_range=[float(A.vi.min()), float(A.vi.max())],
             vi_recompute_maxabs=float(np.abs(A.rho * A.V * 1e-6 - A.vi).max()),
             q_pos=bool((A.q > 0).all()), k_unique=np.unique(A.k).round(6).tolist()[:5] + ["..."] + np.unique(A.k).round(6).tolist()[-3:],
             n_k_unique=int(len(np.unique(A.k))),
             L_range=[float(A.L.min()), float(A.L.max())],
             V_range=[float(A.V.min()), float(A.V.max())], rho_range=[float(A.rho.min()), float(A.rho.max())])
    # weight expression rho*V*dlogrho*dlogV*dkio -> q / (rho*V) should depend only on k spacing
    qn = A.q / (A.rho * A.V)
    r["q_over_rhoV_relspread_by_k"] = float(np.nanmax([np.ptp(qn[A.k == kk]) / qn[A.k == kk].mean() for kk in np.unique(A.k)[:5]]))
    # madi candidate builder equivalence
    from madi.library import load_library, load_library_meta
    from madi.fitters import prepare_bayes_candidates
    lib, meta = load_library(str(C.LIB)), load_library_meta(str(C.LIB))
    D, bs, _ = C.ARMS[a]
    L, kk, rr, VV, qq = prepare_bayes_candidates(lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"],
                                                 n_b=meta["n_b"], fit_triples=[(8.0, D, b) for b in bs], vi_min=0.40,
                                                 vi_max=0.99, rho_max=None, include_free_water=False)
    r["madi_match"] = bool(np.array_equal(np.asarray(L, float), A.L) and np.array_equal(np.asarray(kk, float), A.k)
                           and np.array_equal(np.asarray(qq, float), A.q))
    # noiseless node recovery, direct vs shortcut, gain cancellation
    rng = np.random.default_rng(1)
    pick = rng.choice(len(A.k), 300, replace=False)
    m0 = A.L[pick]
    Kf = A.fit(m0); Kd = A.fit_direct(m0[:60])
    r["shortcut_vs_direct_maxabs"] = float(np.abs(Kf[:60] - Kd).max())
    r["noiseless_node_abs_err_median"] = float(np.median(np.abs(Kf - A.k[pick])))
    r["noiseless_node_abs_err_p90"] = float(np.quantile(np.abs(Kf - A.k[pick]), 0.9))
    # zero-error self-recovery with a much smaller sigma (sanity that the posterior concentrates on the node)
    s_old = C.SIGMA_M; C.SIGMA_M = 1e-5
    r["sigma1e-5_node_exact_frac"] = float(np.mean(np.abs(A.fit(m0) - A.k[pick]) < 1e-6)); C.SIGMA_M = s_old
    # equal numerator/denominator gain: (g*S)/(g*S0)=S/S0 -> identical normalized vector
    g = 1.37; Sraw, S0 = 1000 * m0, 1000.0
    r["gain_cancel_maxabs"] = float(np.abs(A.fit((g * Sraw) / (g * S0)) - Kf).max())
    # timing
    t = time.time(); A.fit(np.tile(m0, (34, 1))[:10000]); r["fit_s_per_10k_vox"] = time.time() - t
    res[a] = r
# shared nodes across arms (same candidate set and order)?
res["arms_same_nodes"] = bool(np.array_equal(arms["A1"].idx, arms["A2"].idx))
C.dump(res, C.HERE / "out/p0_verify.json")
print(__import__("json").dumps(res, indent=1, default=float))
