"""P2: (a) cross-arm noise dependence of person-median K at fixed tissue; (b) conditioning on each voxel's true
geometry for selected cohorts; (c) per-geometry 60->70 rate contrast vs shell noise. Regenerates voxels with the
same seeds/rules as p1_cohort.py and checks the truth vector against out/p1_main_K.npz.
Writes out/p2_conditional.json."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "6"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "6"); os.environ.setdefault("MKL_NUM_THREADS", "6")
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import coh as C

MASTER, NP, NREP, NVOX, SIG = 20261216, 14, 7, 128, 0.06
arms = {n: C.Arm(n) for n in C.ARMS}
A1 = arms["A1"]
gvi = np.zeros(A1.G); glnV = np.zeros(A1.G); gvi[A1.gix] = A1.vi; glnV[A1.gix] = np.log(A1.V)
kgrid = np.unique(A1.k)
node_of = {(g, kk): i for i, (g, kk) in enumerate(zip(A1.gix, A1.k))}
LAWNUM = {f"L{i}": i for i in range(10)}


def person_centers(law, rng):  # identical to p1_cohort.py
    vp = np.full(NP, 0.70); lnVp = np.full(NP, np.log(2.0)); kp = np.full(NP, np.nan)
    eps = np.zeros(NP); dhi = np.zeros(NP)
    if law in ("L1", "L6"): vp = rng.uniform(0.55, 0.85, NP)
    if law == "L2": lnVp = np.log(2.0) + rng.uniform(-1, 1, NP)
    if law in ("L3", "L6"): kp = rng.uniform(45, 75, NP)
    if law == "L7":
        u = rng.uniform(0, 1, NP); kp = 45 + 30 * u; vp = 0.55 + 0.30 * np.clip(u + rng.normal(0, 0.1, NP), 0, 1)
    if law == "L4": eps = rng.normal(0, 0.01, NP)
    if law == "L5": dhi = rng.normal(0, 0.002, NP)
    return vp, lnVp, kp, eps, dhi


def draw_voxels(vp, lnVp, kp, n, rng):  # identical to p1_cohort.py
    vi = np.clip(rng.normal(vp, 0.06, n), 0.40, 0.99); lnV = rng.normal(lnVp, 0.5, n)
    d = ((gvi[None] - vi[:, None]) / 0.03) ** 2 + ((glnV[None] - lnV[:, None]) / 0.25) ** 2
    g = d.argmin(1)
    if np.isnan(kp):
        k = np.full(n, 60.0)
    else:
        kc = np.clip(rng.normal(kp, 8, n), 0, 130); k = kgrid[np.abs(kgrid[None] - kc[:, None]).argmin(1)]
    return np.array([node_of[(gg, kk)] for gg, kk in zip(g, k)])


def cohort(law, c):
    ss = np.random.SeedSequence([MASTER, LAWNUM[law], c])
    r_pop, r_rep, r_vox, _ = [np.random.default_rng(s) for s in ss.spawn(4)]
    rep = np.sort(r_rep.permutation(NP)[:NREP])
    vp, lnVp, kp, eps, dhi = person_centers(law, r_pop)
    vox = [draw_voxels(vp[i], lnVp[i], kp[i], NVOX, r_vox) for i in range(NP)]
    return vox, rep, eps, dhi


def noisy(nodes, arm, be, rng):
    S = arm.L[nodes] + rng.normal(0, 1, (len(nodes), 3)) * (SIG / np.sqrt(arm.ndir))[None]
    return S / (1 + be)[:, None]


out = {}
t0 = time.time()
Kmain = np.load(C.HERE / "out/p1_main_K.npz")
# consistency with p1
chk = []
for law in ("L1", "L3", "L6"):
    for c in (0, 1):
        vox, *_ = cohort(law, c)
        tr = np.array([np.median(A1.k[v]) for v in vox])
        chk.append(bool(np.array_equal(tr, Kmain[f"{law}_{c}_N0"][2 * NP + 2 * NREP: 3 * NP + 2 * NREP])))
out["truth_matches_p1"] = chk

# (a) cross-arm noise dependence: L0 cohort 0, 20 fresh visits, shared vs independent baseline
vox, rep, *_ = cohort("L0", 0)
for mode in ("shared_baseline", "independent_baseline", "no_baseline_error"):
    rng = np.random.default_rng(np.random.SeedSequence([MASTER, 900, {"shared_baseline": 0, "independent_baseline": 1, "no_baseline_error": 2}[mode]]))
    Ks = np.zeros((20, 2, NP))
    for r in range(20):
        for i in range(NP):
            be1 = rng.normal(0, SIG / np.sqrt(C.N_B0), NVOX) if mode != "no_baseline_error" else np.zeros(NVOX)
            be2 = be1 if mode == "shared_baseline" else (rng.normal(0, SIG / np.sqrt(C.N_B0), NVOX) if mode != "no_baseline_error" else np.zeros(NVOX))
            for a_, (an, arm) in enumerate(arms.items()):
                Ks[r, a_, i] = np.median(arm.fit(noisy(vox[i], arm, be1 if an == "A1" else be2, rng)))
    d = Ks - Ks.mean(0, keepdims=True)
    out[f"noise_{mode}"] = dict(corr_A1_A2_person_median=float(np.corrcoef(d[:, 0].ravel(), d[:, 1].ravel())[0, 1]),
                                sd_A1=float(d[:, 0].std()), sd_A2=float(d[:, 1].std()))
    print(mode, out[f"noise_{mode}"], f"{time.time() - t0:.0f}s", flush=True)

# (b) conditional on true geometry
for law in ("L1", "L2", "L3", "L6", "L7"):
    for c in (0, 1):
        vox, rep, *_ = cohort(law, c)
        truth = np.array([np.median(A1.k[v]) for v in vox])
        rng = np.random.default_rng(np.random.SeedSequence([MASTER, 950, LAWNUM[law], c]))
        res = {}
        for cond in ("N0", "N1"):
            Ku = {}; Kc = {}; W = {}
            be = [rng.normal(0, SIG / np.sqrt(C.N_B0), NVOX) if cond == "N1" else np.zeros(NVOX) for _ in range(NP)]
            for an, arm in arms.items():
                ku, kc, w = [], [], []
                for i in range(NP):
                    m = noisy(vox[i], arm, be[i], rng) if cond == "N1" else arm.L[vox[i]]
                    ku.append(np.median(arm.fit(m)))
                    mu, wid = arm.fit_conditional(m, arm.gix[vox[i]])
                    kc.append(np.median(mu)); w.append(np.median(wid))
                Ku[an], Kc[an], W[an] = np.array(ku), np.array(kc), np.array(w)
            res[cond] = dict(
                uncond_x_rs=C.spearman(Ku["A1"], Ku["A2"]), cond_x_rs=C.spearman(Kc["A1"], Kc["A2"]),
                **{f"{an}_uncond_sp_truth": C.spearman(Ku[an], truth) for an in arms},
                **{f"{an}_cond_sp_truth": C.spearman(Kc[an], truth) for an in arms},
                **{f"{an}_uncond_sd": float(Ku[an].std(ddof=1)) for an in arms},
                **{f"{an}_cond_sd": float(Kc[an].std(ddof=1)) for an in arms},
                **{f"{an}_cond_slope_vs_truth": float(np.polyfit(truth, Kc[an], 1)[0]) if truth.std() > 0 else None for an in arms},
                **{f"{an}_cond_median_K": float(np.median(Kc[an])) for an in arms},
                **{f"{an}_cond_width_median": float(np.median(W[an])) for an in arms},
                truth_sd=float(truth.std(ddof=1)))
        out[f"cond_{law}_{c}"] = res
        print(law, c, {k: round(v, 3) if isinstance(v, float) else v for k, v in res["N1"].items()}, f"{time.time() - t0:.0f}s", flush=True)

# (c) per-geometry rate contrast 60 -> 70 relative to shell noise (one shell-mean, one voxel)
for an, arm in arms.items():
    sd = SIG / np.sqrt(arm.ndir)
    cnr = []
    for g in range(arm.G):
        c = np.flatnonzero(arm.gix == g); kk = arm.k[c]
        s60, s70 = arm.L[c[kk == 60][0]], arm.L[c[kk == 70][0]]
        cnr.append(np.sqrt((((s70 - s60) / sd) ** 2).sum()))
    cnr = np.array(cnr)
    vi_g = np.zeros(arm.G); vi_g[arm.gix] = arm.vi
    out[f"contrast_{an}"] = dict(per_voxel_cnr_q=np.quantile(cnr, [0.1, 0.5, 0.9]).tolist(),
                                 per_128vox_cnr_median=float(np.median(cnr) * np.sqrt(NVOX)),
                                 sp_cnr_vi=C.spearman(cnr, vi_g),
                                 sigma_m_ratio_median=float(np.median(cnr) * sd.mean() / C.SIGMA_M))
out["wall_s"] = time.time() - t0
C.dump(out, C.HERE / "out/p2_conditional.json")
print("done", out["wall_s"])
