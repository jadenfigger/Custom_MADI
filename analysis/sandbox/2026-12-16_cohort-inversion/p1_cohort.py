"""P1: synthetic cohorts x laws x visit conditions through V0 (original grid).
Usage: python p1_cohort.py --laws L0,L1,... --conds N0,N1,N2,N3 --cohorts 8 --nvox 128 --tag main
Writes out/p1_<tag>.csv (one row per law/cohort/condition) and out/p1_<tag>_K.npz (local only, never committed)."""
import argparse, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "6"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "6"); os.environ.setdefault("MKL_NUM_THREADS", "6")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import coh as C

ap = argparse.ArgumentParser()
ap.add_argument("--laws", default="L0,L1,L2,L3,L4,L5,L6")
ap.add_argument("--conds", default="N0,N1,N2,N3")
ap.add_argument("--cohorts", type=int, default=8)
ap.add_argument("--cohort0", type=int, default=0)
ap.add_argument("--nvox", type=int, default=128)
ap.add_argument("--sigvol", type=float, default=0.06)
ap.add_argument("--lib", default="orig")
ap.add_argument("--tag", default="main")
ap.add_argument("--vcenter", type=float, default=2.0)  # pL; base/size-law cell-volume centre
a = ap.parse_args()

MASTER = 20261216
NP, NREP = 14, 7
lib = C.LIB if a.lib == "orig" else C.LIB2X
gen = {n: C.Arm(n, C.LIB) for n in C.ARMS}               # generation always on ORIGINAL nodes
arms = gen if a.lib == "orig" else {n: C.Arm(n, lib) for n in C.ARMS}   # fitting library
A1 = gen["A1"]
gvi = np.zeros(A1.G); glnV = np.zeros(A1.G)
gvi[A1.gix] = A1.vi; glnV[A1.gix] = np.log(A1.V)
kgrid = np.unique(A1.k)
node_of = {(g, kk): i for i, (g, kk) in enumerate(zip(A1.gix, A1.k))}
LAWNUM = {f"L{i}": i for i in range(10)}; CONDNUM = {"N0": 0, "N1": 1, "N2": 2, "N3": 3}


def person_centers(law, rng):
    vp = np.full(NP, 0.70); lnVp = np.full(NP, np.log(a.vcenter)); kp = np.full(NP, np.nan)
    eps = np.zeros(NP); dhi = np.zeros(NP)
    if law in ("L1", "L6"): vp = rng.uniform(0.55, 0.85, NP)
    if law == "L2": lnVp = np.log(a.vcenter) + rng.uniform(-1, 1, NP)
    if law in ("L3", "L6"): kp = rng.uniform(45, 75, NP)
    if law == "L7":  # stress: rate and packing strongly correlated (labelled stress case)
        u = rng.uniform(0, 1, NP); kp = 45 + 30 * u; vp = 0.55 + 0.30 * np.clip(u + rng.normal(0, 0.1, NP), 0, 1)
    if law == "L4": eps = rng.normal(0, 0.01, NP)
    if law == "L5": dhi = rng.normal(0, 0.002, NP)
    return vp, lnVp, kp, eps, dhi


def draw_voxels(vp, lnVp, kp, n, rng):
    vi = np.clip(rng.normal(vp, 0.06, n), 0.40, 0.99); lnV = rng.normal(lnVp, 0.5, n)
    d = ((gvi[None] - vi[:, None]) / 0.03) ** 2 + ((glnV[None] - lnV[:, None]) / 0.25) ** 2
    g = d.argmin(1)
    if np.isnan(kp):
        k = np.full(n, 60.0)
    else:
        kc = np.clip(rng.normal(kp, 8, n), 0, 130); k = kgrid[np.abs(kgrid[None] - kc[:, None]).argmin(1)]
    return np.array([node_of[(gg, kk)] for gg, kk in zip(g, k)])


def signals(nodes, arm, eps_p, dhi_p, base_err, rng, cond):
    S = gen[arm.name].L[nodes].copy()
    S[:, -1] += dhi_p  # highest-b shell of each arm is its last column
    if cond != "N0":
        S += rng.normal(0, 1, S.shape) * (a.sigvol / np.sqrt(arm.ndir))[None]
    return S / (1 + eps_p) / (1 + base_err)[:, None]


rows, Kstore = [], {}
t0 = time.time()
for law in a.laws.split(","):
    for c in range(a.cohort0, a.cohort0 + a.cohorts):
        ss = np.random.SeedSequence([MASTER, LAWNUM[law], c])
        r_pop, r_rep, r_vox, r_noise = [np.random.default_rng(s) for s in ss.spawn(4)]
        rep = np.sort(r_rep.permutation(NP)[:NREP])            # repeat subset, drawn before any signal
        vp, lnVp, kp, eps, dhi = person_centers(law, r_pop)
        vox1 = [draw_voxels(vp[i], lnVp[i], kp[i], a.nvox, r_vox) for i in range(NP)]
        truth = np.array([np.median(A1.k[v]) for v in vox1])
        real_vi = np.array([np.median(A1.vi[v]) for v in vox1]); real_lnV = np.array([np.median(np.log(A1.V[v])) for v in vox1])
        vox_r_comp = {}
        for cond in a.conds.split(","):
            rn = np.random.default_rng(np.random.SeedSequence([MASTER, LAWNUM[law], c, 100 + CONDNUM[cond]]))
            K = {}
            for visit in (1, 2):
                people = range(NP) if visit == 1 else rep
                for i in people:
                    nodes = vox1[i]
                    if visit == 2 and cond == "N3":
                        nodes = nodes.copy(); sel = rn.random(a.nvox) < 0.25
                        nodes[sel] = draw_voxels(vp[i], lnVp[i], kp[i], int(sel.sum()), rn)
                    if cond == "N0":
                        be = np.zeros(a.nvox)
                    else:
                        be = rn.normal(0, a.sigvol / np.sqrt(C.N_B0), a.nvox)       # shared across both arms
                    if cond == "N2":
                        be = (1 + be) * (1 + rn.normal(0, 0.005)) - 1                 # coherent person-visit offset
                    for an, arm in arms.items():
                        m = signals(nodes, arm, eps[i], dhi[i], be, rn, cond)
                        K[(an, visit, i)] = np.median(arm.fit(m))
            k1 = {an: np.array([K[(an, 1, i)] for i in range(NP)]) for an in arms}
            k2 = {an: np.array([K[(an, 2, i)] for i in rep]) for an in arms}
            Kstore[f"{law}_{c}_{cond}"] = np.r_[k1["A1"], k1["A2"], k2["A1"], k2["A2"], truth, real_vi, real_lnV]
            row = dict(law=law, cohort=c, cond=cond, nvox=a.nvox, sigvol=a.sigvol, lib=a.lib, vcenter=a.vcenter,
                       truth_sd=truth.std(ddof=1), truth_nuniq=len(np.unique(truth)),
                       sp_vi_truth=C.spearman(real_vi, truth), sp_lnV_vi=C.spearman(real_lnV, real_vi))
            for an in arms:
                d = k2[an] - k1[an][rep]
                sw = np.sqrt((d ** 2).sum() / (2 * NREP)); sb = k1[an].std(ddof=1); mrg = 1.96 * np.sqrt(2) * sw
                row.update({f"{an}_med": np.median(k1[an]), f"{an}_sb": sb, f"{an}_range": np.ptp(k1[an]),
                            f"{an}_shift": d.mean(), f"{an}_sw": sw, f"{an}_R": sb / sw if sw > 0 else np.inf,
                            f"{an}_rep_rs": C.spearman(k1[an][rep], k2[an]),
                            f"{an}_rep_disc": C.pair_counts(k1[an][rep], k2[an])["disc"],
                            f"{an}_resolved": int((np.abs(np.subtract.outer(k1[an], k1[an]))[np.triu_indices(NP, 1)] > mrg).sum()),
                            f"{an}_sp_truth": C.spearman(k1[an], truth)})
                if truth.std() > 0:
                    pc = C.pair_counts(k1[an], truth)
                    row.update({f"{an}_truth_conc": pc["conc"], f"{an}_truth_disc": pc["disc"], f"{an}_truth_ties": pc["tie"]})
                # spurious: resolved gaps among tied-truth pairs
                i_, j_ = np.triu_indices(NP, 1)
                tt = truth[i_] == truth[j_]
                row[f"{an}_tiedtruth_pairs"] = int(tt.sum())
                row[f"{an}_tiedtruth_resolved"] = int((tt & (np.abs(k1[an][i_] - k1[an][j_]) > mrg)).sum()) if sw > 0 else -1
            pcx = C.pair_counts(k1["A1"], k1["A2"])
            row.update(x_rs=C.spearman(k1["A1"], k1["A2"]), x_disc=pcx["disc"], x_conc=pcx["conc"], x_tie=pcx["tie"],
                       cr12_rs=C.spearman(k1["A1"][rep], k2["A2"]), cr21_rs=C.spearman(k1["A2"][rep], k2["A1"]),
                       cr12_disc=C.pair_counts(k1["A1"][rep], k2["A2"])["disc"], cr21_disc=C.pair_counts(k1["A2"][rep], k2["A1"])["disc"])
            if row["A1_sw"] > 0 and row["A2_sw"] > 0:
                m1, m2 = 1.96 * np.sqrt(2) * row["A1_sw"], 1.96 * np.sqrt(2) * row["A2_sw"]
                i_, j_ = np.triu_indices(NP, 1)
                g1, g2 = k1["A1"][i_] - k1["A1"][j_], k1["A2"][i_] - k1["A2"][j_]
                both = (np.abs(g1) > m1) & (np.abs(g2) > m2)
                row.update(both_resolved=int(both.sum()), both_resolved_rev=int((both & (np.sign(g1) != np.sign(g2))).sum()))
            rows.append(row)
        print(f"{law} c{c} done {time.time() - t0:.0f}s", flush=True)

df = pd.DataFrame(rows)
df.to_csv(C.HERE / f"out/p1_{a.tag}.csv", index=False, float_format="%.5g")
np.savez_compressed(C.HERE / f"out/p1_{a.tag}_K.npz", **Kstore)
print(f"total {time.time() - t0:.0f}s rows {len(df)}")
