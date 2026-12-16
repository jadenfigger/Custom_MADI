"""P0: library metadata + direct-V0 shortcut vs audit core.Candidates/core.fit + RDR §2 step table + gap-cost checks."""
import json, sys, time
import numpy as np
t0 = time.time()
import rr
B = rr.Bank()
z = np.load(rr.LIB)
res = {}
res["pair_deltas"] = z["pair_deltas"].tolist(); res["pair_Deltas"] = z["pair_Deltas"].tolist(); res["b_values"] = z["b_values"].tolist()
res["b0_col_range"] = [float(min(c.min() for c in B.b0cols)), float(max(c.max() for c in B.b0cols))]
res["G"], res["nk"], res["n_cand"] = B.G, B.nk, len(B.k)
res["vi_range"] = [float(B.vi.min()), float(B.vi.max())]
res["V_pL_range"] = [float(B.gV.min()), float(B.gV.max())]
res["k_grid_head"] = B.kgrid[:5].tolist(); res["k_grid_sorted"] = bool(np.all(np.diff(B.kgrid) > 0))
res["vi_check_max_abs"] = float(np.abs(B.vi - 1e-6 * B.rho * B.V).max())
# --- audit core comparison (read-only import)
AUD = rr.REPO / "analysis/2026-12-14_cdmd_estimator_audit_v2/src"
sys.path.insert(0, str(AUD))
import torch, core
torch.set_num_threads(6)
lib = "data/libraries/madi_cdmd_d8_D19-49.npz"
for arm, trip in {"A1": [(8.0, 19.0, 2400.0), (8.0, 19.0, 4750.0), (8.0, 19.0, 6000.0)],
                  "A2": [(8.0, 49.0, 2300.0), (8.0, 49.0, 4250.0), (8.0, 49.0, 6750.0)]}.items():
    C = core.Candidates(trip, lib_path=lib)
    res[f"{arm}_core_G"] = C.G
    res[f"{arm}_L_maxabs"] = float(np.abs(C.L - B.S(arm)).max())
    res[f"{arm}_q_relmax"] = float(np.abs(C.q / B.q - 1).max())
    res[f"{arm}_k_maxabs"] = float(np.abs(C.k - B.k).max())
    rng = np.random.default_rng(1)
    y = B.S(arm)[rng.choice(len(B.k), 300)] + rng.normal(size=(300, 3)) * 0.005
    Kc = core.fit(y, C)["means"][:, 0]
    Kd = rr.post_mean(y, B.S(arm), B.logq, B.k[:, None])[:, 0]
    res[f"{arm}_V0_direct_vs_core_maxabs"] = float(np.abs(Kc - Kd).max())
    # RDR §2 60->70 table
    for lo, hi in [(20, 25), (50, 60), (60, 70), (70, 80)]:
        K = [rr.post_mean(B.S(arm)[[B.node(g, kk) for g in range(B.G)]], B.S(arm), B.logq, B.k[:, None])[:, 0] for kk in (lo, hi)]
        st = K[1] - K[0]
        res[f"{arm}_rdr2_{lo}-{hi}"] = [int((st > 0).sum()), round(float(np.median(st)), 2)]
res["rdr2_expected"] = core.cfg()["controls"]["rdr2_expected"]
# --- gap-cost checks on random profiles: 0 <= D_opp <= D_eq; enumeration of one constrained min
rng = np.random.default_rng(2)
L1 = rng.random((50, B.nk)) * 10; L2 = rng.random((50, B.nk)) * 10
gap = rng.normal(size=50)
De, Do, Bm = rr.gap_costs(L1, L2, gap)
res["opp_between_0_and_Deq"] = bool(np.all((Do >= -1e-12) & (Do <= De + 1e-12)))
i = int(np.flatnonzero(gap > 0)[0])
enum = min(L1[i, a] + L2[i, b] for a in range(B.nk) for b in range(B.nk) if B.kgrid[b] <= B.kgrid[a]) - Bm[i]
res["enum_check_absdiff"] = float(abs(enum - Do[i]))
# noiseless in-bank equal-rate pair -> D_eq = 0; pure node min loss = 0
nodes = [B.node(g, 60) for g in (10, 200)]
ys = {a: B.S(a)[nodes] for a in ("A1", "A2")}
for a in ("A1", "A2"):
    chi = rr.chi2_all(ys[a], B.S(a), B.ndir[a], 0.06, 0.06 / np.sqrt(50))
    P = rr.profile(chi, B.G, B.nk)
    De, Do, Bm = rr.gap_costs(P[:1], P[1:], np.array([1.0]))
    res[f"{a}_noiseless_equal_rate_Deq"] = float(De[0]); res[f"{a}_pure_min_loss"] = float(chi.min(1).max())
res["wall_s"] = round(time.time() - t0, 1)
json.dump(res, open("out/p0_sanity.json", "w"), indent=1)
print(json.dumps(res, indent=1))
