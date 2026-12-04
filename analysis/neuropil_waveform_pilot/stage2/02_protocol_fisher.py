"""Stage 2.2: hardware-realistic noise, four equal-time protocols, S0-marginalised Fisher CRLB.

Protocol (d) Clinical80_Optimized: Ds-optimal continuous design for (phi_soma, kappa_m) over every 80 mT/m acquisition
row (b0, PGSE_Clinical80, LTE/STE, FEXI incl. b_f = 0 references at each t_m), criterion = mean over 256 design points
(the first 256 Sobol points: a balanced (t,m,s)-net; a stride-4 subsequence of a Sobol sequence is NOT uniform) of log det Cov(phi, kappa) [S0-marginalised], multiplicative algorithm, rounded to 180 volumes.
Writes outputs/stage2/02_fisher.json, 02_fisher_points.npz, protocols.json.
"""
import json
import time

import numpy as np

from analysis.neuropil_waveform_pilot.stage2 import common as C

T0 = time.time()
d = C.load_merged()
cols = C.load_columns()
sur = C.Surrogate.load(C.OUT / "surrogate.pkl")
th_all = d["theta"]
SOB = np.arange(C.N_SOBOL)
ARCH = {a: int(np.where(d["label"] == a)[0][0]) for a in C.ARCHETYPES}
P = C.build_protocols(cols)

# ---------------------------------------------------------------- surrogate S, J at all evaluation points
EVAL = np.concatenate([SOB, list(ARCH.values())])
S_ev, J_ev = sur.predict(th_all[EVAL], jac=True)


def rows_G(prot, S, J, snr=C.SNR_REF):
    """Per-row noise-scaled gradient [dS/dtheta, S] / sigma_row for every evaluation point: (n, R, 6)."""
    sig = prot.sigma(snr)
    G = np.concatenate([J[:, prot.col, :], S[:, prot.col, None]], axis=2) / sig[None, :, None]
    return G


def crlb(prot, S, J, snr=C.SNR_REF):
    G = rows_G(prot, S, J, snr)
    F = np.einsum("nri,nrj->nij", G, G)
    cov = np.linalg.inv(F)[:, :5, :5]
    return cov


# ---------------------------------------------------------------- (d) Ds-optimal allocation
cand = C.candidate_rows(cols)
cr = list(zip(*cand))
CAND = C.Protocol("candidates", np.array(cr[0]), np.array(cr[1], float), np.array(cr[2], float),
                  np.array(cr[3], bool), np.ones(len(cand)), tags=list(cr[4]))
DES = SOB[:256]
HELD = SOB[256:]  # design-independent evaluation points for protocol (d)
Sd, Jd = S_ev[DES], J_ev[DES]
Gv = rows_G(CAND, Sd, Jd)  # per-volume (n_vol = 1) scaled gradients, (n, R, 6)
SUB = [1, 3]  # phi_soma, kappa_m
w = np.full(len(cand), 1.0 / len(cand))
hist = []
for it in range(3000):
    F = np.einsum("r,nri,nrj->nij", w * C.TOTAL_VOLUMES, Gv, Gv)
    Fi = np.linalg.inv(F)
    Cs = Fi[:, SUB][:, :, SUB]
    U = np.einsum("nij,nrj->nri", Fi[:, SUB, :], Gv)  # (n, R, 2) = (F^-1 g_r)_sub
    Csi = np.linalg.inv(Cs)
    dr = np.einsum("nri,nij,nrj->nr", U, Csi, U).mean(0) * C.TOTAL_VOLUMES  # sensitivity function
    obj = float(np.mean(np.linalg.slogdet(Cs)[1]))
    hist.append(obj)
    w = w * dr / (w * dr).sum()
    if it > 50 and abs(hist[-2] - obj) < 1e-7:
        break
n_opt = C._alloc(w, C.TOTAL_VOLUMES)
keep = n_opt > 0
PD = C.Protocol("Clinical80_Optimized", CAND.col[keep], CAND.te[keep], CAND.t_m[keep], CAND.stim[keep],
                n_opt[keep].astype(float), "Ds-optimal (phi_soma, kappa_m) allocation over the 80 mT/m pool",
                [t for t, k in zip(CAND.tags, keep) if k])
P["Clinical80_Optimized"] = PD
design = dict(iterations=len(hist), objective_start=hist[0], objective_end=hist[-1],
              rows=[dict(tag=t, volumes=int(n), weight=float(wi)) for t, n, wi in zip(CAND.tags, n_opt, w) if n > 0],
              family_volumes={})
for t, n in zip(CAND.tags, n_opt):
    key = ("b0" if t.startswith("b0") else "PGSE_Clinical80" if t.startswith("clin") else
           "LTE" if t.startswith("LTE") else "STE" if t.startswith("STE") else
           "FEXI_bf0" if t.startswith("FEXI_bf0") else "FEXI_filtered")
    design["family_volumes"][key] = design["family_volumes"].get(key, 0) + int(n)
print("[design]", design["family_volumes"], f"obj {hist[0]:.3f} -> {hist[-1]:.3f} in {len(hist)} it", flush=True)

# ---------------------------------------------------------------- CRLB landscapes
SNRS = (30.0, 50.0, 80.0)
RELEVANT = (th_all[SOB, 3] >= 0.01) & (th_all[SOB, 1] >= 0.1) & (th_all[SOB, 1] <= 0.9)
out = dict(noise_model=dict(T2=C.T2_REF, T1=C.T1_REF, TE_ref=C.TE_REF, SNR_ref=C.SNR_REF,
                            total_volumes=C.TOTAL_VOLUMES,
                            spin_echo="sigma = 1/(SNR sqrt(N)) exp((TE-70)/T2)",
                            stimulated_echo="sigma = 2/(SNR sqrt(N)) exp((TE-70)/T2) exp(t_m/T1), TE = filter + readout transverse time"),
           protocols={}, design_d=design, relevant_subset="kappa >= 0.01, 0.1 <= phi <= 0.9 (n=%d)" % RELEVANT.sum())
pts = {}
for name, pr in P.items():
    rec = dict(summary=pr.summary(), rows=[dict(tag=t, col=int(c), te=float(e), t_m=float(m), stim=bool(s), volumes=float(n))
                                            for t, c, e, m, s, n in zip(pr.tags, pr.col, pr.te, pr.t_m, pr.stim, pr.n_vol)])
    cov = crlb(pr, S_ev, J_ev, C.SNR_REF)
    rel = C.rel_crlb(cov, th_all[EVAL])
    sd = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    pts[name] = dict(rel=rel, sd=sd, corr_phi_kappa=C.corr(cov, 1, 3))
    by_snr = {}
    for snr in SNRS:
        f = C.SNR_REF / snr  # CRLB sd scales exactly as 1/SNR
        r = rel[:C.N_SOBOL] * f
        by_snr[str(int(snr))] = dict(
            median_relCRLB_pct={p: float(np.median(r[:, i])) for i, p in enumerate(C.PARAMS)},
            median_relCRLB_pct_relevant={p: float(np.median(r[RELEVANT, i])) for i, p in enumerate(C.PARAMS)},
            median_relCRLB_pct_heldout={p: float(np.median(r[HELD, i])) for i, p in enumerate(C.PARAMS)},
            frac_kappa_below_30pct=float(np.mean(r[:, 3] < 30)), frac_phi_below_30pct=float(np.mean(r[:, 1] < 30)),
            archetypes={a: {p: float(rel[C.N_SOBOL + j, i] * f) for i, p in enumerate(C.PARAMS)}
                        for j, a in enumerate(ARCH)})
    rec["by_snr"] = by_snr
    cpk = pts[name]["corr_phi_kappa"]
    rec["corr_phi_kappa"] = dict(median=float(np.median(cpk[:C.N_SOBOL])), median_abs=float(np.median(np.abs(cpk[:C.N_SOBOL]))),
                                 archetypes={a: float(cpk[C.N_SOBOL + j]) for j, a in enumerate(ARCH)})
    rec["median_sd_kappa_um_per_ms"] = float(np.median(sd[:C.N_SOBOL, 3]))
    rec["median_sd_k_ne_per_s"] = float(np.median(sd[:C.N_SOBOL, 3]) * 4000.0)
    out["protocols"][name] = rec
    b50 = by_snr["50"]
    print(f"[{name}] SNR50 median relCRLB%: " + ", ".join(f"{p} {b50['median_relCRLB_pct'][p]:.0f}" for p in C.PARAMS)
          + f" | relevant kappa {b50['median_relCRLB_pct_relevant']['kappa_m']:.0f} phi {b50['median_relCRLB_pct_relevant']['phi_soma']:.0f}"
          + f" | corr(phi,kappa) {rec['corr_phi_kappa']['median']:+.2f}", flush=True)

C.dump("protocols.json", {n: dict(summary=p.summary(), rows=[dict(tag=t, col=int(c), te=float(e), t_m=float(m),
                                                                    stim=bool(s), volumes=float(v))
                                                               for t, c, e, m, s, v in zip(p.tags, p.col, p.te, p.t_m, p.stim, p.n_vol)])
                         for n, p in P.items()})
with open(C.OUT / "protocols.pkl", "wb") as f:
    import pickle
    pickle.dump(P, f)
np.savez(C.OUT / "02_fisher_points.npz", theta=th_all[EVAL], eval_idx=EVAL, names=np.array(list(P)),
         **{f"rel_{n}": v["rel"] for n, v in pts.items()}, **{f"sd_{n}": v["sd"] for n, v in pts.items()},
         **{f"corr_{n}": v["corr_phi_kappa"] for n, v in pts.items()}, design_weights=w, design_history=np.array(hist))
out["runtime_s"] = time.time() - T0
C.dump("02_fisher.json", out)
print(f"[done] {out['runtime_s']:.0f} s", flush=True)
