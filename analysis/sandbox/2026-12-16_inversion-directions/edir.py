"""E-DIR sandbox (Track 0, Class 2): local response map of the V0 rate estimate K for arms A1 (D19) and A2 (D49).

Usage: python edir.py <probe> [--lib PATH]   probes: verify | map | refit | cond | lib2x
Writes small outputs to ./out/ only. Original library read-only.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ORIG = REPO / "data/libraries/madi_cdmd_d8_D19-49.npz"
X2 = REPO / "data/libraries/madi_cdmd_d8_D19-49_rhoV2x.npz"
SIGMA_M = 0.010934
VI_MIN, VI_MAX = 0.40, 0.99
NDIR = {"A1": np.array([64, 64, 64]), "A2": np.array([32, 64, 64])}
NB0 = 50
BSEL = {"A1": (19.0, [2400.0, 4750.0, 6000.0]), "A2": (49.0, [2300.0, 4250.0, 6750.0])}


class Lib:
    def __init__(self, path=ORIG):
        z = np.load(path, allow_pickle=False)
        self.path = str(path)
        b = z["b_values"]; D = z["pair_Deltas"]; nb = int(z["n_b"])
        assert z["vectors"].shape[1] == len(D) * nb
        self.cols = {}
        for arm, (Dl, bs) in BSEL.items():
            p = int(np.flatnonzero(D == Dl)[0])
            self.cols[arm] = np.array([p * nb + int(np.flatnonzero(b == x)[0]) for x in bs])
            self.b0col = None
        self.b0cols = [p * nb + int(np.flatnonzero(b == 0)[0]) for p in range(len(D))]
        meta = json.loads(str(z["build_metadata_json"]))
        self.interp_b = meta["protocol_subset"]["interpolated_b_values"]
        fw = z["is_free_water"]
        ok = (z["vis"] >= VI_MIN) & (z["vis"] <= VI_MAX) & ~fw
        self.fw_vec = z["vectors"][np.flatnonzero(fw)[0]]
        self.vec_all = z["vectors"]
        self.ok = ok
        self.k = z["kios"][ok]; self.knom = z["nominal_kios"][ok]
        self.rho = z["rhos"][ok]; self.V = z["Vs"][ok]; self.vi = z["vis"][ok]
        self.q = z["weights"][ok]
        self.vec = z["vectors"][ok]
        g, gix = np.unique(np.c_[self.rho, self.V], axis=0, return_inverse=True)
        self.gix = gix.ravel(); self.G = len(g); self.geoms = g
        self.nrho_V = (z["nominal_rhos"][ok], z["nominal_Vs"][ok])
        self.logq = np.log(self.q)
        self.onehot = np.zeros((len(self.k), self.G)); self.onehot[np.arange(len(self.k)), self.gix] = 1.0
        self.L = {a: self.vec[:, c] for a, c in self.cols.items()}
        self.L2 = {a: (self.L[a] ** 2).sum(1) for a in self.L}

    def entry(self, gi, k):
        i = np.flatnonzero((self.gix == gi) & (self.k == k))
        assert len(i) == 1, (gi, k, len(i))
        return int(i[0])

    def y(self, i):  # six-vector [A1 | A2]
        return np.r_[self.L["A1"][i], self.L["A2"][i]]


def post(lib: Lib, arm, Y, cond_geom=None, chunk=1024):
    """V0 posterior: returns K (mean label k), g = Cov(k,S)/sigma_m^2, and for geometry decomposition p_g, mu_g."""
    Y = np.atleast_2d(Y)
    L, L2 = lib.L[arm], lib.L2[arm]
    K = np.empty(len(Y)); grad = np.empty((len(Y), 3)); pg = np.empty((len(Y), lib.G)); mug = np.empty((len(Y), lib.G))
    for s in range(0, len(Y), chunk):
        x = Y[s:s + chunk]
        lw = lib.logq[None] - np.maximum((x ** 2).sum(1)[:, None] + L2[None] - 2 * x @ L.T, 0) / (2 * SIGMA_M ** 2)
        if cond_geom is not None:
            lw = np.where(lib.gix[None] == np.asarray(cond_geom[s:s + chunk])[:, None], lw, -np.inf)
        m = lw.max(1, keepdims=True); w = np.exp(lw - m); w /= w.sum(1, keepdims=True)
        Kc = w @ lib.k; ES = w @ L; EkS = w @ (lib.k[:, None] * L)
        K[s:s + len(x)] = Kc
        grad[s:s + len(x)] = (EkS - Kc[:, None] * ES) / SIGMA_M ** 2
        pgc = w @ lib.onehot; mk = (w * lib.k[None]) @ lib.onehot
        pg[s:s + len(x)] = pgc
        mug[s:s + len(x)] = np.divide(mk, pgc, out=np.full_like(mk, np.nan), where=pgc > 0)
    return K, grad, pg, mug


def K6(lib, Y6, cond=None):
    Y6 = np.atleast_2d(Y6)
    a = post(lib, "A1", Y6[:, :3], cond); b = post(lib, "A2", Y6[:, 3:], cond)
    return a, b


def noise_cov(s6, sigma_vol=1.0):
    n = np.r_[NDIR["A1"], NDIR["A2"]]
    return sigma_vol ** 2 * (np.diag(1.0 / n) + np.outer(s6, s6) / NB0)


def mdist(d, s6):
    C = noise_cov(s6)
    return float(np.sqrt(d @ np.linalg.solve(C, d)))


# --------------------------------------------------------------------------- probes

def probe_verify(lib: Lib):
    out = {}
    z = np.load(lib.path)
    out["b0_cols_equal_1"] = bool(np.allclose(z["vectors"][:, lib.b0cols], 1.0))
    out["cols"] = {a: lib.cols[a].tolist() for a in lib.cols}
    out["b_of_cols"] = {a: [float(z["b_values"][c % int(z["n_b"])]) for c in lib.cols[a]] for a in lib.cols}
    out["Delta_of_cols"] = {a: [float(z["pair_Deltas"][c // int(z["n_b"])]) for c in lib.cols[a]] for a in lib.cols}
    out["interpolated_b"] = lib.interp_b
    out["n_candidates"] = int(lib.ok.sum()); out["G"] = lib.G
    out["k_eq_nominal"] = bool(np.array_equal(lib.k, lib.knom))
    out["labels"] = np.unique(lib.k).tolist()
    out["vi_range"] = [float(lib.vi.min()), float(lib.vi.max())]
    out["q_positive"] = bool((lib.q > 0).all())
    out["full_grid"] = bool(len(lib.k) == lib.G * len(np.unique(lib.k)))
    # cross-check against the audit core (read-only import)
    try:
        sys.path.insert(0, str(REPO / "analysis/2026-12-14_cdmd_estimator_audit_v2/src"))
        import core  # noqa
        import torch
        torch.set_num_threads(6)
        rng = np.random.default_rng(20261216)
        ii = rng.choice(len(lib.k), 64, replace=False)
        res = {}
        for arm in ("A1", "A2"):
            D, bs = BSEL[arm]
            cand = core.Candidates([(8.0, D, b) for b in bs], lib_path=str(ORIG.relative_to(REPO)))
            Y = lib.L[arm][ii] + rng.normal(0, 0.005, (64, 3))
            Kc = core.fit(Y, cand)["means"][:, 0]
            Km = post(lib, arm, Y)[0]
            res[arm] = dict(n_cand_core=cand.n, max_abs_diff=float(np.abs(Kc - Km).max()))
        out["core_crosscheck"] = res
    except Exception as e:  # logged, not hidden
        out["core_crosscheck"] = f"FAILED: {type(e).__name__}: {e}"
    # gradient vs centred finite differences at two step sizes
    rng = np.random.default_rng(7)
    ii = rng.choice(len(lib.k), 40, replace=False)
    fd = {}
    for arm in ("A1", "A2"):
        Y = lib.L[arm][ii]
        _, g, _, _ = post(lib, arm, Y)
        for h in (1e-4, 1e-5):
            G = np.zeros_like(g)
            for j in range(3):
                e = np.zeros(3); e[j] = h
                G[:, j] = (post(lib, arm, Y + e)[0] - post(lib, arm, Y - e)[0]) / (2 * h)
            fd[f"{arm}_h{h:g}"] = dict(max_rel=float(np.max(np.abs(G - g)) / np.max(np.abs(g))),
                                       median_abs=float(np.median(np.abs(G - g))), max_abs_g=float(np.abs(g).max()))
    out["fd_check"] = fd
    # identical numerator/denominator scaling: y unchanged by construction -> K unchanged
    i0 = lib.entry(lib.gix[ii[0]], 60.0)
    S_raw = np.r_[1.0, lib.y(i0)] * 1.37  # S0 and shells, uniform gain
    y_scaled = S_raw[1:] / S_raw[0]
    out["uniform_gain_dy_max"] = float(np.abs(y_scaled - lib.y(i0)).max())
    # pure rate step vs direct posterior sum (brute-force loop, no vectorization)
    gi = lib.gix[i0]
    ks = []
    for kk in (60.0, 70.0):
        y = lib.L["A1"][lib.entry(gi, kk)]
        lw = np.array([np.log(lib.q[c]) - np.sum((y - lib.L["A1"][c]) ** 2) / (2 * SIGMA_M ** 2) for c in range(len(lib.k))])
        w = np.exp(lw - lw.max()); ks.append(float((w * lib.k).sum() / w.sum()))
    Kv = post(lib, "A1", np.stack([lib.L["A1"][lib.entry(gi, 60.0)], lib.L["A1"][lib.entry(gi, 70.0)]]))[0]
    out["direct_sum_step"] = dict(direct=ks, vectorized=Kv.tolist(), diff=float(np.abs(np.array(ks) - Kv).max()))
    return out


def neighbors(lib: Lib):
    """(ir, iV) index on the sorted unique nominal rho / V values present in the library -> gi; also whether that
    geometry lies on the original 64x64 grid (orig_grid)."""
    z = np.load(ORIG)
    meta = json.loads(str(z["build_metadata_json"]))["grid"]
    r0, V0 = np.array(meta["rho_values"]), np.array(meta["V_values"])
    nr, nV = lib.nrho_V
    ur, uV = np.unique(np.round(np.log(nr), 9)), np.unique(np.round(np.log(nV), 9))
    gmap, onorig = {}, {}
    for gi in range(lib.G):
        i = np.flatnonzero(lib.gix == gi)[0]
        ir = int(np.argmin(np.abs(ur - np.log(nr[i])))); iv = int(np.argmin(np.abs(uV - np.log(nV[i]))))
        gmap[(ir, iv)] = gi
        onorig[gi] = bool(np.min(np.abs(np.log(r0 / nr[i]))) < 1e-6 and np.min(np.abs(np.log(V0 / nV[i]))) < 1e-6)
    return gmap, onorig


def build_cases(lib: Lib, labels=(20.0, 40.0, 60.0, 90.0)):
    """Every supported geometry x label. Families give a six-vector change d (physical units of normalized signal)."""
    gmap, onorig = neighbors(lib)
    inv = {v: k for k, v in gmap.items()}
    mult = 1 if all(onorig.values()) else 2  # refined grid: double index offsets so steps match the original grid
    gvi = np.array([lib.vi[lib.gix == g][0] for g in range(lib.G)])
    grho = np.array([lib.rho[lib.gix == g][0] for g in range(lib.G)])
    gV = np.array([lib.V[lib.gix == g][0] for g in range(lib.G)])
    rows = []
    for gi in range(lib.G):
        if not onorig[gi]:
            continue
        ir, iv = inv[gi]
        for k in labels:
            i0 = lib.entry(gi, k); s = lib.y(i0)
            fam = {}
            kn = {20.0: 25.0, 40.0: 45.0, 60.0: 70.0, 90.0: 95.0}[k]
            fam["rate_step"] = (lib.y(lib.entry(gi, kn)) - s, dict(dk=kn - k))
            for name, (dr, dv) in {"pack_rho+1": (1, 0), "trade_V+1_rho-1": (-1, 1), "trade_V+2_rho-3": (-3, 2)}.items():
                g2 = gmap.get((ir + mult * dr, iv + mult * dv))
                if g2 is not None:
                    fam[name] = (lib.y(lib.entry(g2, k)) - s, dict(
                        dlogrho=float(np.log(grho[g2] / grho[gi])), dlogV=float(np.log(gV[g2] / gV[gi])),
                        dvi=float(gvi[g2] - gvi[gi])))
            fwv = np.r_[lib.fw_vec[lib.cols["A1"]], lib.fw_vec[lib.cols["A2"]]]
            fam["freewater_f0.01"] = (0.01 * (fwv - s), {})
            fam["hiB_add+0.001"] = (np.full(6, 0.001), {})
            fam["denom_rel+0.01"] = (s / 1.01 - s, {})
            fam["uniform_gain"] = (np.zeros(6), {})
            for f, (d, info) in fam.items():
                rows.append(dict(gi=gi, vi=gvi[gi], rho=grho[gi], V=gV[gi], k=k, fam=f, s=s, d=d, info=info))
    return rows


def probe_map(lib: Lib, tag="orig"):
    t0 = time.time()
    rows = build_cases(lib)
    S = np.array([r["s"] for r in rows]); D = np.array([r["d"] for r in rows])
    (K1, g1, pg1, mu1), (K2, g2, pg2, mu2) = K6(lib, S)
    (K1p, *_), (K2p, *_) = K6(lib, S + D)
    lin1 = (g1 * D[:, :3]).sum(1); lin2 = (g2 * D[:, 3:]).sum(1)
    fin1 = K1p - K1; fin2 = K2p - K2
    md = np.array([mdist(d, s) for d, s in zip(D, S)])
    rec = []
    for j, r in enumerate(rows):
        rec.append(dict(gi=r["gi"], vi=r["vi"], rho=r["rho"], V=r["V"], k=r["k"], fam=r["fam"],
                        lin1=lin1[j], lin2=lin2[j], fin1=fin1[j], fin2=fin2[j], md=md[j], K1=K1[j], K2=K2[j], **r["info"]))
    np.save(HERE / "out" / f"map_{tag}.npy", np.array(rec, dtype=object), allow_pickle=True)
    # closest nuisance / geometry direction to the rate contrast (noise metric), per geometry at k=60
    near = []
    for gi in sorted(set(r["gi"] for r in rows)):
        sub = {r["fam"]: (r["d"], r["s"]) for r in rows if r["gi"] == gi and r["k"] == 60.0}
        dr, s = sub["rate_step"]
        C = noise_cov(s); Ci = np.linalg.inv(C)
        nuis = {f: v[0] for f, v in sub.items() if f not in ("rate_step", "uniform_gain")}
        best = {}
        for f, dn in nuis.items():
            cos = dr @ Ci @ dn / np.sqrt((dr @ Ci @ dr) * (dn @ Ci @ dn))
            best[f] = float(cos)
        B = np.stack(list(nuis.values()), 1)
        coef = np.linalg.lstsq(np.linalg.cholesky(Ci).T @ B, np.linalg.cholesky(Ci).T @ dr, rcond=None)[0]
        resid = dr - B @ coef
        near.append(dict(gi=gi, vi=float(lib.vi[lib.gix == gi][0]), md_rate=float(np.sqrt(dr @ Ci @ dr)),
                         md_resid_span=float(np.sqrt(resid @ Ci @ resid)), cos=best, n_nuis=len(nuis)))
    json.dump(near, open(HERE / "out" / f"nearest_{tag}.json", "w"), indent=0)
    return rec, near, time.time() - t0


def summarize(rec, weak=0.1):
    import collections
    out = collections.OrderedDict()
    fams = sorted(set(r["fam"] for r in rec))
    for f in fams:
        for k in sorted(set(r["k"] for r in rec)):
            R = [r for r in rec if r["fam"] == f and r["k"] == k]
            f1 = np.array([r["fin1"] for r in R]); f2 = np.array([r["fin2"] for r in R])
            l1 = np.array([r["lin1"] for r in R]); l2 = np.array([r["lin2"] for r in R])
            md = np.array([r["md"] for r in R])
            tie = (np.abs(f1) < 1e-9) | (np.abs(f2) < 1e-9)
            opp = (np.sign(f1) != np.sign(f2)) & ~tie
            weaker = np.minimum(np.abs(f1), np.abs(f2))
            strong_opp = opp & (weaker >= weak)
            linsign_ok = np.mean((np.sign(l1) == np.sign(f1)) & (np.sign(l2) == np.sign(f2)))
            out[f"{f}|k{k:g}"] = dict(n=len(R), opp=int(opp.sum()), opp_weaker_ge_0p1=int(strong_opp.sum()),
                                      ties=int(tie.sum()), weak_opp=int((opp & ~strong_opp).sum()),
                                      med_fin1=float(np.median(f1)), med_fin2=float(np.median(f2)),
                                      med_weaker_opp=float(np.median(weaker[opp])) if opp.any() else None,
                                      max_weaker_opp=float(weaker[opp].max()) if opp.any() else None,
                                      lin_sign_agree=float(linsign_ok),
                                      med_md_per_sigvol=float(np.median(md)),
                                      sign_pattern={"++": int(((f1 > 0) & (f2 > 0)).sum()), "+-": int(((f1 > 0) & (f2 < 0)).sum()),
                                                    "-+": int(((f1 < 0) & (f2 > 0)).sum()), "--": int(((f1 < 0) & (f2 < 0)).sum())})
    return out


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "6")
    (HERE / "out").mkdir(exist_ok=True)
    probe = sys.argv[1]
    t0 = time.time()
    if probe == "verify":
        res = probe_verify(Lib())
        json.dump(res, open(HERE / "out/verify.json", "w"), indent=1, default=float)
        print(json.dumps(res, indent=1, default=float))
    elif probe == "map":
        tag = sys.argv[2] if len(sys.argv) > 2 else "orig"
        lib = Lib(ORIG if tag == "orig" else X2)
        rec, near, dt = probe_map(lib, tag)
        summ = summarize(rec)
        json.dump(summ, open(HERE / f"out/summary_{tag}.json", "w"), indent=1, default=float)
        print(json.dumps(summ, indent=1, default=float))
    print(f"wall {time.time() - t0:.1f}s")
