"""Per-specimen and per-pair warning metrics (Class 2 sandbox). No side effects on import."""
from __future__ import annotations

import numpy as np

import rr

ARMS = ("A1", "A2")


class Ctx:
    def __init__(self, B: rr.Bank, sig=0.06):
        self.B, self.sig, self.sb = B, sig, sig / np.sqrt(rr.N_B0)
        self.S = {a: B.S(a) for a in ("A1", "A2", "UN")}
        self.S6 = np.c_[self.S["A1"], self.S["A2"]]
        self.k = B.k[:, None]


def spec_metrics(ctx: Ctx, Y: dict, chunk=200):
    """Y: arm->(N,3) for A1, A2, UN. Returns dict of per-specimen arrays."""
    B, sig, sb = ctx.B, ctx.sig, ctx.sb
    N = len(Y["A1"])
    out = {n: np.empty(N) for n in ("K_A1", "K_A2", "K_U6", "min_A1", "min_A2", "min_U6", "min_9",
                                    "pred_err", "pred_err19", "pred_err49", "min_T19", "min_T49", "compat",
                                    "minsm_A1", "minsm_A2")}
    for n in ("P_A1", "P_A2", "P_U6"):
        out[n] = np.empty((N, B.nk))
    nd = B.ndir
    for s in range(0, N, chunk):
        sl = slice(s, s + chunk)
        y1, y2, yu = Y["A1"][sl], Y["A2"][sl], Y["UN"][sl]
        out["K_A1"][sl] = rr.post_mean(y1, ctx.S["A1"], B.logq, ctx.k)[:, 0]
        out["K_A2"][sl] = rr.post_mean(y2, ctx.S["A2"], B.logq, ctx.k)[:, 0]
        y6 = np.c_[y1, y2]
        pm = rr.post_mean(y6, ctx.S6, B.logq, np.c_[B.k, ctx.S["UN"]])
        out["K_U6"][sl] = pm[:, 0]
        pred = pm[:, 1:]                                   # posterior-mean prediction of unused shells (averages ties)
        c1 = rr.chi2_all(y1, ctx.S["A1"], nd["A1"], sig, sb)
        c2 = rr.chi2_all(y2, ctx.S["A2"], nd["A2"], sig, sb)
        cu19 = rr.chi2_all(yu[:, :2], ctx.S["UN"][:, :2], nd["UN"][:2], sig, sb)
        cu49 = rr.chi2_all(yu[:, 2:], ctx.S["UN"][:, 2:], nd["UN"][2:], sig, sb)
        # whitened prediction error (marginal blocks, observable reference)
        pe19 = rr.chi2_rows(yu[:, :2], pred[:, :2], nd["UN"][:2], sig, sb)
        pe49 = rr.chi2_rows(yu[:, 2:], pred[:, 2:], nd["UN"][2:], sig, sb)
        out["pred_err19"][sl], out["pred_err49"][sl], out["pred_err"][sl] = pe19, pe49, pe19 + pe49
        # T19 = A1 + UN19 jointly (shared baseline) ; T49 = A2 + UN49
        t19 = rr.chi2_all(np.c_[y1, yu[:, :2]], np.c_[ctx.S["A1"], ctx.S["UN"][:, :2]], np.r_[nd["A1"], nd["UN"][:2]], sig, sb)
        t49 = rr.chi2_all(np.c_[y2, yu[:, 2:]], np.c_[ctx.S["A2"], ctx.S["UN"][:, 2:]], np.r_[nd["A2"], nd["UN"][2:]], sig, sb)
        out["min_A1"][sl], out["min_A2"][sl] = c1.min(1), c2.min(1)
        u6 = c1 + c2
        out["min_U6"][sl] = u6.min(1)
        out["min_9"][sl] = (t19 + t49).min(1)
        m19, m49 = t19.min(1), t49.min(1)
        out["min_T19"][sl], out["min_T49"][sl] = m19, m49
        out["compat"][sl] = np.maximum(t19 - m19[:, None], t49 - m49[:, None]).min(1)
        out["P_A1"][sl] = rr.profile(c1, B.G, B.nk)
        out["P_A2"][sl] = rr.profile(c2, B.G, B.nk)
        out["P_U6"][sl] = rr.profile(u6, B.G, B.nk)
        out["minsm_A1"][sl] = rr.chi2_sigma_m(y1, ctx.S["A1"]).min(1)
        out["minsm_A2"][sl] = rr.chi2_sigma_m(y2, ctx.S["A2"]).min(1)
    return out


def pair_metrics(m1: dict, m2: dict):
    """Pair-level: gaps per arm, D_equal / D_opp per arm and union, observable pair scores (max over members)."""
    o = {}
    for a in ("A1", "A2", "U6"):
        g = m2[f"K_{a}"] - m1[f"K_{a}"]
        De, Do, _ = rr.gap_costs(m1[f"P_{a}"], m2[f"P_{a}"], g)
        o[f"G_{a}"], o[f"Deq_{a}"], o[f"Dopp_{a}"] = g, De, Do
        o[f"pmin_{a}"] = np.maximum(m1[f"min_{a}"], m2[f"min_{a}"])
    # union-shell cost against each arm's reported ordering
    for a in ARMS:
        g = o[f"G_{a}"]
        _, Do, _ = rr.gap_costs(m1["P_U6"], m2["P_U6"], g)
        o[f"DoppU6_vs_{a}"] = Do
    for n in ("pred_err", "min_9", "compat", "minsm_A1", "minsm_A2"):
        o[f"p_{n}"] = np.maximum(m1[n], m2[n])
    return o


def make_Y(B, nodes):
    return {a: B.S(a)[nodes] for a in ("A1", "A2", "UN")}


def noisy_Y(B, Ytrue, sig, rng):
    return rr.noisy(Ytrue, sig, rng, R=1)
