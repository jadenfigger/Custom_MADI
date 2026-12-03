"""B1: scaling-collapse test of the Monte Carlo signal library.

Hypothesis: S/S0 depends only on (v_i, b*D0, D0*t/V^(2/3), k_io*t, delta/Delta).  Scaled twin of a base entry:
V -> lam^3 V, rho -> rho/lam^3 (v_i fixed), k_io -> k_io/lam^2, delta,Delta -> lam^2 delta,lam^2 Delta, same b.

Exact-on-grid twins: 7 V grid steps ~ 10 rho grid steps (lam^3 ~ 3.0, lam^2 ~ 2.08) and 14/20 steps (lam^3 ~ 9.0,
lam^2 ~ 4.33).  The library's *realised* (rho, V, v_i) differ slightly from the nominal grid (<=~1%), so lam^3 is
taken as the realised V_twin/V_base, timings and k_io are scaled with that lam, and the residual v_i mismatch
eps = ln(v_i,twin / v_i,base) is corrected to first order with dS/dln(v_i) from the twin's rho-grid neighbours
(same V node, same k_io column, same interpolation pipeline).

Scaled timings are off-grid: the twin's signal is interpolated over the (delta, Delta) 1-ms grid (separable cubic
spline on a 6x6 patch -- primary; bilinear -- comparison), then along k_io with PCHIP on nodes 1..30.
Controls (wrong scaling): A = k_io unscaled (twin column k_io,base), B = timing unscaled (base timing, k_io scaled).
Interpolation-only error: leave-the-centre-node-out reconstruction of an on-grid timing / k_io node from its neighbours.

SE of an entry's signal = sqrt(signal_variance/40); combined SE = sqrt(SE_base^2 + SE_twin^2) (conservative since the
entries share random numbers).  Twin variance is bilinearly (timing) / linearly (k_io) interpolated.

Read-only on data/; writes outputs/b1_*.csv and figures/b1_*.png under analysis/two_delta_hypotheses/.
Run: PYTHONUTF8=1 python analysis/two_delta_hypotheses/s8_scaling_collapse.py
"""
from __future__ import annotations

import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, PchipInterpolator

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from prepare_protocol_library import member_memmap  # noqa: E402

LIB = REPO / "data/libraries/madi_dense_universal_remediated.npz"
OUT = HERE / "outputs"
FIG = HERE / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
T0 = time.time()

SIGMA_M = 0.010934
NMC = 40.0
SR = np.log(1e3) / 63          # rho grid step in ln
SV = np.log(2e4) / 63          # V grid step in ln
B_LIST = [1000, 2500, 4500, 6000, 9000, 12000]
VI_T = [0.5, 0.7, 0.9]
V_T = [0.1, 0.5, 2.0, 8.0]
SCALES = {  # n_V_steps, n_rho_steps, base timings, base kio
    "L1": dict(nv=7, nr=10, timings=[(4, 9), (4, 12), (5, 15), (6, 20), (8, 19)],
               kios=[4, 6, 10, 20, 30, 40, 60]),
    "L2": dict(nv=14, nr=20, timings=[(2, 5), (3, 6)], kios=[4, 6, 10, 20, 30, 40, 60]),
}
KIO_LO, KIO_HI = 1.9, 30.0     # allowed range of scaled k_io (PCHIP nodes 1..30)

# ------------------------------------------------------------------ library access
print("opening library ...", flush=True)
vec = member_memmap(LIB, "vectors")
var = member_memmap(LIB, "signal_variance")
meta = {n: np.array(member_memmap(LIB, n)) for n in
        ["kios", "rhos", "Vs", "vis", "nominal_kios", "nominal_rhos", "nominal_Vs", "is_free_water",
         "pair_deltas", "pair_Deltas", "b_values"]}
NB = len(meta["b_values"])
pair_idx = {(int(d), int(D)): i for i, (d, D) in enumerate(zip(meta["pair_deltas"], meta["pair_Deltas"]))}
bidx = {int(round(b)): i for i, b in enumerate(meta["b_values"])}
BCOLS = np.array([bidx[b] for b in B_LIST])
NP = len(pair_idx)

nz = ~meta["is_free_water"]
ent = np.flatnonzero(nz)
RI = np.round(np.log(meta["nominal_rhos"][ent] / 1e4) / SR).astype(int)
VJ = np.round(np.log(meta["nominal_Vs"][ent] / 0.01) / SV).astype(int)
KN = meta["nominal_kios"][ent]
CELL = {}      # (ri, vj) -> {kio_nominal: row}
for e, r, v, k in zip(ent, RI, VJ, KN):
    CELL.setdefault((int(r), int(v)), {})[float(k)] = int(e)
KIO_NODES = sorted(next(iter(CELL.values())).keys())
print(f"cells {len(CELL)}, kio nodes {len(KIO_NODES)} (max {KIO_NODES[-1]}), pairs {NP}, b {NB}", flush=True)
assert all(len(c) == len(KIO_NODES) for c in CELL.values())
NODE_POS = {k: i for i, k in enumerate(KIO_NODES)}
LOW = np.array([k for k in KIO_NODES if 1 <= k <= 30])
LOW_POS = np.array([NODE_POS[k] for k in LOW])


def cell_info(c):
    row = CELL[c][1.0]
    return dict(rho=float(meta["rhos"][row]), V=float(meta["Vs"][row]), vi=float(meta["vis"][row]))


@lru_cache(maxsize=10)
def cell_data(c):
    """S and variance of every k_io node, every pair, selected b: arrays (n_kio_nodes, NP, len(B))."""
    rows = np.array([CELL[c][k] for k in KIO_NODES])
    order = np.argsort(rows)
    s = np.empty((len(rows), NP, len(B_LIST)))
    v = np.empty_like(s)
    for chunk in np.array_split(order, max(1, len(order) // 12)):
        r = rows[chunk]
        a = np.asarray(vec[r, :], dtype=float).reshape(len(r), NP, NB)
        w = np.asarray(var[r, :], dtype=float).reshape(len(r), NP, NB)
        s[chunk] = a[:, :, BCOLS]
        v[chunk] = w[:, :, BCOLS]
    return s, v


# ------------------------------------------------------------------ interpolation
def _w1d(nodes, x, kind):
    nodes = np.asarray(nodes, float)
    if kind == "cubic":
        return CubicSpline(nodes, np.eye(len(nodes)))(x)
    j = int(np.clip(np.searchsorted(nodes, x) - 1, 0, len(nodes) - 2))
    t = (x - nodes[j]) / (nodes[j + 1] - nodes[j])
    w = np.zeros(len(nodes))
    w[j], w[j + 1] = 1 - t, t
    return w


def patch_nodes(dt, Dt, kind, exclude=None):
    """Integer node lists (dn, Dn) around (dt, Dt); all pairs must exist.  exclude=(d0,D0) drops that node row/col."""
    wmax = 3 if kind == "cubic" else (2 if exclude is not None else 1)
    for w in range(wmax, 0, -1):
        dn = list(range(int(np.floor(dt)) - w + 1, int(np.floor(dt)) + w + 1))
        Dn = list(range(int(np.floor(Dt)) - w + 1, int(np.floor(Dt)) + w + 1))
        if exclude is not None:
            dn = [x for x in dn if x != exclude[0]]
            Dn = [x for x in Dn if x != exclude[1]]
        if len(dn) < 2 or len(Dn) < 2:
            continue
        if kind == "cubic" and (len(dn) < 4 or len(Dn) < 4):
            continue
        if all((d, D) in pair_idx for d in dn for D in Dn):
            return dn, Dn
    raise ValueError(f"no valid patch for {(dt, Dt)} {kind}")


def interp_timing(arr, dt, Dt, kind, exclude=None):
    """arr (n_kio, NP, nb) -> (n_kio, nb) at off-grid timing."""
    dn, Dn = patch_nodes(dt, Dt, kind, exclude)
    wd, wD = _w1d(dn, dt, kind), _w1d(Dn, Dt, kind)
    idx = np.array([[pair_idx[(d, D)] for D in Dn] for d in dn])
    return np.einsum("i,j,kijb->kb", wd, wD, arr[:, idx, :])


def interp_kio(vals, kio_t, kind="pchip"):
    """vals (n_low_nodes, nb) on LOW nodes -> (nb,) at kio_t."""
    if kind == "pchip":
        return PchipInterpolator(LOW, vals, axis=0, extrapolate=False)(kio_t)
    j = int(np.clip(np.searchsorted(LOW, kio_t) - 1, 0, len(LOW) - 2))
    t = (kio_t - LOW[j]) / (LOW[j + 1] - LOW[j])
    return (1 - t) * vals[j] + t * vals[j + 1]


def twin_signal(cell, dt, Dt, kio_t, kind):
    """Interpolated (S, var) of a cell at off-grid timing and k_io."""
    s, v = cell_data(cell)
    S = interp_kio(interp_timing(s[LOW_POS], dt, Dt, kind), kio_t, "pchip")
    Vv = interp_kio(interp_timing(v[LOW_POS], dt, Dt, "bilinear"), kio_t, "linear")
    return S, Vv


def vi_corrected(cell_t, nbr_cells, eps, getter):
    """S_twin(v_i,base) = S_twin - dS/dln v_i * eps.  getter(cell) -> S array (nb,).  Returns (S_corr, S_raw, slope)."""
    St = getter(cell_t)
    vt = cell_info(cell_t)["vi"]
    pts = [(np.log(cell_info(c)["vi"]) - np.log(vt), getter(c)) for c in nbr_cells]
    if len(pts) == 2:
        (x1, s1), (x2, s2) = sorted(pts, key=lambda p: p[0])
        slope = (s2 - s1) / (x2 - x1)
    elif len(pts) == 1:
        slope = (pts[0][1] - St) / pts[0][0]
    else:
        return St, St, np.full_like(St, np.nan)
    return St - slope * eps, St, slope


# ------------------------------------------------------------------ selection of base/twin cells
def select(vi_t, V_t, nv, nr):
    best = None
    for (r, j) in CELL:
        tw = (r - nr, j + nv)
        if tw not in CELL:
            continue
        nb = [c for c in [(tw[0] - 1, tw[1]), (tw[0] + 1, tw[1])] if c in CELL]
        if not nb:
            continue
        ci = cell_info((r, j))
        cost = (np.log(ci["V"] / V_t) / SV) ** 2 + (np.log(ci["vi"] / vi_t) / SR) ** 2
        if best is None or cost < best[0]:
            best = (cost, (r, j), tw, nb)
    return best


# ------------------------------------------------------------------ main comparison
rows, sel_rows = [], []
for lname, sc in SCALES.items():
    for vi_t in VI_T:
        for V_t in V_T:
            cost, cb, ct, nbrs = select(vi_t, V_t, sc["nv"], sc["nr"])
            ib, it = cell_info(cb), cell_info(ct)
            lam3 = it["V"] / ib["V"]
            lam2 = lam3 ** (2.0 / 3.0)
            eps = np.log(it["vi"] / ib["vi"])
            ok = abs(np.log(ib["V"] / V_t)) < 0.35 and abs(ib["vi"] - vi_t) < 0.06
            sel_rows.append(dict(scale=lname, vi_target=vi_t, V_target=V_t, base=cb, twin=ct, nbrs=len(nbrs),
                                 V_base=ib["V"], vi_base=ib["vi"], rho_base=ib["rho"], V_twin=it["V"],
                                 vi_twin=it["vi"], rho_twin=it["rho"], lam3=lam3, lam2=lam2, eps_vi=eps, used=ok))
            if not ok:
                print(f"  skip {lname} vi={vi_t} V={V_t}: nearest admissible base V={ib['V']:.3f} vi={ib['vi']:.3f}")
                continue
            sb, vb = cell_data(cb)
            st, _ = cell_data(ct)
            for (d, D) in sc["timings"]:
                dt, Dt = lam2 * d, lam2 * D
                for kb in sc["kios"]:
                    kt = kb / lam2
                    if not (KIO_LO <= kt <= KIO_HI):
                        continue
                    S_by, S_unc = {}, {}
                    for kind in ("cubic", "bilinear"):
                        getter = lambda c, kind=kind: twin_signal(c, dt, Dt, kt, kind)[0]
                        S_by[kind], S_unc[kind], _ = vi_corrected(ct, nbrs, eps, getter)
                    var_t = twin_signal(ct, dt, Dt, kt, "bilinear")[1]
                    # controls
                    gA = lambda c: interp_timing(cell_data(c)[0][[NODE_POS[float(kb)]]], dt, Dt, "cubic")[0]
                    A_corr, A_raw, _ = vi_corrected(ct, nbrs, eps, gA)
                    gB = lambda c: interp_kio(cell_data(c)[0][LOW_POS][:, pair_idx[(d, D)], :], kt, "pchip")
                    B_corr, B_raw, _ = vi_corrected(ct, nbrs, eps, gB)
                    S_b = sb[NODE_POS[float(kb)], pair_idx[(d, D)]]
                    v_b = vb[NODE_POS[float(kb)], pair_idx[(d, D)]]
                    # interpolation-only (leave-centre-out) at the rounded on-grid timing and k_io node
                    d0, D0 = int(round(dt)), int(round(Dt))
                    k0 = int(round(kt))
                    truth_t = st[NODE_POS[float(k0)], pair_idx[(d0, D0)]]
                    loo = {}
                    for kind in ("cubic", "bilinear"):
                        try:
                            dn, Dn = patch_nodes(d0, D0, kind, exclude=(d0, D0))
                            wd, wD = _w1d(dn, d0, kind), _w1d(Dn, D0, kind)
                            idx = np.array([[pair_idx[(a, c)] for c in Dn] for a in dn])
                            loo[kind] = np.einsum("i,j,ijb->b", wd, wD, st[NODE_POS[float(k0)]][idx]) - truth_t
                        except ValueError:
                            loo[kind] = np.full(len(B_LIST), np.nan)
                    if 2 <= k0 <= 29:
                        keep = LOW != k0
                        est = PchipInterpolator(LOW[keep], st[LOW_POS[keep]][:, pair_idx[(d, D)], :], axis=0)(k0)
                        loo_k = est - st[NODE_POS[float(k0)], pair_idx[(d, D)]]
                    else:
                        loo_k = np.full(len(B_LIST), np.nan)
                    for ib_, b in enumerate(B_LIST):
                        se_b = np.sqrt(v_b[ib_] / NMC)
                        se_t = np.sqrt(var_t[ib_] / NMC)
                        se = np.hypot(se_b, se_t)
                        dS = S_b[ib_] - S_by["cubic"][ib_]
                        rows.append(dict(
                            scale=lname, vi_target=vi_t, V_target=V_t, V_base=ib["V"], vi_base=ib["vi"],
                            lam3=lam3, lam2=lam2, eps_vi=eps, delta=d, Delta=D, dt_scaled=dt, Dt_scaled=Dt,
                            kio_base=kb, kio_scaled=kt, b=b, S_base=S_b[ib_], S_twin_cubic=S_by["cubic"][ib_],
                            S_twin_bilinear=S_by["bilinear"][ib_], S_twin_cubic_nocorr=S_unc["cubic"][ib_],
                            vi_corr=S_by["cubic"][ib_] - S_unc["cubic"][ib_], se_base=se_b, se_twin=se_t, se=se,
                            dS=dS, dS_bilinear=S_b[ib_] - S_by["bilinear"][ib_],
                            dS_nocorr=S_b[ib_] - S_unc["cubic"][ib_],
                            ratio=dS / se, dS_sigma=dS / SIGMA_M,
                            ctrlA_dS=S_b[ib_] - A_corr[ib_], ctrlA_dS_nocorr=S_b[ib_] - A_raw[ib_],
                            ctrlB_dS=S_b[ib_] - B_corr[ib_], ctrlB_dS_nocorr=S_b[ib_] - B_raw[ib_],
                            loo_t_cubic=loo["cubic"][ib_], loo_t_bilinear=loo["bilinear"][ib_], loo_kio=loo_k[ib_]))
    print(f"scale {lname} done ({time.time() - T0:.0f}s)", flush=True)

df = pd.DataFrame(rows)
sel_df = pd.DataFrame(sel_rows)
df.to_csv(OUT / "b1_collapse.csv", index=False)
sel_df.to_csv(OUT / "b1_selection.csv", index=False)

# ------------------------------------------------------------------ summaries
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200, "display.float_format",
              lambda x: f"{x:.5g}")


def stats(g):
    a = g["dS"].abs()
    return pd.Series(dict(n=len(a), med=a.median(), p95=a.quantile(0.95), max=a.max(),
                          med_sig=a.median() / SIGMA_M, p95_sig=a.quantile(0.95) / SIGMA_M,
                          max_sig=a.max() / SIGMA_M,
                          med_ratio=g["ratio"].abs().median(), p95_ratio=g["ratio"].abs().quantile(0.95),
                          frac_gt3=(g["ratio"].abs() > 3).mean()))


print("\n=== Selected base/twin cells ===")
print(sel_df[["scale", "vi_target", "V_target", "base", "twin", "nbrs", "V_base", "vi_base", "V_twin", "vi_twin",
              "lam3", "lam2", "eps_vi", "used"]].to_string(index=False))
print(f"\nResidual v_i mismatch eps_vi (twin vs base) over used cells: "
      f"min {df.eps_vi.min():.5f}  median {df.eps_vi.median():.5f}  max {df.eps_vi.max():.5f}  "
      f"(nominal +0.0039 for L1, +0.0078 for L2)")
print(f"lam2 realised range: L1 {df[df.scale == 'L1'].lam2.min():.4f}-{df[df.scale == 'L1'].lam2.max():.4f}, "
      f"L2 {df[df.scale == 'L2'].lam2.min():.4f}-{df[df.scale == 'L2'].lam2.max():.4f}")
print(f"\ntotal comparisons: {len(df)}   (sigma_m = {SIGMA_M})")

print("\n=== |dS| (cubic timing, v_i-corrected): ALL ===")
print(stats(df).to_frame("all").T.to_string())
for key in ["scale", "vi_target", "V_target", "b", "kio_base"]:
    print(f"\n--- by {key} ---")
    print(df.groupby(key).apply(stats, include_groups=False).to_string())
print("\n--- by scale x v_i x V (target) ---")
xt = df.groupby(["scale", "vi_target", "V_target"]).apply(
    lambda g: pd.Series(dict(n=len(g), med_sig=g.dS.abs().median() / SIGMA_M, max_sig=g.dS.abs().max() / SIGMA_M,
                             med_ratio=g.ratio.abs().median(), vi_base=g.vi_base.iloc[0], V_base=g.V_base.iloc[0])),
    include_groups=False)
print(xt.to_string())
print("\n--- by scale x timing ---")
print(df.groupby(["scale", "delta", "Delta"]).apply(stats, include_groups=False).to_string())

print("\n=== Variants (all comparisons, |dS|) ===")
var_tab = []
for name, col in [("cubic, v_i-corrected (primary)", "dS"), ("bilinear, v_i-corrected", "dS_bilinear"),
                  ("cubic, NO v_i correction", "dS_nocorr"),
                  ("CONTROL A: k_io unscaled, v_i-corrected", "ctrlA_dS"),
                  ("CONTROL A: k_io unscaled, no v_i corr", "ctrlA_dS_nocorr"),
                  ("CONTROL B: timing unscaled, v_i-corrected", "ctrlB_dS"),
                  ("CONTROL B: timing unscaled, no v_i corr", "ctrlB_dS_nocorr")]:
    a = df[col].abs()
    var_tab.append(dict(variant=name, med=a.median(), p95=a.quantile(0.95), max=a.max(),
                        med_sig=a.median() / SIGMA_M, p95_sig=a.quantile(0.95) / SIGMA_M, max_sig=a.max() / SIGMA_M,
                        frac_gt_sigma=(a > SIGMA_M).mean()))
print(pd.DataFrame(var_tab).to_string(index=False))
a = (df.dS - df.dS_bilinear).abs()
print(f"\nCubic-vs-bilinear difference of twin signal (interpolation-error estimate): "
      f"median {a.median():.3g}  p95 {a.quantile(0.95):.3g}  max {a.max():.3g}  "
      f"(median {a.median() / SIGMA_M:.3g}, p95 {a.quantile(0.95) / SIGMA_M:.3g}, max {a.max() / SIGMA_M:.3g} sigma_m)")
a = df.vi_corr.abs()
print(f"Size of first-order v_i correction: median {a.median():.3g}  p95 {a.quantile(0.95):.3g}  max {a.max():.3g}")

print("\n=== Controls by b (median |dS|/sigma_m) ===")
cb = pd.DataFrame({
    "correct": df.groupby("b").dS.apply(lambda x: x.abs().median() / SIGMA_M),
    "A_kio_unscaled": df.groupby("b").ctrlA_dS.apply(lambda x: x.abs().median() / SIGMA_M),
    "B_timing_unscaled": df.groupby("b").ctrlB_dS.apply(lambda x: x.abs().median() / SIGMA_M)})
print(cb.to_string())
print("Controls by scale (median / p95 / max |dS|/sigma_m):")
for lname in SCALES:
    g = df[df.scale == lname]
    for nm, col in [("correct", "dS"), ("A_kio_unscaled", "ctrlA_dS"), ("B_timing_unscaled", "ctrlB_dS")]:
        a = g[col].abs() / SIGMA_M
        print(f"  {lname} {nm:18s} {a.median():.4g} / {a.quantile(0.95):.4g} / {a.max():.4g}")

print("\n=== Interpolation-only error (leave-centre-node-out on on-grid timing / k_io node) ===")
print("(2-ms gap with target at its midpoint: conservative; for a 1-ms grid with an arbitrary fractional position the\n"
      " expected error scales ~h^4 (cubic spline) = /16 and ~h^2 (bilinear, PCHIP) = /4 relative to this)")
for nm, col, red in [("timing, cubic spline", "loo_t_cubic", 16.0), ("timing, bilinear", "loo_t_bilinear", 4.0),
                     ("k_io, PCHIP", "loo_kio", 4.0)]:
    a = df[col].abs().dropna()
    print(f"  {nm:22s} n={len(a):5d} med {a.median():.3g} p95 {a.quantile(0.95):.3g} max {a.max():.3g} | "
          f"in sigma_m: {a.median() / SIGMA_M:.3g} / {a.quantile(0.95) / SIGMA_M:.3g} / {a.max() / SIGMA_M:.3g} | "
          f"scaled est. (/{red:g}) p95 {a.quantile(0.95) / red / SIGMA_M:.3g} sigma_m")
loo_tab = []
for col in ["loo_t_cubic", "loo_t_bilinear", "loo_kio"]:
    for b, g in df.groupby("b"):
        a = g[col].abs().dropna()
        loo_tab.append(dict(kind=col, b=b, med=a.median(), p95=a.quantile(0.95), max=a.max()))
pd.DataFrame(loo_tab).to_csv(OUT / "b1_interp_loo.csv", index=False)

# ------------------------------------------------------------------ figure
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
cols = {"L1": "#1f77b4", "L2": "#d55e00"}
rng = np.random.default_rng(0)
panels = [("correct scaling (cubic, v_i-corrected)", "dS"), ("control A: k_io NOT scaled", "ctrlA_dS"),
          ("control B: timing NOT scaled", "ctrlB_dS")]
bs = np.array(B_LIST)
for ax, (title, col) in zip(axes, panels):
    for lname, c in cols.items():
        g = df[df.scale == lname]
        x = g.b.values * 10 ** rng.uniform(-0.012, 0.012, len(g))
        y = np.maximum(g[col].abs().values / SIGMA_M, 1e-4)
        ax.scatter(x, y, s=7, alpha=0.35, color=c, label=f"{lname}: lambda^2={g.lam2.median():.2f}")
        med = [np.median(np.abs(g[g.b == b][col]) / SIGMA_M) for b in bs]
        ax.plot(bs, med, "-o", color=c, ms=4, lw=1.5)
    ax.axhline(1, color="k", ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xticks(bs)
    ax.set_xticklabels([str(b) for b in bs], rotation=45)
    ax.minorticks_off()
    ax.set_xlabel("b (s/mm$^2$)")
    ax.set_title(title, fontsize=10)
    ax.set_ylim(1e-4, max(10, df[["dS", "ctrlA_dS", "ctrlB_dS"]].abs().max().max() / SIGMA_M * 1.5))
axes[0].set_ylabel("|S_base - S_twin| / sigma_m")
axes[0].legend(loc="upper left", fontsize=8, title="dots: comparisons; lines: median", title_fontsize=7)
fig.suptitle("B1 scaling collapse: base vs scaled twin (dashed = sigma_m = 0.0109)", fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "b1_collapse.png", dpi=150)
print(f"\nwrote {OUT / 'b1_collapse.csv'}, {OUT / 'b1_selection.csv'}, {OUT / 'b1_interp_loo.csv'}, "
      f"{FIG / 'b1_collapse.png'}")
print(f"runtime {time.time() - T0:.0f}s")
