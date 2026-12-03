"""Interpolation error of the library along k_io, rho and V: leave-one-out at twice the target spacing.

Every test rebuilds original library nodes from neighbours twice as far apart as in the refined library and compares
the rebuilt nine-shell signal with the simulated one. Error = worst of the nine fitted (Delta, b) columns per node, in
units of the fit noise sigma_m = 0.010934. Interpolation error scales at least with spacing^2, so errors in the
refined library are expected to be about 4x smaller than shown.
  rho / V / cell centres: per k_io, Clough-Tocher C1 cubic in (log V, log(1 - v_i)) with a thin-plate RBF outside the
      hull (the method of build_interp_library.py), trained on the even rho and V nodes;
  k_io (35-130 s^-1, 5 s^-1 steps): per (rho, V) node, nodes 35, 45, ..., 125 rebuilt from 30, 40, ..., 130 with linear,
      PCHIP and natural-cubic-spline interpolation of the log signal along k_io.
The grey-matter box (V 0.3-2 pL, rho 0.4-3 x 10^6 cells/uL) is where the GM posteriors put their mass.

Writes finegrid/interp_error_comparison.png and finegrid/interp_error_comparison.csv.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/finegrid/interp_error_comparison.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, PchipInterpolator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_interp_library as B  # noqa: E402

SIGMA = B.SIGMA_M


def rhoV_errors(z):
    cell, ku, nk, nr, nv, vals = B.source_tables(z)
    cols = B.fit_columns(z)
    step_r = np.log(np.geomspace(1e4, 1e7, B.N0)[1] / 1e4)
    step_v = np.log(np.geomspace(0.01, 200, B.N0)[1] / 0.01)
    ir = np.rint(np.log(nr / 1e4) / step_r).astype(int)
    iv = np.rint(np.log(nv / 0.01) / step_v).astype(int)
    even = (ir % 2 == 0) & (iv % 2 == 0)
    X = B.coords(nr, nv)
    err = np.full(len(nk), np.nan)
    for k in ku:
        tr, te = (nk == k) & even, (nk == k) & ~even
        p, _ = B.scattered(X[tr], vals[tr][:, cols], X[te])
        err[te] = np.abs(np.exp(p) - np.exp(vals[te][:, cols])).max(axis=1) / SIGMA
    kind = np.where((ir % 2 == 1) & (iv % 2 == 0), "rho midpoint",
                    np.where((ir % 2 == 0) & (iv % 2 == 1), "V midpoint",
                             np.where((ir % 2 == 1) & (iv % 2 == 1), "cell centre", "node")))
    return err, kind, nr / 1e6, nv


def kio_errors(z):
    cell, ku, nk, nr, nv, vals = B.source_tables(z)
    cols = B.fit_columns(z)
    logS = vals[:, :z["vectors"].shape[1]][:, cols]
    k_hi = ku[ku >= 30]                                        # 30, 35, ..., 130
    train, test = k_hi[::2], k_hi[1::2]                        # 30, 40, ..., 130 -> 35, 45, ..., 125
    out = {m: [] for m in ("linear", "PCHIP", "cubic spline")}
    meta = []
    for (r, v) in sorted(set(zip(nr, nv))):
        sel = (nr == r) & (nv == v)
        ks, idx = nk[sel], np.flatnonzero(sel)
        have = dict(zip(ks, idx))
        if not all(k in have for k in k_hi):
            continue
        ytr = logS[[have[k] for k in train]]
        ytru = np.exp(logS[[have[k] for k in test]])
        preds = {"linear": np.stack([np.interp(test, train, ytr[:, c]) for c in range(ytr.shape[1])], 1),
                 "PCHIP": PchipInterpolator(train, ytr, axis=0)(test),
                 "cubic spline": CubicSpline(train, ytr, axis=0, bc_type="natural")(test)}
        for m, p in preds.items():
            out[m].append(np.abs(np.exp(p) - ytru).max(axis=1) / SIGMA)
        meta += [(r / 1e6, v)] * len(test)
    meta = np.array(meta)
    return {m: np.concatenate(e) for m, e in out.items()}, meta[:, 0], meta[:, 1]


def in_box(rho, V):
    return (V >= B.GM_BOX["V"][0]) & (V <= B.GM_BOX["V"][1]) & (rho >= B.GM_BOX["rho"][0]) & (rho <= B.GM_BOX["rho"][1])


def main():
    z = np.load(B.SRC)
    err_rv, kind, rho_rv, V_rv = rhoV_errors(z)
    err_k, rho_k, V_k = kio_errors(z)
    series = []
    for lab in ("rho midpoint", "V midpoint", "cell centre"):
        m = kind == lab
        series.append((f"{lab} (ρ/V cubic)", err_rv[m], in_box(rho_rv[m], V_rv[m])))
    for meth, e in err_k.items():
        series.append((f"k_io midpoint ({meth})", e, in_box(rho_k, V_k)))
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.8), sharey=True)
    colors = ["#0072B2", "#56B4E9", "#5b2a86", "#D55E00", "#E69F00", "#009E73"]
    styles = ["-", "-", "-", "--", "-", ":"]
    for ax, (title, use_box) in zip(axs, (("all library nodes", False), ("grey-matter range (V 0.3-2 pL, ρ 0.4-3)", True))):
        for (lab, e, box), col, ls in zip(series, colors, styles):
            x = np.sort(e[box] if use_box else e)
            x = x[np.isfinite(x)]
            ax.plot(np.clip(x, 1e-4, None), np.linspace(0, 1, len(x)), color=col, ls=ls, lw=2, label=lab)
            rows.append(dict(set=title, test=lab, n=len(x), median=np.median(x), p95=np.percentile(x, 95),
                             p99=np.percentile(x, 99), frac_gt_1sigma=np.mean(x > 1)))
        for xv, t in ((0.1, "0.1 σ"), (1.0, "1 σ")):
            ax.axvline(xv, color="#888888", lw=0.8, ls=(0, (3, 3)))
            ax.text(xv * 1.08, 0.03, t, color="#666666", fontsize=8)
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 30)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("interpolation error / σ$_m$ (worst of 9 shells per node)")
        ax.grid(color="#eeeeee", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("fraction of rebuilt nodes ≤ error")
    axs[1].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Leave-one-out interpolation error at TWICE the refined spacing (refined-library errors ~4x smaller)",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(HERE / "interp_error_comparison.png", dpi=200, facecolor="white")
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "interp_error_comparison.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
