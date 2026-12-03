"""Signal decay of representative voxels with their best-matching library entry and residuals (one figure per tissue).

Session sub-002 ses-01, part-real, arm A8 (all 9 shells; Delta 19 and 49 ms, delta 8 ms), sigma_m 0.010934, S0 fixed to b0.
Voxels: cortical GM and cerebral WM inclusion-mask voxels, at least 10 mm from the left-right FOV faces; three per tissue at the
25th, 50th and 75th percentile of the fit residual / noise ratio (RMS per dof / sigma_noise).
Top row: measured S/S0 per shell (error bar = that shell's noise SD, sigma_b0/S0/sqrt(n_dir)) and the MAP library entry
(argmin SSE over the Bayes candidate set, the same entry as the production A8 MAP fit) drawn over all library b-values,
including b = 0. Bottom row: residual (data - entry) per shell in units of the shell noise SD.

Writes pi_update/figure_decay_examples_{GM,WM}.png. Run from the repo root:
    PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/decay_examples.py
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import residual_vs_noise as RV  # noqa: E402  (shares paths, loaders, MAP matcher, per-shell noise)

C, FD = RV.C, RV.FD
SUB, SES, PART, ARM = RV.SUB, RV.SES, RV.PART, RV.ARM
DCOL = {19: "#0072B2", 49: "#D55E00"}
PCTS = (25, 50, 75)
EDGE_MM = 10.0
INK, MUTED = RV.INK, RV.MUTED


def main():
    lib = RV.load_library(str(RV.LIB))
    meta = RV.load_library_meta(str(RV.LIB))
    arms_dir = C.PREP / SUB / SES / "dwi" / "arms"
    specs = [FD.parse_input(f"8,{D}:{(arms_dir / f'{SUB}_{SES}_part-real_arm-{ARM}_acq-delta{D}_dwi').as_posix()}.nii.gz:"
                            f"{(arms_dir / f'{SUB}_{SES}_part-real_arm-{ARM}_acq-delta{D}_dwi').as_posix()}.bval") for D in (19, 49)]
    mask_path, _ = C.seg_files(SUB, SES, PART)
    with contextlib.redirect_stdout(io.StringIO()):
        measured, fit_triples, _a, mask_idx, shape, _ = FD.load_dwi_and_average(
            specs, str(mask_path), lib_b_values=meta["b_values"], default_small_delta=None)
    measured = np.asarray(measured, float)
    kw = dict(lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
              vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
    L, kios, rhos, Vs, q = RV.prepare_bayes_candidates(lib, fit_triples=fit_triples, **kw)
    L = np.asarray(L, float)
    l2 = (L ** 2).sum(1)
    # full curves: every library b-value at both Delta (same candidate order)
    bfull = [float(b) for b in meta["b_values"]]
    full_triples = [(8.0, float(D), b) for D in (19, 49) for b in bfull]
    Lf, kf, rf, vf, _ = RV.prepare_bayes_candidates(lib, fit_triples=full_triples, **kw)
    Lf = np.asarray(Lf, float)
    assert np.array_equal(np.asarray(kf), np.asarray(kios)) and np.array_equal(np.asarray(rf), np.asarray(rhos))
    feats = RV.shell_noise(fit_triples)
    sig_k = np.array([f[2] for f in feats])
    sig_noise = float(np.sqrt(np.mean(sig_k ** 2)))
    dof = len(sig_k) - 3
    fD = np.array([int(round(t[1])) for t in fit_triples])
    fb = np.array([float(t[2]) for t in fit_triples])

    geom = C.get_geom(SUB, SES, PART)
    ridx = geom.region_idx()
    rmap = RV.row_map(mask_path, mask_idx, shape)
    nx = geom.shape[0]
    xvox = np.unravel_index(np.arange(int(np.prod(geom.shape))), geom.shape)[0]
    edge_vox = int(np.ceil(EDGE_MM / geom.zooms[0]))
    interior = (xvox >= edge_vox) & (xvox < nx - edge_vox)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    for region, tag in (("cortical_GM", "GM"), ("cerebral_WM", "WM")):
        ras = ridx[region]
        ras = ras[interior[ras]]
        r = rmap[ras]
        ras, r = ras[r >= 0], r[r >= 0]
        M = measured[r]
        best, sse = RV.best_fit(M, L, l2)
        ratio = np.sqrt(sse / dof) / sig_noise
        # representative tissue: fitted k_io, rho and V each inside the region's interquartile range (excludes partial-volume
        # voxels); the residual percentiles are taken over all region voxels, the picks from this typical-tissue pool
        par = np.stack([np.asarray(kios)[best], np.asarray(rhos)[best], np.asarray(Vs)[best]], 1)
        lo, hi = np.percentile(par, 25, 0), np.percentile(par, 75, 0)
        typical = np.all((par >= lo) & (par <= hi), 1)
        pool = np.flatnonzero(typical)
        picks = [int(pool[np.argmin(np.abs(ratio[pool] - np.percentile(ratio, p)))]) for p in PCTS]

        fig, axs = plt.subplots(2, 3, figsize=(12.5, 6.4), sharex=True,
                                gridspec_kw=dict(height_ratios=[2.2, 1.0], hspace=0.08, wspace=0.22))
        for c, (pct, i) in enumerate(zip(PCTS, picks)):
            k = best[i]
            ax, axr = axs[0, c], axs[1, c]
            for D in (19, 49):
                sel = fD == D
                curve = Lf[k][[j for j, t in enumerate(full_triples) if int(t[1]) == D]]
                ax.plot(bfull, curve, color=DCOL[D], lw=1.4, label=f"library entry, Δ{D}")
                ax.errorbar(fb[sel], M[i, sel], yerr=sig_k[sel], fmt="o", ms=5, mfc="white", mec=DCOL[D],
                            ecolor=DCOL[D], elinewidth=1, capsize=2, label=f"data, Δ{D}", zorder=3)
                res = (M[i, sel] - L[k, sel]) / sig_k[sel]
                off = -90 if D == 19 else 90
                axr.bar(fb[sel] + off, res, width=170, color=DCOL[D], alpha=0.85)
            ax.set_yscale("log")
            ax.set_ylim(0.012, 1.15)
            ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1])
            ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1"])
            ax.grid(color="#ececec", lw=0.6)
            vi = rhos[k] * Vs[k] * 1e-6
            ax.set_title(f"{pct}th percentile of fit residual (residual/noise {ratio[i]:.2f})\n"
                         f"entry: k_io {kios[k]:.0f} s⁻¹, ρ {rhos[k] / 1e6:.2f}×10⁶/µL, V {Vs[k]:.2f} pL, v_i {vi:.2f}",
                         fontsize=8.5, loc="left")
            axr.axhspan(-1, 1, color="#999999", alpha=0.15, lw=0)
            axr.axhline(0, color=MUTED, lw=0.8)
            axr.set_ylim(-4, 4)
            axr.set_xlabel("b (s/mm²)")
            axr.grid(axis="y", color="#ececec", lw=0.6)
            for a in (ax, axr):
                for s in ("top", "right"):
                    a.spines[s].set_visible(False)
            if c == 0:
                ax.set_ylabel("S / S0")
                axr.set_ylabel("residual / noise σ")
                ax.legend(fontsize=7.5, frameon=False, loc="lower left")
        fig.suptitle(f"{C.REGION_PRETTY[region]}: three typical-tissue voxels of {SUB} (part-real, all 9 shells), at the 25th / 50th / "
                     f"75th percentile of fit residual\nPoints = measured shell averages ± noise σ; lines = best-matching library "
                     f"entry; bars = residual in noise units (grey band ±1σ)", fontsize=9.5, x=0.01, ha="left")
        fig.subplots_adjust(left=0.06, right=0.99, bottom=0.08, top=0.84)
        out = HERE / f"figure_decay_examples_{tag}.png"
        fig.savefig(out, dpi=200, facecolor="white")
        plt.close(fig)
        print("wrote", out, "ratios", [round(float(ratio[i]), 2) for i in picks])


if __name__ == "__main__":
    main()
