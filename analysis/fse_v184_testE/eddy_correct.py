#!/usr/bin/env python3
"""Phase-encode-axis eddy-current correction for the single-slice rodent FSE-DWI
scan FSE-DWI_11-03-2026_v184_testE.

Model (per diffusion-weighted volume; displacement along y = phase encode only):
    d(x, y) = c0 + cx*(x - xc) + cy*(y - yc)            [pixels]
    I_corr(x, y) = I(x, y + d(x, y)) * (1 + cy)          (Jacobian of the PE map)
(xc, yc) = brain-mask centroid.  Resampling: map_coordinates, order 3, mode
'nearest'.  b0 volumes are not corrected.

Cost: maximise Pearson correlation of HP(I) = I - gaussian(I, 3 px) inside the
brain mask dilated by 4 px (disk).  Coarse grid over c0 in [-6, 6] (0.25 px) with
cx = cy = 0, then Powell over (c0, cx, cy) with |cx|, |cy| <= 0.1 (c0 bounds +-8;
Powell works on the scaled variables (c0, 10 cx, 10 cy)).

Stage A: each Delta-40 DW volume -> mean b0.
Stage B: each Delta-15 DW volume -> its stage-A-corrected Delta-40 partner
         (same b, same direction).
Alternative (comparison only): every DW volume -> mean b0 directly.
Only the two-stage result is applied.

Run from the repo root with PYTHONUTF8=1.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize

REPO = Path(__file__).resolve().parents[2]
EXP = "FSE-DWI_11-03-2026_v184_testE"
E = Path(r"C:\Miscellaneous\Coding_Projects\Python\mri_processing\processing"
         r"\DWI-FSE-Sequence\experiments") / EXP
OUT = REPO / "data" / "outputs" / EXP / "eddy_corrected"
QC = OUT / "qc"
MASK_PATH = REPO / "data" / "outputs" / EXP / "prep" / "brain_mask.nii.gz"
QC.mkdir(parents=True, exist_ok=True)

DELTA_SMALL_MS = 5.0
HP_SIGMA = 3.0
DILATE_PX = 4
GRID = np.arange(-6.0, 6.0 + 1e-9, 0.25)
C_BOUND = 0.1
C0_BOUND = 8.0
SCALE = 10.0          # Powell variables: (c0, SCALE*cx, SCALE*cy)

SPEC = dict(
    model="d(x,y)=c0+cx*(x-xc)+cy*(y-yc) px along y (axis 1); "
          "I_corr(x,y)=I(x,y+d(x,y))*(1+cy)",
    centroid="brain-mask centroid (xc, yc), mask=prep/brain_mask.nii.gz",
    resampling=dict(fn="scipy.ndimage.map_coordinates", order=3, mode="nearest"),
    b0_corrected=False,
    cost="Pearson correlation of HP(I)=I-gaussian_filter(I,sigma=3px) inside brain mask "
          "dilated by 4 px (disk structuring element), HP computed on the corrected full image",
    hp_sigma_px=HP_SIGMA, mask_dilate_px=DILATE_PX,
    coarse_grid_c0_px=[float(GRID[0]), float(GRID[-1]), 0.25], coarse_grid_cx_cy=0.0,
    optimizer=dict(method="scipy.optimize.minimize Powell", start="best coarse-grid c0",
                   bounds=dict(c0=[-C0_BOUND, C0_BOUND], cx=[-C_BOUND, C_BOUND],
                               cy=[-C_BOUND, C_BOUND]),
                   variables_scaled=f"(c0, {SCALE:g}*cx, {SCALE:g}*cy)",
                   xtol=1e-4, ftol=1e-9),
    stage_A="each Delta40 DW volume registered to mean b0 (4 b0 volumes)",
    stage_B="each Delta15 DW volume registered to its stage-A-corrected Delta40 partner "
            "(same b, same direction); stage-B params applied directly to the raw Delta15 volume",
    alternative="every DW volume registered directly to mean b0 (comparison only, not applied)",
    delta_small_ms=DELTA_SMALL_MS,
    input=str(E / f"{EXP}.nii.gz"),
    input_b0_is_raw_magnitude=True,
)


# ----------------------------------------------------------------- model ----
def _coords(shape, p, xc, yc):
    c0, cx, cy = p
    X, Y = np.meshgrid(np.arange(shape[0], dtype=float),
                       np.arange(shape[1], dtype=float), indexing="ij")
    d = c0 + cx * (X - xc) + cy * (Y - yc)
    return X, Y, d


def correct(img, p, xc, yc):
    """I_corr(x,y) = I(x, y+d(x,y)) * (1+cy)."""
    X, Y, d = _coords(img.shape, p, xc, yc)
    out = ndi.map_coordinates(img, [X, Y + d], order=3, mode="nearest")
    return out * (1.0 + p[2])


def forward_shift(img, p, xc, yc):
    """Inverse of correct(): the observed image whose correction by p gives img.
    u = y + d(x,y) is linear in y, so y(u) = (u - c0 - cx(x-xc) + cy*yc)/(1+cy);
    I_obs(x,u) = I_true(x, y(u)) / (1+cy)."""
    c0, cx, cy = p
    X, U = np.meshgrid(np.arange(img.shape[0], dtype=float),
                       np.arange(img.shape[1], dtype=float), indexing="ij")
    Y = (U - c0 - cx * (X - xc) + cy * yc) / (1.0 + cy)
    out = ndi.map_coordinates(img, [X, Y], order=3, mode="nearest")
    return out / (1.0 + cy)


def hp(img):
    return img - ndi.gaussian_filter(img, HP_SIGMA, mode="nearest")


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


class Reg:
    def __init__(self, mask, dil):
        self.m = dil
        xx, yy = np.nonzero(mask)
        self.xc, self.yc = float(xx.mean()), float(yy.mean())

    def corr(self, moving, target_hp, p):
        return pearson(hp(correct(moving, p, self.xc, self.yc))[self.m], target_hp[self.m])

    def register(self, moving, target):
        thp = hp(target)
        cg = [self.corr(moving, thp, (c, 0.0, 0.0)) for c in GRID]
        c0g = float(GRID[int(np.argmax(cg))])

        def f(v):
            return -self.corr(moving, thp, (v[0], v[1] / SCALE, v[2] / SCALE))

        res = minimize(f, [c0g, 0.0, 0.0], method="Powell",
                       bounds=[(-C0_BOUND, C0_BOUND), (-C_BOUND * SCALE, C_BOUND * SCALE),
                               (-C_BOUND * SCALE, C_BOUND * SCALE)],
                       options=dict(xtol=1e-4, ftol=1e-9, maxiter=2000))
        p = (float(res.x[0]), float(res.x[1] / SCALE), float(res.x[2] / SCALE))
        return p, self.corr(moving, thp, p), c0g


def disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


# ------------------------------------------------------------------ main ----
def main():
    nii = nib.load(str(E / f"{EXP}.nii.gz"))
    raw = np.asarray(nii.dataobj, dtype=np.float64)
    data = raw[:, :, 0, :]
    mask = np.asarray(nib.load(str(MASK_PATH)).dataobj).reshape(128, 128) > 0
    dil = ndi.binary_dilation(mask, structure=disk(DILATE_PX))
    reg = Reg(mask, dil)
    xc, yc = reg.xc, reg.yc
    print(f"centroid xc={xc:.3f} yc={yc:.3f}; mask {mask.sum()} vox, dilated {dil.sum()}")

    rows = list(csv.DictReader(open(E / "acquisition_rows.csv")))
    b = np.array([float(r["acq_b"]) for r in rows])
    g = np.array([[float(r["acq_x"]), float(r["acq_y"]), float(r["acq_z"])] for r in rows])
    D = np.array([float(r["acq_deltas_us"]) for r in rows]) / 1000.0
    nv = len(rows)
    assert nv == 52 and data.shape[2] == 52
    is_b0 = b == 0
    b0m = data[:, :, is_b0].mean(axis=2)
    dw = np.nonzero(~is_b0)[0]

    # ---- synthetic test ---------------------------------------------------
    pt = (2.5, 0.02, -0.03)
    synth = {}
    for name, src in (("mean_b0", b0m), ("single_b0_vs_mean_b0", None)):
        if src is not None:
            moving = forward_shift(src, pt, xc, yc)
            target = src
        else:
            first_b0 = data[:, :, np.nonzero(is_b0)[0][0]]
            moving = forward_shift(first_b0, pt, xc, yc)
            target = b0m
        p, c, c0g = reg.register(moving, target)
        err = np.array(p) - np.array(pt)
        synth[name] = dict(true=pt, recovered=p, error=err.tolist(), corr=c, grid_c0=c0g)
        print(f"synthetic[{name}] recovered {np.round(p, 4)} err {np.round(err, 4)} corr {c:.5f}")
    # round-trip of the model itself (no registration)
    rt = correct(forward_shift(b0m, pt, xc, yc), pt, xc, yc)
    rt_err = float(np.abs(rt - b0m)[dil].max() / b0m.max())
    synth["roundtrip_max_abs_err_over_max"] = rt_err
    print(f"forward/correct round-trip max err (dilated mask) / max signal: {rt_err:.2e}")

    # ---- partner map ------------------------------------------------------
    def partner40(v):
        c = np.nonzero((D == 40) & (b == b[v]) & np.all(g == g[v], axis=1))[0]
        assert len(c) == 1, (v, c)
        return int(c[0])

    P = np.full((nv, 3), np.nan)       # two-stage
    PA = np.full((nv, 3), np.nan)      # direct to b0
    corr_b = np.full(nv, np.nan)
    corr_a = np.full(nv, np.nan)
    target_name = [""] * nv
    corrected = data.copy()

    # direct alternative
    for v in dw:
        pa, _, _ = reg.register(data[:, :, v], b0m)
        PA[v] = pa
    # stage A
    for v in dw[D[dw] == 40]:
        p, c, _ = reg.register(data[:, :, v], b0m)
        P[v] = p
        corr_a[v] = c
        corr_b[v] = reg.corr(data[:, :, v], hp(b0m), (0, 0, 0))
        target_name[v] = "mean_b0"
        corrected[:, :, v] = correct(data[:, :, v], p, xc, yc)
    # stage B
    for v in dw[D[dw] == 15]:
        t = partner40(v)
        tgt = corrected[:, :, t]
        p, c, _ = reg.register(data[:, :, v], tgt)
        P[v] = p
        corr_a[v] = c
        corr_b[v] = reg.corr(data[:, :, v], hp(tgt), (0, 0, 0))
        target_name[v] = f"corrected_vol{t + 1}"
        corrected[:, :, v] = correct(data[:, :, v], p, xc, yc)
        print(f"vol {v + 1:2d} b{int(b[v])} D15 -> c0 {p[0]:+.2f} cx {p[1]:+.3f} cy {p[2]:+.3f} "
              f"corr {corr_b[v]:.3f}->{c:.3f}")

    # ---- outputs ------------------------------------------------------------
    hdr = nii.header.copy()
    out4 = raw.copy()
    out4[:, :, 0, :] = corrected
    nib.save(nib.Nifti1Image(out4.astype(np.float32), nii.affine, hdr),
             str(OUT / f"{EXP}_ec.nii.gz"))
    assert np.array_equal(out4[:, :, 0, is_b0], raw[:, :, 0, is_b0])

    with open(OUT / "eddy_params.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["volume", "b", "delta_ms", "gx", "gy", "gz", "target", "c0", "cx", "cy",
                    "corr_before", "corr_after", "direct_c0", "direct_cx", "direct_cy"])
        for v in range(nv):
            if is_b0[v]:
                w.writerow([v + 1, int(b[v]), D[v], *g[v], "none (b0)"] + [""] * 8)
            else:
                w.writerow([v + 1, int(b[v]), D[v], *g[v], target_name[v],
                            *[f"{x:.6f}" for x in P[v]], f"{corr_b[v]:.6f}",
                            f"{corr_a[v]:.6f}", *[f"{x:.6f}" for x in PA[v]]])

    spec = dict(SPEC, centroid_px=[xc, yc], synthetic_test=synth,
                n_volumes=nv, n_b0=int(is_b0.sum()), n_dw=int(len(dw)))
    json.dump(spec, open(OUT / "eddy_params.json", "w"), indent=2)

    # ============================================================== QC ======
    sel15 = dw[D[dw] == 15]
    sel40 = dw[D[dw] == 40]
    summary = {"synthetic": synth}

    # --- params vs gradient --------------------------------------------------
    G = g / 1000.0 * np.sqrt(b / (D - DELTA_SMALL_MS / 3.0))[:, None]   # sqrt(s/mm2/ms)
    fits = {}
    axn = ["x (read)", "y (phase)", "z (slice)"]
    fig, axs = plt.subplots(3, 3, figsize=(13, 10), sharex="col")
    for pi, pname in enumerate(["c0 (px)", "cx", "cy"]):
        for ai in range(3):
            ax = axs[pi, ai]
            for sel, mk, col, lab in ((sel15, "o", "tab:red", "Δ15"),
                                      (sel40, "s", "tab:blue", "Δ40")):
                ax.scatter(G[sel, ai], P[sel, pi], marker=mk, c=col, s=28, alpha=.8, label=lab)
            ax.axhline(0, c="k", lw=.5)
            ax.axvline(0, c="k", lw=.5)
            if pi == 2:
                ax.set_xlabel(f"G_{axn[ai]} ∝ g·sqrt(b/(Δ−δ/3))")
            if ai == 0:
                ax.set_ylabel(pname)
    axs[0, 0].legend()
    for pi, pname in enumerate(["c0", "cx", "cy"]):
        for sel, lab in ((sel15, "D15"), (sel40, "D40")):
            A = np.column_stack([np.ones(len(sel)), G[sel]])
            coef, *_ = np.linalg.lstsq(A, P[sel, pi], rcond=None)
            pred = A @ coef
            ss_res = ((P[sel, pi] - pred) ** 2).sum()
            ss_tot = ((P[sel, pi] - P[sel, pi].mean()) ** 2).sum()
            fits[f"{pname}_{lab}"] = dict(a=float(coef[0]), kx=float(coef[1]), ky=float(coef[2]),
                                          kz=float(coef[3]), R2=float(1 - ss_res / ss_tot),
                                          n=int(len(sel)))
    fig.suptitle("c0 R² (linear in G_x,G_y,G_z): "
                 f"Δ15 {fits['c0_D15']['R2']:.2f}, Δ40 {fits['c0_D40']['R2']:.2f}")
    fig.tight_layout()
    fig.savefig(QC / "params_vs_gradient.png", dpi=130)
    plt.close(fig)
    summary["gradient_fits"] = fits
    for k, v in fits.items():
        print(f"fit {k}: a={v['a']:+.3f} kx={v['kx']:+.3f} ky={v['ky']:+.3f} kz={v['kz']:+.3f} "
              f"R2={v['R2']:.3f}")

    # --- ratio maps -----------------------------------------------------------
    dirs = []
    for v in np.nonzero((D == 40) & (b == 1000))[0]:
        dirs.append(g[v])
    dirs = np.array(dirs)
    xs, ys = slice(30, 91), slice(38, 81)
    ratio_stats = {}
    for bb in (1000, 2500):
        fig, axs = plt.subplots(2, 6, figsize=(18, 6.2))
        for j, dvec in enumerate(dirs):
            v40 = [v for v in sel40 if b[v] == bb and np.all(g[v] == dvec)][0]
            v15 = [v for v in sel15 if b[v] == bb and np.all(g[v] == dvec)][0]
            for r, (a40, a15, lab) in enumerate(((data[:, :, v40], data[:, :, v15], "before"),
                                                 (corrected[:, :, v40], corrected[:, :, v15],
                                                  "after"))):
                R = np.where(mask, a40 / np.maximum(a15, 1e-9), np.nan)
                ax = axs[r, j]
                im = ax.imshow(R[xs, ys].T, cmap="RdBu_r", vmin=0.6, vmax=1.4, origin="lower",
                               extent=(30 - .5, 90 + .5, 38 - .5, 80 + .5))
                ax.set_title(f"{lab}  g=({dvec[0]:.0f},{dvec[1]:.0f},{dvec[2]:.0f})", fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
                yy = np.arange(128)[None, :] * np.ones((128, 1))
                dors = mask & (yy > 64)
                vent = mask & (yy < 58)
                md = float(np.median((a40 / np.maximum(a15, 1e-9))[dors]))
                mv = float(np.median((a40 / np.maximum(a15, 1e-9))[vent]))
                ratio_stats.setdefault(f"b{bb}", {}).setdefault(f"dir{j + 1}", {})[lab] = \
                    dict(g=dvec.tolist(), dorsal=md, ventral=mv)
        fig.colorbar(im, ax=axs, shrink=.8, label="S(Δ40)/S(Δ15)")
        fig.suptitle(f"b = {bb}: S(Δ40)/S(Δ15) in brain mask; top before, bottom after")
        fig.savefig(QC / f"ratio_per_direction_b{bb}_before_after.png", dpi=110)
        plt.close(fig)
    summary["ratio_medians"] = ratio_stats
    for bk, dd in ratio_stats.items():
        for dk, vv in dd.items():
            print(f"ratio {bk} {dk} g={np.round(vv['before']['g'])}: dorsal "
                  f"{vv['before']['dorsal']:.3f}->{vv['after']['dorsal']:.3f}  ventral "
                  f"{vv['before']['ventral']:.3f}->{vv['after']['ventral']:.3f}")

    # --- edges overlay ---------------------------------------------------------
    worst = sel15[np.argsort(corr_b[sel15])[:4]]
    fig, axs = plt.subplots(2, 4, figsize=(16, 8.4))
    for j, v in enumerate(worst):
        t = partner40(v)
        tgt = corrected[:, :, t]
        thp = hp(tgt)
        lv = 0.35 * thp[dil].std()
        for r, (img, lab) in enumerate(((data[:, :, v], "before"), (corrected[:, :, v], "after"))):
            ax = axs[r, j]
            ax.imshow(img[xs, ys].T, cmap="gray", origin="lower",
                      extent=(30 - .5, 90 + .5, 38 - .5, 80 + .5))
            ax.contour(np.arange(30, 91), np.arange(38, 81), thp[xs, ys].T, levels=[-lv, lv],
                       colors=["cyan", "yellow"], linewidths=.8)
            cc = corr_b[v] if r == 0 else corr_a[v]
            ax.set_title(f"vol {v + 1} b{int(b[v])} {lab}  r={cc:.3f}", fontsize=9)
    fig.suptitle("Δ15 worst-before volumes: target HP contours (±0.35σ; cyan −, yellow +) "
                 "over moving image")
    fig.tight_layout()
    fig.savefig(QC / "edges_overlay.png", dpi=110)
    plt.close(fig)

    # --- summary stats -----------------------------------------------------------
    for dl, sel in ((15, sel15), (40, sel40)):
        print(f"D{dl}: c0 [{P[sel, 0].min():+.2f},{P[sel, 0].max():+.2f}] "
              f"cx [{P[sel, 1].min():+.3f},{P[sel, 1].max():+.3f}] "
              f"cy [{P[sel, 2].min():+.3f},{P[sel, 2].max():+.3f}]")
        top = sel[np.argsort(-np.abs(P[sel, 0]))[:5]]
        for v in top:
            print(f"   vol {v + 1} b{int(b[v])} g={g[v]} c0 {P[v, 0]:+.2f} cx {P[v, 1]:+.3f} "
                  f"cy {P[v, 2]:+.3f}")
        print(f"   median corr before/after {np.median(corr_b[sel]):.3f}/{np.median(corr_a[sel]):.3f}")
        for bb in (1000, 2500, 4000, 6000):
            s2 = sel[b[sel] == bb]
            print(f"   b{bb}: median corr {np.median(corr_b[s2]):.3f}->{np.median(corr_a[s2]):.3f}"
                  f"  min after {corr_a[s2].min():.3f}")
    dd = np.abs(P[dw, 0] - PA[dw, 0])
    for dl in (15, 40):
        s = dw[D[dw] == dl]
        print(f"direct-vs-two-stage |dc0| D{dl}: median {np.median(np.abs(P[s, 0] - PA[s, 0])):.3f} "
              f"max {np.abs(P[s, 0] - PA[s, 0]).max():.3f}")
    print(f"direct-vs-two-stage |dc0| all: median {np.median(dd):.3f}")
    atb = [(int(v + 1), P[v].round(3).tolist()) for v in dw
           if abs(abs(P[v, 1]) - C_BOUND) < 1e-3 or abs(abs(P[v, 2]) - C_BOUND) < 1e-3
           or abs(abs(P[v, 0]) - C0_BOUND) < 1e-2]
    print("at bounds:", atb)
    summary["at_bounds"] = atb
    json.dump(summary, open(QC / "qc_summary.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
