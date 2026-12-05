"""Figures and model comparison for the neuropil-model fits of CDMD (run after fit_cdmd.py).

1. Posterior PDFs, one figure per variable (PNG + PDF): per ROI, the pooled posterior density of every subject
   (mean of the voxel posterior marginals), the cohort mean, the histogram of voxel posterior means, and the prior.
2. Brain slices per variable for every fitted subject (posterior mean + posterior SD; orthogonal views and an axial montage),
   plus S0 / chi2 / n_eff, and a one-slice-per-subject cohort montage per variable.
3. Goodness of fit against the closed-cell MADI library (madi_cdmd_d8_D19-49_rhoV2x) with the SAME likelihood
   (linear residual, sigma_m = 0.010934, S0 free; fixed-S0 MADI also reported): per-voxel chi2 maps/histograms and
   ROI medians.
4. Joint-vs-separate Delta test on ROI-median signals (the analogue of the closed-cell test in FINDINGS.md):
   chi2(A8 joint) - chi2(Delta19 only) - chi2(Delta49 only), both models, sigma_m units. Also an AIC-form parameter
   penalty (neuropil 6 free vs MADI 4), posterior contraction vs the prior, and Delta19-only vs Delta49-only drift.
5. Exchange time tau_ex = 1/k_ne = r_n/(2 kappa_m) (r_n = 0.5 um): quantile maps (median, 5th/95th percentile) from
   the kappa_m quantiles, pooled tau_ex posteriors per ROI (pdf_tau_ex) and outputs/realdata/cdmd_tau_ex_summary.json.
   No mean map: E[tau_ex] is infinite under a prior that includes kappa_m = 0.

  python -m analysis.neuropil_waveform_pilot.realdata.figures_cdmd --slice-subject sub-001
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

from analysis.neuropil_waveform_pilot.realdata import fit_cdmd as F  # noqa: E402
from analysis.neuropil_waveform_pilot.stage2 import common as C  # noqa: E402

FIG = C.PILOT / "figures" / "realdata"
SUMDIR = F.OUT.parent
MADI_LIB = F.ROOT / "data" / "libraries" / "madi_cdmd_d8_D19-49_rhoV2x.npz"
ROI_PLOT = ["cortical_GM", "cerebral_WM", "deep_GM", "cerebellar_GM"]
ROI_COL = dict(cortical_GM="C3", cerebral_WM="C0", deep_GM="C2", cerebellar_GM="C1", ventricles_CSF="0.5")
UNITS = dict(v_i="[-]", phi_soma="[-]", R_s="[um]", kappa_m="[um/ms]", D_i="[um$^2$/ms]")
NICE = dict(v_i="intracellular fraction v_i", phi_soma="soma fraction phi_soma", R_s="soma radius R_s",
            kappa_m="permeability kappa_m", D_i="intrinsic diffusivity D_i")


def subjects():
    return sorted(p.name for p in F.OUT.glob("sub-*") if (p / f"{p.name}_summary.json").exists())


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 1. posterior PDFs
def fig_pdfs(subs):
    centers = (np.arange(F.NB) + 0.5) / F.NB
    arrs = {s: np.load(F.OUT / s / f"{s}_roi_arrays.npz") for s in subs}
    for i, p in enumerate(C.PARAMS):
        x = C.LO[i] + centers * C.SPAN[i]
        bw = C.SPAN[i] / F.NB
        fig, axs = plt.subplots(1, len(ROI_PLOT), figsize=(4.2 * len(ROI_PLOT), 3.6), sharey=False)
        for ax, roi in zip(axs, ROI_PLOT):
            dens = []
            for s in subs:
                k = f"{roi}__pooled_hist"
                if k not in arrs[s].files:
                    continue
                d = arrs[s][k][i] / bw
                dens.append(d)
                ax.plot(x, d, color=ROI_COL[roi], alpha=0.25, lw=0.8)
            if dens:
                ax.plot(x, np.mean(dens, 0), color=ROI_COL[roi], lw=2.4, label=f"pooled posterior ({len(dens)} subj.)")
                pm = np.concatenate([arrs[s][f"{roi}__post_mean"][:, i] for s in subs if f"{roi}__post_mean" in arrs[s].files])
                ax.hist(pm, bins=np.linspace(C.LO[i], C.HI[i], F.NB + 1), density=True, histtype="step", color="k",
                        lw=1.0, label="voxel posterior means")
            ax.axhline(1.0 / C.SPAN[i], color="0.4", ls="--", lw=1, label="prior (uniform)")
            ax.set_xlim(C.LO[i], C.HI[i])
            ax.set_xlabel(f"{p} {UNITS[p]}")
            ax.set_title(roi.replace("_", " "))
            if p == "kappa_m":
                sec = ax.secondary_xaxis("top", functions=(lambda k: 4000 * k, lambda q: q / 4000))
                sec.set_xlabel("k_ne [1/s]", fontsize=8)
        axs[0].set_ylabel("probability density")
        axs[0].legend(fontsize=7, loc="upper right")
        fig.suptitle(f"CDMD, neuropil model, A8 (Delta 19+49 ms): {NICE[p]}", y=1.04)
        fig.tight_layout()
        save(fig, f"pdf_{p}")
    # overview: cohort-mean pooled PDFs, all ROIs per variable
    fig, axs = plt.subplots(1, 5, figsize=(21, 3.6))
    for i, (ax, p) in enumerate(zip(axs, C.PARAMS)):
        x = C.LO[i] + centers * C.SPAN[i]
        bw = C.SPAN[i] / F.NB
        for roi in ROI_PLOT + ["ventricles_CSF"]:
            ds = [arrs[s][f"{roi}__pooled_hist"][i] / bw for s in subs if f"{roi}__pooled_hist" in arrs[s].files]
            if ds:
                ax.plot(x, np.mean(ds, 0), color=ROI_COL[roi], lw=2, ls="--" if roi == "ventricles_CSF" else "-",
                        label=roi.replace("_", " "))
        ax.axhline(1.0 / C.SPAN[i], color="0.4", ls=":", lw=1)
        ax.set_xlabel(f"{p} {UNITS[p]}")
        ax.set_xlim(C.LO[i], C.HI[i])
    axs[0].set_ylabel("pooled posterior density")
    axs[0].legend(fontsize=7)
    fig.suptitle(f"CDMD neuropil-model posteriors by region (cohort mean of {len(subs)} subjects; dotted = prior)", y=1.03)
    fig.tight_layout()
    save(fig, "pdf_overview")


# ---------------------------------------------------------------- 2. slices
def canon(path):
    img = nib.as_closest_canonical(nib.load(path))
    return np.asarray(img.dataobj, np.float32), img.header.get_zooms()[:3]


def _show(ax, sl, vmin, vmax, cmap, aspect):
    im = ax.imshow(np.rot90(sl), vmin=vmin, vmax=vmax, cmap=cmap, aspect=aspect, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def ortho_and_montage(sub, name, title, vmin, vmax, cmap, sd_name=None, sd_max=None, label="",
                      row_pre=("posterior mean ", "posterior SD ")):
    d = F.OUT / sub
    v, z = canon(d / name)
    mask = v != 0
    if not mask.any():
        return
    ci = [int(np.median(np.nonzero(mask.any(axis=tuple(a for a in range(3) if a != k)))[0])) for k in range(3)]
    zs = np.nonzero(mask.any(axis=(0, 1)))[0]
    axial = np.linspace(zs[int(0.2 * len(zs))], zs[int(0.85 * len(zs))], 6).astype(int)
    rows = 2 if sd_name else 1
    fig, axs = plt.subplots(rows, 9, figsize=(20, 2.6 * rows + 0.6), squeeze=False)
    for r in range(rows):
        if r == 0:
            arr, lo, hi, cm = v, vmin, vmax, cmap
        else:
            arr, _ = canon(d / sd_name)
            lo, hi, cm = 0, sd_max, "magma"
        arr = np.where(mask, arr, np.nan)
        views = [(arr[ci[0], :, :], z[2] / z[1]), (arr[:, ci[1], :], z[2] / z[0]), (arr[:, :, ci[2]], z[1] / z[0])]
        for k, (sl, asp) in enumerate(views):
            im = _show(axs[r, k], sl, lo, hi, cm, asp)
        for k, zz in enumerate(axial):
            _show(axs[r, 3 + k], arr[:, :, zz], lo, hi, cm, z[1] / z[0])
            axs[r, 3 + k].set_title(f"z={zz}", fontsize=7)
        cb = fig.colorbar(im, ax=axs[r, :], fraction=0.012, pad=0.01)
        pre = "" if not sd_name else row_pre[r]
        cb.set_label(pre + label, fontsize=8)
    axs[0, 0].set_title("sagittal", fontsize=8)
    axs[0, 1].set_title("coronal", fontsize=8)
    axs[0, 2].set_title("axial", fontsize=8)
    fig.suptitle(f"{sub}: {title}", y=1.02)
    save(fig, f"slices_{sub}_{Path(name).name.replace('.nii.gz', '').replace(sub + '_A8_', '').replace(sub + '_', '')}")


def fig_slices(sub):
    rng = dict(v_i=(0.45, 0.88), phi_soma=(0, 1), R_s=(3, 10), kappa_m=(0, 0.06), D_i=(1.5, 3.0))
    sdmax = dict(v_i=0.12, phi_soma=0.3, R_s=2.0, kappa_m=0.018, D_i=0.45)
    for p in C.PARAMS:
        ortho_and_montage(sub, f"{sub}_A8_{p}_mean.nii.gz", NICE[p], *rng[p], "viridis",
                          f"{sub}_A8_{p}_sd.nii.gz", sdmax[p], f"{p} {UNITS[p]}")
    ortho_and_montage(sub, f"{sub}_A8_k_ne_per_s_mean.nii.gz", "neurite/soma -> ECS exchange rate k_ne = 4000 kappa_m",
                      0, 240, "viridis", label="posterior mean k_ne [1/s]")
    ortho_and_montage(sub, f"{sub}_A8_S0.nii.gz", "S0 at the library MAP (apparent tissue signal fraction)", 0.6, 1.2,
                      "cividis", label="S0 [-]")
    ortho_and_montage(sub, f"{sub}_A8_chi2.nii.gz", "best-fit chi2 (sigma_m units, 9 shells, 6 free)", 0, 15, "inferno",
                      label="chi2")
    ortho_and_montage(sub, f"{sub}_A8_ess.nii.gz", "library n_eff", 0, 20000, "cividis", label="n_eff")
    tau_maps(sub)
    ortho_and_montage(sub, f"{sub}_A8_tau_ex_ms_q50.nii.gz",
                      "exchange time tau_ex = 1/k_ne = r_n/(2 kappa_m) (top: posterior median; bottom: 95th percentile)",
                      0, 50, "viridis", f"{sub}_A8_tau_ex_ms_q95.nii.gz", 200, "tau_ex [ms]",
                      row_pre=("posterior median ", "posterior 95th pct "))


# ---------------------------------------------------------------- tau_ex = 1 / k_ne (intra-neurite residence time)
TAU_PER_KAPPA = 0.25   # ms * um/ms: tau_ex [ms] = r_n / (2 kappa_m) with r_n = 0.5 um, i.e. 1000 / (4000 kappa_m)
TAU_CAP = 1000.0       # ms; kappa_m < 2.5e-4 um/ms (k_ne < 1 s^-1) is written as 1000 ms ("no exchange resolvable")


def kappa_to_tau(k):
    return np.minimum(TAU_PER_KAPPA / np.maximum(k, TAU_PER_KAPPA / TAU_CAP), TAU_CAP)


def tau_maps(sub):
    """tau_ex quantile NIfTIs from the kappa_m quantiles (monotone map, so quantiles transform exactly; the posterior
    mean of tau_ex is not finite under a prior that includes kappa_m = 0, so no mean map is written)."""
    d = F.OUT / sub
    for qk, qt in (("q95", "q05"), ("q50", "q50"), ("q05", "q95")):
        img = nib.load(d / f"{sub}_A8_kappa_m_{qk}.nii.gz")
        k = np.asarray(img.dataobj, np.float32)
        m = np.asarray(nib.load(d / f"{sub}_A8_chi2.nii.gz").dataobj) != 0
        t = np.where(m, kappa_to_tau(k), 0).astype(np.float32)
        nib.save(nib.Nifti1Image(t, img.affine, img.header), d / f"{sub}_A8_tau_ex_ms_{qt}.nii.gz")


def tau_from_hist(h):
    """Pooled kappa histogram (nb,) over [0, 0.06] -> tau_ex quantiles (median, 5 %, 95 %) and P(tau > 100 ms)."""
    k = C.PARAMS.index("kappa_m")
    h = h / h.sum()
    nb = len(h)
    edges = np.linspace(C.LO[k], C.HI[k], nb + 1)
    q = np.interp((0.5, 0.95, 0.05), np.concatenate([[0.0], np.cumsum(h)]), edges)  # piecewise-linear CDF inversion
    kc = TAU_PER_KAPPA / 100.0  # kappa below which tau > 100 ms
    j = int(np.floor(kc / (edges[1] - edges[0])))
    p100 = h[:j].sum() + h[j] * (kc - edges[j]) / (edges[1] - edges[0])
    return dict(median_ms=float(kappa_to_tau(q[0])), p05_ms=float(kappa_to_tau(q[1])), p95_ms=float(kappa_to_tau(q[2])),
                P_tau_above_100ms=float(p100))


def fig_pdf_tau(subs):
    """Pooled posterior of tau_ex per ROI, as probability per decade of tau (log axis), with the implied prior."""
    k = C.PARAMS.index("kappa_m")
    nb = F.NB
    edges = np.linspace(C.LO[k], C.HI[k], nb + 1)
    te = TAU_PER_KAPPA / np.maximum(edges, 1e-12)
    te[0] = TAU_CAP                          # first kappa bin [0, 0.001) -> tau [250 ms, inf): drawn up to the cap
    dlog = np.log10(te[:-1]) - np.log10(te[1:])
    tc = np.sqrt(te[:-1] * te[1:])
    prior = (1.0 / nb) / dlog
    arrs = {s: np.load(F.OUT / s / f"{s}_roi_arrays.npz") for s in subs}
    fig, axs = plt.subplots(1, len(ROI_PLOT), figsize=(4.2 * len(ROI_PLOT), 3.6))
    out = {}
    for ax, roi in zip(axs, ROI_PLOT):
        hs = [arrs[s][f"{roi}__pooled_hist"][k] / arrs[s][f"{roi}__pooled_hist"][k].sum() for s in subs
              if f"{roi}__pooled_hist" in arrs[s].files]
        for h in hs:
            ax.step(tc, h / dlog, where="mid", color=ROI_COL[roi], alpha=0.3, lw=0.8)
        hm = np.mean(hs, 0)
        ax.step(tc, hm / dlog, where="mid", color=ROI_COL[roi], lw=2.2, label=f"pooled posterior ({len(hs)} subj.)")
        ax.step(tc, prior, where="mid", color="0.4", ls="--", lw=1, label="prior (uniform in kappa_m)")
        t = tau_from_hist(hm)
        out[roi] = dict(t, per_subject=[tau_from_hist(h) for h in hs])
        ax.axvline(t["median_ms"], color=ROI_COL[roi], ls=":", lw=1.2)
        ax.set_xscale("log")
        ax.set_xlim(TAU_PER_KAPPA / C.HI[k], TAU_CAP)
        ax.set_xlabel("tau_ex = 1/k_ne [ms]")
        ax.set_title(f"{roi.replace('_', ' ')}\nmedian {t['median_ms']:.1f} ms, 90% [{t['p05_ms']:.1f}, "
                     f"{'>' if t['p95_ms'] >= 250 else ''}{min(t['p95_ms'], 250):.0f}] ms", fontsize=9)
    axs[0].set_ylabel("posterior probability per decade of tau_ex")
    axs[0].legend(fontsize=7)
    pr = tau_from_hist(np.ones(nb))
    fig.suptitle("CDMD, neuropil model, A8 (Delta 19+49 ms): exchange time tau_ex = r_n/(2 kappa_m); prior median "
                 f"{pr['median_ms']:.1f} ms, 90% [{pr['p05_ms']:.1f}, {pr['p95_ms']:.0f}] ms; "
                 "rightmost step = kappa_m < 0.001 (tau_ex > 250 ms)", y=1.06, fontsize=10)
    fig.tight_layout()
    save(fig, "pdf_tau_ex")
    (SUMDIR / "cdmd_tau_ex_summary.json").write_text(json.dumps(C.jsonable(dict(
        definition="tau_ex = 1/k_ne = r_n/(2 kappa_m), r_n = 0.5 um (intra-neurite residence time); quantiles from the "
                   "pooled (voxel-averaged) kappa_m posterior. The kappa_m box [0, 0.06] caps tau_ex >= 4.17 ms, so the lower "
                   "end is prior-imposed.",
        prior=tau_from_hist(np.ones(F.NB)),
        rois=out)), indent=1))
    return out


def fig_cohort_montage(subs):
    rng = dict(v_i=(0.45, 0.88), phi_soma=(0, 1), R_s=(3, 10), kappa_m=(0, 0.06), D_i=(1.5, 3.0), tau_ex=(0, 50))
    items = [(p, f"{p}_mean", f"posterior mean {p} {UNITS[p]}", NICE[p]) for p in C.PARAMS]
    items.append(("tau_ex", "tau_ex_ms_q50", "posterior median tau_ex [ms]", "exchange time tau_ex = 1/k_ne"))
    for p, suffix, cblab, nice in items:
        n = len(subs)
        cols = min(7, n)
        rows = int(np.ceil(n / cols))
        fig, axs = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.9 * rows), squeeze=False)
        im = None
        for a, s in zip(axs.flat, subs):
            v, z = canon(F.OUT / s / f"{s}_A8_{suffix}.nii.gz")
            m = v != 0
            zs = np.nonzero(m.any(axis=(0, 1)))[0]
            zz = zs[int(0.6 * len(zs))]
            im = _show(a, np.where(m[:, :, zz], v[:, :, zz], np.nan), *rng[p], "viridis", z[1] / z[0])
            a.set_title(s, fontsize=8)
        for a in list(axs.flat)[n:]:
            a.axis("off")
        cb = fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01)
        cb.set_label(cblab)
        fig.suptitle(f"CDMD cohort, neuropil model: {nice} (one axial slice per subject)", y=1.01)
        save(fig, f"cohort_axial_{p}")


# ---------------------------------------------------------------- 3./4. closed-cell MADI comparison
def madi_lib():
    z = np.load(MADI_LIB, allow_pickle=True)
    bl = list(z["b_values"])
    nb = len(bl)
    cols = [(0 if D == 19 else 1) * nb + bl.index(float(b)) for D, b, _ in F.SHELLS]
    keep = ~z["is_free_water"]
    return z["vectors"][keep][:, cols].astype(np.float64), dict(kio=z["kios"][keep], rho=z["rhos"][keep], V=z["Vs"][keep])


def chi2_lib(Y, L, subset, free_s0=True, chunk=1000):
    """Best-entry chi2 (sigma_m units) of library L (E, 9) for signals Y (V, 9) on the given shells."""
    w = 1.0 / F.SIGMA_M ** 2
    Ls = L[:, subset]
    out = np.empty(Y.shape[0])
    arg = np.empty(Y.shape[0], int)
    A = (Ls ** 2).sum(1)
    for s in range(0, Y.shape[0], chunk):
        y = Y[s:s + chunk][:, subset]
        yy = (y ** 2).sum(1)
        Bm = y @ Ls.T                                 # (v, E)
        if free_s0:
            red = Bm ** 2 / A[None, :]
            j = red.argmax(1)
            out[s:s + chunk] = w * (yy - red[np.arange(len(j)), j])
        else:
            sse = yy[:, None] - 2 * Bm + A[None, :]
            j = sse.argmin(1)
            out[s:s + chunk] = w * sse[np.arange(len(j)), j]
        arg[s:s + chunk] = j
    return out, arg


N_CMP = 5000  # voxels per ROI per subject for the MADI chi2 comparison (dense 74k-entry search is the cost)
PRIOR_SD = C.SPAN / np.sqrt(12.0)


def contraction(subs):
    """How far the data move each parameter away from the uniform prior, per ROI (cohort)."""
    out = {}
    for r in ROI_PLOT + ["ventricles_CSF"]:
        sd, pm_roi, hist = [], [], []
        for s in subs:
            a = np.load(F.OUT / s / f"{s}_roi_arrays.npz")
            if f"{r}__post_sd" not in a.files:
                continue
            sd.append(a[f"{r}__post_sd"])
            pm_roi.append(np.median(a[f"{r}__post_mean"], 0))
            hist.append(a[f"{r}__pooled_hist"] / a[f"{r}__pooled_hist"].sum(1, keepdims=True))
        if not sd:
            continue
        sd, pm_roi, hist = np.concatenate(sd), np.array(pm_roi), np.mean(hist, 0)
        k = C.PARAMS.index("kappa_m")
        nb = hist.shape[1]
        out[r] = dict(
            median_post_sd_over_prior_sd={p: float(np.median(sd[:, i]) / PRIOR_SD[i]) for i, p in enumerate(C.PARAMS)},
            between_subject_mean_of_roi_median={p: float(pm_roi[:, i].mean()) for i, p in enumerate(C.PARAMS)},
            between_subject_sd_of_roi_median={p: float(pm_roi[:, i].std(ddof=1)) if len(pm_roi) > 1 else None
                                              for i, p in enumerate(C.PARAMS)},
            pooled_P_kappa_below_0p01=float(hist[k, :int(round(0.01 / C.SPAN[k] * nb))].sum()),
            prior_P_kappa_below_0p01=0.01 / C.SPAN[k],
            pooled_P_kappa_below_0p005=float(hist[k, :int(round(0.005 / C.SPAN[k] * nb))].sum()),
            n_subjects=len(pm_roi))
    return out


def window_drift(subs):
    """Delta-window test: posterior means from Delta-19-only vs Delta-49-only fits (subjects fitted with --separate)."""
    out = {}
    for s in subs:
        a = np.load(F.OUT / s / f"{s}_roi_arrays.npz")
        for r in ROI_PLOT:
            if f"{r}__post_mean_D19" not in a.files:
                continue
            d = a[f"{r}__post_mean_D49"] - a[f"{r}__post_mean_D19"]
            out.setdefault(s, {})[r] = dict(
                median_D49_minus_D19={p: float(np.median(d[:, i])) for i, p in enumerate(C.PARAMS)},
                median_D49_minus_D19_over_prior_sd={p: float(np.median(d[:, i]) / PRIOR_SD[i]) for i, p in enumerate(C.PARAMS)},
                median_joint_post_sd={p: float(np.median(a[f"{r}__post_sd"][:, i])) for i, p in enumerate(C.PARAMS)},
                median_chi2_D19_5shells=float(np.median(a[f"{r}__chi2_D19"])),
                median_chi2_D49_4shells=float(np.median(a[f"{r}__chi2_D49"])),
                median_chi2_joint_9shells=float(np.median(a[f"{r}__chi2"])))
    return out


def model_comparison(subs, slice_sub):
    L, lp = madi_lib()
    TH, S = F.build_bank()
    n = F.N_USED
    TH, S = TH[:n], S[:n].astype(np.float64)
    res = dict(likelihood="linear, sigma_m = 0.010934, per-Delta b0 normalisation; neuropil S0 free (6 free incl. S0); "
                          "MADI closed-cell rhoV2x library without free-water entry, S0 free (4 free) and fixed (3 free)",
               subjects={}, roi_median_signal_test={})
    res["voxel_subsample_per_roi_per_subject"] = N_CMP
    res["penalty_note"] = ("chi2 + 2k (AIC form, k = free parameters incl. S0: neuropil 6, MADI S0-free 4); sigma_m is the "
                           "project tolerance, not a measured noise SD, so the penalised numbers are indicative only")
    roi_chi = {r: dict(neuropil=[], madi_free=[], madi_fixed=[]) for r in ROI_PLOT}
    rng = np.random.default_rng(F.SEED)
    for s in subs:
        a = np.load(F.OUT / s / f"{s}_roi_arrays.npz")
        res["subjects"][s] = {}
        res["roi_median_signal_test"][s] = {}
        for r in ROI_PLOT:
            if f"{r}__signal" not in a.files:
                continue
            Yall = a[f"{r}__signal"].astype(np.float64)
            pick = np.sort(rng.choice(len(Yall), N_CMP, replace=False)) if len(Yall) > N_CMP else np.arange(len(Yall))
            Y = Yall[pick]
            cn = a[f"{r}__chi2"][pick]
            cm, _ = chi2_lib(Y, L, F.SUBSETS["A8"], True)
            cf, _ = chi2_lib(Y, L, F.SUBSETS["A8"], False)
            roi_chi[r]["neuropil"].append(cn)
            roi_chi[r]["madi_free"].append(cm)
            roi_chi[r]["madi_fixed"].append(cf)
            res["subjects"][s][r] = dict(median_chi2_neuropil=float(np.median(cn)), median_chi2_madi_freeS0=float(np.median(cm)),
                                         median_chi2_madi_fixedS0=float(np.median(cf)),
                                         frac_voxels_neuropil_better_than_madi_freeS0=float(np.mean(cn < cm)),
                                         frac_voxels_neuropil_better_after_penalty=float(np.mean(cn + 2 * 6 < cm + 2 * 4)))
            # joint-vs-separate on the ROI-median signal
            ym = np.median(Yall, axis=0)[None]
            t = {}
            for model in ("neuropil", "madi"):
                c = {}
                for k, sub_ in F.SUBSETS.items():
                    if model == "madi":
                        c[k] = float(chi2_lib(ym, L, sub_, True)[0][0])
                    else:
                        c[k] = float(chi2_lib(ym, S, sub_, True)[0][0])
                t[model] = dict(chi2_joint=c["A8"], chi2_D19=c["D19"], chi2_D49=c["D49"],
                                joint_minus_separate=c["A8"] - c["D19"] - c["D49"])
            res["roi_median_signal_test"][s][r] = t
    # cohort tables
    res["cohort"] = {}
    for r in ROI_PLOT:
        if not roi_chi[r]["neuropil"]:
            continue
        cn, cm, cf = (np.concatenate(roi_chi[r][k]) for k in ("neuropil", "madi_free", "madi_fixed"))
        js = [res["roi_median_signal_test"][s][r] for s in subs if r in res["roi_median_signal_test"][s]]
        res["cohort"][r] = dict(n_voxels=int(cn.size), median_chi2_neuropil=float(np.median(cn)),
                                median_chi2_madi_freeS0=float(np.median(cm)), median_chi2_madi_fixedS0=float(np.median(cf)),
                                frac_voxels_neuropil_better=float(np.mean(cn < cm)),
                                median_delta_penalised_neuropil_minus_madi=float(np.median(cn + 12 - cm - 8)),
                                frac_voxels_neuropil_better_after_penalty=float(np.mean(cn + 12 < cm + 8)),
                                median_reduced_chi2_neuropil_dof3=float(np.median(cn) / 3),
                                median_reduced_chi2_madi_freeS0_dof5=float(np.median(cm) / 5),
                                median_joint_minus_separate_neuropil=float(np.median([j["neuropil"]["joint_minus_separate"] for j in js])),
                                median_joint_minus_separate_madi=float(np.median([j["madi"]["joint_minus_separate"] for j in js])),
                                median_roi_signal_chi2_joint_neuropil=float(np.median([j["neuropil"]["chi2_joint"] for j in js])),
                                median_roi_signal_chi2_joint_madi=float(np.median([j["madi"]["chi2_joint"] for j in js])))
    res["posterior_contraction"] = contraction(subs)
    res["delta_window_drift"] = window_drift(subs)
    (SUMDIR / "cdmd_model_comparison.json").write_text(json.dumps(C.jsonable(res), indent=1))

    # figure: chi2 histograms per ROI (cohort) + per-subject ROI medians
    fig, axs = plt.subplots(1, len(ROI_PLOT) + 1, figsize=(4.2 * (len(ROI_PLOT) + 1), 3.6))
    bins = np.logspace(-2, 2.3, 60)
    for ax, r in zip(axs, ROI_PLOT):
        if not roi_chi[r]["neuropil"]:
            continue
        for k, c, lab in (("neuropil", "C3", "neuropil (6 free)"), ("madi_free", "C0", "closed-cell MADI, S0 free (4)"),
                          ("madi_fixed", "C0", "closed-cell MADI, S0 fixed (3)")):
            x = np.concatenate(roi_chi[r][k])
            ax.hist(np.maximum(x, 1e-2), bins=bins, histtype="step", color=c, lw=1.6, ls="--" if "fixed" in k else "-",
                    density=True, label=f"{lab}: median {np.median(x):.1f}")
        ax.set_xscale("log")
        ax.set_xlabel("best-fit chi2 (sigma_m units, 9 shells)")
        ax.set_title(r.replace("_", " "))
        ax.legend(fontsize=6.5)
    ax = axs[-1]
    for j, r in enumerate(ROI_PLOT):
        for s in subs:
            t = res["roi_median_signal_test"][s].get(r)
            if t:
                ax.scatter(j - 0.12, t["madi"]["joint_minus_separate"], color="C0", s=12)
                ax.scatter(j + 0.12, t["neuropil"]["joint_minus_separate"], color="C3", s=12)
    ax.set_xticks(range(len(ROI_PLOT)))
    ax.set_xticklabels([r.replace("_", "\n") for r in ROI_PLOT], fontsize=8)
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylabel("chi2(joint) - chi2(D19) - chi2(D49)")
    ax.set_title("cost of one parameter set for both Delta\n(ROI-median signal; blue MADI, red neuropil)", fontsize=8)
    fig.tight_layout()
    save(fig, "model_comparison_chi2")

    # chi2 maps for the slice subject: neuropil vs MADI (free S0)
    Y, mask, seg, aff = F.load_subject(slice_sub)
    cm, _ = chi2_lib(Y, L, F.SUBSETS["A8"], True)
    vol = np.zeros(mask.shape, np.float32)
    vol[mask] = cm
    nib.save(nib.Nifti1Image(vol, aff), F.OUT / slice_sub / f"{slice_sub}_MADIclosedcell_freeS0_chi2.nii.gz")
    ortho_and_montage(slice_sub, f"{slice_sub}_MADIclosedcell_freeS0_chi2.nii.gz",
                      "closed-cell MADI library best-fit chi2 (S0 free, same likelihood)", 0, 15, "inferno", label="chi2")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice-subject", default="sub-001")
    ap.add_argument("--bank-log2", type=int, default=19)
    a = ap.parse_args()
    F.N_USED = 2 ** a.bank_log2
    subs = subjects()
    print(f"[figs] subjects: {subs}", flush=True)
    fig_pdfs(subs)
    tau = fig_pdf_tau(subs)
    for s in subs:
        fig_slices(s)
    fig_cohort_montage(subs)
    for r, t in tau.items():
        print(f"[{r}] tau_ex pooled median {t['median_ms']:.1f} ms, 90% [{t['p05_ms']:.1f}, {t['p95_ms']:.0f}] ms, "
              f"P(tau > 100 ms) {t['P_tau_above_100ms']:.3f} (prior 0.042)", flush=True)
    res = model_comparison(subs, a.slice_subject)
    for r, c in res["cohort"].items():
        print(f"[{r}] chi2 median neuropil {c['median_chi2_neuropil']:.2f} | MADI free-S0 {c['median_chi2_madi_freeS0']:.2f} "
              f"| MADI fixed-S0 {c['median_chi2_madi_fixedS0']:.2f} | neuropil better in {100 * c['frac_voxels_neuropil_better']:.0f}% "
              f"| joint-sep (ROI median): neuropil {c['median_joint_minus_separate_neuropil']:.2f}, "
              f"MADI {c['median_joint_minus_separate_madi']:.2f}", flush=True)


if __name__ == "__main__":
    main()
