"""Figures for the water residence times (run after fit_residence.py): neurite tau_n, soma tau_s, combined tau_i.

1. pdf_residence_times: rows tau_n / tau_s / tau_i, columns ROIs; per-subject pooled posterior (thin), cohort mean
   (thick), implied prior (dashed), log time axis, probability per decade.  pdf_residence_overview: ROIs overlaid.
2. slices_<sub>_tau_{n,s,i}_ms_q50: posterior median (top) and 95th percentile (bottom) for every subject.
3. cohort_axial_tau_{n,s,i}: one axial slice per subject.
4. outputs/realdata/cdmd_residence_summary.json: pooled medians / 90% intervals per ROI, per subject and cohort, + prior.
tau_n is the same quantity as tau_ex in figures_cdmd.py (1/k_ne).

  python -m analysis.neuropil_waveform_pilot.realdata.figures_residence
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.neuropil_waveform_pilot.realdata import figures_cdmd as G  # noqa: E402
from analysis.neuropil_waveform_pilot.realdata import fit_cdmd as F  # noqa: E402
from analysis.neuropil_waveform_pilot.realdata import fit_residence as R  # noqa: E402

ROIS = G.ROI_PLOT
TITLE = dict(tau_n="neurite  tau_n = r_n/(2 kappa_m)", tau_s="soma  tau_s = R_s/(3 kappa_m)",
             tau_i="combined intracellular  tau_i = 1/[phi k_se + (1-phi) k_ne]")
RANGE = dict(tau_n=(0, 50, 200), tau_s=(0, 300, 1500), tau_i=(0, 100, 400))  # median vmin/vmax, q95 vmax (ms)


def subjects():
    return [s for s in G.subjects() if (F.OUT / s / f"{s}_residence_roi.npz").exists()]


def summ(h):
    q = R.hist_q(np.asarray(h, float), (0.05, 0.5, 0.95))
    return dict(median_ms=float(q[1]), p05_ms=float(q[0]), p95_ms=float(q[2]))


def fig_pdfs(subs):
    edges = np.linspace(R.LOG_LO, R.LOG_HI, R.NB + 1)
    tc = 10 ** (0.5 * (edges[:-1] + edges[1:]))
    dlog = edges[1] - edges[0]
    prior = np.load(F.OUT.parent / "residence_prior.npz")["hist"]
    arrs = {s: np.load(F.OUT / s / f"{s}_residence_roi.npz") for s in subs}
    out = dict(definition=R.__doc__.split("\n\n")[1], prior={n: summ(prior[i]) for i, n in enumerate(R.NAMES)}, rois={})
    fig, axs = plt.subplots(3, len(ROIS), figsize=(4.3 * len(ROIS), 9.6))
    for c, roi in enumerate(ROIS):
        out["rois"][roi] = {}
        for i, n in enumerate(R.NAMES):
            ax = axs[i, c]
            hs = [arrs[s][f"{roi}__pooled_hist"][i] for s in subs if f"{roi}__pooled_hist" in arrs[s].files]
            for h in hs:
                ax.plot(tc, h / dlog, color=G.ROI_COL[roi], alpha=0.3, lw=0.8)
            hm = np.mean(hs, 0)
            ax.plot(tc, hm / dlog, color=G.ROI_COL[roi], lw=2.2, label=f"pooled posterior ({len(hs)} subj.)")
            ax.plot(tc, prior[i] / dlog, color="0.4", ls="--", lw=1, label="implied prior")
            t = summ(hm)
            out["rois"][roi][n] = dict(t, per_subject={s: summ(arrs[s][f"{roi}__pooled_hist"][i]) for s in subs},
                                       median_of_voxel_medians_ms=float(np.median(np.concatenate(
                                           [arrs[s][f"{roi}__voxel_q50_ms"][:, i] for s in subs]))))
            ax.axvline(t["median_ms"], color=G.ROI_COL[roi], ls=":", lw=1.2)
            ax.set_xscale("log")
            ax.set_xlim(2, 1e4)
            ax.set_title(f"{roi.replace('_', ' ')}: median {t['median_ms']:.1f} ms\n"
                         f"90% [{t['p05_ms']:.1f}, {t['p95_ms']:.0f}] ms", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{n}: probability / decade")
            if i == 2:
                ax.set_xlabel("residence time [ms]  (10 s = kappa_m -> 0 cap)")
    for i, n in enumerate(R.NAMES):
        axs[i, 0].annotate(TITLE[n], (0.0, 1.32), xycoords="axes fraction", fontsize=10, fontweight="bold")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("CDMD, neuropil model, A8 (Delta 19+49 ms): intracellular water residence times", y=1.0)
    fig.tight_layout()
    G.save(fig, "pdf_residence_times")

    fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
    for i, (ax, n) in enumerate(zip(axs, R.NAMES)):
        for roi in ROIS:
            hm = np.mean([arrs[s][f"{roi}__pooled_hist"][i] for s in subs], 0)
            ax.plot(tc, hm / dlog, color=G.ROI_COL[roi], lw=2, label=roi.replace("_", " "))
        ax.plot(tc, prior[i] / dlog, color="0.4", ls="--", lw=1, label="implied prior")
        ax.set_xscale("log")
        ax.set_xlim(2, 1e4)
        ax.set_xlabel(f"{n} [ms]")
        ax.set_title(TITLE[n], fontsize=9)
    axs[0].set_ylabel("pooled posterior / decade")
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Residence times by region (cohort mean of {len(subs)} subjects)", y=1.04)
    fig.tight_layout()
    G.save(fig, "pdf_residence_overview")
    (G.SUMDIR / "cdmd_residence_summary.json").write_text(json.dumps(out, indent=1))
    return out


def fig_slices(subs):
    for s in subs:
        for n in R.NAMES:
            lo, hi, hi95 = RANGE[n]
            G.ortho_and_montage(s, f"{s}_A8_{n}_ms_q50.nii.gz", f"{TITLE[n]} (top: posterior median; bottom: 95th pct)",
                                lo, hi, "viridis", f"{s}_A8_{n}_ms_q95.nii.gz", hi95, f"{n} [ms]",
                                row_pre=("posterior median ", "posterior 95th pct "))


def fig_cohort(subs):
    for n in R.NAMES:
        lo, hi, _ = RANGE[n]
        fig, axs = plt.subplots(1, len(subs), figsize=(2.6 * len(subs), 2.9), squeeze=False)
        im = None
        for a, s in zip(axs.flat, subs):
            v, z = G.canon(F.OUT / s / f"{s}_A8_{n}_ms_q50.nii.gz")
            m = v != 0
            zs = np.nonzero(m.any(axis=(0, 1)))[0]
            zz = zs[int(0.6 * len(zs))]
            im = G._show(a, np.where(m[:, :, zz], v[:, :, zz], np.nan), lo, hi, "viridis", z[1] / z[0])
            a.set_title(s, fontsize=8)
        cb = fig.colorbar(im, ax=axs, fraction=0.03, pad=0.02)
        cb.set_label(f"posterior median {n} [ms]")
        fig.suptitle(f"CDMD cohort: {TITLE[n]}", y=1.03, fontsize=10)
        G.save(fig, f"cohort_axial_{n}")


def main():
    subs = subjects()
    print(f"[figs] subjects: {subs}", flush=True)
    out = fig_pdfs(subs)
    fig_slices(subs)
    fig_cohort(subs)
    print("[prior] " + ", ".join(f"{n} {v['median_ms']:.1f} [{v['p05_ms']:.1f}, {v['p95_ms']:.0f}]"
                                 for n, v in out["prior"].items()))
    for roi, d in out["rois"].items():
        print(f"[{roi}] " + " | ".join(f"{n} {v['median_ms']:.1f} ms [{v['p05_ms']:.1f}, {v['p95_ms']:.0f}]"
                                       for n, v in d.items()), flush=True)


if __name__ == "__main__":
    main()
