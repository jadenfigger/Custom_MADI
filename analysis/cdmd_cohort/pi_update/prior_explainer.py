"""What the MADI Bayes prior looks like, and what "posterior SD / prior SD" means.

Library: data/libraries/madi_cdmd_d8_D19-49.npz, candidates exactly as scripts/fit_data.py --method bayes builds them
(madi.fitters.prepare_bayes_candidates: v_i 0.40-0.99, no rho cap, no free water). The grid is uniform in log(rho),
log(V) and linear in k_io. The per-entry quadrature weights q make the joint prior uniform in physical (rho, V, k_io)
inside the masked band.

Figure 1 (prior_explainer_marginals.png):
  row 1: marginal of each parameter under the counting measure (every grid entry weighted 1) vs the quadrature prior
         (what the fit uses), with the prior mean, median and +/- 1 SD marked.
  row 2: the same prior with the posteriors of ONE cortical-GM voxel of sub-001 ses-01 (part-real) for the arms
         A1 (D19), A2 (D49), A3 (mixed) and A8 (all 9 shells), sigma_m 0.010934; the posterior / prior SD in the legend.

Table (prior_explainer_ratios.csv/.md): median over 3000 random cortical-GM and 3000 cerebral-WM voxels of three
versions of the ratio: SD in linear units (the one in the report), SD of log(param), and IQR in linear units.

Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/prior_explainer.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "analysis/cdmd_cohort/scripts"))

import common as C  # noqa: E402
import fit_data as FD  # noqa: E402
from madi.fitters import prepare_bayes_candidates  # noqa: E402
from madi.library import load_library, load_library_meta  # noqa: E402

SUB, SES, PART = "sub-001", "ses-01", "real"
LIB = REPO / "data/libraries/madi_cdmd_d8_D19-49.npz"
ARMS_DIR = REPO / "data/subjects/cdmd/derivatives/madi-prep/sub-001/ses-01/dwi/arms"
SIGMA_M = 0.010934
ARMS = {"A1_D19": [19], "A2_D49": [49], "A3_mixA": [19, 49], "A4_mixB": [19, 49], "A8_all": [19, 49]}
PLOT_ARMS = ["A1_D19", "A2_D49", "A3_mixA", "A8_all"]
ARM_LABEL = {"A1_D19": "Δ19 (3 shells)", "A2_D49": "Δ49 (3 shells)", "A3_mixA": "mixed (3 shells)",
             "A4_mixB": "mixed B (3 shells)", "A8_all": "all 9 shells"}
N_VOX = 3000
PRIOR_COL, COUNT_COL = "#444444", "#bbbbbb"


def wq(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return np.interp(q, c, x[o])


def wstats(x, w):
    w = w / w.sum()
    m = np.sum(w * x)
    return dict(mean=m, sd=np.sqrt(np.sum(w * (x - m) ** 2)), median=wq(x, w, 0.5),
                iqr=wq(x, w, 0.75) - wq(x, w, 0.25))


def load_arm(arm, lib_b_values):
    specs = []
    for D in ARMS[arm]:
        stem = ARMS_DIR / f"{SUB}_{SES}_part-real_arm-{arm}_acq-delta{D}_dwi"
        specs.append(FD.parse_input(f"8,{D}:{stem.as_posix()}.nii.gz:{stem.as_posix()}.bval"))
    mask_path, _ = C.seg_files(SUB, SES, PART)
    measured, fit_triples, affine, mask_idx, shape, _ = FD.load_dwi_and_average(
        specs, str(mask_path), lib_b_values=lib_b_values, default_small_delta=None)
    return measured, fit_triples, mask_idx, shape, mask_path


def native_rows(mask_path, mask_idx, shape, ras_flat):
    """RAS-canonical flat voxel index (common.Geom) -> row of fit_data's measured matrix (-1 = not in mask).
    Same mapping as springer_discrepancy/test_a_likelihood.native_rows_for_ras (validated there)."""
    import nibabel as nib
    img = nib.load(str(mask_path))
    idx_native = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
    idx_img = nib.as_closest_canonical(nib.Nifti1Image(idx_native.astype(np.float64), img.affine))
    idx_ras = np.rint(np.asanyarray(idx_img.dataobj)).astype(np.int64).ravel()
    row_of_native = np.full(int(np.prod(shape)), -1, np.int64)
    row_of_native[np.ravel_multi_index(mask_idx, shape)] = np.arange(len(mask_idx[0]))
    return row_of_native[idx_ras][ras_flat]


def posterior(m, L, q):
    sse = (m ** 2).sum(1)[:, None] + (L ** 2).sum(1)[None, :] - 2 * m @ L.T
    lw = np.log(q)[None, :] - np.clip(sse, 0, None) / (2 * SIGMA_M ** 2)
    lw -= lw.max(1, keepdims=True)
    w = np.exp(lw)
    return w / w.sum(1, keepdims=True)


def main():
    lib = load_library(str(LIB))
    meta = load_library_meta(str(LIB))
    geom = C.get_geom(SUB, SES, PART)
    reg = geom.region_idx()
    rng = np.random.default_rng(0)
    pick = {r: rng.choice(reg[r], N_VOX, replace=False) for r in ("cortical_GM", "cerebral_WM")}

    post, rows_out, par = {}, [], None
    for arm in ARMS:
        measured, fit_triples, mask_idx, shape, mask_path = load_arm(arm, meta["b_values"])
        L, kios, rhos, Vs, q = prepare_bayes_candidates(
            lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
            fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
        par = dict(kio=np.asarray(kios, float), rho=np.asarray(rhos, float) / 1e6, V=np.asarray(Vs, float))
        par["vi"] = par["rho"] * par["V"]
        q = np.asarray(q, float)
        for region, ras in pick.items():
            r = native_rows(mask_path, mask_idx, shape, ras)
            m = np.asarray(measured, float)[r[r >= 0]]
            W = posterior(m, np.asarray(L, float), q)
            if region == "cortical_GM":
                post[arm] = (W, q)
            for key in ("kio", "rho", "V"):
                x = par[key]
                pr = wstats(x, q)
                lx = np.log(np.clip(x, 1e-6, None)) if key != "kio" else None
                prl = wstats(lx, q) if lx is not None else None
                mu = W @ x
                sd = np.sqrt(np.clip(W @ x ** 2 - mu ** 2, 0, None))
                rec = dict(arm=arm, region=region, param=key, n_vox=len(m),
                           ratio_sd_linear=float(np.median(sd / pr["sd"])))
                if lx is not None:
                    mul = W @ lx
                    sdl = np.sqrt(np.clip(W @ lx ** 2 - mul ** 2, 0, None))
                    rec["ratio_sd_log"] = float(np.median(sdl / prl["sd"]))
                else:
                    rec["ratio_sd_log"] = np.nan
                iq = np.array([wq(x, W[i], 0.75) - wq(x, W[i], 0.25) for i in range(0, len(m), 10)])
                rec["ratio_iqr_linear"] = float(np.median(iq / pr["iqr"]))
                rows_out.append(rec)
        print("done", arm, flush=True)

    tab = pd.DataFrame(rows_out)
    tab.to_csv(HERE / "prior_explainer_ratios.csv", index=False)
    with open(HERE / "prior_explainer_ratios.md", "w", encoding="utf-8") as f:
        f.write("Median over voxels of posterior/prior spread (sub-001 ses-01 part-real; 3000 voxels per region; "
                "1 = no information).\n\n")
        for region in ("cortical_GM", "cerebral_WM"):
            f.write(f"**{region}**\n\n| param | measure | " + " | ".join(ARMS) + " |\n|---|---|" + "---|" * len(ARMS) + "\n")
            for key in ("kio", "rho", "V"):
                for meas in ("ratio_sd_linear", "ratio_sd_log", "ratio_iqr_linear"):
                    vals = [tab[(tab.arm == a) & (tab.region == region) & (tab.param == key)][meas].iloc[0] for a in ARMS]
                    if all(np.isnan(vals)):
                        continue
                    f.write(f"| {key} | {meas} | " + " | ".join(f"{v:.3f}" for v in vals) + " |\n")
            f.write("\n")

    # --- figure -------------------------------------------------------------------------------------------
    W8 = post["A8_all"][0]
    q = post["A8_all"][1]
    # representative voxel: A8 posterior means closest (log distance) to the GM medians
    mus = {k: W8 @ par[k] for k in ("kio", "rho", "V")}
    score = sum((np.log(mus[k]) - np.log(np.median(mus[k]))) ** 2 for k in mus)
    iv = int(np.argmin(score))

    def log_bins(x, step):  # bins of 2 grid steps, centred on grid nodes (avoids aliasing on the log grid)
        lo = np.log(x.min()) - step / 2
        n = int(np.ceil((np.log(x.max()) + step / 2 - lo) / (2 * step)))
        return np.exp(lo + 2 * step * np.arange(n + 1))

    specs = [("kio", r"$k_{io}$ (s$^{-1}$)", False, np.arange(-2.5, 133, 5.0)),
             ("rho", r"$\rho$ (10$^6$ cells/µL)", True, log_bins(par["rho"], 0.10964690919)),
             ("V", r"$V$ (pL)", True, log_bins(par["V"], 0.15719821512)),
             ("vi", r"$v_i = \rho V$", False, np.linspace(0.4, 1.0, 25))]
    colors = {a: C.ARM_COLOR[a] for a in PLOT_ARMS}
    plt.rcParams.update({"font.size": 9})
    fig, axs = plt.subplots(2, 4, figsize=(13.5, 6.4))
    for j, (key, lab, logx, bins) in enumerate(specs):
        x = par[key]
        st = wstats(x, q)
        ax = axs[0, j]
        hc, _ = np.histogram(x, bins=bins)
        hq, _ = np.histogram(x, bins=bins, weights=q)
        width = np.diff(bins)
        ax.bar(bins[:-1], hc / hc.sum(), width=width, align="edge", color=COUNT_COL, alpha=0.6,
               label="grid entries (count)", edgecolor="white", lw=0.3)
        ax.step(bins[:-1], hq / hq.sum(), where="post", color=PRIOR_COL, lw=1.6, label="prior used by the fit")
        ax.axvline(st["median"], color=PRIOR_COL, ls="--", lw=1)
        ax.axvline(st["mean"], color=PRIOR_COL, ls=":", lw=1.2)
        ax.axvspan(max(st["mean"] - st["sd"], bins[0]), st["mean"] + st["sd"], color=PRIOR_COL, alpha=0.07)
        ax.set_title(f"{lab}\nprior mean {st['mean']:.3g}, median {st['median']:.3g}, SD {st['sd']:.3g}", fontsize=9)
        if logx:
            ax.set_xscale("log")
        ax.set_yticks([])
        if j == 0:
            ax.set_ylabel("probability per bin")
            ax.legend(fontsize=7.5, frameon=False, loc="upper left")
        ax2 = axs[1, j]
        ax2.step(bins[:-1], hq / hq.sum(), where="post", color=PRIOR_COL, lw=1.2, label="prior")
        for arm in PLOT_ARMS:
            Wv = post[arm][0][iv]
            hp, _ = np.histogram(x, bins=bins, weights=Wv)
            ps = wstats(x, Wv)
            rlab = f"{ARM_LABEL[arm]}: SD ratio {ps['sd'] / st['sd']:.2f}"
            ax2.step(bins[:-1], hp / hp.sum(), where="post", color=colors[arm], lw=1.6, label=rlab)
        if logx:
            ax2.set_xscale("log")
        ax2.set_yticks([])
        ax2.set_xlabel(lab)
        ax2.legend(fontsize=6.6, frameon=False, loc="upper right" if key in ("kio",) else "upper left")
        if j == 0:
            ax2.set_ylabel("one cortical-GM voxel\n(posterior per bin)")
        for a in (ax, ax2):
            for s in ("top", "right", "left"):
                a.spines[s].set_visible(False)
    fig.suptitle("The MADI Bayes prior (top) and the posteriors of one cortical-GM voxel per arm (bottom); "
                 "dashed = prior median, dotted = prior mean, shading = prior mean ± 1 SD", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = HERE / "prior_explainer_marginals.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print("wrote", out, "voxel", iv)


if __name__ == "__main__":
    main()
