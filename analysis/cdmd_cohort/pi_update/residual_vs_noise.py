"""Fit residuals vs measurement noise: is the MADI misfit noise or model error?

Panel A: every session x part (54): median tissue (GM u WM) A8 MAP residual, RMS per degree of freedom = sqrt(SSE / 6), against
         the noise expected from the b0 repeats (sigma_noise = RMS over the 9 shells of sigma_b0/S0/sqrt(n_dir)).
         Source: outputs/sigma/sigma_summary.csv (written by the cohort driver's sigma check).
Panel B: one session (sub-002 ses-01 part-real, the representative subject): distribution over voxels of RMS-per-dof / sigma_noise
         for cortical GM and cerebral WM, against a noise-only control. The control takes each voxel's own best-fit library
         curve, adds Gaussian noise with the measured per-shell SD (sigma_b0/S0/sqrt(n_dir)), and refits with the same MAP
         matcher, so it has the same degrees of freedom and the same library discreteness as the real fit.
Panel C: same session: per-shell signed residual (data - best fit) in units of that shell's noise SD, median and IQR over GM
         and WM voxels, against the noise-only control. Pure noise would centre on 0 with IQR about +/-0.67.
The MAP matcher is argmin SSE over the Bayes candidate set (madi.fitters.prepare_bayes_candidates, v_i 0.40-0.99), validated
here against the production residual_map.

Writes pi_update/figure_residual_vs_noise.png. Run from the repo root:
    PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/residual_vs_noise.py
"""
from __future__ import annotations

import contextlib
import io
import json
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

SUB, SES, PART, ARM = "sub-002", "ses-01", "real", "A8_all"
LIB = REPO / "data/libraries/madi_cdmd_d8_D19-49.npz"
REGIONS = {"cortical_GM": "#0072B2", "cerebral_WM": "#E69F00"}
CHUNK = 1000
N_SIM = 3000
INK, MUTED = "#222222", "#6b6b6b"


def row_map(mask_path, mask_idx, shape):
    import nibabel as nib
    img = nib.load(str(mask_path))
    idx_native = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
    idx_img = nib.as_closest_canonical(nib.Nifti1Image(idx_native.astype(np.float64), img.affine))
    idx_ras = np.rint(np.asanyarray(idx_img.dataobj)).astype(np.int64).ravel()
    row_of_native = np.full(int(np.prod(shape)), -1, np.int64)
    row_of_native[np.ravel_multi_index(mask_idx, shape)] = np.arange(len(mask_idx[0]))
    return row_of_native[idx_ras]


def best_fit(M, L, l2):
    best = np.empty(len(M), np.int64)
    sse = np.empty(len(M))
    for s in range(0, len(M), CHUNK):
        m = M[s:s + CHUNK]
        d = (m ** 2).sum(1)[:, None] + l2[None, :] - 2.0 * m @ L.T
        k = np.argmin(d, 1)
        best[s:s + CHUNK] = k
        sse[s:s + CHUNK] = np.clip(d[np.arange(len(m)), k], 0, None)
    return best, sse


def shell_noise(fit_triples):
    """Per-feature noise SD on S/S0 from the prep JSON (sigma_b0/S0/sqrt(n_dir)), in fit_triples order."""
    out = []
    js = {}
    for _, D, b in fit_triples:
        D = int(round(D))
        if D not in js:
            js[D] = json.loads(Path(str(C.prep_file(SUB, SES, PART, D)).replace(".nii.gz", ".json")).read_text())
        j = js[D]
        nd = {float(s["b_s_mm2"]): s["n_directions_averaged"] for s in j["shells_kept"]}[float(b)]
        sig = j["b0_noise"]["sigma_b0_over_S0_median"] / np.sqrt(nd)
        out.append((f"Δ{D}\nb{int(b)}", nd, sig))
    return out


def main():
    rng = np.random.default_rng(0)
    # ---------------- panel A data
    ss = pd.read_csv(C.OUTPUTS / "sigma/sigma_summary.csv")
    ratio_all = ss.rms_over_sigma_noise.to_numpy()

    # ---------------- panels B, C: one session, recompute MAP residual vectors
    lib = load_library(str(LIB))
    meta = load_library_meta(str(LIB))
    arms_dir = C.PREP / SUB / SES / "dwi" / "arms"
    specs = [FD.parse_input(f"8,{D}:{(arms_dir / f'{SUB}_{SES}_part-real_arm-{ARM}_acq-delta{D}_dwi').as_posix()}.nii.gz:"
                            f"{(arms_dir / f'{SUB}_{SES}_part-real_arm-{ARM}_acq-delta{D}_dwi').as_posix()}.bval") for D in (19, 49)]
    mask_path, _ = C.seg_files(SUB, SES, PART)
    with contextlib.redirect_stdout(io.StringIO()):
        measured, fit_triples, _a, mask_idx, shape, _ = FD.load_dwi_and_average(
            specs, str(mask_path), lib_b_values=meta["b_values"], default_small_delta=None)
    measured = np.asarray(measured, float)
    L, kios, rhos, Vs, q = prepare_bayes_candidates(
        lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
        fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
    L = np.asarray(L, float)
    l2 = (L ** 2).sum(1)
    feats = shell_noise(fit_triples)
    sig_k = np.array([f[2] for f in feats])
    sig_noise = float(np.sqrt(np.mean(sig_k ** 2)))
    dof = len(sig_k) - 3

    geom = C.get_geom(SUB, SES, PART)
    ridx = geom.region_idx()
    rmap = row_map(mask_path, mask_idx, shape)
    prod_res = C.load_ras(C.fit_folder(SUB, SES, PART, ARM, "map") / "residual_map.nii.gz", dtype=np.float64)[0].ravel()

    res = {}
    for region in REGIONS:
        ras = ridx[region]
        r = rmap[ras]
        ras, r = ras[r >= 0], r[r >= 0]
        M = measured[r]
        best, sse = best_fit(M, L, l2)
        relerr = np.nanpercentile(np.abs(sse - prod_res[ras]) / np.maximum(prod_res[ras], 1e-12), 99)
        print(f"{region}: {len(r)} voxels; MAP SSE vs production residual_map p99 rel err {relerr:.1e}")
        resid = (M - L[best]) / sig_k[None, :]
        # noise-only control: best-fit curves + measured per-shell noise, refit
        pick = rng.choice(len(r), min(N_SIM, len(r)), replace=False)
        truth = L[best[pick]]
        sim = truth + rng.normal(size=truth.shape) * sig_k[None, :]
        bs, sse_s = best_fit(sim, L, l2)
        resid_s = (sim - L[bs]) / sig_k[None, :]
        res[region] = dict(rms=np.sqrt(sse / dof) / sig_noise, rms_sim=np.sqrt(sse_s / dof) / sig_noise,
                           resid=resid, resid_sim=resid_s)
        print(f"  median RMS/dof / sigma_noise: data {np.median(res[region]['rms']):.2f}, noise-only "
              f"{np.median(res[region]['rms_sim']):.2f}")

    # ---------------- figure
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(14.0, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.6], wspace=0.30)

    ax = fig.add_subplot(gs[0])
    for part, mk, lab in (("real", "o", "part-real"), ("mag", "^", "magnitude")):
        d = ss[ss.part == part]
        ax.scatter(d.sigma_noise * 1e3, d.median_rms_GM_WM * 1e3, marker=mk, s=26, facecolor="white" if part == "mag" else "#2a78d6",
                   edgecolor="#2a78d6", lw=1, label=f"{lab} (n = {len(d)})", zorder=3)
    xs = np.array([5.5, 8.5])
    ax.plot(xs, xs, color=MUTED, lw=1, ls="-", label="residual = noise")
    ax.plot(xs, 1.5 * xs, color=MUTED, lw=0.9, ls=":", label="1.5 × noise")
    med = float(np.median(ratio_all))
    ax.plot(xs, med * xs, color="#c0392b", lw=1.2, ls="--", label=f"median ratio {med:.2f}×")
    ax.set_xlim(*xs); ax.set_ylim(5, 14)
    ax.set_xlabel("noise σ from b0 repeats (×10⁻³ of S0)")
    ax.set_ylabel("median tissue fit residual\n(RMS per dof, ×10⁻³ of S0)")
    ax.set_title(f"A  All 54 sessions\nresidual / noise = {med:.2f} (range {ratio_all.min():.2f}–{ratio_all.max():.2f})",
                 fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left")

    ax = fig.add_subplot(gs[1])
    bins = np.linspace(0, 4, 41)
    for region, col in REGIONS.items():
        d = res[region]
        ax.hist(d["rms"], bins=bins, density=True, histtype="stepfilled", alpha=0.25, color=col)
        ax.hist(d["rms"], bins=bins, density=True, histtype="step", lw=1.4, color=col,
                label=f"{C.REGION_PRETTY[region]}: data {np.median(d['rms']):.2f}")
        ax.hist(d["rms_sim"], bins=bins, density=True, histtype="step", lw=1.2, ls="--", color=col,
                label=f"{C.REGION_PRETTY[region]}: noise only {np.median(d['rms_sim']):.2f}")
    ax.axvline(1.0, color=MUTED, lw=0.8)
    ax.set_xlabel("voxel fit residual / noise σ  (RMS per dof)")
    ax.set_yticks([])
    ax.set_title(f"B  Voxels, {SUB} (part-real, 9 shells)\ndata (filled) vs noise-only refit (dashed)", fontsize=9, loc="left")
    ax.legend(fontsize=6.8, frameon=False, loc="upper right", bbox_to_anchor=(1.02, 1.0))
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)

    ax = fig.add_subplot(gs[2])
    x = np.arange(len(feats))
    for k, (region, col) in enumerate(REGIONS.items()):
        d = res[region]
        off = (-0.18, 0.18)[k]
        for arr, ls, mfc, lab in ((d["resid"], "-", col, "data"), (d["resid_sim"], "--", "white", "noise only")):
            med_ = np.median(arr, 0)
            lo, hi = np.percentile(arr, 25, 0), np.percentile(arr, 75, 0)
            o = off + (0.07 if lab == "noise only" else -0.07)
            ax.errorbar(x + o, med_, yerr=[med_ - lo, hi - med_], fmt="o", ms=4.5, mfc=mfc, mec=col, ecolor=col,
                        elinewidth=1.1, capsize=0, ls="none",
                        label=f"{C.REGION_PRETTY[region]} {lab}")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axhspan(-0.674, 0.674, color="#999999", alpha=0.12, lw=0, label="pure-noise IQR (±0.67)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f[0]}\n({f[1]} dir)" for f in feats], fontsize=7)
    ax.set_ylabel("signed residual / shell noise σ\n(median and IQR over voxels)")
    ax.set_title("C  Per shell: data − best fit, in units of that shell's noise σ\nfilled = data, open = noise-only refit", fontsize=9, loc="left")
    ax.legend(fontsize=6.6, frameon=False, ncol=3, loc="lower center")
    ax.set_ylim(-3.1, 2.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.text(0.01, -0.02, "Noise σ = temporal SD of the 50 b0 volumes / S0 (brain median) / √(directions averaged per shell); it includes "
             "physiological b0 fluctuation, so it is if anything an over-estimate of thermal noise. Fit = A8 MAP (best library entry), "
             "S0 fixed to the b0 mean. Noise-only control: each voxel's best-fit curve + Gaussian noise with the per-shell σ, refitted.",
             fontsize=7, color=MUTED, wrap=True)
    out = HERE / "figure_residual_vs_noise.png"
    fig.savefig(out, dpi=220, facecolor="white", bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
