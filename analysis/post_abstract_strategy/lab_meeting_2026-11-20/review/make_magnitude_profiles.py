"""Magnitude-only cortical medians and marginal/profile comparison; preserves originals.

Run from the repository root with Python 3.11. The only likelihood input replaced
relative to prior_free_figures is the CDMD nine-shell cortical median.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
POST = HERE.parents[1]
REPO = POST.parents[1]
WORK = POST / "work"
sys.dont_write_bytecode = True
sys.path[:0] = [str(POST / "probes"), str(REPO / "analysis/cdmd_cohort/scripts")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    with TemporaryDirectory(prefix="magnitude_profile_", dir=HERE) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        os.environ["MPLBACKEND"] = "Agg"
        build()


def build():
    import nibabel as nib
    import numpy as np
    import pandas as pd
    from scipy import ndimage as ndi
    import common
    import window_test as window
    import window_test_matched as matched

    spec = importlib.util.spec_from_file_location(
        "original_prior_free", POST / "prior_free_figures/make_prior_free_figures.py")
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)

    files = {
        "CDMD magnitude": WORK / "cdmdmag_sub-002_maps.npz",
        "CDMD real": WORK / "cdmdreal_sub-002_maps.npz",
        "C2 magnitude": WORK / "c2pre_sub-01_maps.npz",
        "archived cortical medians": POST / "cortical_decay_figures/shell_signals_and_residuals.csv",
        "marginal/profile implementation": POST / "prior_free_figures/make_prior_free_figures.py",
        "CDMD library": prior.DATASETS["CDMD"]["lib"],
        "C2 library": prior.DATASETS["C2"]["lib"],
    }
    archived = pd.read_csv(files["archived cortical medians"])
    signals, records, saved, noise = {}, [], {}, {}
    geom = common.get_geom("sub-002", "ses-01", "real")
    cortex_ras = np.zeros(geom.shape, dtype=bool)
    cortex_ras.flat[geom.region_idx()["cortical_GM"]] = True
    with np.load(files["CDMD real"]) as real:
        real_affine = real["affine"].copy()
        real_shape = real["b0"].shape
        native = nib.orientations.io_orientation(real_affine)
        ras = nib.orientations.axcodes2ornt(("R", "A", "S"))
        ras_to_native = nib.orientations.ornt_transform(ras, native)
        native_affine = geom.affine @ nib.orientations.inv_ornt_aff(ras_to_native, geom.shape)
        np.testing.assert_allclose(native_affine, real_affine, atol=1e-5)
        cortex_mask = nib.orientations.apply_orientation(cortex_ras, ras_to_native)
        assert cortex_mask.shape == real_shape and cortex_mask.sum() == 60786
        shells_real = prior.protocol_shells("CDMD", "all9")
        ix = [matched.find(real["shells"].tolist(), d, b) for d, b in shells_real]
        real_medians = np.median(real["mean"][ix][:, cortex_mask].astype(float), axis=1)
        old = archived[archived.dataset.str.startswith("CDMD")].observed.to_numpy()
        np.testing.assert_allclose(real_medians, old, atol=1e-12, rtol=0)
    saved.update(cdmd_mask=cortex_mask, cdmd_affine=real_affine,
                 cdmd_real_shell_medians=real_medians,
                 cdmd_ras_to_native=ras_to_native)

    for ds, filename in (("CDMD", files["CDMD magnitude"]), ("C2", files["C2 magnitude"])):
        shells = prior.protocol_shells(ds, "all9")
        with np.load(filename) as maps:
            available = maps["shells"].tolist()
            ix = [matched.find(available, d, b) for d, b in shells]
            b0 = maps["b0"]
            if ds == "CDMD":
                np.testing.assert_allclose(maps["affine"], real_affine, atol=1e-5, rtol=0)
                assert b0.shape == real_shape
                mask = cortex_mask.copy()
            else:
                mask = b0 > 0.3 * np.percentile(b0, 98)
                mask = ndi.binary_erosion(ndi.binary_fill_holes(mask), iterations=2)
            assert np.all(b0[mask] > 0)
            noise_ix = matched.find(available, shells[0][0], 50.)
            hd = maps["halfdiff"][noise_ix].astype(float)
            n_dirs = int(maps["n_dirs"][noise_ix])
            local_variance = ndi.uniform_filter(hd ** 2, 5).clip(min=0)
            sigma_map = np.sqrt(local_variance * n_dirs) / 2
            local_sigma = sigma_map[mask]
            raw = maps["mean"][ix][:, mask].astype(float)
            msq = maps["msq"][ix][:, mask].astype(float)
            corrected = np.sqrt(np.clip(msq - 2 * local_sigma ** 2, 0, None))
            if ds == "C2":
                tail_lo, tail_hi, _ = matched.TAILS[0]
                select = window.class_rule(corrected[0], corrected[3])
                select &= (corrected[3] >= tail_lo) & (corrected[3] < tail_hi)
                selected_mask = np.zeros(mask.shape, dtype=bool)
                selected_mask[mask] = select
                mask = selected_mask
                raw, corrected = raw[:, select], corrected[:, select]
                local_sigma = local_sigma[select]
            assert corrected.shape == (9, int(mask.sum()))
            assert np.all(np.isfinite(corrected)) and np.all(np.isfinite(local_sigma))
            medians = np.median(corrected, axis=1)
            raw_medians = np.median(raw, axis=1)
            if ds == "C2":
                old = archived[archived.dataset.str.startswith("Connectome")].observed.to_numpy()
                np.testing.assert_allclose(medians, old, atol=1e-12, rtol=0)
                assert int(mask.sum()) == 15901
            signals[ds] = {tuple(s): float(m) for s, m in zip(shells, medians)}
            sigma_q = np.percentile(local_sigma, [0, 2.5, 50, 97.5, 100])
            noise[ds] = dict(n_voxels=int(mask.sum()), sigma_percentiles=sigma_q.tolist(),
                             noise_shell_actual=maps["shells"][noise_ix].tolist(),
                             noise_n_dirs=n_dirs)
            prefix = ds.lower()
            saved.update({prefix + "_shells": np.array(shells),
                          prefix + "_actual_shells": maps["shells"][ix],
                          prefix + "_n_voxels": int(mask.sum()),
                          prefix + "_raw_shell_medians": raw_medians,
                          prefix + "_corrected_shell_medians": medians,
                          prefix + "_sigma_roi": local_sigma,
                          prefix + "_sigma_percentiles": sigma_q,
                          prefix + "_noise_shell_actual": maps["shells"][noise_ix],
                          prefix + "_noise_n_dirs": n_dirs,
                          prefix + "_mask": mask,
                          prefix + "_affine": maps["affine"]})
            for j, ((d, b), m) in enumerate(zip(shells, medians)):
                records.append(dict(dataset=ds, n_voxels=int(mask.sum()), Delta_ms=d,
                                    b_s_per_mm2=b, actual_Delta_ms=maps["shells"][ix[j], 0],
                                    actual_b_s_per_mm2=maps["shells"][ix[j], 1],
                                    raw_magnitude_median=raw_medians[j], corrected_magnitude_median=m,
                                    original_real_median=real_medians[j] if ds == "CDMD" else np.nan,
                                    sigma_roi_median=sigma_q[2], fraction_corrected_zero=float((corrected[j] == 0).mean())))
        print(ds, noise[ds], "corrected medians", medians.tolist(), flush=True)
    saved["sigma_m"] = prior.SIG
    saved["amplitude"] = 1.
    np.savez_compressed(HERE / "magnitude_cortical_inputs.npz", **saved)
    pd.DataFrame(records).to_csv(HERE / "magnitude_cortical_signals.csv", index=False)

    # Reuse the exact established weighting, parameter bins, interpolation and profiling.
    # This assignment is module-local; no original implementation or data is modified.
    prior.read_signal = lambda kind, ds: signals[ds]
    results, curves, summary = prior.build("cortex", "fig1_cortex_magnitude")
    curves = curves.rename(columns={"figure": "figure"})
    curves.to_csv(HERE / "magnitude_cortical_curves.csv", index=False)
    summary.to_csv(HERE / "magnitude_cortical_summary.csv", index=False)
    draw(prior, results)
    write_notes(files, noise, prior, summary)
    print(summary[summary.protocol == "all9"].to_string(index=False), flush=True)


def draw(prior, results):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    import numpy as np

    colors = {"CDMD": "#0072B2", "C2": "#D55E00"}
    labels = {"kio": r"$k_{io}$ (s$^{-1}$)",
              "rho": r"$\rho$ ($10^6$ cells/$\mu$L)", "V": r"$V$ (pL)"}
    rows = {"short": "Short (3)", "long": "Long (3)", "mixed": "Mixed (3)", "all9": "All nine"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#aab4bc",
                         "xtick.color": "#35434f", "axes.labelcolor": "#20303c",
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(4, 3, figsize=(10.0, 9.6))
    fig.subplots_adjust(left=0.11, right=0.985, top=0.92, bottom=0.07,
                        hspace=0.43, wspace=0.16)
    for ri, proto in enumerate(prior.PROTOS):
        for ci, key in enumerate(prior.PARAMS):
            ax = axes[ri, ci]
            top = 0.
            for ds, color in colors.items():
                item = results[ds][proto][key]
                x, y = item["eq"]
                ax.plot(x, y, color=color, lw=1.9, zorder=3)
                ax.plot(item["prof_x"], item["prof_rel"] * y.max(),
                        color=color, lw=1.35, ls=(0, (4, 2.5)), alpha=0.9, zorder=2)
                top = max(top, y.max())
            if key in prior.LOGSPEC:
                ax.set_xscale("log")
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_xlim(*prior.XLIM[key])
            ax.set_ylim(0, 1.08 * top)
            ax.set_yticks([])
            ax.tick_params(axis="x", labelsize=9, length=3)
            ax.grid(axis="x", which="major", color="#edf0f2", lw=0.7)
            ax.set_axisbelow(True)
            if ri == 0:
                ax.set_title(labels[key], fontsize=11, pad=10)
            if ri == 3:
                ax.set_xlabel(labels[key], labelpad=6)
            if ci == 0:
                ax.text(-0.15, 0.5, rows[proto], transform=ax.transAxes,
                        rotation=90, va="center", ha="center", fontsize=11, weight="semibold")
    handles = [Line2D([], [], color=colors[ds], lw=2, label=ds) for ds in colors]
    handles += [Line2D([], [], color="#45545f", lw=1.7, label="Marginal"),
                Line2D([], [], color="#45545f", lw=1.4, ls=(0, (4, 2.5)), label="Profile")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.999),
               ncol=4, frameon=False, fontsize=9.5, handlelength=2.4, columnspacing=1.8)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"fig1_cortex_magnitude.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def write_notes(files, noise, prior, summary):
    import pandas as pd
    hashes = "\n".join(f"- {label}: `{path.relative_to(REPO).as_posix()}`; SHA-256 `{sha256(path)}`."
                       for label, path in files.items())
    txt = f"""# Magnitude cortical marginal/profile provenance

Generated by `review/make_magnitude_profiles.py` on 2026-11-20. Originals are preserved.

## What changed

Only the CDMD sub-002 ses-01 nine-shell cortical median supplied to the existing marginal/profile calculation changed from real-valued shell means to magnitude second-moment-corrected signals. The exact original 60,786-voxel anatomical cortical GM selection is held fixed. It is obtained from `common.get_geom('sub-002', 'ses-01', 'real').region_idx()['cortical_GM']`, including the original real-data brain mask, b0>0 and ADC<=1.5e-3 inclusion criteria. RAS-to-native transformation matches `cortical_decay_figures/make_figures.py`; real and magnitude affine/shape agreement is asserted. This isolates the input treatment while keeping the ROI fixed; it is not a newly magnitude-selected anatomical ROI.

C2 sub-01 preprocessed magnitude uses its unchanged original cortex-like signal-selected subset: b0 threshold at 0.3 times percentile 98, fill holes, erode 2, then original class rule and corrected short b4750 signal in [0.04,0.085). The resulting 15,901 voxels and all nine corrected medians reproduce the original archived cortical CSV to absolute tolerance 1e-12. CDMD real medians on the frozen ROI also reproduce that CSV to 1e-12.

## Correction and saved inputs

Both magnitude datasets use the same established correction. At the short-Delta shell nearest b=50, sigma = sqrt(uniform_filter(halfdiff**2, size=5) * n_dirs) / 2, with roundoff-negative filtered variance clipped at zero. Corrected signal = sqrt(max(msq - 2*sigma**2, 0)) per voxel, then the ROI median per shell. Maps' mean, msq and halfdiff are already b0-normalized. Raw magnitude medians in the CSV/NPZ are medians of mean, not sqrt of median msq.

`magnitude_cortical_inputs.npz` saves masks, affine matrices, nominal and actual matched shells, raw and corrected magnitude medians, original CDMD real medians, per-voxel sigma, sigma percentiles, voxel counts, noise shells/direction counts, sigma_m and amplitude. The NPZ contains no object arrays and is readable with allow_pickle=False.

CDMD noise summary: {noise['CDMD']}.

C2 noise summary: {noise['C2']}.

## Unchanged inference and plot conventions

Exact functions from `prior_free_figures/make_prior_free_figures.py` are imported and reused, with only its module-local read_signal overridden. Likelihood is Gaussian with sigma_m={prior.SIG}, amplitude fixed at 1, intrinsic D0=3.0, protocol-matched rho/V 2x refined libraries, non-free-water entries and 0.40<=v_i<=0.99. Short/long/mixed each use exactly the original three shells, and all9 uses the original nine shells. CDMD delta=8 ms and Delta=19/49 ms; C2 delta=6 ms and Delta=13/30 ms.

Solid curves are marginal posterior densities under the established prior uniform in (k_io, log10 rho, log10 V) on library support: entry likelihood times k_io node width. Density is per k_io unit or per log10 unit respectively. Dashed profiles minimize chi2 over nuisance parameters at each parameter bin and show exp(-Delta chi2/2), scaled to that dataset's corresponding marginal peak for shape comparison only. Dashed heights are not probability densities. Summary equal-weight quantiles and profile intervals (Delta chi2<=3.84) retain the original definitions and nominal bins. Parameter supports and displayed limits are unchanged. CSV `eq_mode` retains the original mass-bin mode definition (rather than density mode). `dof` is the original shell-count field, not residual degrees of freedom after fitted parameters.

Blue denotes CDMD and orange C2 in every panel. Rows are short (3), long (3), mixed (3), all nine; columns k_io, rho, V. No title or explanatory footer is embedded in the figure. `magnitude_cortical_curves.csv` saves full unscaled densities, relative profiles, physical-q posterior checks and q prior for reproducibility; only marginal/profile curves are drawn. The physical-q posterior is not the marginal used in the figure. `magnitude_cortical_summary.csv` saves original equal-weight and q quantiles and profile limits. Profiling is over the discrete/interpolated library support, so intervals remain grid- and support-limited.

## Source fingerprints

{hashes}
"""
    (HERE / "magnitude_cortical_provenance.md").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
