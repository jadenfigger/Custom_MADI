"""Posterior-to-prior 90% interval-width ratio on the left cortical surface of the representative subject (sub-002).

Same layout as fig3_surface_means.png (lateral + medial views, rows k_io, rho, V), one column group per protocol.
Widths are recomputed for every cortical-GM voxel of the inclusion mask exactly as pi_update/posterior_width.py does
for its 400-voxel samples: posterior from the fit's candidates (v_i 0.40-0.99, quadrature prior, Gaussian likelihood,
sigma_m = 0.010934), equal-tailed 5-95% interval on the discrete weighted CDF (log10 for rho and V, linear for k_io),
divided by the prior's 5-95% interval. 1 = posterior and prior intervals equally wide. The fits do not save widths,
so they are cached in abstract/cache/width_sub-002.npz.

Under each protocol: cohort median (14 subjects) of the cortical width from pi_update/posterior_width.csv, the
statistic in Table 1 (per region). Writes abstract/figures_v3/fig5_surface_width.png (log colour scale 0.03-1) or,
with --linear, fig5_surface_width_linear.png (linear 0-1). With --relsd: posterior SD / posterior mean from the fits'
mean and SD maps instead (fig5_surface_relsd.png; cohort labels from pi_update/sd_region_medians_allrois.csv).
Options --rows=rho,V (subset of rows) and --cmap=gray|hot (instead of the multi-hue map) add a suffix to the name.
With --relsd --fine, sub-002's voxel SD / mean come from the 2x rho/V refit (finegrid/fits/sub-002_ses-01_<arm>.npz,
cortical voxels, mean > 0), the cohort labels from pi_update/sd_region_medians_allrois_rhoV2x.csv, and the name gets the
suffix _rhoV2x. --fine without --relsd exits (the interval widths were not recomputed). --raw samples each vertex from
its nearest cortical voxel (cortex_surface.sample_nearest: no Gaussian weighting, no mesh smoothing), suffix _unsmoothed.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/abstract/make_width_surface.py [--linear | --relsd [--fine]]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
PI = HERE.parent / "pi_update"
sys.path.insert(0, str(PI))
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402
import cortex_surface as S  # noqa: E402
import posterior_width as PW  # noqa: E402  (imports prior_explainer, fit_data, madi)
from make_abstract_v3_figures import COLOR, REP, TICK, dark_colorbar, save, surface_tile  # noqa: E402
from madi.fitters import prepare_bayes_candidates  # noqa: E402
from madi.library import load_library, load_library_meta  # noqa: E402

ARMS = ["A6_D19_all", "A7_D49_all", "A3_mixA", "A4_mixB", "A8_all"]      # the protocols of Fig. 3
PARAMS = [("kio", r"$k_{io}$"), ("rho", r"$\rho$"), ("V", r"$V$")]
CACHE = HERE / "cache" / f"width_{REP}.npz"
CHUNK = 1500


def compute_widths(arms):
    """{arm: {param: width per cortical voxel}} plus the RAS flat voxel indices; cached."""
    have = dict(np.load(CACHE)) if CACHE.is_file() else {}
    todo = [a for a in arms if f"{a}_kio" not in have]
    if not todo:
        return have
    lib = load_library(str(PE_LIB))
    meta = load_library_meta(str(PE_LIB))
    ras = C.get_geom(REP, "ses-01", "real").region_idx()["cortical_GM"]
    prior_w = None
    for arm in todo:
        measured, fit_triples, mask_idx, shape, mask_path = PW.load_arm(REP, arm, meta["b_values"])
        L, kios, rhos, Vs, q = prepare_bayes_candidates(
            lib, lib_delta_pairs=meta["delta_pairs"], lib_b_values=meta["b_values"], n_b=meta["n_b"],
            fit_triples=fit_triples, vi_min=0.40, vi_max=0.99, rho_max=None, include_free_water=False)
        L, q = np.asarray(L, float), np.asarray(q, float)
        par = {"kio": np.asarray(kios, float), "rho": np.log10(np.asarray(rhos, float) / 1e6),
               "V": np.log10(np.asarray(Vs, float))}
        order = {k: np.argsort(v) for k, v in par.items()}
        if prior_w is None:
            prior_w = {k: float(PW.interval_width(q[None, :], order[k], par[k][order[k]])[0]) for k in par}
        rows = PW.PE.native_rows(mask_path, mask_idx, shape, ras)
        assert (rows >= 0).all(), "cortical voxel outside the fit mask"
        m_all = np.asarray(measured, float)[rows]
        out = {k: np.empty(len(rows)) for k in par}
        for s in range(0, len(rows), CHUNK):
            W = PW.PE.posterior(m_all[s:s + CHUNK], L, q)
            for k in par:
                out[k][s:s + CHUNK] = PW.interval_width(W, order[k], par[k][order[k]]) / prior_w[k]
        for k in par:
            have[f"{arm}_{k}"] = out[k]
        have["ras_idx"] = ras
        CACHE.parent.mkdir(exist_ok=True)
        np.savez_compressed(CACHE, **have)
        print(f"  widths {arm}: {len(rows)} voxels; median k_io {np.median(out['kio']):.3f}, "
              f"rho {np.median(out['rho']):.3f}, V {np.median(out['V']):.3f}", flush=True)
    return have


PE_LIB = PW.PE.LIB


def relsd_volume(arm, p, shape, fine=False):
    """Voxel posterior SD / posterior mean from the fit maps (canonical RAS; NaN where the mean is not positive).
    fine=True: from the 2x rho/V refit of the cortical voxels (finegrid/fits), NaN elsewhere."""
    if fine:
        z = np.load(HERE.parent / "finegrid" / "fits" / f"{REP}_ses-01_{arm}.npz")
        sel = z["region"] == 0                                    # cortical_GM
        m, sd = z[f"mean_{p}"][sel].astype(float), z[f"sd_{p}"][sel].astype(float)
        vol = np.full(int(np.prod(shape)), np.nan)
        pos = m > 0
        vol[z["ras_idx"][sel][pos]] = sd[pos] / m[pos]
        return vol.reshape(shape)
    f = C.fit_folder(REP, "ses-01", "real", arm, "bayes")
    m = C.load_ras(f / f"{p}_mean.nii.gz")[0].astype(float)
    sd = C.load_ras(f / f"{p}_std.nii.gz")[0].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(m > 0, sd / m, np.nan).reshape(shape)


def colour_map(name):
    """'gray' or 'hot', starting slightly above black so low values stay visible on the black background."""
    from matplotlib.colors import LinearSegmentedColormap
    base = plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(f"{name}_lifted", base(np.linspace(0.15, 1.0, 256)))


def main(linear=False, relsd=False, params=None, cmap=None, fine=False, raw=False):
    """relsd=True maps posterior SD / posterior mean (from the fits' mean and SD maps, linear units) instead of the
    width ratio, linear colour scale 0-150%; writes fig5_surface_relsd.png. params: subset of rows (e.g. ["rho", "V"]);
    cmap: 'gray' or 'hot' instead of the default multi-hue map. Both change the output name.
    fine=True (relsd only): fits and cohort labels from the 2x rho/V refit; adds the suffix _rhoV2x."""
    if fine and not relsd:
        sys.exit("--fine needs --relsd: the posterior interval widths were not recomputed with the 2x rho/V library")
    rows_ = [r for r in PARAMS if params is None or r[0] in params]
    if cmap:
        S.CORTEX_CMAP = colour_map(cmap)          # read by surface_tile and dark_colorbar at call time
    suffix = ("" if params is None else "_" + "".join(params)) + (f"_{cmap}" if cmap else "") + \
        ("_unsmoothed" if raw else "") + ("_rhoV2x" if fine else "")
    wid = None if relsd else compute_widths(ARMS)
    shape = C.get_geom(REP, "ses-01", "real").shape
    if relsd:
        cohort = (pd.read_csv(PI / ("sd_region_medians_allrois_rhoV2x.csv" if fine else "sd_region_medians_allrois.csv"))
                  .query("region == 'cortical_GM'")
                  .groupby("arm").median(numeric_only=True))
        norm = Normalize(0.0, 1.5)
    else:
        cohort = (pd.read_csv(PI / "posterior_width.csv").query("region == 'cortical_GM'")
                  .groupby("arm").median(numeric_only=True))
        norm = Normalize(0.0, 1.0) if linear else LogNorm(0.03, 1.0)
    W_, H_ = 15.0, 1.9 * len(rows_)               # 5.7 in for three rows, as Fig. 3
    f = lambda inch: inch / H_                     # noqa: E731  vertical offsets in inches -> figure fraction
    fig = plt.figure(figsize=(W_, H_), facecolor="black")
    left, right, top, bottom = 0.055, 0.915, 1 - f(0.655), f(0.257)
    gw = (right - left) / len(ARMS)
    rh = (top - bottom) / len(rows_)
    for gi, arm in enumerate(ARMS):
        xg = left + gi * gw
        fig.text(xg + gw / 2, top + f(0.257), TICK[arm], ha="center", va="bottom", fontsize=11,
                 color={"A6_D19_all": "#b08ae0", "A8_all": "white"}.get(arm, COLOR[arm]), fontweight="bold")
        fig.text(xg + gw * 0.27, top + f(0.068), "lateral", ha="center", fontsize=7.5, color="#9a9a9a")
        fig.text(xg + gw * 0.73, top + f(0.068), "medial", ha="center", fontsize=7.5, color="#9a9a9a")
        if gi:
            fig.add_artist(Line2D([xg, xg], [bottom + f(0.114), top + f(0.4)], transform=fig.transFigure,
                                  color="#3a3a3a", lw=0.8))
    for ri, (p, lab) in enumerate(rows_):
        yb = top - (ri + 1) * rh
        fig.text(0.012, yb + rh * 0.55, lab, color="white", fontsize=15, va="center")
        for gi, arm in enumerate(ARMS):
            if relsd:
                vol_ = relsd_volume(arm, p, shape, fine)
                vals = S.sample_nearest(REP, "lh", vol_) if raw else S.sample(REP, "lh", vol_)
                label = f"cohort cortex {100 * cohort.loc[arm, f'relsd_{p}']:.0f}%"
            else:
                vol = np.full(int(np.prod(shape)), np.nan)
                vol[wid["ras_idx"]] = wid[f"{arm}_{p}"]
                vals = (S.sample_nearest if raw else S.sample)(REP, "lh", vol.reshape(shape))
                label = f"cohort cortex {cohort.loc[arm, f'width_{p}']:.2f}"
            xg = left + gi * gw
            for k, view in enumerate(("lateral", "medial")):
                surface_tile(fig, [xg + k * gw / 2, yb + f(0.2), gw / 2, rh * 0.95], vals, norm, view)
            fig.text(xg + gw / 2, yb + f(0.068), label, ha="center", va="bottom", fontsize=7.5, color="#bdbdbd")
        print("  row", p, flush=True)
    if relsd:
        dark_colorbar(fig, [right + 0.008, top - len(rows_) / 2 * rh + f(0.114), 0.058, f(0.114)], norm,
                      "posterior SD /\nposterior mean", [0, 0.75, 1.5], fmt="{:.0%}", color="white")
        fig.text(0.5, f(0.034), f"Posterior SD / posterior mean (linear units; linear colour scale, values above 150% "
                 f"clipped), {REP} (representative subject), left hemisphere{', nearest-voxel sampling' if raw else ''}. Under each protocol: cohort median "
                 "(14 subjects) of the regional median cortical SD / mean.", ha="center", va="bottom", fontsize=7.8,
                 color="#bdbdbd")
        save(fig, f"fig5_surface_relsd{suffix}.png", face="black")
        return
    dark_colorbar(fig, [right + 0.012, top - 1.5 * rh + 0.02, 0.066, 0.02], norm, "posterior / prior\n90% width",
                  [0, 0.5, 1.0] if linear else [0.03, 0.1, 0.3, 1.0], color="white")
    fig.text(0.5, 0.006, f"Posterior-to-prior 90% interval-width ratio (widths of log ρ, log V and k$_{{io}}$; "
             f"1 = equal widths; {'linear' if linear else 'log'} colour scale), {REP} (representative subject), left "
             "hemisphere. Under each protocol: cohort median of the cortical width (14 subjects).", ha="center",
             va="bottom", fontsize=7.8, color="#bdbdbd")
    save(fig, "fig5_surface_width_linear.png" if linear else "fig5_surface_width.png", face="black")
    # consistency with the 400-voxel sample of posterior_width.csv for this subject
    pw = pd.read_csv(PI / "posterior_width.csv").query("sub == @REP and region == 'cortical_GM'").set_index("arm")
    for arm in ARMS:
        print(f"  {arm}: all-voxel median " + ", ".join(f"{p} {np.median(wid[f'{arm}_{p}']):.3f}" for p, _ in PARAMS)
              + "  | 400-voxel " + ", ".join(f"{p} {pw.loc[arm, f'width_{p}']:.3f}" for p, _ in PARAMS))


if __name__ == "__main__":
    arg = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    main(linear="--linear" in sys.argv, relsd="--relsd" in sys.argv,
         params=arg["--rows"].split(",") if "--rows" in arg else None, cmap=arg.get("--cmap"),
         fine="--fine" in sys.argv, raw="--raw" in sys.argv)
