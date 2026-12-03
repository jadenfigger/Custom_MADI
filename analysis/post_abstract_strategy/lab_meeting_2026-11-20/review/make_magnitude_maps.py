"""Magnitude-matched axial comparison, preserving the original products.

Run from the repository root. --refit recomputes CDMD only; C2 arrays are always
copied unchanged from the original map cache. No 4D acquisition is re-extracted.
"""
from __future__ import annotations
import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent
module_spec = importlib.util.spec_from_file_location("original_maps", ORIGINAL / "make_maps.py")
original = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(original)
REPO, WORK = original.REPO, original.WORK
pas = original.pas
SIGMA, PARAMS, SCALES = original.SIGMA, original.PARAMS, original.SCALES
SPECS = tuple(dict(s) for s in original.SPECS)
SPECS[0].update(maps="cdmdmag_sub-002_maps.npz", signal="Magnitude, second-moment floor corrected")
CACHE = HERE / "magnitude_map_cache.npz"
DWI = REPO / "data/subjects/cdmd/sub-002/ses-01/dwi/sub-002_ses-01_dwi"


def input_provenance():
    paths = [ORIGINAL / "map_cache.npz", ORIGINAL / "make_maps.py", Path(__file__),
             WORK / SPECS[0]["maps"], WORK / SPECS[1]["maps"],
             WORK / SPECS[0]["library"], WORK / SPECS[1]["library"],
             WORK.parent / "probes/cdmd_maps_prep.py", WORK.parent / "probes/c2_sub01_prep.py",
             WORK.parent / "probes/pas.py", REPO / "scripts/edema/edema_figures/windowing.py",
             REPO / "analysis/cdmd_cohort/data_prep/status/sub-002_ses-01.json"]
    paths += [Path(str(DWI) + ext) for ext in (".nii.gz", ".bval", ".bvec", ".delta", ".json")]
    hashes = {str(p.relative_to(REPO)): original.sha(p) for p in paths}
    img = nib.load(str(DWI) + ".nii.gz")  # Header only; no 4D extraction.
    bval = np.loadtxt(str(DWI) + ".bval").ravel()
    delta = np.loadtxt(str(DWI) + ".delta").ravel()
    pairs = sorted({(float(d), float(b)) for d,b in zip(delta,bval) if b >= 50})
    counts = [int(((delta == d) & (bval == b)).sum()) for d,b in pairs]
    assert len(bval) == len(delta) == img.shape[3] == 850
    assert int((bval < 25).sum()) == 50
    prep = (WORK.parent / "probes/cdmd_maps_prep.py").read_text(encoding="utf-8")
    assert '"mag": ("sub-002_ses-01_dwi", "cdmdmag_sub-002_maps.npz")' in prep
    with np.load(WORK / SPECS[0]["maps"]) as z:
        np.testing.assert_array_equal(z["shells"], pairs)
        np.testing.assert_array_equal(z["n_dirs"], counts)
        np.testing.assert_allclose(z["affine"], img.affine, rtol=0, atol=1e-10)
        assert z["b0"].shape == img.shape[:3]
        assert nib.aff2axcodes(z["affine"]) == ("L", "A", "S")
        # Jensen inequality confirms these are consistent normalized moments.
        assert np.min(z["msq"] - z["mean"] ** 2) > -1e-6
    status = json.loads(paths[-1].read_text()) if False else json.loads((REPO / "analysis/cdmd_cohort/data_prep/status/sub-002_ses-01.json").read_text())
    assert status["verified"] and status["md5_ok"]
    return dict(hashes=hashes, source_shape=list(img.shape), source_affine=img.affine.tolist(),
                n_b0=50, magnitude_source=str(Path(str(DWI)+".nii.gz").relative_to(REPO)),
                magnitude_moments=str((WORK/SPECS[0]["maps"]).relative_to(REPO)),
                correction="sqrt(max(msq - 2*sigma_map**2, 0)); sigma_map=sqrt(uniform_filter(halfdiff_b50**2,5)*n_dirs_b50)/2",
                normalization="CDMD: own 50-b0 run mean; C2: own b0 mean separately in four AP blocks, PA b0 excluded",
                mask="original CDMD slice mask retained exactly; C2 arrays copied exactly",
                sigma_m=SIGMA, amplitude=1., nominal_parameters=list(PARAMS), version=1)


def load_original():
    with np.load(ORIGINAL / "map_cache.npz") as z:
        signature = json.loads(str(z["signature"]))
        assert signature["hashes"] == original.sources(), "Original cache inputs changed"
        return {s["key"]: {k.split("__",1)[1]:z[k].copy() for k in z.files if k.startswith(s["key"]+"__")} for s in SPECS}


def fit_cdmd(old):
    spec = SPECS[0]
    lib = pas.Lib(WORK / spec["library"])
    shells = old["shells"].copy()
    L = lib.signals(shells)
    with np.load(WORK / spec["library"]) as z:
        eligible = (~z["is_free_water"]) & (z["vis"] >= .40) & (z["vis"] <= .99)
        P = np.column_stack([z[p][eligible] for p in PARAMS]) * SCALES
    assert lib.N == 74613 and len(P) == lib.N
    assert np.isfinite(L).all() and np.isfinite(P).all()
    assert np.all(lib.q >= 0) and np.isclose(lib.q.sum(),1)
    with np.load(WORK / spec["maps"]) as z:
        k = spec["slice"]
        np.testing.assert_allclose(z["affine"], old["affine"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(z["affine"][:3,:3], np.diag(np.diag(z["affine"][:3,:3])), atol=1e-6)
        mask = old["mask"].copy()
        ix = [original.shell_index(z["shells"],d,b) for d,b in shells]
        i50 = original.shell_index(z["shells"],spec["short"],50.)
        hd = z["halfdiff"][i50].astype(float)
        variance = ndi.uniform_filter(hd ** 2,5).clip(min=0)
        sigma_map = np.sqrt(variance[:,:,k] * z["n_dirs"][i50]) / 2
        msq = z["msq"][ix,:,:,k].astype(float)
        corrected = np.sqrt(np.clip(msq - 2*sigma_map[None] ** 2,0,None))
        m = corrected[:,mask].T
        raw_mean = z["mean"][ix,:,:,k].astype(float)
        affine = z["affine"].copy(); b0 = z["b0"][:,:,k].copy()
        counts = z["n_dirs"][ix].copy()
    assert np.isfinite(m).all() and mask.sum() == 3703
    means = np.empty((len(m),3)); mass_error = 0.
    for start in range(0,len(m),96):
        ll = pas.loglik(m[start:start+96],L,SIGMA)
        w = np.exp(ll-ll.max(1,keepdims=True))*lib.q[None]
        w /= w.sum(1,keepdims=True)
        mass_error = max(mass_error,float(np.abs(w.sum(1)-1).max()))
        means[start:start+96] = w @ P
    check = np.linspace(0,len(m)-1,5,dtype=int)
    direct=[]; ll_errors=[]
    for i in check:
        ll = -.5 * np.square((L-m[i])/SIGMA).sum(1)
        ll_errors.append(np.max(np.abs(ll-pas.loglik(m[i:i+1],L,SIGMA)[0])))
        w = lib.q*np.exp(ll-ll.max()); w/=w.sum()
        direct.append(w @ P)
    error = np.max(np.abs(np.array(direct)-means[check]),axis=0)
    assert error.max() < 1e-9 and max(ll_errors) < 1e-8
    maps = np.full(mask.shape+(3,),np.nan); maps[mask] = means
    return dict(maps=maps,mask=mask,b0=b0,affine=affine,signals=m,sigma_map=sigma_map,
                shells=shells,n_candidates=np.array(lib.N),direct_error=error,mass_error=np.array(mass_error),
                corrected_signal_slice=corrected,normalized_msq_slice=msq,normalized_mean_slice=raw_mean,
                n_dirs=counts,direct_check_indices=check,direct_loglik_max_abs_error=np.array(max(ll_errors)))


def make_figure(data):
    # Reuse the edema montage's exact panel renderer and black-canvas styling.
    sys.path.insert(0, str(REPO))
    from scripts.edema.edema_figures.windowing import render_panel, style_dark_figure

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": "0.92", "pdf.fonttype": 42})
    labels = [r"$k_{\rm io}$", r"$V$", r"$\rho$"]
    units = [r"s$^{-1}$", "pL", r"$10^6$ cells/$\mu$L"]
    lims = [(0, 130), (0, 2), (0, 3)]
    ticks = [[0, 65, 130], [0, 1, 2], [0, 1.5, 3]]

    # Common centered physical FOV: the union of both mask bounding boxes,
    # plus 3 mm per side. Native unequal x/y spacing remains visible.
    geometry = {}
    brain_spans = []
    for spec in SPECS:
        d = data[spec["key"]]
        sx, sy = np.abs(np.diag(d["affine"])[:2])
        xx, yy = np.where(d["mask"])
        cx, cy = (xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2
        geometry[spec["key"]] = [(-.5-cx)*sx, (d["mask"].shape[0]-.5-cx)*sx,
                                  (-.5-cy)*sy, (d["mask"].shape[1]-.5-cy)*sy]
        brain_spans.append(((xx.max()-xx.min()+1)*sx, (yy.max()-yy.min()+1)*sy))
    fov_x, fov_y = np.max(brain_spans, axis=0) + 6.

    # Lay out in inches so axes have the exact same mm-to-inch scale.
    panel_h = 2.85
    panel_w = panel_h * fov_x / fov_y
    left, bottom, row_gap, header = .88, .12, .06, .51
    cbar_gap, cbar_w, tick_space = .055, .065, .34
    column_step = panel_w + cbar_gap + cbar_w + tick_space
    fig_w = left + 3 * column_step + .02
    fig_h = bottom + 2 * panel_h + row_gap + header
    fig = plt.figure(figsize=(fig_w, fig_h))
    for row, spec in enumerate(SPECS):
        d = data[spec["key"]]
        d["plot_error"] = np.zeros(3)
        y = bottom + (1-row) * (panel_h + row_gap)
        for col in range(3):
            x = left + col * column_step
            ax = fig.add_axes([x/fig_w, y/fig_h, panel_w/fig_w, panel_h/fig_h])
            image = d["maps"][:, :, col].T
            im = render_panel(ax, image, d["mask"].T, *lims[col])
            im.set_extent(geometry[spec["key"]])
            im.set_interpolation("nearest")
            ax.set(xlim=(-fov_x/2, fov_x/2), ylim=(-fov_y/2, fov_y/2), aspect="equal")
            plotted = im.get_array()
            np.testing.assert_array_equal(np.ma.getmaskarray(plotted), ~d["mask"].T)
            np.testing.assert_array_equal(plotted.compressed(), image[d["mask"].T])
            d["plot_error"][col] = np.max(np.abs(plotted.compressed() - image[d["mask"].T]))
            assert d["plot_error"][col] == 0
            if col == 0:
                ax.text(-.055, .5, "CDMD\nsub-002" if row == 0 else "C2\nsub-01",
                        transform=ax.transAxes, ha="right", va="center", size=10)
                for xpos, align, letter in ((.004, "left", "R"), (.996, "right", "L")):
                    ax.text(xpos, .5, letter, transform=ax.transAxes,
                            ha=align, va="center", size=6.5)
            if row == 0:
                ax.set_title(labels[col] + "\n" + units[col], fontsize=11, pad=7)
            else:
                cax = fig.add_axes([(x+panel_w+cbar_gap)/fig_w, bottom/fig_h,
                                    cbar_w/fig_w, (2*panel_h+row_gap)/fig_h])
                cb = fig.colorbar(im, cax=cax, ticks=ticks[col],
                                  extend="max" if col else "neither", extendfrac=.015)
                cb.ax.tick_params(labelsize=9, length=2, width=.6, pad=3)
    style_dark_figure(fig)
    fig.savefig(HERE / "madi_map_comparison_magnitude.png", dpi=300, facecolor=fig.get_facecolor())
    fig.savefig(HERE / "madi_map_comparison_magnitude.pdf", facecolor=fig.get_facecolor())
    plt.close(fig)



def write_validation(data, old):
    rows=[]
    for spec in SPECS:
        key=spec["key"]; d=data[key]
        np.testing.assert_array_equal(d["mask"],old[key]["mask"])
        for j,p in enumerate(PARAMS):
            v=d["maps"][:,:,j][d["mask"]]; previous=old[key]["maps"][:,:,j][d["mask"]]
            lo,hi=[(0,130),(0,2),(0,3)][j]
            rows.append(dict(dataset=key,parameter=p,unit=["s^-1","pL","million cells/uL"][j],native_slice=spec["slice"],n_voxels=len(v),n_candidates=int(d["n_candidates"]),
                min=v.min(),median=np.median(v),p95=np.percentile(v,95),max=v.max(),original_median=np.median(previous),median_change=np.median(v)-np.median(previous),
                median_paired_change=np.median(v-previous),display_min=lo,display_max=hi,n_above_scale=int((v>hi).sum()),
                direct_likelihood_max_abs_error=d["direct_error"][j],posterior_mass_max_abs_error=float(d["mass_error"]),
                source_to_display_max_abs_error=d["plot_error"][j],mask_equal_original=True,c2_exact_reuse=key=="C2",
                affine_orientation="LAS",display_orientation="R-left L-right A-top P-bottom"))
    with (HERE/"magnitude_map_validation.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    return rows


def write_provenance(provenance, data, rows):
    lines=["# Magnitude-matched axial MADI maps", "",
        "CDMD sub-002 ses-01 now uses the magnitude acquisition, with the same second-moment correction as C2. The original real-signal maps and every original source file are preserved.", "",
        "The existing normalized magnitude moment cache is reused; no 4D source re-extraction was needed. The preparation code explicitly maps `mag` to `sub-002_ses-01_dwi.nii.gz`. Its 850-volume header, affine, 16 shell pairs, direction counts and 50 b0 volumes agree with magnitude metadata. The cohort status verifies the published source archive MD5. The legacy moment cache has no embedded source hash, so this verifies preparation-path and metadata consistency rather than claiming an independent bitwise regeneration of its moments.", "",
        "Both datasets use `sigma_map = sqrt(uniform_filter(halfdiff_b50**2, size=5) * n_dirs_b50) / 2` in normalized per-volume signal units. The filter is applied in 3D with SciPy's default reflect boundary mode. The fitting signal is `sqrt(max(msq - 2*sigma_map**2, 0))`, where msq is the mean of squared normalized magnitude directions; this is not the square of the directional mean. The same b=50 short-time estimate is used for all nine shells.", "",
        "Normalization still differs by acquisition organization: CDMD divides by its own run's mean of 50 magnitude b0 volumes; C2 divides by each of four AP blocks' own b0 mean and excludes PA b0. No shared numerical S0 is imposed. The correction and likelihood sigma are dimensionless after b0 normalization; the local per-volume noise estimate is distinct from fixed shell-mean likelihood sigma_m=0.010934.", "",
        "CDMD slice 75 keeps exactly the original real-derived 3,703-voxel mask to isolate the signal treatment. C2 slice 43 keeps all original cache arrays exactly (3,543 voxels), including corrected signals, mask, maps, sigma map and affine. The original cache signature is checked against the current original inputs. C2 is not refitted.", "",
        "Fit: 74,613 eligible non-free-water entries with realized 0.40<=vis<=0.99, protocol-matched rho/V 2x libraries, fixed amplitude one, D0=3 um^2/ms, nine original shells, stored physical quadrature weights normalized over eligible entries. The maps are posterior means of nominal kios, Vs and rhos labels. Units are s^-1, pL and million cells/uL respectively. These are descriptive model-conditional maps for different people, not an isolated diffusion-time effect.", "",
        "Display duplicates the original two subject rows and three parameter columns using the edema render_panel/style_dark_figure helpers: black background, grayscale, common physical FOV derived from unchanged masks, native spacing, LAS-affine checks, R-left/L-right/A-top/P-bottom, nearest interpolation. Shared limits: k_io 0-130 s^-1; V 0-2 pL; rho 0-3 million cells/uL. Full unclipped values remain cached.", "",
        "## Slice medians in the identical masks", "", "| Dataset | Parameter | Original | Magnitude matched | Change | Unit |", "|---|---|---:|---:|---:|---|"]
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['parameter']} | {r['original_median']:.8g} | {r['median']:.8g} | {r['median_change']:+.8g} | {r['unit']} |")
    d=data["CDMD"]
    lines += ["", "## Checks and reproduction", "",
        f"Explicit squared-residual likelihoods at five evenly spaced fitted CDMD voxels reproduce pas.loglik to max absolute log-likelihood error {float(d['direct_loglik_max_abs_error']):.6g}; nominal posterior-mean absolute errors: {d['direct_error'].tolist()}. Maximum posterior mass error: {float(d['mass_error']):.6g}. The plotted masked arrays equal the cached transposed arrays exactly. C2 array equality and cache reload checks are exact, including NaNs.", "",
        "Run `python analysis/post_abstract_strategy/lab_meeting_2026-11-20/review/make_magnitude_maps.py`. Use `--refit` to recompute CDMD. Cache signatures include all source hashes and processing choices, including this script. The new cache stores corrected full-slice signals and fitted signals, original mask, parameter maps, local sigma map, normalized moments, shells and provenance JSON. A repeat run validates and reloads it.", "", "## SHA-256 inputs", "", "| Path relative to repository | SHA-256 |", "|---|---|"]
    lines += [f"| `{p}` | `{h}` |" for p,h in provenance["hashes"].items()]
    (HERE/"magnitude_map_provenance.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--refit",action="store_true"); args=parser.parse_args()
    provenance=input_provenance(); signature=json.dumps(provenance,sort_keys=True)
    old=load_original()
    if CACHE.exists() and not args.refit:
        with np.load(CACHE) as z:
            assert str(z["signature"])==signature,"Inputs changed; rerun with --refit"
            data={s["key"]:{k.split("__",1)[1]:z[k].copy() for k in z.files if k.startswith(s["key"]+"__")} for s in SPECS}
    else:
        print("Fitting magnitude-corrected CDMD slice 75",flush=True)
        data={"CDMD":fit_cdmd(old["CDMD"]),"C2":{k:v.copy() for k,v in old["C2"].items()}}
        np.savez_compressed(CACHE,signature=np.array(signature),provenance_json=np.array(signature),**{key+"__"+k:v for key,d in data.items() for k,v in d.items()})
    for k,v in old["C2"].items(): np.testing.assert_array_equal(data["C2"][k],v)
    np.testing.assert_array_equal(data["CDMD"]["mask"],old["CDMD"]["mask"])
    np.testing.assert_array_equal(data["CDMD"]["corrected_signal_slice"][:,data["CDMD"]["mask"]].T,data["CDMD"]["signals"])
    np.testing.assert_array_equal(data["CDMD"]["corrected_signal_slice"],np.sqrt(np.clip(data["CDMD"]["normalized_msq_slice"]-2*data["CDMD"]["sigma_map"][None]**2,0,None)))
    make_figure(data); rows=write_validation(data,old); write_provenance(provenance,data,rows)
    print(json.dumps(rows,indent=2)); print("Wrote magnitude maps and provenance",flush=True)


if __name__=="__main__": main()
