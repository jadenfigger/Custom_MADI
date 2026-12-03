"""Fit and render two axial slices; never fit or read an entire 4D acquisition.

Run from the repository root. --refit discards the local derived cache. The saved
cache contains the exact plotted arrays and the normalized signals used to fit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
REPO = HERE.parents[2]
WORK = HERE.parent / "work"
sys.path.insert(0, str(HERE.parent / "probes"))
import pas

SIGMA = 0.010934
PARAMS = ("nominal_kios", "nominal_Vs", "nominal_rhos")
SCALES = np.array([1., 1., 1e-6])
SPECS = (
    dict(key="CDMD", name="CDMD sub-002 · ses-01", maps="cdmdreal_sub-002_maps.npz",
         library="lib_d8_D19-49_allb_rhoV2x.npz", short=19., long=49., pulse=8.,
         slice=75, signal="Phase-corrected real signal"),
    dict(key="C2", name="Connectome 2.0 sub-01", maps="c2pre_sub-01_maps.npz",
         library="lib_d6_D13-30_allb_rhoV2x.npz", short=13., long=30., pulse=6.,
         slice=43, signal="Author-preprocessed magnitude · floor corrected"),
)
BS = [1500., 2400., 3450., 4750., 6000.]
BL = [2300., 4250., 6750., 9850.]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sources():
    return {str(WORK / s[k]): sha(WORK / s[k]) for s in SPECS for k in ("maps", "library")}


def shell_index(available, delta, b):
    hits = np.flatnonzero((np.abs(available[:, 0] - delta) <= .6)
                         & (np.abs(available[:, 1] - b) <= 60))
    assert len(hits) == 1, (delta, b, hits)
    return int(hits[0])


def fit_slice(spec):
    lib = pas.Lib(WORK / spec["library"])
    shells = np.array([(spec["short"], b) for b in BS] + [(spec["long"], b) for b in BL])
    L = lib.signals(shells)
    with np.load(WORK / spec["library"]) as z:
        eligible = (~z["is_free_water"]) & (z["vis"] >= .40) & (z["vis"] <= .99)
        P = np.column_stack([z[p][eligible] for p in PARAMS]) * SCALES
    assert len(P) == lib.N and np.isfinite(L).all() and np.isfinite(P).all()
    assert np.all(lib.q >= 0) and np.isclose(lib.q.sum(), 1)
    with np.load(WORK / spec["maps"]) as z:
        b0, affine = z["b0"], z["affine"]
        # LAS is established from the affine, rather than assumed from the array.
        assert nib.aff2axcodes(affine) == ("L", "A", "S")
        np.testing.assert_allclose(affine[:3, :3], np.diag(np.diag(affine[:3, :3])), atol=1e-6)
        k = spec["slice"]
        brain = ndi.binary_erosion(ndi.binary_fill_holes(b0 > .3 * np.percentile(b0, 98)), iterations=2)
        # Fill internal slice holes so ventricles/deep tissue are not presented
        # as missing brain. Every included voxel is fitted; maps are not inpainted.
        mask = ndi.binary_fill_holes(brain[:, :, k])
        ix = [shell_index(z["shells"], d, b) for d, b in shells]
        signal = z["mean"][ix, :, :, k].astype(float)
        sigma_map = np.zeros(mask.shape)
        if spec["key"] == "C2":
            i50 = shell_index(z["shells"], spec["short"], 50.)
            hd = z["halfdiff"][i50].astype(float)
            variance = ndi.uniform_filter(hd ** 2, 5).clip(min=0)
            sigma_map = np.sqrt(variance[:, :, k] * z["n_dirs"][i50]) / 2
            msq = z["msq"][ix, :, :, k].astype(float)
            signal = np.sqrt(np.clip(msq - 2 * sigma_map[None] ** 2, 0, None))
        m = signal[:, mask].T
        assert np.isfinite(m).all() and len(m) > 100
        reference_b0 = b0[:, :, k].copy()
    means = np.empty((len(m), 3))
    max_mass_error = 0.
    for start in range(0, len(m), 96):
        ll = pas.loglik(m[start:start + 96], L, SIGMA)
        w = np.exp(ll - ll.max(1, keepdims=True)) * lib.q[None]
        w /= w.sum(1, keepdims=True)
        max_mass_error = max(max_mass_error, float(np.abs(w.sum(1) - 1).max()))
        means[start:start + 96] = w @ P
    # Independent explicit residual likelihood checks five voxels, avoiding the
    # expanded quadratic used above. This also checks the nominal label mapping.
    check = np.linspace(0, len(m) - 1, 5, dtype=int)
    direct = []
    for i in check:
        ll = -.5 * np.square((L - m[i]) / SIGMA).sum(1)
        w = lib.q * np.exp(ll - ll.max()); w /= w.sum()
        direct.append(w @ P)
    direct_error = np.max(np.abs(np.array(direct) - means[check]), axis=0)
    assert np.max(direct_error) < 1e-9
    maps = np.full(mask.shape + (3,), np.nan)
    maps[mask] = means
    # The display transposes x,y without flipping: native x increases toward L,
    # y toward A, thus display left=R, right=L, top=A, bottom=P.
    for j in range(3):
        np.testing.assert_array_equal(maps[:, :, j].T.T, maps[:, :, j])
    return dict(maps=maps, mask=mask, b0=reference_b0, affine=affine, signals=m,
                sigma_map=sigma_map, shells=shells, n_candidates=np.array(lib.N),
                direct_error=direct_error, mass_error=np.array(max_mass_error))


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
    fig.savefig(HERE / "madi_map_comparison.png", dpi=300, facecolor=fig.get_facecolor())
    fig.savefig(HERE / "madi_map_comparison.pdf", facecolor=fig.get_facecolor())
    plt.close(fig)


def write_validation(data):
    rows=[]
    for spec in SPECS:
        d=data[spec["key"]]
        for j,p in enumerate(PARAMS):
            values=d["maps"][:,:,j][d["mask"]]
            lo,hi=[(0,130),(0,2),(0,3)][j]
            rows.append(dict(dataset=spec["name"],parameter=p,unit=["s^-1","pL","million cells/uL"][j],
                             native_slice=spec["slice"],n_voxels=len(values),n_candidates=int(d["n_candidates"]),
                             min=values.min(),median=np.median(values),p95=np.percentile(values,95),max=values.max(),
                             display_min=lo,display_max=hi,n_above_scale=int((values>hi).sum()),
                             direct_likelihood_max_abs_error=d["direct_error"][j],
                             posterior_mass_max_abs_error=float(d["mass_error"]),
                             source_to_display_max_abs_error=d["plot_error"][j],affine_orientation="LAS",display_orientation="R-left L-right A-top P-bottom"))
    with (HERE/"map_validation.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--refit",action="store_true")
    args=parser.parse_args();HERE.mkdir(exist_ok=True)
    hashes=sources();signature=json.dumps(dict(specs=SPECS,sigma=SIGMA,hashes=hashes,version=2),sort_keys=True)
    cache=HERE/"map_cache.npz"
    data={}
    if cache.exists() and not args.refit:
        with np.load(cache) as z:
            assert str(z["signature"])==signature,"Inputs changed; rerun with --refit"
            for spec in SPECS:
                prefix=spec["key"]+"__"
                data[spec["key"]]={k[len(prefix):]:z[k] for k in z.files if k.startswith(prefix)}
    else:
        for spec in SPECS:
            print("Fitting",spec["name"],"slice",spec["slice"],flush=True)
            data[spec["key"]]=fit_slice(spec)
        np.savez_compressed(cache,signature=np.array(signature),**{key+"__"+k:v for key,d in data.items() for k,v in d.items()})
    make_figure(data);write_validation(data)
    print("Wrote maps and validation to",HERE)
    print(json.dumps(hashes,indent=2))


if __name__=="__main__":main()
