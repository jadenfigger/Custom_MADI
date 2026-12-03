"""Cortical surface maps of sub-002 on its own FastSurfer surfaces (instead of the marching-cubes shell of
pi_update/cortex_surface.py).

Stages (run from the repo root on Windows; FreeSurfer steps go through WSL2 Ubuntu):
  prep     DWI-grid NIfTIs in derivatives/fastsurfer/sub-002/dwi_proj/maps: mean b0 (volume 0 of the delta-19
           part-real shell average), posterior means of k_io, rho (10^6 cells/uL), V for five protocols, the
           posterior-to-prior width ratios (rebuilt from cache/width_sub-002.npz, canonical RAS -> native grid, with
           an orientation round-trip check) and two masks: inclusion mask (keep) and cortical GM of the DWI-space
           aparc+aseg within it (ctxkeep, the voxels the width ratios exist for).
  project  bbregister (--dti, 6 dof, FreeSurfer 7.4.1) of the b0 to the FastSurfer T1; mri_vol2surf of every map to the
           left white surface at mid-thickness (--projfrac 0.5), nearest-neighbour, --surf-fwhm 0 (no smoothing).
  check    registration check: bbregister cost, Dice between the FastSurfer cortical ribbon mapped into DWI space and
           the DWI-space aparc+aseg cortex, and an overlay of the white/pial surfaces on the b0 (registration_check.png).
  figures  fig3_fs_means_zero.png, fig3_fs_means_log.png, fig5_fs_width_linear.png in abstract/figures_v3.

A vertex is drawn in colour only when the voxel it samples lies in the cortical-GM inclusion mask (ctxkeep), the
voxel set of the width ratios and of the cohort 'cortical_GM' statistics. Medial wall (outside label/lh.cortex.label):
dark grey; cortex without data (outside the DWI field of view, or the sampled voxel is not cortical GM of the
inclusion mask): mid grey.

    PYTHONUTF8=1 python analysis/cdmd_cohort/abstract/freesurfer/make_fs_surface_maps.py [prep project check figures]
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ABS = HERE.parent
REPO = ABS.parents[2]
PI = ABS.parent / "pi_update"
sys.path.insert(0, str(PI))
sys.path.insert(0, str(ABS.parent / "scripts"))
sys.path.insert(0, str(ABS))
import common as C  # noqa: E402
import cortex_surface as S  # noqa: E402
from make_abstract_v3_figures import COLOR, TICK, dark_colorbar, save  # noqa: E402

SUB, SES = "sub-002", "ses-01"
ARMS = ["A6_D19_all", "A7_D49_all", "A3_mixA", "A4_mixB", "A8_all"]
PARAMS = ["kio", "rho", "V"]
FSDIR = REPO / "data/subjects/cdmd/derivatives/fastsurfer"
SUBJ = FSDIR / SUB
PROJ = SUBJ / "dwi_proj"
MAPS, SURFMAPS, REG = PROJ / "maps", PROJ / "surf_maps", PROJ / "reg"
SMOOTH = PROJ / "surf_smooth"
B0_SRC = C.prep_file(SUB, SES, "real", 19)
WIDTH = ABS / "cache" / f"width_{SUB}.npz"
FINE = ABS.parent / "finegrid" / "fits"                              # refined-grid (rhoV2x) fits
FINE_CSV = ABS.parent / "pi_update" / "sd_region_medians_allrois_rhoV2x.csv"
NODATA_GREY = np.array([0.42, 0.42, 0.44])
FS_HOME = "$HOME/fs741/usr/local/freesurfer/7.4.1"


def wsl_path(p: Path) -> str:
    s = str(Path(p).resolve()).replace("\\", "/")
    return f"/mnt/{s[0].lower()}{s[2:]}"


def wsl(script: str):
    """Run a bash script in WSL Ubuntu with FreeSurfer 7.4.1 set up; raise on failure."""
    head = (f"set -eo pipefail\nexport FREESURFER_HOME={FS_HOME}\nexport FS_LICENSE=$HOME/fs_license.txt\n"
            f"set +e; source $FREESURFER_HOME/SetUpFreeSurfer.sh >/dev/null; set -e\nexport SUBJECTS_DIR={wsl_path(FSDIR)}\n")
    r = subprocess.run(["wsl", "-d", "Ubuntu", "--", "bash", "-s"], input=(head + script).encode(),
                       capture_output=True)
    out = r.stdout.decode(errors="replace") + r.stderr.decode(errors="replace")
    if r.returncode:
        print(out[-6000:])
        raise RuntimeError("WSL step failed")
    return out


# ---------------------------------------------------------------------------------------------------------- prep
def ras_to_native(arr_ras, native: nib.Nifti1Image):
    """Array on the closest-canonical (RAS) grid of `native` -> array on the native voxel grid."""
    canon = nib.as_closest_canonical(native)
    ornt = nib.orientations.ornt_transform(nib.io_orientation(canon.affine), nib.io_orientation(native.affine))
    img = nib.Nifti1Image(np.asarray(arr_ras, np.float32), canon.affine).as_reoriented(ornt)
    assert np.allclose(img.affine, native.affine, atol=1e-4), "canonical -> native affine mismatch"
    return np.asarray(img.dataobj)


def prep():
    MAPS.mkdir(parents=True, exist_ok=True)
    b0img = nib.load(B0_SRC)
    ref = nib.Nifti1Image(np.zeros(b0img.shape[:3], np.float32), b0img.affine, b0img.header)
    ref.header.set_data_shape(b0img.shape[:3])

    def write(name, arr):
        img = nib.Nifti1Image(np.asarray(arr, np.float32), b0img.affine)
        img.header.set_xyzt_units("mm")
        nib.save(img, MAPS / f"{name}.nii.gz")

    write("b0", np.asarray(b0img.dataobj)[..., 0])
    g = C.get_geom(SUB, SES, "real")
    # orientation round trip: native kio map -> canonical (load_ras) -> native must reproduce the file exactly
    f8 = C.fit_folder(SUB, SES, "real", "A8_all", "bayes") / "kio_mean.nii.gz"
    native8 = np.asarray(nib.load(f8).dataobj, np.float32)
    assert np.array_equal(ras_to_native(C.load_ras(f8)[0], ref), native8), "orientation round trip failed"
    ctx = np.zeros(g.shape, bool)
    ctx.ravel()[g.region_idx()["cortical_GM"]] = True
    write("mask_keep", ras_to_native(g.keep.astype(np.float32), ref))
    write("mask_ctxkeep", ras_to_native(ctx.astype(np.float32), ref))
    wid = np.load(WIDTH)
    assert np.array_equal(np.sort(wid["ras_idx"]), np.flatnonzero(ctx.ravel())), "width voxels != cortical GM"
    for arm in ARMS:
        f = C.fit_folder(SUB, SES, "real", arm, "bayes")
        for p in PARAMS:
            m = np.asarray(nib.load(f / f"{p}_mean.nii.gz").dataobj, np.float32)
            assert np.allclose(nib.load(f / f"{p}_mean.nii.gz").affine, b0img.affine)
            write(f"{arm}_{p}_mean", m / (1e6 if p == "rho" else 1.0))
            vol = np.full(int(np.prod(g.shape)), np.nan, np.float32)
            vol[wid["ras_idx"]] = wid[f"{arm}_{p}"]
            write(f"{arm}_{p}_width", ras_to_native(np.nan_to_num(vol.reshape(g.shape), nan=-1.0), ref))
    for arm in ARMS:                                               # refined-grid rhoV2x fits (cortical GM voxels only)
        z = _fine(arm)
        for p in PARAMS:
            mean = z[f"mean_{p}"].astype(np.float64) / (1e6 if p == "rho" else 1.0)
            sd = z[f"sd_{p}"].astype(np.float64) / (1e6 if p == "rho" else 1.0)
            for nm, val in ((f"{arm}_{p}_mean2x", mean),
                            (f"{arm}_{p}_relsd2x", np.where(mean > 0, sd / np.where(mean > 0, mean, 1), np.nan))):
                vol = np.full(int(np.prod(g.shape)), np.nan, np.float32)
                vol[z["ras_idx"]] = val
                write(nm, ras_to_native(np.nan_to_num(vol.reshape(g.shape), nan=-1.0), ref))
    print("prep: wrote", len(list(MAPS.glob("*.nii.gz"))), "volumes to", MAPS)


def _fine(arm):
    """sub-002 refined-grid (rhoV2x) fit restricted to cortical-GM voxels (region == 0)."""
    z = np.load(FINE / f"{SUB}_{SES}_{arm}.npz")
    k = z["region"] == 0
    return {key: z[key][k] for key in z.files if z[key].shape == z["region"].shape}


# ------------------------------------------------------------------------------------------------------- project
def project():
    SURFMAPS.mkdir(parents=True, exist_ok=True)
    REG.mkdir(parents=True, exist_ok=True)
    m, r, s = wsl_path(MAPS), wsl_path(REG), wsl_path(SURFMAPS)
    out = wsl(f"""
cd {r}
if [ ! -f {r}/b0_to_T1.lta ]; then
  bbregister --s {SUB} --mov {m}/b0.nii.gz --reg {r}/b0_to_T1.lta --dti --init-coreg --6 --o {r}/b0_in_T1.mgz       > {r}/bbregister.log 2>&1
fi
cat {r}/b0_to_T1.dat.mincost
if [ ! -f {r}/ribbon_in_dwi.nii.gz ]; then
  mri_vol2vol --mov {m}/b0.nii.gz --targ $SUBJECTS_DIR/{SUB}/mri/ribbon.mgz --lta {r}/b0_to_T1.lta --inv --nearest       --o {r}/ribbon_in_dwi.nii.gz > /dev/null
fi
for f in {m}/*.nii.gz; do
  n=$(basename $f .nii.gz)
  [ -f {s}/lh.$n.mgz ] && continue
  mri_vol2surf --mov $f --reg {r}/b0_to_T1.lta --hemi lh --surf white --projfrac 0.5 --interp nearest       --surf-fwhm 0 --o {s}/lh.$n.mgz > /dev/null
done
ls {s} | wc -l
""")
    print(out.strip())


# --------------------------------------------------------------------------------------------------------- check
def check():
    cost = np.loadtxt(REG / "b0_to_T1.dat.mincost").ravel()
    lta = (REG / "b0_to_T1.lta").read_text()
    rib = np.asarray(nib.load(REG / "ribbon_in_dwi.nii.gz").dataobj)
    seg = np.asarray(nib.load(C.seg_files(SUB, SES, "real")[1]).dataobj)
    lines = [f"bbregister (--dti, 6 dof) final cost {cost[0]:.4f} (mincost file: {' '.join(f'{c:g}' for c in cost)})"]
    for hemi, rl, lo in (("lh", 3, 1000), ("rh", 42, 2000)):
        a, b = rib == rl, (seg >= lo) & (seg < lo + 100)
        dice = 2 * (a & b).sum() / (a.sum() + b.sum())
        wa, wb = rib == rl - 1, np.isin(seg, [2] if hemi == "lh" else [41])
        dw = 2 * (wa & wb).sum() / (wa.sum() + wb.sum())
        lines.append(f"{hemi}: Dice FastSurfer ribbon (in DWI space) vs DWI aparc+aseg: cortex {dice:.3f}, "
                     f"cerebral WM {dw:.3f}")
    # coverage: cortex vertices of lh with a voxel of each mask at mid-thickness
    cortex = cortex_vertices()
    for mk in ("mask_keep", "mask_ctxkeep"):
        v = surf_map(mk)
        lines.append(f"lh cortex vertices sampling a {mk} voxel: {100 * np.mean(v[cortex] > 0.5):.1f}%")
    b0v = surf_map("b0")
    lines.append(f"lh cortex vertices inside the DWI field of view (b0 > 0): {100 * np.mean(b0v[cortex] > 0):.1f}%")
    txt = "\n".join(lines)
    print(txt)
    (HERE / "registration_check.txt").write_text(txt + "\n\nLTA:\n" + lta)
    overlay_png()


def overlay_png():
    """White (yellow) and pial (red) surfaces of both hemispheres over the b0 resampled to the T1 (orig.mgz)."""
    b0t = nib.load(REG / "b0_in_T1.mgz")
    vol = np.asarray(b0t.dataobj, float)
    vox2ras_tkr = b0t.header.get_vox2ras_tkr()
    ras2vox = np.linalg.inv(vox2ras_tkr)
    surfs = {}
    for hemi in ("lh", "rh"):
        for s in ("white", "pial"):
            v, f = nib.freesurfer.read_geometry(SUBJ / "surf" / f"{hemi}.{s}")
            surfs[(hemi, s)] = (np.c_[v, np.ones(len(v))] @ ras2vox.T)[:, :3], f
    fig, axes = plt.subplots(3, 4, figsize=(13, 10), facecolor="black")
    vmax = np.percentile(vol[vol > 0], 99.5)
    for row, axis in enumerate((0, 1, 2)):          # conformed LIA voxel axes: 0 sagittal, 1 axial, 2 coronal
        n = vol.shape[axis]
        for c, frac in enumerate((0.3, 0.42, 0.55, 0.68)):
            k = int(frac * n)
            ax = axes[row, c]
            sl = np.take(vol, k, axis=axis)
            ax.imshow(sl.T, cmap="gray", vmin=0, vmax=vmax, origin="upper")
            other = [a for a in (0, 1, 2) if a != axis]
            for (hemi, s), (v, f) in surfs.items():
                d = v[:, axis] - k
                tri = d[f]
                cross = (tri.min(1) < 0) & (tri.max(1) > 0)
                for t in f[cross]:
                    p = v[t]
                    dd = p[:, axis] - k
                    seg = []
                    for i, j in ((0, 1), (1, 2), (2, 0)):
                        if dd[i] * dd[j] < 0:
                            w = dd[i] / (dd[i] - dd[j])
                            seg.append(p[i] + w * (p[j] - p[i]))
                    if len(seg) == 2:
                        q = np.array(seg)[:, other]
                        ax.plot(q[:, 0], q[:, 1], color="yellow" if s == "white" else "red", lw=0.5)
            ax.set_axis_off()
            ax.set_title(f"{['sagittal', 'axial', 'coronal'][axis]} {k}", color="white", fontsize=8)
    fig.suptitle(f"{SUB}: mean b0 (DWI) resampled to the T1 by bbregister; FastSurfer white (yellow) and pial (red)",
                 color="white", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "registration_check.png", dpi=110, facecolor="black")
    plt.close(fig)
    print("wrote", HERE / "registration_check.png")


# ------------------------------------------------------------------------------------------------------ surfaces
_CACHE: dict = {}


def surf_map(name):
    return np.asarray(nib.load(SURFMAPS / f"lh.{name}.mgz").dataobj, float).ravel()


def cortex_vertices():
    if "cortex" not in _CACHE:
        v, _f = nib.freesurfer.read_geometry(SUBJ / "surf" / "lh.inflated")
        m = np.zeros(len(v), bool)
        m[nib.freesurfer.read_label(SUBJ / "label" / "lh.cortex.label")] = True
        _CACHE["cortex"] = m
    return _CACHE["cortex"]


def view_geometry(view):
    """Projected 2D triangles (front-facing only, back to front), their Lambert x sulc shade, and face indices."""
    key = ("view", view)
    if key in _CACHE:
        return _CACHE[key]
    v, f = nib.freesurfer.read_geometry(SUBJ / "surf" / "lh.inflated")
    sulc = nib.freesurfer.read_morph_data(SUBJ / "surf" / "lh.sulc")
    cam = np.array([-1.0, 0, 0]) if view == "lateral" else np.array([1.0, 0, 0])   # left hemisphere
    tri = v[f]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    if np.mean(((tri.mean(1) - v.mean(0)) * nrm).sum(1)) < 0:   # make normals point outwards
        nrm = -nrm
    front = nrm @ cam > 0
    # screen axes: viewer looks along -cam with +z up; right = (-cam) x z
    right = np.cross(-cam, [0, 0, 1.0])
    xy = np.stack([tri @ right, tri[..., 2]], axis=-1)
    depth = -(tri.mean(1) @ cam)                                   # larger = farther
    order = np.flatnonzero(front)[np.argsort(-depth[front])]
    light = cam + np.array([0.0, 0.35, 0.55])
    light /= np.linalg.norm(light)
    shade = 0.5 + 0.5 * np.clip(nrm @ light, 0, 1)
    fs = sulc[f].mean(1)                                           # FreeSurfer sulc: > 0 in sulci
    shade *= 1.0 - 0.28 * np.clip(fs / (np.percentile(np.abs(sulc), 90) + 1e-9), 0, 1)
    _CACHE[key] = (xy[order], shade[order], f[order])
    return _CACHE[key]


def extent():
    """Common square-ish limits for every tile (both views share the y-z extent of the inflated surface)."""
    v, _f = nib.freesurfer.read_geometry(SUBJ / "surf" / "lh.inflated")
    pad = 4.0
    return (v[:, 1].min() - pad, v[:, 1].max() + pad), (v[:, 2].min() - pad, v[:, 2].max() + pad)


def render(ax, vals, norm, view):
    xy, shade, faces = view_geometry(view)
    cortex = cortex_vertices()
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # faces without any finite vertex
        fv = np.nanmean(vals[faces], axis=1)
    has = np.isfinite(vals[faces]).sum(1) >= 2
    ctx = cortex[faces].sum(1) >= 2
    rgb = np.where(ctx[:, None], NODATA_GREY, S.MEDIAL_GREY)
    rgb = np.where((has & ctx)[:, None], S.CORTEX_CMAP(norm(np.nan_to_num(fv, nan=1.0)))[:, :3], rgb)
    fc = np.clip(rgb * shade[:, None], 0, 1)
    ax.add_collection(PolyCollection(xy, facecolors=fc, edgecolors=fc, linewidths=0.15, antialiased=False))
    (y0, y1), (z0, z1) = extent()
    if view == "lateral":
        ax.set_xlim(-y1, -y0)
    else:
        ax.set_xlim(y0, y1)
    ax.set_ylim(z0, z1)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_facecolor("black")


def vertex_values(arm, p, kind):
    """Vertex values of one map; NaN outside cortex or where the sampled voxel is not cortical GM of the
    inclusion mask (ctxkeep)."""
    if kind.startswith("mean2x_fwhm"):                             # surface-smoothed maps (NaN = no data)
        v = np.asarray(nib.load(SMOOTH / f"lh.{arm}_{p}_{kind}.mgz").dataobj, float).ravel()
        return np.where(cortex_vertices(), v, np.nan)
    v = surf_map(f"{arm}_{p}_{kind}")
    ok = cortex_vertices() & (surf_map("mask_ctxkeep") > 0.5)
    if kind in ("width", "mean2x", "relsd2x"):
        ok &= v >= 0                                               # -1 marks voxels without a width
    return np.where(ok, v, np.nan)


# ------------------------------------------------------------------------------------------------------- figures
def surface_figure(rows, kind, name, caption, cohort, colbar, cbfmt="{:g}"):
    """Fig. 3 / Fig. 5 layout: five protocol groups (lateral + medial), rows k_io, rho, V, black background."""
    labels = {"kio": r"$k_{io}$", "rho": r"$\rho$", "V": r"$V$"}
    cap = textwrap.wrap(caption, 185)
    extra = 0.14 * (len(cap) - 1)                                  # inches for additional caption lines
    W_, H_ = 15.0, 1.9 * len(rows) + extra
    f = lambda inch: inch / H_                                     # noqa: E731
    fig = plt.figure(figsize=(W_, H_), facecolor="black")
    left, right, top, bottom = 0.055, 0.915, 1 - f(0.655), f(0.257 + extra)
    gw = (right - left) / len(ARMS)
    rh = (top - bottom) / len(rows)
    for gi, arm in enumerate(ARMS):
        xg = left + gi * gw
        fig.text(xg + gw / 2, top + f(0.257), TICK[arm], ha="center", va="bottom", fontsize=11,
                 color={"A6_D19_all": "#b08ae0", "A8_all": "white"}.get(arm, COLOR[arm]), fontweight="bold")
        fig.text(xg + gw * 0.25, top + f(0.068), "lateral", ha="center", fontsize=7.5, color="#9a9a9a")
        fig.text(xg + gw * 0.75, top + f(0.068), "medial", ha="center", fontsize=7.5, color="#9a9a9a")
        if gi:
            fig.add_artist(Line2D([xg, xg], [bottom + f(0.114), top + f(0.4)], transform=fig.transFigure,
                                  color="#3a3a3a", lw=0.8))
    for ri, (p, norm, ticks, unit, fmt) in enumerate(rows):
        yb = top - (ri + 1) * rh
        fig.text(0.012, yb + rh * 0.55, labels[p], color="white", fontsize=15, va="center")
        for gi, arm in enumerate(ARMS):
            vals = vertex_values(arm, p, kind)
            xg = left + gi * gw
            for k, view in enumerate(("lateral", "medial")):
                ax = fig.add_axes([xg + k * gw / 2 + 0.002, yb + f(0.2), gw / 2 - 0.004, rh - f(0.22)])
                render(ax, vals, norm, view)
            fig.text(xg + gw / 2, yb + f(0.068), cohort(arm, p, fmt), ha="center", va="bottom", fontsize=7.5,
                     color="#bdbdbd")
            print(f"  {name} {p} {arm}: median {np.nanmedian(vals):.3g}, coloured {np.isfinite(vals).sum()} "
                  f"of {cortex_vertices().sum()} cortex vertices", flush=True)
        if colbar == "row":
            dark_colorbar(fig, [right + 0.015, yb + rh * 0.42, 0.06, 0.02], norm, unit, ticks, fmt=cbfmt,
                          color="white")
    if colbar != "row":
        p, norm, ticks, unit, fmt = rows[0]
        dark_colorbar(fig, [right + 0.006, top - 1.5 * rh + 0.02, 0.058, 0.02], norm, unit, ticks, fmt=cbfmt,
                     color="white")
    fig.text(0.5, f(0.034), chr(10).join(cap), ha="center", va="bottom", fontsize=7.8, color="#bdbdbd",
             linespacing=1.3)
    save(fig, name, face="black")


def fig3(log=False):
    cohort = (pd.read_csv(PI / "sd_region_medians_allrois.csv").query("region == 'cortical_GM'")
              .groupby("arm").median(numeric_only=True))
    if log:
        rows = [("kio", LogNorm(10, 130), [10, 30, 100], "s$^{-1}$", "{:.0f}"),
                ("rho", LogNorm(0.3, 6), [0.3, 1, 3], "10$^6$ cells/µL", "{:.2f}"),
                ("V", LogNorm(0.2, 3), [0.2, 0.5, 1, 2], "pL", "{:.2f}")]
    else:
        rows = [("kio", Normalize(0, 100), [0, 50, 100], "s$^{-1}$", "{:.0f}"),
                ("rho", Normalize(0, 3.5), [0, 1, 2, 3], "10$^6$ cells/µL", "{:.2f}"),
                ("V", Normalize(0, 1.6), [0, 0.8, 1.6], "pL", "{:.2f}")]
    surface_figure(
        rows, "mean", "fig3_fs_means_log.png" if log else "fig3_fs_means_zero.png",
        f"Posterior means, {SUB} (representative subject), left hemisphere, FastSurfer inflated surface; mid-thickness "
        f"nearest-voxel samples, no smoothing; {'log' if log else 'linear'} colour scale. Light grey: no cortical-GM "
        "voxel (incl. outside the DWI field of view). Under each protocol: cohort median of the cortical posterior "
        "mean (14 subjects).",
        lambda arm, p, fmt: "cohort cortex " + fmt.format(cohort.loc[arm, f"mean_{p}"]), "row")


def fig3_log():
    fig3(log=True)


def fig5():
    cohort = (pd.read_csv(PI / "posterior_width.csv").query("region == 'cortical_GM'")
              .groupby("arm").median(numeric_only=True))
    norm = Normalize(0.0, 1.0)
    rows = [(p, norm, [0, 0.5, 1.0], "posterior / prior\n90% width", "{:.2f}") for p in PARAMS]
    surface_figure(
        rows, "width", "fig5_fs_width_linear.png",
        f"Posterior-to-prior 90% interval-width ratio (widths of log ρ, log V and k$_{{io}}$; 1 = equal widths; linear "
        f"colour scale), {SUB}, left hemisphere, FastSurfer inflated surface, mid-thickness nearest-voxel samples, no "
        "smoothing. Light grey: no cortical-GM voxel. Under each protocol: cohort median of the cortical width.",
        lambda arm, p, fmt: "cohort cortex " + fmt.format(cohort.loc[arm, f"width_{p}"]), "single")


def figures():
    fig3()
    fig3_log()
    fig5()


# ------------------------------------------------------------------------------------------------ rhoV2x figures
def _fine_cohort(col, fmt):
    """Per-protocol label: cohort median (CSV, once it exists) or sub-002's own cortical median from the npz."""
    if FINE_CSV.exists():
        c = pd.read_csv(FINE_CSV).query("region == 'cortical_GM'").groupby("arm").median(numeric_only=True)
        return (lambda arm, p, fmt_=fmt: "cohort cortex " + fmt_.format(c.loc[arm, f"{col}_{p}"])), True
    cache = {}

    def lab(arm, p, fmt_=fmt):
        if arm not in cache:
            z = _fine(arm)
            cache[arm] = z
        z = cache[arm]
        mean = z[f"mean_{p}"] / (1e6 if p == "rho" else 1.0)
        if col == "mean":
            v = np.median(mean)
        else:
            ok = mean > 0
            v = np.median(z[f"sd_{p}"][ok] / (1e6 if p == "rho" else 1.0) / mean[ok])
        return "sub-002 cortex " + fmt_.format(v)
    return lab, False


def _fine_caption(base, have_cohort):
    tail = ("Under each protocol: cohort median of the cortical value (14 subjects)." if have_cohort else
            "Under each protocol: median over sub-002's cortical voxels; cohort medians pending.")
    return base + " " + tail


def fig3_rhoV2x(log=False):
    lab, have = _fine_cohort("mean", "{:.2f}")
    if log:
        rows = [("kio", LogNorm(10, 130), [10, 30, 100], "s$^{-1}$", "{:.0f}"),
                ("rho", LogNorm(0.3, 6), [0.3, 1, 3], "10$^6$ cells/µL", "{:.2f}"),
                ("V", LogNorm(0.2, 3), [0.2, 0.5, 1, 2], "pL", "{:.2f}")]
    else:
        rows = [("kio", Normalize(0, 100), [0, 50, 100], "s$^{-1}$", "{:.0f}"),
                ("rho", Normalize(0, 3.5), [0, 1, 2, 3], "10$^6$ cells/µL", "{:.2f}"),
                ("V", Normalize(0, 1.6), [0, 0.8, 1.6], "pL", "{:.2f}")]
    surface_figure(
        rows, "mean2x", "fig3_fs_means_log_rhoV2x.png" if log else "fig3_fs_means_zero_rhoV2x.png",
        _fine_caption(f"Posterior means from the refined-grid (rhoV2x) fits, {SUB} (representative subject), left "
                      f"hemisphere, FastSurfer inflated surface; mid-thickness nearest-voxel samples, no smoothing; "
                      f"{'log' if log else 'linear'} colour scale. Light grey: no cortical-GM voxel.", have),
        lambda arm, p, fmt: lab(arm, p, fmt), "row")


def fig3_log_rhoV2x():
    fig3_rhoV2x(log=True)


def fig5_rhoV2x():
    lab, have = _fine_cohort("relsd", "{:.0%}")
    norm = Normalize(0.0, 1.5)
    rows = [(p, norm, [0, 0.75, 1.5], "posterior SD /" + chr(10) + "posterior mean", "{:.0%}") for p in PARAMS]
    surface_figure(
        rows, "relsd2x", "fig5_fs_relsd_rhoV2x.png",
        _fine_caption(f"Relative posterior uncertainty (posterior SD / posterior mean) of the refined-grid (rhoV2x) "
                      f"fits, {SUB}, left hemisphere, FastSurfer inflated surface, mid-thickness nearest-voxel "
                      "samples, no smoothing; linear colour scale. Light grey: no cortical-GM voxel.", have),
        lambda arm, p, fmt: lab(arm, p, fmt), "single", cbfmt="{:.0%}")


def figures_rhoV2x():
    fig3_rhoV2x()
    fig3_log_rhoV2x()
    fig5_rhoV2x()


# ------------------------------------------------------------------------------------------- surface smoothing
FWHMS = (3, 6)


def _write_mgh(path, arr):
    nib.save(nib.MGHImage(np.asarray(arr, np.float32).reshape(-1, 1, 1), np.eye(4)), str(path))


def smooth():
    """Surface-based Gaussian smoothing of the rhoV2x posterior means (normalized convolution on lh.white).

    For every map the mask m = cortex label & ctxkeep & value >= 0 (the rule of vertex_values). num = value*m and
    den = m are smoothed with mri_surf2surf --fwhm-trg F --cortex; smoothed value = num_s / den_s where den_s >= 0.5,
    otherwise NaN (light grey). FWHM 0 is the unsmoothed map (vertex_values)."""
    import hashlib
    SMOOTH.mkdir(parents=True, exist_ok=True)
    cortex = cortex_vertices()
    ctxkeep = surf_map("mask_ctxkeep") > 0.5
    jobs, den_of, masks = [], {}, {}
    for arm in ARMS:
        for p in PARAMS:
            v = surf_map(f"{arm}_{p}_mean2x")
            m = cortex & ctxkeep & (v >= 0)
            masks[(arm, p)] = m
            key = hashlib.md5(np.packbits(m).tobytes()).hexdigest()[:8]
            den_of[(arm, p)] = key
            _write_mgh(SMOOTH / f"lh.{arm}_{p}_mean2x.num.mgz", np.where(m, v, 0.0))
            if not (SMOOTH / f"lh.den_{key}.mgz").exists():
                _write_mgh(SMOOTH / f"lh.den_{key}.mgz", m.astype(float))
                jobs.append(f"den_{key}")
            jobs.append(f"{arm}_{p}_mean2x.num")
    s = wsl_path(SMOOTH)
    lines = []
    for nm in jobs:
        for F in FWHMS:
            lines.append(f"mri_surf2surf --s {SUB} --hemi lh --sval {s}/lh.{nm}.mgz --tval {s}/lh.{nm}.fwhm{F}.mgz "
                         f"--fwhm-trg {F} --cortex > /dev/null")
    print(f"smooth: {len(lines)} mri_surf2surf calls ({len(set(den_of.values()))} distinct masks)", flush=True)
    wsl("\n".join(lines) + "\n")
    frac = {F: [] for F in (0,) + FWHMS}
    for arm in ARMS:
        for p in PARAMS:
            m = masks[(arm, p)]
            v0 = np.where(m, surf_map(f"{arm}_{p}_mean2x"), np.nan)
            _write_mgh(SMOOTH / f"lh.{arm}_{p}_mean2x_fwhm0.mgz", v0)
            frac[0].append(np.mean(np.isnan(v0[cortex])))
            for F in FWHMS:
                num = np.asarray(nib.load(SMOOTH / f"lh.{arm}_{p}_mean2x.num.fwhm{F}.mgz").dataobj, float).ravel()
                den = np.asarray(nib.load(SMOOTH / f"lh.den_{den_of[(arm, p)]}.fwhm{F}.mgz").dataobj,
                                 float).ravel()
                with np.errstate(invalid="ignore", divide="ignore"):
                    out = np.where(den >= 0.5, num / den, np.nan)
                out[~cortex] = np.nan
                _write_mgh(SMOOTH / f"lh.{arm}_{p}_mean2x_fwhm{F}.mgz", out)
                frac[F].append(np.mean(np.isnan(out[cortex])))
                if p == "kio":
                    print(f"  {arm} {p} FWHM {F}: den_s min/median over m {den[m].min():.3f}/{np.median(den[m]):.3f}, "
                          f"value range {np.nanmin(out):.3g}..{np.nanmax(out):.3g}", flush=True)
    for arm_i, arm in enumerate(ARMS):
        print(f"light-grey share of lh cortex vertices, {arm} k_io: " +
              ", ".join(f"FWHM {F}: {100 * frac[F][arm_i * 3]:.1f}%" for F in frac))
    print("light-grey share, all 15 maps (min-max): " +
          ", ".join(f"FWHM {F}: {100 * min(frac[F]):.1f}-{100 * max(frac[F]):.1f}%" for F in frac))


def fig3_kio_smoothing():
    """k_io of the all-9 protocol at FWHM 0, 3 and 6 mm (surface smoothing), one row."""
    levels = (0,) + FWHMS
    norm, ticks = Normalize(30, 100), [30, 65, 100]
    W_, H_ = 15.0, 2.75
    f = lambda inch: inch / H_                                     # noqa: E731
    fig = plt.figure(figsize=(W_, H_), facecolor="black")
    left, right, top, bottom = 0.055, 0.915, 1 - f(0.655), f(0.257 + 0.14)
    gw = (right - left) / len(levels)
    rh = top - bottom
    fig.text(0.012, bottom + rh * 0.55, r"$k_{io}$", color="white", fontsize=15, va="center")
    for gi, F in enumerate(levels):
        xg = left + gi * gw
        fig.text(xg + gw / 2, top + f(0.257), f"FWHM {F} mm", ha="center", va="bottom", fontsize=11, color="white",
                 fontweight="bold")
        fig.text(xg + gw * 0.25, top + f(0.068), "lateral", ha="center", fontsize=7.5, color="#9a9a9a")
        fig.text(xg + gw * 0.75, top + f(0.068), "medial", ha="center", fontsize=7.5, color="#9a9a9a")
        if gi:
            fig.add_artist(Line2D([xg, xg], [bottom + f(0.05), top + f(0.4)], transform=fig.transFigure,
                                  color="#3a3a3a", lw=0.8))
        vals = np.asarray(nib.load(SMOOTH / f"lh.A8_all_kio_mean2x_fwhm{F}.mgz").dataobj, float).ravel()
        vals = np.where(cortex_vertices(), vals, np.nan)
        for k, view in enumerate(("lateral", "medial")):
            ax = fig.add_axes([xg + k * gw / 2 + 0.002, bottom, gw / 2 - 0.004, rh - f(0.02)])
            render(ax, vals, norm, view)
    dark_colorbar(fig, [right + 0.015, bottom + rh * 0.42, 0.06, 0.02 * 5.7 / H_ * 1.0], norm, "s$^{-1}$", ticks,
                  fmt="{:.0f}", color="white")
    cap = textwrap.wrap("Surface-based Gaussian smoothing of the posterior mean k_io (all 9 protocols), FWHM on the "
                        f"white surface, normalized convolution within cortical-GM vertices; rhoV2x fits, {SUB}, left "
                        "hemisphere, FastSurfer inflated surface. Light grey: no cortical-GM voxel within reach.", 185)
    fig.text(0.5, f(0.034), chr(10).join(cap), ha="center", va="bottom", fontsize=7.8, color="#bdbdbd",
             linespacing=1.3)
    save(fig, "fig3_fs_kio_all9_smoothing_rhoV2x.png", face="black")


def fig3_smoothed_rhoV2x():
    """Replica of Fig. 3 (default scales) with the FWHM 6 mm surface-smoothed rhoV2x means."""
    lab, have = _fine_cohort("mean", "{:.2f}")
    rows = [("kio", Normalize(30, 100), [30, 65, 100], "s$^{-1}$", "{:.0f}"),
            ("rho", Normalize(0.5, 3.5), [0.5, 2, 3.5], "10$^6$ cells/µL", "{:.2f}"),
            ("V", Normalize(0.4, 1.6), [0.4, 1.0, 1.6], "pL", "{:.2f}")]
    tail = ("Under each protocol: cohort median of the cortical posterior mean (14 subjects)." if have else
            "Under each protocol: median over sub-002's cortical voxels (unsmoothed rhoV2x means); cohort medians "
            "pending.")
    surface_figure(
        rows, "mean2x_fwhm6", "fig3_fs_means_smoothed_rhoV2x.png",
        f"Posterior means, refined-grid (rhoV2x) fits, {SUB} (representative subject), left hemisphere, FastSurfer "
        "inflated surface; surface-based Gaussian smoothing, 6 mm FWHM (normalized convolution within cortical-GM "
        "vertices). Light grey: no cortical-GM voxel within reach. " + tail,
        lambda arm, p, fmt: lab(arm, p, fmt), "row")


def figures_smoothed():
    fig3_kio_smoothing()
    fig3_smoothed_rhoV2x()


if __name__ == "__main__":
    for stage in sys.argv[1:] or ["prep", "project", "check", "figures"]:
        globals()[stage]()
