"""Replication of Mezzano et al. (MRM 2026) Fig. 6: cohort-averaged NEXI and SMEX maps on the left cortical surface.

Fits: fit_allb.py (all 16 shells; magnitude with a Rician-mean model, part-real without).
Group average: Mezzano moved each subject to fsaverage and averaged vertex-wise (25 of 26 magnitude subjects). We have
no FreeSurfer surfaces, so every subject is mapped onto sub-002's surface (pi_update/cortex_surface.py) instead:
  - a 12-parameter affine from sub-002 to the subject, least squares on the centroids of the aparc+aseg labels present
    in both (>= 30 voxels each);
  - each sub-002 vertex inherits the Desikan-Killiany label of its nearest cortical voxel, is mapped through the affine,
    and takes the Gaussian-weighted mean (sigma 3 mm, radius 7 mm) of the subject's fitted voxels WITH THE SAME LABEL;
  - group map = mean over subjects, then 3 neighbour-averaging passes on the mesh.
For the magnitude cohort the subject with the poorest surface coverage is left out (Mezzano: 25 of 26, one dropped for
incomplete cortical coverage in the field of view).
Colour ranges: magnitude figure uses Mezzano's printed ranges; part-real figure uses the 5th-95th percentiles of our maps.

Writes analysis/cdmd_cohort/nexi_mezzano/fig6_replication_{mag,real}.png and group_vertex_values_{part}.npz.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/nexi_mezzano/make_fig6_replication.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE.parent / "pi_update"))
import common as C  # noqa: E402
import cortex_surface as S  # noqa: E402

REF, HEMI = "sub-002", "lh"
FITS = HERE / "fits"
PARAMS = [("tex", r"$t_{ex}$", "ms"), ("f", r"$f$", ""), ("Di", r"$D_i$", "µm²/ms"), ("De", r"$D_e$", "µm²/ms")]
# Mezzano et al. Fig. 6 colour ranges (magnitude data, 25 subjects)
MEZZANO = {"nexi": {"tex": (31, 86), "f": (0.29, 0.52), "Di": (1.43, 2.86), "De": (1.00, 1.77)},
           "smex": {"tex": (25, 69), "f": (0.28, 0.47), "Di": (1.61, 2.56), "De": (0.97, 1.62)}}


def centroids(g):
    labs, inv = np.unique(g.seg.ravel(), return_inverse=True)
    ii, jj, kk = np.indices(g.seg.shape)
    xyz = np.c_[ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size)] @ g.affine.T
    out = {}
    for n, lab in enumerate(labs):
        if lab == 0:
            continue
        sel = inv == n
        if sel.sum() >= 30:
            out[int(lab)] = xyz[sel, :3].mean(0)
    return out, xyz[:, :3]


def affine_to(ref_c, sub_c):
    common = sorted(set(ref_c) & set(sub_c))
    X = np.array([np.r_[ref_c[k], 1.0] for k in common])
    Y = np.array([sub_c[k] for k in common])
    A, *_ = np.linalg.lstsq(X, Y, rcond=None)      # (4, 3): [x 1] @ A = y
    resid = np.sqrt(((X @ A - Y) ** 2).sum(1))
    return A, len(common), float(np.median(resid))


def ref_vertices():
    g = C.get_geom(REF, "ses-01", "real")
    _v, faces, gm_xyz, gm_flat, raw, _s = S.hemi_mesh(REF, HEMI)
    lab = g.seg.ravel()[gm_flat]
    d, i = cKDTree(gm_xyz).query(raw)
    vlab = lab[i].astype(int)
    vlab[d > 6.0] = -1
    return raw, faces, vlab


def map_subject(sub, part, model, raw, vlab, ref_c):
    g = C.get_geom(sub, "ses-01", part)
    z = np.load(FITS / f"{sub}_{part}_{model}.npz")
    sub_c, xyz = centroids(g)
    A, n_lab, res = affine_to(ref_c, sub_c)
    vx = np.c_[raw, np.ones(len(raw))] @ A
    vox_xyz = xyz[z["idx"]]
    vox_lab = g.seg.ravel()[z["idx"]]
    out = {k: np.full(len(raw), np.nan) for k, *_ in PARAMS}
    for lab in np.unique(vlab[vlab > 0]):
        vsel = np.flatnonzero(vlab == lab)
        msk = vox_lab == lab
        if msk.sum() < 3:
            continue
        tree = cKDTree(vox_xyz[msk])
        vals = {k: z[k][msk] for k, *_ in PARAMS}
        for vi, nb in zip(vsel, tree.query_ball_point(vx[vsel], 7.0)):
            if not nb:
                continue
            d2 = ((vox_xyz[msk][nb] - vx[vi]) ** 2).sum(1)
            w = np.exp(-0.5 * d2 / 9.0)
            for k in vals:
                out[k][vi] = (w * vals[k][nb]).sum() / w.sum()
    return out, n_lab, res


def group(part, model, subs):
    cache = HERE / f"group_vertex_values_{part}_{model}.npz"
    raw, faces, vlab = ref_vertices()
    if cache.is_file():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k, *_ in PARAMS}, z["subs"].tolist(), faces
    ref_c, _ = centroids(C.get_geom(REF, "ses-01", "real"))
    per = {}
    for sub in subs:
        if not (FITS / f"{sub}_{part}_{model}.npz").exists():
            print("  missing", sub, part, model)
            continue
        per[sub], n_lab, res = map_subject(sub, part, model, raw, vlab, ref_c)
        cov = np.isfinite(per[sub]["tex"]).mean()
        print(f"  {part} {model} {sub}: {n_lab} labels, centroid residual {res:.1f} mm, coverage {cov:.3f}",
              flush=True)
    if part == "mag" and len(per) == 26:   # drop the subject with the poorest coverage (Mezzano: 25 of 26)
        worst = min(per, key=lambda s: np.isfinite(per[s]["tex"]).mean())
        print("  dropping", worst, "(poorest coverage)")
        per.pop(worst)
    A, deg = S.neighbours(faces, len(raw))
    out = {}
    for k, *_ in PARAMS:
        stack = np.stack([per[s][k] for s in per])
        with np.errstate(invalid="ignore"):
            v = np.nanmean(stack, 0)
        for _ in range(3):
            fin = np.isfinite(v)
            sm = A @ np.where(fin, v, 0.0)
            c = A @ fin.astype(float)
            v = np.where(fin, (v + sm) / (1 + c), np.nan)
        out[k] = v
    np.savez_compressed(cache, subs=np.array(list(per)), **out)
    return out, list(per), faces


def figure(part, maps, nsub):
    fig = plt.figure(figsize=(14.0, 7.2), facecolor="black")
    rows = len(PARAMS)
    h = 0.84 / rows
    for col, model in enumerate(("nexi", "smex")):
        x0 = 0.125 + col * 0.395
        fig.text(x0 + 0.175, 0.955, model.upper(), color="white", fontsize=20, fontweight="bold", ha="center")
        for r, (k, lab, unit) in enumerate(PARAMS):
            vals = maps[model][k]
            lo, hi = MEZZANO[model][k] if part == "mag" else tuple(np.nanpercentile(vals, [5, 95]))
            norm = Normalize(lo, hi)
            y0 = 0.9 - (r + 1) * h
            for c_, view in enumerate(("lateral", "medial")):
                ax = fig.add_axes([x0 + c_ * 0.175, y0, 0.175, h], projection="3d")
                S.render(ax, REF, HEMI, vals, S.CORTEX_CMAP, norm, view)
            # labels + colour bar on the outer side, as in the original figure
            xl = 0.012 if col == 0 else 0.888
            fig.text(xl + 0.045, y0 + h * 0.72, lab + (f" ({unit})" if unit else ""), color="white", fontsize=12,
                     ha="center", va="center")
            cax = fig.add_axes([xl + 0.005, y0 + h * 0.38, 0.08, 0.03])
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=S.CORTEX_CMAP), cax=cax, orientation="horizontal")
            cb.outline.set_visible(False)
            fmt = "{:.0f}" if hi > 10 else "{:.2f}"
            cb.set_ticks([lo, hi])
            cb.ax.set_xticklabels([fmt.format(lo), fmt.format(hi)], color="white", fontsize=9)
            cb.ax.tick_params(length=0)
    fig.add_artist(plt.Line2D([0.5, 0.5], [0.06, 0.93], transform=fig.transFigure, color="white", lw=1.0))
    what = ("magnitude data, Rician-mean model; colour ranges = Mezzano et al. Fig. 6" if part == "mag"
            else "part-real data, no Rician correction; colour ranges = 5th-95th percentile")
    fig.text(0.5, 0.012, f"Our NEXI / SMEX fits, all 16 shells, mean over {nsub} subjects on sub-002's left hemisphere "
             f"({what}).", color="#bdbdbd", fontsize=8.5, ha="center")
    out = HERE / f"fig6_replication_{part}.png"
    fig.savefig(out, dpi=200, facecolor="black")
    plt.close(fig)
    print("wrote", out)


def main():
    parts = sys.argv[1:] or ["mag", "real"]
    for part in parts:
        subs = [f"sub-{i:03d}" for i in range(1, 27 if part == "mag" else 15)]
        maps, used = {}, None
        for model in ("nexi", "smex"):
            maps[model], used, _f = group(part, model, subs)
            print(f"{part} {model}: cortex-wide vertex means",
                  {k: round(float(np.nanmean(maps[model][k])), 3) for k, *_ in PARAMS})
        figure(part, maps, len(used))


if __name__ == "__main__":
    main()
