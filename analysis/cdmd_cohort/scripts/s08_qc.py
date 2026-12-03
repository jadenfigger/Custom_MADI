"""Step 8: QC of the DWI field of view and of the lateral-edge patch seen in sub-001.

(a) FOV clipping, per session x part: fraction of brain-mask voxels within the outermost 2 voxels of each of the six FOV
    faces (RAS axes: x = left-right slice axis, 2 mm, 66-70 slices; y, z = 108 voxels) and whether the mask touches the
    lateral (x) faces.
(b) Lateral-edge description, per session x part with an A8 fit (Bayes preferred, MAP only as a labelled fallback): median A8
    v_i, rho and k_io of cortical GM within 10 mm of the left / right lateral FOV face versus the interior cortical GM
    (>= 10 mm from both faces).  The k_io columns also keep the earlier descriptive fraction above the cohort P99 of cortical
    GM k_io.  NO automatic flag is set; the montage is judged visually.
(c) Montage: for each session (main data type: part-real for sub-001..014, magnitude for sub-015..026) the axial slice with
    most thalamus voxels; row 1 = A8 v_i, row 2 = A8 rho, fixed limits from fig_maps_bayes_grid_sigopt_limits.json.  Two PNGs:
    qc_edge_artifact_montage.png (part-real sessions) and qc_edge_artifact_montage_mag.png (magnitude-only sessions).
Outputs: outputs/qc_fov.csv, figures/qc_edge_artifact_montage[_mag].png
"""
from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

EDGE_VOX = 2
EDGE_MM = 10.0
AXES = ["x", "y", "z"]
STEMS = {"bayes": {"kio": "kio_mean", "rho": "rho_mean", "vi": "vi_map"},
         "map": {"kio": "kio_map", "rho": "rho_map", "vi": "vi_map"}}


def fov_row(sub, ses, part):
    mf, _ = C.seg_files(sub, ses, part)
    m, aff, zooms = C.load_ras(mf)
    m = m > 0
    n = int(m.sum())
    row = dict(sub=sub, ses=ses, part=part, shape="x".join(map(str, m.shape)),
               fov_mm="x".join(f"{s * z:.0f}" for s, z in zip(m.shape, zooms)), n_mask_vox=n)
    for ax, name in enumerate(AXES):
        mv = np.moveaxis(m, ax, 0)
        row[f"frac_{name}_lo"] = float(mv[:EDGE_VOX].sum()) / n     # RAS: x_lo = left, y_lo = posterior, z_lo = inferior
        row[f"frac_{name}_hi"] = float(mv[-EDGE_VOX:].sum()) / n
        row[f"touch_{name}_lo"] = bool(mv[0].any())
        row[f"touch_{name}_hi"] = bool(mv[-1].any())
    row["lateral_clip_frac"] = row["frac_x_lo"] + row["frac_x_hi"]
    row["touches_lateral"] = bool(row["touch_x_lo"] or row["touch_x_hi"])
    return row


def a8_maps(sub, ses, part):
    """A8 maps (kio, rho [1e6 cells/uL], vi) from the Bayes fit, else MAP fallback; None if neither is finished."""
    for method in ("bayes", "map"):
        f = C.fit_folder(sub, ses, part, "A8_all", method)
        if C.fit_ok(f):
            d = {p: C.load_ras(f / f"{s}.nii.gz")[0] for p, s in STEMS[method].items()}
            d["rho"] = d["rho"] / C.RHO_SCALE
            d["method"] = method
            return d
    return None


def _med(a, m):
    return float(np.median(a[m])) if m.any() else np.nan


def run(montage=True):
    t0 = time.time()
    C.OUTPUTS.mkdir(parents=True, exist_ok=True)
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fov = []
    for sub, ses in C.all_sessions():
        for part in C.parts_for(sub):
            mf, sf = C.seg_files(sub, ses, part)
            if mf.is_file() and sf.is_file():
                fov.append(fov_row(sub, ses, part))
    if not fov:
        C.note("step 8: no masks found")
        return None
    fov = pd.DataFrame(fov)
    maps = {}
    for sub, ses, part in zip(fov["sub"], fov.ses, fov.part):
        if C.geom_available(sub, ses, part):
            d = a8_maps(sub, ses, part)
            if d is not None:
                maps[(sub, ses, part)] = d
    pool = {}
    for key, d in maps.items():
        pool.setdefault((key[2], d["method"]), []).append(d["kio"][C.get_geom(*key).regid == 1])
    thr = {k: float(np.percentile(np.concatenate(v), 99)) for k, v in pool.items()}
    new_cols = ["a8_method", "n_gm_vox", "n_gm_edge_left", "n_gm_edge_right", "n_gm_interior", "kio_p99_cohort",
                "frac_kio_gt_p99_left10mm", "frac_kio_gt_p99_right10mm", "frac_kio_gt_p99_interior"]
    for p in ("kio", "vi", "rho"):
        new_cols += [f"med_{p}_gm_left10mm", f"med_{p}_gm_right10mm", f"med_{p}_gm_interior"]
    for c in new_cols:
        fov[c] = np.nan
    fov["a8_method"] = ""
    for i, r in fov.iterrows():
        key = (r["sub"], r.ses, r.part)
        if key not in maps:
            continue
        d = maps[key]
        g = C.get_geom(*key)
        gm = g.regid == 1
        nx = g.shape[0]
        xi = np.arange(nx)[:, None, None] * np.ones(g.shape, int)
        d_lo, d_hi = (xi + 0.5) * g.zooms[0], (nx - xi - 0.5) * g.zooms[0]
        left, right = gm & (d_lo <= EDGE_MM), gm & (d_hi <= EDGE_MM)
        inter = gm & (d_lo > EDGE_MM) & (d_hi > EDGE_MM)
        vals = dict(a8_method=d["method"], n_gm_vox=int(gm.sum()), n_gm_edge_left=int(left.sum()),
                    n_gm_edge_right=int(right.sum()), n_gm_interior=int(inter.sum()),
                    kio_p99_cohort=thr[(r.part, d["method"])])
        hi = d["kio"] > vals["kio_p99_cohort"]
        for nm, m in (("left10mm", left), ("right10mm", right), ("interior", inter)):
            vals[f"frac_kio_gt_p99_{nm}"] = float((hi & m).sum() / m.sum()) if m.any() else np.nan
        for p in ("kio", "vi", "rho"):
            for nm, m in (("left10mm", left), ("right10mm", right), ("interior", inter)):
                vals[f"med_{p}_gm_{nm}"] = _med(d[p], m)
        for c, v in vals.items():
            fov.loc[i, c] = v
    fov.to_csv(C.OUTPUTS / "qc_fov.csv", index=False, float_format="%.5g")
    n_b = sum(1 for v in maps.values() if v["method"] == "bayes")
    print(f"step 8: FOV QC for {len(fov)} session-parts; lateral-edge medians for {len(maps)} "
          f"({n_b} Bayes, {len(maps) - n_b} MAP-fallback); {time.time() - t0:.0f}s")
    if montage:
        make_montages(maps)
    return fov


def _thal_slice(g):
    thal = np.isin(g.seg, [10, 49])
    return int(np.argmax(thal.sum(axis=(0, 1))))


def make_montages(maps):
    lim = json.loads(C.LIMITS_JSON.read_text())["limits"]
    sets = [("qc_edge_artifact_montage.png", "part-real sessions (sub-001..014)", "real"),
            ("qc_edge_artifact_montage_mag.png", "magnitude-only sessions (sub-015..026)", "mag")]
    for fname, label, which in sets:
        panels = [(s, e, C.main_part(s)) for s, e in C.all_sessions() if C.main_part(s) == which
                  and (s, e, C.main_part(s)) in maps]
        if not panels:
            C.note(f"montage {fname}: no session with an A8 fit, skipped")
            continue
        _montage(panels, maps, lim, fname, label)


def _montage(panels, maps, lim, fname, label):
    sl, boxes = {}, []
    for key in panels:
        g = C.get_geom(*key)
        sl[key] = _thal_slice(g)
        ys = np.where(g.mask[:, :, sl[key]].any(axis=0))[0]
        boxes.append((ys.min(), ys.max()))
    g0 = C.get_geom(*panels[0])
    y0 = max(min(b[0] for b in boxes) - 3, 0)
    y1 = min(max(b[1] for b in boxes) + 4, g0.shape[1])
    zooms = g0.zooms
    nx = max(C.get_geom(*k).shape[0] for k in panels)
    ncol = min(7, len(panels))
    nblk = int(np.ceil(len(panels) / ncol))
    pw = 1.55
    ph = pw * (y1 - y0) * zooms[1] / (nx * zooms[0])
    rows = (("vi", r"A8 $v_i$ (unitless)"), ("rho", r"A8 $\rho$ ($10^{6}$ cells/µL)"))
    LM, TM, BM, CB = 0.18, 0.25, 0.45, 1.05
    GX, GY, GB = 0.05, 0.03, 0.30
    blk_h = TM + 2 * ph + GY
    FW = LM + ncol * (pw + GX) + CB
    FH = nblk * (blk_h + GB) + BM
    fig = plt.figure(figsize=(FW, FH))
    for n, key in enumerate(panels):
        b, c = divmod(n, ncol)
        g, d, z = C.get_geom(*key), maps[key], sl[key]
        nxi = g.shape[0]
        pad = (nx - nxi) // 2
        top = FH - b * (blk_h + GB)
        for rr, (p, _) in enumerate(rows):
            y = top - TM - (rr + 1) * ph - rr * GY
            ax = fig.add_axes([(LM + c * (pw + GX)) / FW, y / FH, pw / FW, ph / FH])
            vmin, vmax = lim[p]
            im = np.where(g.tissue_show[:, :, z] & np.isfinite(d[p][:, :, z]), d[p][:, :, z], vmin)
            im = np.pad(im, ((pad, nx - nxi - pad), (0, 0)), constant_values=vmin)
            ax.imshow(im[:, y0:y1].T, cmap="gray", vmin=vmin, vmax=vmax, origin="lower", aspect=zooms[1] / zooms[0],
                      interpolation="nearest")
            for xe in (pad + EDGE_MM / zooms[0] - 0.5, pad + nxi - 0.5 - EDGE_MM / zooms[0]):
                ax.axvline(xe, color="#00BFFF", lw=0.4, ls=":")
            ax.add_patch(plt.Rectangle((pad - 0.5, -0.5), nxi, y1 - y0, fill=False, ec="#777777", lw=0.5))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if rr == 0:
                ax.set_title(f"{key[0][4:]}-{key[1][-2:]} z={z}{'*' if d['method'] == 'map' else ''}", fontsize=6.5, pad=2)
    # colour bars, one pair per block
    for b in range(nblk):
        top = FH - b * (blk_h + GB)
        for rr, (p, lab) in enumerate(rows):
            vmin, vmax = lim[p]
            y = top - TM - (rr + 1) * ph - rr * GY
            cax = fig.add_axes([(LM + ncol * (pw + GX) + 0.12) / FW, y / FH, 0.11 / FW, ph / FH])
            cax.imshow(np.linspace(1, 0, 256)[:, None], cmap="gray", aspect="auto", extent=[0, 1, vmin, vmax])
            cax.set_xticks([]); cax.yaxis.tick_right(); cax.yaxis.set_label_position("right")
            cax.tick_params(labelsize=6)
            cax.set_ylabel(lab, fontsize=6.5)
    import textwrap
    cap = (f"CDMD {label}. Per session: A8 Bayes posterior mean (top row v_i, bottom row rho) in the axial slice with most thalamus voxels; "
             "subject left on image left; image width = left-right DWI field of view (132-140 mm; grey frame = actual FOV); dotted cyan = 10 mm "
             "from the lateral FOV faces. Identical limits for all sessions (fig_maps_bayes_grid_sigopt_limits.json); tissue mask excludes CSF. "
             "Titles: sub-ses, slice index; * = MAP (Bayes not yet available). Quantitative edge-vs-interior medians: outputs/qc_fov.csv.")
    fig.text(LM / FW, 0.08 / FH, "\n".join(textwrap.wrap(cap, 190)), fontsize=5.3, color="#444444", va="bottom", ha="left")
    fig.savefig(C.FIGURES / fname, dpi=220)
    plt.close(fig)
    print(f"  figure {fname} ({len(panels)} sessions)")


if __name__ == "__main__":
    run()
