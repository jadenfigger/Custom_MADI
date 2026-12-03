"""Step 7: voxelwise test-retest (ses-02 -> ses-01 rigid registration, part-real data).

Registration : dipy.align.imaffine, centre-of-mass -> translation -> rigid (6 DOF), mutual information (32 bins) on the
               mean-b0 shell-average volumes (part-real, Delta = 19 ms), restricted to dilated brain masks.
Resampling   : ses-02 parameter maps are linearly interpolated into ses-01 space with *normalised* interpolation
               (map x inclusion-mask and the mask are interpolated and divided, so excluded/CSF voxels do not dilute the
               edge); the ses-02 inclusion mask is resampled with nearest neighbour.
Voxel set    : ses-01 inclusion mask & resampled ses-02 inclusion mask (& interpolated mask weight >= 0.5),
               labelled with the ses-01 region (aparc+aseg).
Metrics      : per pair x fit x region x parameter: Pearson r, voxelwise wCV (pooled over voxels, same formula as the
               regional wCV, voxels with pair mean <= 0 dropped), ICC(3,1) with voxels as targets. Sensitivity: the same
               metrics with ses-01 smoothed by the Gaussian that has the same variance as linear interpolation with a
               random sub-voxel shift (sigma = 0.41 voxel), because interpolation smooths ses-02 only.
Outputs      : outputs/test_retest_voxelwise.csv (one row per pair, plus sub='MEAN' rows = mean over pairs),
               outputs/registration_qc.csv, outputs/registration/<sub>_ses02_to_ses01.txt,
               figures/qc_registration_<sub>.png
"""
from __future__ import annotations

import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

import common as C

SIGMA_VOX = float(np.sqrt(1 / 6))   # variance of linear interpolation kernel averaged over uniform sub-voxel shifts


def ncc(a, b, m):
    a, b = a[m], b[m]
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def register(sub, part="real"):
    from dipy.align.imaffine import (AffineMap, AffineRegistration, MutualInformationMetric,
                                     transform_centers_of_mass)
    from dipy.align.transforms import RigidTransform3D, TranslationTransform3D
    g1, g2 = C.get_geom(sub, "ses-01", part), C.get_geom(sub, "ses-02", part)
    dil = lambda m: ndi.binary_dilation(m, iterations=3)
    s, sa = g1.b0.astype(np.float64), g1.affine
    m, ma = g2.b0.astype(np.float64), g2.affine
    sm, mm = dil(g1.mask), dil(g2.mask)
    t0 = time.time()
    com = transform_centers_of_mass(s, sa, m, ma)
    metric = MutualInformationMetric(32, None)
    reg = AffineRegistration(metric=metric, level_iters=[10000, 1000, 100], sigmas=[3.0, 1.0, 0.0], factors=[4, 2, 1],
                             verbosity=0)
    tr = reg.optimize(s, m, TranslationTransform3D(), None, sa, ma, starting_affine=com.affine,
                      static_mask=sm.astype(np.float64), moving_mask=mm.astype(np.float64))
    rg = reg.optimize(s, m, RigidTransform3D(), None, sa, ma, starting_affine=tr.affine,
                      static_mask=sm.astype(np.float64), moving_mask=mm.astype(np.float64))
    amap = AffineMap(rg.affine, s.shape, sa, m.shape, ma)
    ident = AffineMap(np.eye(4), s.shape, sa, m.shape, ma)
    # QC: NCC before/after on b0 and on a high-b shell (b = 2400 ms, vol 2 of Delta-19 shell average)
    hb1 = C.load_ras(C.prep_file(sub, "ses-01", part, 19), 2, np.float64)[0]
    hb2 = C.load_ras(C.prep_file(sub, "ses-02", part, 19), 2, np.float64)[0]
    qm = g1.mask
    info = dict(sub=sub, part=part,
                ncc_b0_before=ncc(s, ident.transform(m), qm), ncc_b0_after=ncc(s, amap.transform(m), qm),
                ncc_highb_before=ncc(hb1, ident.transform(hb2), qm), ncc_highb_after=ncc(hb1, amap.transform(hb2), qm),
                reg_seconds=time.time() - t0)
    A = rg.affine
    rot = Rotation.from_matrix(A[:3, :3])
    info.update(tx_mm=A[0, 3], ty_mm=A[1, 3], tz_mm=A[2, 3], trans_norm_mm=float(np.linalg.norm(A[:3, 3])),
                rot_x_deg=rot.as_euler("xyz", degrees=True)[0], rot_y_deg=rot.as_euler("xyz", degrees=True)[1],
                rot_z_deg=rot.as_euler("xyz", degrees=True)[2], rot_angle_deg=float(np.degrees(np.linalg.norm(rot.as_rotvec()))))
    # COM-only reference for the translation actually found by the optimiser
    info["com_trans_norm_mm"] = float(np.linalg.norm(com.affine[:3, 3]))
    return amap, ident, info, g1, g2


def overlay_png(sub, amap, ident, g1, g2, info):
    s = g1.b0
    m_before, m_after = ident.transform(g2.b0), amap.transform(g2.b0)
    lo, hi = np.percentile(s[g1.mask & (s > 0)], [1, 99.5])
    nrm = lambda a: np.clip((a - lo) / (hi - lo), 0, 1)
    c = [int(round(v)) for v in ndi.center_of_mass(g1.mask)]
    zoom = g1.zooms
    fig, axs = plt.subplots(2, 3, figsize=(9, 6.2))
    for r, (mv, lab) in enumerate(((m_before, "before (world-coordinate identity)"), (m_after, "after rigid registration"))):
        for k, (plane, sl) in enumerate((("axial", lambda a: a[:, :, c[2]].T), ("coronal", lambda a: a[:, c[1], :].T),
                                         ("sagittal", lambda a: a[c[0], :, :].T))):
            ax = axs[r, k]
            a, b = sl(nrm(s)), sl(nrm(mv))
            rgb = np.stack([a, b, a], -1)          # magenta = ses-01, green = ses-02; white = agreement
            asp = {"axial": zoom[1] / zoom[0], "coronal": zoom[2] / zoom[0], "sagittal": zoom[2] / zoom[1]}[plane]
            ax.imshow(rgb, origin="lower", aspect=asp, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{plane}", fontsize=8)
            if k == 0:
                ax.set_ylabel(lab, fontsize=7)
    fig.suptitle(f"{sub}: ses-02 (green) vs ses-01 (magenta), mean-b0 part-real. NCC b0 {info['ncc_b0_before']:.3f} -> "
                 f"{info['ncc_b0_after']:.3f}; high-b {info['ncc_highb_before']:.3f} -> {info['ncc_highb_after']:.3f}; "
                 f"|t| = {info['trans_norm_mm']:.1f} mm, rot = {info['rot_angle_deg']:.1f} deg", fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / f"qc_registration_{sub}.png", dpi=200)
    plt.close(fig)


def norm_smooth(a, k, sigma):
    """Masked (normalised) Gaussian smoothing."""
    num = ndi.gaussian_filter(np.where(k, a, 0.0), sigma, mode="constant")
    den = ndi.gaussian_filter(k.astype(float), sigma, mode="constant")
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0)


def vox_metrics(a, b):
    n = a.size
    if n < 10:
        return dict(n_vox=n, r=np.nan, wcv=np.nan, icc=np.nan)
    r = float(np.corrcoef(a, b)[0, 1])
    return dict(n_vox=n, r=r, wcv=float(C.wcv_pairs(a, b)), icc=float(C.icc31(a, b)))


MAPFILES = {"bayes": {"kio": "kio_mean", "rho": "rho_mean", "V": "V_mean", "vi": "vi_map"},
            "map": {"kio": "kio_map", "rho": "rho_map", "V": "V_map", "vi": "vi_map"}}


def run(sub_list=None, make_png=True):
    t0 = time.time()
    subs = sub_list or [f"sub-{i:03d}" for i in range(1, C.N_RESCAN + 1)]
    fitlist = [("A8_all", "map")] + [(a, "bayes") for a in C.BAYES_ARMS]
    rows, qc = [], []
    (C.OUTPUTS / "registration").mkdir(parents=True, exist_ok=True)
    for sub in subs:
        if not (C.geom_available(sub, "ses-01", "real") and C.geom_available(sub, "ses-02", "real")):
            C.note(f"voxelwise {sub}: part-real inputs for both sessions not available, skipped")
            continue
        avail = [(a, m) for a, m in fitlist
                 if C.fit_ok(C.fit_folder(sub, "ses-01", "real", a, m)) and C.fit_ok(C.fit_folder(sub, "ses-02", "real", a, m))]
        if not avail:
            C.note(f"voxelwise {sub}: no fit finished in both sessions (part-real), skipped")
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            amap, ident, info, g1, g2 = register(sub)
        qc.append(info)
        np.savetxt(C.OUTPUTS / "registration" / f"{sub}_ses02_to_ses01.txt", amap.affine,
                   header="4x4 affine: ses-01 (static) world RAS mm -> ses-02 (moving) world RAS mm; dipy AffineMap convention",
                   fmt="%.8f")
        if make_png:
            overlay_png(sub, amap, ident, g1, g2, info)
        k1, k2 = g1.keep, g2.keep
        w = amap.transform(k2.astype(np.float64), interpolation="linear")
        k2n = amap.transform(k2.astype(np.float64), interpolation="nearest") > 0.5
        common = k1 & k2n & (w >= 0.5)
        idx_reg = {r: np.flatnonzero((g1.regid.ravel() == k) & common.ravel()) for k, r in enumerate(C.REGION_NAMES, start=1)}
        for arm, method in avail:
            f1 = C.fit_folder(sub, "ses-01", "real", arm, method)
            f2 = C.fit_folder(sub, "ses-02", "real", arm, method)
            for p in C.PARAM_KEYS:
                stem = MAPFILES[method][p]
                a1 = C.load_ras(f1 / f"{stem}.nii.gz", dtype=np.float64)[0]
                a2 = C.load_ras(f2 / f"{stem}.nii.gz", dtype=np.float64)[0]
                if p == "rho":
                    a1, a2 = a1 / C.RHO_SCALE, a2 / C.RHO_SCALE
                a2 = np.where(k2, a2, 0.0)
                a2 = np.where(np.isfinite(a2), a2, 0.0)
                num = amap.transform(a2, interpolation="linear")
                b = np.where(w > 1e-3, num / np.maximum(w, 1e-3), np.nan)
                a1s = norm_smooth(np.where(np.isfinite(a1), a1, 0.0), k1, SIGMA_VOX)
                for r in C.REGION_NAMES:
                    ii = idx_reg[r]
                    x, y = a1.ravel()[ii].astype(float), b.ravel()[ii]
                    ok = np.isfinite(x) & np.isfinite(y)
                    mt = vox_metrics(x[ok], y[ok])
                    ms = vox_metrics(a1s.ravel()[ii][ok], y[ok])
                    rows.append(dict(sub=sub, method=method, arm=arm, region=r, param=p, n_vox=mt["n_vox"],
                                     r=mt["r"], wcv=mt["wcv"], icc=mt["icc"],
                                     r_ses01_smoothed=ms["r"], wcv_ses01_smoothed=ms["wcv"], icc_ses01_smoothed=ms["icc"]))
        print(f"  voxelwise {sub}: {len(avail)} fits, reg {info['reg_seconds']:.0f}s, NCC b0 "
              f"{info['ncc_b0_before']:.3f}->{info['ncc_b0_after']:.3f}, |t|={info['trans_norm_mm']:.1f}mm "
              f"rot={info['rot_angle_deg']:.1f}deg", flush=True)
    if not rows:
        C.note("step 7 voxelwise test-retest: no pair with fits in both sessions, nothing written")
        return None
    df = pd.DataFrame(rows)
    mean = (df.groupby(["method", "arm", "region", "param"])
              [["n_vox", "r", "wcv", "icc", "r_ses01_smoothed", "wcv_ses01_smoothed", "icc_ses01_smoothed"]]
              .mean().reset_index())
    mean["n_pairs"] = df.groupby(["method", "arm", "region", "param"])["sub"].nunique().values
    mean.insert(0, "sub", "MEAN")
    out = pd.concat([df, mean], ignore_index=True)
    out.to_csv(C.OUTPUTS / "test_retest_voxelwise.csv", index=False, float_format="%.6g")
    pd.DataFrame(qc).to_csv(C.OUTPUTS / "registration_qc.csv", index=False, float_format="%.6g")
    print(f"step 7: {len(qc)} pairs, {len(df)} metric rows, {time.time() - t0:.0f}s")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--subs", nargs="*", default=None)
    a = ap.parse_args()
    run(a.subs)
