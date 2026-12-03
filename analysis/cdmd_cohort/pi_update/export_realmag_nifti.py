"""Export sub-001 part-real vs magnitude NIfTI maps: t_ex, k_io, rho, V (+ v_i) per arm, mag/real ratios and masks.

Output (data/subjects/cdmd/derivatives/madi-realmag/sub-001/ses-01/):
  <part>/<arm>/tex_ms.nii.gz        t_ex = 1000 (1 - v_i) / k_io  [ms], from the Bayes posterior-mean maps (plug-in);
                                    0 where k_io <= 0.01 s^-1 (no exchange) or the value is not finite
  <part>/<arm>/{kio_mean,rho_mean,V_mean,vi_map}.nii.gz
                                    unchanged copies of the fit outputs (k_io s^-1, rho cells/uL, V pL, v_i)
  ratio_mag_over_real/<arm>/{tex,kio,rho,V}_ratio.nii.gz
                                    magnitude / part-real; 0 where either value is not positive and finite
  masks/{real,mag,both}_tissue_mask.nii.gz
                                    display/analysis mask (inclusion mask & labelled tissue & not CSF), and their overlap
<part> is "real" or "mag"; fits are <arm>_bayes_sigopt and mag_<arm>_bayes_sigopt. All files share the fits' grid,
affine and orientation. Run from the repo root:
    PYTHONUTF8=1 python analysis/cdmd_cohort/pi_update/export_realmag_nifti.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402
from make_model_boxstrips import ARMS  # noqa: E402

SUB, SES = "sub-001", "ses-01"
PARTS = ["real", "mag"]
OUT = C.DERIV / "madi-realmag" / SUB / SES
COPY = ["kio_mean", "rho_mean", "V_mean", "vi_map"]
RATIO_SRC = {"kio": "kio_mean", "rho": "rho_mean", "V": "V_mean"}
# k_io posterior means pinned at the k_io = 0 library entries come out as denormal floats (down to 1e-45 s^-1);
# treat k_io <= 0.01 s^-1 (t_ex > ~100 s) as no exchange, and use per-parameter floors for the ratios
K_MIN = 0.01
RATIO_EPS = {"tex": 1e-3, "kio": K_MIN, "rho": 1.0, "V": 1e-4}


def save(arr, ref, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = ref.header.copy()
    hdr.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(np.asarray(arr, np.float32), ref.affine, hdr), str(path))


def tex(folder):
    k = nib.load(str(folder / "kio_mean.nii.gz")).get_fdata()
    v = nib.load(str(folder / "vi_map.nii.gz")).get_fdata()
    with np.errstate(divide="ignore", invalid="ignore"):
        t = 1000.0 * (1.0 - v) / k
    return np.where((k > K_MIN) & np.isfinite(t), t, 0.0)


def ratio(a, b, eps):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a / b
    return np.where((a > eps) & (b > eps) & np.isfinite(r), r, 0.0)


def mask_to_native(mask_ras, ref):
    """common.Geom masks are in closest-canonical (RAS) order; put them back on the fits' native grid."""
    canon = nib.as_closest_canonical(ref)
    img = nib.Nifti1Image(mask_ras.astype(np.uint8), canon.affine)
    ornt = nib.orientations.ornt_transform(nib.orientations.io_orientation(canon.affine),
                                           nib.orientations.io_orientation(ref.affine))
    back = img.as_reoriented(ornt)
    assert np.allclose(back.affine, ref.affine, atol=1e-4) and back.shape == ref.shape
    return np.asarray(back.dataobj)


def main():
    ref = nib.load(str(C.fit_folder(SUB, SES, "real", "A8_all", "bayes") / "kio_mean.nii.gz"))
    for arm in ARMS:
        vals = {}
        for part in PARTS:
            src = C.fit_folder(SUB, SES, part, arm, "bayes")
            dst = OUT / part / arm
            dst.mkdir(parents=True, exist_ok=True)
            for stem in COPY:
                shutil.copy2(src / f"{stem}.nii.gz", dst / f"{stem}.nii.gz")
            vals[part] = {"tex": tex(src)}
            save(vals[part]["tex"], ref, dst / "tex_ms.nii.gz")
            for key, stem in RATIO_SRC.items():
                vals[part][key] = nib.load(str(src / f"{stem}.nii.gz")).get_fdata()
        for key in ["tex", *RATIO_SRC]:
            save(ratio(vals["mag"][key], vals["real"][key], RATIO_EPS[key]), ref, OUT / "ratio_mag_over_real" / arm / f"{key}_ratio.nii.gz")
        print("  wrote", arm, flush=True)
    masks = {p: mask_to_native(C.get_geom(SUB, SES, p).tissue_show, ref) for p in PARTS}
    masks["both"] = masks["real"] & masks["mag"]
    for name, m in masks.items():
        path = OUT / "masks" / f"{name}_tissue_mask.nii.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        hdr = ref.header.copy()
        hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(m.astype(np.uint8), ref.affine, hdr), str(path))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
