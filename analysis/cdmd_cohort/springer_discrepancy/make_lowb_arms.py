"""Write the low-b arm inputs for sub-001 ses-01 part-real (volume subsets of the madi-prep-lowb shell averages).

Each arm file holds volume 0 (mean of all 50 b0 volumes, as in madi-prep) followed by the arm's shells, with a
matching .bval.  Output: data/subjects/cdmd/derivatives/madi-prep-lowb/sub-001/ses-01/dwi/arms/ (never overwritten).
Checks: volume 0 equals volume 0 of the production madi-prep arm files, and each high-b shell equals the
production shell-average volume (same source volumes, same averaging).

    python analysis/cdmd_cohort/springer_discrepancy/make_lowb_arms.py
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

REPO = Path(__file__).resolve().parents[3]
LOWB = REPO / "data/subjects/cdmd/derivatives/madi-prep-lowb/sub-001/ses-01/dwi"
PROD = REPO / "data/subjects/cdmd/derivatives/madi-prep/sub-001/ses-01/dwi"
STEM = "sub-001_ses-01_part-real"

# arm -> {Delta: [shell b-values]}
ARMS = {
    "L8_all": {19: [50, 350, 800, 1500, 2400, 3450, 4750, 6000], 49: [200, 950, 2300, 4250, 6750, 9850]},
    "L8_noB50": {19: [350, 800, 1500, 2400, 3450, 4750, 6000], 49: [200, 950, 2300, 4250, 6750, 9850]},
    "L1_D19": {19: [50, 350, 800, 2400, 4750, 6000]},
    "L2_D49": {49: [200, 950, 2300, 4250, 6750]},
    "L2s_D49": {49: [200, 950, 2300, 4250]},          # b <= 5000, the closest analogue of Springer's range
}


def main():
    out = LOWB / "arms"
    out.mkdir(exist_ok=True)
    src = {}
    for D in (19, 49):
        img = nib.load(str(LOWB / f"{STEM}_acq-delta{D}_desc-shellavg_dwi.nii.gz"))
        b = np.loadtxt(LOWB / f"{STEM}_acq-delta{D}_desc-shellavg_dwi.bval").ravel()
        data = np.asanyarray(img.dataobj).astype(np.float32)
        prod_img = nib.load(str(PROD / f"{STEM}_acq-delta{D}_desc-shellavg_dwi.nii.gz"))
        prod = np.asanyarray(prod_img.dataobj).astype(np.float32)
        prod_b = np.loadtxt(PROD / f"{STEM}_acq-delta{D}_desc-shellavg_dwi.bval").ravel()
        assert np.allclose(img.affine, prod_img.affine)
        for j, pb in enumerate(prod_b):
            k = int(np.flatnonzero(b == pb)[0])
            assert np.array_equal(data[..., k], prod[..., j]), (D, pb)
        src[D] = (img, b, data)
        print(f"Delta {D}: b = {b.tolist()}; vol0 and high-b shells identical to madi-prep")
    for arm, spec in ARMS.items():
        for D, shells in spec.items():
            img, b, data = src[D]
            idx = [0] + [int(np.flatnonzero(b == s)[0]) for s in shells]
            f = out / f"{STEM}_arm-{arm}_acq-delta{D}_dwi.nii.gz"
            if f.exists():
                print(f"[skip] {f.name} exists")
                continue
            hdr = img.header.copy()
            nib.save(nib.Nifti1Image(data[..., idx], img.affine, hdr), str(f))
            Path(str(f).replace(".nii.gz", ".bval")).write_text(
                " ".join(f"{b[i]:g}" for i in idx) + "\n", encoding="utf-8")
            print(f"[ok] {f.name}: b = {[float(b[i]) for i in idx]}")


if __name__ == "__main__":
    main()
