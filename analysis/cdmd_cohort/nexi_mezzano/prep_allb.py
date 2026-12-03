"""All-16-shell direction averages and a b0 noise map, for the Mezzano et al. (MRM 2026) style NEXI/SMEX replication.

Per session and data part (magnitude for sub-001..026, part-real for sub-001..014, ses-01), streaming the raw 4D DWI
once (scripts/prepare_cdmd_inputs.iter_volumes):
  <stem>_acq-delta<D>_desc-shellavg_dwi.nii.gz/.bval : volume 0 = mean of all 50 b0s, then one mean per shell of that
                                                      Delta, all shells kept (b 50-6000 at Delta 19, 200-17800 at 49)
  <stem>_desc-b0sd_dwi.nii.gz                       : per-voxel SD (ddof 1) of the 50 b0 volumes, i.e. the noise SD
                                                      of a single DWI (used for the Rician-mean model on magnitude data)
Output root: data/subjects/cdmd/derivatives/madi-prep-allb/<sub>/<ses>/dwi/ (existing outputs are skipped).

Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/nexi_mezzano/prep_allb.py [--sessions sub-001 ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
from prepare_cdmd_inputs import iter_volumes  # noqa: E402

RAW = REPO / "data/subjects/cdmd"
OUT = RAW / "derivatives/madi-prep-allb"


def jobs(subs):
    out = []
    for s in subs:
        n = int(s.split("-")[1])
        out.append((s, "mag"))
        if n <= 14:
            out.append((s, "real"))
    return out


def run(sub, part, ses="ses-01"):
    pre = "part-real_" if part == "real" else ""
    dwi = RAW / sub / ses / "dwi" / f"{sub}_{ses}_{pre}dwi.nii.gz"
    od = OUT / sub / ses / "dwi"
    stem = f"{sub}_{ses}_{pre}"
    done = od / f"{stem}desc-b0sd_dwi.nii.gz"
    if done.exists():
        print(f"[skip] {sub} {part}")
        return
    od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    b = np.loadtxt(str(dwi).replace(".nii.gz", ".bval")).ravel()
    D = np.loadtxt(str(dwi).replace(".nii.gz", ".delta")).ravel()
    shell = np.round(b / 50.0) * 50.0
    is_b0 = b < 50.0
    keys = sorted({(int(d), int(s)) for d, s in zip(D[~is_b0], shell[~is_b0])})
    img = nib.load(str(dwi))
    shp = img.shape[:3]
    acc = {k: np.zeros(shp, np.float64) for k in keys}
    cnt = {k: 0 for k in keys}
    s1 = np.zeros(shp, np.float64)
    s2 = np.zeros(shp, np.float64)
    n0 = 0
    for i, vol in iter_volumes(img):
        v = np.asarray(vol, np.float64)
        if is_b0[i]:
            s1 += v
            s2 += v * v
            n0 += 1
        else:
            k = (int(D[i]), int(shell[i]))
            acc[k] += v
            cnt[k] += 1
    b0 = s1 / n0
    sd = np.sqrt(np.maximum(s2 / n0 - b0 * b0, 0.0) * n0 / (n0 - 1))
    hdr = img.header.copy()
    hdr.set_data_dtype(np.float32)
    meta = {"source": str(dwi), "n_b0": n0, "shells": {}}
    for Dl in sorted({k[0] for k in keys}):
        ks = [k for k in keys if k[0] == Dl]
        arr = np.stack([b0] + [acc[k] / cnt[k] for k in ks], axis=-1).astype(np.float32)
        h = hdr.copy()
        h.set_data_shape(arr.shape)
        nib.save(nib.Nifti1Image(arr, img.affine, h), str(od / f"{stem}acq-delta{Dl}_desc-shellavg_dwi.nii.gz"))
        np.savetxt(od / f"{stem}acq-delta{Dl}_desc-shellavg_dwi.bval", [[0] + [k[1] for k in ks]], fmt="%d")
        meta["shells"][str(Dl)] = {str(k[1]): cnt[k] for k in ks}
    h = hdr.copy()
    h.set_data_shape(shp)
    nib.save(nib.Nifti1Image(sd.astype(np.float32), img.affine, h), str(done))
    (od / f"{stem}desc-shellavg_provenance.json").write_text(json.dumps(meta, indent=1))
    print(f"{sub} {part}: {len(keys)} shells, {n0} b0, {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="+", default=[f"sub-{i:03d}" for i in range(1, 27)])
    a = ap.parse_args()
    for sub, part in jobs(a.sessions):
        run(sub, part)


if __name__ == "__main__":
    main()
