#!/usr/bin/env python3
"""Pre-average a multi-Delta, multi-direction DWI into one volume per shell.

Input is a 4D DWI with FSL ``.bval``/``.bvec`` and a one-integer-per-line
``.delta`` sidecar (0 for b0 volumes, the diffusion time Delta in ms for the
others), as in the MGH CDMD dataset.  For each Delta the script writes

* ``<stem>_acq-delta<D>_desc-shellavg_dwi.nii.gz`` - a 4D float32 NIfTI whose
  first volume is the mean of ALL b0 volumes (TE is the same for every Delta,
  so every b0 is valid for each) followed by one arithmetic-mean volume per
  shell with ``b_min <= b <= b_max``;
* a matching FSL ``.bval`` row (one entry per output volume), and
* a ``.json`` with the kept/excluded shells, directions averaged per shell and
  a b0 noise estimate.

Because directions are averaged here, run the fitter with
``--direction-scheme prescanner_averaged`` and do not pass a ``.bvec``
(``prescanner_averaged`` does not need b-vectors; if they are present it only
warns when they contain more than one direction).

Shells are identified by rounding each volume's b-value to the nearest 50
s/mm^2.  The 4D file is streamed volume-by-volume (never loaded whole) and
only float64 accumulators for the output shells are kept.

Noise: within the brain mask, the per-voxel temporal SD of the b0 volumes
divided by their mean (sigma_b0/S0); the median is reported together with the
implied noise of a shell mean, sigma/(S0*sqrt(n_dir)).  This is an upper-bound
style estimate (it includes any residual physiological/motion variation across
the b0 repeats).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np

B0_THRESHOLD = 50.0      # same convention as scripts/fit_data.py (b < 50 is b0)
SHELL_ROUND_S_MM2 = 50.0


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _open_raw(path: Path):
    return gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb")


def iter_volumes(img):
    """Yield the 4D image's volumes one at a time, in order (float32 or native).

    Uses a single sequential read (gzip seeks only forward) rather than
    ``dataobj[..., i]``, which would re-decompress the file for each volume.
    Applies any NIfTI slope/intercept.
    """
    proxy = img.dataobj
    shape = tuple(img.shape)
    if len(shape) != 4:
        raise ValueError(f"expected a 4D image, got shape {shape}")
    dtype = proxy.dtype
    n_vox = int(np.prod(shape[:3]))
    nbytes = n_vox * dtype.itemsize
    slope, inter = proxy.slope, proxy.inter
    if not np.isfinite(slope) or slope == 0:
        slope = 1.0
    if not np.isfinite(inter):
        inter = 0.0
    with _open_raw(Path(proxy.file_like)) as handle:
        handle.seek(int(proxy.offset))
        for index in range(shape[3]):
            raw = handle.read(nbytes)
            if len(raw) != nbytes:
                raise EOFError(f"short read for volume {index}")
            volume = np.frombuffer(raw, dtype=dtype).reshape(shape[:3], order="F")
            if slope != 1.0 or inter != 0.0:
                volume = volume.astype(np.float32) * np.float32(slope) + np.float32(inter)
            yield index, volume


def _sidecar(dwi: Path, suffix: str) -> Path:
    name = dwi.name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return dwi.with_name(name[: -len(ext)] + suffix)
    raise ValueError(f"not a NIfTI path: {dwi}")


def _stem(dwi: Path) -> str:
    name = dwi.name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return name[: -len(ext)]
    raise ValueError(f"not a NIfTI path: {dwi}")


def default_mask(dwi: Path) -> Path | None:
    """BIDS derivatives/cdmd brain mask matching the input, if it exists."""
    stem = _stem(dwi)
    if not stem.endswith("_dwi") or len(dwi.parents) < 4:
        return None
    root = dwi.parents[3]   # <root>/sub-*/ses-*/dwi/<file>
    rel = dwi.parents[2].name, dwi.parents[1].name
    mask = (root / "derivatives" / "cdmd" / rel[0] / rel[1] / "dwi"
            / (stem[: -len("_dwi")] + "_space-dwi_desc-brain_mask.nii.gz"))
    return mask if mask.exists() else None


def unique_directions(vectors: np.ndarray) -> int:
    """Number of distinct antipodally-equivalent directions among columns of (3, n)."""
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=0, keepdims=True), 1e-12)
    flip = np.where(unit[np.argmax(np.abs(unit), axis=0), np.arange(unit.shape[1])] < 0, -1.0, 1.0)
    return len({tuple(np.round(col, 3)) for col in (unit * flip).T})


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def plan_groups(bvals, deltas, b_min, b_max):
    """Return (b0_idx, groups, excluded).

    groups : OrderedDict[delta_ms -> list of dicts(b, idx)] for kept shells
    excluded : list of dicts for shells outside [b_min, b_max]
    """
    bvals = np.asarray(bvals, dtype=float)
    deltas = np.asarray(deltas, dtype=float)
    if bvals.shape != deltas.shape:
        raise ValueError(f"bval has {bvals.size} entries but delta has {deltas.size}")
    b0_idx = np.where(bvals < B0_THRESHOLD)[0]
    if b0_idx.size == 0:
        raise ValueError("no b0 volumes found")
    if np.any(deltas[b0_idx] != 0):
        raise ValueError("b0 volumes carry a non-zero Delta in the .delta file")
    rounded = np.round(bvals / SHELL_ROUND_S_MM2) * SHELL_ROUND_S_MM2
    groups: OrderedDict = OrderedDict()
    excluded = []
    for delta in sorted(set(deltas[bvals >= B0_THRESHOLD].tolist())):
        sel = (deltas == delta) & (bvals >= B0_THRESHOLD)
        kept = []
        for shell_b in sorted(set(rounded[sel].tolist())):
            idx = np.where(sel & (rounded == shell_b))[0]
            record = {"b": float(shell_b), "idx": idx,
                      "mean_raw_b": float(bvals[idx].mean()),
                      "raw_b_range": [float(bvals[idx].min()), float(bvals[idx].max())]}
            if b_min <= shell_b <= b_max:
                kept.append(record)
            else:
                excluded.append({"delta_ms": float(delta), "b": float(shell_b),
                                 "n_volumes": int(idx.size),
                                 "reason": f"b outside [{b_min:g}, {b_max:g}]"})
        groups[float(delta)] = kept
    return b0_idx, groups, excluded


def stream_means(img, b0_idx, groups):
    """One sequential pass: b0 stack plus per-shell float64 sums.

    Returns (b0_stack float32 (n_b0, X, Y, Z), shell_means {(delta, b): float32 (X, Y, Z)}).
    """
    shape3 = tuple(img.shape[:3])
    b0_pos = {int(i): k for k, i in enumerate(b0_idx)}
    b0_stack = np.empty((len(b0_idx), *shape3), dtype=np.float32)
    owner = {}
    sums = {}
    for delta, shells in groups.items():
        for shell in shells:
            key = (delta, shell["b"])
            sums[key] = np.zeros(shape3, dtype=np.float64)
            for i in shell["idx"]:
                owner[int(i)] = key
    for index, volume in iter_volumes(img):
        if index in b0_pos:
            b0_stack[b0_pos[index]] = volume
        elif index in owner:
            sums[owner[index]] += volume
    counts = {(d, s["b"]): len(s["idx"]) for d, shells in groups.items() for s in shells}
    means = {key: (sums[key] / counts[key]).astype(np.float32) for key in sums}
    return b0_stack, means


def b0_noise(b0_stack, mask):
    """Per-voxel sigma_b0/S0 within the mask, and implied shell-mean noise."""
    mean = b0_stack.mean(axis=0, dtype=np.float64)
    sd = b0_stack.std(axis=0, ddof=1, dtype=np.float64)
    ok = mask & (mean > 0)
    ratio = sd[ok] / mean[ok]
    median = float(np.median(ratio))
    return {
        "n_b0_volumes": int(b0_stack.shape[0]),
        "n_voxels": int(ok.sum()),
        "sigma_b0_over_S0_median": median,
        "sigma_b0_over_S0_mean": float(ratio.mean()),
        "sigma_b0_over_S0_iqr": [float(np.percentile(ratio, 25)), float(np.percentile(ratio, 75))],
        "implied_shell_mean_noise_over_S0": {
            f"n_dir_{n}": median / float(np.sqrt(n)) for n in (32, 64)
        },
        "note": "median over brain-mask voxels of temporal SD / mean of the b0 volumes; "
                "shell-mean noise = sigma/(S0*sqrt(n_dir)) assuming independent directions",
    }


def peak_memory_mb() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None) or getattr(info, "rss", None)
    return None if peak is None else float(peak) / 2**20


def run(dwi, out_dir, *, bval=None, bvec=None, delta=None, mask=None,
        b_min=1000.0, b_max=12000.0, derivative_root=None):
    dwi = Path(dwi)
    bval = Path(bval) if bval else _sidecar(dwi, ".bval")
    bvec = Path(bvec) if bvec else _sidecar(dwi, ".bvec")
    delta = Path(delta) if delta else _sidecar(dwi, ".delta")
    out_dir = Path(out_dir)
    mask_path = Path(mask) if mask else default_mask(dwi)

    img = nib.load(str(dwi))
    bvals = np.loadtxt(bval).ravel()
    deltas = np.loadtxt(delta).ravel()
    if len(img.shape) != 4 or img.shape[3] != bvals.size:
        raise ValueError(f"{dwi}: shape {img.shape} does not match {bvals.size} b-values")
    vectors = np.loadtxt(bvec)
    if vectors.ndim != 2 or vectors.shape != (3, bvals.size):
        raise ValueError(f"{bvec}: expected shape (3, {bvals.size}), got {vectors.shape}")

    b0_idx, groups, excluded = plan_groups(bvals, deltas, b_min, b_max)
    stem = _stem(dwi)
    if not stem.endswith("_dwi"):
        raise ValueError(f"input stem {stem!r} must end in '_dwi'")
    base = stem[: -len("_dwi")]
    targets = {}
    for d, shells in groups.items():
        if not shells:
            continue
        name = f"{base}_acq-delta{int(round(d))}_desc-shellavg_dwi"
        targets[d] = out_dir / name
        for suffix in (".nii.gz", ".bval", ".json"):
            if (out_dir / (name + suffix)).exists():
                raise FileExistsError(f"refusing to overwrite {out_dir / (name + suffix)}")

    b0_stack, means = stream_means(img, b0_idx, groups)
    b0_mean = b0_stack.mean(axis=0, dtype=np.float64).astype(np.float32)

    noise = None
    if mask_path is not None:
        mask_data = np.asanyarray(nib.load(str(mask_path)).dataobj) > 0
        if mask_data.shape != b0_stack.shape[1:]:
            raise ValueError(f"mask shape {mask_data.shape} != image {b0_stack.shape[1:]}")
        noise = b0_noise(b0_stack, mask_data)
        noise["mask"] = str(mask_path)
    del b0_stack

    out_dir.mkdir(parents=True, exist_ok=True)
    header = img.header.copy()
    header.set_data_dtype(np.float32)
    header.set_slope_inter(None, None)
    written = []
    for d, prefix in targets.items():
        shells = groups[d]
        volumes = [b0_mean] + [means[(d, s["b"])] for s in shells]
        data = np.stack(volumes, axis=-1).astype(np.float32)
        out_img = nib.Nifti1Image(data, img.affine, header)
        out_img.header.set_data_dtype(np.float32)
        nib.save(out_img, str(prefix) + ".nii.gz")
        out_bvals = [0.0] + [s["b"] for s in shells]
        Path(str(prefix) + ".bval").write_text(
            " ".join(f"{b:g}" for b in out_bvals) + "\n", encoding="utf-8")
        record = {
            "source_dwi": str(dwi), "source_bval": str(bval), "source_bvec": str(bvec),
            "source_delta": str(delta), "created_utc": datetime.now(timezone.utc).isoformat(),
            "Delta_ms": float(d),
            "direction_scheme_for_fit": "prescanner_averaged",
            "bvec_note": "no .bvec is written; directions are pre-averaged",
            "averaging": "arithmetic mean of volumes (float64 accumulation, float32 output)",
            "b0": {"n_volumes_averaged": int(b0_idx.size), "output_volume": 0},
            "shells_kept": [
                {"output_volume": k + 1, "b_s_mm2": s["b"], "mean_raw_b_s_mm2": s["mean_raw_b"],
                 "raw_b_range_s_mm2": s["raw_b_range"], "n_directions_averaged": int(len(s["idx"])),
                 "n_unique_directions": unique_directions(vectors[:, s["idx"]])}
                for k, s in enumerate(shells)],
            "shells_excluded": [e for e in excluded if e["delta_ms"] == d],
            "b_min": float(b_min), "b_max": float(b_max),
            "b0_noise": noise,
            "output_shape": list(data.shape),
        }
        written.append((prefix, record))
    peak = peak_memory_mb()
    for prefix, record in written:
        record["peak_working_set_mb"] = peak
        Path(str(prefix) + ".json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    if derivative_root is not None:
        root = Path(derivative_root)
        root.mkdir(parents=True, exist_ok=True)
        description = root / "dataset_description.json"
        if not description.exists():
            description.write_text(json.dumps({
                "Name": "MADI pre-averaged shell inputs",
                "BIDSVersion": "1.9.0",
                "DatasetType": "derivative",
                "GeneratedBy": [{"Name": "scripts/prepare_cdmd_inputs.py",
                                 "Description": "Per-Delta b0 mean and per-shell arithmetic-mean "
                                                "volumes for MADI fitting (prescanner_averaged)."}],
            }, indent=2) + "\n", encoding="utf-8")
    return [prefix for prefix, _ in written], noise, peak


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dwi", required=True, help="4D NIfTI (.nii/.nii.gz).")
    p.add_argument("--bval", default=None, help="FSL bval (default: same stem).")
    p.add_argument("--bvec", default=None, help="FSL bvec (default: same stem).")
    p.add_argument("--delta", default=None, help="Per-volume Delta [ms] file (default: same stem).")
    p.add_argument("--mask", default=None,
                   help="Brain mask for the noise estimate (default: BIDS derivatives/cdmd mask).")
    p.add_argument("--out-dir", required=True, help="Output directory.")
    p.add_argument("--b-min", type=float, default=1000.0, help="Lowest shell b to keep (default 1000).")
    p.add_argument("--b-max", type=float, default=12000.0, help="Highest shell b to keep (default 12000).")
    p.add_argument("--derivative-root", default=None,
                   help="If given, write dataset_description.json here (DatasetType derivative).")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        prefixes, noise, peak = run(
            args.dwi, args.out_dir, bval=args.bval, bvec=args.bvec, delta=args.delta,
            mask=args.mask, b_min=args.b_min, b_max=args.b_max,
            derivative_root=args.derivative_root)
    except (ValueError, FileExistsError, EOFError) as exc:
        raise SystemExit(f"error: {exc}")
    for prefix in prefixes:
        print(f"wrote {prefix}.nii.gz (+ .bval, .json)")
    if noise:
        print(f"sigma_b0/S0 median = {noise['sigma_b0_over_S0_median']:.5f}; "
              f"shell-mean noise n=32: {noise['implied_shell_mean_noise_over_S0']['n_dir_32']:.5f}, "
              f"n=64: {noise['implied_shell_mean_noise_over_S0']['n_dir_64']:.5f}")
    print("peak working set: " + ("n/a (psutil missing)" if peak is None else f"{peak:.0f} MB"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
