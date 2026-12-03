"""Rerun the edema cohort using the abstract's 2x rho/V Bayesian library."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import nibabel as nib
import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DATA = REPO.parents[2] / "data_storage/data/edema/derivatives"
LIBRARY = HERE / "madi_edema_d20_D50_rhoV2x_validated.npz"
METHOD = "method-BAYES-library-rhoV2x"
VI_MIN, VI_MAX = 0.40, 0.99
PROFILE_SUBJECTS = ("sub-001", "sub-003", "sub-187")
sys.path.insert(0, str(REPO))


def use_windows_cuda_13_toolkit():
    """Resolve the toolkit's x64 directories and use its offline assembler."""
    from numba.cuda.codegen import CUDACodeLibrary
    from numba.cuda.cuda_paths import get_cuda_paths

    root = Path(os.environ["CUDA_PATH"])
    binaries = root / "bin/x64"
    dll_directory = os.add_dll_directory(str(binaries))
    nvvm = next((root / "nvvm/bin/x64").glob("nvvm64*.dll"))
    paths = get_cuda_paths()
    paths["nvvm"] = type(paths["nvvm"])("CUDA_PATH", str(nvvm))
    paths["cudalib_dir"] = type(paths["cudalib_dir"])("CUDA_PATH", str(binaries))
    original = CUDACodeLibrary.get_cubin

    def offline_cubin(self, cc=None):
        cc = self._ensure_cc(cc)
        if self._linking_files or self.needs_cudadevrt:
            return original(self, cc)
        if cc not in self._cubin_cache:
            with tempfile.TemporaryDirectory(prefix="edema_cubin_") as folder:
                source = Path(folder) / "kernel.ptx"
                target = source.with_suffix(".cubin")
                source.write_text(self.get_asm_str(cc), encoding="utf-8")
                result = subprocess.run(
                    [str(root / "bin/ptxas.exe"), f"-arch=sm_{cc[0]}{cc[1]}",
                     str(source), "-o", str(target)],
                    check=True, capture_output=True, text=True,
                )
                self._cubin_cache[cc] = target.read_bytes()
                self._linkerinfo_cache[cc] = result.stderr
        return self._cubin_cache[cc]

    CUDACodeLibrary.get_cubin = offline_cubin
    return dll_directory


def save_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def configured_subjects(data):
    with (data / "edema_cohort_manifest.tsv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    return {
        row["subject_id"]: row
        for row in rows if row["method"] == "bayes" and row["fit_s0"] == "false"
    }


def load_subject(data, subject, row, lib_meta):
    from madi.fitters import estimate_sigma_m
    from scripts.fit_data import load_dwi_and_average

    dwi_dir = data / "preproc" / subject / "dwi"
    dwi, bval, bvec, mask = (dwi_dir / Path(row[key]).name for key in (
        "dwi_path", "bval_path", "bvec_path", "mask_path"))
    baseline = data / "madi" / subject / "dwi/method-BAYES/fit_metadata.json"
    old = json.loads(baseline.read_text(encoding="utf-8"))
    print(f"{subject}: loading original DWI, mask and retained shells", flush=True)
    if not old["rician_correct"] or old["fit_s0"] or old["log_space"]:
        raise ValueError(f"Unexpected old fitting policy in {baseline}")
    selected_b = [0.0, *(triple[2] for triple in old["fit_triples"])]
    if not np.isin(selected_b, lib_meta["b_values"]).all():
        raise ValueError(f"{subject}: retained b-values absent from the new library")
    inputs = [(float(row["small_delta"]), float(row["delta_ms"]), str(dwi), str(bval), str(bvec))]
    measured, triples, affine, mask_idx, shape, extras, noise_sigma = load_dwi_and_average(
        inputs, str(mask), selected_b, rician_correct=True, noise_sigma=old["noise_sigma"],
        avg_s0=False, return_metadata=True, direction_scheme="powder_N",
    )
    if len(measured) != old["n_voxels"] or [list(t) for t in triples] != old["fit_triples"]:
        raise ValueError(f"{subject}: supplied data disagree with the old mask counts or shells")
    if not np.all(np.isfinite(measured)):
        raise ValueError(f"{subject}: non-finite normalized signal")
    s0 = extras["s0"]
    sigma_m = estimate_sigma_m(noise_sigma, extras["s0_median"], extras["mean_n_dir"])
    if sigma_m is None or not np.isfinite(sigma_m) or sigma_m <= 0:
        raise ValueError(f"{subject}: cannot estimate a positive normalized sigma_m")
    fit_metadata = {
        "subject_id": subject,
        "method": "bayes",
        "fit_s0": False,
        "log_space": False,
        "include_free_water": False,
        "prior": "uniform in physical kio, rho and V using library quadrature weights",
        "vi_min": VI_MIN,
        "vi_max": VI_MAX,
        "fit_triples": triples,
        "n_features": len(triples),
        "n_voxels": len(measured),
        "n_positive_s0": int(np.sum(s0 > 0)),
        "rician_correct": True,
        "noise_sigma": noise_sigma,
        "noise_sigma_source": str(baseline),
        "avg_s0": False,
        "s0_median": extras["s0_median"],
        "mean_n_dir": extras["mean_n_dir"],
        "sigma_m": sigma_m,
        "sigma_m_source": "background noise / (median corrected S0 * sqrt(mean retained shell direction count))",
        "mask": extras["mask_provenance"],
        "inputs": extras["input_provenance"],
        "direction_contract": extras["direction_contract"],
    }
    print(f"{subject}: scan-derived sigma_m={sigma_m:.8f} ({len(measured):,} voxels)", flush=True)
    profile = {"sigma_m": sigma_m, "fit_triples": triples, "rois": {}}
    if subject in PROFILE_SUBJECTS:
        for region in ("edema", "contra"):
            roi_path = data / "rois" / subject / f"{subject}_desc-{region}-dwi_mask.nii.gz"
            roi = nib.load(roi_path)
            if roi.shape != shape or not np.allclose(roi.affine, affine, atol=1e-4, rtol=0):
                raise ValueError(f"ROI shape or affine mismatch at {roi_path}")
            roi_data = np.asarray(roi.dataobj) > 0
            valid = roi_data[mask_idx] & (s0 > 0)
            if not valid.any():
                raise ValueError(f"No voxels with positive S0 for {roi_path}")
            profile["rois"][region] = {
                "mask_path": str(roi_path),
                "n_roi_voxels": int(np.count_nonzero(roi_data)),
                "n_valid_voxels": int(np.count_nonzero(valid)),
                "median_s_over_s0": np.median(measured[valid], axis=0).tolist(),
            }
    return measured, s0 > 0, affine, mask_idx, shape, fit_metadata, profile


def posterior_options(library, lib_meta, fit_metadata):
    from madi.fitters import prepare_bayes_candidates

    options = {
        "lib_delta_pairs": lib_meta["delta_pairs"], "lib_b_values": lib_meta["b_values"],
        "n_b": lib_meta["n_b"], "fit_triples": fit_metadata["fit_triples"],
        "vi_min": VI_MIN, "vi_max": VI_MAX,
    }
    candidates = prepare_bayes_candidates(library, **options)
    fit_metadata["n_lib"] = len(candidates[0])
    return options, candidates


def fit_subject(measured, library, fit_metadata, chunk_size, use_gpu, options, candidates):
    from madi.fitters import bayes_fit
    if use_gpu:
        # Bound the time spent in each kernel on a display-attached GPU.
        chunks = []
        for start in range(0, len(measured), chunk_size):
            stop = min(start + chunk_size, len(measured))
            t0 = time.perf_counter()
            chunks.append(bayes_fit(
                measured[start:stop], library, candidates=candidates, use_gpu=True,
                sigma_m=fit_metadata["sigma_m"], **options,
            ))
            if start == 0 or stop == len(measured) or start // chunk_size % 10 == 0:
                print(f"  GPU {stop:,}/{len(measured):,} voxels ({time.perf_counter() - t0:.2f}s/block)", flush=True)
        return {key: np.concatenate([part[key] for part in chunks]) for key in chunks[0]}
    return bayes_fit(
        measured, library, candidates=candidates, use_gpu=False, voxel_chunk=chunk_size,
        sigma_m=fit_metadata["sigma_m"], **options,
    )


def fit_vi_maps(measured, library, metadata, opts, candidates, chunk_size):
    signals, kios, rhos, volumes, weights = candidates
    vi = rhos * volumes * 1e-6
    # The likelihood and prior are unchanged. Pass per-atom quantities in the
    # existing moment slots to obtain expectations over the same weights.
    vi_candidates = signals, vi, rhos, volumes, weights
    packed = fit_subject(measured, library, metadata, chunk_size, True, opts, vi_candidates)
    return {"vi_mean": packed["kio_mean"], "vi_std": packed["kio_std"]}


def verify_against_cpu(measured, metadata, library, opts, candidates, maps):
    from madi.fitters import bayes_fit

    sample = np.unique(np.r_[np.linspace(0, len(measured) - 1, 24, dtype=int),
                             np.argmin(measured[:, 0]), np.argmax(measured[:, 0])])
    ref = bayes_fit(
        measured[sample], library, candidates=candidates, use_gpu=False, voxel_chunk=32,
        sigma_m=metadata["sigma_m"], **opts,
    )
    errors = {}
    _, kio, rho, volume, _ = candidates
    atom_scales = {"kio_std": np.max(kio), "rho_std": np.max(rho),
                   "V_std": np.max(volume), "vi_std": VI_MAX}
    # The variance uses a subtraction of two second moments, so near a
    # one-atom posterior the SD rounding scale is sqrt(eps) * atom size.
    sd_roundoff = 4 * np.sqrt(np.finfo(float).eps)
    for name, values in maps.items():
        observed = values[sample]
        absolute_tolerance = max(1e-8, sd_roundoff * atom_scales.get(name, 0.0))
        np.testing.assert_allclose(observed, ref[name], rtol=3e-6, atol=absolute_tolerance, err_msg=name)
        errors[name] = float(np.max(np.abs(observed - ref[name])))
    return {"n_verified_voxels": len(sample), "max_absolute_differences": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="Existing edema derivatives directory")
    parser.add_argument("--output", type=Path, default=HERE, help="Directory for new fits")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--windows-cuda-13-toolkit", action="store_true")
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--prepare-profile-only", action="store_true")
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    dll_directory = use_windows_cuda_13_toolkit() if args.windows_cuda_13_toolkit else None

    from madi.library import load_library, load_library_meta
    from scripts.fit_data import save_map

    library = load_library(str(LIBRARY))
    library_meta = load_library_meta(str(LIBRARY))
    library_sha256 = hashlib.sha256(LIBRARY.read_bytes()).hexdigest()
    validation = json.loads(LIBRARY.with_suffix(".json").read_text(encoding="utf-8"))
    if validation["library_sha256"] != library_sha256:
        raise ValueError("Validation sidecar does not match the fit library")
    configured = configured_subjects(args.data)
    profile_file = args.output / "roi_profile_inputs.json"
    profiles = json.loads(profile_file.read_text(encoding="utf-8")) if profile_file.exists() else []
    subjects = args.subjects or (PROFILE_SUBJECTS if args.prepare_profile_only else configured)
    for subject in subjects:
        out = args.output / subject / "dwi" / METHOD
        metadata_path = out / "fit_metadata.json"
        if metadata_path.exists() and not args.prepare_profile_only:
            prior_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if prior_metadata.get("library_sha256") == library_sha256:
                print(f"{subject}: verified fit already recorded at {out}", flush=True)
                continue
        measured, valid, affine, mask_idx, shape, metadata, profile = load_subject(
            args.data, subject, configured[subject], library_meta,
        )
        if subject in PROFILE_SUBJECTS:
            profiles = [row for row in profiles if row["subject"] != subject]
            profiles.extend({
                "subject": subject,
                "tissue": region,
                "n_voxels": record["n_valid_voxels"],
                "signal": record["median_s_over_s0"],
                "bvalues": [triple[2] for triple in profile["fit_triples"]],
                "sigma_m": profile["sigma_m"],
                "mask_path": record["mask_path"],
                "n_roi_voxels": record["n_roi_voxels"],
            } for region, record in profile["rois"].items())
            save_json(profile_file, profiles)
        if args.prepare_profile_only:
            continue
        t0 = time.perf_counter()
        opts, candidates = posterior_options(library, library_meta, metadata)
        n_invalid = int((~valid).sum())
        normalized = measured[valid]

        def write_estimate(name, estimates):
            full = np.full(len(measured), np.nan)
            full[valid] = estimates
            save_map(full, mask_idx, shape, affine, str(out / f"{name}.nii.gz"))

        no_s0_metadata = {
            "n_invalid_zero_corrected_s0": n_invalid,
            "invalid_voxel_output": "NaN within acquisition mask where corrected mean b0 is zero",
        }
        use_gpu = args.device == "gpu"
        maps = fit_subject(normalized, library, metadata, args.chunk_size, use_gpu, opts, candidates)
        if use_gpu:
            print("  Computing exact intracellular volume fraction moments", flush=True)
            maps.update(fit_vi_maps(normalized, library, metadata, opts, candidates, args.chunk_size))
            metadata["cpu_sample_check"] = verify_against_cpu(normalized, metadata, library, opts, candidates, maps)
        else:
            maps = {name: estimates for name, estimates in maps.items()
                    if not name.startswith(("kioV_", "kioVrho_"))}
        if not np.all((maps["vi_mean"] >= VI_MIN - 1e-8) & (maps["vi_mean"] <= VI_MAX + 1e-8)):
            raise ValueError(f"{subject}: v_i posterior means outside supported candidates")
        if any(values.shape != (len(normalized),) or not np.all(np.isfinite(values)) for values in maps.values()):
            raise ValueError(f"{subject}: missing or non-finite estimates")
        if not np.all(maps["n_eff"] >= 1.0 - 1e-8):
            raise ValueError(f"{subject}: non-normalized posterior")
        out.mkdir(parents=True, exist_ok=True)
        for name, estimates in maps.items():
            write_estimate(name, estimates)
        metadata.update(
            library=str(LIBRARY), library_sha256=library_sha256,
            library_validation=str(LIBRARY.with_suffix(".json")),
            library_excluded_nonphysical_interpolated_entries=validation["removed_interpolated_entries"],
            device=args.device, fit_seconds=time.perf_counter() - t0,
            posterior_n_eff_median=float(np.median(maps["n_eff"])),
            outputs=sorted(f"{name}.nii.gz" for name in maps),
            **no_s0_metadata,
        )
        save_json(metadata_path, metadata)
        print(f"{subject}: saved {len(maps)} maps in {metadata['fit_seconds']:.1f}s", flush=True)
    if dll_directory is not None:
        dll_directory.close()


if __name__ == "__main__":
    main()
