"""Tier-A checks for CPU voxel chunking, Windows --input paths and Bayes derived maps."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from madi import fitters
from madi.config import SimConfig
from madi.fitters import bayes_fit, calibrate_sigma_m, prepare_bayes_candidates
from madi.library import (
    LibraryEntry, _save_library, match_voxels_batch, match_voxels_batch_fits0,
)
from scripts.fit_data import parse_input


pytestmark = pytest.mark.tier_a

ROOT = Path(__file__).resolve().parents[2]

B_VALUES = [0.0, 500.0, 1000.0]
GEOM = dict(
    lib_delta_pairs=[(20.0, 50.0)], lib_b_values=B_VALUES, n_b=3,
    fit_triples=[(20.0, 50.0, b) for b in B_VALUES],
)


def _library(n_cellular=60, seed=0, free_water=False):
    """Weighted synthetic library with vi inside [0.4, 0.99]."""
    rng = np.random.default_rng(seed)
    entries = []
    for _ in range(n_cellular):
        vi = rng.uniform(0.45, 0.95)
        rho = float(np.exp(rng.uniform(np.log(1e5), np.log(1e6))))
        volume = vi * 1.0e6 / rho
        kio = float(rng.uniform(0.0, 60.0))
        adc = rng.uniform(0.2e-3, 1.5e-3)
        vector = np.exp(-np.asarray(B_VALUES) * adc)
        entries.append(LibraryEntry(kio, rho, volume, vector, vi=vi,
                                    weight=float(rng.uniform(0.5, 2.0))))
    if free_water:
        entries.append(LibraryEntry(
            float("nan"), 0.0, 0.0, np.exp(-np.asarray(B_VALUES) * 3.0e-3),
            vi=0.0, weight=1.0, is_free_water=True))
    return entries


def _voxels(library, n_vox=40, seed=1):
    """Noisy normalized signals, plus raw signals with a per-voxel S0."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(library), size=n_vox)
    clean = np.stack([library[i].vector for i in picks])
    measured = clean + rng.normal(0.0, 0.02, clean.shape)
    s0 = rng.uniform(500.0, 2000.0, size=(n_vox, 1))
    return measured, measured * s0


def _assert_same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_allclose(a[key], b[key], rtol=1e-12, atol=0.0,
                                   equal_nan=True, err_msg=key)


# --------------------------------------------------------------------------
# Chunking does not change any result
# --------------------------------------------------------------------------

@pytest.mark.parametrize("log_space", [False, True])
def test_map_fixed_s0_chunked_matches_unchunked(log_space) -> None:
    library = _library()
    measured, _ = _voxels(library)
    kwargs = dict(vi_min=0.4, vi_max=0.99, use_gpu=False, log_space=log_space, **GEOM)
    whole = match_voxels_batch(measured, library, **kwargs)
    for chunk in (7, 40, 1000):
        parts = match_voxels_batch(measured, library, voxel_chunk=chunk, **kwargs)
        assert len(parts) == len(whole)
        for chunked, ref in zip(parts, whole):
            assert chunked.shape == ref.shape
            np.testing.assert_allclose(chunked, ref, rtol=1e-12, atol=1e-14)
        # The selected atoms are discrete picks and must match exactly.
        for i in range(3):
            assert np.array_equal(parts[i], whole[i])


def test_map_free_s0_chunked_matches_unchunked() -> None:
    library = _library()
    _, raw = _voxels(library)
    kwargs = dict(vi_min=0.4, vi_max=0.99, use_gpu=False, **GEOM)
    whole = match_voxels_batch_fits0(raw, library, **kwargs)
    for chunk in (7, 1000):
        parts = match_voxels_batch_fits0(raw, library, voxel_chunk=chunk, **kwargs)
        assert len(parts) == 5
        for chunked, ref in zip(parts, whole):
            np.testing.assert_allclose(chunked, ref, rtol=1e-12, atol=1e-12)
        for i in range(3):
            assert np.array_equal(parts[i], whole[i])


@pytest.mark.parametrize("fit_s0", [False, True])
def test_bayes_chunked_matches_unchunked(fit_s0) -> None:
    library = _library()
    measured, raw = _voxels(library)
    kwargs = dict(sigma_m=0.05, vi_min=0.4, vi_max=0.99, use_gpu=False,
                  fit_s0=fit_s0, raw_signal=raw if fit_s0 else None, **GEOM)
    whole = bayes_fit(measured, library, **kwargs)
    chunked = bayes_fit(measured, library, voxel_chunk=7, **kwargs)
    _assert_same(whole, chunked)
    assert {"vi_mean", "kioV_mean", "kioVrho_mean"} <= set(whole)


@pytest.mark.parametrize("fit_s0", [False, True])
def test_calibration_is_global_and_builds_the_matrix_once(fit_s0, monkeypatch) -> None:
    library = _library()
    measured, raw = _voxels(library, n_vox=60)
    calls = []
    real = fitters._build_candidate_lib_matrix

    def counting(*args, **kw):
        calls.append(1)
        return real(*args, **kw)

    monkeypatch.setattr(fitters, "_build_candidate_lib_matrix", counting)
    kwargs = dict(target_n_eff=4.0, fit_s0=fit_s0,
                  raw_signal=raw if fit_s0 else None,
                  vi_min=0.4, vi_max=0.99, n_iter=8, sample_size=25,
                  use_gpu=False, verbose=False, **GEOM)
    sigma_whole = calibrate_sigma_m(measured, library, **kwargs)
    assert len(calls) == 1          # 2 + 8 bayes_fit calls, one matrix build
    sigma_chunked = calibrate_sigma_m(measured, library, voxel_chunk=4, **kwargs)
    assert sigma_chunked == pytest.approx(sigma_whole, rel=1e-9)

    # A caller-supplied matrix is used as given: nothing is rebuilt.
    candidates = prepare_bayes_candidates(
        library, vi_min=0.4, vi_max=0.99,
        **{k: GEOM[k] for k in ("lib_delta_pairs", "lib_b_values", "n_b", "fit_triples")})
    del calls[:]
    sigma_shared = calibrate_sigma_m(measured, library, candidates=candidates, **kwargs)
    assert not calls
    assert sigma_shared == pytest.approx(sigma_whole, rel=1e-12)


# --------------------------------------------------------------------------
# Bayes derived quantities are posterior means of the per-atom products
# --------------------------------------------------------------------------

def _brute_force_weights(library, measured, sigma_m):
    vectors = np.stack([e.vector for e in library])
    quad = np.array([e.weight for e in library])
    d2 = ((measured[:, None, :] - vectors[None, :, :]) ** 2).sum(axis=2)
    w = quad[None, :] * np.exp(-d2 / (2.0 * sigma_m ** 2))
    return w / w.sum(axis=1, keepdims=True)


def test_posterior_mean_derived_maps_match_brute_force_and_are_not_products() -> None:
    library = _library(n_cellular=30, seed=3)
    measured, _ = _voxels(library, n_vox=6, seed=4)
    sigma_m = 0.15       # deliberately wide so the posterior spreads over atoms
    out = bayes_fit(measured, library, sigma_m=sigma_m, vi_min=0.4, vi_max=0.99,
                    use_gpu=False, **GEOM)

    w = _brute_force_weights(library, measured, sigma_m)
    kio = np.array([e.kio for e in library])
    rho = np.array([e.rho for e in library])
    vol = np.array([e.V for e in library])
    expected = {
        "vi": w @ (rho * vol * 1e-6),
        "kioV": w @ (kio * vol),
        "kioVrho": w @ (kio * vol * rho),
    }
    for name, value in expected.items():
        np.testing.assert_allclose(out[f"{name}_mean"], value, rtol=1e-10)
    # std of vi against the brute-force second moment
    vi_atoms = rho * vol * 1e-6
    var = w @ (vi_atoms ** 2) - expected["vi"] ** 2
    np.testing.assert_allclose(out["vi_std"], np.sqrt(np.maximum(var, 0.0)),
                               rtol=1e-6, atol=1e-9)

    product_vi = out["rho_mean"] * out["V_mean"] * 1e-6
    product_kioVrho = out["kio_mean"] * out["V_mean"] * out["rho_mean"]
    assert not np.allclose(out["vi_mean"], product_vi, rtol=1e-4)
    assert not np.allclose(out["kioVrho_mean"], product_kioVrho, rtol=1e-4)


def test_free_water_atom_is_excluded_from_kio_moments_not_from_the_posterior() -> None:
    library = _library(n_cellular=30, seed=5, free_water=True)
    free_signal = library[-1].vector
    cellular_signal = library[0].vector
    measured = np.stack([free_signal, cellular_signal, 0.5 * (free_signal + cellular_signal)])
    kwargs = dict(sigma_m=0.003, vi_min=0.4, vi_max=0.99, use_gpu=False,
                  include_free_water=True, **GEOM)
    out = bayes_fit(measured, library, **kwargs)
    chunked = bayes_fit(measured, library, voxel_chunk=2, **kwargs)
    _assert_same(out, chunked)

    # A pure free-water voxel: all mass on the atom, k_io undefined (never 0).
    assert out["free_water_mass"][0] == pytest.approx(1.0, abs=1e-6)
    assert np.isnan(out["kio_mean"][0]) and np.isnan(out["kioV_mean"][0])
    assert out["rho_mean"][0] == pytest.approx(0.0, abs=1e-3)
    assert out["vi_mean"][0] == pytest.approx(0.0, abs=1e-9)
    # A cellular voxel: finite everywhere, no mass on the atom.
    assert out["free_water_mass"][1] < 1e-6
    assert np.isfinite(out[f"kio_mean"][1]) and np.isfinite(out["kioVrho_mean"][1])

    # k_io-family moments are conditional on the cellular atoms.
    w = _brute_force_weights(library, measured, 0.003)
    cell = np.arange(len(library) - 1)
    with np.errstate(invalid="ignore"):      # voxel 0 has no cellular mass
        wc = w[:, cell] / w[:, cell].sum(axis=1, keepdims=True)
    kio = np.array([library[i].kio for i in cell])
    vol = np.array([library[i].V for i in cell])
    np.testing.assert_allclose(out["kio_mean"][1:], (wc @ kio)[1:], rtol=1e-8)
    np.testing.assert_allclose(out["kioV_mean"][1:], (wc @ (kio * vol))[1:], rtol=1e-8)


def test_cellular_only_selection_is_unaffected_by_free_water_in_library() -> None:
    library = _library(n_cellular=30, seed=6, free_water=True)
    measured, _ = _voxels(library, n_vox=10, seed=7)
    kwargs = dict(sigma_m=0.05, vi_min=0.4, vi_max=0.99, use_gpu=False, **GEOM)
    with_atom = bayes_fit(measured, library, **kwargs)
    without_atom = bayes_fit(measured, library[:-1], **kwargs)
    _assert_same(with_atom, without_atom)
    assert "free_water_mass" not in with_atom


# --------------------------------------------------------------------------
# --input parsing with Windows drive letters
# --------------------------------------------------------------------------

def test_parse_input_keeps_existing_forms() -> None:
    assert parse_input("25:dwi.nii.gz") == (None, 25.0, "dwi.nii.gz", None, None)
    assert parse_input("25:dwi.nii.gz:dwi.bval:dwi.bvec") == (
        None, 25.0, "dwi.nii.gz", "dwi.bval", "dwi.bvec")
    assert parse_input("6,25:dwi.nii.gz:dwi.bval") == (6.0, 25.0, "dwi.nii.gz", "dwi.bval", None)
    assert parse_input("25:dwi.nii.gz::dwi.bvec") == (None, 25.0, "dwi.nii.gz", None, "dwi.bvec")
    assert parse_input("25:/mnt/c/data/dwi.nii.gz:/mnt/c/data/x.bval") == (
        None, 25.0, "/mnt/c/data/dwi.nii.gz", "/mnt/c/data/x.bval", None)
    assert parse_input("25:rel/a:b/dwi.nii.gz:x.bval") == (
        None, 25.0, "rel/a", "b/dwi.nii.gz", "x.bval")
    with pytest.raises(ValueError, match="Too many"):
        parse_input("25:a:b:c:d")
    with pytest.raises(ValueError, match="Input must be"):
        parse_input("25")


def test_parse_input_treats_drive_letters_as_part_of_the_path() -> None:
    assert parse_input(r"20:C:\data\dwi.nii.gz") == (
        None, 20.0, r"C:\data\dwi.nii.gz", None, None)
    assert parse_input("20:c:/data/dwi.nii.gz") == (
        None, 20.0, "c:/data/dwi.nii.gz", None, None)
    assert parse_input(r"6,20:C:\d\dwi.nii.gz:D:\d\x.bval:E:/d/x.bvec") == (
        6.0, 20.0, r"C:\d\dwi.nii.gz", r"D:\d\x.bval", "E:/d/x.bvec")
    # Mixed: drive path then relative path, and an empty bvals field.
    assert parse_input(r"20:C:\d\dwi.nii.gz:x.bval") == (
        None, 20.0, r"C:\d\dwi.nii.gz", "x.bval", None)
    assert parse_input(r"20:dwi.nii.gz::C:\d\x.bvec") == (
        None, 20.0, "dwi.nii.gz", None, r"C:\d\x.bvec")
    # Five real fields are still too many even when some are drive paths.
    with pytest.raises(ValueError, match="Too many"):
        parse_input(r"20:C:\a:C:\b:C:\c:C:\d")


# --------------------------------------------------------------------------
# End to end: the CLI, forced onto a cp1252 console, chunked == unchunked
# --------------------------------------------------------------------------

def _write_cli_inputs(tmp_path):
    nib = pytest.importorskip("nibabel")
    library_path = tmp_path / "weighted_library.npz"
    cfg = SimConfig(small_deltas=[20.0], big_deltas=[50.0], b_values=[0.0, 1000.0],
                    T_max_ms=80.0)
    rng = np.random.default_rng(11)
    entries = []
    for _ in range(14):
        vi = rng.uniform(0.45, 0.95)
        rho = float(np.exp(rng.uniform(np.log(1e5), np.log(1e6))))
        entries.append(LibraryEntry(
            float(rng.uniform(2.0, 60.0)), rho, vi * 1e6 / rho,
            np.array([1.0, float(rng.uniform(0.2, 0.7))]), vi=vi,
            weight=float(rng.uniform(0.5, 2.0))))
    _save_library(entries, str(library_path), cfg=cfg)

    shape = (4, 3, 1)
    dwi = np.zeros(shape + (2,), dtype=np.float32)
    dwi[..., 0] = rng.uniform(800.0, 1200.0, shape)
    dwi[..., 1] = dwi[..., 0] * rng.uniform(0.2, 0.7, shape)
    dwi_path = tmp_path / "dwi.nii.gz"
    mask_path = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(dwi, np.eye(4)), dwi_path)
    nib.save(nib.Nifti1Image(np.ones(shape, dtype=np.uint8), np.eye(4)), mask_path)
    (tmp_path / "dwi.bval").write_text("0 1000\n", encoding="utf-8")
    (tmp_path / "dwi.bvec").write_text("0 1\n0 0\n0 0\n", encoding="utf-8")
    return library_path, dwi_path, mask_path


def _run_cli(tmp_path, out_name, voxel_chunk, extra):
    library, dwi, mask = _write_cli_inputs(tmp_path) if not (tmp_path / "dwi.bval").exists() \
        else (tmp_path / "weighted_library.npz", tmp_path / "dwi.nii.gz", tmp_path / "mask.nii.gz")
    out = tmp_path / out_name
    command = [
        sys.executable, "-m", "scripts.fit_data", "--fit",
        "--library", str(library),
        "--input", f"20,50:{dwi}:{tmp_path / 'dwi.bval'}:{tmp_path / 'dwi.bvec'}",
        "--small-delta", "20", "--mask", str(mask),
        "--direction-scheme", "single_direction",
        "--out", str(out), "--run-name", "run", "--device", "cpu",
        "--voxel-chunk", str(voxel_chunk), *extra,
    ]
    # A legacy Windows console: strict cp1252 stdout, which cannot print δ/⚠.
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252"}
    done = subprocess.run(command, cwd=ROOT, text=True, encoding="utf-8", errors="replace",
                          capture_output=True, check=False, env=env)
    assert done.returncode == 0, done.stdout + "\n" + done.stderr
    return out, done.stdout


@pytest.mark.parametrize("extra", [
    ["--method", "bayes", "--target-n-eff", "3"],
    ["--method", "bayes", "--sigma-m", "0.05", "--fit-s0", "--include-free-water"],
    ["--method", "map", "--fit-s0"],
])
def test_cli_chunked_equals_unchunked_and_reports_derived_estimator(tmp_path, extra) -> None:
    nib = pytest.importorskip("nibabel")
    out_a, stdout = _run_cli(tmp_path, "chunked", 5, extra)
    out_b, _ = _run_cli(tmp_path, "whole", 0, extra)
    assert "δ" in stdout            # unicode status lines survived the cp1252 console

    maps = sorted(p.name for p in out_a.glob("*.nii.gz"))
    assert maps == sorted(p.name for p in out_b.glob("*.nii.gz"))
    for name in maps:
        a = np.asanyarray(nib.load(out_a / name).dataobj)
        b = np.asanyarray(nib.load(out_b / name).dataobj)
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6, equal_nan=True, err_msg=name)

    record = json.loads((out_a / "run.json").read_text(encoding="utf-8"))
    estimator = record["results_summary"]["derived_map_estimator"]
    if "bayes" in extra:
        assert estimator == "posterior_mean_of_per_atom_product"
        vi = np.asanyarray(nib.load(out_a / "vi_map.nii.gz").dataobj)
        rho = np.asanyarray(nib.load(out_a / "rho_mean.nii.gz").dataobj)
        volume = np.asanyarray(nib.load(out_a / "V_mean.nii.gz").dataobj)
        # A posterior mean of rho*V is not rho_mean*V_mean in general.
        assert not np.allclose(vi, rho * volume * 1e-6, rtol=1e-4)
        assert record["fit_configuration"]["method_options"]["voxel_chunk"] == 5
    else:
        assert estimator == "voxelwise_from_fitted_triplet"
