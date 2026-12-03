"""Tests for scripts/prepare_protocol_library.py on a tiny synthetic v5-style library."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from madi.library import load_library, load_library_meta
from scripts import prepare_protocol_library as ppl

N_ENTRIES = 6
N_B = 25
GRID_B = np.arange(N_B) * 500.0
PAIRS = [(8.0, 19.0), (8.0, 49.0), (20.0, 50.0)]
# Per-entry, per-pair apparent diffusivities [mm^2/s]; one entry is "free water"
# whose signal underflows to exactly zero at high b.
DIFFUSIVITY = np.array([[0.3, 0.5, 0.8], [0.6, 0.7, 0.9], [1.0, 1.1, 1.2],
                        [0.4, 0.45, 0.5], [0.2, 0.25, 0.3], [1.0, 1.0, 1.0]]) * 1e-3


def _signal() -> np.ndarray:
    vectors = np.empty((N_ENTRIES, len(PAIRS) * N_B))
    for p in range(len(PAIRS)):
        vectors[:, p * N_B:(p + 1) * N_B] = np.exp(-DIFFUSIVITY[:, p:p + 1] * GRID_B[None, :])
    vectors[-1, 20:N_B] = 0.0  # free water: zero at high b for pair 0
    return vectors


@pytest.fixture()
def synthetic_library(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.npz"
    vectors = _signal()
    n = N_ENTRIES
    np.savez(
        path,
        library_schema=np.array("madi-library-v5"),
        kios=np.linspace(1.0, 10.0, n),
        rhos=np.linspace(1e4, 5e4, n),
        Vs=np.linspace(5.0, 30.0, n),
        vis=np.linspace(0.3, 0.8, n),
        vectors=vectors,
        nominal_kios=np.linspace(1.0, 10.0, n),
        nominal_rhos=np.linspace(1e4, 5e4, n),
        nominal_Vs=np.linspace(5.0, 30.0, n),
        weights=np.linspace(1.0, 2.0, n),
        has_weights=np.array(True),
        pps=np.full(n, 0.5),
        kio_analytic_eq5=np.linspace(1.0, 10.0, n),
        is_free_water=np.array([False] * (n - 1) + [True]),
        entry_metadata_json=np.asarray(["{}"] * n),
        build_metadata_json=np.array(json.dumps({"schema": "madi-library-v5"})),
        pair_deltas=np.array([p[0] for p in PAIRS]),
        pair_Deltas=np.array([p[1] for p in PAIRS]),
        b_values=GRID_B,
        n_b=np.array(N_B),
        h_ms=np.array(1.0),
        signal_imag=np.zeros_like(vectors),
        signal_variance=np.full_like(vectors, 1e-8),
        ensemble_means_subset=np.zeros((n, 4)),
    )
    return path


def test_extracted_grid_columns_are_exact(synthetic_library: Path) -> None:
    payload, sidecar = ppl.build_sublibrary(
        synthetic_library, [(8.0, 49.0), (20.0, 50.0)], target_b=[0.0, 1500.0, 6000.0])
    source = np.load(synthetic_library)["vectors"]
    cols = [1 * N_B + 0, 1 * N_B + 3, 1 * N_B + 12, 2 * N_B + 0, 2 * N_B + 3, 2 * N_B + 12]
    assert payload["vectors"].shape == (N_ENTRIES, 6)
    np.testing.assert_array_equal(payload["vectors"], source[:, cols])
    assert sidecar["interpolated_b_values"] == []
    assert sidecar["interpolation"] is None
    np.testing.assert_array_equal(payload["pair_deltas"], [8.0, 20.0])
    np.testing.assert_array_equal(payload["pair_Deltas"], [49.0, 50.0])
    np.testing.assert_array_equal(payload["b_values"], [0.0, 1500.0, 6000.0])
    assert int(payload["n_b"]) == 3
    assert [c["pair_index"] for c in sidecar["source_columns"]] == [1, 2]


def test_output_loads_with_load_library(synthetic_library: Path, tmp_path: Path) -> None:
    payload, sidecar = ppl.build_sublibrary(
        synthetic_library, [(8.0, 19.0), (8.0, 49.0)], target_b=[0.0, 1500.0, 2300.0],
        method="log", validate=False)
    output = tmp_path / "sub.npz"
    side = ppl.write_outputs(output, payload, sidecar)
    assert side.exists()
    info = json.loads(side.read_text(encoding="utf-8"))
    assert info["interpolated_b_values"] == [2300.0]
    assert info["source"]["size_bytes"] == synthetic_library.stat().st_size

    meta = load_library_meta(str(output))
    assert meta["delta_pairs"] == [(8.0, 19.0), (8.0, 49.0)]
    assert meta["n_b"] == 3
    assert meta["b_values"] == [0.0, 1500.0, 2300.0]
    assert meta["has_weights"]
    assert not meta["has_v5_diagnostics"]
    assert meta["build_metadata"]["protocol_subset"]["interpolated_b_values"] == [2300.0]

    entries = load_library(str(output))
    assert len(entries) == N_ENTRIES
    assert all(e.vector.shape == (6,) for e in entries)
    assert all(e.weight is not None and e.weight > 0 for e in entries)
    assert entries[-1].is_free_water
    np.testing.assert_array_equal(entries[0].vector[[0, 3]], 1.0)  # b = 0 columns


def test_log_interpolation_reproduces_exponential(synthetic_library: Path) -> None:
    targets = [0.0, 1250.0, 2300.0, 4750.0, 9850.0]
    payload, sidecar = ppl.build_sublibrary(
        synthetic_library, [(8.0, 19.0), (8.0, 49.0)], target_b=targets, method="log",
        validate=False)
    vec = payload["vectors"]
    # entries 0..4 are pure exponentials at every b (entry 5 has a zero tail in pair 0)
    for p, pair in enumerate([0, 1]):
        expected = np.exp(-DIFFUSIVITY[:5, pair:pair + 1] * np.asarray(targets)[None, :])
        np.testing.assert_allclose(vec[:5, p * 5:(p + 1) * 5], expected, atol=1e-6, rtol=0)
    assert sidecar["interpolation"]["method"] == "pchip_log_signal"
    assert np.all(np.isfinite(vec))
    # the zero-tail (free-water) entry fell back to linear PCHIP without NaNs
    assert sidecar["interpolation"]["n_entry_pair_log_fallbacks_to_linear"] >= 1


def test_auto_validation_picks_log_for_exponential(synthetic_library: Path) -> None:
    # keep the free-water tail out of the window: restrict acceptance to b <= 8000
    _, sidecar = ppl.build_sublibrary(
        synthetic_library, [(8.0, 49.0)], target_b=[0.0, 2300.0], method="auto",
        accept_b_min=1000.0, accept_b_max=8000.0, max_p99=1e-3)
    assert sidecar["interpolation"]["method"] == "pchip_log_signal"
    summary = sidecar["validation"]["summary"]
    assert summary["log"]["passes"]
    assert summary["log"]["worst_p99_abs_error"] < 1e-9
    assert "error_over_mc_sd" in sidecar["validation"]["leave_one_out"][0]


def test_unmeetable_acceptance_is_refused(synthetic_library: Path) -> None:
    with pytest.raises(RuntimeError, match="acceptance"):
        ppl.build_sublibrary(synthetic_library, [(8.0, 49.0)], target_b=[0.0, 2300.0],
                             max_p99=-1.0)


def test_extrapolation_and_unknown_pair_are_rejected(synthetic_library: Path) -> None:
    with pytest.raises(ValueError, match="outside library range"):
        ppl.build_sublibrary(synthetic_library, [(8.0, 49.0)], target_b=[0.0, 15000.0])
    with pytest.raises(ValueError, match="not a unique stored pair"):
        ppl.build_sublibrary(synthetic_library, [(9.0, 49.0)], target_b=[0.0])


def test_existing_output_is_not_overwritten(synthetic_library: Path, tmp_path: Path) -> None:
    output = tmp_path / "sub.npz"
    output.write_bytes(b"precious")
    args = ["--input", str(synthetic_library), "--output", str(output),
            "--pairs", "8,49", "--b-values", "0", "1500"]
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        ppl.main(args)
    assert output.read_bytes() == b"precious"

    payload, sidecar = ppl.build_sublibrary(synthetic_library, [(8.0, 49.0)], [0.0, 1500.0])
    with pytest.raises(FileExistsError):
        ppl.write_outputs(output, payload, sidecar)
    assert output.read_bytes() == b"precious"


def test_cli_roundtrip(synthetic_library: Path, tmp_path: Path) -> None:
    output = tmp_path / "cli.npz"
    assert ppl.main(["--input", str(synthetic_library), "--output", str(output),
                     "--pairs", "8,19", "8,49", "--b-values", "0", "1500", "6000"]) == 0
    assert output.exists() and output.with_suffix(".json").exists()
    with np.load(output) as data:
        assert data["vectors"].shape == (N_ENTRIES, 6)
        assert "entry_metadata_json" not in data.files
        assert "signal_variance" not in data.files
