"""Tests for the Sol job package: LF endings, sbatch lint, and the shard merger."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[1]
SOL = PKG / "sol"
SBATCH = SOL / "run_neuropil_pilot.sbatch"
MERGER = SOL / "merge_neuropil_pilot.py"
FAKER = SOL / "make_fake_shards.py"

REQUIRED_DIRECTIVES = (
    "#SBATCH --job-name=neuropil_pilot",
    "#SBATCH -p htc",
    "#SBATCH -q public",
    "#SBATCH -t 0-02:30:00",
    "#SBATCH -N 1",
    "#SBATCH -c 4",
    "#SBATCH -G a30:1",
    "#SBATCH --mem=24G",
    "#SBATCH --array=0-15",
    "#SBATCH -o logs/neuropil_pilot_%A_%a.out",
    "#SBATCH -e logs/neuropil_pilot_%A_%a.err",
    "#SBATCH --export=NONE",
)
FORBIDDEN = (
    "sleep",
    "set -e",
    "set -u",
    "set -o pipefail",
    "pipefail",
    "conda activate",
    "mamba activate",
    "pip install --user",
)
REQUIRED_BODY = ("source activate madiEnv", "module load mamba/latest")


def _load_faker():
    spec = importlib.util.spec_from_file_location("make_fake_shards", FAKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_merger(shard_dir, out_dir, n_shards, expect, allow=False, extra=()):
    cmd = [
        sys.executable,
        str(MERGER),
        "--shard-dir",
        str(shard_dir),
        "--out-dir",
        str(out_dir),
        "--n-shards",
        str(n_shards),
        "--expect-points",
        str(expect),
    ]
    if allow:
        cmd.append("--allow-incomplete")
    cmd.extend(extra)
    return subprocess.run(cmd, capture_output=True, text=True)


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rewrite_npz(shard_dir: Path, index: int, mutate, update_json: bool) -> None:
    stem = shard_dir / f"shard_{index:02d}"
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    mutate(arrays)
    np.savez_compressed(stem.with_suffix(".npz"), **arrays)
    if update_json:
        meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        meta["npz_sha256"] = _sha(stem.with_suffix(".npz"))
        stem.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _qc(out_dir: Path) -> dict:
    return json.loads((out_dir / "neuropil_pilot_sol_qc.json").read_text(encoding="utf-8"))


# (a) LF gate ---------------------------------------------------------------

def test_shell_scripts_have_no_crlf():
    scripts = [p for p in PKG.rglob("*") if p.is_file() and p.suffix in (".sbatch", ".sh")]
    assert scripts, "expected at least the sbatch launcher"
    for path in scripts:
        assert b"\r\n" not in path.read_bytes(), f"CRLF found in {path}"


# (b) sbatch lint -------------------------------------------------------------

def test_sbatch_directives_present_exactly():
    lines = SBATCH.read_text(encoding="utf-8").splitlines()
    for directive in REQUIRED_DIRECTIVES:
        assert directive in lines, f"missing directive: {directive}"


def test_sbatch_forbidden_constructs_absent():
    text = SBATCH.read_text(encoding="utf-8")
    for token in FORBIDDEN:
        assert token not in text, f"forbidden token in sbatch: {token!r}"


def test_sbatch_required_body_present():
    text = SBATCH.read_text(encoding="utf-8")
    for token in REQUIRED_BODY:
        assert token in text, f"missing body line: {token!r}"


# (c) merger on fake shards ---------------------------------------------------

def test_merger_passes_on_two_fake_shards(tmp_path):
    shard_dir = tmp_path / "shards"
    out_dir = tmp_path / "out"
    _load_faker().write_fake_shards(shard_dir, n_shards=2, points_per_shard=3)
    result = _run_merger(shard_dir, out_dir, n_shards=2, expect=6)
    assert result.returncode == 0, result.stdout + result.stderr

    qc = _qc(out_dir)
    for key in (
        "status",
        "complete",
        "missing_or_partial_shards",
        "shards",
        "sha_checks",
        "nonfinite_counts",
        "equilibrium",
        "runtimes",
        "merged_file",
    ):
        assert key in qc, f"QC missing field {key}"
    assert qc["status"] == "PASS"
    assert qc["complete"] is True
    assert qc["sha_checks"]["all_passed"] is True
    assert qc["nonfinite_counts"] == {"nan_total": 0, "inf_total": 0}
    assert qc["merged_file"]["sha256"] == _sha(out_dir / "neuropil_pilot_merged.npz")
    assert qc["merged_file"]["size_bytes"] < 30_000_000

    with np.load(out_dir / "neuropil_pilot_merged.npz", allow_pickle=False) as merged:
        assert merged["point_id"].tolist() == list(range(6))
        assert merged["S_mean"].shape == (6, 12)
        assert merged["x3d_S_mean"].shape == (2, 12)
        assert merged["twin_occ_mean"].shape == (2, 3, 35)
        assert merged["column_labels"].shape == (12,)


def test_merger_detects_sha_mismatch(tmp_path):
    shard_dir = tmp_path / "shards"
    out_dir = tmp_path / "out"
    _load_faker().write_fake_shards(shard_dir, n_shards=2, points_per_shard=3)

    def bump(arrays):
        arrays["S_mean"] = arrays["S_mean"] + 1.0

    _rewrite_npz(shard_dir, 0, bump, update_json=False)
    result = _run_merger(shard_dir, out_dir, n_shards=2, expect=6)
    assert result.returncode != 0
    qc = _qc(out_dir)
    assert qc["status"] == "FAIL"
    assert qc["sha_checks"]["all_passed"] is False
    assert qc["sha_checks"]["per_shard"]["0"] is False


def test_merger_detects_nan(tmp_path):
    shard_dir = tmp_path / "shards"
    out_dir = tmp_path / "out"
    _load_faker().write_fake_shards(shard_dir, n_shards=2, points_per_shard=3)

    def inject_nan(arrays):
        arrays["S_mean"][0, 0] = np.nan

    _rewrite_npz(shard_dir, 1, inject_nan, update_json=True)
    result = _run_merger(shard_dir, out_dir, n_shards=2, expect=6)
    assert result.returncode != 0
    qc = _qc(out_dir)
    assert qc["status"] == "FAIL"
    assert qc["shards"][1]["nonfinite"]["S_mean"]["nan"] == 1
    assert qc["nonfinite_counts"]["nan_total"] == 1
    assert qc["sha_checks"]["all_passed"] is True


def test_merger_k_real_structural_nan(tmp_path):
    """k_real is NaN by construction for an empty compartment (free water, sticks, soma-only): allowed.
    A NaN k_real for an occupied compartment is still a hard failure."""
    shard_dir = tmp_path / "shards"
    _load_faker().write_fake_shards(shard_dir, n_shards=2, points_per_shard=3)

    def empty_compartments(arrays):
        arrays["theta"][0, :2] = (0.0, 0.5)  # free water: both k undefined
        arrays["k_real"][0, :] = np.nan
        arrays["theta"][1, 1] = 0.0  # sticks: no soma
        arrays["k_real"][1, 0] = np.nan

    _rewrite_npz(shard_dir, 1, empty_compartments, update_json=True)
    out_ok = tmp_path / "out_ok"
    result = _run_merger(shard_dir, out_ok, n_shards=2, expect=6)
    assert result.returncode == 0, result.stdout
    qc = _qc(out_ok)
    assert qc["status"] == "PASS"
    assert qc["shards"][1]["k_real_structural_nan"] == 3
    assert qc["nonfinite_counts"]["nan_total"] == 0

    def bad_nan(arrays):
        arrays["k_real"][2, 1] = np.nan  # theta[2] has v_i, 1-phi > 0: genuinely bad

    _rewrite_npz(shard_dir, 1, bad_nan, update_json=True)
    out_bad = tmp_path / "out_bad"
    result = _run_merger(shard_dir, out_bad, n_shards=2, expect=6)
    assert result.returncode != 0
    assert _qc(out_bad)["shards"][1]["nonfinite"]["k_real"]["nan"] == 1


def test_missing_shard_incomplete_and_allowed(tmp_path):
    shard_dir = tmp_path / "shards"
    out_dir = tmp_path / "out"
    _load_faker().write_fake_shards(shard_dir, n_shards=2, points_per_shard=3)
    (shard_dir / "shard_01.npz").unlink()
    (shard_dir / "shard_01.json").unlink()

    strict = _run_merger(shard_dir, out_dir, n_shards=2, expect=6)
    assert strict.returncode != 0
    assert _qc(out_dir)["status"] == "FAIL_INCOMPLETE"
    assert _qc(out_dir)["missing_or_partial_shards"] == [1]

    lenient = _run_merger(shard_dir, out_dir, n_shards=2, expect=6, allow=True)
    assert lenient.returncode == 0, lenient.stdout + lenient.stderr
    qc = _qc(out_dir)
    assert qc["status"] == "PASS_INCOMPLETE_ALLOWED"
    assert qc["complete"] is False
    assert qc["missing_point_ids"] == [1, 3, 5]
    assert (out_dir / "neuropil_pilot_merged.npz").exists()


def test_equilibrium_flag_is_not_fatal(tmp_path):
    shard_dir = tmp_path / "shards"
    out_dir = tmp_path / "out"
    _load_faker().write_fake_shards(shard_dir, n_shards=2, points_per_shard=3)

    def drift(arrays):
        arrays["occ_mean"][:, :, -1] = arrays["occ_mean"][:, :, 0] + 100.0
        arrays["occ_se"][:, :, :] = 0.01

    _rewrite_npz(shard_dir, 0, drift, update_json=True)
    result = _run_merger(shard_dir, out_dir, n_shards=2, expect=6)
    assert result.returncode == 0, result.stdout + result.stderr
    eq = _qc(out_dir)["equilibrium"]
    assert eq["flag"] is True
    assert eq["fatal"] is False
    assert len(eq["flagged_point_ids_gt_4"]) >= 1


# (d) output_version 2 ------------------------------------------------------

def test_v1_shard_fails_merge(tmp_path):
    shard_dir = tmp_path / "shards"
    out_dir = tmp_path / "out"
    _load_faker().write_fake_shards(shard_dir, n_shards=2, points_per_shard=3)
    meta_path = shard_dir / "shard_01.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    del meta["output_version"]
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    result = _run_merger(shard_dir, out_dir, n_shards=2, expect=6)
    assert result.returncode != 0
    qc = _qc(out_dir)
    assert qc["status"] == "FAIL"
    assert any("v1 format" in msg for msg in qc["hard_errors"])
    assert not (out_dir / "neuropil_pilot_merged.npz").exists()


def test_v2_replicate_stencil_arrays_merged(tmp_path):
    shard_dir = tmp_path / "shards"
    out_dir = tmp_path / "out"
    _load_faker().write_fake_shards(shard_dir, n_shards=2, points_per_shard=3, n_ens=4, n_rep=2, n_stencil=1)
    result = _run_merger(shard_dir, out_dir, n_shards=2, expect=6)
    assert result.returncode == 0, result.stdout + result.stderr

    with np.load(out_dir / "neuropil_pilot_merged.npz", allow_pickle=False) as merged:
        assert merged["S_ens"].shape == (6, 4, 12)
        assert merged["dSdk_mean"].shape == (6, 12)
        assert merged["dSdk_se"].shape == (6, 12)
        assert merged["score_absz_max"].shape == (6,)
        assert merged["rep_point_id"].shape == (4,)
        assert merged["rep_S_ens"].shape == (4, 4, 12)
        assert merged["rep_S_mean"].shape == (4, 12)
        assert np.all(np.diff(merged["rep_point_id"]) >= 0)
        assert merged["sten_point_id"].shape == (2,)
        assert merged["sten_S_plus_ens"].shape == (2, 4, 12)
        assert merged["sten_S_minus_ens"].shape == (2, 4, 12)
        assert np.all(np.diff(merged["sten_point_id"]) >= 0)
        # the rep/sten points are the base points drawn from each shard's own ids
        assert set(merged["rep_point_id"].tolist()) <= set(merged["point_id"].tolist())
        assert set(merged["sten_point_id"].tolist()) <= set(merged["point_id"].tolist())


def test_v2_qc_sections_present(tmp_path):
    shard_dir = tmp_path / "shards"
    out_dir = tmp_path / "out"
    _load_faker().write_fake_shards(shard_dir, n_shards=2, points_per_shard=3)
    result = _run_merger(shard_dir, out_dir, n_shards=2, expect=6)
    assert result.returncode == 0, result.stdout + result.stderr
    qc = _qc(out_dir)

    assert set(qc["score_check"]) >= {"max_score_absz", "n_points_gt_5"}
    assert set(qc["replicates"]) >= {"n", "z_mean", "z_std"}
    assert qc["replicates"]["n"] == 4
    assert qc["replicates"]["z_std"] is not None
    assert set(qc["stencil"]) >= {"n", "per_point", "max_abs_z"}
    assert qc["stencil"]["n"] == 2
    assert len(qc["stencil"]["per_point"]) == 2
    for entry in qc["stencil"]["per_point"]:
        assert set(entry) >= {"point_id", "dkappa", "max_abs_z", "median_abs_z", "frac_abs_z_gt_3"}
    assert qc["status"] == "PASS"


def test_reference_dir_bit_identical(tmp_path):
    shard_dir = tmp_path / "shards"
    ref_dir = tmp_path / "reference"
    out_dir = tmp_path / "out"
    _load_faker().write_fake_shards(shard_dir, n_shards=2, points_per_shard=3)
    shutil.copytree(shard_dir, ref_dir)

    result = _run_merger(shard_dir, out_dir, n_shards=2, expect=6, extra=("--reference-dir", str(ref_dir)))
    assert result.returncode == 0, result.stdout + result.stderr
    ref = _qc(out_dir)["reference_match"]
    assert ref["n_points_compared"] == 6
    assert ref["n_bit_identical"] == 6
    assert ref["max_abs_dS"] == 0.0
